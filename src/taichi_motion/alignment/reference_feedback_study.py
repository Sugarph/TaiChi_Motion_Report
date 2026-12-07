"""Research-only S3 matching and common-support reference feedback adapters."""
import numpy as np
from . import segment_motion as sm
from .deviation import DeviationInputs, TRAJECTORY_LANDMARKS
from .features import masked_distance_matrix, fill_unsupported
from .baselines import constrained_dtw
from .reference_scope import detect_energy_change
from .segmented_tcc import (PublishedSegmentation, SegmentInterval, CoarseScaffold,
                           embedded_sequence, local_constrained_dtw, stitch, join_diagnostics)
from .study import make_scopes
from .study_controls import prepare_clip
from .study_metrics import interpolate_supported
from .reference_feedback import (right_arm_excluded, signed_summary, interval_timing,
                                 ANGLE_THRESHOLD, POSITION_THRESHOLD)
from ..analysis.motion_features import compute_joint_angles

POLICY = 'S3_energy_change'
COMPONENTS = {'right_elbow': (1, 0, ANGLE_THRESHOLD),
              'left_elbow': (0, 0, ANGLE_THRESHOLD),
              'right_wrist_x': (9, 0, POSITION_THRESHOLD),
              'right_wrist_y': (9, 1, POSITION_THRESHOLD)}


def segmentation_for(prepared):
    intervals = {}
    statuses = {}
    for seq, signal, _ in prepared:
        boundary = detect_energy_change(signal)
        statuses[seq.recording_id] = boundary.status
        cuts = np.unique(np.r_[0., np.clip(signal.seconds[boundary.indices], 0, seq.duration_seconds), seq.duration_seconds])
        intervals[(seq.recording_id, POLICY)] = tuple(
            SegmentInterval(seq.recording_id, POLICY, i, float(a), float(b))
            for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]))) if boundary.status == 'available' else ()
    return PublishedSegmentation('reference-feedback-v1', 'reference-feedback-v1', intervals), statuses


def align_pair(reference, query, models=None):
    """No truth argument. All matching stages consume only observed features.

    Fixed per-recording S3 segmentation is shared across matching alternatives.
    Frozen TCC uses baseline explicit coarse scaffold; no limb exclusion claim.
    """
    prepared = [prepare_clip(c) for c in (reference, query)]
    r, q = [p[0] for p in prepared]
    segmentation, states = segmentation_for(prepared)
    maps, diagnostics = {}, {}
    base_scaffold = None
    methods = [('baseline', r, q), ('arm_excluded', right_arm_excluded(r), right_arm_excluded(q))]
    for seed, model in (models or {}).items():
        methods.append((f'tcc_seed{seed}', embedded_sequence(r, model.encode(r)), embedded_sequence(q, model.encode(q))))
    for name, left, right in methods:
        distance, _ = masked_distance_matrix(left, right)
        _, penalty = fill_unsupported(distance)
        if name.startswith('tcc_'):
            scaffold = base_scaffold
        else:
            _, coarse = constrained_dtw(left, right, distance).mapped_query_time(left, right)
            scaffold = CoarseScaffold(name, r.recording_id, q.recording_id, r.seconds, coarse)
            if name == 'baseline':
                base_scaffold = scaffold
        scopes = make_scopes(segmentation, r, q, scaffold, POLICY, mode='native')
        paths = [local_constrained_dtw(s.association, distance, method_id=name, penalty=penalty)
                 for s in scopes if s.association.feasible and len(s.association.reference_indices) and len(s.association.query_indices)]
        mapped = np.full(len(r), np.nan)
        if paths:
            _, mapped = stitch(paths, r, q, method_id=name).mapped_query_time(r, q)
            # Preserve native observation support even for always-finite TCC embeddings.
            mapped[~left.usable if not name.startswith('tcc_') else ~r.usable] = np.nan
            usable = right.usable if not name.startswith('tcc_') else q.usable
            mapped[~np.isfinite(interpolate_supported(q.seconds, q.seconds, mapped, usable))] = np.nan
        join = join_diagnostics(paths, r, q) if paths else None
        backward_join_spans = [[float(r.seconds[a.reference_indices[-1]]), float(r.seconds[b.reference_indices[0]])]
            for a, b in zip(paths[:-1], paths[1:])
            if q.seconds[b.query_indices[0]] < q.seconds[a.query_indices[-1]]-1e-9]
        maps[name] = mapped
        finite_mapped = mapped[np.isfinite(mapped)]
        diagnostics[name] = dict(scope_count=len(scopes), available_paths=len(paths),
            backward_joins=join.backward_joins if join else None,
            backward_join_spans=backward_join_spans,
            backwards_steps=int(np.sum(np.diff(finite_mapped) < -1e-9)),
            segmentation_status=states,
            excluded_dimensions=[1, 3, 10, 11, 14, 15] if name == 'arm_excluded' else [],
            coarse_scaffold='baseline' if name.startswith('tcc_') else name,
            reference_cuts=[s.association.reference_start_seconds for s in scopes]+[r.duration_seconds])
    return r, maps, diagnostics


def deviation_inputs(clip):
    return DeviationInputs(clip.recording_id, clip.timestamps_ns,
        compute_joint_angles(clip.coordinates),
        clip.coordinates[:, [i for _, i in TRAJECTORY_LANDMARKS]],
        np.zeros((len(clip.seconds), 2)), clip.coordinate_space)


def assess_maps(reference, query, times, maps, start, end, *, reference_cuts=None, diagnostics=None):
    """Each supplied map measured on the same supported duration per component.

    Comparisons should pass only their declared map family. Known/wrong diagnostic
    maps must not silently remove observations from the operational comparison.
    """
    r, q = deviation_inputs(reference), deviation_inputs(query)
    times = np.asarray(times)
    scope_ids = np.zeros(len(times), int) if reference_cuts is None else np.searchsorted(reference_cuts[1:-1], times, side='right')
    measurements = {name: sm.measure(r, q, times, mapped, scope_ids) for name, mapped in maps.items()}
    valid, edges = sm.common_support([m.valid for m in measurements.values()], [m.edges for m in measurements.values()])
    rows = []; traces = {}
    selected = (times >= start-1e-8) & (times <= end+1e-8)
    for name, m in measurements.items():
        finite_interval_map = m.mapped[selected & np.isfinite(m.mapped)]
        backward_count = int(np.sum(np.diff(finite_interval_map) < -1e-9))
        for component, (index, axis, threshold) in COMPONENTS.items():
            weights = sm.duration_weights(times, valid[:, index], edges[:, index], start, end, final=True)
            own_weights = sm.duration_weights(times, m.valid[:, index], m.edges[:, index], start, end, final=True)
            difference = -m.residual[:, index, axis]
            row = signed_summary(difference, weights, end-start, threshold)
            selected_edges = selected[:-1] & selected[1:]
            timing = interval_timing(times[selected], m.mapped[selected], valid[selected, index], edges[selected_edges, index])
            raw_bad = sum(min(a,b) <= end+1e-9 and max(a,b) >= start-1e-9
                          for a,b in (diagnostics or {}).get(name, {}).get('backward_join_spans', []))
            # Any backward step inside the interval invalidates endpoint timing,
            # including a step adjacent to a missing observation.
            if backward_count or raw_bad:
                timing.update(duration_ratio=None, timing_status='nonforward_mapping')
            keep = weights > 0
            rr = m.reference[:, index, axis]; qq = m.query[:, index, axis]
            range_ref = float(np.ptp(np.quantile(rr[keep], [.05, .95]))) if keep.any() else None
            range_query = float(np.ptp(np.quantile(qq[keep], [.05, .95]))) if keep.any() else None
            row.update(mapping=name, component=component, unit='degrees' if index < 8 else reference.coordinate_space,
                       own_coverage=float(own_weights.sum()/(end-start)),
                       range_reference=range_ref, range_query=range_query,
                       range_difference=range_query-range_ref if keep.any() else None,
                       raw_backward_joins=raw_bad,
                       backwards_steps=backward_count, **timing)
            rows.append(row)
            traces[(name, component)] = dict(times=times, mapped=m.mapped, reference=rr, query=qq,
                                            difference=difference, weights=weights)
    return rows, traces
