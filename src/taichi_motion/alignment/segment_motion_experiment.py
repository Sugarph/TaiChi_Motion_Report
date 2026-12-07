"""CPU-only E8B driver consuming immutable E7B mappings and E8 measurements."""
from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from ..analysis.generation import TableSpec, file_sha256, publish_generation
from ..analysis.motion_features import ANGLE_DEFINITIONS, compute_joint_angles, read_variant_frames
from ..analysis.representation_authority import accept_conditioning_authority
from .deviation import DeviationInputs, TRAJECTORY_LANDMARKS
from .evidence import read_generation
from .reference_scope import read_experiment_two_signals
from .segmented_tcc import _indices_within, read_published_segmentation
from .segment_motion import (
    common_support, duration_weights, interval_mask, measure, summarize, validate_mapping,
)

RUN = '20260920T103502.600325Z-segmentation-conditioned-tcc'
TOKEN = '3f25e3d0ec409123a7245e763fbc74496d444aa9c94795e223a8a4d40d560dfe'
CONDITIONS = {'C0': 'S0_whole_sequence', 'C3': 'S3_energy_change', 'C1': 'S1_fixed_duration'}
FEATURES = ([f'angle:{x[0]}' for x in ANGLE_DEFINITIONS]
            + [f'trajectory:{x[0]}' for x in TRAJECTORY_LANDMARKS])
GROUPS = {'angle:upper': [0, 1, 2, 3], 'angle:lower': [4, 5, 6, 7],
          'trajectory:upper': [8, 9, 12, 13], 'trajectory:lower': [10, 11, 14, 15]}
SEEDS = (0,)  # Canonical E7B full-sequence export intentionally omitted seeds 1,2.


def scope_ids(times, bounds):
    scopes = np.full(len(times), -1, dtype=int)
    for s in bounds:
        indices = _indices_within(times, s.start_seconds, s.end_seconds)
        if np.any(scopes[indices] != -1):
            raise ValueError('ambiguous saved scope membership')
        scopes[indices] = s.ordinal
    return scopes


def align_saved_rows(rows, frames, stamps):
    lookup = {(int(r['reference_source_frame']), int(r['reference_bag_timestamp_ns'])):
              float(r['mapped_query_elapsed_seconds']) if r['mapped_query_elapsed_seconds'] else np.nan
              for r in rows}
    canonical = set(zip(frames.tolist(), stamps.tolist()))
    if not set(lookup).issubset(canonical):
        raise ValueError('saved map row outside canonical reference grid')
    return np.array([lookup.get((int(f), int(t)), np.nan) for f, t in zip(frames, stamps)])


def assert_same_grid(a, b):
    if any(not np.array_equal(x, y) for x, y in zip(a, b, strict=True)):
        raise ValueError('reference grid identities differ across conditions/seeds')


def select_cases(rows, threshold, duration):
    eligible = [r for r in rows if r['coverage'] >= .8]
    quiet = [r for r in eligible if r['energy'] < threshold]
    active = [r for r in eligible if duration/3 <= (r['start']+r['end'])/2 < 2*duration/3
              and r['energy'] > threshold]
    median_duration = np.median([r['end']-r['start'] for r in active]) if active else 0.
    active.sort(key=lambda r: (abs(r['end']-r['start']-median_duration), r['ordinal']))
    return {'A': [quiet[0]['ordinal']] if quiet else [],
            'B': [active[0]['ordinal']] if active else [],
            'C': [r['ordinal'] for r in rows if r['start'] < 113.915 and r['end'] > 111.014]}


def relative_change(delta, baseline):
    if baseline is None or abs(baseline) <= 1e-9:
        return None, 'near_zero_baseline'
    return delta/baseline, 'available'


def table(name, rows):
    if not rows:
        return TableSpec(name, name+'.csv', ['status'], [('no_rows',)])
    keys = list(rows[0])
    def clean(x):
        if x is None or isinstance(x, (float, np.floating)) and not np.isfinite(x):
            return ''
        return x
    return TableSpec(name, name+'.csv', keys,
                     [tuple(clean(row[k]) for k in keys) for row in rows])


def snapshot(paths):
    return {str(p): file_sha256(p) for p in sorted(set(paths))}


def audit(data_root):
    e7b = read_generation(data_root/'reports/segmentation_conditioned_tcc/generations'/RUN)
    if e7b.generation_token != TOKEN:
        raise ValueError('canonical E7B token mismatch')
    inputs = e7b.semantic['input']
    generations = {'E7B': e7b}
    for label, folder, key in [('E5B', 'segmentation_comparison', 'e5b_segmentation'),
                               ('E2', 'motion_features', 'e2_motion_features'),
                               ('E7', 'tcc_feasibility', 'e7_tcc')]:
        g = read_generation(data_root/'reports'/folder/'generations'/inputs[key+'_generation'])
        if g.generation_token != inputs[key+'_token']:
            raise ValueError(f'{label} lineage token mismatch')
        generations[label] = g
    candidates = list((data_root/'reports/pose_conditioning/generations').glob('*/pose_conditioning.json'))
    reports = [p for p in candidates if json.loads(p.read_text())['generation_token']
               == inputs['conditioning_generation_token']]
    if len(reports) != 1:
        raise ValueError('conditioning authority missing or ambiguous')
    authority = accept_conditioning_authority(reports[0], data_root)
    paths = [reports[0]] + [r.table_path for r in authority.recordings]
    for g in generations.values():
        manifest = json.loads((g.root/'experiment.json').read_text())
        paths += [g.root/'experiment.json'] + [g.root/a['relative_path'] for a in manifest['artifacts']]
    return generations, authority, paths


def run(data_root, code_root):
    started = time.monotonic()
    stamp = datetime.now(UTC)
    for name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        if os.environ.get(name) != '2':
            raise ValueError(f'CPU launcher must set {name}=2 before Python starts')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('CPU-only launcher required')
    import pyarrow as pa
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    print('Stage 1: pinned input audit', flush=True)
    generations, authority, paths = audit(data_root)
    before = snapshot(paths)
    segments = read_published_segmentation(generations['E5B'])
    energies = read_experiment_two_signals(generations['E2'])
    native, frames = {}, {}
    for item in authority.recordings:
        f, ns, xy, available, space = read_variant_frames(item.table_path)
        if space != 'pelvis_scale':
            raise ValueError('unexpected coordinate space')
        frames[item.recording_id] = f
        native[item.recording_id] = DeviationInputs(
            item.recording_id, ns, compute_joint_angles(xy),
            xy[:, [j for _, j in TRAJECTORY_LANDMARKS]], np.zeros((len(f), 2)), space)
    ids = sorted(native)
    if ids != list(generations['E7B'].semantic['input']['recording_ids']):
        raise ValueError('recording lineage mismatch')
    mappings = {}
    saved_grids = {rid: {} for rid in ids}
    with (generations['E7B'].tables_root/'stitched_mappings.csv').open(newline='') as h:
        for row in csv.DictReader(h):
            if row['stage'] == 'full_sequence':
                rid = row['direction_id'].split('->')[0]
                saved_grids[rid][int(row['reference_source_frame'])] = int(row['reference_bag_timestamp_ns'])
            if row['stage'] == 'full_sequence' and row['method_id'] == 'T1_local_tcc_dtw' and row['condition_id'] in CONDITIONS.values():
                mappings.setdefault((row['direction_id'], row['condition_id'], int(row['seed'])), []).append(row)
    # E7 supplies A's final reference association omitted by every E7B full map.
    for row in generations['E7'].table('matched_times.csv'):
        saved_grids[ids[0]][int(row['reference_source_frame'])] = int(row['reference_bag_timestamp_ns'])
    print('Stage 2: load 6 saved seed-0 maps; seeds 1,2 unavailable; no training/inference', flush=True)
    all_tables = {name: [] for name in ['interval_summary', 'global_summary', 'policy_sensitivity',
                  'seed_sensitivity', 'localized_sensitivity', 'joins', 'case_selection', 'input_audit']}
    trace_rows = []
    trace_columns = ('reference_id', 'query_id', 'interval_ordinal', 'interval_number', 'source_frame',
                     'bag_timestamp_ns', 'reference_seconds', 'condition', 'seed', 'mapped_query_seconds',
                     'query_lower_frame', 'query_upper_frame', 'query_lower_seconds', 'query_upper_seconds',
                     'interpolation_alpha', 'feature', 'unit', 'reference_x', 'reference_y', 'query_x',
                     'query_y', 'signed_residual_x', 'signed_residual_y', 'difference', 'valid', 'reason',
                     'common_valid', 'own_weight_seconds', 'common_weight_seconds', 'weighted_contribution',
                     'own_edge_after', 'common_edge_after')
    selected_cases = {}
    for rid, qid in [ids, ids[::-1]]:
        direction = rid+'->'+qid
        ref, query = native[rid], native[qid]
        intervals = segments.intervals[(rid, 'S3_energy_change')]
        measured = {}
        f = np.array(sorted(saved_grids[rid]), dtype=np.int64)
        ns = np.array([saved_grids[rid][int(x)] for x in f], dtype=np.int64)
        indices = np.searchsorted(frames[rid], f)
        if not np.array_equal(frames[rid][indices], f) or not np.array_equal(ref.timestamps_ns[indices], ns):
            raise ValueError('canonical reference frame/timestamp lineage mismatch')
        times = (ns-ref.timestamps_ns[0])/1e9
        for c, policy in CONDITIONS.items():
            bounds = segments.intervals[(rid, policy)]
            for seed in SEEDS:
                rows = mappings[(direction, policy, seed)]
                identity = validate_mapping(rows, direction, policy, seed)
                row_times = (identity[1]-ref.timestamps_ns[0])/1e9
                if np.max(np.abs(row_times-np.array([float(r['reference_elapsed_seconds']) for r in rows]))) > .5001e-6:
                    raise ValueError('saved reference elapsed time mismatch')
                mapped = align_saved_rows(rows, f, ns)
                scopes = scope_ids(times, bounds)
                measured[c, seed] = measure(ref, query, times, mapped, scopes)
                for j in np.flatnonzero(np.diff(scopes) != 0):
                    all_tables['joins'].append(dict(direction=direction, condition=c, seed=seed,
                        reference_before=times[j], reference_after=times[j+1],
                        query_before=mapped[j], query_after=mapped[j+1], jump_seconds=mapped[j+1]-mapped[j],
                        backward=bool(mapped[j+1] < mapped[j]), integrated=False))
        cv, ce = common_support([m.valid for m in measured.values()], [m.edges for m in measured.values()])
        weights = {}
        for s in intervals:
            weights[s.ordinal] = np.column_stack([duration_weights(times, cv[:, j], ce[:, j],
                         s.start_seconds, s.end_seconds, final=s == intervals[-1]) for j in range(16)])
        if rid == ids[0]:
            e = energies[rid]
            energy_rows = []
            threshold = float(np.nanmedian(e.motion_energy))
            for s in intervals:
                mask = interval_mask(e.seconds, s.start_seconds, s.end_seconds, final=s == intervals[-1])
                energy_rows.append(dict(ordinal=s.ordinal, start=s.start_seconds, end=s.end_seconds,
                    energy=float(np.nanmedian(e.motion_energy[mask])),
                    coverage=float(weights[s.ordinal].sum(axis=0).min()/(s.end_seconds-s.start_seconds))))
            selected_cases = select_cases(energy_rows, threshold, intervals[-1].end_seconds)
            for row in energy_rows:
                all_tables['case_selection'].append(dict(reference_id=rid, **row, threshold=threshold,
                    cases='|'.join(k for k, v in selected_cases.items() if row['ordinal'] in v),
                    selection_inputs='upstream_energy_and_common_support_only'))
            print('Frozen case selection:', selected_cases, 'energy threshold', threshold, flush=True)

        feature_sets = {name: [j] for j, name in enumerate(FEATURES)} | GROUPS
        for name, columns in feature_sets.items():
            unit = 'degrees' if name.startswith('angle:') else 'pelvis_scale'
            valid = cv[:, columns].all(axis=1)
            edge = ce[:, columns].all(axis=1)
            whole_common = np.zeros(len(times))
            whole_own = {key: np.zeros(len(times)) for key in measured}
            for s in intervals:
                duration = s.end_seconds-s.start_seconds
                w = duration_weights(times, valid, edge, s.start_seconds, s.end_seconds, final=s == intervals[-1])
                whole_common += w
                inside = interval_mask(times, s.start_seconds, s.end_seconds, final=s == intervals[-1])
                values = {key: m.difference[:, columns].mean(axis=1) for key, m in measured.items()}
                for (c, seed), m in measured.items():
                    own = duration_weights(times, m.valid[:, columns].all(axis=1), m.edges[:, columns].all(axis=1),
                                           s.start_seconds, s.end_seconds, final=s == intervals[-1])
                    whole_own[c, seed] += own
                    for support, weight in [('own', own), ('common_all_conditions_seeds', w)]:
                        result = summarize(times, values[c, seed], weight, duration)
                        total = result['supported_seconds']
                        signed = m.residual[:, columns, 0].mean(axis=1)
                        selected = weight > 0
                        good_map = m.mapped[inside & np.isfinite(m.mapped)]
                        all_tables['interval_summary'].append(dict(direction=direction, interval_ordinal=s.ordinal,
                            interval_number=s.ordinal+1, start=s.start_seconds, end=s.end_seconds, feature=name,
                            unit=unit, condition=c, seed=seed, support=support, **result,
                            mean_signed_x=float(np.dot(signed[selected], weight[selected])/total) if total else None,
                            excluded_seconds=duration-total, own_supported_seconds=float(own.sum()),
                            extra_common_excluded_seconds=float(own.sum()-w.sum()),
                            mapped_query_min=float(good_map.min()) if len(good_map) else None,
                            mapped_query_max=float(good_map.max()) if len(good_map) else None,
                            unavailable_samples=int((inside & ~m.valid[:, columns].all(axis=1)).sum()),
                            blocked_edges=int((inside[:-1] & inside[1:] & ~m.edges[:, columns].all(axis=1)).sum())))
                append_contrasts(all_tables, direction, s.ordinal, name, unit, times, values, w, duration)
                # Predeclared half-second edge and interior diagnostics.
                for label, lo, hi in [('opening_edge', s.start_seconds, min(s.start_seconds+.5, s.end_seconds)),
                                      ('closing_edge', max(s.start_seconds, s.end_seconds-.5), s.end_seconds),
                                      ('interior', s.start_seconds+.5, s.end_seconds-.5)]:
                    if hi <= lo:
                        continue
                    lw = duration_weights(times, valid, edge, lo, hi, final=s == intervals[-1])
                    append_contrasts(all_tables, direction, s.ordinal, name, unit, times, values, lw, hi-lo,
                                     local=label)
            duration = intervals[-1].end_seconds-intervals[0].start_seconds
            values = {key: m.difference[:, columns].mean(axis=1) for key, m in measured.items()}
            for (c, seed), value in values.items():
                for support, w in [('own', whole_own[c, seed]), ('common_all_conditions_seeds', whole_common)]:
                    all_tables['global_summary'].append(dict(direction=direction, feature=name, unit=unit,
                        condition=c, seed=seed, support=support, **summarize(times, value, w, duration)))
            append_contrasts(all_tables, direction, -1, name, unit, times, values, whole_common, duration)
            if rid == ids[0]:
                hw = duration_weights(times, valid, edge, 111.014, 113.915)
                append_contrasts(all_tables, direction, -1, name, unit, times, values, hw, 2.901,
                                 local='historical_111.014_113.915')
        for s in intervals:
            inside = interval_mask(times, s.start_seconds, s.end_seconds, final=s == intervals[-1])
            cw = weights[s.ordinal]
            for (c, seed), m in measured.items():
                ow = np.column_stack([duration_weights(times, m.valid[:, j], m.edges[:, j],
                    s.start_seconds, s.end_seconds, final=s == intervals[-1]) for j in range(16)])
                for i in np.flatnonzero(inside):
                    for j, feature in enumerate(FEATURES):
                        trace_rows.append((rid, qid, s.ordinal, s.ordinal+1, int(f[i]), int(ns[i]), times[i], c, seed,
                            m.mapped[i], int(frames[qid][m.lower[i]]), int(frames[qid][m.upper[i]]),
                            query.seconds[m.lower[i]], query.seconds[m.upper[i]], m.alpha[i], feature,
                            'degrees' if j < 8 else 'pelvis_scale', *m.reference[i, j], *m.query[i, j],
                            *m.residual[i, j], m.difference[i, j], bool(m.valid[i, j]), m.reason[i, j],
                            bool(cv[i, j]), ow[i, j], cw[i, j],
                            m.difference[i, j]*cw[i, j] if cw[i, j] else 0.,
                            bool(m.edges[i, j]) if i < len(times)-1 else False,
                            bool(ce[i, j]) if i < len(times)-1 else False))
        print('Completed', direction, len(times), 'grid points;', len(intervals), 'S3 intervals', flush=True)
    print('Stage 3: verify upstream unchanged and publish numerical evidence', flush=True)
    after = snapshot(paths)
    if before != after:
        raise ValueError('historical input changed during run')
    for path, sha in before.items():
        all_tables['input_audit'].append(dict(path=path, before_sha256=sha, after_sha256=after[path], unchanged=True))
    code_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=code_root, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--', 'src', 'tests', 'scripts'], cwd=code_root, text=True)
    if dirty:
        raise ValueError('commit tested implementation before numerical publication')
    plan = code_root/'docs/superpowers/plans/2026-09-28-e8b.md'
    semantic = dict(schema_version='segment_motion_comparison_v1', measurement_version='E8_geometry_E8B_duration_v1',
        producing_commit=code_commit, contract_sha256=file_sha256(plan), conditions=CONDITIONS,
        seeds=list(SEEDS), unavailable_seeds=[1, 2], seed_sensitivity_status='unavailable: full-sequence seed 1,2 mappings not published',
        recording_ids=ids, input={k: dict(run_id=g.run_id, token=g.generation_token)
        for k, g in generations.items()}, conditioning_token=authority.generation_token,
        selected_cases=selected_cases, common_support='all 3 conditions x available seed 0, per direction and feature; edges intersected',
        weighting='trapezoidal adjacent supported samples within fixed S3 intervals; no tail extrapolation; no join/gap bridging',
        quantiles='unweighted positive-duration samples', headline_coverage=.8,
        body_groups=GROUPS, body_aggregation='equal feature mean after intersecting all members support',
        resource_policy=dict(device='cpu', numerical_workers=1, compute_threads=2, arrow_io_threads=1,
            environment={k: os.environ[k] for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']}),
        runtime_environment=dict(python=platform.python_version(), numpy=np.__version__, pyarrow=pa.__version__, platform=platform.platform()),
        historical_inputs_unchanged=True, neural_inference=False, training=False,
        limitations=['projected 2D; temporal embedding context extends beyond intervals',
                     'no semantic correspondence or technique labels; no score', 'no new root or coordination claims'])
    tables = [table(name, rows) for name, rows in all_tables.items()]
    # NaN is explicit missing data in this trace, never a zero residual.
    tables.append(TableSpec('sample_trace', 'sample_trace.csv', trace_columns, trace_rows))
    path, token = publish_generation(report_root=code_root/'reports/segment_motion_comparison',
        run_id=stamp.strftime('%Y%m%dT%H%M%S.%fZ')+'-segment-motion-comparison',
        title='Experiment 8B numerical evidence', scope='Approved E8B execution brief',
        semantic=semantic, tables=tables, started_utc=stamp.isoformat(), runtime_duration_seconds=time.monotonic()-started)
    print(json.dumps(dict(event='numerical_complete', path=str(path), token=token)), flush=True)
    return path


def append_contrasts(tables, direction, ordinal, feature, unit, times, values, w, duration, local=None):
    supported = w > 0
    for seed in SEEDS:
        for a, b in [('C0', 'C3'), ('C0', 'C1'), ('C3', 'C1')]:
            av, bv = values[a, seed], values[b, seed]
            sa, sb = summarize(times, av, w, duration), summarize(times, bv, w, duration)
            delta = sb['mean_absolute']-sa['mean_absolute'] if w.sum() else None
            relative, reason = relative_change(delta, sa['mean_absolute']) if delta is not None else (None, 'no_support')
            changes = np.abs(bv[supported]-av[supported])
            row = dict(direction=direction, interval_ordinal=ordinal, feature=feature, unit=unit, seed=seed,
                       contrast=b+'-'+a, mean_a=sa['mean_absolute'], mean_b=sb['mean_absolute'], delta=delta,
                       absolute_delta=abs(delta) if delta is not None else None, relative_change=relative,
                       relative_status=reason, supported_seconds=sa['supported_seconds'], coverage=sa['coverage'],
                       eligible=sa['eligible'], sample_absolute_change_median=float(np.median(changes)) if len(changes) else None,
                       sample_absolute_change_p95=float(np.quantile(changes, .95)) if len(changes) else None,
                       sample_absolute_change_max=float(changes.max()) if len(changes) else None)
            if local:
                row['window'] = local
                tables['localized_sensitivity'].append(row)
            else:
                tables['policy_sensitivity'].append(row)
    if local:
        return
    for c in CONDITIONS:
        for a, b in itertools.combinations(SEEDS, 2):
            sa, sb = summarize(times, values[c, a], w, duration), summarize(times, values[c, b], w, duration)
            delta = sb['mean_absolute']-sa['mean_absolute'] if w.sum() else None
            tables['seed_sensitivity'].append(dict(direction=direction, interval_ordinal=ordinal,
                feature=feature, unit=unit, condition=c, seed_a=a, seed_b=b,
                mean_a=sa['mean_absolute'], mean_b=sb['mean_absolute'], delta=delta,
                absolute_delta=abs(delta) if delta is not None else None,
                supported_seconds=sa['supported_seconds'], coverage=sa['coverage'], eligible=sa['eligible']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--code-root', type=Path, required=True)
    args = parser.parse_args()
    run(args.data_root.resolve(), args.code_root.resolve())
