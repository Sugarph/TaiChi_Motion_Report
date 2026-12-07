"""Frozen reference-relative feedback study. No training or production changes.

Run development, reserved, real, then summary. Compact evidence goes to reports;
bulk replay traces remain local. Every stage checks the frozen source/input hashes.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np

from taichi_motion.analysis.motion_features import read_variant_frames, compute_joint_angles
from taichi_motion.alignment.study_controls import PoseClip
from taichi_motion.alignment.tcc_checkpoint import load_frozen_encoder
from taichi_motion.alignment.reference_feedback import make_control, feedback_status
from taichi_motion.alignment.reference_feedback_study import align_pair, assess_maps, COMPONENTS
from scripts.run_segmentation_alignment_study import write_csv, save_json

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/'reports/reference_feedback/20261028_v3'
BULK = ROOT/'outputs/reference_feedback/20261028_v3'
SOURCES = [Path(__file__), ROOT/'src/taichi_motion/alignment/reference_feedback.py',
           ROOT/'src/taichi_motion/alignment/reference_feedback_study.py']
INPUTS = {rid: ROOT/f'outputs/w1/20261016/{rid}/conditioning/{rid}/conditioned_pose.parquet'
          for rid in ('20231124_1334', '20231124_1355')}
INPUTS.update({rid: ROOT/f'outputs/segmentation_alignment/P02/{rid}/conditioning/{rid}/conditioned_pose.parquet'
              for rid in ('20231124_1340', '20231124_1346')})
MODEL_ROOT = ROOT/'outputs/segmentation_alignment/models_20261021'
CONTROLS = [('identity', 0), ('slower', 0), ('faster', 0), ('nonuniform', 0),
            ('elbow', -10), ('elbow', 10), ('elbow', -20), ('elbow', 20),
            ('wrist_y', -.1), ('wrist_y', .1), ('wrist_y', -.2), ('wrist_y', .2),
            ('range', .7), ('range', .85), ('combined', -20), ('combined', 20),
            ('missing', 0), ('jitter', .01), ('outlier', .5)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identities():
    paths = list(INPUTS.values()) + SOURCES
    paths += list((ROOT/'src/taichi_motion/alignment').glob('*.py'))
    paths += [ROOT/'src/taichi_motion/analysis/motion_features.py']
    paths += list(MODEL_ROOT.glob('seed*/*'))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(paths)) if p.is_file()}


def protocol():
    return dict(schema='reference-feedback-v3', controls=CONTROLS, hz=5,
        window_seconds=24, window_center_fractions=[.25, .65],
        development_sources=['20231124_1334'],
        reserved_sources=['20231124_1355', '20231124_1340', '20231124_1346'],
        note='reserved transformations; source recordings previously examined; not participant holdout',
        minimum_coverage=.8, minimum_direction_fraction=.8,
        angle_reporting_threshold_degrees=5, position_reporting_threshold=.05,
        engineering_gates=dict(known_angle_error=.5, known_position_error=.005,
            estimated_angle_error=3, estimated_position_error=.03,
            estimated_clock_mae_seconds=.2, duration_ratio_error=.1),
        ranges='5th to 95th percentile excursion on the common 5 Hz reference grid; descriptive, outlier-sensitive',
        promotion='no automatic default replacement; preservation and timing gates both required',
        normalization='reuse pelvis-centered torso-scaled 2D; do not renormalize manipulated coordinates',
        segmentation='native per-recording S3 recomputed, fixed across aligners; still sees the arm',
        models='frozen seeds 0/1/2; explicit baseline coarse scaffold; no TCC exclusion',
        hashes=identities())


def read_clip(rid):
    frames, stamps, coords, _, space = read_variant_frames(INPUTS[rid], variant='normalized_image_w9')
    return PoseClip(rid, frames, stamps, coords, space)


def window(clip, fraction):
    center = fraction*clip.seconds[-1]
    keep = (clip.seconds >= center-12) & (clip.seconds <= center+12)
    return replace(clip, recording_id=f'{clip.recording_id}_w{fraction}', frames=clip.frames[keep],
                   timestamps_ns=clip.timestamps_ns[keep], coordinates=clip.coordinates[keep])


def models():
    import torch
    torch.set_num_threads(4)
    return {seed: load_frozen_encoder(MODEL_ROOT/f'seed{seed}') for seed in (0, 1, 2)}


def direct_expected(reference, query, times, component):
    # Source-index identity is preserved by controls, even when query timestamps change.
    # Independently recompute at source times, never pass this to matching.
    if component.endswith('elbow'):
        index = 1 if component.startswith('right') else 0
        delta = compute_joint_angles(query.coordinates)[:, index]-compute_joint_angles(reference.coordinates)[:, index]
    else:
        axis = 0 if component.endswith('_x') else 1
        delta = query.coordinates[:, 16, axis]-reference.coordinates[:, 16, axis]
    return np.interp(times, reference.seconds, delta)


def control_case(clip, family, amount, model_set, stage, case_number):
    query, clock = make_control(clip, family, amount, 20261028+case_number)
    seq, estimated, diagnostics = align_pair(clip, query, model_set)
    t = seq.seconds
    truth = np.interp(t, clip.seconds, clock)
    start, end = float(t[np.searchsorted(t, 2)]), float(t[np.searchsorted(t, t[-1]-2)-1])
    case = f'{clip.recording_id}_{family}_{amount:g}'
    rows = []
    # Compare each actual method with truth, and separately baseline/exclusion/truth
    # on common support. Wrong maps never reduce support for actual methods.
    groups = {name: {'known': truth, name: mapped} for name, mapped in estimated.items()}
    groups['paired_explicit'] = {'known': truth, 'baseline': estimated['baseline'], 'arm_excluded': estimated['arm_excluded']}
    wrong = truth+.4
    reversed_map = truth.copy(); reversed_map[t >= t[-1]/2] -= 1
    groups['wrong_shift'] = {'known': truth, 'wrong_shift': wrong}
    groups['reversal'] = {'reversal': reversed_map}
    groups['unavailable'] = {'unavailable': np.full(len(t), np.nan)}
    for group, maps in groups.items():
        measured, traces = assess_maps(clip, query, t, maps, start, end,
            reference_cuts=diagnostics['baseline']['reference_cuts'], diagnostics=diagnostics)
        for row in measured:
            name, component = row['mapping'], row['component']
            tr = traces[(name, component)]
            w = tr['weights']; expected = direct_expected(clip, query, t, component)
            usable = (w > 0) & np.isfinite(expected)
            target = float(np.dot(w[usable], expected[usable])/w[usable].sum()) if usable.any() else None
            # Per-frame error avoids cancellation of incorrect positive/negative effects.
            delta = tr['difference']-expected
            magnitude_mae = float(np.dot(w[usable], np.abs(delta[usable]))/w[usable].sum()) if usable.any() else None
            temporal = float(np.dot(w[usable], np.abs(maps[name][usable]-truth[usable]))/w[usable].sum()) if usable.any() else None
            selection = (t >= start) & (t <= end)
            true_ratio = (truth[selection][-1]-truth[selection][0])/(t[selection][-1]-t[selection][0])
            gold = next((x for x in measured if x['mapping'] == 'known' and x['component'] == component), None)
            expected_direction = gold['direction'] if gold else None
            row.update(stage=stage, case_id=case, source_id=clip.recording_id, family=family,
                amount=amount, comparison_group=group, expected_signed_mean=target,
                pointwise_difference_mae=magnitude_mae, clock_mae_seconds=temporal,
                duration_ratio_truth=float(true_ratio),
                duration_ratio_error=abs(row['duration_ratio']-true_ratio) if row['duration_ratio'] is not None else None,
                direction_matches_known=row['direction'] == expected_direction if expected_direction else None,
                range_error=abs(row['range_difference']-gold['range_difference']) if gold and gold['range_difference'] is not None and row['range_difference'] is not None else None,
                status=feedback_status([row]))
            rows.append(row)
    packet = BULK/stage/case
    packet.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(packet/'maps.npz', times=t, known=truth, **estimated)
    save_json(packet/'diagnostics.json', diagnostics)
    save_json(packet/'metrics.json', rows)
    print(f'{stage} {case}: {len(rows)} measurements', flush=True)
    return rows


def run_controls(stage):
    destination = REPORT/stage
    destination.mkdir(parents=True, exist_ok=False)
    freeze_path = REPORT/'protocol.json'
    if stage == 'development':
        save_json(freeze_path, protocol())
    else:
        frozen = json.loads(freeze_path.read_text())
        assert frozen['hashes'] == identities(), 'frozen implementation/input hash mismatch'
        assert (REPORT/'development/complete.json').exists(), 'development incomplete'
    model_set = models()
    source_ids = ['20231124_1334'] if stage == 'development' else ['20231124_1355', '20231124_1340', '20231124_1346']
    rows = []; count = 0
    for rid in source_ids:
        source = read_clip(rid)
        for fraction in (.25, .65):
            clip = window(source, fraction)
            for family, amount in CONTROLS:
                rows += control_case(clip, family, amount, model_set, stage, count)
                count += 1
    write_csv(destination/'measurements.csv', rows)
    assert json.loads(freeze_path.read_text())['hashes'] == identities()
    save_json(destination/'complete.json', dict(cases=count, measurements=len(rows),
        protocol_sha256=sha(freeze_path), measurements_sha256=sha(destination/'measurements.csv')))


def run_real():
    assert json.loads((REPORT/'protocol.json').read_text())['hashes'] == identities()
    assert (REPORT/'reserved/complete.json').exists()
    destination = REPORT/'real'
    destination.mkdir(parents=True, exist_ok=False)
    model_set = models(); rows = []; selections = []
    for pair, ids in [('P01', ('20231124_1334', '20231124_1355')), ('P02', ('20231124_1340', '20231124_1346'))]:
        for refid, queryid in (ids, ids[::-1]):
            r, q = read_clip(refid), read_clip(queryid)
            seq, maps, diagnostics = align_pair(r, q, model_set)
            case = f'{pair}_{refid}_to_{queryid}'
            packet = BULK/'real'/case; packet.mkdir(parents=True, exist_ok=False)
            np.savez_compressed(packet/'maps.npz', times=seq.seconds, **maps)
            save_json(packet/'diagnostics.json', diagnostics)
            cuts = diagnostics['baseline']['reference_cuts']
            case_rows = []; case_traces = {}
            for i, (start, end) in enumerate(zip(cuts[:-1], cuts[1:])):
                if end-start < 2: continue
                measured, traces = assess_maps(r, q, seq.seconds, maps, start, end,
                    reference_cuts=cuts, diagnostics=diagnostics)
                for row in measured:
                    same = [x for x in measured if x['component'] == row['component']]
                    row.update(case_id=case, segment=i, start=start, end=end,
                               status=feedback_status(same), pair=pair, reference_id=refid, query_id=queryid)
                    case_rows.append(row)
                case_traces[i] = traces
            rows += case_rows
            candidates = [x for x in case_rows if x['mapping'] == 'baseline' and x['component'] == 'right_wrist_y' and x['signed_mean'] is not None]
            chosen = []
            if candidates:
                chosen += [('largest_absolute_mean', max(candidates, key=lambda x:x['absolute_mean'])),
                           ('smallest_absolute_mean', min(candidates, key=lambda x:x['absolute_mean']))]
                candidates_t = [x for x in candidates if x['duration_ratio'] is not None]
                if candidates_t: chosen.append(('largest_duration_departure', max(candidates_t, key=lambda x:abs(x['duration_ratio']-1))))
                chosen.append(('lowest_common_support', min(candidates, key=lambda x:x['coverage'])))
            for label, row in chosen:
                selections.append(dict(selection=label, **row))
                render_panel(destination/f'{case}_{label}.png', row, case_traces[row['segment']], r, q)
            write_csv(destination/'measurements.csv', rows)
            print(f'real {case}: {len(case_rows)} rows', flush=True)
    write_csv(destination/'selected_cases.csv', selections)
    assert json.loads((REPORT/'protocol.json').read_text())['hashes'] == identities()
    save_json(destination/'complete.json', dict(directions=4, rows=len(rows), selected=len(selections),
              measurements_sha256=sha(destination/'measurements.csv')))


def render_panel(path, row, traces, reference, query):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    inside = (traces[('baseline', 'right_wrist_y')]['times'] >= row['start']) & (traces[('baseline', 'right_wrist_y')]['times'] <= row['end'])
    for name in ('baseline', 'arm_excluded', 'tcc_seed0', 'tcc_seed1', 'tcc_seed2'):
        for ax, component in zip(axes[0], ('right_elbow', 'right_wrist_y')):
            tr = traces[(name, component)]
            values = tr['difference'].copy(); values[tr['weights'] == 0] = np.nan
            ax.plot(tr['times'][inside], values[inside], label=name, linewidth=1)
            ax.set_title(component+' : query minus reference'); ax.set_xlabel('Reference seconds')
    axes[0, 0].set_ylabel('Projected degrees'); axes[0, 1].set_ylabel('Body-scale image y')
    axes[0, 1].legend(fontsize=7)
    tr = traces[('baseline', 'right_wrist_y')]
    supported = np.flatnonzero(inside & (tr['weights'] > 0))
    if len(supported):
        i = supported[len(supported)//2]
        ri = int(np.argmin(np.abs(reference.seconds-tr['times'][i])))
        qi = int(np.argmin(np.abs(query.seconds-tr['mapped'][i])))
        for ax, xy, title in [(axes[1, 0], reference.coordinates[ri], f'Reference pose {reference.seconds[ri]:.2f}s'),
                              (axes[1, 1], query.coordinates[qi], f'Baseline matched query pose {query.seconds[qi]:.2f}s')]:
            for a, b in [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]:
                ax.plot(xy[[a, b], 0], xy[[a, b], 1], 'o-', markersize=3)
            ax.set_xlim(-2, 2); ax.set_ylim(3, -2); ax.set_aspect('equal'); ax.set_title(title)
    fig.suptitle(f"{row['case_id']} / S3 interval {row['segment']}\n{row['status']} | common support {row['coverage']:.0%}; projected pose illustration, no technique verdict", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=['development', 'reserved', 'real'], required=True)
    stage = parser.parse_args().stage
    if stage == 'real': run_real()
    else: run_controls(stage)


if __name__ == '__main__': main()
