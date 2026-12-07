"""Frozen W1 pilot and blind review packet; no candidate tuning or adoption."""
import argparse
import csv
import html
import json
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from taichi_motion.pose.mp4 import sha256, probe_video, iter_video_frames
from taichi_motion.analysis.motion_features import compute_recording_features, read_variant_frames
from taichi_motion.alignment.reference_scope import RecordingSignals, detect_energy_change
from taichi_motion.segmentation.refinement import refine_cuts
from scripts.s2_directional_support_experiment import compute_directional_arm_signals, _central_difference

SETTINGS = dict(window=.75, quantile=.8, minimum_spacing=2., gap_multiple=3.)
RECORDINGS = ('20231124_1334', '20231124_1355')


def write_csv(path, rows, fields=None):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def candidate_for(t, base, evidence, **settings):
    if len(base) < 2:
        return base.copy(), [], 'unavailable_baseline'
    if np.any(np.diff(t[base]) < SETTINGS['minimum_spacing']-1e-9):
        return base.copy(), [], 'unavailable_baseline_short_segment'
    result, decisions = refine_cuts(t, base, evidence, **(SETTINGS | settings))
    return result, decisions, 'available'


def validate_conditioning(manifest, extraction, table_hash, extraction_hash):
    expected = dict(recording_id=extraction['recording_id'],
        source_sha256=extraction['source_sha256'], frame_count=extraction['frames'],
        extraction_generation_token=extraction_hash)
    for payload in [manifest, manifest['table']]:
        if any(payload.get(k) != v for k,v in expected.items()):
            raise ValueError('conditioning lineage mismatch')
    if (manifest['table']['sha256'] != table_hash
            or any(manifest.get(k) != extraction['table']['sha256']
                   for k in ['raw_before_sha256','raw_after_sha256','local_raw_sha256'])):
        raise ValueError('conditioning table or raw hash mismatch')


def run(inputs, output):
    output.mkdir(parents=True, exist_ok=False)
    all_decisions, all_bounds, all_review, sensitivities, summaries = [], [], [], [], []
    hashes = {}
    page = ['<!doctype html><meta charset="utf-8"><title>W1 baseline-prompted review</title>',
        '<style>body{font:17px sans-serif;max-width:1050px;margin:30px auto}video{width:640px}button{margin:5px;padding:8px} img{max-width:100%}</style>',
        '<h1>P01: baseline-prompted, candidate-blind review</h1><p>This page reveals S3 cut centres and cannot supply unbiased boundary accuracy labels. Use review.html first for whole-video annotation. Record an acceptable transition range, no clear transition, or uncertain in boundary_review.csv before opening candidate plots. These are proposed S3 neighbourhoods, not labeled Tai Chi movements. Review the complete video for missing or extra transitions too.</p>']
    independent = ['<!doctype html><meta charset="utf-8"><title>W1 independent annotation</title><h1>Independent whole-video annotation</h1><p>Before opening baseline_review.html or candidate plots, watch each full video. Record visible movement transitions as acceptable start/end ranges in independent_ranges.csv. Add rows as needed; do not assume a segment count. Record uncertainty and reviewer identity. Names and technique correctness are not required. Save a frozen copy before consulting algorithm outputs.</p>']
    for rid in RECORDINGS:
        root = inputs/rid
        manifest = json.loads((root/'extraction.json').read_text())
        source = Path(manifest['source_path'])
        table = root/'conditioning'/rid/'conditioned_pose.parquet'
        for path in [source, table, root/'raw_pose.parquet', root/'extraction.json', root/'conditioning.json']:
            hashes[path.as_posix()] = sha256(path)
        if hashes[source.as_posix()] != manifest['source_sha256']:
            raise ValueError('source hash mismatch')
        if hashes[(root/'raw_pose.parquet').as_posix()] != manifest['table']['sha256']:
            raise ValueError('raw table hash mismatch')
        validate_conditioning(json.loads((root/'conditioning.json').read_text()), manifest,
            hashes[table.as_posix()], hashes[(root/'extraction.json').as_posix()])
        features = compute_recording_features(rid, table)
        frames, ns, xy, available, space = read_variant_frames(table)
        np.testing.assert_array_equal(frames, np.arange(manifest['frames']))
        np.testing.assert_array_equal(ns, manifest['timing']['timestamps_ns'])
        signals = RecordingSignals(rid, frames, ns, features.motion_energy)
        t = signals.seconds
        limit = 3*np.median(np.diff(t))
        arm = compute_directional_arm_signals(xy, ns, source_frames=frames,
            coordinate_space=space, maximum_derivative_interval_seconds=limit)
        acceleration = _central_difference(np.stack([arm.lateral_velocity, arm.vertical_velocity], axis=-1),
            ns, maximum_interval_seconds=limit)
        evidence = arm.arm_change.copy()
        evidence[~np.isfinite(acceleration).all(axis=(1,2))] = np.nan
        baseline = detect_energy_change(signals)
        base = baseline.indices
        refined, decisions, status = candidate_for(t, base, evidence)
        for row in decisions:
            row.update(recording_id=rid, original_seconds=float(t[row['original_index']]),
                proposed_seconds=float(t[row['proposed_index']]), final_seconds=float(t[row['final_index']]),
                shift_seconds=float(t[row['final_index']]-t[row['original_index']]))
        all_decisions.extend(decisions)
        for k, (a,b) in enumerate(zip(base, refined)):
            all_bounds.append(dict(recording_id=rid, boundary_number=k, endpoint=k in [0,len(base)-1],
                original_frame=int(frames[a]), original_seconds=float(t[a]), candidate_frame=int(frames[b]),
                candidate_seconds=float(t[b]), candidate_status=status))
        for window in [.5,.75,1.]:
            for quantile in [.75,.8,.85]:
                variant, _, state = candidate_for(t, base, evidence, window=window, quantile=quantile)
                sensitivities.append(dict(recording_id=rid,window=window,quantile=quantile,status=state,
                    moved=int(np.sum(variant != base)), differing_from_primary=int(np.sum(variant != refined))))
        raw = pq.read_table(root/'raw_pose.parquet', columns=['x','y','visibility','tracking_status']).to_pydict()
        rx, ry, visibility = [np.array(raw[k], dtype=float).reshape(-1,33) for k in ['x','y','visibility']]
        joints = [11,12,13,14,15,16,23,24,25,26,27,28]
        quality = []
        for j in joints:
            finite = np.isfinite(rx[:,j]) & np.isfinite(ry[:,j])
            visible = np.isfinite(visibility[:,j])
            quality.append(dict(landmark_index=j, conditioned_available_fraction=float(available[:,j].mean()),
                raw_finite_fraction=float(finite.mean()),
                raw_outside_image_count=int(np.sum(finite & ((rx[:,j]<0)|(rx[:,j]>1)|(ry[:,j]<0)|(ry[:,j]>1)))),
                visibility_observed_count=int(visible.sum()),
                visibility_below_05_count=int(np.sum(visible & (visibility[:,j]<.5)))))
        write_csv(output/f'{rid}_joint_quality.csv', quality)
        summaries.append(dict(recording_id=rid,frames=len(t),duration_seconds=float(t[-1]),
            timing='MP4 PTS; not capture clock',median_dt=float(np.median(np.diff(t))),
            tracking_status_counts=manifest['tracking_status_counts'],
            energy_supported_fraction=float(np.isfinite(signals.motion_energy).mean()),
            arm_evidence_supported_fraction=float(np.isfinite(evidence).mean()),
            baseline_status=baseline.status,segments=max(0,len(base)-1),candidate_status=status,
            moved=int(np.sum(base != refined)),reasons=dict(Counter(d['reason'] for d in decisions)),
            maximum_shift=float(np.max(np.abs(t[refined]-t[base]))) if len(base) else None,
            boundary_accuracy='not evaluated; independent ranges pending'))
        write_csv(output/f'{rid}_signals.csv', [dict(frame=int(f),seconds=float(s),
            energy=float(e) if np.isfinite(e) else '',arm_change=float(a) if np.isfinite(a) else '')
            for f,s,e,a in zip(frames,t,signals.motion_energy,evidence)])
        fig, axes = plt.subplots(2,1,figsize=(13,5),sharex=True)
        axes[0].plot(t,signals.motion_energy,lw=.6); axes[0].set_ylabel('Motion energy')
        axes[1].plot(t,evidence,lw=.6,color='grey'); axes[1].set_ylabel('Arm change')
        for ax in axes:
            for k, cut in enumerate(base[1:-1]):
                ax.axvline(t[cut],color='tab:blue',alpha=.6,label='Current S3' if k==0 else None)
            for k, cut in enumerate(refined[1:-1] if status == 'available' else []):
                ax.axvline(t[cut],color='tab:orange',ls='--',alpha=.6,label='Frozen candidate' if k==0 else None)
        if len(base)>2: axes[0].legend()
        axes[1].set_xlabel('Elapsed presentation time (s)')
        fig.suptitle(f'{rid}: {status} — placement diagnostics, NOT accuracy',fontsize=11); fig.tight_layout()
        fig.savefig(output/f'{rid}_candidate.png',dpi=130); plt.close(fig)
        chosen = sorted(set(np.round(np.linspace(1,len(base)-2,min(6,max(0,len(base)-2)))).astype(int)))
        requests = {}
        review = []
        for k in chosen:
            center = t[base[k]]
            ids = [int(np.argmin(np.abs(t-target))) for target in np.clip(center+np.array([-1.5,-.75,0,.75,1.5]),t[0],t[-1])]
            requests[k] = ids
            review.append(dict(review_id=f'{rid}_B{k:02}',recording_id=rid,boundary_number=k,
                original_seconds=float(center),context_start=max(0,float(center-2)),context_end=min(float(t[-1]),float(center+2)),
                acceptable_start='',acceptable_end='',status='pending',reason=''))
        all_review.extend(review)
        qc_indices = np.round(np.linspace(0,len(t)-1,6)).astype(int)
        needed = {i for ids in requests.values() for i in ids} | set(qc_indices)
        images = {}
        for frame in iter_video_frames(source, probe_video(source)):
            if frame.frame_index in needed:
                images[frame.frame_index] = Image.fromarray(frame.values).resize((320,240))
        sheet = Image.new('RGB',(1600,max(1,len(chosen))*280),'white'); draw=ImageDraw.Draw(sheet)
        for row,k in enumerate(chosen):
            for col,index in enumerate(requests[k]):
                sheet.paste(images[index],(col*320,row*280+30))
                draw.text((col*320+5,row*280+8),f'B{k:02} | frame {index} | {t[index]:.2f}s',fill='black')
        sheet.save(output/f'{rid}_original_review.jpg',quality=90)
        qc = Image.new('RGB',(960,560),'white'); qdraw = ImageDraw.Draw(qc)
        edges = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28)]
        for cell,index in enumerate(qc_indices):
            tile = images[index].copy(); pen = ImageDraw.Draw(tile)
            for a,b in edges:
                points = [(rx[index,j]*320,ry[index,j]*240) for j in (a,b)]
                if np.isfinite(points).all(): pen.line(points,fill='yellow',width=2)
            for j in joints:
                x,y=rx[index,j]*320,ry[index,j]*240
                if np.isfinite([x,y]).all(): pen.ellipse((x-2,y-2,x+2,y+2),fill='red')
            col,row=cell%3,cell//3
            qc.paste(tile,(col*320,row*280+30))
            qdraw.text((col*320+5,row*280+8),f'frame {index} | {t[index]:.2f}s',fill='black')
        qc.save(output/f'{rid}_pose_qc.jpg',quality=90)
        import os
        relative = Path(os.path.relpath(source,output)).as_posix()
        independent.append(f'<h2>{rid}</h2><video controls preload="metadata" width="640" src="{html.escape(relative,quote=True)}"></video>')
        page.append(f'<h2>{rid}</h2><video id="v{rid}" controls preload="metadata" src="{html.escape(relative,quote=True)}"></video><p>')
        for row in review:
            # Browser time is relative to the stream start, as is t.
            page.append(f'<button onclick="document.getElementById(\'v{rid}\').currentTime={row["context_start"]}">{row["review_id"]} ({row["original_seconds"]:.2f}s)</button>')
        page.append(f'</p><img src="{rid}_original_review.jpg" alt="Original RGB context">')
        print(json.dumps(summaries[-1]),flush=True)
    write_csv(output/'boundaries.csv',all_bounds,fields=['recording_id','boundary_number','endpoint','original_frame','original_seconds','candidate_frame','candidate_seconds','candidate_status'])
    write_csv(output/'boundary_decisions.csv',all_decisions, fields=list(all_decisions[0]) if all_decisions else ['recording_id','reason'])
    write_csv(output/'boundary_review.csv',all_review,fields=list(all_review[0]) if all_review else ['review_id','status'])
    write_csv(output/'sensitivity.csv',sensitivities)
    (output/'baseline_review.html').write_text('\n'.join(page),encoding='utf-8')
    (output/'review.html').write_text('\n'.join(independent),encoding='utf-8')
    write_csv(output/'independent_ranges.csv',[],fields=['recording_id','transition_id','acceptable_start','acceptable_end','status','reviewer','reason'])
    for path, digest in hashes.items():
        if sha256(Path(path)) != digest:
            raise ValueError(f'input changed: {path}')
    (output/'summary.json').write_text(json.dumps(dict(settings=SETTINGS,recordings=summaries,
        inputs_sha256=hashes,inputs_unchanged=True,review_status='pending',
        note='Visibility <0.5 is descriptive only. Legacy conditioning uses validity/tracking, not a confidence cutoff.'),indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.inputs,args.output)
