"""Audit frozen study packets and summarize all failures without retuning."""
import csv
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scripts.reference_relative_assessment import REPORT, BULK, identities, sha, read_clip
from taichi_motion.alignment.reference_feedback_study import COMPONENTS, assess_maps
from scripts.run_segmentation_alignment_study import write_csv, save_json


def number(row, key):
    return float(row[key]) if row.get(key) not in ('', None) else None


def average(rows, key):
    values = [number(r, key) for r in rows if number(r, key) is not None]
    return float(np.mean(values)) if values else None


def eligible(row):
    return number(row, 'coverage') >= .8 and int(row['backwards_steps']) == 0 and int(row['raw_backward_joins']) == 0


def gates(row):
    tolerance = 3 if 'elbow' in row['component'] else .03
    return (eligible(row) and number(row, 'pointwise_difference_mae') is not None
            and number(row, 'pointwise_difference_mae') <= tolerance
            and number(row, 'clock_mae_seconds') <= .2)


def read(path):
    with path.open(newline='', encoding='utf-8') as f: return list(csv.DictReader(f))


def run():
    frozen = json.loads((REPORT/'protocol.json').read_text())
    assert frozen['hashes'] == identities(), 'source/model/input changed'
    summaries = []; source_summaries = []; audits = {}; paired = []; negative_controls = []
    families = dict(elbow=['elbow', 'combined'], wrist_shift=['wrist_y'],
                    timing_only=['slower', 'faster', 'nonuniform'], identity=['identity'],
                    range=['range'], observation_stress=['missing', 'jitter', 'outlier'])
    for stage, expected in [('development', 38), ('reserved', 114)]:
        path = REPORT/stage/'measurements.csv'; rows = read(path)
        complete = json.loads((REPORT/stage/'complete.json').read_text())
        assert complete['cases'] == expected and len(rows) == expected*68
        assert complete['measurements_sha256'] == sha(path)
        assert complete['protocol_sha256'] == sha(REPORT/'protocol.json')
        packets = list((BULK/stage).glob('*/metrics.json'))
        assert len(packets) == expected
        assert sum(len(json.loads(p.read_text())) for p in packets) == len(rows)
        keys = [(r['case_id'], r['comparison_group'], r['mapping'], r['component']) for r in rows]
        assert len(keys) == len(set(keys))
        lookup = dict(zip(keys, rows))
        for packet in packets:
            for saved in json.loads(packet.read_text()):
                exported = lookup[tuple(saved[k] for k in ('case_id','comparison_group','mapping','component'))]
                for key, value in saved.items():
                    assert exported[key] == ('' if value is None else str(value)), (packet, key)
        # Equal common duration in every declared comparison, independently verified.
        grouped = {}
        for r in rows: grouped.setdefault((r['case_id'], r['comparison_group'], r['component']), []).append(r)
        for group in grouped.values(): assert len({r['supported_seconds'] for r in group}) == 1
        def gold_direction(row):
            gold = next((x for x in grouped[(row['case_id'],row['comparison_group'],row['component'])] if x['mapping']=='known'), None)
            return gold['direction'] if gold else 'unavailable'
        known = [r for r in rows if r['mapping'] == 'known' and r['comparison_group'] == 'baseline' and r['pointwise_difference_mae']]
        assert all(float(r['pointwise_difference_mae']) <= (.5 if 'elbow' in r['component'] else .005) for r in known)
        assert all(r['status'] == 'invalid_correspondence' and not r['duration_ratio'] for r in rows if r['mapping'] == 'reversal')
        assert all(not r['signed_mean'] and r['status'] == 'insufficient_observations' for r in rows if r['mapping'] == 'unavailable')
        audits[stage] = dict(cases=expected, measurements=len(rows), maximum_known_angle_error=max(float(r['pointwise_difference_mae']) for r in known if 'elbow' in r['component']),
            maximum_known_position_error=max(float(r['pointwise_difference_mae']) for r in known if 'wrist' in r['component']),
            invalid_actual_rows=sum(r['status']=='invalid_correspondence' for r in rows if r['comparison_group']==r['mapping']),
            files_verified=len(packets), common_support_verified=True)
        for category, fs in families.items():
            component = 'right_elbow' if category == 'elbow' else 'right_wrist_y'
            for method in ('baseline', 'arm_excluded', 'tcc_seed0', 'tcc_seed1', 'tcc_seed2'):
                comparison = 'paired_explicit' if method in ('baseline', 'arm_excluded') else method
                subset = [r for r in rows if r['family'] in fs and r['component']==component and r['mapping']==method and r['comparison_group']==comparison]
                row = dict(stage=stage, category=category, component=component, mapping=method,
                    support_population='paired_explicit' if method in ('baseline','arm_excluded') else 'method_vs_known',
                    cases=len(subset), eligible=sum(eligible(r) for r in subset),
                    dual_gate_pass=sum(gates(r) for r in subset),
                    direction_evaluable=sum(gold_direction(r) in ('positive','negative') for r in subset),
                    direction_agrees=sum(gold_direction(r) in ('positive','negative') and r['direction']==gold_direction(r) for r in subset),
                    persistent_directions=sum(r['direction'] in ('positive','negative') and eligible(r) for r in subset),
                    invalid_correspondence=sum(r['status']=='invalid_correspondence' for r in subset),
                    duration_evaluable=sum(number(r,'duration_ratio_error') is not None for r in subset),
                    duration_gate_pass=sum(number(r,'duration_ratio_error') is not None and number(r,'duration_ratio_error') <= .1 for r in subset))
                for key in ('pointwise_difference_mae','clock_mae_seconds','coverage','duration_ratio_error','range_error'):
                    row['mean_'+key] = average(subset, key)
                summaries.append(row)
                for source in sorted({r['source_id'] for r in subset}):
                    per_source = [r for r in subset if r['source_id']==source]
                    source_summaries.append(dict(stage=stage, category=category, mapping=method, source=source,
                        cases=len(per_source), dual_gate_pass=sum(gates(r) for r in per_source),
                        difference_mae=average(per_source,'pointwise_difference_mae'),clock_mae=average(per_source,'clock_mae_seconds')))
        for r in rows:
            if r['comparison_group']!='paired_explicit' or r['mapping']!='baseline': continue
            other=next(x for x in grouped[(r['case_id'],'paired_explicit',r['component'])] if x['mapping']=='arm_excluded')
            paired.append(dict(stage=stage,case_id=r['case_id'],family=r['family'],component=r['component'],
                common_coverage=r['coverage'],baseline_error=r['pointwise_difference_mae'],excluded_error=other['pointwise_difference_mae'],
                baseline_clock=r['clock_mae_seconds'],excluded_clock=other['clock_mae_seconds'],
                baseline_pass=gates(r),excluded_pass=gates(other)))
        for method in ('baseline','arm_excluded','tcc_seed0','tcc_seed1','tcc_seed2'):
            group = 'paired_explicit' if method in ('baseline','arm_excluded') else method
            for label, components, fs in [
                ('identity_and_timing', tuple(COMPONENTS), ('identity','slower','faster','nonuniform')),
                ('unmodified_left_elbow', ('left_elbow',), ('elbow','combined','wrist_y','range'))]:
                subset = [r for r in rows if r['mapping']==method and r['comparison_group']==group and r['component'] in components and r['family'] in fs]
                negative_controls.append(dict(stage=stage, mapping=method, negative_control=label,
                    component_cases=len(subset), eligible=sum(eligible(r) for r in subset),
                    false_persistent_directions=sum(eligible(r) and r['direction'] in ('positive','negative') for r in subset),
                    all_supported_persistent_directions=sum(r['direction'] in ('positive','negative') for r in subset)))
    real = read(REPORT/'real/measurements.csv')
    assert json.loads((REPORT/'real/complete.json').read_text())['measurements_sha256'] == sha(REPORT/'real/measurements.csv')
    assert all(r['status']!='stable_under_tested_maps' for r in real if int(r['backwards_steps']) or int(r['raw_backward_joins']))
    real_unique = [r for r in real if r['mapping']=='baseline']
    audits['real'] = dict(measurements=len(real), component_intervals=len(real_unique), statuses=dict(Counter(r['status'] for r in real_unique)))
    write_csv(REPORT/'summary.csv', summaries); write_csv(REPORT/'source_window_summary.csv', source_summaries)
    write_csv(REPORT/'negative_controls.csv', negative_controls)
    write_csv(REPORT/'paired_explicit.csv', paired); save_json(REPORT/'audit.json', audits)
    # Text case cards are deterministic descriptions, not generated diagnoses.
    lines=['# Real reference-relative case cards', '', 'Selection is systematic from all scored S3 intervals. These are projected pose comparisons, not technique judgments.', '',
           'Status uses agreement across explicit baseline, arm-excluded DTW and three frozen TCC-DTW seeds. Agreement is not proof of correct matching.', '']
    for r in read(REPORT/'real/selected_cases.csv'):
        lines += [f"## {r['case_id']} — interval {r['segment']} ({r['selection']})", '',
            f"Reference {float(r['start']):.2f}–{float(r['end']):.2f} s. Status: **{r['status']}**. Common support: {float(r['coverage']):.1%}.", '',
            f"Baseline right-wrist image-y query-minus-reference mean: {float(r['signed_mean']):+.3f} body units; absolute mean: {float(r['absolute_mean']):.3f}. Positive means lower in the stored image coordinates, not an anatomical correction.", '']
        if r['status']=='stable_under_tested_maps':
            wording='lower' if r['direction']=='positive' else 'higher'
            lines += [f"Suggested wording: The query wrist stays {wording} relative to its torso in this interval under the tested matches. This is a reference-relative projected difference, not a correctness judgment.", '']
        else:
            lines += ['Withhold a stable directional explanation. Retain the measurements and review matching/observation support.', '']
        if r['duration_ratio']:
            lines += [f"Baseline endpoint duration ratio: {float(r['duration_ratio']):.3f}. This is a descriptive candidate; endpoint correspondence is not independently established on real pairs. Do not call it validated faster/slower feedback.", '']
        else: lines += ['Timing description withheld: unsupported or nonforward correspondence.', '']
        lines += [f"![Evidence panel](real/{r['case_id']}_{r['selection']}.png)", '']
    (REPORT/'case_cards.md').write_text('\n'.join(lines),encoding='utf-8')
    render_final_panels(read(REPORT/'real/selected_cases.csv'))
    repeated_motion_probe()
    save_json(REPORT/'bulk_manifest.json', {p.relative_to(BULK).as_posix():sha(p) for p in sorted(BULK.rglob('*')) if p.is_file()})
    save_json(REPORT/'analysis_provenance.json', dict(report_script_sha256=sha(Path(__file__)),
        note='Post-run analysis; no frozen matching or threshold change. Bulk hashes record closeout files; controlled packet contents compared exactly to CSV.',
        legacy_replay_script_sha256=sha(Path(__file__).parent/'w2_assessment_utility.py')))
    figures(summaries, audits)
    save_json(REPORT/'artifact_manifest.json', {p.relative_to(REPORT).as_posix():sha(p) for p in sorted(REPORT.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json'})
    print(json.dumps(audits, indent=2))


def figures(summaries, audits):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    methods = ['baseline','arm_excluded']
    for ax, category, ylabel in zip(axes[:2], ['elbow','timing_only'], ['Elbow difference MAE (degrees)','Wrist-y difference MAE (body units)']):
        selected = [next(r for r in summaries if r['stage']=='reserved' and r['category']==category and r['mapping']==m) for m in methods]
        ax.bar(['Baseline','Exclude arm'], [r['mean_pointwise_difference_mae'] for r in selected], color=['#5975a4','#55a868'])
        ax.set_ylabel(ylabel); ax.set_title(category.replace('_',' '))
        for i,r in enumerate(selected): ax.text(i, r['mean_pointwise_difference_mae'], f"{r['dual_gate_pass']}/{r['cases']} gates", ha='center', va='bottom', fontsize=9)
        ax.margins(y=.25)
    statuses = audits['real']['statuses']
    labels = ['Persistent\nacross maps','Alignment\nsensitive','Invalid\ncorrespondence','Mixed/small\ndirection']
    keys = ['stable_under_tested_maps','alignment_sensitive','invalid_correspondence','no_persistent_direction']
    values = [statuses.get(k,0) for k in keys]
    axes[2].bar(range(4), values, color=['#55a868','#dd8452','#c44e52','#888888'])
    axes[2].set_xticks(range(4),labels,fontsize=8); axes[2].set_ylabel('Component-intervals (not people)')
    axes[2].set_title('Real pairs: 380 component-intervals')
    for i,v in enumerate(values): axes[2].text(i,v,str(v),ha='center',va='bottom')
    axes[2].margins(y=.15)
    fig.suptitle('Reference-relative feasibility: frozen transformations and real-case abstention')
    fig.tight_layout(); fig.savefig(REPORT/'findings_overview.png',dpi=150); plt.close(fig)


def render_final_panels(selections):
    """Presentation-only redraw with shared data-derived limits (no clipped limbs)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    clips = {}
    links = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28)]
    joints = sorted({j for link in links for j in link})
    for row in selections:
        for rid in (row['reference_id'],row['query_id']):
            if rid not in clips: clips[rid] = read_clip(rid)
        r,q = clips[row['reference_id']],clips[row['query_id']]
        packet = BULK/'real'/row['case_id']; saved = np.load(packet/'maps.npz')
        maps = {k:saved[k] for k in saved.files if k!='times'}
        diag = json.loads((packet/'diagnostics.json').read_text())
        start,end = float(row['start']),float(row['end'])
        _, traces = assess_maps(r,q,saved['times'],maps,start,end,
            reference_cuts=diag['baseline']['reference_cuts'],diagnostics=diag)
        fig,axes = plt.subplots(2,2,figsize=(12,7))
        for name in maps:
            for ax,component in zip(axes[0],('right_elbow','right_wrist_y')):
                tr=traces[(name,component)]; inside=(tr['times']>=start)&(tr['times']<=end)
                delta=tr['difference'].copy(); delta[tr['weights']==0]=np.nan
                ax.plot(tr['times'][inside],delta[inside],label=name,linewidth=1)
                ax.set_title(component+' : query minus reference'); ax.set_xlabel('Reference seconds')
        axes[0,0].set_ylabel('Projected degrees'); axes[0,1].set_ylabel('Body-scale image y'); axes[0,1].legend(fontsize=7)
        tr=traces[('baseline','right_wrist_y')]; supported=np.flatnonzero(tr['weights']>0)
        if len(supported):
            i=supported[len(supported)//2]; ri=np.argmin(abs(r.seconds-tr['times'][i])); qi=np.argmin(abs(q.seconds-tr['mapped'][i]))
            poses=[r.coordinates[ri],q.coordinates[qi]]; both=np.concatenate([xy[joints] for xy in poses])
            finite=both[np.isfinite(both).all(axis=1)]; lo=finite.min(axis=0)-.2; hi=finite.max(axis=0)+.2
            for ax,xy,title in zip(axes[1],poses,[f'Reference pose {r.seconds[ri]:.2f}s',f'Baseline matched query pose {q.seconds[qi]:.2f}s']):
                for a,b in links: ax.plot(xy[[a,b],0],xy[[a,b],1],'o-',markersize=3)
                ax.set_xlim(lo[0],hi[0]); ax.set_ylim(hi[1],lo[1]); ax.set_aspect('equal'); ax.set_title(title)
        fig.suptitle(f"{row['case_id']} / S3 interval {row['segment']} (zero-based)\n{row['status']} | support {float(row['coverage']):.0%}; pose illustration, no technique verdict",fontsize=10)
        fig.tight_layout(); fig.savefig(REPORT/'real'/f"{row['case_id']}_{row['selection']}.png",dpi=130); plt.close(fig)


def repeated_motion_probe():
    from taichi_motion.alignment.study_controls import PoseClip
    t=np.arange(481)/20; xy=np.zeros((len(t),33,2))
    xy[:,12]=[0,-1]; xy[:,14]=[0,0]
    xy[:,16,0]=.6*np.cos(np.pi*t); xy[:,16,1]=.6*np.sin(np.pi*t)
    clip=PoseClip('analytic_repeated_phase',np.arange(len(t)),np.rint(t*1e9).astype('int64'),xy,'synthetic_body_scale')
    grid=t[::4]
    rows,_=assess_maps(clip,clip,grid,{'source_index':grid,'one_cycle_later':grid+2},2,20)
    wrist=[r for r in rows if r['component']=='right_wrist_y']
    assert all(r['absolute_mean'] < 1e-10 for r in wrist)
    save_json(REPORT/'repeated_motion_probe.json',dict(
        purpose='Analytic non-identifiability probe, no estimated aligner and no physically correct Tai Chi claim.',
        cycle_seconds=2,source_index_map_offset_seconds=2,
        conclusion='A one-cycle offset gives indistinguishable periodic pose. Low residual cannot prove a unique source-time match; context or independent events are needed.',
        measurements=wrist))


if __name__=='__main__': run()
