"""Post-run summaries/accounting only; never selects or changes frozen parameters."""
from pathlib import Path
from collections import Counter
import json
import subprocess
import numpy as np
from scripts import local_assessment_experiment as run
from taichi_motion.alignment import segment_motion as sm

OUT=run.OUT
B=run.ROOT/'reports/local_assessment_review/20261029_Kritsanapon'
A0=run.ROOT/'reports/local_assessment_review/20261029_A0'

def total(rows,key):return sum(float(r[key] or 0) for r in rows)
def ratio(a,b):return a/b if b else None

def correct_control_denominators():
    corrected=[];sources={};case_cache={}
    for stage in ('development','reserved'):
        rows=run.csvread(OUT/f'{stage}_metrics.csv')
        for row in rows:
            cid=row['case_id'];component=row['component'];start=float(row['start']);end=float(row['end'])
            if cid not in case_cache:
                packet=run.BULK/stage/cid;meta=json.loads((packet/'control.json').read_text())
                key=(row['source'],float(row['fraction']))
                if key not in sources:sources[key]=run.window(run.read_clip(key[0]),key[1])
                source=sources[key];case=run.make_case(source,meta['spec'])
                delta=sm.feature_values(run.deviation_inputs(case['truth_query']))-sm.feature_values(run.deviation_inputs(source))
                with np.load(packet/'maps.npz') as z:t=z['times'].copy()
                case_cache[cid]=(source.seconds,delta,t)
            native,delta,t=case_cache[cid];idx,axis,_=run.COMPONENTS[component]
            known=run.truth_events(native,np.where(np.isfinite(delta[:,idx,axis]),1.,np.nan),.5,start,end)
            exact=0.
            if row['mode']=='whole':
                exact=sum(s['end']-s['start'] for s in known)
            else:
                width=float(row['window'])
                for i in np.flatnonzero((t>=start-1e-9)&(t<=end+1e-9)&(t-width/2>=start-1e-9)&(t+width/2<=end+1e-9)):
                    a=max(start,float((t[i-1]+t[i])/2 if i else t[i]-.1))
                    b=min(end,float((t[i]+t[i+1])/2 if i<len(t)-1 else t[i]+.1))
                    exact+=sum(max(0.,min(b,s['end'])-max(a,s['start'])) for s in known)
            corrected.append(dict(stage=stage,**row,exact_eligible_negative_seconds=exact))
    run.csvout(OUT/'control_metrics_accounted.csv',corrected)
    return corrected

def aggregate(rows):
    summaries=[]
    for stage in ('development','reserved'):
        for width in sorted({float(r['window']) for r in rows if r['stage']==stage}):
            for fam in ('known','estimated'):
                for mode in ('local','whole'):
                    base=[r for r in rows if r['stage']==stage and float(r['window'])==width and r['mapping_family']==fam and r['mode']==mode]
                    selections={'target_effects':[r for r in base if r['target']=='True' and r['family'] in ('elbow','wrist_y')],
                        'identity_timing_all_components':[r for r in base if r['family'] in ('identity','timing_only')],
                        'outlier_target':[r for r in base if r['family']=='outlier' and r['target']=='True'],
                        'wrong_map_all_components':[r for r in base if r['family']=='wrong_map'],
                        'opposing_target':[r for r in base if r['family']=='opposing_elbow' and r['target']=='True']}
                    for category,subset in selections.items():
                        truth=total(subset,'true_seconds');denom=total(subset,'exact_eligible_negative_seconds')
                        summaries.append(dict(stage=stage,window=width,mapping_family=fam,mode=mode,category=category,
                            cases=len({r['case_id'] for r in subset}),component_parent_rows=len(subset),
                            true_events=total(subset,'true_count'),predicted_events=total(subset,'predicted_count'),
                            matched_events=total(subset,'matched'),extra_events=total(subset,'extra'),
                            event_recall=ratio(total(subset,'matched'),total(subset,'true_count')),
                            event_precision=ratio(total(subset,'matched'),total(subset,'predicted_count')),
                            matched_onset_mae=ratio(sum(float(r['onset_mae'] or 0)*float(r['matched']) for r in subset),total(subset,'matched')),
                            matched_end_mae=ratio(sum(float(r['end_mae'] or 0)*float(r['matched']) for r in subset),total(subset,'matched')),
                            true_seconds=truth,recovered_seconds=total(subset,'intersection_seconds'),
                            true_duration_recovery=ratio(total(subset,'intersection_seconds'),truth),
                            false_seconds=total(subset,'false_seconds'),eligible_negative_seconds=denom,
                            false_duration_rate=ratio(total(subset,'false_seconds'),denom),
                            extra_events_per_minute=ratio(total(subset,'extra')*60,denom),
                            withheld_seconds=total(subset,'withheld_seconds'),boundary_seconds=total(subset,'boundary_seconds'),
                            unknown_prediction_seconds=total(subset,'prediction_unknown_seconds')))
    run.csvout(OUT/'control_summary.csv',summaries)
    return summaries

def real_accounting():
    rows=run.csvread(OUT/'real_components.csv');out=[]
    fields=['emitted_seconds','boundary_seconds','invalid_seconds','sensitive_seconds','insufficient_seconds','mixed_seconds','short_candidate_seconds']
    for r in rows:
        remainder=float(r['end'])-float(r['start'])-sum(float(r[k]) for k in fields)
        assert remainder>=-1e-8
        out.append(dict(**r,unrepresented_boundary_seconds=max(0.,remainder),
            total_boundary_seconds=float(r['boundary_seconds'])+max(0.,remainder)))
    run.csvout(OUT/'real_time_accounting.csv',out)
    return out

def b_integration():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    components=run.csvread(OUT/'real_components.csv')
    centers=run.csvread(OUT/'real_centers.csv')
    episodes=run.csvread(OUT/'real_episodes.csv')
    cases=run.csvread(A0/'cases.csv');b1=run.csvread(B/'b1_pose_review.csv');b2=run.csvread(B/'b2_candidate_comparison.csv')
    summary=[];evidence=[];plots=OUT/'case_plots';plots.mkdir(exist_ok=True)
    for case in cases:
        cid=case['case_id'];start=float(case['reference_target_start_seconds']);end=float(case['reference_target_end_seconds'])
        g=next(r for r in components if r['reference_id']==case['reference_id'] and r['query_id']==case['query_id'] and r['component']==case['component'] and abs(float(r['start'])-start)<1e-6)
        c=[r for r in centers if all(r[k]==g[k] for k in ('case_id','segment','component'))]
        e=[r for r in episodes if all(r[k]==g[k] for k in ('case_id','segment','component'))]
        observations=[r for r in b1 if r['case_id']==cid]
        comparisons=[r for r in b2 if r['case_id']==cid]
        summary.append(dict(review_case=cid,**g,b1_rows=len(observations),
            broad_compatible=sum(r['comparison_status']=='compatible' for r in comparisons),
            broad_undecidable=sum(r['comparison_status']=='undecidable' for r in comparisons),
            interpretation='eligibility only; B evidence remains approximate, broad and partly assistant-interpreted'))
        for obs in observations:
            a,b=float(obs['start_seconds']),float(obs['end_seconds'])
            evidence.append(dict(**obs,reference_target_overlap_seconds=max(0.,min(b,end)-max(a,start)) if obs['side']=='reference' else '',
                application='Qualitative context only; do not mask data or infer detector accuracy. Read observation for secondary-joint/context qualifications.'))
        details=json.loads((run.BULK/'real'/f"{g['case_id']}.json").read_text())
        report=next(x['report'] for x in details if x['segment']==int(g['segment']) and x['component']==g['component'])
        fig,axes=plt.subplots(2,1,figsize=(11,5.4),sharex=True,layout='constrained',height_ratios=[3,1])
        for name in run.MAPS:
            vals=[];times=[]
            for x in report['centers']:
                m=next((v for v in x['per_map'] if v['map_name']==name),None)
                times.append(x['time']);vals.append(m['signed_mean'] if m and m['signed_mean'] is not None else np.nan)
            axes[0].plot(times,vals,label=name,linewidth=1)
        th=run.COMPONENTS[g['component']][2]
        axes[0].axhspan(-th,th,color='gray',alpha=.15)
        unit='degrees' if 'elbow' in g['component'] else 'body units'
        axes[0].set_ylabel(f'2 s window signed mean ({unit})\nquery minus reference')
        axes[0].legend(fontsize=8,ncol=3)
        colors={'boundary_excluded':'lightgray','invalid_correspondence':'red','alignment_sensitive':'orange',
                'insufficient_observations':'purple','missing_center':'purple','no_persistent_direction':'#dddddd'}
        for x in report['centers']:
            color='green' if x['episode_status']=='emitted' else '#9ad69a' if x['episode_status']=='short_candidate' else colors.get(x['status'],'gray')
            axes[1].axvspan(x['bin_start'],x['bin_end'],color=color,alpha=.75)
        axes[1].set_yticks([]);axes[1].set_xlabel('Original reference seconds')
        axes[1].set_ylabel('Green: emitted\norange: sensitivity\nred: raw hazard')
        fig.suptitle(f"{cid} / {g['component']} / {len(e)} episode(s) / B2: {comparisons[0]['comparison_status']}\nDescriptive only; B1 concerns stay separate from algorithm eligibility",fontsize=10)
        fig.savefig(plots/f'{cid}.png',dpi=140);plt.close(fig)
    run.csvout(OUT/'b_review_integration.csv',summary);run.csvout(OUT/'b1_context.csv',evidence)
    return summary

def main():
    frozen=json.loads((OUT/'frozen_protocol.json').read_text())
    assert frozen['source_hashes']==run.source_hashes()
    rows=correct_control_denominators();summary=aggregate(rows);real=real_accounting();b=b_integration()
    cols=['emitted_seconds','total_boundary_seconds','invalid_seconds','sensitive_seconds','insufficient_seconds','mixed_seconds','short_candidate_seconds']
    duration=sum(float(r['end'])-float(r['start']) for r in real)
    counts={k:sum(float(r[k]) for r in real) for k in cols}
    assert abs(sum(counts.values())-duration)<1e-7
    t=np.arange(0,12.01,.2);delta=np.sin(np.pi*(t+2))-np.sin(np.pi*t)
    run.save(OUT/'periodic_ambiguity_probe.json',dict(type='analytic unit probe only, not an empirical matrix case',
        wrong_clock_seconds=2.,max_absolute_residual=float(np.max(np.abs(delta))),
        limitation='A repeated phase can have no visible residual despite wrong correspondence; reporting cannot resolve it.'))
    legacy=run.ROOT/'scripts/reference_relative_assessment.py'
    old=subprocess.check_output(['git','show','47387e3:scripts/reference_relative_assessment.py'],cwd=run.ROOT)
    assert old.replace(b'\r\n',b'\n')==legacy.read_bytes().replace(b'\r\n',b'\n')
    run.save(OUT/'accounting_supplement.json',dict(
        report_source_sha256=run.sha(Path(__file__)),frozen_protocol_sha256=run.sha(OUT/'frozen_protocol.json'),
        omitted_import_supplement=dict(path='scripts/reference_relative_assessment.py',sha256=run.sha(legacy),base_identical='47387e3'),
        real_component_seconds=duration,real_partition=counts,
        unrepresented_boundary_seconds=sum(float(r['unrepresented_boundary_seconds']) for r in real),
        explanation='Preserve original exports; add off-grid boundary remainder as unassessed and use actual admitted center-bin unions for control denominators. Counts, source, predictions and frozen parameters unchanged.',
        limitations=['Preservation CSV is joint-valid-sample MAE, not duration-weighted continuous-support error.',
                     'Truth unknown clipping may split predictions; original counts retained. Current controls have zero unknown predicted time.',
                     'B review supports broad context, not exact episode correspondence.']))
    print(json.dumps(counts,indent=2))
    for r in summary:
        if r['stage']=='reserved' and r['window']==2. and r['mapping_family']=='estimated' and r['mode']=='local':
            print(r)
    print('B cases',[(r['review_case'],r['episodes'],r['broad_compatible'],r['broad_undecidable']) for r in b])

if __name__=='__main__':main()
