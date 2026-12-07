"""Post-run aggregation/figures; does not change or select assessment rules."""
from collections import defaultdict
import json
import numpy as np
from scripts import probe_local_assessment as p


def ratio(a,b):
    return a/b if b else None


def summarize(rows):
    keys=['true_count','matched','predicted_count','extra','true_seconds','intersection_seconds',
          'false_seconds','eligible_component_seconds','common_eligible_seconds','common_false_seconds',
          'common_recovered_seconds','common_true_seconds','withheld_seconds','boundary_seconds',
          'prediction_unknown_seconds','short_candidate_seconds']
    s={k:sum(float(r[k] or 0) for r in rows) for k in keys}
    return dict(cases=len({r['case_id'] for r in rows}),component_parent_rows=len(rows),**s,
                event_recall=ratio(s['matched'],s['true_count']),
                event_precision=ratio(s['matched'],s['predicted_count']),
                true_duration_recovery=ratio(s['intersection_seconds'],s['true_seconds']),
                false_duration_rate=ratio(s['false_seconds'],s['eligible_component_seconds']),
                common_false_duration_rate=ratio(s['common_false_seconds'],s['common_eligible_seconds']),
                common_duration_recovery=ratio(s['common_recovered_seconds'],s['common_true_seconds']),
                extra_per_truth=ratio(s['extra'],s['true_count']),
                onset_mae=ratio(sum(float(r['onset_mae'] or 0)*float(r['matched']) for r in rows),s['matched']),
                end_mae=ratio(sum(float(r['end_mae'] or 0)*float(r['matched']) for r in rows),s['matched']))


def category(r,name):
    target=str(r['target']).lower()=='true'
    return {'target_effects':target and r['family'] in ('elbow','wrist_y'),
            'identity_timing_all_components':r['family'] in ('identity','timing_only'),
            'wrong_map_all_components':r['family']=='wrong_map',
            'outlier_target':target and r['family']=='outlier',
            'opposing_target':target and r['family']=='opposing_elbow',
            'missing_target':target and r['family'].startswith('missing_'),
            'boundary_target':target and r['family']=='boundary_elbow',
            'join_target':target and r['family']=='backward_join'}[name]


def summaries():
    rows=p.old.csvread(p.OUT/'regression_metrics.csv')+p.old.csvread(p.OUT/'extension_metrics.csv')
    out=[]
    for stage in ['development','reserved','extension']:
        for width in (1.,2.):
            for mapping in ['known','estimated']:
                base=[r for r in rows if r['stage']==stage and float(r['window'])==width and r['mapping_family']==mapping]
                for name in ['target_effects','identity_timing_all_components','wrong_map_all_components',
                             'outlier_target','opposing_target','missing_target','boundary_target','join_target']:
                    out.append(dict(stage=stage,window=width,mapping_family=mapping,category=name,
                                    **summarize([r for r in base if category(r,name)])))
    p.old.csvout(p.OUT/'control_summary.csv',out)
    faults=p.old.csvread(p.OUT/'fault_metrics.csv');fout=[]
    for kind,amount in sorted({(r['clock_kind'],float(r['clock_amount'])) for r in faults}):
        for width in (1.,2.):
            for mapping in ['supplied','perturb_guard']:
                base=[r for r in faults if r['clock_kind']==kind and float(r['clock_amount'])==amount
                      and float(r['window'])==width and r['mapping_family']==mapping]
                for name in ['target_effects','identity_timing_all_components']:
                    fout.append(dict(clock_kind=kind,clock_amount=amount,window=width,mapping_family=mapping,
                                     category=name,**summarize([r for r in base if category(r,name)])))
    p.old.csvout(p.OUT/'fault_summary.csv',fout)
    screens=[]
    for mapping in ['known','estimated']:
        def get(w,c):return next(r for r in out if r['stage']=='extension' and r['window']==w
                                and r['mapping_family']==mapping and r['category']==c)
        short,base=get(1.,'target_effects'),get(2.,'target_effects')
        neg,outlier=get(1.,'identity_timing_all_components'),get(1.,'outlier_target')
        criteria=dict(recall=short['event_recall']>=.8,recovery=short['true_duration_recovery']>=.5,
            false_time=short['false_duration_rate']<=.02,negative_false=neg['false_duration_rate']<=.005,
            outlier=outlier['predicted_count']==0,recall_gain=short['event_recall']-base['event_recall']>=.05,
            false_rate_increase=short['false_duration_rate']-base['false_duration_rate']<=.005,
            extra=short['extra_per_truth']<=.1)
        screens.append(dict(mapping_family=mapping,criteria=criteria,passed=all(criteria.values())))
    guards=[]
    for width in (1.,2.):
        def pooled(mapping,correct):
            base=[r for r in faults if r['mapping_family']==mapping and float(r['window'])==width
                  and (r['clock_kind']=='correct')==correct]
            name='target_effects' if correct else 'identity_timing_all_components'
            return summarize([r for r in base if category(r,name)])
        plain_bad,guard_bad=pooled('supplied',False),pooled('perturb_guard',False)
        plain_good,guard_good=pooled('supplied',True),pooled('perturb_guard',True)
        reduction=1-guard_bad['false_seconds']/plain_bad['false_seconds']
        retention=guard_good['intersection_seconds']/plain_good['intersection_seconds']
        guards.append(dict(window=width,plain_wrong_false_seconds=plain_bad['false_seconds'],
            guarded_wrong_false_seconds=guard_bad['false_seconds'],false_time_reduction=reduction,
            plain_correct_recovered_seconds=plain_good['intersection_seconds'],
            guarded_correct_recovered_seconds=guard_good['intersection_seconds'],
            correct_recovery_retention=retention,passed=reduction>=.5 and retention>=.9))
    p.save(p.OUT/'screens.json',dict(reporting=screens,perturbation_guard=guards,
        interpretation='engineering screens only; no automatic promotion or real accuracy claim'))
    print(json.dumps(dict(reporting=screens,guard=guards),indent=2))
    return out,fout


def diagnose_new_misses():
    rows=[]
    for path in sorted((p.BULK/'extension').glob('*/reports.json')):
        for d in json.loads(path.read_text()):
            if not d['target'] or d['family'] not in ('elbow','wrist_y','opposing_elbow'):
                continue
            for r in p.diagnose_events(d['report'],d['truth_events'],d['start'],d['end'],d['window']):
                rows.append(dict(case_id=d['case_id'],family=d['family'],component=d['component'],
                                 mapping_family=d['mapping_family'],window=d['window'],**r))
    p.old.csvout(p.OUT/'extension_event_diagnosis.csv',rows)


def map_audit():
    rows=[]
    for packet in sorted((p.BULK/'extension').iterdir()):
        spec=json.loads((packet/'control.json').read_text())['spec']
        with np.load(packet/'maps.npz') as z:
            for name in p.old.MAPS:
                valid=np.isfinite(z[name]) & np.isfinite(z['known'])
                error=np.abs(z[name][valid]-z['known'][valid])
                rows.append(dict(case_id=packet.name,family=spec['family'],map=name,
                    valid_samples=int(valid.sum()),clock_mae=float(error.mean()) if len(error) else None,
                    clock_max=float(error.max()) if len(error) else None,
                    exactly_equal=bool(np.array_equal(z[name],z['known'],equal_nan=True))))
    p.old.csvout(p.OUT/'extension_map_audit.csv',rows)


def posthoc_duration_diagnosis():
    """Descriptive stratification only; retain original all-event screen."""
    groups=defaultdict(list);misses=[]
    for stage in ['regression','extension']:
        for path in sorted((p.BULK/stage).glob('*/reports.json') if stage=='extension'
                           else (p.BULK/stage).glob('*.json')):
            for d in json.loads(path.read_text()):
                if not d['target'] or d['family'] not in ['elbow','wrist_y'] or d['mapping_family']!='known':continue
                if stage=='regression' and d['stage']!='reserved':continue
                truth=d['truth_events'];pred=d['report']['episodes']
                matched={m['true_index'] for m in p.old.event_metrics(pred,truth,d['start'],d['end'])['matches']}
                for i,event in enumerate(truth):
                    length=event['end']-event['start']
                    band='under_0.18_s' if length<.18-1e-9 else ('0.18_to_under_0.6_s' if length<.6-1e-9 else 'at_least_0.6_s')
                    groups[stage,d['window'],d['component'],band].append(i in matched)
                    if i in matched:continue
                    overlaps=[]
                    for q in pred:
                        overlap=max(0.,min(q['end'],event['end'])-max(q['start'],event['start']))
                        if q['direction']==event['direction']:
                            overlaps.append(overlap/(q['end']-q['start']+length-overlap))
                    best=max(overlaps,default=0.)
                    misses.append(dict(stage=stage,case_id=d['case_id'],window=d['window'],
                        component=d['component'],truth_index=i,truth_seconds=length,duration_band=band,
                        best_same_sign_iou=best,has_eligible_competing_prediction=best>=.3-1e-9))
    p.old.csvout(p.OUT/'posthoc_duration_strata.csv',[
        dict(stage=k[0],window=k[1],component=k[2],duration_band=k[3],events=len(v),matched=sum(v),
             recall=sum(v)/len(v)) for k,v in sorted(groups.items())])
    p.old.csvout(p.OUT/'posthoc_missed_event_detail.csv',misses)
    p.save(p.OUT/'posthoc_diagnosis_note.json',dict(
        role='Post-outcome explanatory stratification; no altered truth, thresholds, predictions or primary gate',
        theoretical_minimum_truth_seconds=.6*.3,
        explanation='With predictions at least 0.6 s and IoU at least 0.3, a fully contained truth event shorter than 0.18 s cannot match. Applies to unclipped target episodes on known support.',
        new_one_second_controls='Existing helper uses rectangular interventions below 2 s; 3/5 s controls use 0.2 s ramps.'))


def figures(control):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=p.OUT/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,metric,title in zip(axes,['event_recall','true_duration_recovery'],['Event recall','True-duration recovery']):
        for j,width in enumerate((2.,1.)):
            values=[next(r[metric]*100 for r in control if r['stage']==s and r['window']==width
                         and r['mapping_family']=='estimated' and r['category']=='target_effects')
                    for s in ['reserved','extension']]
            ax.bar(np.arange(2)+j*.32,values,.3,label=f'{width:g} s')
        ax.set_xticks([.16,1.16],['Historical regression','New synthetic windows'])
        ax.set_ylim(0,105);ax.set_ylabel('%');ax.set_title(title);ax.legend()
        if metric=='event_recall':ax.axhline(80,color='gray',ls=':',lw=1)
    fig.suptitle('Fixed reporters; estimated-map target subsets only')
    fig.tight_layout();fig.savefig(out/'reporting_comparison.png',dpi=170);plt.close(fig)

    # Show all eight preselected examples, including those with no output.
    cases=p.old.csvread(p.ROOT/'reports/local_assessment_review/20261029_A0/cases.csv')
    integration=[]
    cache={}
    for case in cases:
        cid=f"{case['pair_id']}_{case['reference_id']}_to_{case['query_id']}" if 'pair_id' in case else None
        if cid not in cache:
            candidates=list((p.BULK/'real').glob(f"*_{case['reference_id']}_to_{case['query_id']}.json"))
            assert len(candidates)==1
            cid=candidates[0].stem
            cache[cid]=json.loads(candidates[0].read_text())
        start=float(case['reference_target_start_seconds'])
        ds=[d for d in cache[cid] if d['component']==case['component'] and abs(d['start']-start)<1e-6]
        fig,axes=plt.subplots(2,1,figsize=(11,5.5),sharex=True)
        limits=[]
        for ax,width in zip(axes,[2.,1.]):
            d=next(d for d in ds if d['window']==width);cs=d['report']['centers']
            for m in p.old.MAPS:
                vals=[next((s['signed_mean'] for s in c['per_map'] if s['map_name']==m),None) for c in cs]
                ax.plot([c['time'] for c in cs],vals,lw=1,label=m)
            threshold=p.old.COMPONENTS[d['component']][2]
            ax.axhline(threshold,color='gray',ls=':');ax.axhline(-threshold,color='gray',ls=':')
            for e in d['report']['episodes']:ax.axvspan(e['start'],e['end'],alpha=.2,color='green')
            ax.set_title(f"{width:g} s window: {len(d['report']['episodes'])} candidate episodes")
            ax.set_ylabel('degrees' if 'elbow' in d['component'] else 'body units')
            limits.append(ax.get_ylim())
            integration.append(dict(review_case=case['case_id'],case_id=cid,component=d['component'],
                                    segment=d['segment'],window=width,episodes=len(d['report']['episodes']),
                                    seconds=sum(e['duration'] for e in d['report']['episodes'])))
        for ax in axes:ax.set_ylim(min(x[0] for x in limits),max(x[1] for x in limits))
        axes[0].legend(fontsize=7,ncol=5);axes[1].set_xlabel('Reference seconds')
        fig.suptitle(f"{case['case_id']} {case['component']}: window means; green = candidate, not validated error")
        fig.tight_layout();fig.savefig(out/f"{case['case_id']}.png",dpi=150);plt.close(fig)
    p.old.csvout(p.OUT/'review_case_comparison.csv',integration)

    # Diagnosis timelines are saved-report evidence, not fabricated geometry.
    diagnosis=p.old.csvread(p.OUT/'diagnosis.csv')
    ids=[]
    for family in ['elbow','wrist_y','opposing_elbow']:
        rows=[r for r in diagnosis if r['mapping_family']=='known' and r['family']==family and r['matched']=='False']
        if rows:ids.append(max(rows,key=lambda r:float(r['truth_seconds'])))
    for index,r in enumerate(ids,1):
        details=json.loads((p.BULK/'regression'/f"{r['case_id']}.json").read_text())
        ds=[d for d in details if d['component']==r['component'] and d['mapping_family']=='known' and d['parent']==int(r['parent'])]
        fig,ax=plt.subplots(figsize=(10,2.8))
        for event in ds[0]['truth_events']:
            ax.broken_barh([(event['start'],event['end']-event['start'])],(2.6,.4),facecolors='black' if event['direction']=='positive' else 'gray')
        for y,width,color in [(1.6,2.,'#d98324'),(.6,1.,'#16827b')]:
            d=next(d for d in ds if d['window']==width)
            for event in d['report']['episodes']:
                ax.broken_barh([(event['start'],event['end']-event['start'])],(y,.4),facecolors=color)
        ax.set_yticks([.8,1.8,2.8],['1 s reporter','2 s reporter','Native truth'])
        ax.set_xlim(7,17);ax.set_xlabel('Source-window seconds')
        ax.set_title(f"Historical {r['family']} — {r['source']}; truth fragments and reported spans")
        fig.tight_layout();fig.savefig(out/f'diagnosis_{index}.png',dpi=170);plt.close(fig)


def verify():
    protocol=p.check_protocol()
    for name,digest in protocol['protected_inputs'].items():assert p.old.sha(p.ROOT/name)==digest,name
    bulk_count=0
    for stage in ['regression','fault','real']:
        complete=json.loads((p.OUT/f'{stage}_complete.json').read_text())
        for r in complete['bulk']:
            assert p.old.sha(p.ROOT/r['path'])==r['sha256'];bulk_count+=1
    complete=json.loads((p.OUT/'extension_complete.json').read_text())
    for packet in complete['bulk']:
        for name,digest in packet['files'].items():
            assert p.old.sha(p.BULK/'extension'/packet['case_id']/name)==digest;bulk_count+=1
    real=p.old.csvread(p.OUT/'real_metrics.csv')
    summary=[]
    for width in (1.,2.):
        rs=[r for r in real if float(r['window'])==width]
        seconds=sum(float(r['end'])-float(r['start']) for r in rs)
        fields=[k for k in rs[0] if k.endswith('_seconds')]
        sums={k:sum(float(r[k]) for r in rs) for k in fields}
        assert abs(sum(sums.values())-seconds)<1e-7
        summary.append(dict(window=width,component_intervals=len(rs),episodes=sum(int(r['episodes']) for r in rs),
            intervals_with_episodes=sum(int(r['episodes'])>0 for r in rs),total_component_seconds=seconds,**sums))
    p.old.csvout(p.OUT/'real_summary.csv',summary)
    p.save(p.OUT/'verification.json',dict(protected_files=len(protocol['protected_inputs']),bulk_files=bulk_count,
        frozen_sources_unchanged=True,real_partition_verified=True,
        report_script_sha256=p.old.sha(__file__),note='Integrity and accounting checks, not scientific accuracy'))
    print('Verified protected files',len(protocol['protected_inputs']),'bulk',bulk_count)


def main():
    p.check_protocol()
    control,_=summaries()
    diagnose_new_misses();map_audit();posthoc_duration_diagnosis();figures(control);verify()


if __name__=='__main__':main()
