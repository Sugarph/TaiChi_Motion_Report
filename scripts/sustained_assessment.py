"""Prospective sustained-event study; no production reporter changes."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts import probe_local_assessment as p

OUT=p.ROOT/'reports/sustained_assessment/20261106'
BULK=p.ROOT/'outputs/sustained_assessment/20261106'
PLAN=p.ROOT/'docs/weeks/2026-11-06_assessment-s3/freeze_plan.md'


def sustained_events(events, known):
    """Group known same-sign native spans; keep actual active time separate."""
    events=sorted(events,key=lambda e:e['start'])
    groups=[]
    for i,e in enumerate(events):
        if not np.isfinite([e['start'],e['end']]).all() or e['end']<=e['start']:
            raise ValueError('invalid event bounds')
        if i and e['start'] < events[i-1]['end']-1e-9:
            raise ValueError('overlapping events')
        if e['direction'] not in ('positive','negative'):
            raise ValueError('invalid direction')
        merge=False
        if groups:
            last=groups[-1];gap=e['start']-last['end']
            cursor=last['end']
            for span in sorted(known,key=lambda s:s['start']):
                if span['start'] <= cursor+1e-9 and span['end']>cursor:
                    cursor=span['end']
            merge=(e['direction']==last['direction'] and gap<=.2+1e-9
                   and cursor>=e['start']-1e-9)
        if merge:
            last['end']=e['end'];last['active_seconds']+=e['end']-e['start']
            last['native_events']+=1
        else:
            groups.append(dict(start=e['start'],end=e['end'],direction=e['direction'],
                               active_seconds=e['end']-e['start'],native_events=1))
    result=[]
    for g in groups:
        duration=g['end']-g['start']
        if g['active_seconds']>=.6-1e-9 and g['active_seconds']/duration>=.8-1e-9:
            result.append(dict(**g,gap_seconds=duration-g['active_seconds']))
    return result


def specs():
    result=[]
    for family,magnitude in [('elbow',12.),('wrist_y',.12)]:
        for duration in (.4,.8,2.,4.):
            for sign in (-1,1):
                result.append(dict(id=f'{family}_{duration}_{sign}',family=family,
                                   duration=duration,amount=sign*magnitude))
    for family in ('identity','timing_only','opposing_elbow','missing_during',
                   'boundary_elbow','backward_join'):
        result.append(dict(id=family,family=family,duration=4.,amount=12.))
    for duration in (.2,.5):
        result.append(dict(id=f'outlier_{duration}',family='outlier',duration=duration,amount=.5))
    return result


def sources():
    hashes=p.source_hashes()
    for path in [Path(__file__),PLAN]:hashes[path.relative_to(p.ROOT).as_posix()]=p.old.sha(path)
    return hashes


def predeclare():
    assert not (OUT/'protocol.json').exists()
    p.check_protocol()
    ranges=[]
    for rid in ['20231124_1355','20231124_1340','20231124_1346']:
        clip=p.old.read_clip(rid)
        fresh=p.old.window(clip,.58)
        lo,hi=[float(x)/1e9 for x in fresh.timestamps_ns[[0,-1]]]
        for fraction in (.4,.75):
            prior=p.old.window(clip,fraction)
            a,b=[float(x)/1e9 for x in prior.timestamps_ns[[0,-1]]]
            assert min(hi,b)<=max(lo,a),(rid,fraction,'window overlap')
        ranges.append(dict(source=rid,fraction=.58,absolute_start=lo,absolute_end=hi))
    p.save(OUT/'protocol.json',dict(source_hashes=sources(),windows=ranges,specs=specs(),
        gap=.2,minimum_active=.6,occupancy=.8,widths=[1.,2.],clock_offset=.5,
        note='Prospective engineering endpoint; seen recordings, supplied clocks, no participant validation'))
    print('Declared',len(specs())*3,'cases; windows disjoint')


def run():
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert protocol['source_hashes']==sources()
    assert not (OUT/'complete.json').exists()
    rows=[];manifest=[]
    for source_spec in protocol['windows']:
        rid=source_spec['source'];source=p.old.window(p.old.read_clip(rid),.58)
        ref=p.old.deviation_inputs(source)
        times=np.arange(0,source.seconds[-1]+1e-8,.2)
        for spec in protocol['specs']:
            cid=f'{rid}_{spec["id"]}';case=p.old.make_case(source,spec)
            q=p.old.deviation_inputs(case['query']);truth_input=p.old.deviation_inputs(case['truth_query'])
            delta=p.sm.feature_values(truth_input)-p.sm.feature_values(ref)
            cuts=case['cuts'];scope=np.searchsorted(cuts[1:-1],times,side='right')
            clock=np.interp(times,source.seconds,case['known_query_times'])
            details=[]
            for family,mapped in [('known',clock),('supplied_offset',clock+.5)]:
                measured={'clock':p.sm.measure(ref,q,times,mapped,scope)}
                diag={'clock':{'backward_join_spans':case['hazards']}}
                for component,(idx,axis,threshold) in p.old.COMPONENTS.items():
                    for parent,(start,end) in enumerate(zip(cuts[:-1],cuts[1:])):
                        native=p.old.truth_events(source.seconds,delta[:,idx,axis],threshold,start,end)
                        known=p.old.truth_events(source.seconds,np.where(np.isfinite(delta[:,idx,axis]),1.,np.nan),.5,start,end)
                        sustained=sustained_events(native,known)
                        for width in (1.,2.):
                            report=p.old.report_component(times,measured,diag,cuts,component,start,end,width)
                            raw=p.old.score_known_support(report['episodes'],native,known,start,end);raw.pop('matches')
                            event=p.old.score_known_support(report['episodes'],sustained,known,start,end)
                            active=sum(e['active_seconds'] for e in sustained)
                            ident=dict(case_id=cid,source=rid,family=spec['family'],target=component==case['target_component'],
                                component=component,parent=parent,start=start,end=end,mapping_family=family,window=width)
                            rows.append(dict(**ident,**raw,eligible_component_seconds=p.eligible_seconds(report['centers'],known),
                                sustained_true_count=event['true_count'],sustained_matched=event['matched'],
                                sustained_extra=event['extra'],sustained_active_seconds=active,
                                sustained_gap_seconds=sum(e['gap_seconds'] for e in sustained),
                                discarded_native_events=len(native)-sum(e['native_events'] for e in sustained),
                                discarded_native_seconds=raw['true_seconds']-active))
                            details.append(dict(**ident,native_truth=native,sustained_truth=sustained,report=report))
            dest=BULK/f'{cid}.json';assert not dest.exists();p.save(dest,details)
            manifest.append(dict(path=dest.relative_to(p.ROOT).as_posix(),sha256=p.old.sha(dest)))
            rows.extend([])
            print(cid,flush=True)
    p.old.csvout(OUT/'metrics.csv',rows)
    p.save(OUT/'complete.json',dict(cases=len(manifest),rows=len(rows),bulk=manifest))
    summarize(rows)


def summarize(rows=None):
    if rows is None:rows=p.old.csvread(OUT/'metrics.csv')
    result=[]
    for width in (1.,2.):
        for mapping in ('known','supplied_offset'):
            for category in ('target','negative','outlier','structural'):
                base=[r for r in rows if float(r['window'])==width and r['mapping_family']==mapping]
                def select(r):
                    target=str(r['target']).lower()=='true';f=r['family']
                    return {'target':target and f in ('elbow','wrist_y'),
                        'negative':f in ('identity','timing_only'),
                        'outlier':target and f=='outlier',
                        'structural':target and f in ('opposing_elbow','missing_during','boundary_elbow','backward_join')}[category]
                rs=[r for r in base if select(r)]
                fields=('true_count','matched','true_seconds','intersection_seconds','false_seconds',
                    'predicted_count','sustained_true_count','sustained_matched','sustained_extra',
                    'sustained_active_seconds','sustained_gap_seconds','discarded_native_events',
                    'discarded_native_seconds','eligible_component_seconds','prediction_unknown_seconds')
                total={k:sum(float(r[k]) for r in rs) for k in fields}
                def ratio(a,b):return total[a]/total[b] if total[b] else None
                result.append(dict(window=width,mapping_family=mapping,category=category,**total,
                    native_recall=ratio('matched','true_count'),sustained_recall=ratio('sustained_matched','sustained_true_count'),
                    native_recovery=ratio('intersection_seconds','true_seconds'),native_false_rate=ratio('false_seconds','eligible_component_seconds')))
    p.old.csvout(OUT/'summary.csv',result)
    screens=[]
    for width in (1.,2.):
        get=lambda c:next(r for r in result if r['window']==width and r['mapping_family']=='known' and r['category']==c)
        t,n,o=get('target'),get('negative'),get('outlier')
        gates=dict(sustained_recall=t['sustained_recall'] is not None and t['sustained_recall']>=.8,
            native_recovery=t['native_recovery']>=.5,native_false=t['native_false_rate']<=.02,
            negative_false=n['native_false_rate']<=.005,outliers=o['predicted_count']==0)
        screens.append(dict(window=width,gates=gates,passed=all(gates.values())))
    p.save(OUT/'screens.json',screens);print(json.dumps(screens))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['predeclare','run','summarize'])
    globals()[parser.parse_args().stage]()
