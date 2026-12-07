"""Exposure accounting on immutable saved maps/reports; no new alignment."""
import json
from collections import defaultdict
import numpy as np
from scripts import continuity_audit as a
p=a.p


def main():
    reviewed=p.old.csvread(a.OUT/'reviewed_candidates.csv');rows=[];maprows=[];reviewrows=[];protected={}
    for scenario,classes in [('confirmed',{'confirmed'}),('expanded',{'confirmed','uncertain'})]:
        cuts={rid:[float(r['seconds']) for r in reviewed if r['recording']==rid and r['classification'] in classes] for rid in a.RIDS}
        for path in sorted((p.BULK/'real').glob('*.json')):
            protected[path.relative_to(p.ROOT).as_posix()]=p.old.sha(path)
            details=json.loads(path.read_text());cid=details[0]['case_id'];rid=details[0]['reference_id'];qid=details[0]['query_id']
            mp=p.ROOT/'outputs/reference_feedback/20261028_v3/real'/cid/'maps.npz'
            protected[mp.relative_to(p.ROOT).as_posix()]=p.old.sha(mp)
            with np.load(mp) as z:t=z['times'].copy();maps={k:z[k].copy() for k in p.old.MAPS}
            for d in details:
                width=d['window'];cs=d['report']['centers'];remove=[];refs=[];queries=[]
                for c in cs:
                    ref=False;query=False
                    if c['status']!='boundary_excluded':
                        for m in maps.values():
                            r,q=a.exposed(t,m,c['time']-width/2,c['time']+width/2,cuts[rid],cuts[qid]);ref|=r;query|=q
                    refs.append(ref);queries.append(query);remove.append(ref or query)
                emitted=sum(c['bin_end']-c['bin_start'] for c in cs if c['episode_status']=='emitted')
                direct=sum(c['bin_end']-c['bin_start'] for c,drop in zip(cs,remove) if drop and c['episode_status']=='emitted')
                remain=a.retained_runs(cs,remove);retained=sum(e['end']-e['start'] for e in remain)
                touched=sum(any(drop and min(e['end'],c['bin_end'])>max(e['start'],c['bin_start'])+1e-9 for c,drop in zip(cs,remove)) for e in d['report']['episodes'])
                rows.append(dict(scenario=scenario,case_id=cid,reference_id=rid,query_id=qid,segment=d['segment'],component=d['component'],window=width,
                    start=d['start'],end=d['end'],parent_exposed=any(remove),
                    reference_exposed_seconds=sum(c['bin_end']-c['bin_start'] for c,r in zip(cs,refs) if r),
                    query_exposed_seconds=sum(c['bin_end']-c['bin_start'] for c,q in zip(cs,queries) if q),
                    union_exposed_seconds=sum(c['bin_end']-c['bin_start'] for c,r in zip(cs,remove) if r),
                    original_episodes=len(d['report']['episodes']),exposed_episodes=touched,original_emitted_seconds=emitted,
                    directly_exposed_emitted_seconds=direct,retained_episodes=len(remain),retained_seconds=retained,
                    fragmentation_loss_seconds=max(0.,emitted-direct-retained)))
            for name,m in maps.items():
                near=np.array([any(t[i]-.5<=cut<=t[i+1]+.5 for cut in cuts[rid]) for i in range(len(t)-1)])
                step=np.abs(np.diff(m));finite=np.isfinite(step)
                crossed=np.array([any(min(m[i],m[i+1])<=cut<=max(m[i],m[i+1]) for cut in cuts[qid]) if finite[i] else False for i in range(len(t)-1)])
                for region,mask in [('near_reference_cut',near&finite),('away_from_reference_cut',~near&finite)]:
                    values=step[mask]
                    maprows.append(dict(scenario=scenario,case_id=cid,method=name,region=region,steps=int(mask.sum()),
                        query_step_median=float(np.median(values)) if len(values) else None,
                        query_step_p95=float(np.percentile(values,95)) if len(values) else None,
                        query_cut_crossing_steps=int(np.sum(crossed&mask)),
                        note='Absolute query-clock step per reference-grid step; not true speed or alignment error'))
            for case in p.old.csvread(p.ROOT/'reports/sustained_assessment/20261106/review_manifest.csv'):
                if case['reference_id']!=rid or case['query_id']!=qid:continue
                start=float(case['reference_start']);end=float(case['reference_end']);qstart=float(case['proposed_query_start']);qend=float(case['proposed_query_end'])
                reviewrows.append(dict(scenario=scenario,case_id=case['case_id'],reference_id=rid,query_id=qid,
                    reference_target_cuts=';'.join(str(c) for c in cuts[rid] if start<=c<=end),
                    query_context_cuts=';'.join(str(c) for c in cuts[qid] if qstart<=c<=qend),
                    note='Context overlap is not proof the mapped event crosses a cut'))
    example_rows=[]
    for c in p.old.csvread(p.ROOT/'reports/sustained_assessment/20261106/review_manifest.csv'):
        for r in rows:
            if (r['reference_id']==c['reference_id'] and r['query_id']==c['query_id'] and r['component']==c['component']
                and abs(r['start']-float(c['reference_start']))<1e-6 and abs(r['end']-float(c['reference_end']))<1e-6):
                example_rows.append(dict(review_case=c['case_id'],**r))
    assert len(example_rows)==32,len(example_rows)
    p.old.csvout(a.OUT/'review_assessment_exposure.csv',example_rows)
    p.old.csvout(a.OUT/'assessment_exposure.csv',rows);p.old.csvout(a.OUT/'mapping_steps.csv',maprows);p.old.csvout(a.OUT/'review_case_exposure.csv',reviewrows)
    summary=[]
    for scenario in ('confirmed','expanded'):
        for width in (1.,2.):
            rs=[r for r in rows if r['scenario']==scenario and r['window']==width]
            fields=['reference_exposed_seconds','query_exposed_seconds','union_exposed_seconds','original_episodes','exposed_episodes',
                'original_emitted_seconds','directly_exposed_emitted_seconds','retained_episodes','retained_seconds','fragmentation_loss_seconds']
            sums={k:sum(r[k] for r in rs) for k in fields}
            summary.append(dict(scenario=scenario,window=width,component_intervals=len(rs),
                exposed_component_intervals=sum(r['parent_exposed'] for r in rs),
                exposed_parents=len({(r['case_id'],r['segment']) for r in rs if r['parent_exposed']}),
                total_component_seconds=sum(r['end']-r['start'] for r in rs),**sums))
            assert abs(sums['original_emitted_seconds']-sums['directly_exposed_emitted_seconds']-sums['retained_seconds']-sums['fragmentation_loss_seconds'])<1e-7
    p.old.csvout(a.OUT/'assessment_summary.csv',summary)
    windows=[]
    for rid,fraction,role in [('20231124_1334',.25,'old_development'),('20231124_1334',.65,'old_development')]+[(rid,f,role) for rid in a.RIDS[1:] for f,role in [(.4,'old_reserved'),(.75,'extension'),(.58,'sustained')]]:
        clip=p.old.read_clip(rid);w=p.old.window(clip,fraction)
        start=float(w.timestamps_ns[0]-clip.timestamps_ns[0])/1e9;end=float(w.timestamps_ns[-1]-clip.timestamps_ns[0])/1e9
        matches=[r for r in reviewed if r['recording']==rid and start<=float(r['seconds'])<=end and r['classification'] in ('confirmed','uncertain')]
        windows.append(dict(recording=rid,fraction=fraction,role=role,start=start,end=end,
            confirmed_cuts=';'.join(r['seconds'] for r in matches if r['classification']=='confirmed'),
            uncertain_cuts=';'.join(r['seconds'] for r in matches if r['classification']=='uncertain')))
    p.old.csvout(a.OUT/'synthetic_window_exposure.csv',windows)
    for name,h in protected.items():assert p.old.sha(p.ROOT/name)==h
    p.save(a.OUT/'impact_verification.json',dict(protected=protected,impact_script_sha256=p.old.sha(__file__),
        classified_candidates_sha256=p.old.sha(a.OUT/'reviewed_candidates.csv'),
        accounting_verified=True,note='Exposure and withholding sensitivity, not measured causal errors. No original results changed.'))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
