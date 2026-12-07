"""Research-only local source validity; frozen measurements/maps remain unchanged."""
import argparse,json
from pathlib import Path
import numpy as np
from scripts import continuity_audit as a
from taichi_motion.analysis.motion_features import read_variant_frames
p=a.p
OUT=p.ROOT/'reports/source_validity/20261106'
PLAN=p.ROOT/'docs/weeks/2026-11-06_assessment-s3/source_validity_plan.md'


def native_bounds(masked,interpolated,smoothed):
    raw=np.asarray(masked,bool);interp=np.asarray(interpolated,bool);smooth=np.asarray(smoothed,bool)
    if raw.ndim!=2 or interp.shape!=raw.shape or smooth.shape!=raw.shape:raise ValueError('shape mismatch')
    n,j=raw.shape;low=np.tile(np.arange(n)[:,None],(1,j));high=low.copy()
    filled=interp & ~raw
    for i,k in zip(*np.where(filled)):
        if i==0 or i==n-1 or not raw[i-1,k] or not raw[i+1,k]:raise ValueError('unsupported interpolation')
        low[i,k]=i-1;high[i,k]=i+1
    lo=np.full(n,-1,int);hi=lo.copy()
    for i in range(n):
        joints=np.flatnonzero(smooth[i])
        if not len(joints):continue
        if i<4 or i+4>=n or not interp[i-4:i+5,joints].all():raise ValueError('unsupported smoothing')
        lo[i]=low[i-4:i+5,joints].min();hi[i]=high[i-4:i+5,joints].max()
    return lo,hi


def support_status(t,lo,hi,wanted,cuts):
    wanted=np.asarray(wanted,float)
    if not len(wanted) or not np.isfinite(wanted).all():return 'unknown'
    start,end=wanted.min(),wanted.max()
    if start<t[0]-1e-8 or end>t[-1]+1e-8:return 'unknown'
    left=max(0,np.searchsorted(t,start+1e-9,side='right')-1)
    right=min(len(t)-1,np.searchsorted(t,end-1e-9,side='left'))
    low=lo[left:right+1];high=hi[left:right+1]
    if not len(low) or np.any(low<0):return 'unknown'
    return 'cut' if any(low.min()<cut<=high.max() for cut in cuts) else 'clear'


def dependencies():
    result={};summary=[]
    for rid,path in p.old.INPUTS.items():
        variants={}
        for variant in ('masked_image','interpolated_image','smoothed_image_w9'):
            frames,ns,xy,available,space=read_variant_frames(path,variant=variant)
            assert np.array_equal(frames,np.arange(len(frames)))
            variants[variant]=np.isfinite(xy).all(axis=2)
        assert np.allclose(np.diff(ns),50_000_000)
        lo,hi=native_bounds(*[variants[k] for k in ('masked_image','interpolated_image','smoothed_image_w9')])
        result[rid]=dict(times=(ns-ns[0])/1e9,lo=lo,hi=hi)
        summary.append(dict(recording=rid,frames=len(frames),filled_coordinates=int(np.sum(variants['interpolated_image'] & ~variants['masked_image'])),
                            valid_support_frames=int(np.sum(lo>=0)),max_raw_support_span_frames=int((hi-lo).max())))
    return result,summary


def hashes():
    files=[Path(__file__),PLAN,a.OUT/'reviewed_candidates.csv',p.ROOT/'scripts/continuity_audit.py']
    files += [p.ROOT/'src/taichi_motion/motion'/x for x in ('cleaning.py','normalization.py','conditioning.py')]
    h=p.source_hashes();h.update({x.relative_to(p.ROOT).as_posix():p.old.sha(x) for x in files});return h


def predeclare():
    assert not (OUT/'protocol.json').exists()
    p.save(OUT/'protocol.json',dict(source_hashes=hashes(),policy='native-support-union-w9-v1',scenarios=['confirmed','expanded'],
        scope='Research postprocessor, current normalized local measurements conditional on fixed S3/maps; not global repair'))


def run():
    protocol=json.loads((OUT/'protocol.json').read_text());assert protocol['source_hashes']==hashes()
    assert not (OUT/'complete.json').exists()
    deps,native_summary=dependencies();reviewed=p.old.csvread(a.OUT/'reviewed_candidates.csv')
    rows=[];native_rows=[];centers_out=[];retained_out=[];protected={}
    for scenario,classes in [('confirmed',{'confirmed'}),('expanded',{'confirmed','uncertain'})]:
        cuts={rid:[int(r['frame']) for r in reviewed if r['recording']==rid and r['classification'] in classes] for rid in a.RIDS}
        for rid,d in deps.items():
            n=len(d['lo']);bad=np.array([low>=0 and any(low<c<=high for c in cuts[rid]) for low,high in zip(d['lo'],d['hi'])])
            derivative=np.zeros(n,bool)
            derivative[1:-1]=bad[:-2]|bad[1:-1]|bad[2:]
            native_rows.append(dict(scenario=scenario,recording=rid,pose_cut_dependency_frames=int(bad.sum()),
                                   derivative_cut_dependency_frames=int(derivative.sum()),
                                   note='Conservative native support; derivative counts only local dependency, not all S3 changes'))
        for path in sorted((p.BULK/'real').glob('*.json')):
            protected[path.relative_to(p.ROOT).as_posix()]=p.old.sha(path);details=json.loads(path.read_text())
            cid=details[0]['case_id'];rid=details[0]['reference_id'];qid=details[0]['query_id']
            mp=p.ROOT/'outputs/reference_feedback/20261028_v3/real'/cid/'maps.npz';protected[mp.relative_to(p.ROOT).as_posix()]=p.old.sha(mp)
            with np.load(mp) as z:t=z['times'].copy();maps={k:z[k].copy() for k in p.old.MAPS}
            cache={}
            for d in details:
                cs=d['report']['centers'];width=d['window'];remove=[];states=[];direct=[]
                for c in cs:
                    if c['status']=='boundary_excluded':state='boundary';old=False
                    else:
                        key=(width,c['time'])
                        if key not in cache:
                            start=c['time']-width/2;end=c['time']+width/2
                            left=max(0,np.searchsorted(t,start,side='right')-1);right=min(len(t),np.searchsorted(t,end,side='left')+1)
                            rd=deps[rid];qd=deps[qid]
                            checks=[support_status(rd['times'],rd['lo'],rd['hi'],t[left:right],cuts[rid])]
                            checks += [support_status(qd['times'],qd['lo'],qd['hi'],m[left:right],cuts[qid]) for m in maps.values()]
                            state='cut' if 'cut' in checks else ('unknown' if 'unknown' in checks else 'clear')
                            old=any(any(a.exposed(t,m,start,end,[x/20 for x in cuts[rid]],[x/20 for x in cuts[qid]])) for m in maps.values())
                            assert not old or state in ('cut','unknown'),(cid,key)
                            cache[key]=(state,old)
                        state,old=cache[key]
                    remove.append(state in ('cut','unknown'));states.append(state);direct.append(old)
                    centers_out.append(dict(scenario=scenario,case_id=cid,segment=d['segment'],component=d['component'],window=width,
                        time=c['time'],bin_start=c['bin_start'],bin_end=c['bin_end'],source_status=state,original_status=c['status'],
                        original_episode_status=c['episode_status'],direct_cut_exposure=old))
                retained=a.retained_runs(cs,remove);old_retained=a.retained_runs(cs,direct)
                emitted=sum(c['bin_end']-c['bin_start'] for c in cs if c['episode_status']=='emitted')
                lost=sum(c['bin_end']-c['bin_start'] for c,drop in zip(cs,remove) if drop and c['episode_status']=='emitted')
                retained_s=sum(e['end']-e['start'] for e in retained)
                unknown_s=sum(c['bin_end']-c['bin_start'] for c,s in zip(cs,states) if s=='unknown' and c['episode_status']=='emitted')
                cut_s=sum(c['bin_end']-c['bin_start'] for c,s in zip(cs,states) if s=='cut' and c['episode_status']=='emitted')
                for e in retained:
                    contributing=[c for c in cs if c['bin_start']>=e['start']-1e-8 and c['bin_end']<=e['end']+1e-8]
                    assert all(not drop for c,drop in zip(cs,remove) if c in contributing)
                    retained_out.append(dict(scenario=scenario,case_id=cid,segment=d['segment'],component=d['component'],window=width,**e,
                        signed_mean_min=min(c['signed_mean_min'] for c in contributing),signed_mean_max=max(c['signed_mean_max'] for c in contributing),
                        source_status='no_audited_cut_in_local_support',matching_status='unchanged_tested_map_agreement_not_ground_truth'))
                rows.append(dict(scenario=scenario,case_id=cid,segment=d['segment'],component=d['component'],window=width,
                    parent_exposed=any(remove),original_seconds=emitted,original_episodes=len(d['report']['episodes']),
                    direct_only_retained_seconds=sum(e['end']-e['start'] for e in old_retained),
                    source_cut_removed_seconds=cut_s,source_unknown_removed_seconds=unknown_s,retained_seconds=retained_s,
                    retained_episodes=len(retained),fragmentation_loss_seconds=max(0.,emitted-lost-retained_s)))
                assert abs(emitted-cut_s-unknown_s-retained_s-rows[-1]['fragmentation_loss_seconds'])<1e-7
    p.old.csvout(OUT/'native_dependency.csv',native_rows);p.old.csvout(OUT/'native_input_summary.csv',native_summary)
    p.old.csvout(OUT/'center_validity.csv',centers_out);p.old.csvout(OUT/'component_impact.csv',rows);p.old.csvout(OUT/'retained_episodes.csv',retained_out)
    summary=[]
    for scenario in ('confirmed','expanded'):
        for width in (1.,2.):
            rs=[r for r in rows if r['scenario']==scenario and r['window']==width]
            keys=['original_seconds','original_episodes','direct_only_retained_seconds','source_cut_removed_seconds','source_unknown_removed_seconds','retained_seconds','retained_episodes','fragmentation_loss_seconds']
            summary.append(dict(scenario=scenario,window=width,exposed_component_intervals=sum(r['parent_exposed'] for r in rs),
                exposed_parents=len({(r['case_id'],r['segment']) for r in rs if r['parent_exposed']}),**{k:sum(r[k] for r in rs) for k in keys}))
    p.old.csvout(OUT/'summary.csv',summary)
    for n,h in protected.items():assert p.old.sha(p.ROOT/n)==h
    p.save(OUT/'complete.json',dict(protected=protected,component_rows=len(rows),center_rows=len(centers_out),
        no_new_acceptance=True,retained_center_values_unchanged=True,duration_conservation=True))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['predeclare','run']);globals()[parser.parse_args().stage]()
