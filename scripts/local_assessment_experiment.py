"""A2/A3 frozen local-reporting study; no production defaults or model training."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import subprocess
import shutil
import numpy as np
from taichi_motion.alignment import segment_motion as sm
from taichi_motion.alignment.local_feedback import report_local, event_metrics
from taichi_motion.alignment.reference_feedback_study import align_pair, deviation_inputs, COMPONENTS
from scripts.reference_relative_assessment import read_clip, window, models, INPUTS, MODEL_ROOT
from scripts.local_assessment_controls import specs, make_case

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/local_assessment/20261030'
BULK=ROOT/'outputs/local_assessment/20261030'
OLD=ROOT/'reports/reference_feedback/20261028_v3'
MAPS=('baseline','arm_excluded','tcc_seed0','tcc_seed1','tcc_seed2')
STAGES={'development':[('20231124_1334',.25),('20231124_1334',.65)],
        'reserved':[(r,.4) for r in ('20231124_1355','20231124_1340','20231124_1346')]}
SOURCES=[Path(__file__),ROOT/'scripts/local_assessment_controls.py',
         ROOT/'src/taichi_motion/alignment/local_feedback.py']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
def csvout(p,rows):
    if not rows: p.write_text('',encoding='utf-8'); return
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def csvread(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def source_hashes():
    paths=SOURCES+list(INPUTS.values())+list((ROOT/'src/taichi_motion/alignment').glob('*.py'))
    paths += [ROOT/'src/taichi_motion/analysis/motion_features.py']
    paths += [p for p in MODEL_ROOT.glob('seed*/*') if p.is_file()]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}

def truth_events(t,delta,threshold,start,end):
    """Native midpoint bins, strict threshold, no bridging unknown observations."""
    events=[];run=None
    for i,value in enumerate(delta):
        a=max(start,float(t[i] if i==0 else (t[i-1]+t[i])/2))
        b=min(end,float(t[i] if i==len(t)-1 else (t[i]+t[i+1])/2))
        sign='positive' if value>threshold else 'negative' if value < -threshold else None
        if not np.isfinite(value) or b<=a:sign=None
        if sign and run and run['direction']==sign and abs(run['end']-a)<1e-8:
            run['end']=b
        else:
            if run:events.append(run)
            run=dict(start=a,end=b,direction=sign) if sign else None
    if run:events.append(run)
    return events

def report_component(times,measurements,diag,cuts,component,start,end,width):
    idx,axis,threshold=COMPONENTS[component]
    return report_local(times,{k:-m.residual[:,idx,axis] for k,m in measurements.items()},
        {k:m.valid[:,idx] for k,m in measurements.items()},
        {k:m.edges[:,idx] for k,m in measurements.items()},
        {k:m.mapped for k,m in measurements.items()},
        {k:diag[k].get('backward_join_spans',[]) for k in measurements},
        start,end,threshold,window=width,min_duration=.6)

def score_known_support(pred,truth,known,start,end):
    clipped=[]
    for event in pred:
        for span in known:
            a=max(event['start'],span['start'],start);b=min(event['end'],span['end'],end)
            if b>a:clipped.append(dict(start=a,end=b,direction=event['direction']))
    metrics=event_metrics(clipped,truth,start,end)
    original=event_metrics(pred,[],start,end)
    metrics.update(original_predicted_count=len(pred),
        prediction_unknown_seconds=original['predicted_seconds']-metrics['predicted_seconds'],
        truth_known_seconds=sum(max(0.,min(s['end'],end)-max(s['start'],start)) for s in known))
    return metrics

def whole_events(result,start,end):
    w=result['whole']
    return [dict(start=start,end=end,direction=w['direction'])] if w['status'] in ('persistent_under_this_map','stable_under_tested_maps') else []

def control_stage(stage, replay=False):
    if stage=='development':
        OUT.mkdir(parents=True,exist_ok=True)
        if replay:
            prior=json.loads((OUT/'predeclared.json').read_text())
            changed={k for k,v in prior['source_hashes'].items() if source_hashes().get(k)!=v}
            assert changed <= {'scripts/local_assessment_experiment.py','src/taichi_motion/alignment/local_feedback.py'}, changed
            old_packets={p['case_id']:p['files'] for p in json.loads((OUT/'development_bulk_manifest.json').read_text())}
            archive=BULK/'development_before_support_fix';archive.mkdir(exist_ok=False)
            for p in OUT.glob('development*'):shutil.copy2(p,archive/p.name)
            shutil.copy2(OUT/'predeclared.json',archive/'predeclared.json')
        else:
            assert not (OUT/'development_metrics.csv').exists(),'development already exists'
        save(OUT/'predeclared.json',dict(stage_sources=STAGES,candidates=[1.,2.,3.],primary=2.,minimum_episode=.6,
            iou_threshold=.3,ramps=.2,hz=5,gates=dict(event_recall=.8,true_duration_recovery=.5,
            target_false_duration_rate=.02,negative_false_duration_rate=.005,outlier_target_events=0),
            note='Engineering budgets; pose windows previously examined, not participant holdout; selection from known-map controls only',
            specs={s:specs(s) for s in STAGES},source_hashes=source_hashes()))
        widths=[1.,2.,3.]
    else:
        frozen=json.loads((OUT/'frozen_protocol.json').read_text())
        assert frozen['source_hashes']==source_hashes(),'source/input changed after freeze'
        assert frozen['selected_window'] is not None,'no candidate passed development'
        assert not (OUT/'reserved_metrics.csv').exists()
        widths=[frozen['selected_window']]
    encoders=None if replay else models();rows=[];geometry=[];packets=[]
    for rid,fraction in STAGES[stage]:
        source=window(read_clip(rid),fraction)
        ref=deviation_inputs(source)
        for spec in specs(stage):
            case_id=f"{stage}_{rid}_{fraction}_{spec['id']}"
            packet=BULK/stage/case_id
            if not replay:packet.mkdir(parents=True,exist_ok=False)
            case=make_case(source,spec)
            if replay:
                for name in ('maps.npz','diagnostics.json','control.json'):
                    assert sha(packet/name)==old_packets[case_id][name]
                with np.load(packet/'maps.npz') as data:
                    times=data['times'].copy();maps={k:data[k].copy() for k in MAPS}
                diag=json.loads((packet/'diagnostics.json').read_text())
                shutil.copy2(packet/'reports.json',packet/'reports_before_support_fix.json')
            else:
                seq,maps,diag=align_pair(source,case['query'],encoders)
                times=seq.seconds
                if spec['family']=='wrong_map':
                    maps={k:np.clip(v+2.,0,case['query'].seconds[-1]) for k,v in maps.items()}
                for name in maps:
                    diag[name]['backward_join_spans']+=case['hazards']
            cuts=case['cuts']
            known=np.interp(times,source.seconds,case['known_query_times'])
            if not replay:
                np.savez_compressed(packet/'maps.npz',times=times,known=known,**maps)
                save(packet/'diagnostics.json',diag)
                save(packet/'control.json',dict(spec=spec,physical_spans=case['physical_spans'],cuts=cuts,
                    target_component=case['target_component'],note=case['note']))
            q=deviation_inputs(case['query']);truth=deviation_inputs(case['truth_query'])
            scope=np.searchsorted(cuts[1:-1],times,side='right')
            families={'known':{'known':sm.measure(ref,q,times,known,scope)},
                      'estimated':{k:sm.measure(ref,q,times,v,scope) for k,v in maps.items()}}
            gold=sm.measure(ref,truth,times,known,scope)
            native_diff=sm.feature_values(truth)-sm.feature_values(ref)
            detail=[]
            for component,(idx,axis,threshold) in COMPONENTS.items():
                for parent,(start,end) in enumerate(zip(cuts[:-1],cuts[1:])):
                    events=truth_events(source.seconds,native_diff[:,idx,axis],threshold,start,end)
                    known_spans=truth_events(source.seconds,np.where(np.isfinite(native_diff[:,idx,axis]),1.,np.nan),.5,start,end)
                    for family,measurements in families.items():
                        diagnosis=diag if family=='estimated' else {'known':{'backward_join_spans':case['hazards']}}
                        for width in widths:
                            result=report_component(times,measurements,diagnosis,cuts,component,start,end,width)
                            identity=dict(case_id=case_id,source=rid,fraction=fraction,family=spec['family'],
                                target=component==case['target_component'],component=component,parent=parent,
                                start=start,end=end,mapping_family=family,window=width)
                            for mode,pred in [('local',result['episodes']),('whole',whole_events(result,start,end))]:
                                metrics=score_known_support(pred,events,known_spans,start,end)
                                metrics.pop('matches',None)
                                lo=start+width/2-.1 if mode=='local' else start
                                hi=end-width/2+.1 if mode=='local' else end
                                metrics['eligible_negative_seconds']=sum(max(0.,min(s['end'],hi)-max(s['start'],lo)) for s in known_spans)
                                rows.append(dict(**identity,mode=mode,**metrics,
                                    boundary_seconds=sum(c['bin_end']-c['bin_start'] for c in result['centers'] if c['status']=='boundary_excluded') if mode=='local' else 0.,
                                    withheld_seconds=sum(c['bin_end']-c['bin_start'] for c in result['centers'] if c['status'] not in ('persistent_under_this_map','stable_under_tested_maps','no_persistent_direction','boundary_excluded')) if mode=='local' else (end-start if result['whole']['status'] not in ('persistent_under_this_map','stable_under_tested_maps','no_persistent_direction') else 0.),
                                    parent_status=result['whole']['status']))
                            detail.append(dict(**identity,truth_events=events,report=result))
                    for name,m in families['estimated'].items():
                        good=m.valid[:,idx]&gold.valid[:,idx]&(times>=start)&(times<=end)
                        err=np.abs(m.residual[:,idx,axis]-gold.residual[:,idx,axis])
                        effect=good & (np.abs(gold.residual[:,idx,axis])>threshold)
                        geometry.append(dict(case_id=case_id,component=component,parent=parent,mapping=name,
                            common_samples=int(good.sum()),difference_mae=float(np.mean(err[good])) if good.any() else None,
                            clock_mae=float(np.mean(np.abs(m.mapped[good]-known[good]))) if good.any() else None,
                            effect_common_samples=int(effect.sum()),
                            effect_difference_mae=float(np.mean(err[effect])) if effect.any() else None,
                            effect_clock_mae=float(np.mean(np.abs(m.mapped[effect]-known[effect]))) if effect.any() else None))
            save(packet/'reports.json',detail)
            packets.append(dict(case_id=case_id,files={p.name:sha(p) for p in packet.iterdir() if p.is_file()}))
            print(case_id,flush=True)
    csvout(OUT/f'{stage}_metrics.csv',rows);csvout(OUT/f'{stage}_preservation.csv',geometry)
    save(OUT/f'{stage}_bulk_manifest.json',packets)
    save(OUT/f'{stage}_complete.json',dict(cases=len(packets),rows=len(rows),source_hashes=source_hashes()))

def freeze():
    assert not (OUT/'frozen_protocol.json').exists(),'already frozen'
    pre=json.loads((OUT/'predeclared.json').read_text())
    assert pre['source_hashes']==source_hashes()
    rows=csvread(OUT/'development_metrics.csv')
    results=[]
    for width in pre['candidates']:
        base=[r for r in rows if r['mapping_family']=='known' and r['mode']=='local' and float(r['window'])==width]
        positive=[r for r in base if r['family'] in ('elbow','wrist_y') and r['target']=='True']
        negative=[r for r in base if r['family'] in ('identity','timing_only')]
        outlier=[r for r in base if r['family']=='outlier' and r['target']=='True']
        sums=lambda rs,key:sum(float(r[key] or 0) for r in rs)
        recall=sums(positive,'matched')/max(sums(positive,'true_count'),1)
        recovery=sums(positive,'intersection_seconds')/max(sums(positive,'true_seconds'),1e-9)
        false=sums(positive,'false_seconds')/sums(positive,'eligible_negative_seconds')
        neg=sums(negative,'false_seconds')/sums(negative,'eligible_negative_seconds')
        events=sums(outlier,'predicted_count')
        passed=recall>=.8 and recovery>=.5 and false<=.02 and neg<=.005 and events==0
        results.append(dict(window=width,event_recall=recall,true_duration_recovery=recovery,false_rate=false,
                            negative_false_rate=neg,outlier_target_events=events,passed=passed))
    passing=[r for r in results if r['passed']]
    selected=next((r['window'] for r in passing if r['window']==2.),None)
    if selected is None and passing:
        selected=sorted(passing,key=lambda r:(r['false_rate'],-r['true_duration_recovery'],abs(r['window']-2.)))[0]['window']
    save(OUT/'frozen_protocol.json',dict(**{k:v for k,v in pre.items() if k!='source_hashes'},
        source_hashes=source_hashes(),selected_window=selected,development_screen=results,
        development_metrics_sha256=sha(OUT/'development_metrics.csv'),
        base_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip()))
    print(json.dumps(results,indent=2));print('selected',selected)

def real_stage():
    frozen=json.loads((OUT/'frozen_protocol.json').read_text())
    assert frozen['source_hashes']==source_hashes()
    assert (OUT/'reserved_complete.json').exists()
    assert not (OUT/'real_components.csv').exists()
    width=frozen['selected_window'];old=csvread(OLD/'real/measurements.csv')
    identities=sorted({(r['case_id'],r['reference_id'],r['query_id']) for r in old})
    bulkhash=json.loads((OLD/'bulk_manifest.json').read_text());rows=[];episodes=[];centers=[];whole_replay=0
    for case,rid,qid in identities:
        packet=ROOT/'outputs/reference_feedback/20261028_v3/real'/case
        for name in ('maps.npz','diagnostics.json'):
            assert sha(packet/name)==bulkhash[f'real/{case}/{name}']
        with np.load(packet/'maps.npz') as d:
            times=d['times'].copy();maps={k:d[k].copy() for k in MAPS}
        diag=json.loads((packet/'diagnostics.json').read_text());cuts=diag['baseline']['reference_cuts']
        scope=np.searchsorted(cuts[1:-1],times,side='right')
        ref,query=deviation_inputs(read_clip(rid)),deviation_inputs(read_clip(qid))
        measured={k:sm.measure(ref,query,times,v,scope) for k,v in maps.items()}
        details=[]
        for segment,(start,end) in enumerate(zip(cuts[:-1],cuts[1:])):
            if end-start<2:continue
            for component in COMPONENTS:
                result=report_component(times,measured,diag,cuts,component,start,end,width)
                original=next(r for r in old if r['case_id']==case and int(r['segment'])==segment and r['component']==component)
                assert result['whole']['status']==original['status'],(case,segment,component)
                whole_replay+=1
                identity=dict(case_id=case,reference_id=rid,query_id=qid,segment=segment,component=component,start=start,end=end)
                counts=Counter(c['status'] for c in result['centers'])
                rows.append(dict(**identity,whole_status=result['whole']['status'],episodes=len(result['episodes']),
                    emitted_seconds=sum(e['duration'] for e in result['episodes']),
                    boundary_seconds=sum(c['bin_end']-c['bin_start'] for c in result['centers'] if c['status']=='boundary_excluded'),
                    invalid_seconds=sum(c['bin_end']-c['bin_start'] for c in result['centers'] if c['status']=='invalid_correspondence'),
                    sensitive_seconds=sum(c['bin_end']-c['bin_start'] for c in result['centers'] if c['status']=='alignment_sensitive'),
                    insufficient_seconds=sum(c['bin_end']-c['bin_start'] for c in result['centers'] if c['status'] in ('insufficient_observations','missing_center')),
                    mixed_seconds=sum(c['bin_end']-c['bin_start'] for c in result['centers'] if c['status']=='no_persistent_direction'),
                    short_candidate_seconds=sum(c['bin_end']-c['bin_start'] for c in result['centers'] if c['episode_status']=='short_candidate')))
                for episode in result['episodes']:episodes.append(dict(**identity,**{f'episode_{k}':v for k,v in episode.items()}))
                for c in result['centers']:
                    centers.append(dict(**identity,**{k:v for k,v in c.items() if k!='per_map'}))
                details.append(dict(**identity,report=result))
        save(BULK/'real'/f'{case}.json',details)
        print(case,flush=True)
    csvout(OUT/'real_components.csv',rows);csvout(OUT/'real_episodes.csv',episodes);csvout(OUT/'real_centers.csv',centers)
    save(OUT/'real_complete.json',dict(whole_replayed=whole_replay,component_intervals=len(rows),
        emitted_episodes=len(episodes),intervals_with_episodes=sum(r['episodes']>0 for r in rows),
        emitted_component_seconds=sum(r['emitted_seconds'] for r in rows),
        denominator_component_seconds=sum(r['end']-r['start'] for r in rows),
        note='Descriptive reporting eligibility only; not accuracy, independent events or established reliable feedback',
        bulk_hashes={p.relative_to(BULK).as_posix():sha(p) for p in (BULK/'real').glob('*.json')}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','development_replay','freeze','reserved','real'])
    args=p.parse_args()
    if args.stage in STAGES:control_stage(args.stage)
    elif args.stage=='development_replay':control_stage('development',replay=True)
    elif args.stage=='freeze':freeze()
    else:real_stage()
