"""2026-11-06 assessment probes. Separate outputs; frozen sources stay untouched."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import numpy as np

from scripts import local_assessment_experiment as old
from taichi_motion.alignment import segment_motion as sm

ROOT = old.ROOT
OUT = ROOT / 'reports/assessment_probe/20261106'
BULK = ROOT / 'outputs/assessment_probe/20261106'
ACCEPTED = {'persistent_under_this_map', 'stable_under_tested_maps'}


def save(path, value):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=convert)+'\n',
                    encoding='utf-8', newline='\n')


def eligible_seconds(centers, known):
    return sum(max(0., min(c['bin_end'], s['end'])-max(c['bin_start'], s['start']))
               for c in centers if c['status'] != 'boundary_excluded' for s in known)


def diagnose_events(report, truth, start, end, width):
    matches = old.event_metrics(report['episodes'], truth, start, end)['matches']
    matched = {m['true_index'] for m in matches}
    rows = []
    for i, event in enumerate(truth):
        a, b = event['start'], event['end']
        statuses = Counter()
        for c in report['centers']:
            overlap = max(0., min(b, c['bin_end'])-max(a, c['bin_start']))
            statuses[c['status']] += overlap
        overlap_pred = any(e['direction'] == event['direction'] and
                           min(b, e['end']) > max(a, e['start']) for e in report['episodes'])
        rows.append(dict(truth_index=i, truth_start=a, truth_end=b,
                         truth_seconds=b-a, direction=event['direction'], matched=i in matched,
                         shorter_than_minimum_episode=b-a < .6-1e-9,
                         shorter_than_window=b-a < width-1e-9,
                         has_same_sign_prediction_overlap=overlap_pred,
                         neighboring_opposite_truth=any(e['direction'] != event['direction'] and
                             e['end'] >= a-width/2 and e['start'] <= b+width/2 for e in truth),
                         boundary_seconds=statuses['boundary_excluded'],
                         no_persistent_direction_seconds=statuses['no_persistent_direction'],
                         sensitive_seconds=statuses['alignment_sensitive'],
                         invalid_seconds=statuses['invalid_correspondence'],
                         missing_seconds=statuses['missing_center']+statuses['insufficient_observations'],
                         accepted_seconds=sum(statuses[k] for k in ACCEPTED),
                         short_candidate_seconds=sum(max(0., min(b, c['bin_end'])-max(a, c['bin_start']))
                             for c in report['centers'] if c['episode_status'] == 'short_candidate')))
    return rows


def controlled_clock(t, end, kind, amount):
    t = np.asarray(t, float)
    if kind == 'correct':
        return t.copy()
    if kind == 'offset':
        return t+amount
    if kind == 'drift':
        return t+amount*t/end
    raise ValueError('unknown clock probe')


def clock_sanity(t, mapped):
    slopes = np.diff(mapped)/np.diff(t)
    finite = slopes[np.isfinite(slopes)]
    return dict(positive_step_fraction=float(np.mean(finite > 0)) if len(finite) else None,
                median_speed_ratio=float(np.median(finite)) if len(finite) else None)


def diagnosis():
    assert not (OUT/'diagnosis.csv').exists(), 'diagnosis already saved'
    OUT.mkdir(parents=True, exist_ok=True)
    rows, hashes = [], {}
    for p in sorted((old.BULK/'reserved').glob('*/reports.json')):
        hashes[p.relative_to(ROOT).as_posix()] = old.sha(p)
        for d in json.loads(p.read_text()):
            if not d['target'] or d['family'] not in ('elbow', 'wrist_y', 'opposing_elbow'):
                continue
            identity = {k: d[k] for k in ('case_id','source','family','component','parent','mapping_family','window')}
            for row in diagnose_events(d['report'], d['truth_events'], d['start'], d['end'], d['window']):
                rows.append(dict(**identity, **row))
    old.csvout(OUT/'diagnosis.csv', rows)
    result = {}
    for category, families in [('target', ('elbow','wrist_y')), ('opposing', ('opposing_elbow',))]:
        r = [x for x in rows if x['mapping_family']=='known' and x['family'] in families]
        missed = [x for x in r if not x['matched']]
        result[category] = dict(events=len(r), matched=len(r)-len(missed), missed=len(missed),
            missed_shorter_than_minimum=sum(x['shorter_than_minimum_episode'] for x in missed),
            missed_shorter_than_window=sum(x['shorter_than_window'] for x in missed),
            missed_with_prediction_overlap=sum(x['has_same_sign_prediction_overlap'] for x in missed),
            missed_with_short_candidates=sum(x['short_candidate_seconds']>0 for x in missed),
            missed_with_boundary=sum(x['boundary_seconds']>0 for x in missed),
            missed_with_mixed=sum(x['no_persistent_direction_seconds']>0 for x in missed),
            missed_truth_durations=[round(x['truth_seconds'],6) for x in missed])
    save(OUT/'diagnosis_summary.json', result)
    save(OUT/'diagnosis_inputs.json', hashes)
    print(json.dumps(result, indent=2))


def intersect_spans(left, right):
    return [dict(start=max(a['start'], b['start']), end=min(a['end'], b['end']))
            for a in left for b in right if min(a['end'], b['end']) > max(a['start'], b['start'])]


def admitted_spans(report):
    return [dict(start=c['bin_start'], end=c['bin_end']) for c in report['centers']
            if c['status'] != 'boundary_excluded' and c['bin_end'] > c['bin_start']]


def clip_truth(events, spans):
    return [dict(**s, direction=e['direction']) for e in events
            for s in intersect_spans([e], spans)]


def source_hashes():
    result = old.source_hashes()
    for p in [Path(__file__), ROOT/'scripts/reference_relative_assessment.py',
              ROOT/'docs/weeks/2026-11-06_assessment-s3/assessment_probe_protocol.md']:
        result[p.relative_to(ROOT).as_posix()] = old.sha(p)
    return result


def predeclare():
    assert not (OUT/'protocol.json').exists(), 'already predeclared'
    frozen = json.loads((old.OUT/'frozen_protocol.json').read_text())
    for name, digest in frozen['source_hashes'].items():
        assert old.sha(ROOT/name) == digest, name
    inputs = {}
    for stage in ('development','reserved'):
        for packet in json.loads((old.OUT/f'{stage}_bulk_manifest.json').read_text()):
            for name, digest in packet['files'].items():
                path = old.BULK/stage/packet['case_id']/name
                assert old.sha(path) == digest, str(path)
                inputs[path.relative_to(ROOT).as_posix()] = digest
    for base in (old.OUT, ROOT/'reports/local_assessment_review/20261029_A0',
                 ROOT/'reports/local_assessment_review/20261029_Kritsanapon'):
        for p in base.rglob('*'):
            if p.is_file():
                inputs[p.relative_to(ROOT).as_posix()] = old.sha(p)
    real_manifest = json.loads((old.OUT/'real_complete.json').read_text())['bulk_hashes']
    for name, digest in real_manifest.items():
        p = old.BULK/name
        assert old.sha(p) == digest
        inputs[p.relative_to(ROOT).as_posix()] = digest
    extension = []
    for spec in old.specs('reserved'):
        spec = dict(spec)
        if spec['family'] in ('elbow','wrist_y'):
            spec['duration'] -= 1
            spec['amount'] = np.sign(spec['amount'])*(12 if spec['family']=='elbow' else .12)
            spec['id'] = f"{spec['family']}_{spec['duration']:g}_{'positive' if spec['amount']>0 else 'negative'}"
        extension.append(spec)
    save(OUT/'protocol.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        base_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        widths=[1.,2.], minimum_episode=.6, perturbation_seconds=.2,
        extension_sources=[['20231124_1355',.75],['20231124_1340',.75],['20231124_1346',.75]],
        extension_specs=extension, source_hashes=source_hashes(), protected_inputs=inputs,
        role='exploratory regression plus fixed synthetic-window extension, no participant holdout',
        real_cases='all original 380 rows; R01-R08 fixed illustrative cases',
        report_screen=dict(recall=.8,recovery=.5,false_rate=.02,negative_false_rate=.005,
            outlier_events=0,recall_gain=.05,max_false_rate_increase=.005,max_extra_per_truth=.1),
        safeguard_screen=dict(false_time_reduction=.5,correct_recovery_retention=.9)))
    print('Predeclared; protected files:', len(inputs), flush=True)


def check_protocol():
    p = json.loads((OUT/'protocol.json').read_text())
    assert p['source_hashes'] == source_hashes(), 'study source changed after declaration'
    return p


def metrics_row(identity, result, truth, known, start, end, common_spans):
    metrics = old.score_known_support(result['episodes'], truth, known, start, end)
    metrics.pop('matches')
    common = intersect_spans(known, common_spans)
    common_metrics = old.score_known_support(result['episodes'], clip_truth(truth, common), common, start, end)
    statuses = Counter()
    for c in result['centers']:
        statuses[c['status']] += c['bin_end']-c['bin_start']
    emitted = sum(e['duration'] for e in result['episodes'])
    represented = sum(c['bin_end']-c['bin_start'] for c in result['centers'])
    remainder = max(0., end-start-represented)
    withheld = sum(v for k,v in statuses.items() if k not in ACCEPTED | {'no_persistent_direction','boundary_excluded'})
    return dict(**identity, **metrics, eligible_component_seconds=eligible_seconds(result['centers'], known),
                common_eligible_seconds=sum(s['end']-s['start'] for s in common),
                common_false_seconds=common_metrics['false_seconds'],
                common_recovered_seconds=common_metrics['intersection_seconds'],
                common_true_seconds=common_metrics['true_seconds'],
                emitted_seconds=emitted, boundary_seconds=statuses['boundary_excluded']+remainder,
                withheld_seconds=withheld, mixed_seconds=statuses['no_persistent_direction'],
                short_candidate_seconds=sum(c['bin_end']-c['bin_start'] for c in result['centers']
                                            if c['episode_status']=='short_candidate'),
                parent_status=result['whole']['status'])


def evaluate_case(source, case, times, families, diagnoses, identity, components=None):
    cuts = case['cuts']
    ref = old.deviation_inputs(source)
    q = old.deviation_inputs(case['query'])
    truth_input = old.deviation_inputs(case['truth_query'])
    delta = sm.feature_values(truth_input)-sm.feature_values(ref)
    scope = np.searchsorted(cuts[1:-1], times, side='right')
    measurements = {name:{k:sm.measure(ref,q,times,v,scope) for k,v in maps.items()}
                    for name,maps in families.items()}
    rows, details = [], []
    for component in components or old.COMPONENTS:
        idx,axis,threshold = old.COMPONENTS[component]
        for parent,(start,end) in enumerate(zip(cuts[:-1],cuts[1:])):
            truth = old.truth_events(source.seconds,delta[:,idx,axis],threshold,start,end)
            known = old.truth_events(source.seconds,np.where(np.isfinite(delta[:,idx,axis]),1.,np.nan),.5,start,end)
            for family, measured in measurements.items():
                results = {width:old.report_component(times,measured,diagnoses[family],cuts,component,start,end,width)
                           for width in (1.,2.)}
                common_spans = admitted_spans(results[2.])
                for width,result in results.items():
                    ident = dict(**identity, component=component, target=component==case['target_component'],
                                 parent=parent,start=start,end=end,mapping_family=family,window=width)
                    rows.append(metrics_row(ident,result,truth,known,start,end,common_spans))
                    details.append(dict(**ident,truth_events=truth,report=result))
    return rows, details


def historical_replay():
    check_protocol()
    assert not (OUT/'regression_metrics.csv').exists()
    rows, packets, sources = [], [], {}
    originals = old.csvread(old.OUT/'control_metrics_accounted.csv')
    lookup = {(r['case_id'],r['component'],int(r['parent']),r['mapping_family']):r
              for r in originals if float(r['window'])==2 and r['mode']=='local'}
    replay_count = 0
    for stage in ('development','reserved'):
        for packet in sorted((old.BULK/stage).iterdir()):
            if not packet.is_dir():
                continue
            meta = json.loads((packet/'control.json').read_text())
            # The saved case identity includes source and fraction; read the authoritative report.
            d = json.loads((packet/'reports.json').read_text())[0]
            key = (d['source'],d['fraction'])
            if key not in sources:
                sources[key] = old.window(old.read_clip(key[0]),key[1])
            source = sources[key]
            case = old.make_case(source,meta['spec'])
            with np.load(packet/'maps.npz') as z:
                t = z['times'].copy()
                families = {'known':{'known':z['known'].copy()},'estimated':{k:z[k].copy() for k in old.MAPS}}
            diag = json.loads((packet/'diagnostics.json').read_text())
            diagnoses = {'known':{'known':{'backward_join_spans':case['hazards']}},'estimated':diag}
            ident = dict(stage=stage,case_id=packet.name,source=key[0],fraction=key[1],family=meta['spec']['family'])
            case_rows,details = evaluate_case(source,case,t,families,diagnoses,ident)
            for r in case_rows:
                if r['window'] != 2:
                    continue
                before = lookup[r['case_id'],r['component'],r['parent'],r['mapping_family']]
                for metric in ('predicted_count','true_count','matched','missed','extra','intersection_seconds',
                               'true_seconds','false_seconds','prediction_unknown_seconds'):
                    assert np.isclose(float(before[metric]),r[metric],rtol=0,atol=1e-8), (r['case_id'],metric)
                assert np.isclose(float(before['exact_eligible_negative_seconds']),r['eligible_component_seconds'],atol=1e-8)
                replay_count += 1
            dest = BULK/'regression'/f'{packet.name}.json'
            save(dest,details)
            packets.append(dict(path=dest.relative_to(ROOT).as_posix(),sha256=old.sha(dest)))
            rows.extend(case_rows)
            print('regression',packet.name,flush=True)
    old.csvout(OUT/'regression_metrics.csv',rows)
    save(OUT/'regression_complete.json',dict(rows=len(rows),baseline_rows_replayed=replay_count,bulk=packets))


def extension():
    protocol = check_protocol()
    assert not (OUT/'extension_metrics.csv').exists()
    encoders = old.models()
    rows,packets = [],[]
    for rid,fraction in protocol['extension_sources']:
        source = old.window(old.read_clip(rid),fraction)
        for spec in protocol['extension_specs']:
            cid = f'extension_{rid}_{fraction}_{spec["id"]}'
            packet = BULK/'extension'/cid
            packet.mkdir(parents=True,exist_ok=False)
            case = old.make_case(source,spec)
            seq,maps,diag = old.align_pair(source,case['query'],encoders)
            t = seq.seconds
            if spec['family']=='wrong_map':
                maps = {k:np.clip(v+2,0,case['query'].seconds[-1]) for k,v in maps.items()}
            for k in maps:
                diag[k]['backward_join_spans'] += case['hazards']
            known = np.interp(t,source.seconds,case['known_query_times'])
            np.savez_compressed(packet/'maps.npz',times=t,known=known,**maps)
            save(packet/'diagnostics.json',diag)
            save(packet/'control.json',dict(spec=spec,cuts=case['cuts'],physical_spans=case['physical_spans']))
            families = {'known':{'known':known},'estimated':maps}
            diagnoses = {'known':{'known':{'backward_join_spans':case['hazards']}},'estimated':diag}
            identity = dict(stage='extension',case_id=cid,source=rid,fraction=fraction,family=spec['family'])
            case_rows, details = evaluate_case(source,case,t,families,diagnoses,identity)
            save(packet/'reports.json',details)
            rows.extend(case_rows)
            packets.append(dict(case_id=cid,files={p.name:old.sha(p) for p in packet.iterdir()}))
            # Checkpoint exports allow inspection without treating a partial run as complete.
            old.csvout(OUT/'extension_partial.csv',rows)
            print(cid,flush=True)
    old.csvout(OUT/'extension_metrics.csv',rows)
    save(OUT/'extension_complete.json',dict(cases=len(packets),rows=len(rows),bulk=packets))


def faults():
    protocol = check_protocol()
    assert not (OUT/'fault_metrics.csv').exists()
    specs = [dict(id='identity',family='identity',duration=0.,amount=0.)]
    for family,amount in [('elbow',12.),('wrist_y',.12)]:
        for sign in (-1,1):
            specs.append(dict(id=f'{family}_{sign}',family=family,duration=4.,amount=sign*amount))
    clocks = [('correct',0.), *[('offset',a) for a in (-1.,-.5,.5,1.,2.)],('drift',-1.),('drift',1.)]
    rows, clock_rows, packets = [], [], []
    for rid,fraction in protocol['extension_sources']:
        source = old.window(old.read_clip(rid),fraction)
        end = float(source.seconds[-1])
        t = np.arange(0,end,.2)
        if abs(t[-1]-end)>1e-8:
            t=np.r_[t,end]
        for spec in specs:
            case = old.make_case(source,spec)
            for kind,amount in clocks:
                cid = f'{rid}_{spec["id"]}_{kind}_{amount:g}'
                clock = controlled_clock(t,end,kind,amount)
                families = {'supplied':{'supplied':clock},
                            'perturb_guard':{'minus':clock-.2,'center':clock,'plus':clock+.2}}
                diagnoses = {f:{k:{'backward_join_spans':[]} for k in maps} for f,maps in families.items()}
                ident = dict(stage='fault_probe',case_id=cid,source=rid,fraction=fraction,family=spec['family'],
                             clock_kind=kind,clock_amount=amount)
                case_rows,details = evaluate_case(source,case,t,families,diagnoses,ident)
                rows.extend(case_rows)
                clock_rows.append(dict(case_id=cid,clock_kind=kind,clock_amount=amount,
                    exact_clock_mae=float(np.mean(abs(clock-t))),**clock_sanity(t,clock)))
                dest = BULK/'faults'/f'{cid}.json'
                save(dest,details)
                packets.append(dict(path=dest.relative_to(ROOT).as_posix(),sha256=old.sha(dest)))
            print('faults',rid,spec['id'],flush=True)
    old.csvout(OUT/'fault_metrics.csv',rows)
    old.csvout(OUT/'clock_diagnostics.csv',clock_rows)
    save(OUT/'fault_complete.json',dict(pose_cases=15,clock_cases=len(clock_rows),rows=len(rows),bulk=packets))


def real():
    check_protocol()
    assert not (OUT/'real_metrics.csv').exists()
    baseline = old.csvread(old.OUT/'real_components.csv')
    rows,episodes,packets = [],[],[]
    for cid in sorted({r['case_id'] for r in baseline}):
        selected = [r for r in baseline if r['case_id']==cid]
        rid,qid = selected[0]['reference_id'],selected[0]['query_id']
        ref,q = old.deviation_inputs(old.read_clip(rid)),old.deviation_inputs(old.read_clip(qid))
        packet = ROOT/'outputs/reference_feedback/20261028_v3/real'/cid
        diag = json.loads((packet/'diagnostics.json').read_text())
        cuts = diag['baseline']['reference_cuts']
        with np.load(packet/'maps.npz') as z:
            t=z['times'].copy(); maps={k:z[k].copy() for k in old.MAPS}
        scope = np.searchsorted(cuts[1:-1],t,side='right')
        measured = {k:sm.measure(ref,q,t,v,scope) for k,v in maps.items()}
        details=[]
        original_details = json.loads((old.BULK/'real'/f'{cid}.json').read_text())
        for before in selected:
            start,end = float(before['start']),float(before['end'])
            component=before['component'];segment=int(before['segment'])
            prior = next(d['report'] for d in original_details if d['segment']==segment and d['component']==component)
            for width in (1.,2.):
                report = old.report_component(t,measured,diag,cuts,component,start,end,width)
                if width==2:
                    assert json.dumps(report,sort_keys=True,default=lambda x:x.item()) == json.dumps(prior,sort_keys=True), (cid,segment,component)
                ident=dict(case_id=cid,reference_id=rid,query_id=qid,segment=segment,component=component,start=start,end=end,window=width)
                # Unknown real truth: use accounting only, never classify time as false or recovered.
                counts=Counter()
                for c in report['centers']:
                    key='emitted' if c['episode_status']=='emitted' else ('short_candidate' if c['episode_status']=='short_candidate' else c['status'])
                    counts[key]+=c['bin_end']-c['bin_start']
                counts['boundary_excluded'] += max(0.,end-start-sum(counts.values()))
                assert np.isclose(sum(counts.values()),end-start,atol=1e-8)
                fields=['emitted','short_candidate','boundary_excluded','alignment_sensitive','invalid_correspondence',
                        'insufficient_observations','missing_center','no_persistent_direction']
                rows.append(dict(**ident,episodes=len(report['episodes']),parent_status=report['whole']['status'],
                                 **{f'{k}_seconds':counts[k] for k in fields}))
                for e in report['episodes']:
                    episodes.append(dict(**ident,**{f'episode_{k}':v for k,v in e.items()}))
                details.append(dict(**ident,report=report))
        dest=BULK/'real'/f'{cid}.json'
        save(dest,details);packets.append(dict(path=dest.relative_to(ROOT).as_posix(),sha256=old.sha(dest)))
        print('real',cid,flush=True)
    old.csvout(OUT/'real_metrics.csv',rows)
    old.csvout(OUT/'real_episodes.csv',episodes)
    save(OUT/'real_complete.json',dict(rows=len(rows),baseline_rows_replayed=len(baseline),bulk=packets))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['diagnosis','predeclare','regression','extension','faults','real'])
    args = p.parse_args()
    if args.stage == 'diagnosis':
        diagnosis()
    else:
        {'predeclare':predeclare,'regression':historical_replay,'extension':extension,
         'faults':faults,'real':real}[args.stage]()


if __name__ == '__main__':
    main()
