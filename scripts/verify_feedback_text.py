"""Independent saved-input audit. Does not import or invoke the text formatter."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

def audit_feedback(source: dict, feedback: dict, centers: list[dict], *, expected_input_hashes: dict[str,str]) -> dict:
    failures=[]; checks=0
    def check(condition,where):
        nonlocal checks
        checks+=1
        if not condition:failures.append(where)
    check(feedback.get('schema')=='taichi-feedback-text-v1','schema')
    version=feedback.get('template_version')
    check(version in ('1.0.0','1.1.0'),'template_version')
    check(feedback.get('policy_id')==source['policy_id'],'policy')
    check(feedback.get('method_frozen')==source['method_frozen'],'freeze')
    check(feedback.get('feedback_status')=='experimental','experimental status')
    check(bool(expected_input_hashes) and feedback.get('input_hashes')==expected_input_hashes,'input provenance')
    records=feedback.get('reports',[])
    check(len(records)==len(source['reports']),'report coverage')
    count=0;seconds=0.;grouped=defaultdict(list)
    for c in centers:grouped[tuple(str(c[k]) for k in ('case_id','segment','component'))].append(c)
    for s,r in zip(source['reports'],records):
        ident='|'.join(str(s[k]) for k in ('case_id','segment','component'))
        check(r.get('record_id')==ident,ident+':identity')
        check(r.get('source_record')==s,ident+':source equality')
        check(r.get('evidence_status')=={'matching':'Exact matching remains unverified.','source':'Source qualification applies to each retained episode; other parts may be excluded.'},ident+':evidence')
        expected_summary=('Retained reference-relative observations; their cause and technique correctness remain unresolved.' if s['episodes'] else 'No reportable difference was found for this component under the current settings. This does not establish that the movement is the same or correct.')
        if version=='1.1.0':
            if not s['episodes'] and float(s['original_seconds'])>0:
                expected_summary=(f"Before source-validity checks, observations totaling {float(s['original_seconds']):.1f} component-seconds met the reporting criteria. "
                    'All of that output was subsequently excluded; the reasons are listed below. '
                    'No reportable observations remain for this component. '
                    'This does not establish that the movement is the same or correct.')
            check(r.get('explanation_context')=='These notices concern parts of the full evaluated S3 Segment for this component, not necessarily the reported episode.',ident+':explanation scope')
        check(r.get('summary')==expected_summary,ident+':summary')
        messages=r.get('episode_messages',[])
        check(len(messages)==len(s['episodes']),ident+':episode coverage')
        for i,(e,m) in enumerate(zip(s['episodes'],messages)):
            count+=1;a,b=float(e['start']),float(e['end']);seconds+=b-a
            part=s['component'];elbow=part.endswith('elbow');digits=2 if elbow else 3
            label={'left_elbow':'projected left-elbow angle','right_elbow':'projected right-elbow angle','right_wrist_x':'normalized right-wrist x coordinate','right_wrist_y':'normalized right-wrist y coordinate'}[part]
            clock=f'{a:.1f}–{b:.1f} s ({b-a:.1f} s)'
            lo=f'{float(e["signed_mean_min"]):+.{digits}f}'.replace('-','−');hi=f'{float(e["signed_mean_max"]):+.{digits}f}'.replace('-','−')
            span=f'{lo}° to {hi}°' if elbow else f'{lo} to {hi} body units'
            observation=f'The query\'s {label} was {"larger" if e["direction"]=="positive" else "smaller"} during reference time {clock}.'
            title=('left-elbow' if part=='left_elbow' else 'right-elbow') if elbow else 'right-wrist position'
            expected_limits=['Exact matching remains unverified.',"No audited source cut crosses this episode's checked local support; this does not establish correct matching or technique.",'This range describes constituent signed window means, not a confidence interval, peak error or a separate episode average.']
            if not elbow:expected_limits.append(f'This is a normalized image-coordinate measurement ({"horizontal" if part.endswith("x") else "vertical"} axis), not an anatomical direction or percentage error.')
            for field,expected in dict(episode_index=i,title=f'Possible {title} difference',observation=observation,reference_interval_text=clock,detail=f'Signed window means: {span} across the tested maps and windows.',limitations=expected_limits).items():
                check(m.get(field)==expected,f'{ident}:{i}:{field}')
        reasons=r.get('explanations',[]);codes=[x.get('code') for x in reasons]
        check(len(codes)==len(set(codes)),ident+':unique reasons')
        check(all(x.get('scope')=='parts_of_this_component_parent' for x in reasons),ident+':reason scope')
        for field,code in [('source_cut_removed_seconds','cut_removed'),('source_unknown_removed_seconds','unknown_removed'),('fragmentation_loss_seconds','fragment_removed')]:
            check((code in codes)==(float(s[field])>0),ident+':'+code)
        expected_reasons={}
        for field,code,reason in [('source_cut_removed_seconds','cut_removed','required support crosses confirmed recording jumps'),('source_unknown_removed_seconds','unknown_removed','required source or mapping support is insufficient'),('fragmentation_loss_seconds','fragment_removed','remaining fragments are shorter than the episode minimum')]:
            if float(s[field])>0:expected_reasons[code]=f'{float(s[field]):.1f} component-seconds of originally emitted output were removed because {reason}.'
        counts=s['center_status_counts']
        if counts.get('cut',0):expected_reasons['cut_support']='Some checked support crosses confirmed recording jumps. '+('This does not invalidate retained episodes elsewhere in this parent.' if s['episodes'] else 'This describes a source limitation, not a confirmed movement fault.')
        if counts.get('unknown',0):expected_reasons['unknown_support']='Some checked source or mapping support is insufficient; affected observations are unavailable.'
        if counts.get('boundary',0):expected_reasons['boundary']=('Reporting excludes time points whose full analysis window would extend outside the evaluated S3 Segment.' if version=='1.1.0' else 'Reporting excludes boundary regions that cannot support a complete window.')
        rows=grouped[tuple(str(s[k]) for k in ('case_id','segment','component'))]
        check(bool(rows),ident+':companion evidence')
        clear=[c for c in rows if c['source_status']=='clear']
        for status,text in {'alignment_sensitive':'Some source-clear centers do not give a consistent description across the tested maps.','no_persistent_direction':'Some source-clear centers do not sustain a difference beyond the reporting threshold in one direction.','invalid_correspondence':'Some source-clear centers have invalid correspondence; no movement conclusion is available there.'}.items():
            if any(c['original_status']==status for c in clear):expected_reasons[status]=text
        if any(c['original_episode_status']=='short_candidate' for c in clear):expected_reasons['short_candidate']='Some candidate runs are shorter than the minimum reportable episode.'
        check({x.get('code'):x.get('text') for x in reasons}==expected_reasons,ident+':explanation facts/text')
    expected_lookup={k:'|'.join(str(v['report'][x]) for x in ('case_id','segment','component')) for k,v in source.get('review_cases',{}).items()}
    check(feedback.get('review_cases')==expected_lookup,'review lookup')
    check(count==sum(len(r['episodes']) for r in source['reports']),'total episode coverage')
    check(math.isclose(seconds,sum(float(r['retained_seconds']) for r in source['reports']),abs_tol=1e-7,rel_tol=0),'duration accounting')
    return dict(passed=not failures,checks=checks,mismatches=len(failures),failures=failures,report_count=len(records),episode_count=count,retained_seconds=seconds,scope=('Fidelity to saved inputs, not movement accuracy; revised wording not reader-tested' if version=='1.1.0' else 'Fidelity to saved inputs, not movement accuracy; reader review pending'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    from scripts.export_feedback_text import load_verified_inputs
    source,centers,hashes=load_verified_inputs(root)
    result=audit_feedback(source,json.loads(a.packet.read_text(encoding='utf-8')),centers,expected_input_hashes=hashes)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'audit.json').write_text(json.dumps(result,indent=2)+'\n',newline='\n')
    print(json.dumps(result));raise SystemExit(0 if result['passed'] else 1)

if __name__=='__main__':main()
