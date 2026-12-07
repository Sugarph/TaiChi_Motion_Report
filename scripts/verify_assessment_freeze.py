"""Bounded verification only: reconstruct frozen reports without replacing evidence."""
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
from scripts import source_validity as s
from scripts import check_source_preprocessing as preprocessing
from scripts import export_source_validity as export

ROOT=s.p.ROOT
OUT=ROOT/'reports/assessment_freeze/20261107'
BULK=ROOT/'outputs/assessment_freeze/20261107'

def main():
    assert not (OUT/'verification.json').exists(), 'Completed checkpoint is immutable'
    OUT.mkdir(parents=True,exist_ok=True)
    original=s.OUT
    protocol=json.loads((original/'protocol.json').read_text())
    assert protocol['source_hashes']==s.hashes()
    protected=json.loads((original/'complete.json').read_text())['protected']
    export.verify_manifest(original/'artifact_manifest.json')
    export.verify_manifest(ROOT/'reports/source_validity/20261106_integration/artifact_manifest.json')
    replay=[]
    for path in sorted((s.p.BULK/'real').glob('*.json')):
        details=json.loads(path.read_text());first=details[0];cid=first['case_id']
        packet=ROOT/'outputs/reference_feedback/20261028_v3/real'/cid
        with np.load(packet/'maps.npz') as z:
            times=z['times'].copy();maps={k:z[k].copy() for k in s.p.old.MAPS}
        diag=json.loads((packet/'diagnostics.json').read_text())
        cuts=diag['baseline']['reference_cuts'];scope=np.searchsorted(cuts[1:-1],times,side='right')
        ref=s.p.old.deviation_inputs(s.p.old.read_clip(first['reference_id']))
        query=s.p.old.deviation_inputs(s.p.old.read_clip(first['query_id']))
        measured={k:s.p.old.sm.measure(ref,query,times,v,scope) for k,v in maps.items()}
        count=0;centers=0;episodes=0
        for d in details:
            if d['window']!=2.:continue
            result=s.p.old.report_component(times,measured,diag,cuts,d['component'],d['start'],d['end'],2.)
            normalized=json.loads(json.dumps(result,allow_nan=False,default=lambda x:x.item()))
            assert normalized==d['report'],(cid,d['segment'],d['component'],'report mismatch')
            count+=1;centers+=len(result['centers']);episodes+=len(result['episodes'])
        row=dict(case_id=cid,component_reports=count,centers=centers,original_episodes=episodes,exact_report_equality=True)
        replay.append(row);print(json.dumps(row),flush=True)
    assert sum(r['component_reports'] for r in replay)==380
    assert sum(r['original_episodes'] for r in replay)==118
    s.OUT=BULK/'source_validity';s.OUT.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(original/'protocol.json',s.OUT/'protocol.json')
    s.run();preprocessing.main()
    identical=[]
    for name in ['native_dependency.csv','native_input_summary.csv','center_validity.csv','component_impact.csv','retained_episodes.csv','summary.csv','complete.json','preprocessing_replay.csv','preprocessing_verification.json']:
        assert (s.OUT/name).read_bytes()==(original/name).read_bytes(),name
        identical.append(name)
    fresh=export.build_packet()
    saved=json.loads((export.OUT/'qualified_report.json').read_text())
    assert fresh==saved
    js=(ROOT/'tools/matching_review/validity.js').read_text()
    assert json.loads(js.split('=',1)[1].strip().rstrip(';'))=={k:v for k,v in fresh.items() if k!='reports'}
    for name,h in protected.items():assert s.p.old.sha(ROOT/name)==h,name
    assert protocol['source_hashes']==s.hashes()
    rows=fresh['reports']
    examples=[]
    for cid in ['R03','R05','R06','R07']:
        case=fresh['review_cases'][cid];r=case['report']
        examples.append(dict(review_case=cid,case_id=r['case_id'],component=r['component'],episodes=r['episodes'],retained_seconds=r['retained_seconds']))
    s.p.save(OUT/'worked_examples.json',examples)
    s.p.save(OUT/'verification.json',dict(base_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        verifier_sha256=s.p.old.sha(__file__),recomputed_reports=replay,byte_identical_replay_files=identical,
        protocol_source_hashes=len(protocol['source_hashes']),protected_maps_reports=len(protected),
        qualified_export_exact=True,page_projection_exact=True,original_episodes=118,retained_episodes=sum(len(r['episodes']) for r in rows),
        retained_seconds=sum(r['retained_seconds'] for r in rows),method_frozen=False,
        scope='Reproduction from conditioned poses and fixed maps; no video extraction, retraining, global rematching or real accuracy measurement'))
    print('PASS: full primary-report and source-validity reproduction',flush=True)

if __name__=='__main__':main()
