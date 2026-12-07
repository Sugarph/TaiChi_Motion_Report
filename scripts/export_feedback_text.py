"""Export qualified descriptions from verified saved evidence; never overwrite a run."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from taichi_motion.alignment.feedback_text import build_feedback

ROOT=Path(__file__).resolve().parents[1]
PACKET='reports/source_validity/20261106_integration/qualified_report.json'
CENTERS='reports/source_validity/20261106/center_validity.csv'
MANIFESTS=['reports/source_validity/20261106/artifact_manifest.json',
 'reports/video_integrity/20261106_working/artifact_manifest.json',
 'reports/source_validity/20261106_integration/artifact_manifest.json']

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_verified_inputs(root: Path) -> tuple[dict,list[dict],dict[str,str]]:
    root=Path(root).resolve(); hashes={}
    for name in MANIFESTS:
        manifest=root/name
        d=json.loads(manifest.read_text(encoding='utf-8')); entries=d.get('sha256',d.get('files',{}))
        if not entries:raise ValueError('Empty evidence manifest')
        hashes[name]=digest(manifest)
        for relative,expected in entries.items():
            p=(root/relative).resolve()
            if not p.is_relative_to(root) or not p.is_file() or digest(p)!=expected:
                raise ValueError(f'Evidence hash mismatch: {relative}')
            hashes[relative]=expected
    if PACKET not in hashes or CENTERS not in hashes:
        raise ValueError('Required evidence is not covered by manifests')
    packet=json.loads((root/PACKET).read_text(encoding='utf-8'))
    if packet['evidence_manifest_sha256']!=hashes[MANIFESTS[0]]:
        raise ValueError('Packet provenance mismatch')
    with (root/CENTERS).open(encoding='utf-8',newline='') as f:
        centers=[r for r in csv.DictReader(f) if r['scenario']=='confirmed' and float(r['window'])==2]
    return packet,centers,hashes

def export_feedback(root: Path, output_dir: Path) -> dict:
    output_dir=Path(output_dir)
    if output_dir.exists():raise FileExistsError(output_dir)
    p,c,h=load_verified_inputs(root)
    result=build_feedback(p,c,input_hashes=h)
    from scripts.verify_feedback_text import audit_feedback
    audit=audit_feedback(p,result,c,expected_input_hashes=h)
    if not audit['passed']:raise ValueError(f'Feedback audit failed: {audit["failures"]}')
    output_dir.mkdir(parents=True,exist_ok=False)
    def save(name,obj):(output_dir/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    save('feedback.json',result);save('audit.json',audit);save('input_inventory.json',h)
    lines=[
        'Reading key — reference-relative feedback',
        'Reference = the comparison recording; query = the recording being compared. Episode times use the reference clock.',
        'S3 Segment = an analysis interval from the segmentation algorithm, not a named or expert-validated Tai Chi movement. An episode is a shorter reported interval within it.',
        'A center is the midpoint of a 2-second analysis window. Maps are alternative frame correspondences between the recordings.',
        'Source-clear means the required source/mapping support is available under the declared checks without crossing audited recording jumps; it does not verify matching or technique.',
        'Checked local support includes the samples and local preprocessing dependencies needed for a window; it does not qualify the whole recording or upstream pose detection.',
        'Signed difference = query minus reference. Elbow values are projected angles in degrees; wrist values are normalized image coordinates in body units, not percentages or anatomical directions.',
        'Component-seconds sum reported duration for a measured component. Totals across components can overlap in video time; exclusions remove observations, not frames from the video.',
        'Exact matching remains unverified. These descriptions do not diagnose incorrect technique or give a quality score.',
        '']
    for r in result['reports']:
        lines.extend([r['record_id'],r['summary']])
        for m in r['episode_messages']:
            lines.extend([m['title'],m['observation'],m['detail'],*m['limitations']])
        if not r['episode_messages']:lines.append(r['evidence_status']['matching'])
        lines.extend(['Additional checks across the evaluated S3 Segment',r['explanation_context']])
        lines.extend(e['text'] for e in r['explanations']);lines.append('')
    (output_dir/'feedback.txt').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    save('artifact_manifest.json',{'sha256':{p.name:digest(p) for p in sorted(output_dir.iterdir()) if p.is_file()}})
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();r=export_feedback(ROOT,args.output)
    print(f'Exported {len(r["reports"])} reports; reader validation pending')

if __name__=='__main__':main()
