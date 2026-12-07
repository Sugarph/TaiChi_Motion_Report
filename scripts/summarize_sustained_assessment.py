"""Post-run descriptions, plots and review preparation; no rescoring."""
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts import sustained_assessment as s
p=s.p

def finite_query_times(rows,start,end):
    values=[]
    for row in rows:
        if not row['query_seconds']:continue
        value=float(row['query_seconds'])
        if start<=float(row['reference_seconds'])<=end and math.isfinite(value):values.append(value)
    return values


def main():
    protocol=json.loads((s.OUT/'protocol.json').read_text())
    assert protocol['source_hashes']==s.sources()
    complete=json.loads((s.OUT/'complete.json').read_text())
    for packet in complete['bulk']:assert p.old.sha(p.ROOT/packet['path'])==packet['sha256']
    rows=p.old.csvread(s.OUT/'metrics.csv')
    spec_by_id={x['id']:x for x in protocol['specs']}
    duration=[]
    for width in (1.,2.):
        for d in (.4,.8,2.,4.):
            rs=[r for r in rows if r['mapping_family']=='known' and float(r['window'])==width
                and r['target']=='True' and r['family'] in ('elbow','wrist_y')
                and spec_by_id[r['case_id'][len(r['source'])+1:]]['duration']==d]
            fields=('true_count','matched','sustained_true_count','sustained_matched','true_seconds',
                'intersection_seconds','discarded_native_events','discarded_native_seconds','sustained_gap_seconds')
            duration.append(dict(window=width,requested_duration=d,**{k:sum(float(r[k]) for r in rs) for k in fields}))
    p.old.csvout(s.OUT/'duration_breakdown.csv',duration)
    short=[]
    for path in sorted(s.BULK.glob('*.json')):
        for d in json.loads(path.read_text()):
            if d['mapping_family']=='known' and d['target'] and '_0.8_' in d['case_id']:
                cs=d['report']['centers']
                short.append(dict(case_id=d['case_id'],window=d['window'],episodes=len(d['report']['episodes']),
                    short_candidate_seconds=sum(c['bin_end']-c['bin_start'] for c in cs if c['episode_status']=='short_candidate'),
                    accepted_centers=sum(c['status'] in p.ACCEPTED for c in cs)))
    p.old.csvout(s.OUT/'short_event_diagnosis.csv',short)
    review_root=p.ROOT/'reports/local_assessment_review/20261029_A0'
    cases=p.old.csvread(review_root/'cases.csv');review=[]
    for case in cases:
        a=float(case['reference_target_start_seconds']);b=float(case['reference_target_end_seconds'])
        values=[]
        for name in p.old.MAPS:
            path=review_root/'reveal_after_review'/f'{case["case_id"]}_{name}_map.csv'
            values.extend(finite_query_times(p.old.csvread(path),a,b))
        assert values
        review.append(dict(case_id=case['case_id'],reference_id=case['reference_id'],query_id=case['query_id'],
            component=case['component'],reference_start=a,reference_end=b,
            proposed_query_start=max(0,min(values)-5),proposed_query_end=min(float(p.old.read_clip(case['query_id']).seconds[-1]),max(values)+5),
            reference_video=(review_root/case['reference_rgb']).relative_to(p.ROOT).as_posix(),
            reference_video_clock_origin=case['reference_clip_start_seconds'],
            query_video=(review_root/case['query_rgb']).relative_to(p.ROOT).as_posix(),
            query_video_clock_origin=case['query_context_start_seconds'],
            selection='previously selected R case; query search range from map union plus5s, not blinded',
            review_status='not reviewed in this study'))
    p.old.csvout(s.OUT/'review_manifest.csv',review)
    p.old.csvout(s.OUT/'review_answers_blank.csv',[dict(case_id=r['case_id'],reviewer='',comparable_moment='',
        reference_anchor_seconds='',query_anchor_seconds='',tracking_usable='',reason='',uncertainty='') for r in review])
    summary=p.old.csvread(s.OUT/'summary.csv')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,field,title in [(axs[0],'sustained_recall','Sustained-event recall'),(axs[1],'native_recovery','Native duration recovery')]:
        rs=[r for r in summary if r['category']=='target' and r['mapping_family']=='known']
        vals=[float(r[field])*100 for r in rs];ax.bar(['1 s','2 s'],vals,color=['#16827b','#d98324'])
        ax.set_ylim(0,100);ax.set_title(title);ax.set_ylabel('Percent')
        for i,v in enumerate(vals):ax.text(i,v+2,f'{v:.1f}%',ha='center')
    axs[0].axhline(80,color='gray',linestyle='--');fig.suptitle('Known-clock controls: same event count; better time recovery at 1 s')
    fig.tight_layout();fig.savefig(s.OUT/'comparison.png',dpi=150);plt.close(fig)
    p.save(s.OUT/'verification.json',dict(bulk_files=len(complete['bulk']),bulk_hashes_verified=True,
        frozen_hashes_verified=True,postprocess_sha256=p.old.sha(__file__),
        review_cases=len(review),note='Preparation only; no new human review or real accuracy validation'))
    print(json.dumps(duration,indent=2))

if __name__=='__main__':main()
