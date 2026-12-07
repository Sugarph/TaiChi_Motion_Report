"""Read-only source-continuity screen and conservative exposure primitives."""
import argparse,json
from pathlib import Path
import numpy as np
from scripts import probe_local_assessment as p
ROOT=p.ROOT
OUT=ROOT/'reports/video_integrity/20261106_working'
BULK=ROOT/'outputs/continuity_audit/20261106'
RIDS=['20231124_1334','20231124_1355','20231124_1340','20231124_1346']


def candidates(values,fps):
    v=np.asarray(values);raw=[];radius=round(fps*.5)
    for i,x in enumerate(v):
        local=np.concatenate([v[max(0,i-radius):i],v[i+1:i+radius+1]])
        if len(local) and x>=2.5 and x>=1.8*np.median(local):raw.append(i)
    groups=[]
    for i in raw:
        if groups and i-groups[-1][-1]<=round(.15*fps):groups[-1].append(i)
        else:groups.append([i])
    return [max(g,key=lambda i:v[i]) for g in groups]


def exposed(t,mapped,a,b,reference_cuts,query_cuts):
    ref=any(a-1e-9<=x<=b+1e-9 for x in reference_cuts)
    lo=max(0,np.searchsorted(t,a,side='right')-1);hi=min(len(t),np.searchsorted(t,b,side='left')+1)
    finite=np.asarray(mapped[lo:hi]);finite=finite[np.isfinite(finite)]
    query=bool(len(finite) and any(finite.min()-1e-9<=x<=finite.max()+1e-9 for x in query_cuts))
    return ref,query


def retained_runs(centers,remove):
    runs=[];run=[]
    def flush():
        if run and run[-1]['bin_end']-run[0]['bin_start']>=.6-1e-9:
            runs.append(dict(start=run[0]['bin_start'],end=run[-1]['bin_end'],direction=run[0]['direction']))
        run.clear()
    for c,drop in zip(centers,remove):
        if drop or c['episode_status']!='emitted':flush();continue
        if run and (c['direction']!=run[-1]['direction'] or abs(c['bin_start']-run[-1]['bin_end'])>1e-8):flush()
        run.append(c)
    flush();return runs


def scan():
    import cv2
    from PIL import Image,ImageDraw
    OUT.mkdir(parents=True,exist_ok=True);BULK.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'scan.json').exists()
    downloads=json.loads((ROOT/'data/external/professor_share_20261016/download_manifest.json').read_text())['files']
    allrows=[];allc=[];meta=[]
    for rid in RIDS:
        entry=next(r for r in downloads if r['recording_id']==rid);path=ROOT/entry['local_path']
        assert p.old.sha(path)==entry['sha256']
        cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));prev=None;rows=[];i=0
        while True:
            ok,f=cap.read()
            if not ok:break
            gray=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
            roi=gray[40:480:2,80:560:2].astype(np.float32)
            score=float(np.abs(roi-prev).mean()) if prev is not None else 0.
            rows.append(dict(recording=rid,frame=i,seconds=i/fps,pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000,
                             pixel_step=score,exact_roi_repeat=bool(prev is not None and np.array_equal(roi,prev))))
            prev=roi;i+=1
        cap.release();assert i==n,(rid,i,n)
        pts=np.array([r['pts'] for r in rows]);steps=np.diff(pts)
        ids=candidates([r['pixel_step'] for r in rows],fps)
        if rid=='20231124_1340':ids=sorted(set(ids+[1676,1772]))
        for index in ids:allc.append(dict(candidate_id=f'{rid}_{index}',recording=rid,frame=index,seconds=index/fps,pixel_step=rows[index]['pixel_step'],classification='pending',note=''))
        allrows.extend(rows)
        meta.append(dict(recording=rid,source=entry['local_path'],sha256=entry['sha256'],fps=fps,frames=n,
                         decoded=i,duration=n/fps,pts_min_step=float(steps.min()),pts_max_step=float(steps.max()),
                         irregular_pts=int(np.sum(np.abs(steps-1/fps)>1e-6)),exact_roi_repeats=sum(r['exact_roi_repeat'] for r in rows),candidates=len(ids)))
        # Sequential decode again: retain only candidate neighbors at native rate.
        needed={j for index in ids for j in range(max(0,index-2),min(n,index+2))};selected={};cap=cv2.VideoCapture(str(path));i=0
        while True:
            ok,f=cap.read()
            if not ok:break
            if i in needed:selected[i]=cv2.cvtColor(f,cv2.COLOR_BGR2RGB)
            i+=1
        cap.release()
        for page in range((len(ids)+5)//6):
            subset=ids[page*6:(page+1)*6];canvas=Image.new('RGB',(960,185*len(subset)),'white');draw=ImageDraw.Draw(canvas)
            for row,index in enumerate(subset):
                for col,j in enumerate(range(index-2,index+2)):
                    if j not in selected:continue
                    im=Image.fromarray(selected[j]).resize((240,160));canvas.paste(im,(col*240,row*185+25))
                    draw.text((col*240+4,row*185+4),f'{index} | {j/fps:.2f}s',fill='red' if j==index else 'black')
            canvas.save(OUT/f'{rid}_{page+1:02}.jpg',quality=90)
        print(rid,n,'frames',len(ids),'candidates',flush=True)
    p.old.csvout(OUT/'frame_screen.csv',allrows);p.old.csvout(OUT/'candidates.csv',allc)
    p.save(OUT/'scan.json',dict(videos=meta,script_sha256=p.old.sha(__file__),
        plan_sha256=p.old.sha(ROOT/'docs/weeks/2026-11-06_assessment-s3/continuity_audit_plan.md'),
        note='Candidate screening, not exhaustive discontinuity detection or independent expert labels'))


if __name__=='__main__':scan()
