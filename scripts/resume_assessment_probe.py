"""Output-only recovery after Windows partial-CSV reopen failure; no rule changes."""
import json
import shutil
import numpy as np
from scripts import probe_local_assessment as p


def main():
    protocol=p.check_protocol()
    assert not (p.OUT/'extension_metrics.csv').exists()
    recovery=p.BULK/'extension_recovery'
    recovery.mkdir(exist_ok=False)
    shutil.copy2(p.OUT/'extension_partial.csv',recovery/'extension_partial_at_failure.csv')
    shutil.copy2(p.ROOT/'outputs/assessment_probe_extension.log',recovery/'failure.log')
    prior={str(f.relative_to(p.ROOT)):p.old.sha(f)
           for f in (p.BULK/'extension').rglob('*') if f.is_file()}
    p.save(recovery/'before.json',prior)
    encoders=p.old.models(); rows=[]; packets=[]; reused=0
    for rid,fraction in protocol['extension_sources']:
        source=p.old.window(p.old.read_clip(rid),fraction)
        for spec in protocol['extension_specs']:
            cid=f'extension_{rid}_{fraction}_{spec["id"]}'
            packet=p.BULK/'extension'/cid
            case=p.old.make_case(source,spec)
            cached=(packet/'reports.json').exists()
            if cached:
                meta=json.loads((packet/'control.json').read_text())
                assert meta['spec']==spec and meta['cuts']==case['cuts']
                with np.load(packet/'maps.npz') as z:
                    t=z['times'].copy(); known=z['known'].copy(); maps={k:z[k].copy() for k in p.old.MAPS}
                diag=json.loads((packet/'diagnostics.json').read_text())
            else:
                packet.mkdir(exist_ok=False)
                seq,maps,diag=p.old.align_pair(source,case['query'],encoders);t=seq.seconds
                if spec['family']=='wrong_map':
                    maps={k:np.clip(v+2,0,case['query'].seconds[-1]) for k,v in maps.items()}
                for k in maps:diag[k]['backward_join_spans']+=case['hazards']
                known=np.interp(t,source.seconds,case['known_query_times'])
                np.savez_compressed(packet/'maps.npz',times=t,known=known,**maps)
                p.save(packet/'diagnostics.json',diag)
                p.save(packet/'control.json',dict(spec=spec,cuts=case['cuts'],physical_spans=case['physical_spans']))
            families={'known':{'known':known},'estimated':maps}
            diagnoses={'known':{'known':{'backward_join_spans':case['hazards']}},'estimated':diag}
            identity=dict(stage='extension',case_id=cid,source=rid,fraction=fraction,family=spec['family'])
            case_rows,details=p.evaluate_case(source,case,t,families,diagnoses,identity)
            if cached:
                before=json.loads((packet/'reports.json').read_text())
                assert json.dumps(details,sort_keys=True,default=lambda x:x.item())==json.dumps(before,sort_keys=True)
                reused+=1
            else:p.save(packet/'reports.json',details)
            rows.extend(case_rows)
            packets.append(dict(case_id=cid,files={f.name:p.old.sha(f) for f in packet.iterdir()}))
            print('replayed' if cached else 'new',cid,flush=True)
    for name,digest in prior.items():assert p.old.sha(p.ROOT/name)==digest,name
    p.old.csvout(p.OUT/'extension_metrics.csv',rows)
    p.save(p.OUT/'extension_complete.json',dict(cases=len(packets),rows=len(rows),bulk=packets))
    p.save(p.OUT/'extension_recovery.json',dict(replayed_cases=reused,preserved_files=len(prior),
        adapter_sha256=p.old.sha(__file__),reason='Windows OSError 22 reopening partial CSV; scoring unchanged',
        rule='saved-map reports must replay exactly; old packets and original partial export preserved'))


if __name__=='__main__':main()
