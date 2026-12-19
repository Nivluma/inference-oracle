"""Additional direct device observations and explicitly conditional scenarios."""
import csv,json,sys,statistics,re
from pathlib import Path
from rollup import L,table,read,sha
from span_cost import replay
from score import fields

def extra(root):
    fs=[]
    for path in sorted(L.glob('packbench1-*-*.log')):
        s=path.read_text()
        assert s.count('guard exit=0')==2 and s.count('format=')==2
        rows=[fields(x) for x in s.splitlines() if x.startswith('format=')]
        for i,q in enumerate(rows,1):
            assert int(q['gpu_samples'])==int(q['iterations'])==10 and int(q['experts'])==6
            assert int(q['routes'])==6*int(q['rows_per_expert']) and int(q['payload_bytes'])>0
            assert 0<float(q['median_gpu_ms'])<=float(q['median_wall_ms'])
            fs.append(dict(tag=path.stem,node=i,scope='synthetic resident six-expert FFN',**q))
    assert len(fs)==24
    (root/'packed_ffn.csv').write_text(table(fs))
    v=[replay(p,w) for p in sorted(L.glob('window-*-serial.json')) if read(p)['revision']['case'].startswith('edit-') for w in range(1,17)]
    assert len(v)==32 and sum(x['live_confirmed'] for x in v)==4
    (root/'edit_replay.csv').write_text(table(v))
    stages=[]
    for p in sorted(L.glob('*.log')):
        raw=p.read_text()
        if not raw.startswith('{"start"'):continue
        hdr=json.loads(raw.splitlines()[0])
        assert hdr['guard_end']<=1797378625
        for k in hdr['jobs']:
            section=raw.split('=== node '+k+' ===\n')[-1].split('=== node ')[0]
            checks=[fields(x) for x in section.splitlines() if x.startswith('guard exit=')]
            assert len(checks)<=1
            stages.append(dict(stage=p.stem,node=k,start_utc=hdr['start'],deadline=hdr['guard_end'],
                    source=hdr.get('meta',{}).get('source') if isinstance(hdr.get('meta'),dict) else '',
                    sha256=sha(p),**{a:b for a,b in (checks[0] if checks else {}).items() if a!='node'}))
    (root/'stages.csv').write_text(table(stages))
    runs={z['tag']:z for z in csv.DictReader((root/'runs.csv').open())}
    points=[]
    for t in [.5,1,2,3,5,10,20,30,40,50,60,70]:
        gap=float(runs['ready-seed']['gap_tps'])
        points.append(dict(target_tps=t,gap_budget_ms=1000/t,speedup_vs_ready_seed=t/gap,
            native_stream_once_GBps=13.035*t,checkpoint_budget_MB=359.115/t,
            checkpoint_demand_GBps_if_unchanged=float(runs['ready-seed']['gap_source_B'])*t/1e9,
            max_GB_per_token_two_idle_probes=2*140.1/t))
    (root/'conditional_budgets.csv').write_text(table(points))
    print('stages with guard headers',len(stages),'nonzero or missing guard receipts',
        [(d['stage'],d['node'],d.get('exit')) for d in stages if d.get('exit')!='0'])
if __name__=='__main__':extra(Path(sys.argv[1]))
