"""Aggregate isolated projection results. Report projected bytes separately from actual measurements."""
from pathlib import Path
from collections import defaultdict
import statistics as s,hashlib,json,sys
def study(path):
    raw=path.read_text()
    assert raw.count('guard exit=0')==1
    rows=defaultdict(list)
    lines=[json.loads(x) for x in raw.splitlines() if x.startswith('{"event"')]
    for v in lines:
        if v['event']=='format':
            assert v['parity_pass'] and not v['bytes']['checkpoint_read_bytes_during_arm']
            assert v['bytes']['metal_weight_upload']==v['bytes']['packed_payload']
            assert v['activations'][0]['source']=='synthetic_mt19937'
            rows[v['arm']].append(v)
    m=lines[-1]
    assert m['event']=='summary' and m['parity_pass'] and m['matrix_count']%3==0
    assert m['checkpoint_payload_reads']['bytes']==m['matrix_count']*6266880
    ans=dict(setup=lines[0],summary=m,source_sha256=hashlib.sha256(raw.encode()).hexdigest(),formats={})
    for name,r in rows.items():
        assert len(r)==m['matrix_count']
        sample=sum(v['bytes']['packed_file'] for v in r)
        per=sample//(len(r)//3)
        assert sample==per*len(r)//3
        errors=[v['activations'][0]['packed_fp64_vs_native_raw_fp64']['relative_l2'] for v in r]
        ans['formats'][name]=dict(measured_matrix_files_B=sample,per_expert_file_B=per,bits_per_weight=per*8/35389440,
            projected_experts_B=15360*per,projected_equivalent_total_B=510296712944-15360*18800640+15360*per,
            mean_rel_l2=s.mean(errors),worst_rel_l2=max(errors),
            median_wall_us=s.median(v['seconds']['metal']['median_wall'] for v in r)*1e6,
            median_gpu_us=s.median(v['seconds']['metal']['median_gpu'] for v in r)*1e6,
            median_pack_s=s.median(v['seconds']['pack_and_validate'] for v in r))
        print(name,per,'relative L2 %.4f, median %.1f us'%(s.mean(errors),ans['formats'][name]['median_wall_us']))
    return ans
if __name__=='__main__':
    path=Path(sys.argv[1])
    report=study(path)
    with path.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
