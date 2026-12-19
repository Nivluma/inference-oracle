"""Validate a paired, single-request greedy native run before recording a result.

Keep original files intact. Separate the first visible decision, inter-token
gaps and EOS. Device traffic counters are software requests, not disk sensors.
"""
import envelope
import hashlib,json,math,re,statistics,sys
from pathlib import Path
import os
DATA = Path(os.environ.get("INFERENCE_ORACLE_DATA", Path(__file__).resolve().parents[1] / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tracecore"))
from verify_reuse import verify
from trace_admit import parse,EXPERT
from traffic_check import check
from pin_transfer import inventory
def fields(row):
    return dict(re.findall(r'(\w+)=([^ ,)]+)',row))
def one(text,expr):
    rows=re.findall(expr,text,re.M)
    if len(rows)!=1:raise ValueError((expr,len(rows)))
    return rows[0]
def metrics(path,reference=None):
    path=Path(path)
    raw=path.read_text()
    meta=json.loads(raw.splitlines()[0])
    envelope.check(meta,raw)
    assert meta['meta']['model']=='1589ebaad349c28fa53ee02584ff0b48c1728522'
    assert re.fullmatch('[0-9a-f]{40}',meta['meta']['source'])
    assert raw.count('=== node ')==2
    parts=raw.split('=== node 1 ===\n')[1].split('=== node 2 ===\n')
    signature=verify(path,1)
    if reference is not None and signature!=verify(reference,1):
        raise ValueError('prompt/logit/route/output divergence')
    inp,decisions,routes,ids=signature
    n,seq,outputs,cache,scratch,cfg=parse(path)
    assert [int(j) for j in inp[0].strip(',').split(',')]==list(map(int,meta['jobs']['1'][-n:]))
    assert int(inp[1])==int(meta['jobs']['1'][-n-1])
    assert len(ids)==len(outputs)==len(decisions) and len(routes)==40*(n+len(outputs)-1)
    for i,out in enumerate(outputs):
        assert int(ids[i])==int(out['id']) and 0<=int(ids[i])<129280
        assert int(out['top'].split('@')[0])==int(ids[i])
    assert not any(x=='1' for x in ids[:-1])
    bank_placements=re.findall(r'^expert_profile=([a-f0-9]{64}) slots=(\d+)$',raw,re.M)
    pins=set()
    if bank_placements:
        assert len(bank_placements)==2 and bank_placements[0]==bank_placements[1]
        digest,num=bank_placements[0]
        prof=next(p for p in map(Path,[str(DATA/'logs'/'profile-v4.txt'),str(DATA/'phase2'/'offline'/'bank56.txt')]) if hashlib.sha256(p.read_bytes()).hexdigest()==digest)
        pins={divmod(int(k),384) for k in prof.read_text().splitlines()}
        assert len(pins)==int(num) and not inventory().keys()&pins
        receipt=re.findall(r'^bank installed_bytes=0 requests=(\d+) rows=(\d+) logical_bytes=(\d+)',raw,re.M)
        last=re.findall(r'^peer_experts requests=(\d+) rows=(\d+) bytes=(\d+)$',raw,re.M)
        assert len(receipt)==2 and receipt[0]==receipt[1]==last[-1]
    chunk=re.findall(r'^prefill_mode=official .* chunk_rows=(\d+)$',raw,re.M)
    assert len(chunk)<=1
    check(path,inventory(),pins,list(map(int,inp[0].strip(',').split(','))),int(chunk[0]) if chunk else n)
    times=[float(x['seconds']) for x in outputs]
    assert all(0<t<1800 for t in times)
    eos=ids[-1]=='1'
    count=len(ids)-int(eos)
    assert count>0
    gaps=times[1:count]
    stop=times[-1] if eos else 0
    load=float(one(raw,r'^load_s=(\S+) prompt='))
    assert 0<load<1800
    result=dict(file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),revision=meta['meta'],started=meta['start'],
        prompt_ids=list(map(int,inp[0].strip(',').split(','))),input_tokens=n,visible_tokens=count,accepted_tokens=count,
        rejected_tokens=0,proposed_tokens=0,eos=eos,output_ids=list(map(int,ids)),logit_vectors=len(decisions),routes=len(routes),
        parity_reference=reference and str(reference),load_s=load,ttft_after_load_s=times[0],prompt_including_head_tps=n/times[0],
        eos_s=stop,engine_end_to_end_tps=count/(load+sum(times)),gaps=len(gaps),gap_s=sum(gaps),nodes=[])
    if gaps:
        def delta(rows,k):
            assert len(rows)==len(times)
            return (float(rows[count-1][k])-float(rows[0][k]))/len(gaps)
        t=delta(cache,'source')
        local=delta(cache,'local_expert_hit_bytes')
        sc=delta(scratch,'hit_bytes')
        peer=delta([fields(x) for x in raw.splitlines() if x.startswith('peer_experts ')],'bytes') if pins else 0
        assert abs(t+local+sc+peer-240*EXPERT-22912)<0.1
        result.update(accepted_gap_tps=len(gaps)/sum(gaps),p50_s=statistics.median(gaps),p95_s=sorted(gaps)[math.ceil(.95*len(gaps))-1],
            per_gap=dict(source_B=t,local_experts_B=local,scratch_B=sc,peer_experts_B=peer,scratch_write_B=delta(scratch,'written_bytes'),
            dense_local_file_B=delta(cache,'local_reads')-local,cold_wait_s=delta(cache,'cold_wait_s'),io_s=delta(cache,'io_s'),gemv_s=delta(cache,'gemv_s')))
    for i,s in enumerate(parts,1):
        node={}
        for key,pat in [('guard','guard exit=0 '),('accounting','accounting '),('metal',r'\[ds1214_metal_stats\] '),('rdma','peer activation_bytes=')]:
            node[key]=fields(one(s,'^('+pat+'.*)$'))
        guard=node['guard']
        assert int(guard['node'])==i and int(node['accounting']['node'])==i and int(guard['thermal_peak']) in (0,1)
        assert int(guard['sampled_peak_KiB'])<=5500*1024 and float(guard['peak_sampled_MiB'])-float(guard['swap_start_MiB'])<32
        if 'phase2 grouped=' in s:node['group']=fields(one(s,r'^(phase2 grouped=.*)$'))
        if pins:node['bank']=fields(one(s,r'^(bank installed_bytes=.*)$'))
        result['nodes'].append(node)
    assert result['nodes'][0]['rdma']==result['nodes'][1]['rdma']
    return result
if __name__=='__main__':
    p=Path(sys.argv[1])
    result=metrics(p,*sys.argv[2:])
    with p.with_suffix('.json').open('x') as out:json.dump(result,out,indent=2)
    print('VERIFIED',p,result['visible_tokens'],result.get('accepted_gap_tps'),result['engine_end_to_end_tps'])
