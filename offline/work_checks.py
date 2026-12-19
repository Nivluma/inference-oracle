"""Reconstruct physical work units from committed and discarded top-six rows."""
from collections import Counter
import json,sys,re
from pathlib import Path
from score import fields,inventory,one
from trace_admit import EXPERT,ROW_BYTES,replay
from prompt_rows import rows
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tracecore"))
from repro_audit import audit_prefill_log_independently,load_shapes,load_bank56_pins

def tile(path):
    v=audit_prefill_log_independently(path,load_shapes(),load_bank56_pins())
    assert v['all_independent_checks_exact'],(path,{k:a for k,a in v['checks'].items() if len(set(a))>1})
    for k,z in v['tiled_checks'].items():
        if k in ['saved_peer_calls','saved_weight_upload_bytes_n1_n2','prefill_wq_wo_frames','single_row_equiv_frames','saved_rdma_frames','local_saved_bytes']:
            assert len(set(z))==1,(path,k,z)
    return v

def verify(path):
    raw=path.read_text()
    h=json.loads(raw.splitlines()[0])
    env=dict(x.split('=',1) for x in h['jobs']['1'] if str(x).startswith('DS1214_'))
    pins=load_bank56_pins()
    n=one(raw,r'prompt=([0-9,]+) greedy n=').count(',')
    slots,threshold=map(int,one(raw,r'^scratch_slots=(\d+) threshold=(\d+)'))
    committed={}
    queue=[]
    windows=[]
    for line in raw.splitlines():
        if line.startswith(('route ','discarded_route ')):
            kind,pos,layer,*ids=line.split()
            key=(int(pos),int(layer))
            z=[(key[1],int(i.split('@')[0])) for i in ids]
            assert len(set(z))==6
            if kind=='route':
                assert key not in committed
                committed[key]=z
            else:queue.append((key,z))
        if line.startswith('verification call='):
            d=dict(re.findall(r"(\w+)=(\S+)",line))
            p=int(d['pos'])
            used=int(d['used'])
            m=int(d['proposed'])+1
            records={(i,l):committed[i,l] for i in range(p,p+used) for l in range(40)}
            records.update(queue)
            queue=[]
            assert set(records)=={(i,l) for i in range(p,p+m) for l in range(40)}
            windows.append((records,d))
    assert not queue
    windows.insert(0,({(i,l):committed[i,l] for i in range(n) for l in range(40)},None))
    tiled=env.get('DS1214_TILE_WINDOWS')=='1'
    if tiled:assert env['DS1214_TILED_PEER']=='dense' and env['DS1214_TILED_PEER_ROWS']=='64'
    else:assert not env.get('DS1214_TILED_PEER')
    tiles=tile_frames=0
    passes=[]
    frames=calls=remote_rows=total_rows=fused=total_bytes=0
    ceil=lambda b:(b+40959)//40960
    for records,d in windows:
        r=len(records)//40
        total_rows+=r
        width=64 if tiled else 1
        for start in range(0,r,width):
            tiles+=1
            tile_frames+=40*sum(ceil(min(width,r-start)*k*4) for k in (1280,32768,8192,5120))
        b=r*40*4*(1280+32768+8192+5120)
        by=Counter(k for row in records.values() for k in row)
        groups=[]
        span=int(env.get('DS1214_VERIFY_READS',1)) if d else 1
        request=0
        for layer in range(40):
            local=[]
            for k,count in sorted(by.items()):
                if k[0]!=layer:continue
                if k in pins:
                    request+=1
                    remote_rows+=count
                    b+=count*40964
                    frames+=ceil(count*20484)+ceil(count*20480)
                    fused+=(count+31)//32
                else:local.append((k,count))
            groups.extend(local[i:i+span] for i in range(0,len(local),span))
        passes.append(groups)
        if d:
            assert b==int(d['activation_bytes']) and request*EXPERT==int(d['peer_logical']),(path,d['call'],b,d['activation_bytes'])
        calls+=request
        total_bytes+=b
    frames+=tile_frames
    if tiled:
        ts=[fields(line) for line in raw.splitlines() if line.startswith('tiled_peer ')]
        assert len(ts)==2
        for t in ts:
            assert int(t['wq_b_calls'])==int(t['wo_b_calls'])==40*tiles
            assert int(t['wq_b_rows'])==int(t['wo_b_rows'])==40*total_rows
            assert int(t['frames'])==tile_frames and int(t['saved_frames'])==total_rows*280-tile_frames
            assert int(t['uploads'])==80 and int(t['saved_weight_upload_bytes'])==(total_rows-tiles)*3358720000
    rdma=[fields(x) for x in raw.splitlines() if x.startswith('peer activation_bytes=')]
    for line in rdma:
        assert (total_bytes,frames)==(int(line['activation_bytes']),int(line['frames_each_direction'])),(path,total_bytes,frames,line)
    bank=[fields(x) for x in raw.splitlines() if x.startswith('bank installed_bytes=')]
    assert len(rdma)==len(bank)==2
    for z in bank:assert (calls,remote_rows,calls*EXPERT)==tuple(int(z[k]) for k in ('requests','rows','logical_bytes'))
    st=fields(one(raw.split('=== node 2 ===')[1],r'^(\[ds1214_metal_stats\] .*)$'))
    assert int(st['fp8'])==tiles*80 and int(st['mxfp4'])==2*fused
    read=replay(passes,n,inventory(),slots,threshold,pins)
    checks=[]
    history=list(map(int,h["jobs"]["1"][-n:]))
    for i,(rec,d) in enumerate(windows[1:],1):
        diff=read[i]-read[i-1]
        size=len(rec)//40
        ids=list(map(int,d['inputs'].strip(',').split(',')))
        assert len(ids)==size
        block=list(rows(history[-3:]+ids))[-48*size:]
        credit=(len(block)-len(set(block)))*264
        history.extend(ids[:int(d['used'])])
        vals=(diff['hits']*EXPERT,diff['writes']*EXPERT,diff['source']+(size-1)*ROW_BYTES-credit)
        obs=tuple(int(d[k]) for k in ['scratch_read','scratch_write','target_source'])
        if vals!=obs:checks.append((i,vals,obs))
    return dict(file=path.name,rows=total_rows,peer_calls=calls,peer_rows=remote_rows,frames_each_way=frames,
                activation_B=total_bytes,tiles=tiles,projection_frames=tile_frames,scratch_or_source_mismatches=checks)
if __name__=='__main__':
    for p in map(Path,sys.argv[1:]):
        v=verify(p)
        print(p.name,len(v['scratch_or_source_mismatches']),str(v['scratch_or_source_mismatches'][:1]))
