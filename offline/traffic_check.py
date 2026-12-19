"""Reconcile logical requests, including Engram reuse and 128-row peer tiles."""
from collections import Counter
import re
from pathlib import Path
from trace_admit import replay,plan,parse,EXPERT
from prompt_rows import rows

def prompt_plan(ids,seq,chunk):
    """Every chunk keeps its preceding token history, but not prior lookup buffers."""
    n=len(ids)
    if not 1<=n<=32768 or not 1<=chunk<=4096 or len(seq)<n:
        raise ValueError('bad prompt schedule')
    result,unique=[],set()
    for start in range(0,n,chunk):
        end=min(n,start+chunk)
        by_id=Counter(k for row in seq[start:end] for k in row)
        result.extend([(k,m)] for k,m in sorted(by_id.items()))
    for j,pair in enumerate(rows(ids)):
        unique.add((j//48//chunk,pair))
    credit=(48*n-len(unique))*264
    return [result]+plan(1,seq[n-1:])[1:],credit

def peer_work(groups,pins):
    calls=positions=0
    for group in groups:
        for k,weight in group:
            if k in pins:
                calls+=(weight+127)//128
                positions+=weight
    return calls,positions

def check(path,inventory,pins,ids,chunk):
    n,seq,outs,cache,scratch,(slots,threshold)=parse(path)
    if n!=len(ids):raise ValueError('wrong input count')
    passes,credit=prompt_plan(ids,seq,chunk)
    actual=replay(passes,n,inventory,slots,threshold,pins)
    remote=re.findall(r'^peer_experts requests=(\d+) rows=(\d+) bytes=(\d+)$',Path(path).read_text(),re.M)
    if len(remote)!=(len(outs) if pins else 0) or len(actual)!=len(outs):
        raise ValueError('wrong receipt count')
    requests=positions=0
    for i,c in enumerate(actual):
        if pins:
            calls,count=peer_work(passes[i],pins)
            requests+=calls
            positions+=count
            if tuple(map(int,remote[i]))!=(requests,positions,requests*EXPERT):
                raise ValueError(('peer count',i,requests,positions,remote[i]))
        c['source']-=credit
        c['hit_bytes']=c['hits']*EXPERT
        c['written_bytes']=c['writes']*EXPERT
        for field in ('misses','hits','writes','evictions','local_expert_hit_bytes','source','written','hit_bytes','written_bytes'):
            row=cache[i] if field in cache[i] else scratch[i]
            if int(row[field])!=c[field]:
                raise ValueError((path,i,field,c[field],row[field]))
    from compute_demand import estimate
    raw=Path(path).read_text()
    suffix=526909440 if 'DS1214_SPLIT_HEAD=1' in raw else 0
    # Beyond the initial prefix the same set of projections is active
    # except for alternating compressor updates. No estimate of runtime.
    for i,row in enumerate(cache):
        local=int(row['local_reads'])
        ram=int(row['cumulative_ram_hits_bytes'])
        if not 0<local<=2**40 or not 0<=ram<=2**40:raise ValueError('cache totals')
        if not i:continue
        shape=estimate(2+((n+i-1)%2))
        delta=lambda k:int(row[k])-int(cache[i-1][k])
        if any(delta(k)<0 for k in ('local_reads','cumulative_ram_hits_bytes','local_expert_hit_bytes')):
            raise ValueError('nonmonotonic local reads')
        if delta('local_reads')+delta('cumulative_ram_hits_bytes')-delta('local_expert_hit_bytes')+suffix+shape['peer_B']!=shape['dense_B']:
            raise ValueError(('dense shape receipt',path,i))
    return credit
