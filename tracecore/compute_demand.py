"""Reconstruct linear MACs, useful attention work, dispatches and native bytes.

For the short sustained runs only. Use actual shape samples from the audited
headers. One multiply and one add count as two FLOPs. No peak chip rate is
assumed. Time, allocation and bandwidth are separate observations.
"""
from collections import Counter
from pathlib import Path
import os
DATA = Path(os.environ.get("INFERENCE_ORACLE_DATA", Path(__file__).resolve().parents[1] / "data"))
import math
import re
import sys

from trace_admit import EXPERT, ROW_BYTES, parse

SHAPES = {k:(t,int(a),int(b)) for k,t,a,b in re.findall(
    r'^(\S+) (F8_E4M3|I8|BF16|F32) \[(\d+), (\d+)\]$',(DATA / 'logs' / 'audit.log').read_text(),re.M)}


def linear(case, key, count=1, groups=1, peer=False):
    kind,rows,width=SHAPES[key]
    values=rows*width*(2 if kind=='I8' else 1)
    if rows%groups:raise ValueError('groups')
    if kind=='I8':payload=values//2+values//32
    elif kind=='F8_E4M3':payload=values+values//1024
    elif kind=='BF16':payload=values*2
    else:payload=values*4
    if peer:case['peer_B']+=count*payload
    if kind=='I8':case['routed_B']+=count*payload
    else:case['dense_B']+=count*payload
    case['matmul']+=count*2*values
    if kind=='F32' or values<262144:return
    dispatch=1 if peer else math.ceil(rows/groups/4096)*groups
    case[kind]+=count*dispatch


def estimate(pos):
    length=pos+1
    if not 2<=length<=128:raise ValueError('short decode only')
    c=Counter()
    for proj in ('wq_a','wq_b','wkv','wo_a','wo_b'):
        linear(c,'layers.0.attn.'+proj+'.weight',40,8 if proj=='wo_a' else 1,proj in ('wq_b','wo_b'))
    for name in ('hc_attn_fn','hc_ffn_fn','ffn.gate.weight'):
        linear(c,'layers.0.'+name,40)
    for proj in ('w1','w2','w3'):
        linear(c,'layers.0.ffn.shared_experts.'+proj+'.weight',40)
        linear(c,'layers.0.ffn.experts.0.'+proj+'.weight',240)
    linear(c,'layers.1.engram.wkv.weight',2)
    linear(c,'layers.2.attn.compressor.wkv.weight',3)
    linear(c,'layers.2.attn.compressor.wgate.weight',3)
    linear(c,'layers.20.attn.compressor.wkv.weight')
    for proj in ('wq_b','weights_proj'):
        linear(c,'layers.2.attn.indexer.'+proj+'.weight',8)
    updates=1+3*(length%2==0)
    linear(c,'layers.2.attn.indexer.wk.weight',updates)
    linear(c,'head.weight')
    # Two HC scales and bases, gate bias, sinks, q/kv and two layer norms.
    c['dense_B']+=40*((2*(3+24)+384+64)*4+(1280+512+2*5120)*2)
    # Engram q/k, compressor and indexer norms and final norm.
    c['dense_B']+=2*2*4*5120*2+updates*(512+128)*2+5120*2
    c['rows_B']=5120*2+2*24*(256+8)
    # Useful query-key and value products. Masked slots and softmax excluded.
    c['attention']=4*64*512*(40*length+18*(length//2)+20*length)
    c['index']=2*32*128*(3*(length//2)+5*length)
    return c


def check(path):
    n,seq,out,cache,_,_=parse(path)
    if len(seq)>128 or n<2 or out[-1]['id']!='1':raise ValueError('unsupported prompt or stop')
    raw=path.read_text()
    if 'prefill_mode=official batch=gemv batch_max_rows=128' not in raw:
        raise ValueError('require standard batched GEMV')
    charges=Counter()
    for i in range(1,len(out)):
        c=estimate(n+i-1)
        delta=lambda k:int(cache[i][k])-int(cache[i-1][k])
        logical=delta('local_reads')+delta('cumulative_ram_hits_bytes')-delta('local_expert_hit_bytes')+c['peer_B']
        if c['dense_B']!=logical or c['routed_B']!=240*EXPERT or c['rows_B']!=ROW_BYTES:
            raise ValueError(('payload',path,i,c,logical))
        if i<len(out)-1:charges+=c
    # Include prefill and EOS for checks against process-lifetime telemetry.
    counts=[tuple(map(int,r)) for r in re.findall(
        r'^\[ds1214_metal_stats\] reuse=1 dispatches=(\d+) \(mxfp4=(\d+) fp8=(\d+) bf16=(\d+)\)',raw,re.M)]
    if len(counts)!=2 or any(d!=a+b+e for d,a,b,e in counts):
        raise ValueError('missing or inconsistent GPU telemetry')
    remote=[tuple(map(int,r)) for r in re.findall(r'^peer_experts requests=(\d+) rows=(\d+)',raw,re.M)]
    if len(remote)!=len(out):raise ValueError('peer telemetry')
    prompt=len(set(key for step in seq[:n] for key in step))
    local_routed=(prompt+(len(out)-1)*240-remote[-1][0])*4
    # First input row has no ratio-two index queries. Shared experts process
    # all prompt rows together. Output head runs exactly once per decision.
    fp8=(c['F8_E4M3']-80-160)*len(seq)-3+160*len(out)
    bf16=(c['BF16']-32)*len(seq)+32*len(out)
    expected=[(local_routed,fp8,bf16),(4*remote[-1][1],80*len(seq),0)]
    if sorted(r[1:] for r in counts)!=sorted(expected):raise ValueError(('dispatch',counts,expected))
    gaps=len(out)-2
    seconds=sum(float(row['seconds']) for row in out[1:-1])
    dispatches=sum(charges[t] for t in ('F8_E4M3','I8','BF16'))/gaps
    work=sum(charges[t] for t in ('matmul','attention','index'))/gaps
    print('PASS',path,'decode+EOS byte ledgers',len(out)-1,'all Metal dispatches N1/N2',*[sum(row) for row in expected])
    print('visible gaps',gaps,'mean per-gap FLOPs, logical bytes and dispatches',
          {key:round(val/gaps,4) for key,val in charges.items()})
    print('accounted GFLOP/gap',round(work/1e9,6),'observed useful GFLOP/s',round(work*gaps/seconds/1e9,5))
    print('target_TPS accounted_TFLOP/s total_Metal_dispatches/s budget_us_per_dispatch_if_serial')
    for rate in (1,3,5,10,20,30,40,50,60,70):
        print(rate,round(rate*work/1e12,6),round(rate*dispatches,2),round(1e6/(rate*dispatches),4))


if __name__=='__main__':
    print('Derived workloads. Linear and useful attention/index products only.')
    print('Excludes normalization, quantization, softmax, HC mixing beyond linear projections, and other overhead.')
    print('Throughput is end-to-end delivered useful work across two nodes, including CPU. No GPU peak inference.')
    for file in sys.argv[1:]:check(Path(file))
