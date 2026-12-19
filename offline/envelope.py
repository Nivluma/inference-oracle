"""Require the original two-rank command, clocks and guard receipts, even for speculative runs."""
import os
from datetime import datetime
import math,re,hashlib
from pathlib import Path

def environment(header):
    values={}
    for rank in ('1','2'):
        args=header['jobs'][rank]
        assert args[0]=='env'
        kv=[arg.split('=',1) for arg in args if str(arg).startswith('DS1214_')]
        opt=dict(kv)
        assert len(kv)==len(opt) and opt.get('DS1214_METAL_REUSE')=='1' and opt.get('DS1214_METAL_REUSE_MAX_MIB')=='64'
        assert opt.get('DS1214_LOGIT_HASH')=='1' and opt.get('DS1214_PREFILL')=='official'
        values[rank]=opt
    assert values['1']==values['2'] and set(header['jobs'])=={'1','2'}
    peer=header['jobs']['2']
    assert peer[-1]=='--peer' and header['jobs']['1'][:len(peer)-1]==peer[:-1]
    assert header['jobs']['1'][len(peer)-1:len(peer)+1]==['/models/deepseek-v41-flash-1214','experiments/meta']
    return values['1']

def check(meta,raw):
    opts=environment(meta)
    begin=datetime.fromisoformat(meta['start'])
    assert begin.tzinfo is not None and 1797335425<=begin.timestamp()<meta['guard_end']<=1797378625
    assert meta['guard_end']-begin.timestamp()<=1800
    # Archive receipts identify the historical guard, not its redacted release copy.
    assert meta['guard'] == '510409dc387ef4bee7cd19e5389b8bd8e0334f54b79fc914531c3e529fe0df75'
    historical = os.environ.get('NIVLUMA_NODE_GUARD')
    source = Path(historical) if historical else Path(__file__).resolve().parents[1]/'provenance'/'node_guard.py'
    expected = meta['guard'] if historical else '520e45b35bb75c89a3541c6cdb2cd4100eaa6b92d66095f5a29f87069a90bf08'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
    assert raw.count('backend=metal_large_gemv')==1 and raw.count('prefill_mode=official batch=gemv batch_max_rows=128')==1
    assert len(re.findall(r'^=== node [12] ===$',raw,re.M))==2
    for i,s in enumerate(raw.split('=== node ')[1:],1):
        assert s.startswith(str(i)+' ===\n')
        def receipt(tag):
            items=[z for z in s.splitlines() if z.startswith(tag)]
            assert len(items)==1
            return dict(re.findall(r'(\w+)=([^ ,)]+)',items[0]))
        st=receipt('[ds1214_metal_stats] ')
        g=receipt('guard exit=0 ')
        assert 0<int(g['sampled_peak_KiB'])<=5500*1024 and int(g['node'])==i
        assert st['reuse']=='1' and 0<float(st['pool_peak_mib'])<=float(st['ceiling_mib'])<=64
        assert 0<float(st['gpu_s'])<1800 and int(st['dispatches'])>0 and int(st['hits'])>0
        assert float(g['peak_sampled_MiB'])>=max(float(g['swap_start_MiB']),float(g['end_MiB']))
        assert float(g['peak_sampled_MiB'])-float(g['swap_start_MiB'])<32
        assert g['thermal_peak'] in ('0','1')
    return opts

def check_calls(calls,opts,raw):
    for c in calls:
        for key in ('draft_source','target_source','draft_base','target_base','peer_logical','activation_bytes','scratch_read','scratch_write','kv_allocated'):
            assert c[key].isdigit() and 0<=int(c[key])<2**40
        assert int(c['peer_logical'])%18800640==int(c['scratch_read'])%18800640==int(c['scratch_write'])%18800640==0
        assert int(c['target_base'])>0 and int(c['activation_bytes'])>0
        if 'DS1214_DSPARK' not in opts:assert int(c['draft_source'])==int(c['draft_base'])==0
    if opts.get('DS1214_VERIFY_HEAD')=='1':
        sizes=[int(c['proposed'])+1 for c in calls]
        assert list(map(int,re.findall(r'^verify_head rows=(\d+) launches=32 ',raw,re.M)))==sizes
        assert len(re.findall(r'^draft_head rows=5 launches=32$',raw,re.M))==raw.count('draft_timing pos=')
    if 'DS1214_VERIFY_READS' in opts:
        plans=re.findall(r'^verify_reads n=(\d+) width=(\d+) groups=(\d+) experts=(\d+)$',raw,re.M)
        assert len(plans)==len(calls)
        for (n,w,g,k),c in zip(plans,calls):
            assert int(n)==1+int(c['proposed']) and w==opts['DS1214_VERIFY_READS']
            assert int(g)<=int(k)<=int(g)*int(w) and int(k)<=int(n)*240
