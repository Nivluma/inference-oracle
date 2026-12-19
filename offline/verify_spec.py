"""Audit a speculation run against an independently saved ordinary greedy control."""
import envelope
import hashlib, json, math, re, sys
from pathlib import Path
from score import verify,fields,one
from route_metrics import get

def parse_ids(s):
    assert re.fullmatch(r'(?:\d+,)+',s)
    result=list(map(int,s[:-1].split(',')))
    assert all(0<=x<129280 and x!=129264 for x in result)
    return result
def audit_calls(calls,width,ids,n,cap):
    k=1
    hist=[dict(off=i,attempts=0,reached=0,accepted=0) for i in range(width)]
    proposed=accepted=0
    for j,d in enumerate(calls):
        inp,target=map(lambda key:parse_ids(d[key]),('inputs','target'))
        assert k<len(ids) and ids[k-1]!=1 and ids[k-1]==inp[0]
        assert int(d['call'])==j and int(d['pos'])==n+k-1
        assert len(inp)==len(target) and 1<=len(inp)<=min(width+1,cap-k)
        used=1
        for i in range(len(inp)-1):hist[i]['attempts']+=1
        for i,g in enumerate(inp[1:]):
            hist[i]['reached']+=1
            if target[i]==1 or g!=target[i]:break
            hist[i]['accepted']+=1
            used+=1
        assert ids[k:k+used]==target[:used] and used==int(d['used'])
        assert int(d['proposed'])==len(inp)-1 and int(d['rejected'])==len(inp)-used
        assert int(d['accepted'])==used-1 and int(d['eos'])==int(target[used-1]==1)
        assert 0<=float(d['draft_s'])<1800 and 0<float(d['verify_s'])<1800
        proposed+=len(inp)-1
        accepted+=used-1
        k+=used
    assert k==len(ids) and (k==cap or ids[-1]==1) and 1 not in ids[:-1]
    return proposed,accepted,hist

def suffix(seq,cap):
    n=len(seq)
    if not cap:return []
    for length in range(min(16,n-1),0,-1):
        for i in range(n-length-1,max(0,n-4096)-1,-1):
            if seq[i:i+length]!=seq[-length:]:continue
            take=[]
            for v in seq[i+length:i+length+cap]:
                if v in (0,1):break
                take.append(v)
            if take:return take
    return []

def provenance(mode,raw,jobs,prompt,ids,calls,width,cap):
    import collections
    choices=collections.defaultdict(list)
    stages=collections.defaultdict(list)
    adaptive='DS1214_DSPARK=adaptive' in jobs
    assert ('DS1214_EDIT_DRAFT=1' in jobs)==(mode=='user_span')
    if mode!='dspark_metal_gemv':assert not any(str(x).startswith('DS1214_DSPARK=') for x in jobs)
    cursor=None
    if mode=='dspark_metal_gemv':
        assert int(adaptive)+int('DS1214_DSPARK=fixed' in jobs)==1
    for line in raw.splitlines():
        if line.startswith(('draft_choice ','draft_stage ')):
            d=fields(line)
            (choices if line.startswith('draft_choice ') else stages)[int(d['pos'])].append(d)
    k=1
    expected=[]
    for c in calls:
        limit=min(width,cap-k-1)
        pos=int(c['pos'])
        inputs=parse_ids(c['inputs'])
        if mode=='causal_suffix':guesses=suffix(prompt+ids[:k],limit)
        elif mode=='user_span':
            from user_span import lookup
            guesses,source=lookup(prompt,ids[:k],limit,cursor)
            cursor=source+int(c['used']) if source is not None and int(c['used'])>=4 else None
        elif not limit:guesses=[]
        else:
            rows=choices.pop(pos)
            stages_here=stages.pop(pos)
            assert [int(d['stage']) for d in stages_here]==[0,1,2]
            assert all(3<=int(d['experts'])<=15 and int(d['rows'])==15 for d in stages_here)
            assert 1<=len(rows)<=limit
            guesses=[]
            stopped=False
            for i,r in enumerate(rows):
                assert int(r['offset'])==i and not stopped
                g=int(r['id'])
                conf=float(r['confidence_logit'])
                assert 0<=g<129280 and math.isfinite(conf) and float(r['margin'])>=0
                stopped=g in (1,129264) or (adaptive and i>0 and conf<0)
                if not stopped:guesses.append(g)
            assert stopped or len(rows)==limit
        assert inputs[1:]==guesses
        used=int(c['used'])
        expected.extend((pos+j,l) for j in range(used,len(inputs)) for l in range(40))
        k+=used
    assert not choices and not stages
    actual=[]
    for row in raw.splitlines():
        if not row.startswith('discarded_route '):continue
        _,p,l,*entries=row.split()
        pairs={int(k):float(w) for k,w in (v.split('@') for v in entries)}
        assert len(entries)==len(pairs)==6 and all(0<=x<384 and 0<=v<=1.50001 for x,v in pairs.items())
        assert abs(sum(pairs.values())-1.5)<2e-5
        actual.append((int(p),int(l)))
    assert actual==expected

def metrics(path,reference):
    assert __debug__
    raw=Path(path).read_text()
    prompt,digests,ref_routes,baseline=verify(reference,1)
    meta=json.loads(raw.splitlines()[0])
    opts=envelope.check(meta,raw)
    assert meta['meta']['model']=='1589ebaad349c28fa53ee02584ff0b48c1728522'
    assert re.fullmatch('[0-9a-f]{40}',meta['meta']['source'])
    assert not ('failed:' in raw or 'Traceback' in raw) and raw.count('guard exit=0')==2
    assert one(raw,r'prompt=([0-9,]+) greedy n=(\d+)')==prompt
    n=prompt[0].count(',')
    assert list(map(int,meta['jobs']['1'][-n:]))==parse_ids(prompt[0])
    assert int(meta['jobs']['1'][-n-1])==int(prompt[1])
    outs=re.findall(r'^verified (\d+) id=(\d+) since_load_s=(\S+) top=(\d+)@',raw,re.M)
    assert [v[1] for v in outs]==baseline==[v[3] for v in outs]
    assert all(int(v[0])==i for i,v in enumerate(outs))
    ids=list(map(int,baseline))
    assert re.findall(r'^logits_sha256 (\d+) ([a-f0-9]{64})$',raw,re.M)==digests
    assert get(path)==ref_routes
    mode,width=one(raw,r'^speculation draft=(\w+) width=(\d+)$')
    width=int(width)
    assert 0<=width<=16 and (mode=='causal_suffix' or mode=='user_span' and width>0 or mode=='dspark_metal_gemv' and 1<=width<=5)
    calls=[dict(re.findall(r'(\w+)=(\S+)',s)) for s in raw.splitlines() if s.startswith('verification call=')]
    envelope.check_calls(calls,opts,raw)
    p,a,h=audit_calls(calls,width,ids,n,int(prompt[1]))
    provenance(mode,raw,meta['jobs']['1'],parse_ids(prompt[0]),ids,calls,width,int(prompt[1]))
    rejected=[s for s in raw.splitlines() if s.startswith('discarded_route ')]
    assert len(rejected)==(p-a)*40 and all(len(s.split())==9 for s in rejected)
    total=fields(one(raw,r'^(verified_total .*)$'))
    count=len(ids)-int(ids[-1]==1)
    assert count>1 and [int(total[k]) for k in ['visible','eos','calls','proposed','accepted','rejected']]==[count,int(ids[-1]==1),len(calls),p,a,p-a]
    times=[float(v[2]) for v in outs]
    assert times==sorted(times) and times[0]>0 and all(math.isfinite(t) for t in times)
    assert abs(float(total['gaps_s'])-(times[count-1]-times[0]))<.01
    load=float(one(raw,r'^load_s=(\S+) prompt='))
    assert 0<load<1800 and 0<times[-1]<=float(total['total_s'])+.01
    batches=re.findall(r'^release_batch count=(\d+) since_load_s=(\S+)$',raw,re.M)
    assert batches and all(0<float(t)<1800 for _,t in batches)
    if batches:
        assert [int(x[0]) for x in batches]==[1]+[int(c['used']) for c in calls]
        assert all(float(t)>=v for t,v in zip([b for length,b in batches for _ in range(int(length))],times))
    nodes=[]
    for i,s in enumerate(raw.split('=== node ')[1:],1):
        assert s.startswith(str(i)+' ===\n')
        node={key:fields(one(s,'^('+pat+'.*)$')) for key,pat in [('guard','guard exit=0 '),('accounting','accounting '),('metal',r'\[ds1214_metal_stats\] '),('rdma','peer activation_bytes=')]}
        g=node['guard']
        assert int(g['node'])==int(node['accounting']['node'])==i and 0<=int(g['thermal_peak'])<=1
        assert 0<int(g['sampled_peak_KiB'])<=5500*1024 and float(g['peak_sampled_MiB'])-float(g['swap_start_MiB'])<32
        assert int(node['metal']['dispatches'])>0 and float(node['metal']['gpu_s'])>0
        nodes.append(node)
    assert len(nodes)==2 and nodes[0]['rdma']==nodes[1]['rdma']
    return dict(path=str(path),reference=str(reference),sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),revision=meta['meta'],prompt_ids=parse_ids(prompt[0]),
      mode=mode,width=width,calls=len(calls),proposed=p,accepted_draft=a,rejected=p-a,position_counts=h,
      discarded_route_sets=len(rejected),draft_s=sum(float(d['draft_s']) for d in calls),verify_s=sum(float(d['verify_s']) for d in calls),
      visible=count,eos=ids[-1]==1,output_ids=ids,ttft_after_load_s=times[0],load_s=load,whole_vocab_checks=len(ids),
      release_batches=batches,decision_ready_s=times[:count],accepted_gap_tps=(count-1)/float(total['gaps_s']),engine_end_to_end_tps=count/(load+float(total['total_s'])),nodes=nodes)

if __name__=='__main__':
    path,ref=map(Path,sys.argv[1:])
    out=metrics(path,ref)
    with path.with_suffix('.json').open('x') as f:json.dump(out,f,indent=2)
    print('VERIFIED',path,out['visible'],out['accepted_draft'],out['rejected'],out['accepted_gap_tps'])
