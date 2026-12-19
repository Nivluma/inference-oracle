"""Offline paired-run evidence table. Only validated, hash-linked artifacts qualify.

Run from research root. No calls to models or nodes. The per-run JSON and raw
logs are canonical for prompt IDs, timing fields, command lines and receipts.
"""
import contextlib, csv, hashlib, io, json, math, re, statistics, sys
from pathlib import Path
import score,verify_spec,envelope

L=Path('phase2/logs')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def optional(j,k):return float(j[k]) if k in j else None

def collect(j,strict=True):
    raw=Path(j.get('file',j.get('path')))
    assert raw.parent==L and sha(raw)==j['sha256'] and raw.suffix=='.log',raw
    text=raw.read_text()
    h=json.loads(text.splitlines()[0])
    assert j['revision']==h['meta'] and len(h['jobs'])==2 and h['guard_end']<=1797378625
    spec='mode' in j
    ref=j.get('reference') if spec else j['parity_reference']
    if strict:
        with contextlib.redirect_stdout(io.StringIO()):
            actual=(verify_spec.metrics if spec else score.metrics)(raw,ref)
        assert json.loads(json.dumps(actual))==j,raw
    tag=raw.stem
    args=h['jobs']['1']
    opts=envelope.check(h,text)
    track='B' if 'DS1214_PACKED_PEER' in opts else 'A'
    seen=j['output_ids']
    count=len(seen)-int(j['eos'])
    ttft=j['ttft_after_load_s']
    assert count==j.get('visible',j.get('visible_tokens'))
    nt=len(j['prompt_ids'])
    assert seen[-1]!=1 or j['eos']
    if spec:
        release=[float(t) for k,t in j['release_batches'] for _ in range(int(k))][:count]
        assert len(release)==count
        times=[y-x for x,y in zip(release,release[1:])]
    else:
        times=[float(score.fields(z)['seconds']) for z in text.splitlines() if z.startswith('output ')][1:count]
    assert len(times)==count-1 and all(t>=0 and math.isfinite(t) for t in times)
    m=dict(tag=tag,track=track,case=h['meta']['case'],utc=h['start'],source=h['meta']['source'],revision=h['meta']['model'],
        log_sha256=j['sha256'],control=ref,cache=h['meta']['cache'],bank_sha256=opts.get('DS1214_BANK'),
        prompt_tokens=nt,visible_tokens=count,eos=j['eos'],gaps=len(times),load_s=j['load_s'],
        prefill_with_head_tps=nt/ttft,ttft_after_load_s=ttft,ttft_incl_load_s=ttft+j['load_s'],
        gap_tps=j.get('accepted_gap_tps'),engine_e2e_tps=j['engine_end_to_end_tps'],
        time_basis='flushed batches' if spec else 'per-step timers',
        gap_ms_p50=1000*statistics.median(times) if times else None,
        gap_ms_p95=1000*sorted(times)[math.ceil(.95*len(times))-1] if times else None,
        draft=j.get('mode'),width=j.get('width'),proposed=j.get('proposed',0),
        accepted_draft=j.get('accepted_draft',0),rejected=j.get('rejected',0),
        draft_s=j.get('draft_s'),verify_s=j.get('verify_s'),discarded_route_sets=j.get('discarded_route_sets',0))
    # Include the final stop decision in a separate post-first-token measure.
    m['post_first_through_stop_s']=count/m['engine_e2e_tps']-j['load_s']-ttft
    m['gap_tps_through_stop']=len(times)/m['post_first_through_stop_s'] if times else None
    m['exclusive_stop_s']=m['post_first_through_stop_s']-sum(times) if j['eos'] else None
    if 'DS1214_TILED_PEER' in opts and not spec:
        from work_checks import tile
        u=tile(raw)
        m['tiled_mode']=u['tiled_mode']
        m['tile_rows']=u['tile_rows']
        m['tiled_frames_saved']=u['tiled_checks']['saved_rdma_frames'][0]
        m['tiled_peer_staging_avoided_B']=u['tiled_checks']['saved_weight_upload_bytes_n1_n2'][0]
        m['tiled_local_matrix_staging_avoided_B']=u['tiled_checks']['local_saved_bytes'][0]
    if spec:
        from work_checks import verify
        checked=verify(raw)
        assert not checked['scratch_or_source_mismatches'],(raw,checked)
        m['verified_target_input_rows']=checked['rows']
        if 'DS1214_TILED_PEER' in opts:
            m.update(tiled_mode='window-dense',tile_rows=int(opts['DS1214_TILED_PEER_ROWS']),
                     tiled_frames_saved=280*checked['rows']-checked['projection_frames'],
                     tiled_peer_staging_avoided_B=3358720000*(checked['rows']-checked['tiles']))
        m['flush_gap_tps']=len(times)/sum(times)
        # Multiple choices published together have a real zero inter-arrival gap.
        # Separate the burst interval from wall time amortized over ready tokens.
        m['simultaneous_gaps']=times.count(0)
        m['mean_visible_gap_ms']=1000*sum(times)/len(times)
        bursts=[v for v in times if v>0]
        m['flush_batch_p50_ms']=1000*statistics.median(bursts)
        m['flush_batch_p95_ms']=1000*sorted(bursts)[math.ceil(.95*len(bursts))-1]
        calls=[score.fields(s) for s in text.splitlines() if s.startswith('verification call=')]
        for k in ['draft_source','target_source','draft_base','target_base','peer_logical','activation_bytes','scratch_read','scratch_write']:
            m['verify_calls_'+k+'_B']=sum(int(c[k]) for c in calls)
    if 'per_gap' in j:
        for k,v in j['per_gap'].items():m['gap_'+k]=v
    grade=raw.with_suffix('.grade.json')
    if grade.exists():
        q=read(grade)
        assert q['case']==m['case'] and q['log_sha256']==j['sha256'] and q['visible_ids']==seen[:count]
        m.update(category=q['category'],passed=q['grade']['passed'],reason=q['grade']['reason'])
    m['quality_trace']='DS1214_QUALITY_TRACE' in opts
    m['sensitivity_after_generation']='DS1214_SENSE' in opts
    if track=='B':
        assert tag.endswith('-mixed')
        comparison=read(L/('compare-'+tag[:-6]+'.json'))
        assert comparison['packed']==tag and comparison['native']==tag[:-6]+'-native'
        m.update(control=comparison['native']+'.log',route_set_agreement=comparison['route_set_agreement'],
                 mean_kl=comparison['mean_kl'],aligned_decisions=comparison['matched_history_decisions'])
        z=score.fields(score.one(text,r'^(track_b_peer summary .*)$'))
        assert comparison['served']==z
        m['pilot_calls']=int(z['calls'])
        m['pilot_file_B']=int(z['packed_file_bytes'])
        m['pilot_upload_B']=int(z['metal_weight_upload_bytes'])
    rd=j['nodes'][0]['rdma']
    m.update(activation_B=int(rd['activation_bytes']),matrix_setup_B=int(rd['matrix_setup_bytes']),
            bidirectional_padded_frame_B=int(rd['frames_each_direction'])*int(rd['frame_bytes'])*2)
    if opts.get('DS1214_SPLIT_HEAD')=='1':
        upload=int(score.one(text,r'^split_head_setup local_pinned_bytes=796917760 uploaded_bytes=(\d+) '))
        assert upload==526909440 and int(score.one(text,r'^split_head_peer_setup weight_bytes=(\d+) '))==upload
        assert m['matrix_setup_B'] in (3358720000,3358720000+upload)
        m['original_matrix_counter_B']=m['matrix_setup_B']
        m['matrix_setup_B']=3358720000+upload
        joins=[float(t) for t in re.findall(r'^split_head step=\d+ .*?join_s=(\S+)',text,re.M)]
        assert len(joins)==len(seen)
        if times:
            m['gap_head_join_s']=sum(joins[1:count])/len(times)
            if m['original_matrix_counter_B']==3358720000:
                m['gap_io_s']+=m['gap_head_join_s']
    nodes=[]
    for n,entry in enumerate(j['nodes'],1):
        guard,acc,metal=map(entry.get,['guard','accounting','metal'])
        a=dict(tag=tag,node=n,elapsed_s=float(acc['elapsed_s']),sampled_peak_MiB=int(guard['sampled_peak_KiB'])/1024,
            free_B_exit=int(acc['free_bytes']),swap_base_MiB=float(guard['swap_start_MiB']),
            swap_peak_growth_MiB=float(guard['peak_sampled_MiB'])-float(guard['swap_start_MiB']),
            swap_end_change_MiB=float(guard['end_MiB'])-float(guard['swap_start_MiB']),thermal_peak=int(guard['thermal_peak']),
            gpu_s=float(metal['gpu_s']),metal_wall_s=float(metal['wall_s']),dispatches=int(metal['dispatches']),
            submissions=optional(metal,'cmd_buffers'),host_waits=optional(metal,'host_waits'),pool_MiB=float(metal['pool_peak_mib']))
        storage=re.findall(r'^storage_delta (.*)$',text.split('=== node ')[n],re.M)
        if storage:
            st=json.loads(storage[0])
            if st['available']:
                assert st['scope']=='node-wide' and st['node']==n
                a.update(cpu_core_pct=100*st['child_cpu_s']/st['elapsed'],
                     device_read_B=sum(z['Bytes (Read)'] for z in st['devices']),
                     device_write_B=sum(z['Bytes (Write)'] for z in st['devices']))
                a['device_MBps_read']=a['device_read_B']/st['elapsed']/1e6
        for k in ('group','bank'):
            for field,val in entry.get(k,{}).items():a[field]=float(val)
        if n==2 and track=='B':
            a['adjusted_expert_file_B']=int(a['logical_bytes'])-m['pilot_calls']*18800640+m['pilot_file_B']
        nodes.append(a)
    return m,nodes

def table(rows):
    output=io.StringIO()
    w=csv.DictWriter(output,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    w.writeheader()
    for r in rows:w.writerow({k:format(v,'.10g') if isinstance(v,float) else v for k,v in r.items()})
    return output.getvalue()

def main(folder,strict=True):
    results=[]
    for f in sorted(L.glob('*.json')):
        d=read(f)
        if isinstance(d,dict) and 'engine_end_to_end_tps' in d:
            assert f.stem==Path(d.get('file',d.get('path'))).stem
            results.append(collect(d,strict))
    results.sort(key=lambda pair:pair[0]['utc'])
    runs=[r for r,_ in results]
    nodes=[n for _,row in results for n in row]
    assert len(runs)>0 and len(nodes)==2*len(runs)
    folder.mkdir(exist_ok=True,parents=True)
    for name,data in [('runs',runs),('nodes',nodes),('approximate',[r for r in runs if r['track']=='B'])]:
        (folder/(name+'.csv')).write_text(table(data))
    print('paired validated artifacts',len(runs),'ranks',len(nodes),'graded',sum('passed' in r for r in runs))
if __name__=='__main__':main(Path(sys.argv[1]))
