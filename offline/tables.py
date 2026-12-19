"""Derive quality, packed microbenchmark and speculative tables without model access."""
import csv, hashlib, json, math, statistics, sys
from pathlib import Path
from rollup import L, read, sha, table
def event_rows(path,prefix):
    return [json.loads(s[len(prefix):]) for s in path.read_text().splitlines() if s.startswith(prefix)]
def formats():
    result=[]
    for key in ('realpack1','lowbit1'):
        doc=read(L/(key+'.json'))
        raw=L/(key+'.log')
        assert doc.get('sha256',doc.get('source_sha256'))==sha(raw)
        rows=[json.loads(s) for s in raw.read_text().splitlines() if s.startswith('{"event"')]
        assert rows[-1]==doc['summary'] and rows[-1]['parity_pass']
        samples=[r for r in rows if r['event']=='format' and r.get('source','native_1214')=='native_1214']
        assert len(samples)==(48 if key=='realpack1' else 42)
        for name in sorted({r.get('arm',r.get('format')) for r in samples}):
            s=[r for r in samples if r.get('arm',r.get('format'))==name]
            assert len(s)==6 and all(r['rows']*r['cols']==5120*2304 for r in s)
            size=sum(r['bytes'].get('packed_file',r['bytes'].get('serialized')) for r in s)
            bpw=size*8/(len(s)*5120*2304)
            errors=[r['projection_distortion']['relative_l2'] if 'projection_distortion' in r else
                r['activations'][0]['packed_fp64_vs_native_raw_fp64']['relative_l2'] for r in s]
            if key=='realpack1':
                assert size==doc['formats'][name]['measured_matrix_files_B']
            else:
                entry=next(a for a in doc['totals'] if a['format']==name)
                assert entry['sample_serialized_bytes']==size and math.isclose(statistics.mean(errors),entry['mean_projection_relative_l2'])
            # Scale exactly six measured matrices to 15,360 experts with unchanged non-routed payload.
            projected=size*7680
            med=lambda k:statistics.median(r['seconds']['metal'][k] for r in s)*1e6
            result.append(dict(probe=key,arm=name,measured_matrices=6,measured_serialized_B=size,bpw=bpw,
                projected_all_routed_B=projected,projected_payload_total_B=projected+221518882544,
                mean_projection_rel_l2=statistics.mean(errors),max_projection_rel_l2=max(errors),
                pack_median_ms=1000*statistics.median(r['seconds'].get('pack',r['seconds'].get('pack_and_validate')) for r in s),
                metal_median_us=med('median_gpu'),metal_wall_median_us=med('median_wall')))
    return sorted(result,key=lambda d:d['bpw'])
def teacher():
    for key in ('order','mixed'):
        f=L/('teacher1-compare-'+key+'.log')
        out=read(f.with_suffix('.json'))
        assert sha(f)==out['analysis_sha256']
        for stem,k in [('native','native'),(key,'other')]:
            assert sha(L/('teacher1-'+stem+'.log'))==out[k+'_sha256']
        points=event_rows(f,'point ')
        assert [p['i'] for p in points]==list(range(out['positions']))
        avg=lambda k:statistics.mean(p[k] for p in points)
        for k,v in [('native_ppl',math.exp(avg('native_nll'))),('candidate_ppl',math.exp(avg('candidate_nll'))),
                    ('top1_agreement',avg('same')),('top5_overlap',avg('top5')/5),('mean_kl',avg('kl'))]:
            assert math.isclose(out[k],v,rel_tol=1e-8)
        yield out
def main(root):
    seen=list(csv.DictReader((root/'runs.csv').open()))
    grades=[]
    spec=[]
    positions=[]
    for m in seen:
        tag=m['tag']
        if m.get('passed'):
            q=read(L/(tag+'.grade.json'))
            assert q['log_sha256']==m['log_sha256']
            assert str(q['grade']['passed'])==m['passed']
            grades.append({k:m[k] for k in ['tag','track','category','prompt_tokens','visible_tokens','passed','reason','eos','ttft_after_load_s','gap_tps','engine_e2e_tps']}|
                dict(prompt_sha256=q['prompt_sha256'],reference=q['expected'],answer=q['grade']['details'].get('decoded_text','')))
        if not m['draft']:continue
        d=read(L/(tag+'.json'))
        ref=read(Path(d['reference']).with_suffix('.json'))
        assert d['output_ids']==ref['output_ids'] and d['prompt_ids']==ref['prompt_ids']
        assert d['sha256']==m['log_sha256']
        spec.append({k:m[k] for k in ['tag','control','draft','width','visible_tokens','proposed','accepted_draft','rejected','discarded_route_sets','draft_s','verify_s','gap_tps','engine_e2e_tps','flush_gap_tps','mean_visible_gap_ms','flush_batch_p95_ms']}|
            dict(calls=d['calls'],control_gap_tps=ref['accepted_gap_tps'],visible_gap_ratio=d['accepted_gap_tps']/ref['accepted_gap_tps'],
                e2e_ratio=d['engine_end_to_end_tps']/ref['engine_end_to_end_tps'],
                control_post_first_incl_stop_s=ref['gap_s']+ref['eos_s'],
                post_first_incl_stop_s=m['post_first_through_stop_s'],
                incl_stop_ratio=(ref['gap_s']+ref['eos_s'])/float(m['post_first_through_stop_s'])))
        for v in d['position_counts']:
            assert 0<=v['accepted']<=v['reached']<=v['attempts']
            positions.append(dict(tag=tag,position=v['off']+1,attempts=v['attempts'],reached=v['reached'],accepted=v['accepted'],
                        conditional_rate=v['accepted']/v['reached'] if v['reached'] else None))
    frozen=[d for d in grades if d['tag'].startswith('q-')]
    assert len(frozen)==22 and len({d['prompt_sha256'] for d in frozen})==22
    for name,items in [('quality',grades),('retrieval',[d for d in grades if d['tag'].startswith('ctx-')]),
       ('speculation',spec),('acceptance',positions),('projection',formats()),('fixed_prefix',list(teacher()))]:
        if items:(root/(name+'.csv')).write_text(table(items))
    print('frozen',sum(d['passed']=='True' for d in frozen),'/',len(frozen),'all graded',len(grades),'verification arms',len(spec))
if __name__=='__main__':main(Path(sys.argv[1]))
