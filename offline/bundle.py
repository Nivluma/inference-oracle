"""Local internal review copy. Run from the research root with final committed evidence."""
import argparse,hashlib,io,json,re,subprocess,tarfile,zipfile,os,stat
from pathlib import Path
def git(repo,*args):
    return subprocess.check_output(['git','-C',repo,*args])
def digest(data):
    return hashlib.sha256(data).hexdigest()
def main(location,final):
    window=json.loads(Path('phase2/control/window.json').read_text())
    if final:
        assert Path('phase2/logs/release-final.log').is_file()
        assert not git('.','status','--porcelain','--','phase2',':!phase2/review')
        assert not git('warpgrid','status','--porcelain')
    fields={}
    location.mkdir(parents=True,exist_ok=True)
    zip_path=location/'Warpgrid-Phase2-review.zip'
    with zipfile.ZipFile(zip_path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        listing={}
        def put(name,data,mode=0o644):
            assert not Path(name).is_absolute() and '..' not in Path(name).parts and name not in listing
            assert not name.endswith(('.safetensors','.dylib','.bin','.pt','.npz','.pkl','.pem','.key','.whl','.gguf','.pyc'))
            assert not re.search(rb'BEGIN [A-Z ]*PRIVATE KEY|hf_[0-9a-zA-Z]{25,}|github_pat_[a-zA-Z0-9_]{20,}|ghp_[a-zA-Z0-9]{25,}|sk-[a-zA-Z0-9_-]{30,}|Authorization: Bearer [0-9a-zA-Z]',data),name
            i=zipfile.ZipInfo(name,(2026,12,15,0,0,0))
            i.external_attr=(stat.S_IFREG|(mode&0o755))<<16
            z.writestr(i,data,compress_type=zipfile.ZIP_DEFLATED)
            listing[name]=digest(data)
        for repo,kind,paths in [('.','evidence',['phase2','scripts','logs','reports','reviews','experiments']),
                               ('warpgrid','source',['AGENTS.md','LICENSE','src','tests/deepseek1214','third_party'])]:
            base=window[kind]
            head=git(repo,'rev-parse','HEAD').strip().decode()
            assert git(repo,'merge-base',head,base).strip().decode()==base
            fields[kind]=dict(base=base,head=head)
            put('history/'+kind+'.txt',git(repo,'log','--reverse','--format=fuller',base+'..'+head))
            put('history/'+kind+'.refs',git(repo,'show-ref','--tags'))
            put('patches/'+kind+'.patch',git(repo,'diff','--binary',base,head,'--',*paths))
            if kind=='source':
                put('patches/source-series.mbox',git(repo,'format-patch','--stdout','--binary',base+'..'+head))
            with tarfile.open(fileobj=io.BytesIO(git(repo,'archive',head,*paths))) as tf:
                for f in tf:
                    if f.isdir():continue
                    assert f.isreg(),f.name
                    put(('warpgrid/' if repo!='.' else '')+f.name,tf.extractfile(f).read(),f.mode)
        for rel in ('experiments/meta/engram.json','experiments/meta/dsv41_token_map.json','references/official1214/shards.txt','coordination/deadline'):
            p=Path(rel)
            assert p.resolve()==p.absolute() and p.is_file()
            put(rel,p.read_bytes())
        put('history/commits.json',json.dumps(fields,indent=2).encode())
        put('START-HERE.txt',b'''NIVLUMA / Warpgrid DeepSeek 1214 / Phase 2
Internal review only. The raw receipts contain infrastructure names, private addresses and local paths.
Start with phase2/EXECUTIVE.md and phase2/REPORT.md. Tables are in phase2/results.
Reproduction and rollback are in phase2/docs/REPRODUCE.md. See history/commits.json for both repositories.
The patches are alternative views of the same changes. The source snapshot already includes them.
From this folder, verify with sha256sum -c SHA256SUMS. No credentials, executable builds or checkpoint shards are needed.
No live experiments are authorized by this archive. Keep original sources and logs intact.
''')
        manifest=''.join(f'{v}  {k}\n' for k,v in sorted(listing.items()))
        put('SHA256SUMS',manifest.encode())
    with zipfile.ZipFile(zip_path) as z:
        assert len(z.namelist())==len(listing)
        for k,v in listing.items():assert digest(z.read(k))==v
    sha=digest(zip_path.read_bytes())
    with (location/'SHA256SUMS').open('x') as f:f.write(f'{sha}  {zip_path.name}\n')
    print(zip_path,len(listing),'members',zip_path.stat().st_size,'bytes',sha)
    if zip_path.stat().st_size>75000000:
        with zip_path.open('rb') as f,(location/'PARTS.sha256').open('x') as checks:
            i=0
            while data:=f.read(64000000):
                i+=1
                name=zip_path.name+f'.part{i:03d}'
                with (location/name).open('xb') as o:o.write(data)
                checks.write(f'{digest(data)}  {name}\n')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('output',type=Path)
    cli.add_argument('--final',action='store_true')
    a=cli.parse_args()
    main(a.output,a.final)
