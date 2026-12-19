"""Offline proposal audit on each serial output. No generation time estimates."""
from pathlib import Path
from rollup import read,table
from user_span import lookup

def replay(ref,width):
    j=read(ref)
    ids=j['output_ids']
    prompt=j['prompt_ids']
    assert j['eos'] and ids[-1]==1
    k=1
    calls=offered=accepted=0
    cursor=None
    while k<len(ids):
        guesses,source=lookup(prompt,ids[:k],min(width,96-k-1),cursor)
        offered+=len(guesses)
        used=1
        for g in guesses:
            if ids[k+used-1]!=g:break
            accepted+=1
            used+=1
        calls+=1
        k+=used
        cursor=source+used if source is not None and used>=4 else None
    assert k==len(ids) and calls+accepted==len(ids)-1
    name=ref.name.removesuffix('-serial.json')
    live=ref.with_name(name+'-span-w'+str(width)+'.json')
    if live.exists():
        v=read(live)
        assert ids==v['output_ids'] and (calls,offered,accepted)==(v['calls'],v['proposed'],v['accepted_draft'])
    return dict(prompt=name,width=width,offline_calls=calls,offline_proposed=offered,offline_accepted=accepted,
        offline_discarded=offered-accepted,offline_rows=offered+calls,live_confirmed=live.exists())
if __name__=='__main__':
    print(table([replay(p,w) for p in sorted(Path('phase2/logs').glob('window-*-serial.json')) if read(p)['revision']['case'].startswith('edit-') for w in range(1,17)]),end='')
