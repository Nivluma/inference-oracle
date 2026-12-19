"""Independent longest-match reconstruction from committed IDs and a verified call count."""
FENCES={0,1,128799,128803,128804,128821,128822,129264}
def lookup(prompt,committed,cap,cursor):
    start=max(i for i,v in enumerate(prompt) if v==128803)+1
    end=prompt.index(128804,start)
    assert end>start and len(committed)>0
    if not cap or committed[-1] in FENCES:return [],None
    if cursor is not None and start<=cursor<end and prompt[cursor] not in FENCES:
        source=cursor
        if prompt[cursor]!=committed[-1]:cap=min(4,cap)
    else:
        source=None
        for n in range(min(16,len(committed)),0,-1):
            word=committed[-n:]
            if FENCES.intersection(word):continue
            hits=[i for i in range(start+n-1,end) if prompt[i+1-n:i+1]==word]
            if not hits:continue
            if len(hits)==1 and (n>1 or len(committed)==1):source=hits[0]
            break
        if source is None:return [],None
    out=[]
    for t in prompt[source+1:min(end,source+1+cap)]:
        if t in FENCES:break
        out.append(t)
    return out,source
