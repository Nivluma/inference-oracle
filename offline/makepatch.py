"""Produce a patch of new or modified files in a physical experiment snapshot."""
import sys,difflib
from pathlib import Path
def patch(old,new):
    for p in sorted(new.rglob('*')):
        if not p.is_file():continue
        assert not p.is_symlink()
        name=p.relative_to(new).as_posix()
        base=old/name
        if base.is_file() and base.read_bytes()==p.read_bytes():continue
        assert name.startswith(('src/models/deepseek1214/','tests/deepseek1214/')),name
        a=base.read_text().splitlines(True) if base.exists() else []
        b=p.read_text().splitlines(True)
        h=difflib.unified_diff(a,b,'a/'+name if base.exists() else '/dev/null','b/'+name)
        sys.stdout.writelines(h)
if __name__=='__main__':patch(*map(Path,sys.argv[1:]))
