"""Regenerate only the existing embedded 1214 shader from its reviewable source."""
from pathlib import Path
import re
root=Path('warpgrid/src/models/deepseek1214/metal')
src=(root/'matrix_kernels.metal').read_bytes()
p=root/'matrix_kernels_source.hpp'
pre,tail=p.read_text().split('SourceBytes[] = {\n')
_,post=tail.split('};\ninline constexpr size_t')
lines=['    '+', '.join(f'0x{v:02X}' for v in src[i:i+16])+',\n' for i in range(0,len(src),16)]
data=pre+'SourceBytes[] = {\n'+''.join(lines)+'};\ninline constexpr size_t'+post
assert bytes(int(x,16) for x in re.findall('0x([0-9A-F]{2})',data))==src
p.write_text(data)
