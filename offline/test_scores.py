import os
from pathlib import Path
DATA = Path(os.environ.get("INFERENCE_ORACLE_DATA", Path(__file__).resolve().parents[1] / "data"))
import json, re, tempfile, unittest, sys, contextlib, io
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tracecore")]
import score
def fixture():
    raw=(DATA / 'logs' / 'extended-v6-repeat.log').read_text()
    prompt,limit=re.search(r'prompt=([0-9,]+) greedy n=(\d+)',raw).groups()
    meta={'meta':{'model':'1589ebaad349c28fa53ee02584ff0b48c1728522','source':'98277090652b931bf9580f9f5c0b49dad8db7889'},'start':'test','jobs':{'1':[limit,*prompt.strip(',').split(',')]}}
    actual=json.loads((DATA / "phase2" / "logs" / "control.log").read_text().splitlines()[0])
    meta.update(start=actual["start"],guard=actual["guard"],guard_end=actual["guard_end"],jobs=actual["jobs"])
    # Fixture only. Old SSH outputs were interleaved. Split records for the new parser.
    lines=[json.dumps(meta),'=== node 1 ===','accounting node=1']
    second=['=== node 2 ===','accounting node=2']
    for s in raw.splitlines():
        if ('node=2 ' in s or s.startswith('[ds1214_metal_stats] reuse=1 dispatches=22424') or
          s.startswith('bank installed_bytes') and 'bank_read_s=0 ' not in s or
          s.startswith('peer activation_bytes') and s in lines):second.append(s)
        else:lines.append(s)
    return '\n'.join(lines+second)+'\n'
class Tests(unittest.TestCase):
    def test_counts(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            p=Path(d)/'archive.log'
            s=fixture()
            p.write_text(s)
            r=score.metrics(p,str(DATA / 'logs' / 'extended-v6-2560.log'))
            self.assertEqual((r['visible_tokens'],r['gaps']),(79,78))
            self.assertAlmostEqual(r['accepted_gap_tps'],.2493112,6)
            for x in ['guard exit=0','logits_sha256 22 ','route 24 7 ','output 78 id=', 'peer activation_bytes=','scratch hits=','prompt=0,']:
                self.assertIn(x,s)
                p.write_text(s.replace(x,'invalid ',1))
                with self.assertRaises((AssertionError,ValueError,KeyError,IndexError)):score.metrics(p)
