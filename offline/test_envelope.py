import unittest,sys,json,re
import os
from pathlib import Path
DATA = Path(os.environ.get("INFERENCE_ORACLE_DATA", Path(__file__).resolve().parents[1] / "data"))
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tracecore")]
from envelope import check,check_calls
class TestGuards(unittest.TestCase):
    def test_both(self):
        raw=(DATA / 'phase2' / 'logs' / 'b1-math-mixed.log').read_text()
        meta=json.loads(raw.splitlines()[0])
        self.assertIn('DS1214_PACKED_PEER',check(meta,raw))
        for k in ['1','2']:
            h=json.loads(raw.splitlines()[0])
            h['jobs'][k]=[v for v in h['jobs'][k] if not str(v).startswith('DS1214_PACKED_PEER=')]
            with self.assertRaises(AssertionError):check(h,raw)
        for row in [raw.replace('reuse=1','reuse=0'),raw.replace('pool_peak_mib=','pool_peak_mib=99'),
                    raw.replace('backend=metal','backend=no'),re.sub(r'sampled_peak_KiB=\d+','sampled_peak_KiB=0',raw)]:
            with self.assertRaises(AssertionError):check(meta,row)
        with self.assertRaises(AssertionError):check(dict(meta,guard_end=1797378626),raw)
    def test_draft(self):
        raw=(DATA / 'phase2' / 'logs' / 'v-copy-spark.log').read_text()
        opts=check(json.loads(raw.splitlines()[0]),raw)
        calls=[dict(re.findall(r'(\w+)=(\S+)',z)) for z in raw.splitlines() if z.startswith('verification call=')]
        check_calls(calls,opts,raw)
        for key in ('target_base','draft_source','scratch_read','activation_bytes'):
            with self.assertRaises(AssertionError):check_calls([dict(calls[0],**{key:'-1'})],opts,raw)
