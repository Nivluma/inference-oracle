import unittest,sys,re,tempfile
import os
from pathlib import Path
DATA = Path(os.environ.get("INFERENCE_ORACLE_DATA", Path(__file__).resolve().parents[1] / "data"))
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tracecore")]
from traffic_check import check,peer_work,prompt_plan
from pin_transfer import inventory
def tokens(path):
    return list(map(int,re.search(r'prompt=([0-9,]+) greedy n=',path.read_text())[1].strip(',').split(',')))
class TestTraffic(unittest.TestCase):
    def test_boundaries(self):
        k=(1,22)
        for n in (1,128,129,256,257,1024,1025,2048):
            seq=[[k] for _ in range(n+1)]
            groups,credit=prompt_plan([0]*n,seq,2048)
            self.assertEqual(len(groups),2)
            self.assertEqual(peer_work(groups[0],{k}),((n+127)//128,n))
            self.assertEqual(credit,264*(48*n-16*sum(min(n,i) for i in (2,3,4))))
        groups,c=prompt_plan([0]*129,[[k]]*129,128)
        self.assertEqual(peer_work(groups[0],{k}),(2,129))
        self.assertEqual(c,264*(48*128-144))
    def test_prior(self):
        path=DATA / 'phase2' / 'logs' / 'peer-seed.log'
        pins={divmod(int(k),384) for k in (DATA/'phase2'/'offline'/'bank56.txt').read_text().splitlines()}
        self.assertEqual(check(path,inventory(),pins,tokens(path),128),0)
        with tempfile.TemporaryDirectory() as tmp:
            fake=Path(tmp)/'bad.log'
            fake.write_text(path.read_text().replace('peer_experts requests=','peer_experts requests=9',1))
            with self.assertRaises(ValueError):check(fake,inventory(),pins,tokens(path),128)
    def test_engram(self):
        p=DATA / 'logs' / 'needle-v6-512-control.log'
        ids=tokens(p)
        self.assertEqual(prompt_plan(ids,[[]]*len(ids),1024)[1],1364352)
        # The archived configuration defers all prompt writes. Strict first-touch replay must reject it.
        with self.assertRaisesRegex(ValueError,"writes"):check(p,inventory(),set(),ids,1024)
