import sys,unittest
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tracecore")]
from verify_spec import audit_calls
def sample():
    return [dict(call=0,pos=4,used=2,inputs='7,8,9,6,',target='8,3,7,5,',proposed=3,rejected=2,accepted=1,eos=0,draft_s=.1,verify_s=2.),
            dict(call=1,pos=6,used=1,inputs='3,5,',target='1,7,',proposed=1,rejected=1,accepted=0,eos=1,draft_s=.1,verify_s=2.)]
class TestSpec(unittest.TestCase):
    def test_rejection(self):
        p,a,h=audit_calls(sample(),3,[7,8,3,1],4,7)
        self.assertEqual((p,a,h[0]['reached'],h[1]['accepted'],h[2]['reached']),(4,1,2,0,0))
    def test_bad(self):
        for field,value in dict(pos=3,used=1,accepted=3,rejected=1,eos=1,inputs='7,7,9,6,',target='8,8,8,8,',draft_s=-1).items():
            with self.subTest(field=field):
                x=sample()
                x[0][field]=value
                with self.assertRaises(AssertionError):audit_calls(x,3,[7,8,3,1],4,7)

class TestEdit(unittest.TestCase):
    def test_recovery(self):
        from user_span import lookup
        p=[0,128803,2,4,6,8,10,12,14,16,18,20,128804,128822]
        self.assertEqual(lookup(p,[2],16,None),([4,6,8,10,12,14,16,18,20],2))
        self.assertEqual(lookup(p,[2,4,6,8,30],16,6),([12,14,16,18],6))
        self.assertEqual(lookup(p,[18,20],16,None),([],11))
        self.assertEqual(lookup(p,[4,12],16,None),([],None))
        self.assertEqual(lookup(p,[18,128804],16,None),([],None))
