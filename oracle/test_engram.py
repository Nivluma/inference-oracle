"""Official engram.py, executed, against warpgrid's sidecar files and its C++ hash.

No embedding table is loaded: this checks which rows would be read, not their contents.
"""
import json
import os
from pathlib import Path
import subprocess
import types
import unittest

import numpy as np

import official
import warpgrid_src as ws

M, K, E = official.load()
import minitorch as t  # noqa: E402

def setUpModule():
    if not ws.available():
        raise unittest.SkipTest(ws.UNAVAILABLE)


META = os.environ.get("ENGRAM_META", Path(__file__).resolve().parents[1] / "data" / "experiments" / "meta")

CPP = r'''
#include "deepseek_config.hpp"
#include <cstdio>
#include <iostream>
int main(int argc,char **argv){
    ink::DeepSeekConfig c;
    if(argc!=2 || !c.load_engram_meta_from_dir(argv[1])) return 2;
    std::vector<int32_t> h; int32_t id,rows[24];
    while(std::cin>>id) h.push_back(id);
    for(size_t p=0;p<h.size();p++) for(int l=0;l<2;l++){
        c.engram_hash_token(l,h,int(p),rows);
        for(int i=0;i<24;i++) std::printf("%u%c",uint32_t(rows[i]),i==23?'\n':' ');
    }
}
'''


class Tok:
    """What transformers' fast tokenizer exposes to build_compressed_token_map."""

    def __init__(self):
        from tokenizers import Tokenizer
        self.backend_tokenizer = Tokenizer.from_file(os.path.join(official.REF, "tokenizer.json"))

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


def args(max_len=4096):
    with open(os.path.join(official.REF, "inference/config.json")) as f:
        cfg = json.load(f)
    return types.SimpleNamespace(**{k: v for k, v in cfg.items() if k.startswith("engram_")}, max_batch_size=1,
                                 max_seq_len=max_len)


class Engram(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a = args()
        cls.tok = Tok()
        cls.layout = E.EngramLayout.from_args(a)
        # the constructor asserts that the compressed vocabulary has the configured 99,092 entries
        cls.state = E.NgramHashState(a, cls.layout, cls.tok)
        with open(os.path.join(META, "engram.json")) as f:
            cls.meta = json.load(f)
        with open(os.path.join(META, "dsv41_token_map.json")) as f:
            cls.map = json.load(f)

    def test_layout_fits_table(self):
        for primes, rows in zip(self.layout.primes, self.layout.num_embeddings):
            self.assertEqual(sum(p for g in primes for p in g), rows)

    def test_sidecars(self):
        s = self.state
        mine = s.token_map.a.tolist()
        self.assertEqual(len(mine), len(self.tok))
        self.assertEqual(mine, self.map[:len(mine)])
        print(f"\ntoken map: {len(mine)} official entries equal; sidecar has {len(self.map)}")
        self.assertEqual(s.primes.a.reshape(2, -1).tolist(), [list(np.ravel(r)) for r in self.meta["primes"]])
        self.assertEqual(s.offsets.a.tolist(), self.meta["offsets"])
        self.assertEqual(s.multipliers.a.tolist(), self.meta["multipliers"])
        self.assertEqual(s.pad_id, self.map[2])

    def test_native_hash(self):
        src = os.path.join(ws.BUILD, "engram_hash.cpp")
        os.makedirs(ws.BUILD, exist_ok=True)
        with open(src, "w") as f:
            f.write(CPP)
        exe = ws.compile_cpp(src, "engram_hash")
        rng = np.random.default_rng(1214)
        n = 3000
        ids = rng.integers(0, len(self.tok), n)
        ids[:6] = [0, 2, 2, 1, 2, 0]  # padding id inside the text
        ids = ids.astype(np.int64)
        out = subprocess.run([exe, META], input=" ".join(map(str, ids)), capture_output=True, text=True, check=True)
        native = np.array(out.stdout.split(), dtype=np.int64).reshape(n, 2, 24)
        tokens = t.Tensor(ids[None], t.int64)
        pre = self.state(tokens, 0).a[0]
        np.testing.assert_array_equal(native, pre)
        # and token by token, through the official cache
        st = E.NgramHashState(args(), self.layout, self.tok)
        cut = 700
        self.assertTrue(np.array_equal(st(tokens[:, :cut], 0).a[0], pre[:cut]))
        for p in range(cut, cut + 200):
            self.assertTrue(np.array_equal(st(tokens[:, p:p + 1], p).a[0, 0], pre[p]))
        self.assertTrue((pre >= 0).all() and (pre.max(axis=(0, 2)) < np.array(self.layout.num_embeddings)).all())


if __name__ == "__main__":
    unittest.main()
