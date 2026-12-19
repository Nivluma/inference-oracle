"""Tests for the Track B scripts. The Phase 1 encoder is checked against the real repack.hpp."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import allocate
import archive as ar
import design
import evaluate
import proxy
import quantizers as qz
import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPACK = ar.path("experiments/precision/repack.hpp")
CPP = r'''
#include "repack.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
using namespace precision;
int main(int c,char **v){
    if(std::string(v[1])=="mask"){
        for(int l=0;l<40;l++) for(const char *w:{"w1","w2","w3"}){
            std::vector<Byte> b(16,0x21), a=b;
            transform("layers."+std::to_string(l)+".ffn.experts.7."+w+".weight",b,active());
            std::cout<<(a!=b);
        }
        return 0;
    }
    std::ifstream f(v[2],std::ios::binary);
    std::vector<Byte> b((std::istreambuf_iterator<char>(f)),{});
    if(std::string(v[1])=="2") Palette<2>().roundtrip(b); else Palette<3>().roundtrip(b);
    std::ofstream(v[3],std::ios::binary).write((char*)b.data(),b.size());
}
'''


def build(tmp, patch=False):
    with open(REPACK) as f:
        text = f.read()
    d = os.path.join(tmp, "experiments/precision")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "repack.hpp"), "w") as f:
        f.write(text)
    if patch:
        subprocess.run(["patch", "-s", "-p1", "-i", os.path.join(HERE, "../patches/trial_mask.patch")], cwd=tmp, check=True)
    with open(os.path.join(tmp, "t.cpp"), "w") as f:
        f.write(CPP)
    exe = os.path.join(tmp, "t")
    subprocess.run(["g++", "-O2", "-std=c++20", "-I" + d, os.path.join(tmp, "t.cpp"), "-o", exe], check=True)
    return exe


class Quantizers(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.c, self.s = proxy.mxfp4(self.rng.standard_normal((64, 256)))
        x = proxy.inputs("mild", 4096, 256, self.rng)
        self.h = x.T @ x / len(x)
        self.w = qz.decode(self.c, self.s)

    def cost(self, q, h=None):
        e = qz.decode(q, self.s) - self.w
        return float(np.einsum("ij,jk,ik->", e, self.h if h is None else h, e))

    def test_phase1_encoder_is_the_archived_one(self):
        codes = self.rng.integers(0, 16, (64, 256)).astype(np.uint8)  # all nibbles, also negative zero
        with tempfile.TemporaryDirectory() as tmp:
            exe = build(tmp)
            (codes[:, 0::2] | codes[:, 1::2] << 4).tofile(os.path.join(tmp, "in"))
            for b in (2, 3):
                subprocess.run([exe, str(b), os.path.join(tmp, "in"), os.path.join(tmp, "out")], check=True)
                o = np.fromfile(os.path.join(tmp, "out"), np.uint8).reshape(64, 128)
                got = np.stack([o & 15, o >> 4], -1).reshape(64, 256)
                np.testing.assert_array_equal(got, qz.palette(codes, np.ones((64, 8)), b))

    def test_rates_are_real(self):
        """Each block must fit its byte count: table index, signs, 1 or 2 bits each, or k exact codes."""
        for b in (2, 3):
            t = qz.learn(self.c, self.s, b, np.diag(self.h))
            for q in (qz.palette(self.c, self.s, b, self.h, t), qz.feedback(self.c, self.s, b, self.h, t)):
                m = (q & 7).reshape(-1, 32)
                self.assertTrue(np.array([np.isin(m, u).all(1) for u in t]).any(0).all())
        t = qz.learn(self.c, self.s, 2, np.diag(self.h))
        for k in (1, 2, 4):
            m = (qz.outlier(self.c, self.s, k, self.h, t) & 7).reshape(-1, 32)
            self.assertTrue((np.array([(~np.isin(m, u)).sum(1) for u in t]).min(0) <= k).all())

    def test_signs(self):
        t = qz.learn(self.c, self.s, 3, np.diag(self.h))
        for q in (qz.palette(self.c, self.s, 3, self.h, t), qz.outlier(self.c, self.s, 2, self.h, qz.PHASE1[2]),
                  *qz.residual(self.c, self.s, self.h, t)):
            np.testing.assert_array_equal(q & 8, self.c & 8)

    def test_ordering(self):
        d = np.diag(self.h)
        for b in (2, 3):
            t = qz.learn(self.c, self.s, b, d)
            dg = np.diag(d)
            self.assertLessEqual(self.cost(qz.palette(self.c, self.s, b, self.h), dg), self.cost(qz.palette(self.c, self.s, b), dg))
            self.assertLessEqual(self.cost(qz.palette(self.c, self.s, b, self.h, t), dg), self.cost(qz.palette(self.c, self.s, b, self.h), dg))
            self.assertLess(self.cost(qz.feedback(self.c, self.s, b, self.h, t)), self.cost(qz.palette(self.c, self.s, b, self.h, t)))

    def test_residual_base_needs_only_base_bits(self):
        t = qz.learn(self.c, self.s, 3, np.diag(self.h))
        base, full = qz.residual(self.c, self.s, self.h, t)
        q = np.repeat(qz.block_loss(self.c, t, np.diag(self.h)[None] * np.repeat(self.s, 32, 1) ** 2).argmin(-1), 32, 1)
        for i, u in enumerate(t):
            for pair in (u[:2], u[2:]):
                got = np.unique(base[(q == i) & np.isin(full & 7, pair)] & 7)
                self.assertLessEqual(len(got), 1)


class Allocation(unittest.TestCase):
    def test_solver(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            d = np.stack([np.zeros(9), *(np.sort(rng.random((2, 9)), axis=0) * rng.random(9))])
            c = np.array([17., 14, 10])[:, None] * rng.random(9)
            budget = c.sum(1)[2] + rng.random() * (c.sum(1)[0] - c.sum(1)[2])
            ch = allocate.solve(d, c, budget)
            got = d[ch, range(9)].sum()
            self.assertLessEqual(c[ch, range(9)].sum(), budget + 1e-9)
            grid = np.array(np.meshgrid(*[range(3)] * 9, indexing="ij")).reshape(9, -1)
            cost = sum(c[grid[i], i] for i in range(9))
            best = sum(d[grid[i], i] for i in range(9))[cost <= budget].min()
            self.assertGreaterEqual(got, best - 1e-12)
            self.assertLessEqual(got - best, d.max() + 1e-12)  # at most one item away from the optimum

    def test_split_has_no_shared_prompt(self):
        def ids(name):
            with open(ar.path("logs", name)) as f:
                for line in f:
                    if line.startswith("load_s="):
                        return line.split("prompt=")[1].split()[0].strip(",")
            with open(ar.path("experiments", "chat-" + name.split("-")[-1][:-4] + ".json")) as f:
                return ",".join(map(str, json.load(f)["prompt"]))
        fit = {ids(n) for n in allocate.FIT}
        self.assertFalse(fit & {ids(n) for v in allocate.HELD.values() for n in v})


class Evaluation(unittest.TestCase):
    def test_statistics(self):
        self.assertAlmostEqual(stats.signed_rank([1, 2, 3, 4, 5]), 2 / 32)
        self.assertAlmostEqual(stats.sign_test([1] * 9 + [-1]), 2 * 11 / 1024)
        self.assertAlmostEqual(float(stats.margin(-np.log(.8))), np.log(4))
        self.assertAlmostEqual(stats.z(.975), 1.959964, 5)

    def test_archive_counts(self):
        r = {a: evaluate.rows_of(a) for a in ("teacher", *ar.ARMS)}
        self.assertEqual({len(v) for v in r.values()}, {18})
        self.assertEqual(sum(x["phase"] == "prefill" for x in r["3"]), 4)
        # every palette arm was scored against the same native run
        for a in ar.ARMS:
            self.assertEqual([x["nll_ref"] for x in r[a]], [x["nll_ref"] for x in r["mixed"]])

    def make(self, shift_ar=0.0, prompts=120, seed=0):
        rng = np.random.default_rng(seed)
        out = []
        for arm in ("null", "x"):
            for p in range(prompts):
                for i in range(340):
                    ph = "prefill" if i < 170 else "ar"
                    a = float(rng.exponential(.5)) + 1e-6
                    b = max(1e-9, a + rng.normal(0, .02) * min(a, 1) + (shift_ar if arm == "x" and ph == "ar" else 0))
                    out.append(dict(arm=arm, prompt=p, phase=ph, nll_ref=a, nll_trial=b, kl=0.0, top1_ref=1, top1_trial=1))
        return out

    def test_rule(self):
        self.assertEqual(evaluate.judge(self.make())["x"]["verdict"], "PASS")
        r = evaluate.judge(self.make(shift_ar=.03))["x"]  # damage only during decoding must not be averaged away
        self.assertEqual((r["prefill"]["verdict"], r["ar"]["verdict"], r["verdict"]), ("PASS", "FAIL", "FAIL"))
        self.assertEqual(evaluate.judge(self.make(prompts=20))["x"]["verdict"], "INCONCLUSIVE")


class Design(unittest.TestCase):
    def test_runs_to_allocation(self):
        """Plan -> (made-up) runs with two sensitive groups -> effects -> allocation that protects those layers."""
        rng = np.random.default_rng(1)
        truth = np.full(16, -.02)
        truth[[1, 14]] = -.8  # W1/W3 of layers 4-9, W2 of layers 32-35
        rows = [dict(mask=m, prompt=p, phase=ph, margin_change=float(x @ truth + rng.normal(0, .1)))
                for ph in ("prefill", "ar") for p in range(12) for m, x in zip(design.plan(), design.matrix(design.plan()))]
        est = design.fit(rows, boot=200)
        for ph in est:
            self.assertLess(max(abs(v["effect"] - t) for v, t in zip(est[ph].values(), truth)), .05)
        with tempfile.TemporaryDirectory() as tmp:
            s, o = os.path.join(tmp, "s.json"), os.path.join(tmp, "o.json")
            with open(s, "w") as f:
                json.dump(design.sensitivity(est), f)
            subprocess.run([sys.executable, os.path.join(HERE, "allocate.py"), "--budget", "store", "--sensitivity", s, "--out", o],
                           check=True, capture_output=True)
            with open(o) as f:
                r = json.load(f)
        native = [row.count("0") / 384 for row in r["choice"]]
        hot = [l for l in range(40) if 4 <= l < 10 or 32 <= l < 36]
        self.assertNotEqual(r["status"], "PROVISIONAL")
        self.assertGreater(min(native[l] for l in hot), max(native[l] for l in range(40) if l not in hot))

    def test_masks_select_the_planned_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = build(tmp, patch=True)
            for m in design.plan()[:6] + [0, 0xffff]:
                env = dict(os.environ, TRIAL_BITS="3", TRIAL_MASK=hex(m))
                got = subprocess.run([exe, "mask"], env=env, capture_output=True, text=True, check=True).stdout
                want = "".join(str((m >> (next(g for g, (a, b) in enumerate(design.GROUPS) if a <= l < b) + (8 if w == 2 else 0))) & 1)
                               for l in range(40) for w in (1, 2, 3))
                self.assertEqual(got, want)

    def test_balance(self):
        x = design.matrix(design.plan())
        self.assertEqual(len(set(design.plan())), 40)
        self.assertTrue((x.sum(0) == 20).all())
        self.assertTrue(np.array_equal((2 * x - 1).T @ (2 * x - 1), 40 * np.eye(16)))


if __name__ == "__main__":
    unittest.main()
