"""Every case of warpgrid's tests/deepseek1214/vectors.tsv, recomputed by EXECUTING the official code.

The table was written by a hand port. Here each expected value must also come out
of the pinned kernel.py/model.py, run through minitile/minitorch.
"""
import types
import unittest

import numpy as np

import formats as fm
import official
import warpgrid_src

M, K, E = official.load()
import minitorch as t  # noqa: E402

NS = types.SimpleNamespace


def setUpModule():
    if not warpgrid_src.available():
        raise unittest.SkipTest(warpgrid_src.UNAVAILABLE)


def table():
    cases = {}
    for line in warpgrid_src.show("tests/deepseek1214/vectors.tsv").decode().splitlines()[1:]:
        case, op, role, name, ty, shape, cmp, vals = line.split("\t")
        a = np.array([int(v, 16) for v in vals.split(",")], dtype=np.uint32)
        a = a.view(np.float32 if ty == "f32" else np.int32).reshape([int(s) for s in shape.split("x")])
        c = cases.setdefault(case, NS(op=op, i={}, o={}))
        (c.i if role == "in" else c.o)[name] = a if role == "in" else (a, cmp)
    return cases


CASES = table() if warpgrid_src.available() else {}


def f32(a):
    return t.Tensor(np.array(a, dtype=np.float32), t.float32)


def b16(a):
    x = t._wrap(np.asarray(a), t.bfloat16)
    if not np.array_equal(x.a, a):
        raise ValueError("input is not BF16")
    return t.Tensor(x.a.copy(), t.bfloat16)


def quant(c, kind):
    block = int(c.i["block"][0])
    x = c.i["x"][None]
    if kind == 8:
        codes, s = K.act_quant(b16(x), block, "ue8m0", t.float8_e8m0fnu)
        y = K.act_quant(b16(x), block, "ue8m0", t.float8_e8m0fnu, True)
        codes = codes.a
    else:
        sd = t.float8_e4m3fn if c.i["e4m3_scale"][0] else t.float8_e8m0fnu
        codes, s = K.fp4_act_quant(b16(x), block, False, sd)
        y = K.fp4_act_quant(b16(x), block, True, sd)
        codes = fm.fp4_unpack(codes.a)
    return {"y": y.a[0], "codes": codes[0].astype(np.int32), "scales": s.float().a[0]}


def hc_self(**k):
    return NS(norm_eps=1e-20, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, **k)


def triple(r):
    return {"pre": r[0].a[0, 0], "post": r[1].a[0, 0], "comb": r[2].a[0, 0]}


def stack(c):
    """The real Block.forward, twice, with linear test functions in place of attention and MoE."""
    h, d = c.i["h"], len(c.i["h"])
    x = f32(np.tile(h, (1, 1, 4, 1)))
    used, carry = [], M.make_identity_pre_mix(x, 4)
    sub = lambda i: (lambda v, *_: f32(c.i["sub_a"][i]) * v + f32(c.i["sub_b"][i]))
    for layer in range(2):
        b = object.__new__(M.Block)
        b.__dict__.update(_params={}, _mods={})
        for k, v in hc_self().__dict__.items():
            setattr(b, k, v)
        a, f = 2 * layer, 2 * layer + 1
        for name, j in (("attn", a), ("ffn", f)):
            setattr(b, f"hc_{name}_fn", f32(c.i["fn"][j]))
            setattr(b, f"hc_{name}_scale", f32(c.i["scale"][j]))
            setattr(b, f"hc_{name}_base", f32(c.i["base"][j]))
            setattr(b, f"{name}_norm", M.RMSNorm(d, 1e-20))
            setattr(b, name, sub(j))
        real = b.hc_pre
        b.hc_pre = lambda s, p, real=real: (used.append(p.a[0, 0].copy()), real(s, p))[1]
        x, carry = M.Block.forward(b, x, 0, carry, None)
    used.append(carry.a[0, 0])
    return {"pre_used": np.array(used), "streams": x.a[0, 0], "y": M.Block.hc_pre(None, x, carry).a[0, 0]}


def route(c):
    n = len(c.i["logits"])
    g = NS(weight=f32(np.eye(n)), gate_temp=1.0, score_func="sqrtsoftplus", topk=int(c.i["k"][0]),
           bias=f32(c.i["bias"]), bias_vl=f32(c.i["bias_vl"]), norm_topk_prob=True,
           route_scale=float(c.i["route_scale"][0]))
    mask = t.Tensor(np.array([bool(c.i["is_image"][0])]), t.bool)
    w, ids = M.Gate.forward(g, f32(c.i["logits"][None]), mask)
    return {"ids": ids.a[0].astype(np.int32), "weights": w.a[0]}


def run(c):
    op, i = c.op, c.i
    if op == "act_quant_fp8":
        return quant(c, 8)
    if op == "act_quant_fp4":
        return quant(c, 4)
    if op == "hc_sinkhorn":
        return triple(K.hc_split_sinkhorn(f32(i["mixes"][None, None]), f32(i["scale"]), f32(i["base"])))
    if op == "hc_mixes":
        return triple(M.Block.hc_mixes(hc_self(), f32(i["streams"][None, None]), f32(i["fn"]), f32(i["scale"]), f32(i["base"])))
    if op == "hc_pre":
        return {"y": M.Block.hc_pre(None, f32(i["streams"][None, None]), f32(i["pre"][None, None])).a[0, 0]}
    if op == "hc_post":
        return {"y": M.Block.hc_post(None, f32(i["sub"][None, None]), f32(i["residual"][None, None]),
                                     f32(i["post"][None, None]), f32(i["comb"][None, None])).a[0, 0]}
    if op == "hc_stack":
        return stack(c)
    if op == "route":
        return route(c)
    if op == "swiglu":
        e = NS(w1=lambda x: f32(i["gate"][None]), w3=lambda x: f32(i["up"][None]), w2=lambda x: x,
               swiglu_limit=float(i["limit"][0]))
        return {"y": M.Expert.forward(e, f32(i["gate"][None]), f32(i["weight"][None])).a[0]}
    if op == "rope_freqs":
        p = M.precompute_freqs_cis(int(i["dim"][0]), 2, int(i["original_seq_len"][0]), float(i["base"][0]),
                                   float(i["factor"][0]), int(i["beta_fast"][0]), int(i["beta_slow"][0])).a[1]
        return {"freqs": np.arctan2(p.imag.astype(np.float64), p.real.astype(np.float64))}
    if op == "rope_apply":
        angle = t.outer(t.tensor(i["pos"].astype(np.int64)), f32(i["freqs"]))
        x = f32(i["x"][None, None])
        return {"y": M.apply_rotary_emb(x, t.polar(t.ones_like(angle), angle), bool(i["inverse"][0])).a[0, 0]}
    if op == "compress_group":
        norm = M.RMSNorm(16, 1e-20)
        norm.weight = f32(i["norm_w"])
        s = NS(compress_ratio=2, wkv=lambda x: f32(i["kv"][None]), wgate=lambda x: f32(i["score"][None]), norm=norm)
        return {"y": M.Compressor.forward(s, b16(np.zeros((1, 2, 16), np.float32)), 0).a[0, 0]}
    if op == "sink_attention":
        y = K.sparse_attn(b16(i["q"][None, None, None]), b16(i["kv"][None]), f32(i["sink"]),
                          t.Tensor(i["idxs"][None, None].copy(), t.int32), float(i["scale"][0]))
        return {"y": y.a[0, 0, 0]}
    raise KeyError(op)


class Vectors(unittest.TestCase):
    if not CASES:
        def test_unavailable(self):
            self.skipTest(warpgrid_src.UNAVAILABLE)


def _case(name, c):
    def test(self):
        out = run(c)
        for key, got in out.items():
            want, cmp = c.o[key]
            self.assertEqual(got.shape, want.shape, key)
            if cmp == "exact":
                np.testing.assert_array_equal(got, want, key)
                continue
            kind, tol = cmp.split(":")
            tol = float(tol) * (np.abs(want) if kind == "rel" else 1)
            if c.op == "sink_attention":  # the official kernel also rounds its output to BF16
                want = want.astype(np.float64)
                tol = tol + np.ldexp(1.0, np.frexp(np.maximum(np.abs(want), 1e-30))[1] - 9)
            err = np.abs(got.astype(np.float64) - want)
            self.assertTrue((err <= tol).all(), f"{key}: max err {err.max():.3g}")
    return test


for _n, _c in CASES.items():
    setattr(Vectors, "test_" + _n, _case(_n, _c))

if __name__ == "__main__":
    unittest.main()
