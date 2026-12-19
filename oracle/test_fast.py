"""fastkernels must equal the interpreted official kernels bit for bit."""
import unittest

import numpy as np

import fastkernels
import official

M, K, E = official.load()
import minitorch as t  # noqa: E402

rng = np.random.default_rng(99)


def bf(*s):
    """BF16 data with wide dynamic range, exact ties, zeros and scale-boundary maxima."""
    a = rng.standard_normal(s).astype(np.float32) * np.exp2(rng.integers(-12, 8, s[:-1] + (1,))).astype(np.float32)
    a[rng.random(s) < .05] = 0
    a[rng.random(s) < .02] *= 64
    tie = rng.random(s) < .05
    a[tie] = np.ldexp(rng.integers(-31, 32, s)[tie], -4).astype(np.float32)
    return t._wrap(a, t.bfloat16)


def both(f):
    out = []
    for on in (False, True):
        fastkernels.enable(K, on)
        try:
            out.append(f())
        finally:
            fastkernels.enable(K, False)
    return out


def copy(x):
    return t.Tensor(x.a.copy(), x.dtype)


class Fast(unittest.TestCase):
    def same(self, f):
        a, b = both(f)
        for x, y in zip(a, b):
            self.assertEqual(x.a.shape, y.a.shape)
            self.assertTrue(np.array_equal(x.a.view(np.uint8), y.a.view(np.uint8)))

    def test_quant(self):
        for rows, cols in ((1, 32), (3, 64), (33, 128), (70, 512)):
            x = bf(rows, cols)
            x.a[0] = 0
            for dt in (t.float8_e8m0fnu, t.float8_e4m3fn):
                for b in (16, 32):
                    self.same(lambda: (K.fp4_act_quant(copy(x), b, True, dt), *K.fp4_act_quant(copy(x), b, False, dt)))
            self.same(lambda: (K.act_quant(copy(x), 32, "ue8m0", t.float8_e8m0fnu, True),
                               *K.act_quant(copy(x), 32, "ue8m0", t.float8_e8m0fnu)))

    def test_gemm(self):
        t.set_default_dtype(t.bfloat16)
        for rows, n, k in ((1, 32, 32), (2, 64, 64), (35, 320, 256), (1, 1024, 64)):
            x, s = K.act_quant(bf(rows, k), 32, "ue8m0", t.float8_e8m0fnu)
            w8 = rng.integers(0, 127, (n, k)).astype(np.uint8) | (rng.integers(0, 2, (n, k)) << 7).astype(np.uint8)
            s8 = t.Tensor(rng.integers(110, 130, (n // 32, k // 32)).astype(np.uint8), t.float8_e8m0fnu)
            w8 = t.Tensor(w8, t.float8_e4m3fn)
            self.same(lambda: (K.fp8_gemm(x, s, w8, s8, t.float8_e8m0fnu, 32),))
            w4 = t.Tensor(rng.integers(0, 256, (n, k // 2)).astype(np.uint8), t.float4_e2m1fn_x2)
            s4 = t.Tensor(rng.integers(110, 130, (n, k // 32)).astype(np.uint8), t.float8_e8m0fnu)
            self.same(lambda: (K.fp4_gemm(x, s, w4, s4, t.float8_e8m0fnu, 32),))

    def test_sinkhorn(self):
        f = lambda *s: t.Tensor(rng.standard_normal(s).astype(np.float32) * 4, t.float32)
        m, s, b = f(1, 50, 24), f(3), f(24)
        self.same(lambda: K.hc_split_sinkhorn(m, s, b))


if __name__ == "__main__":
    unittest.main()
