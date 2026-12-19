"""Whole-array versions of the simple official kernels, for speed only.

They are allowed because test_fast.py shows bitwise equality with the interpreted
official kernels (default serial order) on random and edge-case inputs, and one
recording is made both ways. sparse_attn always stays interpreted.
"""
import numpy as np

import formats as fm
import minitile as mt

F32 = np.float32


def _gemm(a, b, sa, sb):
    """a [M,K], b [N,K]; scales already expanded to [M,K/32] and [N,K/32]."""
    step = max(1, (1 << 20) // len(b))  # output rows are independent: keep the working set in cache
    if len(a) > step:
        return np.concatenate([_gemm(a[i:i + step], b, sa[i:i + step], sb) for i in range(0, len(a), step)])
    M, N, Kd = a.shape[0], b.shape[0], a.shape[1]
    acc = np.zeros((M, N), dtype=F32)
    at, bt = np.ascontiguousarray(a.T), np.ascontiguousarray(b.T)
    for k in range(0, Kd, 32):
        part = np.zeros((M, N), dtype=F32)
        for j in range(k, k + 32):
            part += at[j][:, None] * bt[j][None, :]
        acc += part * sa[:, k // 32, None] * sb[None, :, k // 32]
    return fm.bf16(acc)


def fp8_gemm_kernel(N, K, block_size=128, scale_dtype=None, **_):
    if block_size != 32:
        raise NotImplementedError

    def run(a, b, c, sa, sb):
        sb = np.repeat(fm.e8m0_decode(sb.a), 32, axis=0)[:N]
        c.a[...] = _gemm(fm.fp8_decode(a.a), fm.fp8_decode(b.a), fm.e8m0_decode(sa.a), sb)
    return run


def fp4_gemm_kernel(N, K, act_block_size=128, scale_dtype=None, **_):
    if act_block_size != 32:
        raise NotImplementedError

    def run(a, b, c, sa, sb):
        c.a[...] = _gemm(fm.fp8_decode(a.a), fm.fp4_decode(fm.fp4_unpack(b.a)), fm.e8m0_decode(sa.a), fm.e8m0_decode(sb.a))
    return run


def _pow2_ceil(x):
    m, e = np.frexp(x)
    return np.ldexp(F32(1), e - (m == 0.5)).astype(F32)


def _quant(X, Y, S, block, enc, dec, scale, top, inplace, s_enc):
    g = X.a.reshape(-1, block)
    s = scale(np.abs(g).max(axis=1))
    with np.errstate(under="ignore"):
        code = enc(np.minimum(np.maximum(g / s[:, None], F32(-top)), F32(top)))
        if inplace:
            Y.a[...] = fm.bf16(dec(code) * s[:, None]).reshape(Y.a.shape)
        else:
            Y.a[...] = code.reshape(X.a.shape) if enc is fm.fp8_encode else fm.fp4_pack(code.reshape(X.a.shape))
    S.a[...] = s_enc(s).reshape(S.a.shape)


def act_quant_kernel(N, block_size=128, scale_dtype=None, round_scale=False, inplace=False, **_):
    if not round_scale or scale_dtype != "float8_e8m0fnu":
        raise NotImplementedError
    scale = lambda a: _pow2_ceil(np.maximum(a, F32(1e-4)) * F32(1 / 448.0))
    return lambda X, Y, S: _quant(X, Y, S, block_size, fm.fp8_encode, fm.fp8_decode, scale, 448, inplace, fm.e8m0_encode)


def fp4_quant_kernel(N, block_size=32, scale_dtype=None, inplace=False, **_):
    if scale_dtype == "float8_e4m3":
        scale = lambda a: fm.fp8_decode(fm.fp8_encode(np.maximum(a, F32(6 * 2 ** -9)) / F32(6)))
        s_enc = fm.fp8_encode
    else:
        scale = lambda a: _pow2_ceil(np.maximum(a, F32(6 * 2.0 ** -126)) * F32(1 / 6.0))
        s_enc = fm.e8m0_encode
    return lambda X, Y, S: _quant(X, Y, S, block_size, fm.fp4_encode, fm.fp4_decode, scale, 6, inplace, s_enc)


def hc_split_sinkhorn_kernel(hc, iters, eps):
    e = F32(eps)
    exp = lambda a: np.exp(a.astype(np.float64)).astype(F32)
    sig = lambda a: F32(1) / (F32(1) + exp(-a))

    def ser(x, axis):
        x = np.moveaxis(x, axis, 0)
        s = np.zeros(x.shape[1:], dtype=F32)
        for r in x:
            s = s + r
        return np.expand_dims(s, axis)

    def run(mixes, scale, base, pre, post, comb):
        m, s, b = mixes.a, scale.a, base.a
        pre.a[...] = sig(m[:, :hc] * s[0] + b[:hc]) + e
        post.a[...] = F32(2) * sig(m[:, hc:2 * hc] * s[1] + b[hc:2 * hc])
        c = (m[:, 2 * hc:] * s[2] + b[2 * hc:]).reshape(-1, hc, hc)
        c = exp(c - c.max(axis=2, keepdims=True))
        c = c / ser(c, 2) + e
        c = c / (ser(c, 1) + e)
        for _ in range(iters - 1):
            c = c / (ser(c, 2) + e)
            c = c / (ser(c, 1) + e)
        comb.a[...] = c
    return run


NAMES = ("fp8_gemm_kernel", "fp4_gemm_kernel", "act_quant_kernel", "fp4_quant_kernel", "hc_split_sinkhorn_kernel")


def enable(kernel_module, on=True):
    """Swap the kernel factories that the official wrappers look up. The wrappers still run."""
    if on and (mt.ORDER["gemm"], mt.ORDER["reduce"]) != ("serial", "serial"):
        raise RuntimeError("fast kernels only reproduce the serial order")
    if not hasattr(kernel_module, "_interpreted"):
        kernel_module._interpreted = {n: getattr(kernel_module, n) for n in NAMES}
    for n in NAMES:
        setattr(kernel_module, n, globals()[n] if on else kernel_module._interpreted[n])
