"""Low-precision number formats from bit fields (numpy only).

BF16 values are carried as float32 arrays that are always exactly
representable in BF16. Rounding is nearest, ties to even, for every format.
That rounding mode is an assumption about the CUDA casts, which this machine
cannot execute. `float32 -> FP8/FP4` saturates because the official kernels
clamp first.
"""
import numpy as np

F32 = np.float32


def bf16(x):
    """float32 -> nearest BF16, ties to even, result still stored as float32."""
    x = np.ascontiguousarray(x, dtype=F32)
    b = x.view(np.uint32)
    out = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    out = out.view(F32)
    nan = np.isnan(x)
    return np.where(nan, F32(np.nan), out) if nan.any() else out


def bf16_bits(x):
    return (np.ascontiguousarray(x, dtype=F32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def from_bf16_bits(u):
    return (np.ascontiguousarray(u, dtype=np.uint32) << np.uint32(16)).view(F32)


def _minifloat(code, mant, emin):
    """Magnitude of an unsigned minifloat code with subnormals."""
    m, e = code & ((1 << mant) - 1), code >> mant
    frac = m / (1 << mant)
    return np.ldexp(frac if e == 0 else 1 + frac, emin if e == 0 else emin + e - 1)


FP8_POS = np.array([_minifloat(c, 3, -6) for c in range(127)], dtype=F32)  # 0x7f is NaN
FP4_POS = np.array([_minifloat(c, 1, 0) for c in range(8)], dtype=F32)
FP8_TABLE = np.concatenate([FP8_POS, [np.nan], -FP8_POS, [np.nan]]).astype(F32)
FP4_TABLE = np.concatenate([FP4_POS, -FP4_POS]).astype(F32)
E8M0_TABLE = np.array([np.ldexp(1.0, c - 127) for c in range(255)] + [np.nan], dtype=F32)


def _nearest(x, pos, sign_bit):
    """Code of the nearest entry of `pos`; an exact tie picks the even code."""
    x = np.asarray(x, dtype=F32)
    if not np.isfinite(x).all():
        raise FloatingPointError("non-finite value cast to a minifloat")
    a = np.abs(x).astype(np.float64)
    hi = np.clip(np.searchsorted(pos, a, side="left"), 1, len(pos) - 1)
    lo = hi - 1
    dl, dr = a - pos[lo], pos[hi] - a
    code = np.where((dl < dr) | ((dl == dr) & (lo % 2 == 0)), lo, hi)
    return (code + np.where(np.signbit(x), sign_bit, 0)).astype(np.uint8)


def fp8_encode(x):
    return _nearest(x, FP8_POS, 128)


def fp8_decode(c):
    return FP8_TABLE[c]


def fp4_encode(x):
    return _nearest(x, FP4_POS, 8)


def fp4_decode(c):
    return FP4_TABLE[c]


def e8m0_encode(x):
    """Only exact powers of two ever reach this cast in the official kernels."""
    m, e = np.frexp(np.asarray(x, dtype=np.float64))
    if not (m == 0.5).all():
        raise ValueError("E8M0 cast of a value that is not a power of two")
    return (e - 1 + 127).astype(np.uint8)


def e8m0_decode(c):
    return E8M0_TABLE[c]


def fp4_pack(codes):
    """[..., K] codes -> [..., K/2] bytes, even column in the low nibble."""
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)


def fp4_unpack(b):
    out = np.empty(b.shape[:-1] + (b.shape[-1] * 2,), dtype=np.uint8)
    out[..., 0::2], out[..., 1::2] = b & 15, b >> 4
    return out
