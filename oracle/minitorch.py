"""A numpy stand-in for the part of PyTorch that the official model.py/engram.py use.

Semantics kept: dtype propagation, BF16 rounding once per op, views that alias
storage, in-place ops, float32 compute for BF16 reductions. Substituted: the
accumulation order of linear/einsum/mean (REDUCTION below) and the libm.
Unknown operations raise AttributeError instead of being approximated.
"""
import contextlib
import math
import sys
import types

import numpy as np

import formats as fm

F32 = np.float32
inf = math.inf
# 'native' follows warpgrid's documented CPU reference order, so that remaining
# differences are differences of logic. 'serial' | 'tree' | 'f64' are controls.
REDUCTION = {"mode": "native"}


TIES = {"order": "low"}  # what the C++ top() does; "high" is the opposite extreme


def set_reduction(mode):
    if mode not in ("native", "serial", "tree", "f64"):
        raise ValueError(mode)
    REDUCTION["mode"] = mode


class dtype:
    def __init__(self, name, np_type, is_float):
        self.name, self.np, self.is_floating_point = name, np_type, is_float

    def __repr__(self):
        return "torch." + self.name


bfloat16 = dtype("bfloat16", F32, True)
float32 = dtype("float32", F32, True)
float64 = dtype("float64", np.float64, True)
float8_e4m3fn = dtype("float8_e4m3fn", np.uint8, True)
float8_e8m0fnu = dtype("float8_e8m0fnu", np.uint8, True)
float4_e2m1fn_x2 = dtype("float4_e2m1fn_x2", np.uint8, True)
int32, int64 = dtype("int32", np.int32, False), dtype("int64", np.int64, False)
bool = dtype("bool", np.bool_, False)  # noqa: A001
complex64 = dtype("complex64", np.complex64, True)
_pybool = type(True)
_DEFAULT = [float32]
_CODED = {float8_e4m3fn: fm.fp8_decode, float8_e8m0fnu: fm.e8m0_decode}


def get_default_dtype():
    return _DEFAULT[0]


def set_default_dtype(d):
    _DEFAULT[0] = d


def _wrap(a, d):
    """Round to the storage type of d. Used for every op result."""
    a = np.asarray(a)
    if d is bfloat16:
        a = fm.bf16(a).reshape(a.shape)
    elif a.dtype != d.np:
        a = a.astype(d.np)
    return Tensor(a, d)


def _np_dtype(a):
    for d in (int64, int32, bool, float32, float64, complex64):
        if a.dtype == d.np:
            return d
    raise TypeError(a.dtype)


_RANK = {bool: 0, int32: 1, int64: 2, bfloat16: 3, float32: 4, float64: 5, complex64: 6}


def _promote(a, b):
    """torch promotion: a 0-d tensor or python scalar never widens within a category."""
    cat = lambda d: 0 if d is bool else 1 if not d.is_floating_point else 2 if d is not complex64 else 3
    if isinstance(b, Tensor):
        da, db = a.dtype, b.dtype
        if cat(da) == cat(db) and (a.a.ndim == 0) != (b.a.ndim == 0):
            return db if a.a.ndim == 0 else da
        if cat(da) != cat(db) and (a.a.ndim == 0) == (b.a.ndim == 0) or cat(da) == cat(db):
            return da if _RANK[da] >= _RANK[db] else db
        return da if cat(da) > cat(db) else db
    if isinstance(b, float) and not a.dtype.is_floating_point:
        return get_default_dtype()
    if isinstance(b, int) and not isinstance(b, _pybool) and a.dtype is bool:
        return int64
    return a.dtype


def _raw(x):
    return x.a if isinstance(x, Tensor) else x


def _binop(f, compare=False, reverse=False):
    def g(self, other):
        if isinstance(other, np.ndarray):
            raise TypeError("raw ndarray in a tensor expression")
        x, y = self.a, _raw(other)
        d = _promote(self, other)
        if not compare:
            if d.np is F32 or d is float64:
                x = x.astype(d.np, copy=False)
                y = y.astype(d.np, copy=False) if isinstance(y, np.ndarray) else d.np(y)
            elif isinstance(y, np.ndarray):
                y = y.astype(d.np, copy=False)
                x = x.astype(d.np, copy=False)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            r = f(y, x) if reverse else f(x, y)
        return _wrap(r, bool if compare else d)
    return g


def _size(shape):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = shape[0]
    return tuple(int(s) for s in shape)


class Tensor:
    __array_ufunc__ = None

    def __init__(self, a, d=None):
        self.a = a
        self.dtype = d or _np_dtype(a)

    # --- shape
    device = "cpu"
    shape = property(lambda s: s.a.shape)
    ndim = property(lambda s: s.a.ndim)

    def size(self, d=None):
        return self.a.shape if d is None else self.a.shape[d]

    def numel(self):
        return self.a.size

    def is_contiguous(self):
        return self.a.flags.c_contiguous

    def contiguous(self):
        return self if self.is_contiguous() else Tensor(np.ascontiguousarray(self.a), self.dtype)

    def view(self, *shape):
        return Tensor(np.reshape(self.a, _size(shape), copy=False), self.dtype)  # raises if a copy is needed

    def flatten(self, start=0, end=-1):
        n = self.a.ndim
        start, end = start % n, end % n
        s = self.a.shape
        return Tensor(self.a.reshape(s[:start] + (int(np.prod(s[start:end + 1], dtype=np.int64)),) + s[end + 1:]), self.dtype)

    def unflatten(self, dim, sizes):
        dim %= self.a.ndim
        s = self.a.shape
        sizes = tuple(sizes)
        if -1 in sizes:
            known = -int(np.prod(sizes, dtype=np.int64))
            sizes = tuple(s[dim] // known if t == -1 else t for t in sizes)
        return Tensor(self.a.reshape(s[:dim] + sizes + s[dim + 1:]), self.dtype)

    def unsqueeze(self, d):
        return Tensor(np.expand_dims(self.a, d if d >= 0 else d + self.a.ndim + 1), self.dtype)

    def squeeze(self, d):
        return Tensor(self.a.squeeze(d), self.dtype) if self.a.shape[d] == 1 else self

    def expand(self, *shape):
        shape = list(_size(shape))
        off = len(shape) - self.a.ndim
        for i, s in enumerate(shape):
            if s == -1:
                shape[i] = self.a.shape[i - off]
        return Tensor(np.broadcast_to(self.a, shape), self.dtype)

    def repeat(self, *reps):
        return Tensor(np.tile(self.a, _size(reps)), self.dtype)

    def repeat_interleave(self, n, dim):
        return Tensor(np.repeat(self.a, n, axis=dim), self.dtype)

    def narrow(self, dim, start, length):
        idx = [slice(None)] * self.a.ndim
        idx[dim] = slice(start, start + length)
        return Tensor(self.a[tuple(idx)], self.dtype)

    def split(self, sizes, dim=0):
        at = np.cumsum(sizes)
        if at[-1] != self.a.shape[dim]:
            raise RuntimeError("split sizes")
        return tuple(Tensor(p, self.dtype) for p in np.split(self.a, at[:-1], axis=dim))

    def __getitem__(self, idx):
        idx = tuple(_raw(i) for i in idx) if isinstance(idx, tuple) else _raw(idx)
        a = self.a[idx]
        return Tensor(a if isinstance(a, np.ndarray) else np.asarray(a), self.dtype)

    def __setitem__(self, idx, v):
        idx = tuple(_raw(i) for i in idx) if isinstance(idx, tuple) else _raw(idx)
        if isinstance(v, Tensor):
            v = v.to(self.dtype).a
            if not isinstance(idx, np.ndarray) and not any(isinstance(i, np.ndarray) for i in (idx if isinstance(idx, tuple) else ())):
                if np.broadcast_shapes(self.a[idx].shape, v.shape) != self.a[idx].shape:
                    raise RuntimeError("assignment shape")
        self.a[idx] = v

    # --- dtype
    def to(self, d):
        if not isinstance(d, dtype):
            return self  # device
        if d is self.dtype:
            return self
        if self.dtype in _CODED:
            return _wrap(_CODED[self.dtype](self.a), d)
        if d in _CODED or d is float4_e2m1fn_x2:
            raise TypeError(f"{self.dtype} -> {d}")
        return _wrap(self.a, d)

    def float(self):
        return self.to(float32)

    def int(self):
        return self.to(int32)

    def type_as(self, o):
        return self.to(o.dtype)

    # --- math
    __add__ = __radd__ = _binop(np.add)
    __sub__, __rsub__ = _binop(np.subtract), _binop(np.subtract, reverse=True)
    __mul__ = __rmul__ = _binop(np.multiply)
    __truediv__ = _binop(np.divide)
    __rtruediv__ = _binop(np.divide, reverse=True)
    __floordiv__, __mod__ = _binop(np.floor_divide), _binop(np.mod)
    __pow__, __rpow__ = _binop(np.power), None
    __lt__, __le__ = _binop(np.less, True), _binop(np.less_equal, True)
    __gt__, __ge__ = _binop(np.greater, True), _binop(np.greater_equal, True)
    __eq__, __ne__ = _binop(np.equal, True), _binop(np.not_equal, True)
    __or__, __and__ = _binop(np.logical_or, True), _binop(np.logical_and, True)
    __hash__ = object.__hash__

    def __rpow__(self, base):  # float ** float32 tensor: evaluate in f64, round once
        return _wrap(np.power(np.float64(F32(base)), self.a.astype(np.float64)), self.dtype)

    def __invert__(self):
        return Tensor(~self.a, self.dtype)

    def __neg__(self):
        return Tensor(-self.a, self.dtype)

    def _into(self, t):
        self.a[...] = t.to(self.dtype).a
        return self

    def __iadd__(self, o):
        return self._into(self + o)

    def __imul__(self, o):
        return self._into(self * o)

    def __itruediv__(self, o):
        return self._into(self / o)

    def add_(self, o):
        return self._into(self + o)

    def copy_(self, o):
        if o.a.shape != self.a.shape:
            raise RuntimeError("copy_ shape")
        return self._into(o)

    def relu_(self):
        np.maximum(self.a, 0, out=self.a)
        return self

    def masked_fill(self, m, v):
        return Tensor(np.where(m.a, self.a.dtype.type(v), self.a), self.dtype)

    def masked_fill_(self, m, v):
        self.a[np.broadcast_to(m.a, self.a.shape)] = v
        return self

    def _f(self, f):
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            return _wrap(f(self.a), self.dtype)

    def square(self):
        return self._f(np.square)

    def sqrt(self):
        return self._f(np.sqrt)

    def abs(self):
        return self._f(np.abs)

    def sigmoid(self):
        return sigmoid(self)

    def clamp_min(self, v):
        return self._f(lambda a: np.maximum(a, a.dtype.type(v)))

    def clamp(self, lo, hi=None):
        return clamp(self, lo, hi)

    def conj(self):
        return Tensor(np.conj(self.a), self.dtype)

    def sum(self, dim=None, keepdim=False):
        return sum(self, dim, keepdim)

    def mean(self, dim=None, keepdim=False):
        a = self.a
        dim %= a.ndim
        return _wrap(_reduce(a, dim, keepdim) / F32(a.shape[dim]), self.dtype)

    def amax(self, dim):
        return Tensor(self.a.max(axis=dim), self.dtype)

    def softmax(self, dim):
        if self.dtype is not float32:
            raise NotImplementedError("softmax dtype")
        a = self.a
        e = _exp(a - a.max(axis=dim, keepdims=True))
        return _wrap(e / _reduce(e, dim % a.ndim, True), float32)

    def topk(self, k, dim=-1, sorted=True):
        """torch leaves the order of ties unspecified. TIES picks the smallest or the largest index."""
        if dim % self.a.ndim != self.a.ndim - 1:
            raise NotImplementedError
        if TIES["order"] == "low":
            order = np.argsort(-self.a, axis=-1, kind="stable")[..., :k]
        else:
            order = self.a.shape[-1] - 1 - np.argsort(-self.a[..., ::-1], axis=-1, kind="stable")[..., :k]
        return _TopK(Tensor(np.take_along_axis(self.a, order, -1), self.dtype), Tensor(order.astype(np.int64), int64))

    def sort(self, dim=-1):
        order = np.argsort(self.a, axis=dim, kind="stable")
        return _TopK(Tensor(np.take_along_axis(self.a, order, dim), self.dtype), Tensor(order, int64))

    def argmax(self, dim=-1):
        return Tensor(self.a.argmax(axis=dim), int64)

    def gather(self, dim, idx):
        return Tensor(np.take_along_axis(self.a, idx.a, dim), self.dtype)

    def scatter_(self, dim, idx, src):
        np.put_along_axis(self.a, idx.a, src.a, dim)
        return self

    def new_empty(self, *shape, dtype=None):
        return empty(*shape, dtype=dtype or self.dtype)

    def new_zeros(self, *shape, dtype=None):
        return zeros(*shape, dtype=dtype or self.dtype)

    def tolist(self):
        return self.a.tolist()

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)

    def __repr__(self):
        return f"Tensor({self.a!r}, {self.dtype})"


class _TopK(tuple):
    def __new__(cls, v, i):
        t = super().__new__(cls, (v, i))
        t.values, t.indices = v, i
        return t


def _exp(a):
    with np.errstate(under="ignore", over="ignore"):
        return np.exp(a.astype(np.float64)).astype(F32)


def _reduce(a, dim, keepdim, sum_=False):
    """float32 sum along dim. 'native' = double accumulator, as numerics.hpp does for RMS."""
    mode = REDUCTION["mode"]
    if a.shape[dim] <= 4 or (sum_ and mode == "native"):  # HC streams and compressor groups: plain float32 in both implementations
        mode = "serial"
    if mode in ("native", "f64"):
        return a.sum(axis=dim, keepdims=keepdim, dtype=np.float64).astype(F32)
    if mode == "serial":
        x = np.moveaxis(a, dim, 0)
        s = np.zeros(x.shape[1:], dtype=F32)
        for row in x:
            s = s + row
        return np.expand_dims(s, dim) if keepdim else s
    return a.sum(axis=dim, keepdims=keepdim, dtype=F32)  # numpy pairwise


def sum(x, dim=None, keepdim=False):  # noqa: A001
    # native adds index heads and the Engram score serially in float32; only means use a double
    return _wrap(_reduce(x.a, dim % x.a.ndim, keepdim, sum_=True), x.dtype)


def _contract(x, w, exact, block=0):
    """[..., M, K] x [..., N, K] -> [..., M, N] in float32.
    block: native sums each 32-wide weight block first, then adds the blocks (wo_a is FP8 there)."""
    mode = REDUCTION["mode"]
    if mode == "f64" or (mode == "native" and exact):
        if exact and mode == "native":  # float32 products, float64 accumulation (reference_gemv, F32)
            out = np.zeros(x.shape[:-1] + (w.shape[-2],), dtype=np.float64)
            for k in range(x.shape[-1]):
                out += x[..., :, k, None] * w[..., None, :, k]
            return out.astype(F32)
        return np.matmul(x.astype(np.float64), np.swapaxes(w, -1, -2).astype(np.float64)).astype(F32)
    if mode in ("native", "serial"):
        out = np.zeros(np.broadcast_shapes(x.shape[:-2], w.shape[:-2]) + (x.shape[-2], w.shape[-2]), dtype=F32)
        wt = np.ascontiguousarray(np.moveaxis(w, -1, 0))
        xt = np.ascontiguousarray(np.moveaxis(x, -1, 0))
        if block and mode == "native":
            for b in range(0, x.shape[-1], block):
                part = np.zeros_like(out)
                for k in range(b, b + block):
                    part += xt[k][..., :, None] * wt[k][..., None, :]
                out += part
            return out
        for k in range(x.shape[-1]):
            out += xt[k][..., :, None] * wt[k][..., None, :]
        return out
    return np.matmul(x, np.swapaxes(w, -1, -2))  # BLAS float32


def einsum(eq, x, y):
    if x.dtype is not bfloat16 or y.dtype is not bfloat16:
        raise NotImplementedError("einsum dtype")
    if eq == "bshd,btd->bsht":
        b, s, h, d = x.a.shape
        out = _contract(x.a.reshape(b, s * h, d), y.a, False)
        return _wrap(out.reshape(b, s, h, -1), bfloat16)
    if eq == "bsgd,grd->bsgr":
        out = _contract(np.moveaxis(x.a, 2, 1), y.a[None], False, 32)  # b g s r
        return _wrap(np.ascontiguousarray(np.moveaxis(out, 1, 2)), bfloat16)
    raise NotImplementedError(eq)


def linear(x, w, bias=None):
    if bias is not None or x.dtype is not w.dtype or x.dtype not in (bfloat16, float32):
        raise NotImplementedError("linear")
    lead = x.a.shape[:-1]
    # F32 matrices in the checkpoint (hc_*_fn) carry the f64acc mark set by the loader
    out = _contract(x.a.reshape(-1, x.a.shape[-1]), w.a, getattr(w, "f64acc", False))
    return _wrap(out.reshape(lead + (w.a.shape[0],)), x.dtype)


# --- constructors and functions -------------------------------------------------------------
def empty(*shape, dtype=None, device=None):
    d = dtype or get_default_dtype()
    a = np.zeros(_size(shape), dtype=d.np)
    if d.np is F32:
        a[...] = np.nan  # reading uninitialised memory must be visible
    return Tensor(a, d)


def zeros(*shape, dtype=None, device=None):
    d = dtype or get_default_dtype()
    return Tensor(np.zeros(_size(shape), dtype=d.np), d)


def ones(*shape, dtype=None):
    d = dtype or get_default_dtype()
    return Tensor(np.ones(_size(shape), dtype=d.np), d)


def full(shape, v, dtype=None):
    d = dtype or get_default_dtype()
    return Tensor(np.full(shape, v, dtype=d.np), d)


def empty_like(x, dtype=None):
    return empty(x.a.shape, dtype=dtype or x.dtype)


def zeros_like(x, dtype=None):
    return zeros(x.a.shape, dtype=dtype or x.dtype)


def ones_like(x):
    return ones(x.a.shape, dtype=x.dtype)


def tensor(v, dtype=None):
    a = np.array(v)
    if dtype is None:
        dtype = get_default_dtype() if a.dtype.kind == "f" else bool if a.dtype.kind == "b" else int64
    return _wrap(a, dtype)


def arange(start, end=None, step=1, dtype=None, device=None):
    if end is None:
        start, end = 0, start
    d = dtype or int64
    return Tensor(np.arange(start, end, step, dtype=np.int64).astype(d.np), d)


def cat(ts, dim=0):
    d = ts[0].dtype
    for t in ts[1:]:
        if t.dtype is not d:
            if d.is_floating_point or t.dtype.is_floating_point:
                raise NotImplementedError("cat of mixed dtypes")
            d = d if _RANK[d] >= _RANK[t.dtype] else t.dtype
    return Tensor(np.concatenate([t.to(d).a for t in ts], axis=dim), d)


def stack(ts, dim=0):
    return Tensor(np.stack([t.a for t in ts], axis=dim), ts[0].dtype)


def where(c, a=None, b=None):
    if a is None:
        return tuple(Tensor(i, int64) for i in np.nonzero(c.a))
    ref = a if isinstance(a, Tensor) else b
    d = ref.dtype
    if isinstance(a, Tensor) and isinstance(b, Tensor):
        d = _promote(a, b)
    conv = lambda t: t.to(d).a if isinstance(t, Tensor) else d.np(t)
    return Tensor(np.where(c.a, conv(a), conv(b)), d)


def outer(a, b):
    d = _promote(a, b)
    return _wrap(np.multiply.outer(a.a.astype(d.np), b.a.astype(d.np)), d)


def polar(r, angle):
    """cos/sin in float64, each component rounded once to float32."""
    t = angle.a.astype(np.float64)
    out = np.empty(t.shape, dtype=np.complex64)
    out.real, out.imag = r.a * np.cos(t).astype(F32), r.a * np.sin(t).astype(F32)
    return Tensor(out, complex64)


class _Complex(Tensor):
    def __mul__(self, o):  # (ac - bd) + (ad + bc)i in float32 without FMA
        a, b, c, d = self.a.real, self.a.imag, o.a.real, o.a.imag
        out = np.empty(np.broadcast_shapes(self.a.shape, o.a.shape), dtype=np.complex64)
        out.real, out.imag = a * c - b * d, a * d + b * c
        return _Complex(out, complex64)


def view_as_complex(x):
    if x.dtype is not float32 or x.a.shape[-1] != 2:
        raise TypeError("view_as_complex")
    return _Complex(np.ascontiguousarray(x.a).view(np.complex64)[..., 0], complex64)


def view_as_real(x):
    return Tensor(np.ascontiguousarray(x.a)[..., None].view(F32), float32)


def rsqrt(x):
    with np.errstate(divide="ignore"):
        return _wrap(F32(1) / np.sqrt(x.a), x.dtype)


def sigmoid(x):
    with np.errstate(over="ignore"):
        return _wrap(F32(1) / (F32(1) + _exp(-x.a)), x.dtype)


def copysign(a, b):
    return _wrap(np.copysign(a.a, b.a), a.dtype)


def clamp(x, min=None, max=None):
    a = x.a
    if min is not None:
        a = np.maximum(a, a.dtype.type(min))
    if max is not None:
        a = np.minimum(a, a.dtype.type(max))
    return _wrap(a, x.dtype)


def bincount(x, minlength=0):
    return Tensor(np.bincount(x.a, minlength=minlength), int64)


def bitwise_xor(a, b):
    return Tensor(np.bitwise_xor(a.a, b.a), a.dtype)


def softmax(x, dim, dtype=None):
    return x.softmax(dim)


class inference_mode(contextlib.ContextDecorator):
    def __enter__(self):
        return self

    def __exit__(self, *e):
        return False


# --- torch.nn.functional --------------------------------------------------------------------
def _softplus(x):
    """beta=1, threshold=20, as documented: x above the threshold, log1p(exp(x)) below."""
    a = x.a.astype(np.float64)
    e = np.exp(np.minimum(a, 50)).astype(F32)
    return _wrap(np.where(x.a > 20, x.a, np.log1p(e.astype(np.float64)).astype(F32)), x.dtype)


def _silu(x):
    return _wrap(x.a * (F32(1) / (F32(1) + _exp(-x.a))), x.dtype)


def _embedding(idx, w):
    return Tensor(w.a[idx.a], w.dtype)


def _pad(x, pad, value):
    width = [(0, 0)] * (x.a.ndim - 1) + [tuple(pad)]
    return Tensor(np.pad(x.a, width, constant_values=value), x.dtype)


# --- torch.nn -------------------------------------------------------------------------------
class Parameter(Tensor):
    def __init__(self, t):
        super().__init__(t.a, t.dtype)


class Module:
    def __init__(self):
        self.__dict__.setdefault("_params", {})
        self.__dict__.setdefault("_mods", {})

    def __setattr__(self, k, v):
        if isinstance(v, Parameter):
            self._params[k] = v
        elif isinstance(v, Module):
            self._mods[k] = v
        object.__setattr__(self, k, v)

    def register_buffer(self, k, t, persistent=True):
        object.__setattr__(self, k, t)

    def register_parameter(self, k, p):
        object.__setattr__(self, k, p)

    def __call__(self, *a, **k):
        return self.forward(*a, **k)

    def named_parameters(self, prefix=""):
        for k, p in self._params.items():
            yield prefix + k, p
        for k, m in self._mods.items():
            yield from m.named_parameters(prefix + k + ".")


class ModuleList(Module):
    def __init__(self, mods=()):
        super().__init__()
        self._list = []
        for m in mods:
            self.append(m)

    def append(self, m):
        if m is not None:
            self._mods[str(len(self._list))] = m
        self._list.append(m)

    def __getitem__(self, i):
        return self._list[i]

    def __iter__(self):
        return iter(self._list)

    def __len__(self):
        return len(self._list)


def install():
    me = sys.modules[__name__]
    nn, fun, dist = (types.ModuleType("torch." + n) for n in ("nn", "nn.functional", "distributed"))
    fun.linear, fun.softplus, fun.silu = linear, _softplus, _silu
    fun.embedding, fun.pad = _embedding, _pad
    nn.Module, nn.ModuleList, nn.Parameter, nn.functional = Module, ModuleList, Parameter, fun
    dist.is_initialized = lambda: False
    me.nn, me.distributed = nn, dist
    sys.modules.update({"torch": me, "minitorch": me, "torch.nn": nn, "torch.nn.functional": fun,
                        "torch.distributed": dist})
