"""A small interpreter for the subset of TileLang used by the official kernel.py.

It executes the *unmodified* prim_func bodies, one grid cell at a time, on numpy
arrays. It is NOT the CUDA code TileLang generates. These choices are ours:

  * T.gemm accumulates serially in float32, k ascending, without FMA.
  * T.reduce_sum adds serially in float32 from index 0 (see ORDER).
  * exp/sigmoid are evaluated in float64 and rounded to float32.
  * float casts round to nearest, ties to even, and are checked for overflow.

Everything else (block layout, padding, clipping, index masks, which value is
rounded to which format and when) comes from the official source text.

Reads outside a tensor do not silently return something. They produce a "bad"
mark that propagates through arithmetic and buffers, is discarded by
T.if_then_else when the other branch is chosen, and raises if it ever reaches an
in-bounds element of an output tensor.
"""
import os
import sys
import types
import mmap
import time

import numpy as np

import formats as fm

F32 = np.float32
ORDER = {"gemm": "serial", "reduce": "serial"}  # see set_order()
WORKERS = int(os.environ.get("ORACLE_WORKERS", os.cpu_count() or 1))
STATS = {"kernels": 0, "cells": 0}


def set_order(gemm="serial", reduce="serial"):
    """Alternative accumulation orders, to measure sensitivity to the unknown CUDA order.
    'serial' | 'reverse' | 'tree' (pairwise) | 'f64' (exact-ish then one rounding)."""
    ORDER.update(gemm=gemm, reduce=reduce)


# --- symbolic shapes ------------------------------------------------------------------------
_ENV = []


class Sym:
    __array_ufunc__ = None

    def __init__(self, fn, name="expr"):
        self.fn, self.name = fn, name

    def value(self):
        return self.fn()

    def __index__(self):
        return int(self.value())

    def __int__(self):
        return int(self.value())

    def __hash__(self):
        return id(self)


def _res(x):
    return x.value() if isinstance(x, (Sym, Ref)) else x


for _n in "add sub mul floordiv mod lt le gt ge eq ne".split():
    def _mk(n):
        import operator as op
        f = getattr(op, n)
        return (lambda a, b: f(_res(a), _res(b))), (lambda a, b: f(_res(b), _res(a)))
    _f, _r = _mk(_n)
    setattr(Sym, f"__{_n}__", _f)
    if _n in "add sub mul floordiv mod".split():
        setattr(Sym, f"__r{_n}__", _r)


def symbolic(name):
    def look():
        for env in reversed(_ENV):
            if name in env:
                return env[name]
        raise NameError(f"unbound symbol {name}")
    return Sym(look, name)


def ceildiv(a, b):
    if isinstance(a, Sym) or isinstance(b, Sym):
        return Sym(lambda: -(-int(a) // int(b)))
    return -(-a // b)


# --- values, references and buffers ---------------------------------------------------------
class Val:
    """float32/int array plus an optional mask of elements read out of bounds."""
    __array_ufunc__ = None

    def __init__(self, a, bad=None):
        self.a = np.asarray(a)
        self.bad = None if bad is None or not np.any(bad) else np.asarray(bad)


def _v(x):
    if isinstance(x, Val):
        return x
    if isinstance(x, Ref):
        return x.load()
    if isinstance(x, Sym):
        return Val(np.int64(x.value()))
    return x


def _pair(a, b):
    a, b = _v(a), _v(b)
    bad = None
    for t in (a, b):
        if isinstance(t, Val) and t.bad is not None:
            bad = t.bad if bad is None else bad | t.bad
    return (a.a if isinstance(a, Val) else a), (b.a if isinstance(b, Val) else b), bad


def _bin(f):
    def g(a, b):
        x, y, bad = _pair(a, b)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            r = f(x, y)
        if isinstance(r, np.ndarray) and r.dtype == np.float64:
            raise TypeError("float64 leaked into a kernel")
        return Val(r, None if bad is None else np.broadcast_to(bad, np.shape(r)))
    return g


_OPS = dict(add=np.add, sub=np.subtract, mul=np.multiply, truediv=np.divide, floordiv=np.floor_divide,
            mod=np.mod, rshift=np.right_shift, lshift=np.left_shift)
_OPS["and"] = np.bitwise_and
_CMP = dict(lt=np.less, le=np.less_equal, gt=np.greater, ge=np.greater_equal, eq=np.equal, ne=np.not_equal)


def _arith(cls):
    for n, f in _OPS.items():
        g = _bin(f)
        setattr(cls, f"__{n}__", lambda a, b, g=g: g(a, b))
        setattr(cls, f"__r{n}__", lambda a, b, g=g: g(b, a))
    for n, f in _CMP.items():
        g = _bin(f)
        setattr(cls, f"__{n}__", lambda a, b, g=g: g(a, b))
    cls.__neg__ = lambda a: _bin(np.multiply)(a, -1)
    cls.__hash__ = object.__hash__


_arith(Val)

_STORE = {  # element conversion applied when a value is stored in a buffer of that type
    "float32": lambda x: np.asarray(x, dtype=F32),
    "int32": lambda x: np.asarray(x, dtype=np.int32),
    "uint32": lambda x: np.asarray(x).astype(np.uint32),
    "bfloat16": lambda x: fm.bf16(np.asarray(x, dtype=F32)).reshape(np.shape(x)),
    "float8_e4m3": lambda x: fm.fp8_decode(fm.fp8_encode(x)),
    "float4_e2m1fn": lambda x: fm.fp4_decode(fm.fp4_encode(x)),
    "float8_e8m0fnu": lambda x: fm.e8m0_decode(fm.e8m0_encode(x)),
}


def _store(dtype, x, bad):
    if bad is not None and dtype not in ("int32", "float32"):
        x = np.where(bad, 1, x)  # the cast of a garbage element is irrelevant, only its mark counts
    return _STORE[dtype](x)


class Ref:
    """buf[int | slice, ...]: a region for T.copy, or one scalar when used in arithmetic."""
    __array_ufunc__ = None

    def __init__(self, buf, idx):
        self.buf, self.idx = buf, idx

    def load(self):
        if any(isinstance(i, slice) for i in self.idx):
            raise TypeError("region used as a value")
        return self.buf.gather(self.idx)

    def value(self):
        return self.load().a


_arith(Ref)


class Buf:
    def __init__(self, shape, dtype, a=None, is_global=False):
        shape = (shape,) if not isinstance(shape, tuple) else shape
        self.shape = tuple(int(s) for s in shape)
        self.dtype, self.is_global, self.written = dtype, is_global, False
        kind = np.int32 if dtype == "int32" else F32
        # fresh memory is NaN so that an uninitialised read is caught, not hidden
        self.a = a if a is not None else np.full(self.shape, 0 if kind is np.int32 else np.nan, dtype=kind)
        self.bad = None

    def _idx(self, idx):
        idx = idx if isinstance(idx, tuple) else (idx,)
        if len(idx) != len(self.shape):
            raise IndexError(f"{len(idx)} indices for {self.shape}")
        out = []
        for i in idx:
            if isinstance(i, (Val, Ref)):
                i = _v(i)
                i = i.a
            elif isinstance(i, Sym):
                i = int(i)
            out.append(i)
        return tuple(out)

    def _bounds(self, idx):
        bad = None
        for i, n in zip(idx, self.shape):
            o = (np.asarray(i) < 0) | (np.asarray(i) >= n)
            bad = o if bad is None else bad | o
        return bad

    def gather(self, idx):
        bad = self._bounds(idx)
        if np.any(bad):
            safe = tuple(np.clip(i, 0, n - 1) for i, n in zip(idx, self.shape))
        else:
            safe, bad = idx, None
        if self.bad is not None:
            b = self.bad[safe]
            bad = b if bad is None else bad | b
        v = self.a[safe]
        return Val(v, bad)

    def __getitem__(self, idx):
        idx = self._idx(idx)
        if all(isinstance(i, (int, np.integer, slice)) for i in idx):
            return Ref(self, idx)
        return self.gather(idx)

    def __setitem__(self, idx, val):
        idx = self._idx(idx)
        if any(isinstance(i, slice) for i in idx):
            raise TypeError("elementwise store with a slice")
        val = _v(val)
        bad = val.bad if isinstance(val, Val) else None
        x = val.a if isinstance(val, Val) else val
        shape = np.broadcast_shapes(*(np.shape(i) for i in idx), np.shape(x))
        x = np.broadcast_to(_store(self.dtype, x, bad), shape)
        idx = tuple(np.broadcast_to(i, shape) for i in idx)
        out = np.broadcast_to(self._bounds(idx), shape)
        bad = None if bad is None else np.broadcast_to(bad, shape)
        if out.any():
            if not self.is_global:
                raise IndexError("out-of-range store in a local buffer")
            keep = ~out  # rows past the end of the last grid cell are dropped
            idx, x = tuple(i[keep] for i in idx), x[keep]
            bad = None if bad is None else bad[keep]
        self._mark(idx, bad)
        self.a[idx] = x
        self.written = True

    def _mark(self, idx, bad):
        if self.is_global:
            if bad is not None and np.any(bad):
                raise IndexError("a value read out of bounds reached an output tensor")
            return
        if bad is not None and np.any(bad):
            if self.bad is None:
                self.bad = np.zeros(self.shape, dtype=bool)
            self.bad[idx] = bad
        elif self.bad is not None:
            self.bad[idx] = False

    # arithmetic on whole buffers never happens in the official kernels
    def region(self):
        return Ref(self, tuple(slice(None) for _ in self.shape))


# --- statements -----------------------------------------------------------------------------
def copy(src, dst):
    """Block copy. Loads past a tensor's end read as zero; stores past it are dropped."""
    s = src if isinstance(src, Ref) else src.region()
    d = dst if isinstance(dst, Ref) else dst.region()

    def spans(r, other):
        dims, k = [], 0
        ext = [n for i, n in zip(other.idx, other.buf.shape) if isinstance(i, slice)] \
            if any(isinstance(i, slice) for i in other.idx) else None
        for i, n in zip(r.idx, r.buf.shape):
            if isinstance(i, slice):
                dims.append((0, n))
                k += 1
            elif any(isinstance(j, slice) for j in r.idx):
                dims.append((int(i), None))  # a fixed index next to full slices
            else:
                dims.append((int(i), ext[k]))  # region start; extent given by the other side
                k += 1
        return dims

    ds, ss = spans(d, s), spans(s, d)
    src_shape = [n for _, n in ss if n is not None]
    dst_shape = [n for _, n in ds if n is not None]
    if src_shape != dst_shape:
        raise ValueError(f"copy shape {src_shape} -> {dst_shape}")

    def cut(r, dims):
        idx, ext = [], []
        for (o, n), size in zip(dims, r.buf.shape):
            if n is None:
                idx.append(o)
            else:
                e = builtins_max(0, min(n, size - o))
                idx.append(slice(o, o + e))
                ext.append(e)
        return tuple(idx), ext

    si, se = cut(s, ss)
    di, de = cut(d, ds)
    if se != src_shape and not s.buf.is_global or de != dst_shape and not d.buf.is_global:
        raise IndexError("copy out of range on a local buffer")
    x = np.zeros(src_shape, dtype=s.buf.a.dtype)
    inner = tuple(slice(0, e) for e in se)
    x[inner] = s.buf.a[si]
    bad = None
    if s.buf.bad is not None:
        bad = np.zeros(src_shape, dtype=bool)
        bad[inner] = s.buf.bad[si]
    w = tuple(slice(0, e) for e in de)
    bad = None if bad is None else bad[w]
    if s.buf.dtype != d.buf.dtype or d.buf.dtype == "bfloat16":
        x = _store(d.buf.dtype, x[w], bad)
    else:
        x = x[w]
    d.buf._mark(di, bad)
    d.buf.a[di] = x
    d.buf.written = True


def fill(buf, x):
    buf.a[...] = _store(buf.dtype, np.float32(x), None)
    buf.bad = None


def clear(buf):
    fill(buf, 0.0)


def _accumulate(terms_first, step, n, order):
    """Sum n terms onto terms_first in the requested order. step(k) returns term k."""
    acc = terms_first
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        if order in ("serial", "reverse"):
            for k in (range(n) if order == "serial" else range(n - 1, -1, -1)):
                acc = acc + step(k)
            return acc
        if order == "f64":
            tot = np.zeros_like(acc, dtype=np.float64)
            for k in range(n):
                tot += step(k)
            return (acc + tot).astype(F32)
        if order == "tree":
            terms = [step(k) for k in range(n)]
            while len(terms) > 1:
                terms = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
            return acc + terms[0]
    raise ValueError(order)


def gemm(A, B, C, transpose_A=False, transpose_B=False, policy=None):
    a, b = A.a, (B.a.T if transpose_B else B.a)
    if transpose_A or A.bad is not None or B.bad is not None:
        raise NotImplementedError("gemm on a transposed or tainted operand")
    if a.dtype != F32 or b.dtype != F32 or C.dtype != "float32":
        raise TypeError("gemm types")
    b = np.ascontiguousarray(b)
    C.a[...] = _accumulate(C.a, lambda k: a[:, k, None] * b[None, k, :], a.shape[1], ORDER["gemm"])


def _reduce(src, dst, dim, fn, clear):
    if src.bad is not None:
        raise NotImplementedError("reduction of tainted data")
    r = fn(src.a, dim)
    dst.a[...] = r if clear or fn is _sum else np.maximum(dst.a, r)


def _sum(x, dim):
    x = np.moveaxis(x, dim, 0)
    return _accumulate(np.zeros(x.shape[1:], dtype=F32), lambda k: x[k], x.shape[0], ORDER["reduce"])


def reduce_sum(src, dst, dim=-1, clear=True):
    _reduce(src, dst, dim, _sum, clear)


def reduce_max(src, dst, dim=-1, clear=True):
    _reduce(src, dst, dim, lambda x, d: x.max(axis=d), clear)


def reduce_absmax(src, dst, dim=-1, clear=True):
    _reduce(src, dst, dim, lambda x, d: np.abs(x).max(axis=d), clear)


# --- expressions ----------------------------------------------------------------------------
def _un(f):
    def g(x):
        x = _v(x)
        x = x if isinstance(x, Val) else Val(np.float32(x))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return Val(f(x.a), x.bad)
    return g


exp = _un(lambda a: np.exp(a.astype(np.float64)).astype(F32))
sigmoid = _un(lambda a: (F32(1) / (F32(1) + np.exp(-a.astype(np.float64)).astype(F32))).astype(F32))


def max(a, b):  # noqa: A001 (TileLang name)
    return _bin(np.maximum)(a, b)


def clamp(x, lo, hi):
    return _bin(np.minimum)(_bin(np.maximum)(x, lo), hi)


def Cast(dtype, x):
    x = _v(x)
    x = x if isinstance(x, Val) else Val(np.asarray(x))
    if dtype == "int32":
        return Val(x.a.astype(np.int64).astype(np.int32), x.bad)
    return Val(_store(dtype, x.a, x.bad), x.bad)


def reinterpret(dtype, x):
    x = _v(x)
    src, dst = {"uint32": (F32, np.uint32), "float32": (np.int32, F32)}[dtype]
    return Val(np.ascontiguousarray(x.a, dtype=src).view(dst).reshape(x.a.shape), x.bad)


def if_then_else(c, a, b):
    c, a, b = _v(c), _v(a), _v(b)
    if c.bad is not None:
        raise IndexError("condition depends on an out-of-bounds read")
    parts = []
    for t in (a, b):
        parts.append((t.a, t.bad) if isinstance(t, Val) else (t, None))
    ints = all(isinstance(p, (int, np.integer)) or np.asarray(p).dtype.kind in "iu" for p, _ in parts)
    r = np.where(c.a, parts[0][0], parts[1][0]).astype(np.int32 if ints else F32)
    bad = None
    if any(b is not None for _, b in parts):
        z = np.zeros(r.shape, dtype=bool)
        bad = np.where(c.a, z if parts[0][1] is None else parts[0][1], z if parts[1][1] is None else parts[1][1])
    return Val(r, bad)


def infinity(dtype):
    return np.float32(np.inf)


# --- loops, grid, launch --------------------------------------------------------------------
def Parallel(*extents):
    ext = [int(e) for e in extents]
    if len(ext) == 1:
        yield Val(np.arange(ext[0]))
    else:
        yield tuple(Val(g) for g in np.meshgrid(*(np.arange(e) for e in ext), indexing="ij", sparse=True))


def Pipelined(n, num_stages=0):
    return iter(range(int(n)))


def serial(n):
    return iter(range(int(n)))


class GemmWarpPolicy:
    FullRow = "FullRow"


def use_swizzle(panel_size):
    return None


def alloc_shared(shape, dtype):
    return Buf(shape, dtype)


alloc_fragment = alloc_shared
_CELL = [0, None]  # (cell number to run, grid extents)


class Kernel:
    def __init__(self, *extents, threads=None):
        self.ext = tuple(int(e) for e in extents)
        _CELL[1] = self.ext

    def __enter__(self):
        idx = np.unravel_index(_CELL[0], self.ext)
        idx = tuple(int(i) for i in idx)
        return idx if len(idx) > 1 else idx[0]

    def __exit__(self, *exc):
        return False


class _TensorSpec:
    def __init__(self, shape, dtype):
        self.shape = shape if isinstance(shape, tuple) else (shape,)
        self.dtype = dtype


class _TensorMeta(type):
    def __getitem__(cls, item):
        return _TensorSpec(*item)


class Tensor(metaclass=_TensorMeta):
    pass


def prim_func(f):
    f._is_prim = True
    return f


def _bind(spec, t, env, name):
    """Check one argument against its declared type and shape, then expose its values."""
    import minitorch as mt
    a = t.a
    want = {"bfloat16": mt.bfloat16, "float32": mt.float32, "int32": mt.int32, "float8_e4m3": mt.float8_e4m3fn,
            "float8_e8m0fnu": mt.float8_e8m0fnu, "float4_e2m1fn": mt.float4_e2m1fn_x2}[spec.dtype]
    if t.dtype is not want:
        raise TypeError(f"{name}: kernel expects {spec.dtype}, got {t.dtype}")
    if not a.flags.c_contiguous:
        raise ValueError(f"{name}: kernel arguments must be contiguous")
    shape = a.shape[:-1] + (a.shape[-1] * 2,) if want is mt.float4_e2m1fn_x2 else a.shape
    if len(shape) != len(spec.shape):
        raise ValueError(f"{name}: rank {len(shape)} vs {len(spec.shape)}")
    for d, s in zip(spec.shape, shape):
        if isinstance(d, Sym) and d.name != "expr":
            if env.setdefault(d.name, s) != s:
                raise ValueError(f"{name}: {d.name}={env[d.name]} vs {s}")
    return shape


def _check(spec, shape, name):
    for d, s in zip(spec.shape, shape):
        if int(d) != s:
            raise ValueError(f"{name}: declared {int(d)}, got {s}")


_DEC = {"float8_e4m3": fm.fp8_decode, "float8_e8m0fnu": fm.e8m0_decode,
        "float4_e2m1fn": lambda b: fm.fp4_decode(fm.fp4_unpack(b))}
_ENC = {"float8_e4m3": fm.fp8_encode, "float8_e8m0fnu": fm.e8m0_encode,
        "float4_e2m1fn": lambda v: fm.fp4_pack(fm.fp4_encode(v))}


def _launch(f, args):
    specs = list(f.__annotations__.items())
    if len(specs) != len(args):
        raise TypeError("kernel argument count")
    env, shapes = {}, []
    for (name, spec), t in zip(specs, args):
        shapes.append(_bind(spec, t, env, name))
    _ENV.append(env)
    try:
        bufs = []
        for (name, spec), t, shape in zip(specs, args, shapes):
            _check(spec, shape, name)
            vals = _DEC[spec.dtype](t.a) if spec.dtype in _DEC else t.a
            bufs.append(Buf(shape, spec.dtype, vals, is_global=True))
        _CELL[0] = 0
        for b in bufs:
            b.written = False
        t0 = time.perf_counter()
        f(*bufs)
        cell = time.perf_counter() - t0
        n = int(np.prod(_CELL[1]))
        STATS["kernels"] += 1
        STATS["cells"] += n
        if n > 1:
            _run_cells(f, bufs, n, cell)
        for (name, spec), t, b in zip(specs, args, bufs):
            if b.written and spec.dtype in _ENC:
                t.a[...] = _ENC[spec.dtype](b.a)
    finally:
        _ENV.pop()


def _run_cells(f, bufs, n, cell):
    """Grid cells are independent. Fork workers that write into shared pages."""
    w = min(WORKERS, n - 1)
    outs = [b for b in bufs if b.written]
    if w < 2 or cell * n < 0.5:  # forking a large process is not free
        for c in range(1, n):
            _CELL[0] = c
            f(*bufs)
        return
    original = [b.a for b in outs]
    for b in outs:
        shared = np.frombuffer(mmap.mmap(-1, builtins_max(b.a.nbytes, 1)), dtype=b.a.dtype).reshape(b.a.shape)
        shared[...] = b.a
        b.a = shared
    sys.stdout.flush()
    sys.stderr.flush()
    pids = []
    for r in range(w):
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                for c in range(1 + r, n, w):
                    _CELL[0] = c
                    f(*bufs)
                code = 0
            except BaseException:
                import traceback
                traceback.print_exc()
            finally:
                sys.stderr.flush()
                os._exit(code)
        pids.append(pid)
    failed = [p for p in pids if os.waitpid(p, 0)[1] != 0]
    if failed:
        raise RuntimeError(f"{len(failed)} kernel workers failed")
    for b, a in zip(outs, original):
        a[...] = b.a
        b.a = a


import builtins  # noqa: E402

builtins_max, min = builtins.max, builtins.min


class PassConfigKey:
    TL_DISABLE_WARP_SPECIALIZED = "a"
    TL_DISABLE_TMA_LOWER = "b"


def jit(pass_configs=None):
    def deco(make):
        def factory(*a, **k):
            f = make(*a, **k)
            return lambda *args: _launch(f, args)
        factory.__name__ = make.__name__
        return factory
    return deco


def install():
    pkg, lang = types.ModuleType("tilelang"), types.ModuleType("tilelang.language")
    for n in ("copy fill clear gemm reduce_sum reduce_max reduce_absmax exp sigmoid max clamp Cast reinterpret "
              "if_then_else infinity Parallel Pipelined serial GemmWarpPolicy use_swizzle alloc_shared "
              "alloc_fragment Kernel Tensor prim_func symbolic ceildiv").split():
        setattr(lang, n, globals()[n])
    pkg.jit, pkg.cdiv, pkg.PassConfigKey, pkg.language = jit, ceildiv, PassConfigKey, lang
    pkg.set_log_level = lambda level: None
    sys.modules["tilelang"], sys.modules["tilelang.language"] = pkg, lang
