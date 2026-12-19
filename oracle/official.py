"""Load the pinned official files unmodified on top of the numpy substitutes."""
import hashlib
import os
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.environ.get("OFFICIAL1214")  # required: path to the official DeepSeek-1214 reference checkout
SHA256 = {
    "model.py": "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
    "kernel.py": "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455",
    "engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
}

import minitorch  # noqa: E402
import minitile  # noqa: E402


def _isprime(n):
    """Deterministic Miller-Rabin for n < 3.3e24 (stands in for sympy.isprime)."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def source(name):
    if not REF:
        raise RuntimeError(
            "OFFICIAL1214 not set; point it at a checkout of the official "
            "DeepSeek-V4.1-Flash-1214 repository (see README Requirements)")
    with open(os.path.join(REF, "inference", name), "rb") as f:
        data = f.read()
    got = hashlib.sha256(data).hexdigest()
    if got != SHA256[name]:
        raise RuntimeError(f"{name}: sha256 {got} is not the pinned official file")
    return data


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m


def load():
    """Returns (model, kernel, engram) modules executed from the pinned bytes."""
    if "kernel" in sys.modules:
        return tuple(sys.modules[n] for n in ("model", "kernel", "engram"))
    minitorch.install()
    minitile.install()
    _stub("sympy", isprime=_isprime)
    # Text-only oracle. These two files are absent from the pinned reference directory.
    _stub("image_processor", IMAGE=0, IMAGE_END=1, IMAGE_NEW_LINE=2, IMAGE_START=3)
    _stub("vision", Aligner=None, ViT=None)
    out = []
    for name in ("kernel", "engram", "model"):
        m = types.ModuleType(name)
        m.__file__ = os.path.join(REF, "inference", name + ".py")
        sys.modules[name] = m
        exec(compile(source(name + ".py"), m.__file__, "exec", dont_inherit=True), m.__dict__)
        out.append(m)
    return out[2], out[0], out[1]
