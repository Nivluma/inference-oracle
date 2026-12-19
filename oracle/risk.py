"""How far does the smallest possible input change travel through the official activation quantisers?

One element per 32-wide block (or the block maximum) is moved by one BF16 step, then the executed official
act_quant (FP8) and fp4_act_quant (FP4) run on both versions. Usage: risk.py [--blocks N] [--json FILE]
"""
import argparse
import json

import numpy as np

import formats as fm
import official

M, K, E = official.load()
import minitorch as t  # noqa: E402


def step(a, at):
    b = a.copy()
    i = np.arange(len(a))
    u = fm.bf16_bits(a[i, at]).astype(np.uint16) + np.uint16(1)  # one step away from zero
    b[i, at] = fm.from_bf16_bits(u)
    return b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", type=int, default=100000)
    p.add_argument("--json")
    a = p.parse_args()
    rng = np.random.default_rng(0)
    # log-uniform block level, so that maxima fall uniformly within a binade
    x = fm.bf16(rng.standard_normal((a.blocks, 32)).astype(np.float32) * np.exp2(rng.uniform(-3, 3, (a.blocks, 1))).astype(np.float32))
    quant = {"fp8": lambda v: K.act_quant(v, 32, "ue8m0", t.float8_e8m0fnu, True), "fp4": lambda v: K.fp4_act_quant(v, 32, True, t.float8_e8m0fnu)}
    out = {}
    for name, q in quant.items():
        f = lambda v: q(t._wrap(v[None].copy(), t.bfloat16)).a[0]
        base = f(x)
        for which, at in (("random element", rng.integers(0, 32, a.blocks)), ("block maximum", np.abs(x).argmax(1))):
            y = step(x, at)
            d = f(y) - base
            n = (d != 0).sum(1)
            size = np.linalg.norm(d, axis=1) / np.linalg.norm(x, axis=1)
            inp = np.linalg.norm(y - x, axis=1) / np.linalg.norm(x, axis=1)
            out[f"{name}, {which}"] = r = dict(
                blocks_changed=float((n > 0).mean()), blocks_with_several_changed=float((n > 1).mean()),
                median_gain_when_changed=float(np.median((size / inp)[n > 0])),
                max_relative_change=float(size.max()),
                rms_gain=float(np.sqrt((size ** 2).mean() / (inp ** 2).mean())))
            print(name, which, json.dumps(r))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
