"""Compare encoders on synthetic weights calibrated to the two archived weight-error figures.

No model weights are read. What the archive pins down: for 18 native W1 matrices the Phase 1 uniform
quantiser gives relative weight error 0.3655 (2 bit) and 0.1856 (3 bit), and output errors that are 1.21x
smaller. The shape of the weight distribution is fitted to the first pair. The input covariance is unknown,
so results are given for three assumed spectra; only the ranking between methods is meant to transfer.
"""
import argparse
import json

import numpy as np

import quantizers as qz

TARGET = {2: .36549, 3: .18562}  # medians of logs/after-integrity.log


def mxfp4(w):
    """Float weights -> nibbles and E8M0 scales, as a native checkpoint stores them."""
    r, c = w.shape
    a = np.abs(w).reshape(r, c // 32, 32).max(-1)
    s = np.exp2(np.ceil(np.log2(a / 6)))
    x = np.abs(w) / np.repeat(s, 32, 1)
    m = np.abs(x[..., None] - qz.LEVEL).argmin(-1)
    return (m | (w < 0) * 8).astype(np.uint8), s


def phase1_uniform(w, bits):
    """approx() of scripts/weight_probe.py: symmetric odd levels, FP16 scale per 32, four refits."""
    m, z = 2 ** bits - 1, w.reshape(-1, 32)
    s = np.abs(z).max(1, keepdims=True) / m
    for _ in range(4):
        q = np.clip(2 * np.rint((z / np.maximum(s, 1e-30) + 1) * .5) - 1, -m, m)
        s = (q * z).sum(1, keepdims=True) / (q * q).sum(1, keepdims=True)
    return (q * s).reshape(w.shape)


def weights(kind, shape, rng):
    if kind == "gauss":
        return rng.standard_normal(shape)
    if kind == "laplace":
        return rng.laplace(size=shape)
    return rng.standard_t(float(kind[1:]), size=shape)


def calibrate(rng):
    out = {}
    for kind in ("gauss", "t12", "t8", "t5", "laplace"):
        c, s = mxfp4(weights(kind, (256, 2048), rng))
        w = qz.decode(c, s)
        rel = {b: float(np.linalg.norm(phase1_uniform(w, b) - w) / np.linalg.norm(w)) for b in (2, 3)}
        out[kind] = dict(rel2=rel[2], rel3=rel[3], miss=max(abs(rel[b] / TARGET[b] - 1) for b in (2, 3)), entropy_bits=qz.entropy(c))
    return out


def inputs(kind, n, d, rng, basis=None):
    """flat: independent equal columns. mild: log-normal column scales and a rank-32 component.
    strong: the same with 8 massive columns."""
    g = np.random.default_rng(5)
    x = rng.standard_normal((n, d))
    if kind == "flat":
        return x
    x = .7 * x + rng.standard_normal((n, 32)) @ g.standard_normal((32, d)) / 32 ** .5 * .7
    col = np.exp(.5 * g.standard_normal(d))
    if kind == "strong":
        col[g.choice(d, 8, replace=False)] *= 15
    return x * col


def run(seed=0, rows=128, cols=1024, n=8192):
    rng = np.random.default_rng(seed)
    cal = calibrate(rng)
    kind = min(cal, key=lambda k: cal[k]["miss"])
    c, s = mxfp4(weights(kind, (rows, cols), rng))
    w = qz.decode(c, s)
    out = dict(calibration=cal, weights=kind, shape=[rows, cols], calibration_rows=n, inputs={})
    for spec in ("flat", "mild", "strong"):
        x, test = inputs(spec, n, cols, rng), inputs(spec, n, cols, rng)
        h = x.T @ x / n
        y = test @ w.T
        rel = lambda q: float(np.linalg.norm(test @ (qz.decode(q, s) - w).T) / np.linalg.norm(y))
        wrel = lambda q: float(np.linalg.norm(qz.decode(q, s) - w) / np.linalg.norm(w))
        t2, t3 = (qz.learn(c, s, b, np.diag(h)) for b in (2, 3))
        base, full = qz.residual(c, s, np.diag(h), t3)
        u2, u3 = (qz.learn(c, s, b, np.ones(cols)) for b in (2, 3))
        plans = {
            "2b palette (Phase 1)": (10, qz.palette(c, s, 2)), "2b weighted": (10, qz.palette(c, s, 2, h)),
            "2b learned": (10, qz.palette(c, s, 2, h, t2)), "2b feedback": (10, qz.feedback(c, s, 2, h, t2)),
            "2b residual base": (10, base),
            "2b + 1 outlier": (11, qz.outlier(c, s, 1, h, t2)), "2b + 2 outliers": (12, qz.outlier(c, s, 2, h, t2)),
            "2b + 4 outliers": (14, qz.outlier(c, s, 4, h, t2)),
            "3b palette (Phase 1)": (14, qz.palette(c, s, 3)), "3b weighted": (14, qz.palette(c, s, 3, h)),
            "3b learned, no activations": (14, qz.palette(c, s, 3, np.ones(cols), u3)),
            "3b learned": (14, qz.palette(c, s, 3, h, t3)), "3b feedback": (14, qz.feedback(c, s, 3, h, t3)),
            "3b residual full": (14, full)}
        out["inputs"][spec] = {k: dict(bytes=b, bpw=b / 4, output_rel=rel(q), weight_rel=wrel(q)) for k, (b, q) in plans.items()}
        out["inputs"][spec]["tables"] = {"2": t2, "3": t3}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json")
    p.add_argument("--seeds", type=int, default=3)
    a = p.parse_args()
    runs = [run(s) for s in range(a.seeds)]
    print("calibration (target 2b .3655, 3b .1856):")
    for k, v in runs[0]["calibration"].items():
        print(f"  {k:8s} 2b {v['rel2']:.4f}  3b {v['rel3']:.4f}  worst miss {v['miss']:.1%}  nibble entropy {v['entropy_bits']:.3f} bits")
    print("weight shape used:", [r["weights"] for r in runs])
    names = [k for k in runs[0]["inputs"]["flat"] if k != "tables"]
    print(f"{'relative output error on fresh inputs':32s} bpw   " + "  ".join(f"{s:14s}" for s in ("flat", "mild", "strong")))
    table = {}
    for k in names:
        cells = []
        for spec in ("flat", "mild", "strong"):
            v = [r["inputs"][spec][k]["output_rel"] for r in runs]
            table.setdefault(k, {})[spec] = [float(np.mean(v)), float(np.ptp(v))]
            cells.append(f"{np.mean(v):.4f}±{np.ptp(v) / 2:.4f}")
        print(f"{k:32s} {runs[0]['inputs']['flat'][k]['bpw']:.2f}  " + "  ".join(f"{c:14s}" for c in cells))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(summary=table, runs=runs), f, indent=1)


if __name__ == "__main__":
    main()
