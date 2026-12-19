"""Run plan for measuring layer and matrix sensitivity with few model runs, and its analysis.

16 switches = 8 layer groups x {W1+W3, W2}. Each run quantises about half of them (Plackett-Burman, 20 runs,
plus the mirrored 20 to cancel two-way interactions). All effects are estimated from all runs. In simulation
the error is about 0.7 of what one-group-at-a-time gives for the same number of runs.

  ../py design.py plan [--json FILE]     masks for TRIAL_MASK (patches/trial_mask.patch)
  ../py design.py simulate               recovery check with the noise level of the archived palette rows
  ../py design.py fit RUNS.json [--sensitivity OUT.json]   OUT.json is the input of allocate.py --sensitivity
                                         RUNS.json: {"rows": [{"mask": m, "prompt": p, "phase": "ar", "margin_change": x}, ...]}
"""
import argparse
import json
import sys

import numpy as np

import allocate
import archive as ar
import stats

GROUPS = ((0, 4), (4, 10), (10, 16), (16, 20), (20, 26), (26, 32), (32, 36), (36, 40))
FACTORS = [f"L{a}-{b - 1} {m}" for m in ("W1W3", "W2") for a, b in GROUPS]  # bit i of the mask


def plackett_burman_20():
    g = np.array([1, 1, -1, -1, 1, 1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, 1, 1, -1])
    x = np.array([np.roll(g, i) for i in range(19)])
    x = np.vstack([x, -np.ones(19, int)])
    if not np.array_equal(x.T @ x, 20 * np.eye(19, dtype=int)):
        raise AssertionError("not orthogonal")
    return x


def plan():
    x = plackett_burman_20()[:, :16]
    x = np.vstack([x, -x])
    return [int(sum(1 << i for i in range(16) if row[i] > 0)) for row in x]


def matrix(masks):
    return np.array([[(m >> i) & 1 for i in range(16)] for m in masks], float)


def fit(rows, boot=2000, seed=0):
    """Additive effect of each switch on the log-odds change. No intercept: mask 0 is the native run itself.
    Intervals resample prompts."""
    out = {}
    for phase in sorted({r["phase"] for r in rows}):
        by = {}
        for r in rows:
            if r["phase"] == phase:
                by.setdefault(r["prompt"], []).append((r["mask"], r["margin_change"]))
        gram = [(matrix([m for m, _ in v]), np.array([d for _, d in v])) for v in by.values()]
        gram = [(x.T @ x, x.T @ y) for x, y in gram]
        sol = lambda idx: np.linalg.solve(sum(gram[i][0] for i in idx) + 1e-9 * np.eye(16), sum(gram[i][1] for i in idx))
        est = sol(range(len(gram)))
        rng = np.random.default_rng(seed)
        b = np.array([sol(rng.integers(0, len(gram), len(gram))) for _ in range(boot)])
        lo, hi = np.quantile(b, [.025, .975], axis=0)
        out[phase] = {f: dict(effect=float(e), ci95=[float(l), float(h)]) for f, e, l, h in zip(FACTORS, est, lo, hi)}
    return out


def sensitivity(est):
    """layer_sensitivity for allocate.py, mean 1. Uses the pessimistic end of each interval and the worse phase, so a
    group that was measured badly is protected instead of being called harmless."""
    g = len(GROUPS)
    loss = np.array([max(sum(max(0, -e[FACTORS[i + k]]["ci95"][0]) for k in (0, g)) for e in est.values()) for i in range(g)])
    per = np.repeat(loss / [b - a for a, b in GROUPS], [b - a for a, b in GROUPS])
    return dict(layer_sensitivity=(per / per.mean()).tolist(),
                format_error={k: v[1] for k, v in allocate.FORMATS.items()}, format_error_source="archived weight probe")


def noise_sd():
    """Spread of the log-odds change within the archived 3-bit arm (autoregressive rows)."""
    d = []
    for c in ar.CASES:
        r = ar.decisions(c, "3")[1:]
        v = np.array([stats.margin(x[2]) - stats.margin(x[1]) for x in r])
        d += list(v - v.mean()) if len(v) > 1 else []
    return float(np.std(d, ddof=1))


def simulate(prompts=12, tokens=32, trials=40, seed=0):
    rng = np.random.default_rng(seed)
    sd, masks = noise_sd(), plan()
    miss, cover, oat = [], [], []
    for _ in range(trials):
        truth = -rng.gamma(1.0, .2, 16)
        rows = []
        x = matrix(masks) @ truth
        for p in range(prompts):
            shift = rng.normal(0, .3)  # prompts differ in how much they react
            for m, mu in zip(masks, x):
                # one row per run and prompt: the mean over its tokens
                rows.append(dict(mask=m, prompt=p, phase="ar", margin_change=mu * (1 + shift) + rng.normal(0, sd / tokens ** .5)))
        est = fit(rows, boot=300)["ar"]
        miss += [est[f]["effect"] - t for f, t in zip(FACTORS, truth)]
        cover += [est[f]["ci95"][0] <= t <= est[f]["ci95"][1] for f, t in zip(FACTORS, truth)]
        oat += list(rng.normal(0, sd / (prompts * tokens * len(masks) / 16) ** .5, 16))
    return dict(row_sd=sd, prompts=prompts, tokens=tokens, runs=len(masks), rmse=float(np.sqrt(np.mean(np.square(miss)))),
                interval_coverage=float(np.mean(cover)),
                noise_only_rmse_one_at_a_time=float(np.sqrt(np.mean(np.square(oat)))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("plan", "simulate", "fit"))
    p.add_argument("file", nargs="?")
    p.add_argument("--json")
    p.add_argument("--sensitivity")
    a = p.parse_args()
    if a.cmd == "plan":
        r = dict(factors=FACTORS, masks=plan(), controls=[0, 0xffff], note="mask 0 must reproduce native logits bit for bit")
    elif a.cmd == "simulate":
        r = simulate()
    else:
        with open(a.file) as f:
            r = fit(json.load(f)["rows"])
        if a.sensitivity:
            with open(a.sensitivity, "w") as f:
                json.dump(sensitivity(r), f, indent=1)
    print(json.dumps(r, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
