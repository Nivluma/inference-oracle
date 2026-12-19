"""Layer/expert/matrix format allocation from archived routing, scored on prompts it never saw.

Damage model (a proxy, not a quality measurement): each routed expert is added with weight w, so a format
with relative output error r contributes w^2 r^2 to the squared error of the layer's MoE output. Summed over
traffic this is  S_layer * E[w^2 | expert] * traffic * r^2. Bytes are either read per token or stored.

  ../py allocate.py [--budget read|store] [--json FILE] [--out ALLOCATION.json]

r^2 per format comes from sensitivity.json when a calibrated capture exists (see REPORT.md). Until then it is
the archived weight probe: 18 W1 matrices, layers 0-2, one token. It knows nothing about deeper layers, so
every allocation written here is labelled provisional.
"""
import argparse
import json
import os

import numpy as np

import archive as ar

L, E = ar.LAYERS, ar.EXPERTS
BLOCKS = 3 * 5120 * 2304 // 32
# bytes per 32-weight block including the E8M0 scale byte; squared relative output error of one projection
# (median projection_rel of logs/after-integrity.log; same nominal rate, not the same quantiser as the palette)
FORMATS = {"native": (17, 0.0), "3bit": (14, 0.1514 ** 2), "2bit": (10, 0.3037 ** 2)}
# code-v3-peer.log is left out on purpose: it has the same prompt as roll-metal-code.log
FIT = ("extended-v6-2560.log", "prose-v6-confirm.log", "needle-v6-512-control.log")
HELD = {"new_domains": ("roll-metal-math.log", "roll-metal-code.log", "roll-metal-json.log", "roll-metal-copy.log"),
        "same_domain": ("needle-v6-1024-10.log", "needle-v5-129-50.log")}  # other box lists, same template as a fit log


def traffic(names, decode_only=False):
    """Uses and summed squared routing weight per (layer, expert), averaged over logs so that the longest
    prompt does not dominate. Returns per-position rates."""
    n, m = np.zeros((L, E)), np.zeros((L, E))
    used = 0
    for name in names:
        ids, w, prompt = ar.routes(name)
        if decode_only:
            if prompt is None:
                prompt = ar.prompt_len(name.split("-")[-1][:-4])
            ids, w = ids[prompt:], w[prompt:]
        if not len(ids):
            continue
        a, b = np.zeros((L, E)), np.zeros((L, E))
        lay = np.broadcast_to(np.arange(L)[None, :, None], ids.shape)
        np.add.at(a, (lay, ids), 1)
        np.add.at(b, (lay, ids), w ** 2)
        n += a / len(ids)
        m += b / len(ids)
        used += 1
    return n / used, m / used


def shrink(n, m, lam):
    """Experts never seen in the fit set are not harmless. Mix a share lam of the layer's mean into each row."""
    pn = np.full((L, E), 6 / E)
    return (1 - lam) * n + lam * pn, (1 - lam) * m + lam * pn * (m.sum(1, keepdims=True) / n.sum(1, keepdims=True))


def choose_shrinkage(err, size, bpw=3.85):
    """Leave one FIT log out. The held-out logs are not consulted."""
    score = {}
    for lam in (0.0, .02, .05, .1, .2, .4, .7):
        tot = 0
        for out in FIT:
            n, m = shrink(*traffic([x for x in FIT if x != out]), lam)
            c = solve((m * err[:, None, None]).reshape(len(err), -1),
                      (np.ones_like(n) * size[:, None, None]).reshape(len(err), -1), L * E * bpw * 4).reshape(L, E)
            tot += float((traffic([out])[1] * err[c]).sum())
        score[lam] = tot / len(FIT)
    return min(score, key=score.get), score


def solve(damage, cost, budget):
    """Multiple-choice knapsack by Lagrangian bisection. damage, cost: [formats, items]. Returns choice."""
    pick = lambda lam: (damage + lam * cost).argmin(0)
    total = lambda c: np.take_along_axis(cost, c[None], 0).sum()
    lo, hi = 0.0, 1.0
    if total(pick(0.0)) <= budget:
        return pick(0.0)
    while total(pick(hi)) > budget:
        hi *= 4
        if hi > 1e30:
            raise ValueError("budget below the cheapest format")
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if total(pick(mid)) > budget else (lo, mid)
    return pick(hi)


def evaluate(choice, n, m, sens, err, size, hot=None, cache_gb=64):
    """choice [L,E]. Damage and bytes on a traffic table. hot: fit traffic, used to fill a static RAM pin."""
    b = size[choice] * BLOCKS / 1e9
    out = dict(damage=float((sens[:, None] * m * err[choice]).sum()), read_gb_per_token=float((n * b).sum()), stored_gb=float(b.sum()))
    if hot is not None:
        order = np.argsort(-hot.ravel(), kind="stable")
        miss = np.ones(L * E, bool)
        miss[order[np.cumsum(b.ravel()[order]) <= cache_gb]] = False
        out["miss_gb_per_token"] = float((n * b).ravel()[miss].sum())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--budget", choices=("read", "store"), default="read")
    p.add_argument("--sensitivity", help="JSON with layer_sensitivity [40] and format_error {name: r^2}")
    p.add_argument("--cache-gb", type=float, default=64, help="static RAM pin for routed experts, all nodes together")
    p.add_argument("--json")
    p.add_argument("--out")
    a = p.parse_args()
    names = list(FORMATS)
    size = np.array([FORMATS[k][0] for k in names], float)
    err = np.array([FORMATS[k][1] for k in names])
    sens, calibrated = np.ones(L), False
    if a.sensitivity:
        with open(a.sensitivity) as f:
            s = json.load(f)
        sens, calibrated = np.array(s["layer_sensitivity"], float), True
        err = np.array([s["format_error"][k] for k in names])
    lam, lam_scores = choose_shrinkage(err, size)
    n, m = shrink(*traffic(FIT), lam)
    held = {k: traffic(v) for k, v in HELD.items()}
    held["new_domains_decode"] = traffic(HELD["new_domains"], decode_only=True)
    uniform = {k: np.full((L, E), i) for i, k in enumerate(names)}
    mixed = uniform["native"].copy()
    mixed[4:36] = names.index("3bit")  # the Phase 1 "mixed" arm also left W2 native; here whole experts
    rows = []

    def score(label, c):
        r = dict(plan=label, share={k: round(float((c == i).mean()), 4) for i, k in enumerate(names)},
                 fit=evaluate(c, n, m, sens, err, size),
                 held_out={k: evaluate(c, *v, sens, err, size, n, a.cache_gb) for k, v in held.items()})
        rows.append(r)
        return r
    for k, c in uniform.items():
        score("uniform " + k, c)
    score("layers 4-35 3bit", mixed)
    use = n if a.budget == "read" else np.ones_like(n)
    damage = (sens[:, None] * m * err[:, None, None]).reshape(len(names), -1)
    cost = (use * size[:, None, None]).reshape(len(names), -1)
    plans = {}
    rng = np.random.default_rng(0)
    for bpw in (4.0, 3.85, 3.5, 3.0):
        budget = use.sum() * bpw * 4  # bytes per block at this average rate
        c = solve(damage, cost, budget).reshape(L, E)
        plans[bpw] = c
        score(f"allocated {bpw} bpw", c)
        # controls: same number of experts per format, assigned at random / by frequency alone
        score(f"random    {bpw} bpw", rng.permutation(c.ravel()).reshape(L, E))
        by_n = solve((n * err[:, None, None]).reshape(len(names), -1), cost, budget).reshape(L, E)
        score(f"frequency {bpw} bpw", by_n)
    print(f"budget on bytes {a.budget}; sensitivity {'calibrated' if calibrated else 'UNCALIBRATED (all layers equal)'}; "
          f"shrinkage {lam} (leave-one-fit-log-out); RAM pin {a.cache_gb} GB")
    print(f"{'plan':22s} {'native/3/2 share':16s} damage on held-out prompts           GB per token (new domains)   stored")
    print(f"{'':39s} new dom.  decode   same dom.     all reads  after pin        GB")
    for r in rows:
        h = r["held_out"]
        print(f"{r['plan']:22s} {'/'.join(f'{v:.2f}' for v in r['share'].values()):16s} {h['new_domains']['damage']:<9.4f} "
              f"{h['new_domains_decode']['damage']:<8.4f} {h['same_domain']['damage']:<13.4f} {h['new_domains']['read_gb_per_token']:<10.3f} "
              f"{h['new_domains']['miss_gb_per_token']:<16.3f} {h['new_domains']['stored_gb']:.1f}")
    seen = traffic(FIT)[0] > 0
    cover = dict(experts=L * E, seen_in_fit=int(seen.sum()),
                 **{k + "_traffic_to_unseen_experts": round(float((v[0] * ~seen).sum() / v[0].sum()), 4) for k, v in held.items()})
    print(cover)
    out = dict(budget=a.budget, calibrated=calibrated, formats=FORMATS, fit=FIT, held_out=HELD, coverage=cover, shrinkage=dict(chosen=lam, scores=lam_scores),
               cache_gb=a.cache_gb, plans=rows, inputs=ar.sources(*FIT, *[x for v in HELD.values() for x in v]))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(status="PROVISIONAL" if not calibrated else "calibrated, quality not yet judged",
                           formats=names, bpw=3.85, budget=a.budget, choice=["".join(map(str, r)) for r in plans[3.85]]), f, indent=0)


if __name__ == "__main__":
    main()
