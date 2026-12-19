"""Quality comparison with controls, on archived paired decisions and routes.

  ../py evaluate.py archive [--json FILE]      analyse the Phase 1 palette and teacher logs
  ../py evaluate.py judge ROWS.jsonl           apply the pre-registered rule to a future run
  ../py evaluate.py power                      sample sizes for that run

ROWS.jsonl, one object per scored token:
  {"arm": "null"|NAME, "prompt": id, "domain": str, "phase": "prefill"|"ar", "pos": int,
   "nll_ref": x, "nll_trial": y, "kl": z, "top1_ref": id, "top1_trial": id}
"""
import argparse
import json
import sys

import numpy as np

import archive as ar
import stats

RULE = dict(nll_margin=0.01,       # nats per token: largest acceptable mean loss increase (about 1% perplexity)
            flip_margin=0.01,      # largest acceptable rate of top-1 changes beyond the null arm
            confident_margin=0.5,  # nats of log-odds lost on tokens the reference is sure of (nll < 0.1)
            alpha=.05, min_prompts=100, min_tokens=20000, min_null_prompts=100)


def rows_of(arm):
    out = []
    for case in ar.CASES:
        for i, (gold, a, b, kl, t0, t1) in enumerate(ar.decisions(case, arm)):
            out.append(dict(arm=arm, prompt=case, phase="ar" if i else "prefill", pos=i, gold=gold, nll_ref=a, nll_trial=b,
                            kl=kl, top1_ref=t0, top1_trial=t1))
    return out


def summary(rows):
    a, b = (np.array([r[k] for r in rows]) for k in ("nll_ref", "nll_trial"))
    d = stats.margin(b) - stats.margin(a)
    by = {}
    for r, x, y in zip(rows, d, b - a):
        by.setdefault(r["prompt"], []).append((x, y))
    g = [np.array(v) for v in by.values()]
    return dict(rows=len(rows), prompts=len(by), kl_mean=float(np.mean([r["kl"] for r in rows])),
                kl_median=float(np.median([r["kl"] for r in rows])), kl_max=float(max(r["kl"] for r in rows)),
                nll_change_mean=float((b - a).mean()), nll_change_sd=float((b - a).std(ddof=1)) if len(rows) > 1 else None,
                margin_change_mean=float(d.mean()), margin_change_median=float(np.median(d)),
                margin_change_sd=float(d.std(ddof=1)) if len(rows) > 1 else None,
                rows_less_confident=int((d < 0).sum()), sign_test_p=stats.sign_test(d), signed_rank_p=stats.signed_rank(d),
                margin_change_ci95_by_prompt=stats.cluster_bootstrap([x[:, 0] for x in g]) if len(g) > 1 else None,
                prompts_less_confident=int(sum(x[:, 0].mean() < 0 for x in g)),
                top1_changes=int(sum(r["top1_ref"] != r["top1_trial"] for r in rows)))


def route_table():
    """Per-layer overlap of the selected expert sets with the native Metal run."""
    out = {}
    for arm in ("teacher", *ar.ARMS):
        acc = {"prefill": [], "ar": []}
        for case in ar.CASES:
            ref, _, _ = ar.routes(f"roll-metal-{case}.log")
            ids, _, _ = ar.routes(f"roll-teacher-{case}.log" if arm == "teacher" else f"palette-{case}-{arm}.log")
            if ids.shape != ref.shape:
                raise ValueError((case, arm, ids.shape, ref.shape))
            common = (ids[..., :, None] == ref[..., None, :]).any(-1).sum(-1)  # [pos, layer] shared experts of 6
            n = ar.prompt_len(case)
            acc["prefill"].append(common[:n])
            acc["ar"].append(common[n:])
        r = {}
        for phase, c in acc.items():
            c = np.concatenate(c)
            r[phase] = dict(rows=int(c.size), same_set=float((c == 6).mean()), overlap=float(c.mean() / 6),
                            overlap_by_layer=[round(float(v), 4) for v in c.mean(0) / 6])
        out[arm] = r
    return out


def archive_report():
    out = {"note": "Row 0 of each prompt is the prefill output; later rows are teacher-forced autoregressive steps. "
                   "4 prompts, 18 rows: this can show an effect, it cannot certify quality.", "arms": {}}
    for arm in ("teacher", *ar.ARMS):
        rows = rows_of(arm)
        out["arms"][arm] = dict(all=summary(rows), **{p: summary([r for r in rows if r["phase"] == p]) for p in ("prefill", "ar")},
                                margin_change=[round(float(stats.margin(r["nll_trial"]) - stats.margin(r["nll_ref"])), 3) for r in rows])
    out["routes"] = route_table()
    out["inputs"] = ar.sources(*[f"roll-compare-{c}.log" for c in ar.CASES],
                               *[f"palette-{c}-{a}.log" for c in ar.CASES for a in ar.ARMS],
                               *[f"roll-{k}-{c}.log" for c in ar.CASES for k in ("metal", "teacher")])
    return out


def _upper(groups, alpha, n=4000, seed=0):
    """One-sided upper bound of the mean, resampling prompts."""
    sums, cnt = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    pick = np.random.default_rng(seed).integers(0, len(groups), (n, len(groups)))
    return float(np.quantile(sums[pick].sum(1) / cnt[pick].sum(1), 1 - alpha))


def judge(rows, rule=RULE):
    """PASS only if every bound holds in BOTH phases. Too little data is INCONCLUSIVE, never a pass."""
    out = {}
    for r in rows:
        if r["phase"] not in ("prefill", "ar") or not all(np.isfinite([r["nll_ref"], r["nll_trial"], r["kl"]])):
            raise ValueError(f"bad row {r}")
    null = [r for r in rows if r["arm"] == "null"]
    for arm in sorted({r["arm"] for r in rows} - {"null"}):
        res = {}
        for phase in ("prefill", "ar"):
            def part(src):
                g = {}
                for r in src:
                    if r["phase"] == phase:
                        g.setdefault(r["prompt"], []).append(r)
                return g
            t, n0 = part(r for r in rows if r["arm"] == arm), part(null)
            count = sum(map(len, t.values()))
            if len(t) < rule["min_prompts"] or count < rule["min_tokens"] or len(n0) < rule["min_null_prompts"]:
                res[phase] = dict(verdict="INCONCLUSIVE", why=f"{len(t)} prompts, {count} tokens, {len(n0)} null prompts")
                continue
            nll = _upper([np.array([r["nll_trial"] - r["nll_ref"] for r in g]) for g in t.values()], rule["alpha"])
            flips = lambda g: np.array([r["top1_ref"] != r["top1_trial"] for r in g], float)
            base = float(np.mean(np.concatenate([flips(g) for g in n0.values()])))
            flip = _upper([flips(g) for g in t.values()], rule["alpha"]) - base
            sure = [[r for r in g if r["nll_ref"] < .1] for g in t.values()]
            sure = [np.array([stats.margin(max(r["nll_ref"], 1e-12)) - stats.margin(max(r["nll_trial"], 1e-12)) for r in g])
                    for g in sure if g]
            conf = _upper(sure, rule["alpha"]) if sure else float("nan")
            ok = nll <= rule["nll_margin"] and flip <= rule["flip_margin"] and conf <= rule["confident_margin"]
            res[phase] = dict(verdict="PASS" if ok else "FAIL", nll_upper=nll, flip_excess_upper=flip, confident_loss_upper=conf)
        v = [p["verdict"] for p in res.values()]
        out[arm] = dict(verdict="FAIL" if "FAIL" in v else "INCONCLUSIVE" if "INCONCLUSIVE" in v else "PASS", **res)
    return out


def power():
    """Tokens needed, from the archived spread. The design effect is an assumption, not a measurement."""
    out = {}
    for arm in ("teacher", *ar.ARMS):
        sd = summary(rows_of(arm))["nll_change_sd"]
        out[arm] = dict(nll_sd=sd, tokens={f"delta={d} design={k}": stats.tokens_needed(sd, d, design=k)
                                           for d in (.02, .01, .005) for k in (1, 3)})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("archive", "judge", "power"))
    p.add_argument("file", nargs="?")
    p.add_argument("--json")
    a = p.parse_args()
    if a.cmd == "judge":
        with open(a.file) as f:
            r = judge([json.loads(x) for x in f if x.strip()])
        print(json.dumps(r, indent=1))
    elif a.cmd == "power":
        r = power()
        print(json.dumps(r, indent=1))
    else:
        r = archive_report()
        print(f"{'arm':8s} {'phase':8s} rows  mean KL   median KL  dNLL     log-odds change (median)  less sure  sign p   rank p")
        for arm, v in r["arms"].items():
            for phase in ("all", "prefill", "ar"):
                s = v[phase]
                print(f"{arm:8s} {phase:8s} {s['rows']:4d}  {s['kl_mean']:.2e}  {s['kl_median']:.2e}  {s['nll_change_mean']:+.4f}  "
                      f"{s['margin_change_mean']:+.2f} ({s['margin_change_median']:+.2f})           {s['rows_less_confident']:2d}/{s['rows']:<2d}     "
                      f"{s['sign_test_p']:.2g}  {s['signed_rank_p']:.2g}")
            print(f"{'':8s} 95% interval by prompt {v['all']['margin_change_ci95_by_prompt']}")
        for arm, v in r["routes"].items():
            print(f"routes {arm:8s} " + "  ".join(f"{k}: same set {x['same_set']:.3f}, overlap {x['overlap']:.3f}" for k, x in v.items()))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
