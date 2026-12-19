"""Executed official Transformer vs production C++ Model on a synthetic checkpoint.

  ../py oracle.py record  NAME --prefill P --total N [--mode native|serial|tree|f64|torch-tree|torch-f64]
  ../py oracle.py native  NAME [--edit NAME]   forced and free replay of the C++ model
  ../py oracle.py compare NAME [--edit NAME] [--json FILE]
  ../py oracle.py noise   NAME OTHER           official vs official, different summation order
  ../py oracle.py all     NAME --prefill P --total N

Recordings go to build/rec/NAME. "prefill" positions and "ar" (token-by-token)
positions are always reported separately.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

import edits
import formats as fm
import synth
import warpgrid_src as ws

SYN = os.path.join(ws.BUILD, "synth")
GROUPS = [[0, 1], list(range(2, 8)), list(range(8, 14)), list(range(14, 20)), [20, 21, 22, 23],
          *([20, *range(s, s + 4)] for s in (24, 28, 32, 36))]


def tensors():
    t = synth.build()
    if not os.path.exists(os.path.join(SYN, "dsv41_token_map.json")):
        synth.write(SYN, t)
    return t


def rec(name, ext=""):
    d = os.path.join(ws.BUILD, "rec", name)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, ext)


def tokens(n, seed):
    """Random text ids plus literal repeats, so that n-grams and retrieval see earlier context."""
    rng = np.random.default_rng(seed)
    ids = rng.integers(3, 128000, n)
    for s in range(64, n - 16, 160):
        ids[s:s + 16] = ids[s - 48:s - 32]
    ids[0] = 0
    return ids


def record(a):
    M, t, model = synth.official_model(tensors(), max_len=max(2048, a.total + 8))
    import minitile
    t.set_reduction(a.mode.replace("torch-", ""))  # torch-*: only the PyTorch reductions change, not the kernels
    minitile.set_order(*{"torch-tree": ("serial", "serial"), "torch-f64": ("serial", "serial"), "native": ("serial", "serial"), "serial": ("serial", "serial"),
                         "tree": ("tree", "tree"), "f64": ("f64", "f64")}[a.mode])
    if (a.mode == "native" or a.mode.startswith("torch-")) and not a.interpret:
        import fastkernels
        fastkernels.enable(sys.modules["kernel"])
    ids = tokens(a.total, a.seed)
    np.savetxt(rec(a.name, "tokens"), ids, fmt="%d")
    L = len(model.layers)
    data = [dict(h=[], p=[], a=[], r=[], w=[], s=[]) for _ in range(L)]
    now = {}

    def wrap(obj, f):
        real = obj.forward
        obj.forward = lambda *x, **k: f(real, *x, **k)

    for l, layer in enumerate(model.layers):
        d = data[l]

        def block(real, x, start, pre, mask, l=l, d=d):
            if model.layers[l].engram is None:
                d["h"].append(x.a[0].copy())
            d["p"].append(pre.a[0].copy())
            now["t"] = time.time()
            y = real(x, start, pre, mask)
            if start == 0:
                print(f"  layer {l} {time.time() - now['t']:.1f}s", flush=True)
            return y

        def attn(real, x, start, l=l, d=d):
            y = real(x, start)
            d["a"].append(y.a[0].copy())
            if l >= 2:
                off = x.a.shape[1] if start == 0 else 128
                sel = M.shared_attn.topk_idxs.a[0]
                d["s"] += [(r[r >= 0] - off).tolist() for r in sel]
            else:
                d["s"] += [[] for _ in range(x.a.shape[1])]
            return y

        def gate(real, x, mask, d=d):
            w, i = real(x, mask)
            o = np.argsort(i.a, axis=1)
            d["r"].append(np.take_along_axis(i.a, o, 1))
            d["w"].append(np.take_along_axis(w.a, o, 1))
            return w, i

        if layer.engram is not None:
            wrap(layer.engram, lambda real, x, h, m, d=d: (d["h"].append(x.a[0].copy()), real(x, h, m))[1])
        wrap(layer, block)
        wrap(layer.attn, attn)
        wrap(layer.ffn.gate, gate)

    logits, final = [], []
    real_pre = M.Block.hc_pre
    last = model.layers[L - 1]

    def collapse(x, p):  # Transformer.forward calls layer.hc_pre once more after the last block
        now["final"] = (x.a[0].copy(), p.a[0].copy())
        return real_pre(last, x, p)
    last.hc_pre = collapse
    t0, pos = time.time(), 0
    while pos < a.total:
        n = a.prefill if pos == 0 and a.prefill else 1
        _, lg, _ = model(t.Tensor(ids[None, pos:pos + n].astype(np.int64), t.int64), pos)
        logits.append(lg.a[0].copy())
        final.append(now["final"])
        pos += n
        if pos % 10 == 0 or n > 1:
            print(f"pos {pos} {time.time() - t0:.0f}s", flush=True)
    for l, d in enumerate(data):
        for k, ext in (("h", "h"), ("p", "p"), ("a", "a")):
            np.concatenate(d[k]).astype("<f4").tofile(rec(a.name, f"off.{ext}{l}"))
        np.savez(rec(a.name, f"off.r{l}.npz"), ids=np.concatenate(d["r"]), w=np.concatenate(d["w"]))
        with open(rec(a.name, f"off.s{l}"), "w") as f:
            f.writelines(" ".join(map(str, s)) + "\n" for s in d["s"])
    np.concatenate([f[0] for f in final]).tofile(rec(a.name, f"off.h{L}"))
    np.concatenate([f[1] for f in final]).tofile(rec(a.name, f"off.p{L}"))
    np.stack(logits).tofile(rec(a.name, "off.logits"))
    with open(rec(a.name, "meta.json"), "w") as f:
        json.dump(dict(prefill=a.prefill, total=a.total, mode=a.mode, seed=a.seed, interpret=a.interpret, cells=minitile.STATS["cells"],
                       seconds=round(time.time() - t0, 1)), f)


def meta(name):
    with open(rec(name, "meta.json")) as f:
        return json.load(f)


def binary(edit):
    """Probes sit on top of fix_all. Seeded bugs also get the libm rounding, so that their baseline is exactly zero."""
    change = [] if not edit else edits.EDITS[edit]
    if edit.startswith(("bug_", "probe_")):
        change = edits.EDITS["fix_all"] + (edits.EDITS["probe_libm"] if edit.startswith("bug_") else []) + change
    src = ws.narrow(edits=change, tag="-" + edit if edit else "")
    return ws.compile_cpp(os.path.join(ws.HERE, "replay.cpp"), "replay", ("-O3", "-ffp-contract=off"), src=src)


def native(a, layers=None, free=True):
    if not os.path.exists(os.path.join(SYN, "dsv41_token_map.json")):
        tensors()
    m, exe = meta(a.name), binary(a.edit)
    tag = a.edit or "nat"
    env = dict(os.environ, DS1214_PREFILL_BATCH="1", DS1214_WIDE_PROMPT="1")
    jobs = []
    base = [SYN, rec(a.name, "tokens"), str(m["prefill"])]
    for g, group in enumerate(GROUPS):
        if layers is not None and not set(group) & set(layers):
            continue
        out = rec(a.name, f"{tag}.g{g}")
        jobs.append((out, [exe, "forced", *base, out, rec(a.name, "off"), *map(str, group)]))
    if free:
        out = rec(a.name, f"{tag}.free")
        jobs.append((out, [exe, "free", *base, out]))
    t0, procs = time.time(), []
    for out, cmd in jobs:
        with open(out + ".log", "w") as log:
            procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
    for (out, _), p in zip(jobs, procs):
        if p.wait():
            with open(out + ".log") as log:
                raise RuntimeError(f"{out}.log: " + log.read()[-400:])
    print(f"native {tag}: {time.time() - t0:.0f}s")


def f4(path, *shape):
    return np.fromfile(path, dtype="<f4").reshape(shape)


def lines(path):
    with open(path) as f:
        return [s.split() for s in f]


def routes(path, layer):
    rows = {}
    with open(path) as f:
        for line in f:
            if line.startswith("route "):
                p = line.split()
                if int(p[2]) == layer:
                    rows[int(p[1])] = [(int(q.split("@")[0]), float(q.split("@")[1])) for q in p[3:]]
    return rows


def ulps(x, y):
    """Distance in BF16 steps, across zero."""
    k = lambda v: (lambda b: np.where(b & 0x8000, 0x8000 - b, b))(fm.bf16_bits(v).astype(np.int64).reshape(v.shape))
    return np.abs(k(x) - k(y))


def spans(m):
    p, n = m["prefill"], m["total"]
    out = {}
    if p:
        out["prefill"] = slice(0, p)
    if p < n:
        out["ar"] = slice(p, n)
    return out


def rel(a, b):
    """Relative L2 per position."""
    a, b = a.reshape(len(a), -1).astype(np.float64), b.reshape(len(b), -1).astype(np.float64)
    return np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)


def compare(a, layers=None):
    m, tag = meta(a.name), a.edit or "nat"
    n, D = m["total"], synth.DIM
    seen, per = set(), {}
    for g, group in enumerate(GROUPS):
        for l in group:
            base = rec(a.name, f"{tag}.g{g}")
            if l in seen or not os.path.exists(f"{base}.h{l}") or (layers is not None and l not in layers):
                continue
            seen.add(l)
            at, oa = f4(f"{base}.a{l}", n, D), f4(rec(a.name, f"off.a{l}"), n, D)
            h, oh = f4(f"{base}.h{l}", n, 4 * D), f4(rec(a.name, f"off.h{l + 1}"), n, 4 * D)
            p, op = f4(f"{base}.p{l}", n, 4), f4(rec(a.name, f"off.p{l + 1}"), n, 4)
            sel = lines(f"{base}.s{l}")
            osel = lines(rec(a.name, f"off.s{l}"))
            rt, z = routes(base + ".log", l), np.load(rec(a.name, f"off.r{l}.npz"))
            same = np.array([[i for i, _ in rt[q]] == z["ids"][q].tolist() for q in range(n)])
            wd = np.array([max(abs(w - v) for (_, w), v in zip(rt[q], z["w"][q])) if same[q] else np.nan for q in range(n)])
            row = {}
            for k, s in spans(m).items():
                ua, uh = ulps(at[s], oa[s]), ulps(h[s], oh[s])
                row[k] = dict(positions=int(s.stop - s.start),
                              attn_changed=int((ua > 0).sum()), attn_values=int(ua.size), attn_max_rel=float(rel(at[s], oa[s]).max()),
                              hidden_changed=int((uh > 0).sum()), hidden_values=int(uh.size),
                              hidden_max_rel=float(rel(h[s], oh[s]).max()),
                              positions_exact=int((uh == 0).all(axis=1).sum()),
                              carry_max_abs=float(np.abs(p[s] - op[s]).max()),
                              selection_differs=int(np.sum([x != y for x, y in zip(sel[s], osel[s])])),
                              selected_max=max(len(x) for x in osel[s]),
                              routes_differ=int((~same[s]).sum()),
                              route_weight_max_abs=float(np.nanmax(wd[s])))
            per[l] = row
    res = dict(name=a.name, build=tag, commit=ws.COMMIT, meta=m, layers=per, total={})
    for k in spans(m):
        rows = [r[k] for r in per.values()]
        tot = {q: sum(r[q] for r in rows) for q in ("attn_changed", "attn_values", "hidden_changed", "hidden_values",
                                                    "positions", "positions_exact", "selection_differs", "routes_differ")}
        tot.update({q: max(r[q] for r in rows) for q in ("attn_max_rel", "hidden_max_rel", "carry_max_abs",
                                                         "route_weight_max_abs", "selected_max")})
        res["total"][k] = tot
    free = rec(a.name, f"{tag}.free.logits")
    if os.path.exists(free) and layers is None:
        res["free_run"] = logits_diff(f4(free, -1, 129280), f4(rec(a.name, "off.logits"), -1, 129280))
        res["free_run"]["routes_differ"] = free_routes(rec(a.name, f"{tag}.free.log"), a.name, m)
    return res


def free_routes(log, name, m):
    rows = {}
    with open(log) as f:
        for line in f:
            if line.startswith("route "):
                p = line.split()
                rows[int(p[1]), int(p[2])] = sorted(int(q.split("@")[0]) for q in p[3:])
    ids = [np.load(rec(name, f"off.r{l}.npz"))["ids"] for l in range(40)]
    return {k: f"{sum(rows[q, l] != ids[l][q].tolist() for q in range(s.start, s.stop) for l in range(40))}"
               f"/{40 * (s.stop - s.start)}" for k, s in spans(m).items()}


def logits_diff(x, y):
    lp = lambda v: v - np.logaddexp.reduce(v, axis=1, keepdims=True)
    p, q = lp(y.astype(np.float64)), lp(x.astype(np.float64))
    kl = (np.exp(p) * (p - q)).sum(1)
    return dict(outputs=len(x), max_abs=float(np.abs(x - y).max()), kl_mean=float(kl.mean()), kl_max=float(kl.max()),
                kl_each=[float(f"{k:.3g}") for k in kl], argmax_equal=int((x.argmax(1) == y.argmax(1)).sum()))


def noise(a):
    """The same official source with another summation order: free-running hidden states."""
    m = meta(a.name)
    n, D = m["total"], synth.DIM
    out = {}
    for k, s in spans(m).items():
        out[k] = {l: float(np.median(rel(f4(rec(a.other, f"off.h{l}"), n, 4 * D)[s], f4(rec(a.name, f"off.h{l}"), n, 4 * D)[s])))
                  for l in (1, 2, 5, 10, 20, 30, 40)}
    out["logits"] = logits_diff(f4(rec(a.other, "off.logits"), -1, 129280), f4(rec(a.name, "off.logits"), -1, 129280))
    return out


def show(r):
    for k, t in r["total"].items():
        print(f"{k:8s} attention changed {t['attn_changed']}/{t['attn_values']} (max rel {t['attn_max_rel']:.2e})  "
              f"hidden changed {t['hidden_changed']}/{t['hidden_values']} (max rel {t['hidden_max_rel']:.2e})  "
              f"exact positions {t['positions_exact']}/{t['positions']}  selections differ {t['selection_differs']} "
              f"(max selected {t['selected_max']})  routes differ {t['routes_differ']}  carry {t['carry_max_abs']:.1e}")
    if "free_run" in r:
        f = r["free_run"]
        print(f"free run: {f['outputs']} logit vectors, argmax equal {f['argmax_equal']}, KL mean {f['kl_mean']:.3g} "
              f"max {f['kl_max']:.3g}, max abs {f['max_abs']:.3g}, routes differ {f['routes_differ']}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("name")
    p.add_argument("other", nargs="?")
    p.add_argument("--prefill", type=int, default=0)
    p.add_argument("--total", type=int, default=24)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--mode", default="native")
    p.add_argument("--edit", default="")
    p.add_argument("--interpret", action="store_true", help="no fast kernels: interpret every official kernel")
    p.add_argument("--json")
    a = p.parse_args()
    if a.cmd in ("record", "all"):
        record(a)
    if a.cmd in ("native", "all"):
        native(a)
    r = None
    if a.cmd in ("compare", "all"):
        r = compare(a)
        show(r)
    if a.cmd == "noise":
        r = noise(a)
        print(json.dumps(r, indent=1))
    if r and a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
