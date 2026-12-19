"""Token-by-token attention beyond 16,384 positions, where the two-level candidate filter drops blocks.

The official Attention/Indexer/select_candidate_blocks run on caches filled with random but validly
quantised entries; the C++ gets the same bytes. Usage: deep.py [--edit NAME] [--json FILE]
"""
import argparse
import json
import os
import subprocess

import numpy as np

import edits
import oracle
import synth
import warpgrid_src as ws

STARTS = ((16380, 14), (20000, 4), (32700, 2))  # 16,384 = 2048 blocks x 8
LAYERS = (20, 21, 24, 25)


def prepare(M, K, t, model, pos, steps, d):
    rng = np.random.default_rng(pos)
    b = lambda *s: t._wrap(rng.standard_normal(s).astype(np.float32), t.bfloat16)
    e8 = t.float8_e8m0fnu
    keys = K.fp4_act_quant(b(1, pos, 128), 32, True, e8)
    comp = K.fp4_act_quant(b(1, pos, 512), 16, True, t.float8_e4m3fn)
    keys.a.tofile(d + "keys"), comp.a.tofile(d + "comp")
    at = {l: model.layers[l].attn for l in LAYERS}
    at[20].indexer.k_cache.a[0, :pos] = keys.a[0]
    at[20].compress_kv_cache.a[0, :pos] = comp.a[0]
    xs = {}
    for l in LAYERS:
        w = K.act_quant(b(1, 128, 512), 32, "ue8m0", e8, True)
        at[l].window_kv_cache.a[0] = w.a[0]
        w.a.tofile(d + f"win{l}")
        xs[l] = b(steps, synth.DIM)
        xs[l].a.tofile(d + f"x{l}")
    return at, xs


def official(M, t, at, xs, pos, steps):
    out, dropped = {l: ([], []) for l in LAYERS}, []
    real = M.select_candidate_blocks

    def spy(*a):
        r = real(*a)
        m = r.a[0, 0]
        dropped.append(sorted({int(j) // 8 for j in np.flatnonzero(~m)}))
        return r
    M.select_candidate_blocks = spy
    try:
        for s in range(steps):
            for l in LAYERS:
                y = at[l](t.Tensor(xs[l].a[None, s:s + 1].copy(), t.bfloat16), pos + s)
                sel = M.shared_attn.topk_idxs.a[0, 0]
                out[l][0].append(y.a[0, 0].copy())
                out[l][1].append((sel[sel >= 0] - 128).tolist())
    finally:
        M.select_candidate_blocks = real
    return {l: np.array(v[0]) for l, v in out.items()}, {l: v[1] for l, v in out.items()}, dropped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--edit", default="")
    p.add_argument("--json")
    a = p.parse_args()
    M, t, model = synth.official_model(oracle.tensors(), max_len=33000)
    import fastkernels
    import sys
    K = sys.modules["kernel"]
    fastkernels.enable(K)
    change = [] if not a.edit else edits.EDITS[a.edit]
    if a.edit.startswith("bug_"):
        change = edits.EDITS["fix_all"] + change
    src = ws.narrow(edits=change, tag="-" + a.edit if a.edit else "")
    exe = ws.compile_cpp(os.path.join(ws.HERE, "deep.cpp"), "deep", ("-O3", "-ffp-contract=off"), src=src)
    res = {}
    for pos, steps in STARTS:
        d = oracle.rec(f"deep{pos}", "")
        at, xs = prepare(M, K, t, model, pos, steps, d)
        y, sel, drop = official(M, t, at, xs, pos, steps)
        r = subprocess.run([exe, oracle.SYN, d, str(pos), str(steps)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr)
        row = {"positions": [pos, pos + steps - 1], "layers": {}}
        for l in LAYERS:
            n = np.fromfile(d + f"nat.a{l}", dtype="<f4").reshape(steps, -1)
            ns = [list(map(int, s.split())) for s in open(d + f"nat.s{l}")]
            row["layers"][l] = dict(output_changed=int((oracle.ulps(n, y[l]) > 0).sum()), values=int(n.size),
                                    selections_differ=sum(x != z for x, z in zip(ns, sel[l])), selected=len(sel[l][0]))
        nd = [list(map(int, s.split())) for s in open(d + "nat.c20")]
        row["blocks"] = dict(total=[-(-(pos + 1) // 8), -(-(pos + steps) // 8)], dropped=[len(x) for x in drop],
                             differ=sum(x != z for x, z in zip(nd, drop)))
        # The opposite tie order on the official side: how much of the choice is decided by ties alone?
        at, xs = prepare(M, K, t, model, pos, steps, d)
        t.TIES["order"] = "high"
        _, sel2, drop2 = official(M, t, at, xs, pos, steps)
        t.TIES["order"] = "low"
        row["tie_order"] = dict(selections_changed={l: sum(x != z for x, z in zip(sel[l], sel2[l])) for l in LAYERS},
                                entries_changed_max=max(len(set(x) - set(z)) for l in LAYERS for x, z in zip(sel[l], sel2[l])),
                                blocks_changed=sum(x != z for x, z in zip(drop, drop2)), steps=steps)
        res[pos] = row
        print(pos, json.dumps(row), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(build=a.edit or "nat", commit=ws.COMMIT, runs=res), f, indent=1)


if __name__ == "__main__":
    main()
