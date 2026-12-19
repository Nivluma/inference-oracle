"""Real-width (5120) check of the three places that reduce over the hidden width: RMSNorm, the HC mixes and the
Engram gate. The 40-layer model is only 64 wide, where dim**-0.5 is exactly 1/8, so it cannot see these.

The C++ side is the text of Model::engram's fusion loop and Model::mixes cut from the pinned model.hpp, with
weights passed in. The official side is the executed Engram.forward, RMSNorm.forward and Block.hc_mixes.
Inputs are random (normal, and heavy-tailed with a few 100x coordinates). Usage: width.py [--n 64] [--json FILE]
"""
import argparse
import json
import os
import subprocess

import numpy as np

import edits
import official
import warpgrid_src as ws

D, H = 5120, 4
CPP = r'''
#include "numerics.hpp"
#include <fstream>
#include <iostream>
using namespace ds1214;
static Vec take(std::ifstream &f,size_t n){ Vec v(n); f.read((char*)v.data(),n*4); if(!f)throw std::runtime_error("short"); return v; }
static Vec qw,kw,fn,sc,ba;
static Vec values(const string &n){ return n=="q_weight"?qw:n=="k_weight"?kw:n=="_scale"?sc:ba; }
// reference_gemv for F32 matrices: float products, double accumulator
static Vec linear(const string &,const Vec &x,bool,int,bool){
    Vec o(fn.size()/x.size());
    for(size_t r=0;r<o.size();r++){ double s=0; for(size_t i=0;i<x.size();i++) s+=x[i]*fn[r*x.size()+i]; o[r]=float(s); }
    return o;
}
static void fuse(Vec &h,const Vec &kv){
    const string p;
@ENGRAM@
}
@MIXES@
int main(int,char **v){
    std::ifstream f(v[1],std::ios::binary);
    std::ofstream o(v[2],std::ios::binary);
    auto put=[&](const Vec &x){ o.write((const char*)x.data(),x.size()*4); };
    const int n=std::stoi(v[3]);
    qw=take(f,H*D); kw=take(f,H*D); fn=take(f,24*H*D); sc=take(f,3); ba=take(f,24); Vec nw=take(f,D);
    for(int i=0;i<n;i++){
        Vec h=take(f,H*D),kv=take(f,(H+1)*D),x(h.begin(),h.begin()+D);
        put(norm(x,nw));
        Mix m=mixes("",h); put(m.pre); put(m.post); put(m.comb);
        fuse(h,kv); put(h);
    }
}
'''


def source(edit=False):
    with open(os.path.join(ws.export(), "models/deepseek1214/model.hpp")) as f:
        t = f.read()
    a = t.index("        auto q=values(p+\"q_weight\"),k=values(p+\"k_weight\");")
    b = t.index("    }\n    Mix mixes(const string &p,const Vec &h) {", a)
    c = t.index("    Vec expert(", b)
    fuse = t[a:b]
    if edit:
        old = "score/=std::sqrt(float(D));"
        assert fuse.count(old) == 1
        fuse = fuse.replace(old, f"score*={float(np.float32(D ** -0.5))!r}f;")
    text = CPP.replace("@ENGRAM@", fuse).replace("@MIXES@", "static " + t[b + 6:c].strip())
    d = os.path.join(ws.BUILD, "width%d" % edit)
    os.makedirs(d, exist_ok=True)
    if edit:  # found before the pinned header, because the include is quoted
        with open(os.path.join(ws.export(), "models/deepseek1214/numerics.hpp")) as f:
            num = f.read()
        for _, old, new in edits.SINK:
            assert num.count(old) == 1
            num = num.replace(old, new)
        with open(os.path.join(d, "numerics.hpp"), "w") as f:
            f.write(num)
    path = os.path.join(d, "width.cpp")
    with open(path, "w") as f:
        f.write(text)
    return ws.compile_cpp(path, "width", ("-O3", "-ffp-contract=off"))


def data(n, kind, seed=5):
    import formats as fm
    r = np.random.default_rng(seed)
    g = lambda *s: r.standard_normal(s).astype(np.float32)
    bf = lambda a: fm.bf16(a)
    w = dict(q=bf(1 + .2 * g(H, D)), k=bf(1 + .2 * g(H, D)), fn=g(24, H * D) * np.float32(.02), sc=g(3), ba=g(24), nw=bf(1 + .2 * g(D)))
    h, kv = g(n, H, D) * np.exp2(r.integers(-3, 6, (n, 1, 1))).astype(np.float32), g(n, H + 1, D)
    if kind == "outliers":
        h[:, :, r.choice(D, 4, False)] *= 100
    for a in range(H):  # aligned keys, so that the gate covers its whole range
        kv[:, a] += h[:, a] / np.abs(h[:, a]).max() * r.normal(0, 8, (n, 1)).astype(np.float32)
    return w, bf(h), bf(kv)


def run_official(w, h, kv, mode):
    M, K, E = official.load()
    import minitorch as t
    t.set_reduction(mode)
    b = lambda a: t._wrap(a.copy(), t.bfloat16)
    f = lambda a: t._wrap(a.copy(), t.float32)
    from types import SimpleNamespace as NS
    try:
        norm = NS(weight=b(w["nw"]), eps=1e-20)
        a = M.RMSNorm.forward(norm, b(h[None, :, 0])).a[0]
        fn = f(w["fn"])
        fn.f64acc = True
        block = NS(norm_eps=1e-20, hc_mult=H, hc_sinkhorn_iters=20, hc_eps=1e-6)
        mix = M.Block.hc_mixes(block, b(h[None]), fn, f(w["sc"]), f(w["ba"]))
        mix = np.concatenate([np.asarray(m.a[0]).reshape(len(h), -1) for m in mix], 1)
        eng = NS(wkv=lambda x: b(kv.reshape(1, len(h), -1)), embed=lambda i: NS(flatten=lambda d: None), hc_mult=H, dim=D,
                 q_weight=b(w["q"]), k_weight=b(w["k"]), eps=1e-20, clamp_value=1e-6)
        out = M.Engram.forward(eng, b(h[None]), None).a[0]
    finally:
        t.set_reduction("native")
    return a, mix, out


def run_native(w, h, kv, edit=False):
    p = os.path.join(ws.BUILD, "width.")
    with open(p + "in", "wb") as f:
        for k in ("q", "k", "fn", "sc", "ba", "nw"):
            w[k].astype("<f4").tofile(f)
        for i in range(len(h)):
            h[i].tofile(f), kv[i].tofile(f)
    subprocess.run([source(edit), p + "in", p + "out", str(len(h))], check=True)
    o = np.fromfile(p + "out", "<f4").reshape(len(h), -1)
    return o[:, :D], o[:, D:D + 24], o[:, D + 24:].reshape(len(h), H, D)


def diff(x, y):
    return dict(norm_changed=int((x[0] != y[0]).sum()), norm_values=int(x[0].size),
                mix_max_rel=float((np.abs(x[1] - y[1]) / np.abs(y[1])).max()),
                engram_changed=int((x[2] != y[2]).sum()), engram_values=int(x[2].size))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--json")
    a = p.parse_args()
    out = {}
    for kind in ("normal", "outliers"):
        args = data(a.n, kind)
        ref = {m: run_official(*args, m) for m in ("native", "serial", "tree", "f64")}
        nat = run_native(*args)
        row = {"native vs official": diff(nat, ref["native"]),
               "native with Sinkhorn and Engram edits vs official": diff(run_native(*args, True), ref["native"])}
        row.update({f"official {m} order vs official": diff(ref[m], ref["native"]) for m in ("serial", "tree", "f64")})
        out[kind] = row
        for k, v in row.items():
            print(f"{kind:9s} {k:50s} {json.dumps(v)}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
