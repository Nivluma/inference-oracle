"""A synthetic checkpoint in the real tensor layout, at width 64 instead of 5120.

Same names, dtypes, quantisation formats, layer roles, head counts, head widths,
expert count and index settings as the released config. Only these widths change:
  dim 5120->64, moe_inter_dim 2304->64, q_lora 1280->64, o_lora 1024->32,
  Engram buckets 16,000,000->500 per head. Weights are random. No model data is read.
"""
import json
import os
import struct
import types

import numpy as np

import formats as fm
import official

DIM, INTER, QL, OL, BUCKET = 64, 64, 64, 32, 500
KV_SRC, IDX_SRC = (2, 8, 14, 20), (2, 8, 14, 20, 24, 28, 32, 36)
F32 = np.float32


def config(max_len=2048):
    with open(os.path.join(official.REF, "inference/config.json")) as f:
        c = json.load(f)
    c.update(dim=DIM, moe_inter_dim=INTER, q_lora_rank=QL, o_lora_rank=OL, engram_vocab_size=BUCKET,
             vision_n_layers=0, n_mtp_layers=0, dspark_block_size=0, dspark_target_layer_ids=(),
             max_batch_size=1, max_seq_len=max_len, temperature=0.0)
    return c


def layout():
    _, _, E = official.load()
    c = types.SimpleNamespace(**config())
    lay = E.EngramLayout.from_args(c)
    return lay, [sum(p for g in layer for p in g) for layer in lay.primes]


def _pow2(a, top):
    return np.exp2(np.ceil(np.log2(np.maximum(a, 1e-20) / top)))


def fp8(w):
    r, c = w.shape
    b = np.abs(w).reshape(r // 32, 32, c // 32, 32).max(axis=(1, 3))
    s = _pow2(b, 448).astype(F32)
    return fm.fp8_encode(w / np.kron(s, np.ones((32, 32), F32))), fm.e8m0_encode(s)


def fp8_rows(w):  # Engram table: one scale per row and 32 columns
    s = _pow2(np.abs(w).reshape(len(w), -1, 32).max(-1), 448).astype(F32)
    return fm.fp8_encode(w / np.repeat(s, 32, 1)), fm.e8m0_encode(s)


def fp4(w):
    s = _pow2(np.abs(w).reshape(len(w), -1, 32).max(-1), 6).astype(F32)
    return fm.fp4_pack(fm.fp4_encode(w / np.repeat(s, 32, 1))), fm.e8m0_encode(s)


def build(seed=1214):
    """{name: (dtype string, array)} in the on-disk layout."""
    rng = np.random.default_rng(seed)
    out = {}
    n = lambda *s: rng.standard_normal(s, dtype=F32)

    def bf(name, a):
        out[name] = ("BF16", fm.bf16_bits(fm.bf16(a)).reshape(a.shape))

    def f32(name, a):
        out[name] = ("F32", np.asarray(a, dtype=F32))

    def q8(name, a, enc=fp8):
        w, s = enc(a)
        out[name + ".weight"], out[name + ".scale"] = ("F8_E4M3", w), ("F8_E8M0", s)

    bf("embed.weight", n(129280, DIM))
    bf("head.weight", n(129280, DIM) / 8)
    bf("norm.weight", 1 + .2 * n(DIM))
    _, rows = layout()
    for l in range(40):
        p = f"layers.{l}."
        a = p + "attn."
        bf(p + "attn_norm.weight", 1 + .3 * n(DIM))
        bf(p + "ffn_norm.weight", 1 + .3 * n(DIM))
        q8(a + "wq_a", n(QL, DIM) / DIM ** .5)
        bf(a + "q_norm.weight", 2 + .3 * n(QL))
        q8(a + "wq_b", n(64 * 512, QL) / QL ** .5)
        q8(a + "wkv", n(512, DIM) / DIM ** .5)
        bf(a + "kv_norm.weight", 1 + .3 * n(512))
        q8(a + "wo_a", n(8 * OL, 4096) / 32)
        q8(a + "wo_b", n(DIM, 8 * OL) / 8)
        f32(a + "attn_sink", n(64) * 2)
        if l in KV_SRC:
            c = a + "compressor."
            bf(c + "wkv.weight", n(512, DIM) / 8)
            bf(c + "norm.weight", 1 + .3 * n(512))
            if l < 20:
                bf(c + "wgate.weight", n(512, DIM) / 4)
            bf(a + "indexer.wk.weight", n(128, 512) / 16)
            bf(a + "indexer.k_norm.weight", 1 + .3 * n(128))
        if l in IDX_SRC:
            q8(a + "indexer.wq_b", n(32 * 128, QL) / 8)
            bf(a + "indexer.weights_proj.weight", n(32, DIM) / 8 + .05)
        for h in ("hc_attn", "hc_ffn"):
            f32(p + h + "_fn", n(24, 4 * DIM) / 16)
            f32(p + h + "_scale", np.array([.5, .5, 1.]))
            f32(p + h + "_base", np.concatenate([n(4) * .5 - 1, n(4) * .5 - .5, (1.5 * np.eye(4) + .3 * n(4, 4)).ravel()]))
        g = p + "ffn."
        bf(g + "gate.weight", n(384, DIM) / 6)
        f32(g + "gate.bias", n(384) * .1)
        # every fourth expert, and the shared expert of odd layers, reaches both SwiGLU clamps
        big = np.repeat(np.where(np.arange(384) % 4 == 0, 8, 1), 64)[:, None].astype(F32)
        for w in ("w1", "w2", "w3"):
            q8(g + "shared_experts." + w, n(64, 64) / 8 * (1 if l % 2 == 0 else 1 / 8 if w == "w2" else 8))
            ww, ss = fp4(n(384 * 64, 64) / 8 * (1 / big if w == "w2" else big))
            for e in range(384):
                q = f"{g}experts.{e}.{w}."
                out[q + "weight"] = ("I8", ww[e * 64:e * 64 + 64])
                out[q + "scale"] = ("F8_E8M0", ss[e * 64:e * 64 + 64])
        if l in (1, 14):
            e = p + "engram."
            q8(e + "embed", n(rows[0 if l == 1 else 1], 256) / 2, fp8_rows)
            q8(e + "wkv", n(5 * DIM, 6144) / 40)
            bf(e + "q_weight", 1 + .3 * n(4, DIM))
            bf(e + "k_weight", 1 + .3 * n(4, DIM))
    return out


def save(tensors, path):
    head, off = {}, 0
    for k, (d, a) in tensors.items():
        head[k] = {"dtype": d, "shape": list(a.shape), "data_offsets": [off, off + a.nbytes]}
        off += a.nbytes
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for _, a in tensors.values():
            f.write(np.ascontiguousarray(a).tobytes())


def write(out, tensors):
    """Files that the native reader opens: one shard, its index, config and Engram sidecars."""
    from test_engram import META, Tok
    _, _, E = official.load()
    os.makedirs(out, exist_ok=True)
    save(tensors, os.path.join(out, "model.safetensors"))
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in tensors}}, f)
    with open(os.path.join(official.REF, "config.json")) as f, open(os.path.join(out, "config.json"), "w") as g:
        g.write(f.read())
    lay, rows = layout()
    tok = Tok()
    token_map, size = E.build_compressed_token_map(tok)
    flat = [[p for g in layer for p in g] for layer in lay.primes]
    meta = dict(layers=[1, 14], ngram=4, heads=8, pad=2, primes=flat,
                offsets=[[int(v) for v in np.cumsum([0, *s[:-1]])] for s in flat],
                multipliers=E.compute_hash_multipliers((1, 14), 4, size).a.tolist())
    for name, obj in (("engram.json", meta), ("dsv41_token_map.json", token_map)):
        with open(os.path.join(out, name), "w") as f:
            json.dump(obj, f, separators=(",", ":"))


def official_model(tensors, max_len=2048):
    """The official Transformer with the same weights, loaded the way convert.py prepares them."""
    from test_engram import Tok
    M, K, E = official.load()
    import minitorch as t
    c = config(max_len)
    c["engram_num_embeddings"] = layout()[1]
    for k in ("compress_ratios", "kv_source_layers", "index_source_layers", "engram_layer_ids"):
        c[k] = tuple(c[k])
    t.set_default_dtype(t.bfloat16)  # generate.py does this; the GEMM output type depends on it
    model = M.Transformer(M.ModelArgs(**c), Tok())
    used = set()
    for name, p in model.named_parameters():
        d, a = tensors[name]
        used.add(name)
        if name.endswith("wo_a.weight"):  # convert.py: FP8 * scale -> BF16
            s = fm.e8m0_decode(tensors[name.replace("weight", "scale")][1])
            used.add(name.replace("weight", "scale"))
            a = fm.bf16(fm.fp8_decode(a) * np.kron(s, np.ones((32, 32), F32)))
        elif d == "BF16":
            a = fm.from_bf16_bits(a).reshape(a.shape)
        if p.a.shape != a.shape or (p.dtype.np is np.uint8) != (a.dtype == np.uint8):
            raise ValueError(f"{name}: {p.a.shape} {p.dtype} vs {a.shape} {a.dtype}")
        p.a[...] = a
        p.f64acc = d == "F32"
    if used != set(tensors):
        raise ValueError(f"unused tensors {sorted(set(tensors) - used)[:5]}")
    return M, t, model
