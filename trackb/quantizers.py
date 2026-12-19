"""Lower-rate encodings of native MXFP4 experts that decode back to legal E2M1 nibbles.

Every method keeps the native E8M0 scale byte and sign bits and only changes 3-bit magnitudes, so the
existing Metal kernel would run unchanged after unpacking. A block is 32 weights of one row.

  method          bytes per block (with scale)    what it adds
  palette b=2|3   10 | 14    Phase 1 encoder (repack.hpp): 4 fixed tables, plain squared error
  weighted        10 | 14    same tables, errors weighted by the input second moment E[x_j^2]
  learned         10 | 14    4 tables per matrix chosen from all magnitude subsets, weighted
  feedback        10 | 14    learned tables plus GPTQ-style error feedback with the full input covariance
  outlier k       10 + k     2-bit base and k exact magnitudes (5-bit column + 3-bit magnitude = 1 byte each)
  residual        14 = 10+4  nested tables: a 2-bit base that is usable alone and a separate 1-bit refinement

Inputs: codes uint8 [rows, cols] (bit 3 = sign), scale float32 [rows, cols/32], h = E[x x^T] or its diagonal.
"""
from itertools import combinations

import numpy as np

LEVEL = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
PHASE1 = {2: ((1, 4), (2, 5), (2, 6), (3, 7)), 3: ((0, 2, 4, 6), (1, 3, 5, 7), (1, 3, 4, 6), (0, 3, 5, 7))}


def decode(codes, scale):
    s = np.where(codes & 8, -1.0, 1.0)
    return s * LEVEL[codes & 7] * np.repeat(scale, 32, axis=1)


def nearest(tables):
    """[table, magnitude] -> magnitude code after encoding. Ties keep the first entry, like repack.hpp."""
    out = np.zeros((len(tables), 8), dtype=np.uint8)
    for q, t in enumerate(tables):
        d = np.abs(LEVEL[:, None] - LEVEL[list(t)][None])
        out[q] = np.array(t)[d.argmin(1)]
    return out


def block_loss(codes, tables, weight):
    """Weighted squared error [rows, blocks, tables]; weight [rows|1, cols] already includes scale^2."""
    m = codes & 7
    near = nearest(tables)
    r, c = codes.shape
    w = np.broadcast_to(weight, (r, c)).reshape(r, c // 32, 32)
    err = (LEVEL[near] - LEVEL[None]) ** 2  # [table, mag]
    return np.stack([(err[q][m].reshape(r, c // 32, 32) * w).sum(-1) for q in range(len(tables))], -1)


def apply(codes, tables, choice):
    near = nearest(tables)
    q = np.repeat(choice, 32, axis=1)
    return (codes & 8) | near[q, codes & 7]


def palette(codes, scale, bits, h=None, tables=None):
    """h None: the Phase 1 encoder. h given: diagonal input weighting."""
    tables = tables or PHASE1[bits]
    w = np.ones((1, codes.shape[1])) if h is None else diag(h)[None] * np.repeat(scale, 32, axis=1) ** 2
    loss = block_loss(codes, tables, w)
    return apply(codes, tables, loss.argmin(-1))


def diag(h):
    return h if h.ndim == 1 else np.diag(h)


def learn(codes, scale, bits, h, sample=4096, seed=0):
    """Four tables that minimise the summed best-of-four loss: greedy choice, then swaps until no gain."""
    subsets = list(combinations(range(8), 2 ** (bits - 1)))
    w = diag(h)[None] * np.repeat(scale, 32, axis=1) ** 2
    loss = block_loss(codes, subsets, w).reshape(-1, len(subsets))
    if len(loss) > sample:
        loss = loss[np.random.default_rng(seed).choice(len(loss), sample, replace=False)]
    best, chosen = np.full(len(loss), np.inf), []
    for _ in range(4):
        j = int(np.minimum(loss, best[:, None]).sum(0).argmin())
        chosen.append(j)
        best = np.minimum(best, loss[:, j])
    improved = True
    while improved:
        improved = False
        for i in range(4):
            rest = loss[:, [c for k, c in enumerate(chosen) if k != i]].min(1)
            cand = np.minimum(loss, rest[:, None]).sum(0)
            j = int(cand.argmin())
            if cand[j] < cand[chosen[i]] * (1 - 1e-12):
                chosen[i], improved = j, True
    return tuple(subsets[j] for j in chosen)


def feedback(codes, scale, bits, h, tables, damp=.01):
    """Error feedback (GPTQ) over the columns. h must be the full [cols, cols] second moment."""
    n = codes.shape[1]
    H = h + np.eye(n) * damp * np.mean(np.diag(h))
    U = np.linalg.cholesky(np.linalg.inv(H)).T  # upper factor of the inverse
    W = decode(codes, scale).astype(np.float64)
    out = np.zeros_like(codes)
    levels = [LEVEL[list(t)] for t in tables]
    dw = np.diag(U) ** -2
    for b in range(0, n, 32):
        s = scale[:, b // 32].astype(np.float64)[:, None]
        z = W[:, b:b + 32] / s
        # pick the table on the already compensated block, then quantise column by column
        loss = np.stack([(np.abs(np.abs(z)[..., None] - t).min(-1) ** 2 * dw[b:b + 32]).sum(1) for t in levels], 1)
        q = loss.argmin(1)
        tab = np.array(tables)[q]
        E = np.zeros((len(W), 32))
        for j in range(32):
            c = b + j
            v = W[:, c] / s[:, 0]
            neg = v < 0  # the sign is free: it has its own bit in the 2- and 3-bit codes
            k = np.abs(np.abs(v)[:, None] - LEVEL[tab]).argmin(1)
            m = np.take_along_axis(tab, k[:, None], 1)[:, 0]
            out[:, c] = m | (neg * 8)
            e = (W[:, c] - np.where(neg, -1, 1) * LEVEL[m] * s[:, 0]) / U[c, c]
            E[:, j] = e
            W[:, c + 1:b + 32] -= e[:, None] * U[c, c + 1:b + 32][None]
        W[:, b + 32:] -= E @ U[b:b + 32, b + 32:]
    return out


def outlier(codes, scale, k, h, tables):
    """2-bit base plus k exact magnitudes per block. The table is chosen knowing that k errors vanish."""
    r, c = codes.shape
    w = (np.broadcast_to(diag(h)[None], (r, c)) * np.repeat(scale, 32, axis=1) ** 2).reshape(r, c // 32, 32)
    near, m = nearest(tables), (codes & 7).reshape(r, c // 32, 32)
    best = None
    for q in range(len(tables)):
        e = (LEVEL[near[q]] - LEVEL)[m] ** 2 * w
        top = np.argpartition(-e, k - 1, axis=-1)[..., :k]
        loss = e.sum(-1) - np.take_along_axis(e, top, -1).sum(-1)
        enc = near[q][m]
        np.put_along_axis(enc, top, np.take_along_axis(m, top, -1), -1)
        if best is None:
            best, out = loss, enc
        else:
            take = loss < best
            best, out = np.where(take, loss, best), np.where(take[..., None], enc, out)
    return (codes & 8) | out.reshape(r, c).astype(np.uint8)


def nested(tables3):
    """Split a 4-entry table into two pairs; the base stores one representative per pair."""
    return [((t[0], t[1]), (t[2], t[3])) for t in tables3]


def residual(codes, scale, h, tables3):
    """Returns (base only, base + refinement). Both decode from the same bits: 10 bytes, then 4 more.
    The representative of a pair is a fixed function of the table, chosen by weighted loss over the matrix."""
    w = diag(h)[None] * np.repeat(scale, 32, axis=1) ** 2
    full_loss = block_loss(codes, tables3, w)
    choice = full_loss.argmin(-1)
    full = apply(codes, tables3, choice)
    q = np.repeat(choice, 32, axis=1)
    base = np.zeros_like(codes)
    ww = np.broadcast_to(w, codes.shape)
    for i, (lo, hi) in enumerate(nested(tables3)):
        for pair in (lo, hi):
            sel = (q == i) & np.isin(full & 7, pair)
            mag, wt = codes[sel] & 7, ww[sel]
            cost = [(wt * (LEVEL[mag] - LEVEL[v]) ** 2).sum() for v in range(8)]
            base[sel] = int(np.argmin(cost))
    return (codes & 8) | base, full


def entropy(codes):
    """Bits per weight of an ideal order-0 coder: the lossless option."""
    p = np.bincount((codes & 15).ravel(), minlength=16) / codes.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())
