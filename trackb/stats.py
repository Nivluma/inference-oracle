"""Small exact and resampling statistics (numpy only)."""
import math

import numpy as np


def margin(nll):
    """Log-odds of the scored token, log(p / (1 - p)), from its negative log-likelihood."""
    nll = np.asarray(nll, dtype=np.float64)
    return -nll - np.log(-np.expm1(-nll))


def sign_test(x):
    """Two-sided exact sign test against a median of zero."""
    x = np.asarray(x)[np.asarray(x) != 0]
    n, k = len(x), int((x < 0).sum())
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def signed_rank(x):
    """Two-sided exact Wilcoxon signed-rank test (no ties in |x|, n <= 60)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[x != 0]
    n = len(x)
    r = np.argsort(np.argsort(np.abs(x))) + 1
    w = int(r[x > 0].sum())
    total = n * (n + 1) // 2
    ways = np.zeros(total + 1)
    ways[0] = 1
    for i in range(1, n + 1):
        ways[i:] = ways[i:] + ways[:-i]
    p = ways / ways.sum()
    return float(min(1.0, 2 * min(p[:w + 1].sum(), p[w:].sum())))


def cluster_bootstrap(groups, stat=np.mean, n=20000, seed=0, level=.95):
    """Percentile interval from resampling whole prompts, the only independent units."""
    rng = np.random.default_rng(seed)
    groups = [np.asarray(g, dtype=np.float64) for g in groups]
    pick = rng.integers(0, len(groups), (n, len(groups)))
    vals = np.array([stat(np.concatenate([groups[i] for i in row])) for row in pick])
    a = (1 - level) / 2
    return [float(v) for v in np.quantile(vals, [a, 1 - a])]


def z(p):
    """Standard normal quantile by bisection on erf."""
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if .5 * (1 + math.erf(mid / 2 ** .5)) < p else (lo, mid)
    return (lo + hi) / 2


def tokens_needed(sd, delta, alpha=.05, power=.9, design=1.0):
    """Paired one-sided non-inferiority sample size, inflated by the design effect of clustering."""
    return math.ceil(design * ((z(1 - alpha) + z(power)) * sd / delta) ** 2)
