"""Structural-break tests: sup-Wald (Quandt-Andrews) with an unknown break date, and a Chow test at a known date.

p-values come from the asymptotic distribution of sup over pi in [trim, 1-trim] of
||B(pi) - pi B(1)||^2 / (pi (1 - pi)) for a q-dimensional Brownian motion (Andrews 1993),
simulated once per (q, trim) and cached. Stata's `estat sbsingle` uses the same statistic with
Hansen (1997) approximate p-values, so p-values agree to about two decimals.
"""
import numpy as np
from scipy import stats

_CACHE = {}


def _null_dist(q, trim, reps=4000, steps=1000, seed=12345):
    key = (q, round(trim, 3))
    if key not in _CACHE:
        r = np.random.default_rng(seed)
        pis = np.arange(1, steps + 1) / steps
        den = pis * (1 - pis); den[-1] = 1.0  # last point lies outside the trimmed range
        lo, hi = int(np.ceil(trim * steps)), int(np.floor((1 - trim) * steps))
        out = np.empty(reps)
        for b in range(0, reps, 500):
            m = min(500, reps - b)
            W = np.cumsum(r.normal(size=(m, steps, q)) / np.sqrt(steps), axis=1)
            BB = W - pis[None, :, None] * W[:, -1:, :]
            stat = (BB ** 2).sum(axis=2) / den[None, :]
            out[b:b + m] = stat[:, lo - 1:hi].max(axis=1)
        _CACHE[key] = np.sort(out)
    return _CACHE[key]


def supwald_pvalue(stat, q, trim=0.15):
    d = _null_dist(q, trim)
    return float(max(1 - np.searchsorted(d, stat) / len(d), 0.5 / len(d)))


def _wald(y, X, k_idx, robust):
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    n, K = X.shape
    if robust:
        meat = (X * e[:, None]).T @ (X * e[:, None])
        V = XtX_inv @ meat @ XtX_inv * n / (n - K)
    else:
        V = XtX_inv * (e @ e) / (n - K)
    bk = b[k_idx]
    Vk = V[np.ix_(k_idx, k_idx)]
    return float(bk @ np.linalg.pinv(Vk) @ bk), b


def sup_wald(y, X, labels=None, names=None, trim=0.15, robust=True, max_candidates=600):
    """y (n,), X (n,k) ordered in time. Tests a break in all k coefficients at an unknown date."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    n, k = X.shape
    lo, hi = int(np.ceil(trim * n)), int(np.floor((1 - trim) * n))
    cands = np.arange(lo, hi + 1)
    if len(cands) > max_candidates:
        cands = np.unique(np.linspace(lo, hi, max_candidates).astype(int))
    best = (-np.inf, None, None)
    path = []
    for c in cands:
        D = (np.arange(n) >= c).astype(float)[:, None]
        Z = np.hstack([X, X * D])
        w, b = _wald(y, Z, list(range(k, 2 * k)), robust)
        path.append(w)
        if w > best[0]:
            best = (w, c, b)
    w, c, b = best
    p = supwald_pvalue(w, k, trim)
    lab = (lambda i: labels[i]) if labels is not None else (lambda i: int(i))
    names = names or [f"x{i}" for i in range(k)]
    pre = b[:k]; post = b[:k] + b[k:]
    return {"test": "sup-Wald (Quandt-Andrews), break in all coefficients at unknown date",
            "robust": bool(robust), "trim": trim, "sup_wald": w, "df": k, "p": p,
            "break_obs": int(c), "break_at": lab(c), "n": n,
            "coef_pre": dict(zip(names, map(float, pre))), "coef_post": dict(zip(names, map(float, post))),
            "note": "break_at is the first observation of the new regime; p from simulated Andrews (1993) null"}


def chow(y, X, c, names=None, robust=False):
    y = np.asarray(y, float); X = np.asarray(X, float)
    n, k = X.shape
    D = (np.arange(n) >= c).astype(float)[:, None]
    w, b = _wald(y, np.hstack([X, X * D]), list(range(k, 2 * k)), robust)
    F = w / k
    return {"test": "Chow (known break)", "F": F, "df": [k, n - 2 * k], "p": float(stats.f.sf(F, k, n - 2 * k)),
            "chi2": w, "break_obs": int(c)}
