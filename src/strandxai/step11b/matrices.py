"""Matrix operations for the Olson 2014 pairwise-epistasis rank analysis.

The estimand throughout is WT-BACKGROUND pairwise epistasis: Olson measured only
single and double mutants, all on the wild-type background, so a pair's 20x20 table
averages over the paired substitution rather than over the other 53 sites. That is
NOT the order-2 component of a full 55-site ANOVA decomposition, and the two must not
be conflated.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "MonotoneG",
    "additive_fit",
    "double_center",
    "hard_impute",
    "pava",
    "rank_at",
    "ranks_at",
]


def additive_fit(M: np.ndarray, mask: np.ndarray, iters: int = 60) -> np.ndarray:
    """Least-squares additive (grand + row + col) fit on the observed cells.

    Returns the fitted additive surface over the whole table. Alternating projection
    is used rather than a direct solve so that arbitrary missingness patterns work.
    """
    M = np.asarray(M, float)
    mask = np.asarray(mask, bool)
    n = int(mask.sum())
    if n == 0:
        return np.zeros_like(M)
    g = float(M[mask].mean())
    r = np.zeros(M.shape[0])
    c = np.zeros(M.shape[1])
    rc = np.maximum(mask.sum(1), 1)
    cc = np.maximum(mask.sum(0), 1)
    for _ in range(iters):
        E = np.where(mask, M - g - r[:, None] - c[None, :], 0.0)
        r = r + E.sum(1) / rc
        E = np.where(mask, M - g - r[:, None] - c[None, :], 0.0)
        c = c + E.sum(0) / cc
        E = np.where(mask, M - g - r[:, None] - c[None, :], 0.0)
        g = g + E.sum() / n
    return g + r[:, None] + c[None, :]


def double_center(M: np.ndarray, mask: np.ndarray, iters: int = 60):
    """Double-centred interaction residual and its total energy.

    Missing cells are returned as exactly 0, which is their additive expectation.
    Returns ``(E, energy)`` where ``energy = sum(E**2)``.
    """
    M = np.asarray(M, float)
    mask = np.asarray(mask, bool)
    if not mask.any():
        return np.zeros_like(M), 0.0
    E = np.where(mask, M - additive_fit(M, mask, iters), 0.0)
    return E, float((E ** 2).sum())


def ranks_at(E: np.ndarray, levels=(0.90, 0.95, 0.99)):
    """Ranks needed to reach each energy level, total energy, and effective rank.

    Effective rank is the participation ratio of the squared singular values,
    ``(sum s^2)^2 / sum s^4``, a continuous companion to the hard thresholds.
    """
    sv = np.linalg.svd(np.asarray(E, float), compute_uv=False)
    e = sv ** 2
    tot = float(e.sum())
    if tot <= 0:
        return [float("nan")] * len(levels), 0.0, float("nan")
    cs = np.cumsum(e) / tot
    out = [int(np.searchsorted(cs, L) + 1) for L in levels]
    pr = float((e.sum() ** 2) / (e ** 2).sum())
    return out, tot, pr


def rank_at(E: np.ndarray, level: float = 0.90):
    """Rank needed to reach ``level`` of the interaction energy."""
    return ranks_at(E, (level,))[0][0]


def hard_impute(M: np.ndarray, mask: np.ndarray, rank: int, iters: int = 30) -> np.ndarray:
    """Low-rank matrix completion: additive surface plus a rank-``r`` interaction.

    EM-style hard-impute. Unobserved cells are filled with the current estimate and
    the additive + truncated-SVD fit is repeated.
    """
    M = np.asarray(M, float)
    mask = np.asarray(mask, bool)
    full = np.ones_like(mask, bool)
    Z = additive_fit(M, mask)
    for _ in range(iters):
        X = np.where(mask, M, Z)
        A = additive_fit(X, full)
        E = X - A
        U, s, Vt = np.linalg.svd(E, full_matrices=False)
        s2 = s.copy()
        s2[rank:] = 0.0
        Z = A + (U * s2) @ Vt
    return Z


def pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted pool-adjacent-violators: the best non-decreasing fit to ``y``."""
    y = np.asarray(y, float).copy()
    w = np.asarray(w, float).copy()
    vals: list[float] = []
    wts: list[float] = []
    cnt: list[int] = []
    for i in range(len(y)):
        v, ww, n = y[i], w[i], 1
        while vals and vals[-1] > v:
            pv, pw, pn = vals.pop(), wts.pop(), cnt.pop()
            v = (v * ww + pv * pw) / (ww + pw)
            ww = ww + pw
            n = n + pn
        vals.append(v)
        wts.append(ww)
        cnt.append(n)
    out = np.empty(len(y))
    p = 0
    for v, n in zip(vals, cnt):
        out[p:p + n] = v
        p += n
    return out


class MonotoneG:
    """Monotone, piecewise-linear link fitted on quantile bins of the latent trait."""

    def __init__(self, nbins: int = 200):
        self.nbins = nbins
        self.x: np.ndarray | None = None
        self.y: np.ndarray | None = None

    def fit(self, phi: np.ndarray, y: np.ndarray) -> "MonotoneG":
        phi = np.asarray(phi, float)
        y = np.asarray(y, float)
        edges = np.unique(np.quantile(phi, np.linspace(0, 1, self.nbins + 1)))
        if len(edges) < 3:
            edges = np.linspace(phi.min(), phi.max() + 1e-9, 3)
        b = np.clip(np.searchsorted(edges, phi, side="right") - 1, 0, len(edges) - 2)
        nb = len(edges) - 1
        cnt = np.bincount(b, minlength=nb).astype(float)
        sy = np.bincount(b, weights=y, minlength=nb)
        sx = np.bincount(b, weights=phi, minlength=nb)
        keep = cnt > 0
        self.x = sx[keep] / cnt[keep]
        self.y = pava(sy[keep] / cnt[keep], cnt[keep])
        return self

    def __call__(self, phi: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(phi, float), self.x, self.y)

    def slope(self, phi: np.ndarray) -> np.ndarray:
        phi = np.asarray(phi, float)
        k = np.clip(np.searchsorted(self.x, phi) - 1, 0, len(self.x) - 2)
        dx = self.x[k + 1] - self.x[k]
        dy = self.y[k + 1] - self.y[k]
        return np.where(dx > 0, dy / np.maximum(dx, 1e-12), 0.0)
