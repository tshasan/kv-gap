"""Numpy implementations of the TauGap certificates.

Each docstring names the Lean theorem or definition it mirrors (namespaces
TauGap.*). Scores are q.k / tau; all exponentials are shifted for stability.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BlockSummary:
    """Summary of an unread block: every key lies within `radius` of `centroid`."""
    centroid: np.ndarray
    radius: float
    count: int
    value_mean: np.ndarray | None = None


def _qnorm(q):
    return float(np.linalg.norm(q))


def _masses(q, summaries, fetched_scores, fetched_mask, tau):
    """Return (log-shift m, Z, U_upper, U_center) with common shift m."""
    s = np.asarray(fetched_scores, float)
    if fetched_mask is not None:
        s = s[np.asarray(fetched_mask, bool)]
    s = s / tau
    qn = _qnorm(q)
    c = np.array([float(np.dot(q, b.centroid)) / tau for b in summaries])
    a = np.array([qn * b.radius / tau for b in summaries])
    n = np.array([b.count for b in summaries], float)
    cand = [s.max()] if s.size else []
    if c.size:
        cand.append((c + a).max())
    m = max(cand) if cand else 0.0
    Z = np.exp(s - m).sum()
    Uc = (n * np.exp(c - m)).sum()
    Uu = (n * np.exp(c + a - m)).sum()
    return m, Z, Uu, Uc


def sparse_certificate(q, summaries, fetched_scores, fetched_mask, tau):
    """TV bound U/(Z+U) for sparse attention over the fetched tokens.

    Z is the exact fetched mass, U the upper bound sum_j n_j exp((<q,c_j>+|q| rho_j)/tau)
    on the unread mass. Mirrors the ball certificate in TauGap.AdaptiveFetch /
    TauGap.MassStopOptimal (sparse error = unread fraction <= U/(Z+U)).
    """
    _, Z, U, _ = _masses(q, summaries, fetched_scores, fetched_mask, tau)
    return float(U / (Z + U)) if Z + U > 0 else 0.0


def impute(q, K_fetched, V_fetched, summaries, tau):
    """Attention output with each unread block imputed by count*exp(<q,c>/tau)
    mass carrying its value mean. Mirrors TauGap.Imputation (fetchedZ, imputedU,
    imputed output)."""
    K = np.asarray(K_fetched, float)
    V = np.asarray(V_fetched, float)
    s = K @ q / tau if len(K) else np.zeros(0)
    c = np.array([float(np.dot(q, b.centroid)) / tau for b in summaries])
    m = max(s.max() if s.size else -np.inf, c.max() if c.size else -np.inf)
    w = np.exp(s - m)
    num = w @ V if len(K) else 0.0
    den = w.sum()
    for ci, b in zip(c, summaries):
        if b.value_mean is None:
            raise ValueError("impute needs value_mean on every summary")
        u = b.count * np.exp(ci - m)
        num = num + u * np.asarray(b.value_mean, float)
        den += u
    return num / den


def imputation_certificate(q, summaries, fetched_scores, fetched_mask, tau):
    """Certified TV bound for the imputed attention weights,
    min((x-1)mu/(1+(x-1)mu), tanh(a/2)), a=|q| r/tau, x=e^a, mu=U/(Z+U) with
    U the imputed mass. Uniform-radius form; uses the max radius otherwise.
    Mirrors TauGap.ImputationExact.imputation_vs_sparse_uniform. Always
    <= (1-e^{-a}) times the sparse certificate's error (imputation_certErr_le_sparse)."""
    _, Z, _, Uc = _masses(q, summaries, fetched_scores, fetched_mask, tau)
    if Z + Uc <= 0 or not summaries:
        return 0.0
    r = max(b.radius for b in summaries)
    a = _qnorm(q) * r / tau
    mu = Uc / (Z + Uc)
    em1 = np.expm1(a)
    return float(min(em1 * mu / (1 + em1 * mu), np.tanh(a / 2)))


def window_root(k):
    """windowRoot k = 2/((k-1)+sqrt((k-1)(5k-9))), k>=2.
    Mirrors TauGap.PriceWindow.windowRoot."""
    if k < 2:
        raise ValueError("k >= 2")
    return 2.0 / ((k - 1) + np.sqrt((k - 1) * (5 * k - 9)))


def price_window(k, x):
    """True iff the price-of-certainty window is nonempty, i.e. x < windowRoot k
    (x = exp(-2|q|rho/tau)). Mirrors TauGap.PriceWindow.price_window_nonempty_iff
    (equivalently windowPoly k x < 0)."""
    return bool(x < window_root(k))


def certifiable(q, summaries, tau):
    """True iff 2|q| rho/tau > log(1/windowRoot k), k = number of blocks,
    rho = max radius. Mirrors TauGap.PriceWindow.price_window_nonempty_iff_log."""
    k = len(summaries)
    rho = max(b.radius for b in summaries)
    return bool(2 * _qnorm(q) * rho / tau > np.log(1 / window_root(k)))


def radius_threshold(k, x):
    """Any-output threshold r* = (1-x)(1+(k-2)x) / (2(1+(k-1)x)(2+(k-2)x)).
    Mirrors TauGap.AnyOutputPrice.radiusThresholdOf."""
    return (1 - x) * (1 + (k - 2) * x) / (2 * (1 + (k - 1) * x) * (2 + (k - 2) * x))
