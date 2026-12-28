#!/usr/bin/env python3
"""P-STOP: adaptive KV fetch stopping on collected attention dumps.

This is the attention analogue of ``ivf_tune/benchmarks/stopping.py``.  A
query reads an always-fetched set (sink tokens and the recent window) plus a
prefix of cold-key groups; the groups are routed by one of several score
functions and a stopping rule decides when the prefix is long enough.  The
primary metric is relative output error

    ||o_p - o_true||_2 / max(||o_true||_2, 1e-8),

with the exact missed attention mass (equal to the total-variation error)
reported alongside it.

Input is a directory of ``.npz`` files written by ``collect_attention.py``
(or a RoPE-aware collector with the same layout).  The collector stores the
raw query projection; GPT-2 attention is ``softmax(q @ K^T / sqrt(d))``.
The loader detects whether the saved queries already carry the
``1/sqrt(d)`` factor by checking the saved attention rows, asserts agreement
to ``1e-3`` and uses the matching convention everywhere.

The module is dependency-free apart from numpy so the unit checks in
``checks/check_stop_attention.py`` run without torch or a model checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import multiprocessing
import os
import pathlib
import resource
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Numeric helpers


def _as_float_array(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def softmax(logits: Any, axis: int = -1) -> np.ndarray:
    """Stable softmax; all ``-inf`` rows become zeros rather than NaN."""
    x = _as_float_array(logits)
    m = np.max(x, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        e = np.exp(x - m_safe)
        total = e.sum(axis=axis, keepdims=True)
        out = e / np.maximum(total, 1e-300)
    return out


def logsumexp(x: Any, axis: int | None = None, keepdims: bool = False) -> Any:
    """Stable log-sum-exp, returning ``-inf`` for an all ``-inf`` slice."""
    a = _as_float_array(x)
    if a.size == 0:
        if axis is None:
            return -np.inf
        shape = list(a.shape)
        if axis < 0:
            axis += len(shape)
        shape.pop(axis)
        out = np.full(shape, -np.inf, dtype=np.float64)
        if keepdims:
            out = np.expand_dims(out, axis)
        return out
    m = np.max(a, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        s = np.exp(a - m_safe).sum(axis=axis, keepdims=True)
        out = np.log(np.maximum(s, 1e-300)) + m_safe
    out = np.where(np.isfinite(m), out, -np.inf)
    if not keepdims:
        if axis is None:
            out = float(np.asarray(out).reshape(-1)[0])
        else:
            out = np.squeeze(out, axis=axis)
    return out


def sigmoid(x: Any) -> Any:
    """Stable logistic function for scalars and arrays."""
    a = _as_float_array(x)
    out = np.empty_like(a)
    pos = a >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    e = np.exp(a[~pos])
    out[~pos] = e / (1.0 + e)
    if np.ndim(x) == 0:
        return float(out.reshape(-1)[0])
    return out


def _safe_div(a: Any, b: Any, floor: float = 1e-8) -> Any:
    return np.asarray(a, dtype=np.float64) / np.maximum(np.asarray(b, dtype=np.float64), floor)


def _exp_clipped(x: Any, lo: float = -745.0, hi: float = 700.0) -> np.ndarray:
    return np.exp(np.clip(_as_float_array(x), lo, hi))


# ---------------------------------------------------------------------------
# Grouping


def parse_group_modes(spec: str) -> list[str]:
    modes: list[str] = []
    for raw in str(spec).split(","):
        item = raw.strip()
        if not item:
            continue
        is_block = item.startswith("block") and item[5:].isdigit() and int(item[5:]) > 0
        is_kmeans = item.startswith("kmeans") and item[6:].isdigit() and int(item[6:]) > 0
        if not (is_block or is_kmeans):
            raise ValueError(f"bad group mode {item!r}; expected blockN or kmeansN")
        if item not in modes:
            modes.append(item)
    if not modes:
        raise ValueError("at least one group mode is required")
    return modes


def group_size(mode: str) -> int:
    if mode.startswith("block"):
        size = int(mode[5:])
    elif mode.startswith("kmeans"):
        size = int(mode[6:])
    else:
        raise ValueError(f"bad group mode {mode!r}")
    if size <= 0:
        raise ValueError(f"group size must be positive in {mode!r}")
    return size


def _farthest_first(keys: np.ndarray, k: int) -> np.ndarray:
    """Deterministic vectorised farthest-first traversal centre indices."""
    n = keys.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64)
    k = max(1, min(int(k), n))
    x2 = np.einsum("ij,ij->i", keys, keys)
    first = int(np.argmax(x2))
    centres = [first]
    d2 = np.maximum(x2 + x2[first] - 2.0 * keys @ keys[first], 0.0)
    d2[first] = -1.0
    while len(centres) < k:
        nxt = int(np.argmax(d2))
        if d2[nxt] <= 0.0:
            unused = np.setdiff1d(np.arange(n), np.asarray(centres, dtype=np.int64))
            if unused.size == 0:
                break
            nxt = int(unused[0])
        centres.append(nxt)
        new_d2 = np.maximum(x2 + x2[nxt] - 2.0 * keys @ keys[nxt], 0.0)
        d2 = np.minimum(d2, new_d2)
        d2[np.asarray(centres, dtype=np.int64)] = -1.0
    return np.asarray(centres, dtype=np.int64)


def _lloyd(keys: np.ndarray, centres: np.ndarray, steps: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """A few Lloyd iterations; returns (centres, labels)."""
    x2 = np.einsum("ij,ij->i", keys, keys)
    c = np.array(centres, dtype=np.float64, copy=True)
    labels = np.zeros(keys.shape[0], dtype=np.int64)
    for _ in range(max(1, int(steps))):
        c2 = np.einsum("ij,ij->i", c, c)
        d2 = x2[:, None] + c2[None, :] - 2.0 * keys @ c.T
        labels = np.argmin(d2, axis=1)
        for j in range(c.shape[0]):
            members = np.nonzero(labels == j)[0]
            if members.size:
                c[j] = keys[members].mean(axis=0)
    c2 = np.einsum("ij,ij->i", c, c)
    d2 = x2[:, None] + c2[None, :] - 2.0 * keys @ c.T
    labels = np.argmin(d2, axis=1)
    return c, labels


def partition_groups(mode: str, keys_cold: np.ndarray) -> list[np.ndarray]:
    """Partition cold keys into position arrays (indices into ``keys_cold``)."""
    n = int(keys_cold.shape[0])
    if n == 0:
        return []
    size = group_size(mode)
    if mode.startswith("block"):
        return [np.arange(start, min(start + size, n), dtype=np.int64)
                for start in range(0, n, size)]
    k = max(1, int(math.ceil(n / size)))
    centres_idx = _farthest_first(keys_cold, k)
    _, labels = _lloyd(keys_cold, keys_cold[centres_idx], steps=2)
    groups = [np.nonzero(labels == j)[0] for j in range(centres_idx.shape[0])]
    return [g for g in groups if g.size]


# ---------------------------------------------------------------------------
# Per-query summaries


@dataclasses.dataclass
class GroupSummaries:
    counts: np.ndarray          # (G,)
    key_mean: np.ndarray        # (G, d)
    key_min: np.ndarray         # (G, d)
    key_max: np.ndarray         # (G, d)
    key_radius: np.ndarray      # (G,)
    value_mean: np.ndarray      # (G, dv)
    value_radius: np.ndarray    # (G,)
    log_mass: np.ndarray        # (G,)
    cond_value_mean: np.ndarray # (G, dv)


def summarize_set(
    q: np.ndarray, keys: np.ndarray, values: np.ndarray, idx: np.ndarray
) -> tuple[float, np.ndarray]:
    """Exact log partition and conditional value mean of a token set.

    ``q`` must already contain the attention scale (``1/sqrt(d)`` for GPT-2).
    """
    dv = int(values.shape[1])
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return -np.inf, np.zeros(dv, dtype=np.float64)
    logits = keys[idx] @ q
    lm = float(logsumexp(logits))
    weights = np.exp(logits - lm)
    cond = weights @ values[idx]
    return lm, np.asarray(cond, dtype=np.float64)


def summarize_groups(
    q: np.ndarray, keys: np.ndarray, values: np.ndarray, groups: Sequence[np.ndarray]
) -> GroupSummaries:
    """Exact summaries used by routing, certificates and the prefix sweep."""
    g = len(groups)
    d = int(keys.shape[1])
    dv = int(values.shape[1])
    counts = np.zeros(g, dtype=np.float64)
    key_mean = np.zeros((g, d), dtype=np.float64)
    key_min = np.zeros((g, d), dtype=np.float64)
    key_max = np.zeros((g, d), dtype=np.float64)
    key_radius = np.zeros(g, dtype=np.float64)
    value_mean = np.zeros((g, dv), dtype=np.float64)
    value_radius = np.zeros(g, dtype=np.float64)
    log_mass = np.full(g, -np.inf, dtype=np.float64)
    cond_value_mean = np.zeros((g, dv), dtype=np.float64)
    for j, idx in enumerate(groups):
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            continue
        kg = keys[idx]
        vg = values[idx]
        counts[j] = float(idx.size)
        kbar = kg.mean(axis=0)
        key_mean[j] = kbar
        key_min[j] = kg.min(axis=0)
        key_max[j] = kg.max(axis=0)
        key_radius[j] = float(np.linalg.norm(kg - kbar, axis=1).max())
        vbar = vg.mean(axis=0)
        value_mean[j] = vbar
        value_radius[j] = float(np.linalg.norm(vg - vbar, axis=1).max())
        logits = kg @ q
        lm = float(logsumexp(logits))
        log_mass[j] = lm
        cond_value_mean[j] = np.exp(logits - lm) @ vg
    return GroupSummaries(
        counts=counts,
        key_mean=key_mean,
        key_min=key_min,
        key_max=key_max,
        key_radius=key_radius,
        value_mean=value_mean,
        value_radius=value_radius,
        log_mass=log_mass,
        cond_value_mean=cond_value_mean,
    )


def log_mass_upper_bounds(
    q: np.ndarray, stats: GroupSummaries
) -> tuple[np.ndarray, np.ndarray]:
    """Per-group log-mass upper bounds ``(ball, box)``, original group order.

    ball is ``<q, k_bar> + log m + ||q|| * rho`` (``rho`` is the largest key
    radius around the group mean), box is ``sum_d max(q*k_min, q*k_max) + log
    m``.  Routing scores and the prefix certificates both read this single
    helper, so the ``mass_bound``/``quest_box`` orderings and the ``mass_ub_*``
    certificates can never disagree.
    """
    log_m = np.log(np.maximum(stats.counts, 1.0))
    qn = float(np.linalg.norm(q))
    ball = stats.key_mean @ q + log_m + qn * stats.key_radius
    box = np.maximum(
        q[None, :] * stats.key_min, q[None, :] * stats.key_max
    ).sum(axis=1) + log_m
    return np.asarray(ball, dtype=np.float64), np.asarray(box, dtype=np.float64)


def routing_scores(
    q: np.ndarray, stats: GroupSummaries, fixed_logmass: float
) -> dict[str, np.ndarray]:
    """Five routing score vectors over the cold groups.

    ``mass_bound`` and ``quest_box`` are the ball/box log-mass upper bounds from
    :func:`log_mass_upper_bounds`, the same helper the prefix certificates use.
    ``oracle_order`` is the exact true attention mass of each group, so it is
    an oracle routing ceiling, not an online method.
    """
    log_m = np.log(np.maximum(stats.counts, 1.0))
    mean = stats.key_mean @ q
    bias = mean + log_m
    mass_bound, box = log_mass_upper_bounds(q, stats)
    log_z_full = logsumexp(np.concatenate(([fixed_logmass], stats.log_mass)))
    oracle_mass = _exp_clipped(stats.log_mass - log_z_full, -745.0, 700.0)
    return {
        "mean": mean,
        "bias": bias,
        "mass_bound": mass_bound,
        "quest_box": box,
        "oracle_order": oracle_mass,
    }


def routing_orders(
    q: np.ndarray, stats: GroupSummaries, fixed_logmass: float
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    scores = routing_scores(q, stats, fixed_logmass)
    orders = {name: np.argsort(-s, kind="stable").astype(np.int64)
              for name, s in scores.items()}
    return orders, scores


def fixed_indices(t: int, recent_window: int, sink_tokens: int) -> np.ndarray:
    """Always-fetched indices: leading sinks union the recent window (incl. ``t``)."""
    n = int(t) + 1
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    mask = np.zeros(n, dtype=bool)
    sink = max(0, int(sink_tokens))
    if sink:
        mask[: min(sink, n)] = True
    recent = max(1, int(recent_window))
    mask[max(0, n - recent):] = True
    return np.nonzero(mask)[0].astype(np.int64)


def prefix_sweep(
    q: np.ndarray,
    stats: GroupSummaries,
    fixed_logmass: float,
    fixed_cond_mean: np.ndarray,
    order: np.ndarray,
    order_scores: np.ndarray,
    n_visible: int,
    fixed_count: int,
    keep_o: bool = False,
) -> dict[str, Any]:
    """Exact partial-attention prefix sweep and all per-step certificates.

    The fetched partition grows by one cold group at a time.  ``logZ`` and the
    conditional value mean are updated with stable online log-sum-exp / weighted
    averaging, never recomputed from scratch.
    """
    order = np.asarray(order, dtype=np.int64)
    g = int(order.size)
    dv = int(stats.value_mean.shape[1])
    log_mass = stats.log_mass[order]
    cond = stats.cond_value_mean[order]
    counts = stats.counts[order]
    vmean = stats.value_mean[order]
    vrad = stats.value_radius[order]

    # Certificate log-mass bounds, in original group order (shared helper).
    log_u_ball, log_u_box = log_mass_upper_bounds(q, stats)

    log_z = np.full(g + 1, -np.inf, dtype=np.float64)
    o = np.zeros((g + 1, dv), dtype=np.float64)
    log_z[0] = float(fixed_logmass)
    o[0] = np.asarray(fixed_cond_mean, dtype=np.float64)
    step_mass = np.zeros(g + 1, dtype=np.float64)
    for p in range(1, g + 1):
        lm = float(log_mass[p - 1])
        lz_new = float(np.logaddexp(log_z[p - 1], lm))
        if np.isfinite(lz_new):
            w_old = float(np.exp(log_z[p - 1] - lz_new))
            w_new = float(np.exp(lm - lz_new))
            o[p] = w_old * o[p - 1] + w_new * cond[p - 1]
            step_mass[p] = w_new
        else:
            o[p] = o[p - 1]
            step_mass[p] = 0.0
        log_z[p] = lz_new

    log_z_full = float(logsumexp(np.concatenate(([fixed_logmass], stats.log_mass))))
    all_log = np.concatenate(([fixed_logmass], stats.log_mass))
    all_cond = np.vstack((np.asarray(fixed_cond_mean, dtype=np.float64), stats.cond_value_mean))
    w_full = np.exp(all_log - log_z_full)
    o_true = w_full @ all_cond

    o_norm = np.linalg.norm(o, axis=1)
    o_true_norm = float(np.linalg.norm(o_true))
    out_err = np.linalg.norm(o - o_true[None, :], axis=1)
    rel_err = _safe_div(out_err, o_true_norm)
    missed = np.maximum(0.0, -np.expm1(log_z - log_z_full))

    kv_frac = (float(fixed_count) + np.concatenate(([0.0], np.cumsum(counts)))) / float(n_visible)

    step_out = np.zeros(g + 1, dtype=np.float64)
    if g:
        step_out[1:] = _safe_div(
            np.linalg.norm(np.diff(o, axis=0), axis=1), o_norm[1:]
        )

    # next_score_gap: 0 at p=0, max_{j<p} s_j - s_p for 0<p<G, +inf at p=G.
    s = np.asarray(order_scores, dtype=np.float64)
    next_gap = np.full(g + 1, np.inf, dtype=np.float64)
    if g:
        next_gap[0] = 0.0
        if g > 1:
            cummax = np.maximum.accumulate(s)
            next_gap[1:g] = cummax[: g - 1] - s[1:g]

    mass_ub_ball = np.zeros(g + 1, dtype=np.float64)
    mass_ub_box = np.zeros(g + 1, dtype=np.float64)
    out_ub_ball = np.zeros(g + 1, dtype=np.float64)
    out_ub_box = np.zeros(g + 1, dtype=np.float64)
    for p in range(g + 1):
        u = order[p:]
        if u.size == 0:
            continue
        lu_ball = float(logsumexp(log_u_ball[u]))
        lu_box = float(logsumexp(log_u_box[u]))
        mass_ub_ball[p] = sigmoid(lu_ball - log_z[p])
        mass_ub_box[p] = sigmoid(lu_box - log_z[p])

        # vmean/vrad are already in routing order; u holds original group ids
        # and is only used to index the original-order log bounds.
        d_ball = np.linalg.norm(vmean[p:] - o[p][None, :], axis=1) + vrad[p:]
        d_box = d_ball
        du_ball = float(d_ball.max())
        du_box = float(d_box.max())
        with np.errstate(over="ignore", invalid="ignore"):
            alt_ball = float(np.sum(_exp_clipped(log_u_ball[u] - log_z[p]) * d_ball))
            alt_box = float(np.sum(_exp_clipped(log_u_box[u] - log_z[p]) * d_box))
        out_ub_ball[p] = min(mass_ub_ball[p] * du_ball, alt_ball)
        out_ub_box[p] = min(mass_ub_box[p] * du_box, alt_box)

    result: dict[str, Any] = {
        "G": g,
        "n_visible": int(n_visible),
        "fixed_count": int(fixed_count),
        "kv_frac": kv_frac,
        "rel_err": rel_err,
        "out_err": out_err,
        "missed_mass": missed,
        "o_norm": o_norm,
        "o_true_norm": o_true_norm,
        "step_out_delta": step_out,
        "step_mass_gain": step_mass,
        "next_score_gap": next_gap,
        "mass_ub_ball": mass_ub_ball,
        "mass_ub_box": mass_ub_box,
        "out_ub_ball": out_ub_ball,
        "out_ub_box": out_ub_box,
        "log_mass_ub_ball": log_u_ball,
        "log_mass_ub_box": log_u_box,
        "log_z": log_z,
        "log_z_full": log_z_full,
        "order": order,
        "order_scores": s,
        "group_counts": counts,
        "group_log_mass": log_mass,
        "group_key_mean": stats.key_mean[order],
        "group_key_radius": stats.key_radius[order],
        "group_value_mean": vmean,
        "group_value_radius": vrad,
    }
    if keep_o:
        result["o"] = o
        result["o_true"] = o_true
    return result


def sweep_arrays(
    q: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    groups: Sequence[np.ndarray],
    fixed_idx: np.ndarray,
    order: np.ndarray | None = None,
    scores: dict[str, np.ndarray] | None = None,
    order_name: str | None = None,
    keep_o: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper: summarise, route naturally (or as given), sweep."""
    q = _as_float_array(q)
    keys = _as_float_array(keys)
    values = _as_float_array(values)
    stats = summarize_groups(q, keys, values, groups)
    fixed_logmass, fixed_cond = summarize_set(q, keys, values, fixed_idx)
    if scores is None:
        scores = routing_scores(q, stats, fixed_logmass)
    if order is None:
        order = np.arange(len(groups), dtype=np.int64)
    if order_name is None:
        order_name = "mass_bound" if "mass_bound" in scores else next(iter(scores))
    result = prefix_sweep(
        q, stats, fixed_logmass, fixed_cond, order,
        scores[order_name][np.asarray(order, dtype=np.int64)],
        n_visible=int(keys.shape[0]), fixed_count=int(np.asarray(fixed_idx).size),
        keep_o=keep_o,
    )
    result["stats"] = stats
    result["fixed_logmass"] = fixed_logmass
    result["fixed_cond_mean"] = fixed_cond
    return result


# ---------------------------------------------------------------------------
# Stopping rules


def patience_stop_one(signal: np.ndarray, delta: float, pat: int) -> int:
    """First p>=1 with ``pat`` consecutive signals <= delta (else G)."""
    sig = np.asarray(signal, dtype=np.float64)
    g = int(sig.size) - 1
    streak = 0
    for p in range(1, g + 1):
        streak = streak + 1 if sig[p] <= delta else 0
        if streak >= int(pat):
            return p
    return g


def patience_stops(
    signal_matrix: np.ndarray, lengths: np.ndarray, delta: float, pat: int
) -> np.ndarray:
    """Vectorised patience stop over padded signal rows (index 0 ignored)."""
    s = np.asarray(signal_matrix, dtype=np.float64)
    n, width = s.shape
    lengths = np.asarray(lengths, dtype=np.int64)
    stop = lengths.copy()
    done = np.zeros(n, dtype=bool)
    streak = np.zeros(n, dtype=np.int64)
    for p in range(1, width):
        early = s[:, p] <= delta
        streak = np.where(early, streak + 1, 0)
        hit = (~done) & (streak >= int(pat))
        stop[hit] = p
        done |= hit
        if done.all():
            break
    return np.minimum(stop, lengths)


def score_gap_stop_one(gaps: np.ndarray, tau: float) -> int:
    """First p>=1 with next_score_gap(p) >= tau (else G)."""
    gap = np.asarray(gaps, dtype=np.float64)
    g = int(gap.size) - 1
    for p in range(1, g + 1):
        if gap[p] >= tau:
            return p
    return g


def score_gap_stops(gap_matrix: np.ndarray, lengths: np.ndarray, tau: float) -> np.ndarray:
    g = np.asarray(gap_matrix, dtype=np.float64)
    n, width = g.shape
    lengths = np.asarray(lengths, dtype=np.int64)
    stop = lengths.copy()
    done = np.zeros(n, dtype=bool)
    for p in range(1, width):
        hit = (~done) & (p <= lengths) & (g[:, p] >= tau)
        stop[hit] = p
        done |= hit
        if done.all():
            break
    return np.minimum(stop, lengths)


def mass_safe_stop_one(mass_ub: np.ndarray, target: float) -> int:
    hit = np.nonzero(np.asarray(mass_ub, dtype=np.float64) <= target)[0]
    return int(hit[0]) if hit.size else int(len(mass_ub) - 1)


def mass_safe_stops(mass_matrix: np.ndarray, lengths: np.ndarray, target: float) -> np.ndarray:
    m = np.asarray(mass_matrix, dtype=np.float64)
    n, width = m.shape
    lengths = np.asarray(lengths, dtype=np.int64)
    hit = m <= target
    any_hit = hit.any(axis=1)
    stop = np.where(any_hit, hit.argmax(axis=1), lengths).astype(np.int64)
    return np.minimum(stop, lengths)


def rel_safe_stop_one(out_ub: np.ndarray, o_norm: np.ndarray, target: float) -> int:
    ub = np.asarray(out_ub, dtype=np.float64)
    on = np.asarray(o_norm, dtype=np.float64)
    rhs = target * on / (1.0 + target)
    hit = np.nonzero(ub <= rhs)[0]
    return int(hit[0]) if hit.size else int(len(ub) - 1)


def rel_safe_stops(
    out_matrix: np.ndarray, onorm_matrix: np.ndarray, lengths: np.ndarray, target: float
) -> np.ndarray:
    u = np.asarray(out_matrix, dtype=np.float64)
    o = np.asarray(onorm_matrix, dtype=np.float64)
    lengths = np.asarray(lengths, dtype=np.int64)
    rhs = target * o / (1.0 + target)
    hit = u <= rhs
    any_hit = hit.any(axis=1)
    stop = np.where(any_hit, hit.argmax(axis=1), lengths).astype(np.int64)
    return np.minimum(stop, lengths)


def oracle_pick(
    err: np.ndarray, kv: np.ndarray, target: float, steps: int = 60
) -> tuple[np.ndarray, float, float, bool]:
    """Per-query Lagrangian budget oracle (port of ``stopping.py:oracle_stats``).

    Minimises ``err_q(p) + lam * kv_frac_q(p)`` per query.  ``lam`` is
    bisected so mean err is as close to ``target`` from below as possible.
    Returns ``(picks, lam, achieved_mean_err, target_met)``.
    """
    e = np.asarray(err, dtype=np.float64)
    w = np.asarray(kv, dtype=np.float64)
    n = e.shape[0]
    rows = np.arange(n)

    def mean_err(lam: float) -> float:
        pick = np.argmin(e + lam * w, axis=1)
        return float(e[rows, pick].mean())

    lo, hi = 0.0, 1.0
    # stopping.py uses hi=1.  Extending the bracket only helps when the
    # minimum-work endpoint still meets the target; the bisection is identical.
    for _ in range(60):
        if mean_err(hi) > target:
            break
        hi *= 2.0
        if hi >= 1e12:
            break
    for _ in range(int(steps)):
        lam = 0.5 * (lo + hi)
        if mean_err(lam) <= target:
            lo = lam
        else:
            hi = lam
    pick = np.argmin(e + lo * w, axis=1)
    achieved = float(e[rows, pick].mean())
    return pick.astype(np.int64), float(lo), achieved, bool(achieved <= target + 1e-12)


# ---------------------------------------------------------------------------
# Parameter curves and equal-error statistics


@dataclasses.dataclass
class Curve:
    """Per-query values along a monotone stopping-rule parameter."""

    name: str
    params: np.ndarray
    metric: str
    err: np.ndarray          # (n_records, n_params)
    kv: np.ndarray           # (n_records, n_params)
    prompt_idx: np.ndarray   # (n_records,) compact 0..n_prompts-1
    n_prompts: int

    def subset(self, mask: np.ndarray) -> "Curve":
        mask = np.asarray(mask, dtype=bool)
        pid = self.prompt_idx[mask]
        if pid.size == 0:
            return Curve(self.name, self.params, self.metric,
                         self.err[mask], self.kv[mask],
                         np.empty(0, dtype=np.int64), 0)
        _, inv = np.unique(pid, return_inverse=True)
        return Curve(self.name, self.params, self.metric,
                     self.err[mask], self.kv[mask], inv,
                     int(np.unique(pid).size))


def prompt_ids(records: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.asarray([int(r.get("prompt_idx", 0)) for r in records], dtype=np.int64)


def pad_records(
    records: Sequence[dict[str, Any]], key: str, fill: float, index0: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Padded (n, max_G+1) matrix plus per-record lengths."""
    lengths = np.asarray([int(r["G"]) for r in records], dtype=np.int64)
    width = int(lengths.max()) + 1 if lengths.size else 1
    out = np.full((len(records), width), float(fill), dtype=np.float64)
    for i, rec in enumerate(records):
        g = int(rec["G"])
        arr = np.asarray(rec[key], dtype=np.float64)
        out[i, : g + 1] = arr[: g + 1]
        if index0 is not None:
            out[i, 0] = float(index0)
    return out, lengths


def safe_stop_indices(
    records: Sequence[dict[str, Any]], bound: str, metric: str, target: float
) -> np.ndarray:
    """Exact certified stop indices at an arbitrary target (no grid snapping)."""
    lengths = np.asarray([int(r["G"]) for r in records], dtype=np.int64)
    if metric == "missed_mass":
        mass, _ = pad_records(records, f"mass_ub_{bound}", fill=0.0)
        return mass_safe_stops(mass, lengths, float(target))
    if metric == "rel_err":
        out, _ = pad_records(records, f"out_ub_{bound}", fill=0.0)
        onorm, _ = pad_records(records, "o_norm", fill=0.0)
        return rel_safe_stops(out, onorm, lengths, float(target))
    raise ValueError(f"bad metric {metric!r}")


def _gather_indices(records: Sequence[dict[str, Any]], key: str, pidx: np.ndarray) -> np.ndarray:
    out = np.empty(pidx.shape, dtype=np.float64)
    for i, rec in enumerate(records):
        out[i] = np.asarray(rec[key], dtype=np.float64)[pidx[i]]
    return out


def curve_from_indices(
    records: Sequence[dict[str, Any]], params: np.ndarray, pidx: np.ndarray, metric: str, name: str
) -> Curve:
    pidx = np.asarray(pidx, dtype=np.int64)
    err = _gather_indices(records, metric, pidx)
    kv = _gather_indices(records, "kv_frac", pidx)
    pid = prompt_ids(records)
    n_prompts = int(pid.max()) + 1 if pid.size else 0
    return Curve(name, np.asarray(params, dtype=np.float64), metric, err, kv, pid, n_prompts)


@dataclasses.dataclass
class RuleCurves:
    name: str
    params: np.ndarray
    pidx: np.ndarray
    curves: dict[str, Curve]


def build_rule_curves(
    records: Sequence[dict[str, Any]],
    name: str,
    params: np.ndarray,
    stop_fn: Callable[[float], np.ndarray],
    metrics: Sequence[str] = ("rel_err", "missed_mass"),
) -> RuleCurves:
    params = np.asarray(params, dtype=np.float64)
    n = len(records)
    pidx = np.empty((n, params.size), dtype=np.int64)
    for c, p in enumerate(params):
        p = float(p)
        pidx[:, c] = np.asarray(stop_fn(p), dtype=np.int64)
    curves = {
        m: curve_from_indices(records, params, pidx, m, name) for m in metrics
    }
    return RuleCurves(name, params, pidx, curves)


def fixed_rule_curves(records: Sequence[dict[str, Any]]) -> RuleCurves:
    lengths = np.asarray([int(r["G"]) for r in records], dtype=np.int64)
    max_g = int(lengths.max()) if lengths.size else 0
    params = np.arange(0, max_g + 1, dtype=np.float64)

    def stop(k: float) -> np.ndarray:
        return np.minimum(np.full(lengths.shape, int(round(k)), dtype=np.int64), lengths)

    return build_rule_curves(records, "fixed", params, stop)


def patience_rule_curves(
    records: Sequence[dict[str, Any]], signal_key: str, pat: int
) -> RuleCurves:
    mat, lengths = pad_records(records, signal_key, fill=np.inf, index0=np.inf)
    if signal_key == "step_mass_gain":
        grid = np.geomspace(1.0, 1e-6, 56)
        name = f"patience_mass_p{int(pat)}"
    else:
        grid = np.geomspace(10.0, 1e-5, 56)
        name = f"patience_out_p{int(pat)}"
    params = np.unique(np.concatenate(([0.0], grid)))

    def stop(delta: float) -> np.ndarray:
        return patience_stops(mat, lengths, float(delta), int(pat))

    return build_rule_curves(records, name, params, stop)


def score_gap_rule_curves(records: Sequence[dict[str, Any]]) -> RuleCurves:
    mat, lengths = pad_records(records, "next_score_gap", fill=np.inf)
    params = np.concatenate((np.linspace(0.0, 40.0, 81), [np.inf]))

    def stop(tau: float) -> np.ndarray:
        return score_gap_stops(mat, lengths, float(tau))

    return build_rule_curves(records, "score_gap", params, stop)


def safe_rule_name(metric: str, bound: str) -> str:
    """Metric-specific safe-rule prefix: ``mass_safe_*`` or ``rel_safe_*``.

    The certificate bounds the missed attention mass only for
    ``missed_mass``; for ``rel_err`` it bounds the relative output error, so the
    two readings must never share a key.
    """
    if metric == "missed_mass":
        return f"mass_safe_{bound}"
    if metric == "rel_err":
        return f"rel_safe_{bound}"
    raise ValueError(f"bad metric {metric!r}")


def safe_rule_curves(
    records: Sequence[dict[str, Any]], bound: str, metric: str
) -> RuleCurves:
    """Certified safe stop; parameter is the target tolerance itself."""
    if metric == "missed_mass":
        mass_key = f"mass_ub_{bound}"
        mat, lengths = pad_records(records, mass_key, fill=0.0)

        def stop(theta: float) -> np.ndarray:
            return mass_safe_stops(mat, lengths, float(theta))

    elif metric == "rel_err":
        out_key = f"out_ub_{bound}"
        mat, lengths = pad_records(records, out_key, fill=0.0)
        onorm, _ = pad_records(records, "o_norm", fill=0.0)

        def stop(theta: float) -> np.ndarray:
            return rel_safe_stops(mat, onorm, lengths, float(theta))

    else:
        raise ValueError(f"bad metric {metric!r}")
    name = safe_rule_name(metric, bound)
    params = np.unique(np.concatenate((
        [0.0], np.geomspace(1.0, 1e-8, 56), np.asarray([0.05, 0.10, 0.20])
    )))
    return build_rule_curves(records, name, params, stop, metrics=(metric,))


# ---------------------------------------------------------------------------
# Frontiers, interpolation and paired prompt-clustered bootstrap


def build_frontier(
    mean_err: np.ndarray, mean_kv: np.ndarray, params: np.ndarray | None = None
) -> dict[str, Any]:
    """Lower Pareto frontier: error ascending, work nonincreasing.

    Columns whose mean work is no lower than every lower-error column are
    dominated and dropped.  This makes the equal-error interpolation
    well-defined even when a stopping curve is slightly non-monotone.
    ``params`` is carried through so the interpolated threshold is auditable.
    """
    e = np.asarray(mean_err, dtype=np.float64)
    w = np.asarray(mean_kv, dtype=np.float64)
    if params is None:
        p = np.full(e.size, np.nan, dtype=np.float64)
    else:
        p = np.asarray(params, dtype=np.float64)
    if e.size == 0:
        return {"err": e, "kv": w, "param": p, "dropped": 0}
    order = np.argsort(e, kind="stable")
    e = e[order]
    w = w[order]
    p = p[order]

    # collapse numerically equal errors, keeping the smaller work
    uniq_e: list[float] = []
    uniq_w: list[float] = []
    uniq_p: list[float] = []
    for ei, wi, pi in zip(e, w, p):
        if uniq_e and abs(ei - uniq_e[-1]) <= 1e-15 * max(1.0, abs(ei)):
            if wi < uniq_w[-1]:
                uniq_w[-1] = float(wi)
                uniq_p[-1] = float(pi)
        else:
            uniq_e.append(float(ei))
            uniq_w.append(float(wi))
            uniq_p.append(float(pi))

    kept_e: list[float] = []
    kept_w: list[float] = []
    kept_p: list[float] = []
    best = math.inf
    for ei, wi, pi in zip(uniq_e, uniq_w, uniq_p):
        if wi < best - 1e-15 * max(1.0, abs(wi)):
            kept_e.append(ei)
            kept_w.append(wi)
            kept_p.append(pi)
            best = wi
    return {
        "err": np.asarray(kept_e, dtype=np.float64),
        "kv": np.asarray(kept_w, dtype=np.float64),
        "param": np.asarray(kept_p, dtype=np.float64),
        "dropped": int(len(uniq_e) - len(kept_e)),
    }


def _param_repr(x: float | None) -> str:
    if x is None:
        return ""
    try:
        value = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if math.isnan(value):
        return "nan"
    return f"{value:.6g}"


def interp_frontier(frontier: dict[str, Any], target: float) -> dict[str, Any]:
    """Interpolate work (and, when available, the threshold) at ``target``."""
    e = frontier["err"]
    w = frontier["kv"]
    pr = frontier.get("param", np.full(e.size, np.nan))
    if e.size == 0:
        return {"kv": float("nan"), "err": float("nan"), "param": None,
                "param_repr": "", "bracket_param": [None, None],
                "status": "empty", "bracket_err": [float("nan"), float("nan")],
                "bracket_kv": [float("nan"), float("nan")],
                "target_met": False, "frontier_points": 0}
    if target <= e[0]:
        pi = float(pr[0])
        return {"kv": float(w[0]), "err": float(e[0]),
                "param": pi if math.isfinite(pi) else None,
                "param_repr": _param_repr(pi),
                "bracket_param": [pi if math.isfinite(pi) else None,
                                  pi if math.isfinite(pi) else None],
                "status": "below_min_error",
                "bracket_err": [float(e[0]), float(e[0])],
                "bracket_kv": [float(w[0]), float(w[0])],
                "target_met": bool(target >= e[0] - 1e-12),
                "frontier_points": int(e.size)}
    if target >= e[-1]:
        pi = float(pr[-1])
        return {"kv": float(w[-1]), "err": float(e[-1]),
                "param": pi if math.isfinite(pi) else None,
                "param_repr": _param_repr(pi),
                "bracket_param": [pi if math.isfinite(pi) else None,
                                  pi if math.isfinite(pi) else None],
                "status": "above_max_error",
                "bracket_err": [float(e[-1]), float(e[-1])],
                "bracket_kv": [float(w[-1]), float(w[-1])],
                "target_met": True,
                "frontier_points": int(e.size)}
    j = int(np.searchsorted(e, target, side="left"))
    if j < e.size and abs(e[j] - target) <= 1e-15 * max(1.0, abs(target)):
        pi = float(pr[j])
        return {"kv": float(w[j]), "err": float(target),
                "param": pi if math.isfinite(pi) else None,
                "param_repr": _param_repr(pi),
                "bracket_param": [pi if math.isfinite(pi) else None,
                                  pi if math.isfinite(pi) else None],
                "status": "exact",
                "bracket_err": [float(target), float(target)],
                "bracket_kv": [float(w[j]), float(w[j])],
                "target_met": True, "frontier_points": int(e.size)}
    i = j - 1
    f = (target - e[i]) / (e[j] - e[i])
    kv = w[i] + f * (w[j] - w[i])
    p_i, p_j = float(pr[i]), float(pr[j])
    if math.isfinite(p_i) and math.isfinite(p_j):
        param = p_i + f * (p_j - p_i)
    elif math.isfinite(p_i) and not math.isfinite(p_j):
        param = p_i
    elif math.isfinite(p_j) and not math.isfinite(p_i):
        param = p_j
    else:
        param = None
    return {"kv": float(kv), "err": float(target),
            "param": float(param) if param is not None else None,
            "param_repr": _param_repr(param),
            "bracket_param": [p_i if math.isfinite(p_i) else None,
                              p_j if math.isfinite(p_j) else None],
            "status": "interpolated",
            "bracket_err": [float(e[i]), float(e[j])],
            "bracket_kv": [float(w[i]), float(w[j])],
            "target_met": True, "frontier_points": int(e.size)}


def mean_curve(curve: Curve, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    e = curve.err if mask is None else curve.err[np.asarray(mask, dtype=bool)]
    w = curve.kv if mask is None else curve.kv[np.asarray(mask, dtype=bool)]
    if e.size == 0:
        return np.full(curve.params.size, np.nan), np.full(curve.params.size, np.nan)
    return e.mean(axis=0), w.mean(axis=0)


def point_curve_stats(
    curve: Curve, target: float, mask: np.ndarray | None = None
) -> dict[str, Any]:
    me, mw = mean_curve(curve, mask)
    frontier = build_frontier(me, mw, curve.params)
    out = interp_frontier(frontier, target)
    out["dropped_points"] = frontier["dropped"]
    return out


def boot_counts(n_prompts: int, boot: int, seed: int) -> np.ndarray:
    """(boot, n_prompts) multinomial counts; one matrix reused for every method."""
    if n_prompts <= 0:
        return np.zeros((0, 0), dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    return rng.multinomial(
        int(n_prompts), np.full(int(n_prompts), 1.0 / int(n_prompts)), size=int(boot)
    ).astype(np.float64)


def _prompt_sums(curve: Curve) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = curve.n_prompts
    c = curve.err.shape[1]
    e_sum = np.zeros((p, c), dtype=np.float64)
    w_sum = np.zeros((p, c), dtype=np.float64)
    np.add.at(e_sum, curve.prompt_idx, curve.err)
    np.add.at(w_sum, curve.prompt_idx, curve.kv)
    n_p = np.bincount(curve.prompt_idx, minlength=p).astype(np.float64)
    return e_sum, w_sum, n_p


def boot_mean_columns(
    curve: Curve, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Prompt-clustered bootstrap mean error/work curves, (boot, n_params)."""
    p = curve.n_prompts
    if p <= 0 or counts.size == 0:
        return (np.full((0, curve.params.size), np.nan),
                np.full((0, curve.params.size), np.nan))
    e_sum, w_sum, n_p = _prompt_sums(curve)
    denom = counts @ n_p
    denom = np.maximum(denom, 1.0)
    return (counts @ e_sum) / denom[:, None], (counts @ w_sum) / denom[:, None]


def boot_kv_targets(
    curve: Curve, targets: Sequence[float], counts: np.ndarray
) -> dict[float, np.ndarray]:
    """Bootstrap mean work interpolated to each target, (boot,) per target."""
    be, bw = boot_mean_columns(curve, counts)
    out = {float(t): np.full(be.shape[0], np.nan) for t in targets}
    if be.size == 0:
        return out
    order = np.argsort(be, axis=1, kind="stable")
    e = np.take_along_axis(be, order, axis=1)
    w = np.take_along_axis(bw, order, axis=1)
    w = np.minimum.accumulate(w, axis=1)
    rows = np.arange(e.shape[0])
    c = e.shape[1]
    for t in out:
        # ``<`` matches ``interp_frontier``'s ``searchsorted(..., side="left")``:
        # j is the first column whose mean error is >= the target.
        j = (e < t).sum(axis=1)
        j0 = np.clip(j, 0, c - 1)
        im1 = np.clip(j - 1, 0, c - 1)
        e0 = e[rows, im1]
        e1 = e[rows, j0]
        w0 = w[rows, im1]
        w1 = w[rows, j0]
        f = np.where((j > 0) & (j < c), (t - e0) / np.maximum(e1 - e0, 1e-300), 0.0)
        val = np.where(
            j == 0, w[:, 0],
            np.where(j == c, w[:, -1], w0 + f * (w1 - w0)),
        )
        out[t] = val.astype(np.float64)
    return out


def boot_pick_vectors(
    kv_vec: np.ndarray, err_vec: np.ndarray, prompt_idx: np.ndarray,
    n_prompts: int, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Prompt-clustered bootstrap means of per-query picked work/error."""
    if n_prompts <= 0 or counts.size == 0:
        return np.full(0, np.nan), np.full(0, np.nan)
    k_sum = np.zeros(n_prompts, dtype=np.float64)
    e_sum = np.zeros(n_prompts, dtype=np.float64)
    np.add.at(k_sum, prompt_idx, kv_vec)
    np.add.at(e_sum, prompt_idx, err_vec)
    n_p = np.bincount(prompt_idx, minlength=n_prompts).astype(np.float64)
    denom = np.maximum(counts @ n_p, 1.0)
    return (counts @ k_sum) / denom, (counts @ e_sum) / denom


def ci95(x: np.ndarray) -> list[float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def change_ci(rule_boot: np.ndarray, fixed_boot: np.ndarray) -> list[float]:
    rule_boot = np.asarray(rule_boot, dtype=np.float64)
    fixed_boot = np.asarray(fixed_boot, dtype=np.float64)
    n = min(rule_boot.size, fixed_boot.size)
    if n == 0:
        return [float("nan"), float("nan")]
    ch = np.full(n, np.nan, dtype=np.float64)
    ok = np.isfinite(fixed_boot[:n]) & (fixed_boot[:n] > 1e-15) & np.isfinite(rule_boot[:n])
    ch[ok] = rule_boot[:n][ok] / fixed_boot[:n][ok] - 1.0
    return ci95(ch)


def change_point(rule_kv: float, fixed_kv: float) -> float:
    if not np.isfinite(rule_kv) or not np.isfinite(fixed_kv) or fixed_kv <= 1e-15:
        return float("nan")
    return float(rule_kv / fixed_kv - 1.0)


def select_tuned_column(
    curve: Curve, target: float, val_mask: np.ndarray
) -> tuple[int, dict[str, Any]]:
    """Loosest parameter meeting the validation target (least validation work)."""
    me, mw = mean_curve(curve, val_mask)
    if me.size == 0 or not np.isfinite(me).any():
        return 0, {"val_err": float("nan"), "val_kv": float("nan"), "target_met": False}
    ok = np.isfinite(me) & np.isfinite(mw) & (me <= target + 1e-12)
    if ok.any():
        cand = np.nonzero(ok)[0]
        min_work = float(np.min(mw[cand]))
        tied = cand[np.isclose(mw[cand], min_work, rtol=1e-12, atol=1e-15)]
        # ``loosest'' means the largest threshold among equally cheap options.
        best = int(tied[np.argmax(curve.params[tied])]) if tied.size else int(cand[0])
        met = True
    else:
        best = int(np.nanargmin(me))
        met = False
    return best, {"val_err": float(me[best]), "val_kv": float(mw[best]), "target_met": met}


# ---------------------------------------------------------------------------
# NPZ loading and per-query records


ROUTINGS = ("mean", "bias", "mass_bound", "quest_box", "oracle_order")
ROUTING_TAGS = {
    "mean": "online_routing",
    "bias": "online_routing",
    "mass_bound": "online_routing",
    "quest_box": "online_routing",
    "oracle_order": "oracle_routing",
}
KEY_RULES = (
    "fixed", "oracle", "patience_out_p2", "patience_mass_p2", "score_gap",
    "mass_safe_ball", "mass_safe_box", "rel_safe_ball", "rel_safe_box",
)

QUERY_SCALE_LABELS = ("scaled", "raw")
SOFTCAP_META_KEYS = ("softcap", "attn_softcap", "logit_softcap")
SLIDING_WINDOW_META_KEYS = ("sliding_window", "sliding_window_size", "window_size")


def _as_bool(value: Any, key: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value) in (0.0, 1.0):
            return bool(int(value))
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "scaled"):
            return True
        if low in ("0", "false", "no", "raw", "unscaled"):
            return False
    raise ValueError(f"meta[{key!r}] must be a boolean-ish flag, got {value!r}")


def normalize_meta_query_scale(meta: dict[str, Any]) -> dict[str, Any]:
    """Keep ``query_scale`` numeric and move any string label beside it.

    ``meta["query_scale"]`` is the factor applied to the stored (raw) query
    before ``q @ K^T``; ``meta["queries_are_scaled"]`` says whether the stored
    query already carries it.  Older dumps put a ``"scaled"``/``"raw"`` label
    under the numeric key ``query_scale``; move it to the honest string key
    ``query_scaling_mode`` so the numeric key is never a string.
    """
    if "query_scale" not in meta:
        return meta
    raw = meta["query_scale"]
    if isinstance(raw, str) and raw.strip().lower() in QUERY_SCALE_LABELS:
        meta["query_scaling_mode"] = raw.strip().lower()
        meta.pop("query_scale", None)
    return meta


def resolve_query_scale(meta: dict[str, Any], d: int) -> tuple[float, str]:
    """Query multiplier hinted by the collector metadata.

    Returns ``(scale, source)``; ``source`` is ``"attention_rows"`` when the
    metadata gives no usable hint and the saved attention rows must decide.
    """
    default = 1.0 / math.sqrt(int(d))
    if not meta:
        return default, "attention_rows"
    hint: float | None = None
    source = "attention_rows"
    if "query_scale" in meta:
        raw_meta = meta["query_scale"]
        try:
            raw = float(raw_meta)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "meta['query_scale'] must be a number (the factor applied to the "
                f"raw query), got {raw_meta!r}"
            ) from exc
        if not math.isfinite(raw) or raw <= 0.0:
            raise ValueError(
                f"meta['query_scale'] must be positive and finite, got {raw_meta!r}"
            )
        hint = raw
        source = "meta.query_scale"
    mode = meta.get("query_scaling_mode")
    if mode is not None:
        if str(mode).strip().lower() not in QUERY_SCALE_LABELS:
            raise ValueError(
                f"meta['query_scaling_mode'] must be 'scaled' or 'raw', got {mode!r}"
            )
        hint = default if str(mode).strip().lower() == "scaled" else 1.0
        source = "meta.query_scaling_mode"
    if "queries_are_scaled" in meta:
        scaled = _as_bool(meta["queries_are_scaled"], "queries_are_scaled")
        if scaled:
            hint = 1.0
            source = "meta.queries_are_scaled"
        elif hint is None:
            hint = default
            source = "meta.queries_are_scaled"
    if hint is None:
        return default, "attention_rows"
    return float(hint), source


def load_prompt(path: pathlib.Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load one prompt file without copying more than necessary."""
    with np.load(path, allow_pickle=False) as data:
        if "meta" in data.files:
            raw_meta = data["meta"]
            if hasattr(raw_meta, "item"):
                raw_meta = raw_meta.item()
            if isinstance(raw_meta, bytes):
                raw_meta = raw_meta.decode("utf-8")
            meta = normalize_meta_query_scale(json.loads(str(raw_meta)))
        else:
            meta = {}
        keys = np.asarray(data["keys"])
        values = np.asarray(data["values"])
        queries = np.asarray(data["queries"])
        attn = np.asarray(data["attn"])
        seq = int(keys.shape[2])
        nq = int(queries.shape[2])
        if "qpos" in data.files:
            qpos = np.asarray(data["qpos"], dtype=np.int64)
        else:
            qpos = np.arange(seq - nq, seq, dtype=np.int64)
            meta.setdefault("n_query", nq)
        if "layer_indices" in data.files:
            layer_indices = np.asarray(data["layer_indices"], dtype=np.int64)
        else:
            layer_indices = np.arange(keys.shape[0], dtype=np.int64)
        if "head_indices" in data.files:
            head_indices = np.asarray(data["head_indices"], dtype=np.int64)
        else:
            head_indices = np.arange(keys.shape[1], dtype=np.int64)
    if layer_indices.size != keys.shape[0]:
        raise ValueError(f"{path}: layer_indices length does not match keys")
    if head_indices.size != keys.shape[1]:
        raise ValueError(f"{path}: head_indices length does not match keys")
    if qpos.size != queries.shape[2]:
        raise ValueError(f"{path}: qpos length does not match queries")
    if keys.shape[:2] != values.shape[:2] or queries.shape[:2] != keys.shape[:2]:
        raise ValueError(f"{path}: keys/values/queries head layout mismatch")
    return meta, {
        "keys": keys,
        "values": values,
        "queries": queries,
        "attn": attn,
        "qpos": qpos,
        "layer_indices": layer_indices,
        "head_indices": head_indices,
    }


def _attn_maxdiff(
    q: np.ndarray, k: np.ndarray, a: np.ndarray, tpos: np.ndarray, scale: float
) -> float:
    """Worst |softmax(scale*q @ K^T) - attn| over the saved query rows."""
    diff = 0.0
    for r in range(q.shape[0]):
        t = int(tpos[r])
        if t < 0 or t >= k.shape[0]:
            raise ValueError(f"qpos {t} outside [0, {k.shape[0]})")
        target = a[r, : t + 1]
        p = softmax((q[r] * float(scale)) @ k[: t + 1].T)
        diff = max(diff, float(np.abs(p - target).max()))
    return diff


def _scaling_error(
    scale: float,
    source: str,
    diff: float,
    tol: float,
    meta: dict[str, Any],
    both: dict[str, float],
) -> RuntimeError:
    """Explain a failed ``softmax(scaled_q @ K^T) == attn`` assertion."""
    hints: list[str] = []
    for key in SOFTCAP_META_KEYS:
        if meta.get(key):
            hints.append(f"{key}={meta[key]!r}")
    for key in SLIDING_WINDOW_META_KEYS:
        if meta.get(key):
            hints.append(f"{key}={meta[key]!r}")
    detail = f" (meta reports {', '.join(hints)})" if hints else ""
    return RuntimeError(
        "saved attention does not match query scaling "
        f"query_scale={float(scale):.6g} from {source}: "
        f"max|softmax(query_scale*q @ K^T) - attn| = {diff:.3g} >= {tol:g}"
        f"{detail}; this usually means a softcap, a sliding window, or a "
        "different query scaling convention. Set meta['query_scale'] / "
        "meta['queries_are_scaled'] correctly or re-collect with raw queries "
        f"(canonical diffs: 1/sqrt(d)->{both['scaled']:.3g}, raw->{both['raw']:.3g})"
    )


def detect_query_scaling(
    keys: np.ndarray,
    queries: np.ndarray,
    attn: np.ndarray,
    qpos: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve the query multiplier and verify it reproduces the saved attention.

    The collector metadata wins: ``meta["query_scale"]`` (numeric factor applied
    to the raw query) and ``meta["queries_are_scaled"]`` (stored queries already
    include it) are read first, and the resulting ``softmax(scale*q @ K^T)`` is
    asserted to match the saved ``attn`` rows within ``1e-3``.  Only when the
    metadata carries no hint are the ``scaled``/``raw`` conventions detected
    from the attention rows themselves.

    Returns ``{"mode", "query_scale", "source", "max_abs_diff", "both",
    "ambiguous"}`` where ``mode`` is the honest string label (``scaled`` when the
    factor is ``1/sqrt(d)``, ``raw`` for ``1.0``, otherwise ``custom``) and
    ``query_scale`` is always the numeric multiplier.  Raises a clean error
    naming softcap/sliding-window when neither the hint nor the rows agree.
    """
    meta = meta or {}
    d = int(keys.shape[1])
    canonical = 1.0 / math.sqrt(d)
    q = np.asarray(queries, dtype=np.float64)
    k = np.asarray(keys, dtype=np.float64)
    a = np.asarray(attn, dtype=np.float64)
    tpos = np.asarray(qpos, dtype=np.int64)
    diff_scaled = _attn_maxdiff(q, k, a, tpos, canonical)
    diff_raw = _attn_maxdiff(q, k, a, tpos, 1.0)
    both = {"scaled": diff_scaled, "raw": diff_raw}
    tol = 1e-3
    scale, source = resolve_query_scale(meta, d)
    if source == "attention_rows":
        # No metadata hint: let the saved attention rows choose the convention.
        mode = "scaled" if diff_scaled <= diff_raw else "raw"
        scale = canonical if mode == "scaled" else 1.0
        best_diff = min(diff_scaled, diff_raw)
    elif math.isclose(scale, canonical, rel_tol=1e-9, abs_tol=0.0):
        mode = "scaled"
        best_diff = diff_scaled
    elif math.isclose(scale, 1.0, rel_tol=1e-9, abs_tol=0.0):
        mode = "raw"
        best_diff = diff_raw
    else:
        mode = "custom"
        best_diff = _attn_maxdiff(q, k, a, tpos, scale)
    if best_diff >= tol:
        raise _scaling_error(scale, source, best_diff, tol, meta, both)
    return {
        "mode": mode,
        "query_scale": float(scale),
        "source": source,
        "max_abs_diff": float(best_diff),
        "both": both,
        "ambiguous": bool(diff_scaled < tol and diff_raw < tol),
    }


def _pad_last(records: Sequence[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.asarray([int(r["G"]) for r in records], dtype=np.int64)
    width = int(lengths.max()) + 1 if lengths.size else 1
    out = np.empty((len(records), width), dtype=np.float64)
    for i, rec in enumerate(records):
        g = int(rec["G"])
        arr = np.asarray(rec[key], dtype=np.float64)
        out[i, : g + 1] = arr[: g + 1]
        out[i, g + 1:] = arr[g]
    return out, lengths


def _record_from_sweep(
    base: dict[str, Any], sweep: dict[str, Any]
) -> dict[str, Any]:
    rec = dict(base)
    for key in (
        "G", "n_visible", "fixed_count", "kv_frac",
        "rel_err", "out_err", "missed_mass", "o_norm", "o_true_norm",
        "step_out_delta", "step_mass_gain", "next_score_gap",
        "mass_ub_ball", "mass_ub_box", "out_ub_ball", "out_ub_box",
    ):
        rec[key] = sweep[key]
    return rec


def process_layer_task(task: tuple) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Worker: build every query record for one (prompt file, layer)."""
    path_str, prompt_index, layer_pos, head_limit, recent, sink, modes, routing_names = task
    path = pathlib.Path(path_str)
    meta, arr = load_prompt(path)
    keys_all = np.asarray(arr["keys"], dtype=np.float64)
    values_all = np.asarray(arr["values"], dtype=np.float64)
    queries_all = np.asarray(arr["queries"], dtype=np.float64)
    attn_all = np.asarray(arr["attn"], dtype=np.float64)
    qpos = np.asarray(arr["qpos"], dtype=np.int64)
    layer_indices = np.asarray(arr["layer_indices"], dtype=np.int64)
    head_indices = np.asarray(arr["head_indices"], dtype=np.int64)
    layer_id = int(layer_indices[layer_pos])
    n_heads = int(keys_all.shape[1]) if head_limit <= 0 else min(head_limit, int(keys_all.shape[1]))
    prompt_name = path.stem
    prompt_idx = int(prompt_index)
    records: list[dict[str, Any]] = []
    scaling: list[dict[str, Any]] = []
    for head_pos in range(n_heads):
        keys = keys_all[layer_pos, head_pos]
        values = values_all[layer_pos, head_pos]
        queries = queries_all[layer_pos, head_pos]
        attn = attn_all[layer_pos, head_pos]
        head_id = int(head_indices[head_pos])
        info = detect_query_scaling(keys, queries, attn, qpos, meta=meta)
        scale = float(info["query_scale"])
        scaling.append({
            "prompt": prompt_name, "layer": layer_id, "head": head_id,
            "query_scaling_mode": info["mode"], "query_scale": scale,
            "query_scale_source": info["source"],
            "max_abs_diff": info["max_abs_diff"],
            "both": info["both"], "ambiguous": info["ambiguous"],
        })
        for row in range(queries.shape[0]):
            t = int(qpos[row])
            n_visible = t + 1
            q = queries[row] * scale
            keys_vis = keys[:n_visible]
            values_vis = values[:n_visible]
            fixed_idx = fixed_indices(t, recent, sink)
            fixed_count = int(fixed_idx.size)
            cold_mask = np.ones(n_visible, dtype=bool)
            cold_mask[fixed_idx] = False
            cold_idx = np.nonzero(cold_mask)[0].astype(np.int64)
            base = {
                "prompt_idx": prompt_idx,
                "prompt": prompt_name,
                "layer": layer_id,
                "head": head_id,
                "qpos": t,
                "query_scale": scale,
                "query_scaling_mode": info["mode"],
                "query_scale_source": info["source"],
                "scaling_maxdiff": info["max_abs_diff"],
            }
            for mode in modes:
                if cold_idx.size:
                    local = partition_groups(mode, keys_vis[cold_idx])
                    groups = [cold_idx[g] for g in local]
                else:
                    groups = []
                stats = summarize_groups(q, keys_vis, values_vis, groups)
                fixed_logmass, fixed_cond = summarize_set(q, keys_vis, values_vis, fixed_idx)
                orders, scores = routing_orders(q, stats, fixed_logmass)
                for routing in routing_names:
                    order = orders[routing]
                    sweep = prefix_sweep(
                        q, stats, fixed_logmass, fixed_cond, order,
                        scores[routing][order], n_visible, fixed_count,
                    )
                    rec = _record_from_sweep(base, sweep)
                    rec["group_mode"] = mode
                    rec["routing"] = routing
                    records.append(rec)
    return records, scaling


def run_tasks(files: Sequence[pathlib.Path], args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = []
    for prompt_index, path in enumerate(files):
        with np.load(path, allow_pickle=False) as data:
            n_layers = int(np.asarray(data["keys"]).shape[0])
        for layer_pos in range(n_layers):
            tasks.append((
                str(path), int(prompt_index), layer_pos, int(args.max_heads),
                int(args.recent_window), int(args.sink_tokens),
                tuple(args.group_modes), tuple(ROUTINGS),
            ))
    workers = max(1, int(args.workers))
    if workers == 1 or len(tasks) == 1:
        results = [process_layer_task(t) for t in tasks]
    else:
        method = "fork" if sys.platform.startswith("linux") else "spawn"
        try:
            ctx = multiprocessing.get_context(method)
        except ValueError:
            ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            results = pool.map(process_layer_task, tasks, chunksize=1)
    records: list[dict[str, Any]] = []
    scaling: list[dict[str, Any]] = []
    for recs, info in results:
        records.extend(recs)
        scaling.extend(info)
    records.sort(key=lambda r: (
        r["prompt_idx"], r["layer"], r["head"], r["qpos"],
        r["group_mode"], r["routing"],
    ))
    return records, scaling


# ---------------------------------------------------------------------------
# Evaluation


def _group_records(
    records: Sequence[dict[str, Any]], modes: Sequence[str]
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    out: dict[str, dict[str, list[dict[str, Any]]]] = {m: {} for m in modes}
    for rec in records:
        out[rec["group_mode"]].setdefault(rec["routing"], []).append(rec)
    return out


def _safe_rules(
    records: Sequence[dict[str, Any]], metric: str
) -> dict[str, RuleCurves]:
    return {
        bound: safe_rule_curves(records, bound, metric)
        for bound in ("ball", "box")
    }


def _rule_entry(
    point: dict[str, Any],
    boot: np.ndarray,
    fixed_point: dict[str, Any],
    fixed_boot: np.ndarray,
    mass_point: dict[str, Any],
    mass_boot: np.ndarray,
    **extra: Any,
) -> dict[str, Any]:
    kv = float(point["kv"])
    fkv = float(fixed_point["kv"])
    mkv = float(mass_point["kv"])
    entry = {
        "kv_frac": kv,
        "err": float(point["err"]),
        "target_met": bool(point.get("target_met", False)),
        "change_vs_fixed": change_point(kv, fkv),
        "ci95_change_vs_fixed": change_ci(boot, fixed_boot),
        "change_vs_fixed_mass_bound": change_point(kv, mkv),
        "ci95_change_vs_fixed_mass_bound": change_ci(boot, mass_boot),
    }
    for k in (
        "status", "bracket_err", "bracket_kv", "bracket_param",
        "frontier_points", "dropped_points", "param", "param_repr",
    ):
        if k in point:
            entry[k] = point[k]
    entry.update(extra)
    if "param" in entry and "param_repr" not in entry:
        entry["param_repr"] = _param_repr(entry.get("param"))
    return entry


def _pick_entry(
    kv_vec: np.ndarray,
    err_vec: np.ndarray,
    prompt_idx_test: np.ndarray,
    n_test_prompts: int,
    counts: np.ndarray,
    fixed_point: dict[str, Any],
    fixed_boot: np.ndarray,
    mass_point: dict[str, Any],
    mass_boot: np.ndarray,
    **extra: Any,
) -> dict[str, Any]:
    kv = float(np.asarray(kv_vec, dtype=np.float64).mean())
    err = float(np.asarray(err_vec, dtype=np.float64).mean())
    boot, _ = boot_pick_vectors(kv_vec, err_vec, prompt_idx_test, n_test_prompts, counts)
    point = {"kv": kv, "err": err, "target_met": bool(err <= extra.get("target", err) + 1e-12)}
    return _rule_entry(
        point, boot, fixed_point, fixed_boot, mass_point, mass_boot, **extra
    )


def _oracle_matrices(records: Sequence[dict[str, Any]], metric: str) -> tuple[np.ndarray, np.ndarray]:
    err, lengths = _pad_last(records, metric)
    kv, _ = _pad_last(records, "kv_frac")
    return err, kv


def evaluate(
    records: Sequence[dict[str, Any]],
    modes: Sequence[str],
    targets: Sequence[float],
    n_val: int,
    n_test_prompts: int,
    counts: np.ndarray,
    boot: int,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Main equal-error evaluation on the held-out test prompts."""
    grouped = _group_records(records, modes)
    results: dict[str, Any] = {m: {f"{t:.2f}": {} for t in targets}
                               for m in ("rel_err", "missed_mass")}
    breakdown: dict[str, Any] = {m: {f"{t:.2f}": {} for t in targets}
                                 for m in ("rel_err", "missed_mass")}
    csv_rows: list[dict[str, Any]] = []
    tuning_available = n_val > 0 and n_test_prompts > 0

    for mode in modes:
        by_routing = grouped.get(mode, {})
        if "mass_bound" not in by_routing:
            continue
        mb_records = by_routing["mass_bound"]
        mb_fixed = fixed_rule_curves(mb_records)
        for routing in ROUTINGS:
            recs = by_routing.get(routing)
            if not recs:
                continue
            n = len(recs)
            pid_all = prompt_ids(recs)
            val_mask = pid_all < n_val
            test_mask = ~val_mask
            if not test_mask.any():
                continue
            test_recs = [rec for rec, keep in zip(recs, test_mask) if keep]
            test_pid = prompt_ids(test_recs)
            # compact test prompt ids are exactly 0..n_test-1 for sorted prompts
            test_pid_compact = test_pid - int(test_pid.min()) if test_pid.size else test_pid

            rules: dict[str, RuleCurves] = {"fixed": fixed_rule_curves(recs)}
            for pat in (1, 2, 3):
                rules[f"patience_out_p{pat}"] = patience_rule_curves(recs, "step_out_delta", pat)
                rules[f"patience_mass_p{pat}"] = patience_rule_curves(recs, "step_mass_gain", pat)
            rules["score_gap"] = score_gap_rule_curves(recs)

            mb_mask = prompt_ids(mb_records) >= n_val

            for metric in ("rel_err", "missed_mass"):
                safe = _safe_rules(recs, metric)
                fixed_curve_all = rules["fixed"].curves[metric]
                fixed_curve = fixed_curve_all.subset(test_mask)
                fixed_boot_by_t = boot_kv_targets(fixed_curve, targets, counts)
                fixed_point_by_t = {float(t): point_curve_stats(fixed_curve, float(t))
                                    for t in targets}

                mb_curve = mb_fixed.curves[metric].subset(mb_mask)
                mb_boot_by_t = boot_kv_targets(mb_curve, targets, counts)
                mb_point_by_t = {float(t): point_curve_stats(mb_curve, float(t))
                                 for t in targets}

                # oracle picks are solved on the test prompts only
                oracle_err, oracle_kv = _oracle_matrices(test_recs, metric)
                oracle_picks: dict[float, tuple[np.ndarray, float, float, bool]] = {}
                for t in targets:
                    oracle_picks[float(t)] = oracle_pick(oracle_err, oracle_kv, float(t))
                # key-rule curves for the breakdown
                key_curves: dict[str, Curve] = {
                    "fixed": fixed_curve,
                    "score_gap": rules["score_gap"].curves[metric].subset(test_mask),
                    "patience_out_p2": rules["patience_out_p2"].curves[metric].subset(test_mask),
                    "patience_mass_p2": rules["patience_mass_p2"].curves[metric].subset(test_mask),
                    safe_rule_name(metric, "ball"): safe["ball"].curves[metric].subset(test_mask),
                    safe_rule_name(metric, "box"): safe["box"].curves[metric].subset(test_mask),
                }

                for t in targets:
                    t = float(t)
                    key = f"{t:.2f}"
                    fixed_point = fixed_point_by_t[t]
                    fixed_boot = fixed_boot_by_t[t]
                    mass_point = mb_point_by_t[t]
                    mass_boot = mb_boot_by_t[t]
                    block: dict[str, Any] = {}
                    block["fixed"] = _rule_entry(
                        fixed_point, fixed_boot, fixed_point, fixed_boot,
                        mass_point, mass_boot,
                        param_kind="cold_groups_interpolated",
                    )

                    # ---- curve rules -------------------------------------------------
                    for rule_name, rc in rules.items():
                        if rule_name == "fixed":
                            continue
                        curve_all = rc.curves.get(metric)
                        if curve_all is None:
                            continue
                        curve_test = curve_all.subset(test_mask)
                        point = point_curve_stats(curve_test, t)
                        boot_vec = boot_kv_targets(curve_test, [t], counts)[t]
                        block[rule_name] = _rule_entry(
                            point, boot_vec, fixed_point, fixed_boot,
                            mass_point, mass_boot,
                            param_kind="threshold_interpolated",
                        )
                        # deployable: threshold tuned on the validation prompts
                        if tuning_available:
                            col, tune = select_tuned_column(curve_all, t, val_mask)
                            kv_vec = curve_all.kv[test_mask, col]
                            err_vec = curve_all.err[test_mask, col]
                            entry = _pick_entry(
                                kv_vec, err_vec, test_pid_compact, n_test_prompts, counts,
                                fixed_point, fixed_boot, mass_point, mass_boot,
                                param=float(curve_all.params[col]),
                                param_kind="threshold_tuned",
                                param_repr=_param_repr(float(curve_all.params[col])),
                                val_err=tune["val_err"], val_kv_frac=tune["val_kv"],
                                val_target_met=tune["target_met"],
                                test_target_met=bool(float(err_vec.mean()) <= t + 1e-12),
                                target=t,
                            )
                            if rule_name.startswith(("mass_safe", "rel_safe")):
                                entry["certified"] = bool(float(curve_all.params[col]) <= t + 1e-12)
                            block[f"{rule_name}_tuned"] = entry

                    # ---- safe rules --------------------------------------------------
                    for bound in ("ball", "box"):
                        rc = safe[bound]
                        safe_name = safe_rule_name(metric, bound)
                        curve_test = rc.curves[metric].subset(test_mask)
                        point = point_curve_stats(curve_test, t)
                        boot_vec = boot_kv_targets(curve_test, [t], counts)[t]
                        safe_entry = _rule_entry(
                            point, boot_vec, fixed_point, fixed_boot,
                            mass_point, mass_boot,
                            param_kind="threshold_interpolated",
                        )
                        safe_entry["certified"] = bool(
                            safe_entry.get("param") is not None
                            and float(safe_entry["param"]) <= t + 1e-12
                        )
                        block[safe_name] = safe_entry
                        if tuning_available:
                            # tune on validation, not test: use the full safe curve
                            col_t, tune_t = select_tuned_column(rc.curves[metric], t, val_mask)
                            kv_t = rc.curves[metric].kv[test_mask, col_t]
                            err_t = rc.curves[metric].err[test_mask, col_t]
                            entry_t = _pick_entry(
                                kv_t, err_t, test_pid_compact, n_test_prompts, counts,
                                fixed_point, fixed_boot, mass_point, mass_boot,
                                param=float(rc.params[col_t]),
                                param_kind="threshold_tuned",
                                param_repr=_param_repr(float(rc.params[col_t])),
                                val_err=tune_t["val_err"], val_kv_frac=tune_t["val_kv"],
                                val_target_met=tune_t["target_met"],
                                test_target_met=bool(float(err_t.mean()) <= t + 1e-12),
                                certified=bool(float(rc.params[col_t]) <= t + 1e-12),
                                target=t,
                            )
                            block[f"{safe_name}_tuned"] = entry_t
                        # exact certificate at the target itself
                        pidx = safe_stop_indices(test_recs, bound, metric, t)
                        kv_vec = np.asarray([rec["kv_frac"][int(p)] for rec, p in zip(test_recs, pidx)])
                        err_vec = np.asarray([rec[metric][int(p)] for rec, p in zip(test_recs, pidx)])
                        entry = _pick_entry(
                            kv_vec, err_vec, test_pid_compact, n_test_prompts, counts,
                            fixed_point, fixed_boot, mass_point, mass_boot,
                            param=t, param_kind="certificate_target",
                            guaranteed=True, certified=True, target=t,
                            achieved_err=float(err_vec.mean()),
                            target_met=bool(float(err_vec.mean()) <= t + 1e-12),
                        )
                        entry["equal_error_kv_frac"] = safe_entry["kv_frac"]
                        entry["equal_error_err"] = safe_entry["err"]
                        entry["equal_error_param"] = safe_entry.get("param")
                        safe_entry["certified_target_kv_frac"] = entry["kv_frac"]
                        safe_entry["certified_target_err"] = entry["err"]
                        safe_entry["certified_target_param"] = t
                        block[f"{safe_name}_guaranteed"] = entry

                    # ---- oracle ------------------------------------------------------
                    picks, lam, achieved, met = oracle_picks[t]
                    rows = np.arange(len(test_recs))
                    kv_vec = oracle_kv[rows, picks]
                    err_vec = oracle_err[rows, picks]
                    block["oracle"] = _pick_entry(
                        kv_vec, err_vec, test_pid_compact, n_test_prompts, counts,
                        fixed_point, fixed_boot, mass_point, mass_boot,
                        param=float(lam), param_kind="lambda",
                        param_repr=_param_repr(float(lam)),
                        target=t, achieved_err=float(achieved),
                        err_gap=float(achieved - t), target_met=bool(met),
                    )

                    results[metric][key].setdefault(mode, {})[routing] = block

                    # ---- breakdown ---------------------------------------------------
                    key_oracle = {
                        "kv": kv_vec, "err": err_vec,
                    }
                    safe_guaranteed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    for bound in ("ball", "box"):
                        p_s = safe_stop_indices(test_recs, bound, metric, t)
                        safe_guaranteed[bound] = (
                            np.asarray([rec["kv_frac"][int(pp)] for rec, pp in zip(test_recs, p_s)]),
                            np.asarray([rec[metric][int(pp)] for rec, pp in zip(test_recs, p_s)]),
                        )
                    for grouping, meta_key in (("by_layer", "layer"), ("by_head", "head")):
                        gblock: dict[str, Any] = {}
                        values = sorted({int(rec[meta_key]) for rec in test_recs})
                        for value in values:
                            sub_mask = np.asarray([int(rec[meta_key]) == value for rec in test_recs])
                            if not sub_mask.any():
                                continue
                            fixed_sub = point_curve_stats(fixed_curve, t, sub_mask)
                            sub: dict[str, Any] = {}
                            for rule_name, curve in key_curves.items():
                                point = point_curve_stats(curve, t, sub_mask)
                                sub[rule_name] = {
                                    "kv_frac": float(point["kv"]),
                                    "err": float(point["err"]),
                                    "change_vs_fixed": change_point(float(point["kv"]), float(fixed_sub["kv"])),
                                }
                            sub["oracle"] = {
                                "kv_frac": float(key_oracle["kv"][sub_mask].mean()),
                                "err": float(key_oracle["err"][sub_mask].mean()),
                                "change_vs_fixed": change_point(
                                    float(key_oracle["kv"][sub_mask].mean()), float(fixed_sub["kv"])
                                ),
                            }
                            for bound, (kv_g, err_g) in safe_guaranteed.items():
                                sub[f"{safe_rule_name(metric, bound)}_guaranteed"] = {
                                    "kv_frac": float(kv_g[sub_mask].mean()),
                                    "err": float(err_g[sub_mask].mean()),
                                    "change_vs_fixed": change_point(
                                        float(kv_g[sub_mask].mean()), float(fixed_sub["kv"])
                                    ),
                                }
                            gblock[str(value)] = sub
                        breakdown[metric][key].setdefault(mode, {}).setdefault(routing, {})[grouping] = gblock

                    # ---- optional per-query CSV summary ------------------------------
                    csv_rows.extend(_csv_summary_rows(
                        test_recs, rules, safe, test_mask, oracle_picks[t],
                        metric, t, mode, routing, val_mask,
                    ))

    return results, breakdown, csv_rows


def _csv_summary_rows(
    test_recs: Sequence[dict[str, Any]],
    rules: dict[str, RuleCurves],
    safe: dict[str, RuleCurves],
    test_mask: np.ndarray,
    oracle_pick_result: tuple[np.ndarray, float, float, bool],
    metric: str,
    target: float,
    mode: str,
    routing: str,
    val_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """Per-query summary at the deployable target parameter (test set only).

    The JSON summary uses linear interpolation at the exact target mean error.
    This CSV is the per-query view at the loosest parameter meeting the target
    (tuned on validation when available), so its column means need not equal
    the interpolated JSON numbers exactly; ``selected_by`` says which was used.
    """
    rows: list[dict[str, Any]] = []

    def emit(rule: str, pidx: np.ndarray, param: Any, selected_by: str) -> None:
        for rec, p in zip(test_recs, pidx):
            p = int(p)
            rows.append({
                "split": "test",
                "prompt": rec["prompt"],
                "prompt_index": int(rec["prompt_idx"]),
                "layer": int(rec["layer"]),
                "head": int(rec["head"]),
                "qpos": int(rec["qpos"]),
                "group_mode": mode,
                "routing": routing,
                "metric": metric,
                "target": float(target),
                "rule": rule,
                "selected_by": selected_by,
                "param": _param_repr(float(param)) if param is not None else "",
                "kv_frac": float(rec["kv_frac"][p]),
                "err": float(rec[metric][p]),
                "rel_err": float(rec["rel_err"][p]),
                "missed_mass": float(rec["missed_mass"][p]),
                "n_visible": int(rec["n_visible"]),
                "fixed_tokens": int(rec["fixed_count"]),
                "cold_groups": int(rec["G"]),
            })

    def choose(rc: RuleCurves, metric_name: str) -> tuple[int, str]:
        curve = rc.curves[metric_name]
        if val_mask.any():
            col, _ = select_tuned_column(curve, target, val_mask)
            return col, "val_tuned"
        col, _ = select_tuned_column(curve, target, test_mask)
        return col, "test_bracket"

    for rule in (
        "fixed", "patience_out_p2", "patience_mass_p2", "score_gap",
        safe_rule_name(metric, "ball"), safe_rule_name(metric, "box"),
    ):
        if rule == "fixed":
            rc = rules["fixed"]
            col, _ = select_tuned_column(rc.curves[metric], target, test_mask)
            emit(rule, rc.pidx[test_mask, col], float(rc.params[col]), "test_bracket")
            continue
        if rule in rules:
            rc = rules[rule]
            if metric not in rc.curves:
                continue
            col, by = choose(rc, metric)
            emit(rule, rc.pidx[test_mask, col], float(rc.params[col]), by)
        else:
            # safe curves are metric-specific
            bound = rule.split("_")[-1]
            rc = safe[bound]
            if metric not in rc.curves:
                continue
            col, by = choose(rc, metric)
            emit(rule, rc.pidx[test_mask, col], float(rc.params[col]), by)
            p_g = safe_stop_indices(test_recs, bound, metric, target)
            emit(rule + "_guaranteed", p_g, float(target), "certificate_target")

    picks, lam, _achieved, _met = oracle_pick_result
    emit("oracle", picks, float(lam), "oracle_lambda")
    return rows


# ---------------------------------------------------------------------------
# Certificate audit, JSON/CSV output and CLI


def certificate_checks(
    records: Sequence[dict[str, Any]], targets: Sequence[float]
) -> dict[str, Any]:
    """Check every per-step certificate and every target-safe-stop guarantee."""
    missed, lengths = pad_records(records, "missed_mass", fill=0.0)
    rel, _ = pad_records(records, "rel_err", fill=0.0)
    out_err, _ = pad_records(records, "out_err", fill=0.0)
    onorm, _ = pad_records(records, "o_norm", fill=0.0)
    mass_ball, _ = pad_records(records, "mass_ub_ball", fill=0.0)
    mass_box, _ = pad_records(records, "mass_ub_box", fill=0.0)
    out_ball, _ = pad_records(records, "out_ub_ball", fill=0.0)
    out_box, _ = pad_records(records, "out_ub_box", fill=0.0)
    width = missed.shape[1]
    valid = np.arange(width)[None, :] <= lengths[:, None]

    tol_mass = 1e-5
    tol_out = 1e-4
    tol_guarantee = 1e-9

    def audit(actual: np.ndarray, bound: np.ndarray, tol: float) -> tuple[int, float]:
        excess = np.where(valid, actual - bound - tol, -np.inf)
        return int((excess > 0).sum()), float(max(0.0, excess.max())) if excess.size else 0.0

    violations: dict[str, Any] = {}
    violations["mass_ub_ball"], mx_mass_ball = audit(missed, mass_ball, tol_mass)
    violations["mass_ub_box"], mx_mass_box = audit(missed, mass_box, tol_mass)
    violations["out_ub_ball"], mx_out_ball = audit(out_err, out_ball, tol_out)
    violations["out_ub_box"], mx_out_box = audit(out_err, out_box, tol_out)

    rows = np.arange(len(records))
    max_safe_excess = 0.0
    for t in targets:
        t = float(t)
        p = mass_safe_stops(mass_ball, lengths, t)
        got = missed[rows, p]
        excess = float(max(0.0, (got - t - tol_guarantee).max())) if got.size else 0.0
        violations["mass_safe_ball"] = violations.get("mass_safe_ball", 0) + int(
            (got > t + tol_guarantee).sum()
        )
        max_safe_excess = max(max_safe_excess, excess)

        p = mass_safe_stops(mass_box, lengths, t)
        got = missed[rows, p]
        excess = float(max(0.0, (got - t - tol_guarantee).max())) if got.size else 0.0
        violations["mass_safe_box"] = violations.get("mass_safe_box", 0) + int(
            (got > t + tol_guarantee).sum()
        )
        max_safe_excess = max(max_safe_excess, excess)

        p = rel_safe_stops(out_ball, onorm, lengths, t)
        got = rel[rows, p]
        excess = float(max(0.0, (got - t - tol_guarantee).max())) if got.size else 0.0
        violations["rel_safe_ball"] = violations.get("rel_safe_ball", 0) + int(
            (got > t + tol_guarantee).sum()
        )
        max_safe_excess = max(max_safe_excess, excess)

        p = rel_safe_stops(out_box, onorm, lengths, t)
        got = rel[rows, p]
        excess = float(max(0.0, (got - t - tol_guarantee).max())) if got.size else 0.0
        violations["rel_safe_box"] = violations.get("rel_safe_box", 0) + int(
            (got > t + tol_guarantee).sum()
        )
        max_safe_excess = max(max_safe_excess, excess)

    total = int(sum(v for k, v in violations.items() if k != "max_excess"))
    return {
        "config": {
            "mass_tolerance": tol_mass,
            "output_tolerance": tol_out,
            "guarantee_tolerance": tol_guarantee,
        },
        # ``run`` audits every produced record, val and test alike.
        "scope": "val_and_test",
        "records_checked": len(records),
        "steps_checked": int((lengths + 1).sum()),
        "violations": violations,
        "total_violations": total,
        "max_excess": {
            "mass_ub_ball": mx_mass_ball,
            "mass_ub_box": mx_mass_box,
            "out_ub_ball": mx_out_ball,
            "out_ub_box": mx_out_box,
            "safe_guarantee": max_safe_excess,
        },
    }


def method_roles() -> dict[str, str]:
    """Honest role labels for every key that can appear in ``results``.

    Bare ``patience_*``/``score_gap``/``*_safe_*`` entries are equal-error curve
    readings: their threshold is interpolated on the *test* frontier so the mean
    error matches the target exactly (the same equal-recall reading
    ``ivf_tune`` uses).  They are therefore oracle-threshold curves, not online
    methods.  Only ``*_tuned`` picks a threshold on the validation prompts and
    can be deployed; ``*_guaranteed`` evaluates the certificate at the target
    itself; ``fixed`` is the no-adaptivity baseline; ``oracle`` solves the
    Lagrangian budget problem per query as a stopping ceiling.
    """
    roles: dict[str, str] = {
        "fixed": "fixed_baseline",
        "oracle": "oracle_stopping_ceiling",
    }
    curve_rules = {"score_gap": "equal_error_curve_score_gap"}
    for pat in (1, 2, 3):
        curve_rules[f"patience_out_p{pat}"] = "equal_error_curve_patience"
        curve_rules[f"patience_mass_p{pat}"] = "equal_error_curve_patience"
    for metric in ("missed_mass", "rel_err"):
        for bound in ("ball", "box"):
            curve_rules[safe_rule_name(metric, bound)] = "equal_error_curve_safe_stop"
    for name, role in curve_rules.items():
        roles[name] = role
        roles[f"{name}_tuned"] = "deployable_val_tuned"
        if name.endswith(("_ball", "_box")):
            roles[f"{name}_guaranteed"] = "certified_exact_stop"
    return roles


def peak_rss_mb() -> float:
    try:
        self_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        value = max(self_rss, child_rss)
    except Exception:
        return float("nan")
    if sys.platform == "darwin":
        return float(value) / (1024.0 * 1024.0)
    return float(value) / 1024.0


def git_commit() -> str:
    root = pathlib.Path(__file__).resolve().parents[1]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    return obj


def write_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(obj), handle, indent=1, sort_keys=False)
        handle.write("\n")


CSV_FIELDS = [
    "split", "prompt", "prompt_index", "layer", "head", "qpos",
    "group_mode", "routing", "metric", "target", "rule", "selected_by",
    "param", "kv_frac", "err", "rel_err", "missed_mass",
    "n_visible", "fixed_tokens", "cold_groups",
]


def write_csv(path: pathlib.Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def split_prompts(n_prompts: int, val_fraction: float) -> tuple[int, int]:
    """First ``n_val`` sorted prompts tune, the rest are held out."""
    if n_prompts <= 1:
        return 0, n_prompts
    vf = min(1.0, max(0.0, float(val_fraction)))
    n_val = int(math.floor(vf * n_prompts))
    if vf > 0.0:
        n_val = max(1, n_val)
    n_val = min(n_val, n_prompts - 1)
    return n_val, n_prompts - n_val


def discover_files(input_dir: pathlib.Path) -> list[pathlib.Path]:
    files = sorted(input_dir.glob("*.npz"))
    if not files:
        files = sorted(input_dir.rglob("*.npz"))
    return files


def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    input_dir = pathlib.Path(args.input)
    files = discover_files(input_dir)
    if not files:
        raise SystemExit(f"no .npz files under {input_dir}")
    if args.max_prompts and args.max_prompts > 0:
        files = files[: int(args.max_prompts)]
    n_prompts = len(files)
    n_val, n_test = split_prompts(n_prompts, float(args.val_fraction))
    counts = boot_counts(n_test, int(args.boot), int(args.seed))

    print(f"P-STOP: {n_prompts} prompts ({n_val} val / {n_test} test), "
          f"groups={','.join(args.group_modes)}, workers={args.workers}")
    records, scaling = run_tasks(files, args)
    if not records:
        raise SystemExit("no query records were produced")
    seen_prompts = {int(r["prompt_idx"]) for r in records}
    missing_prompts = sorted(set(range(n_prompts)) - seen_prompts)
    if missing_prompts:
        raise SystemExit(
            "no query records for prompt indices "
            f"{missing_prompts}; the prompt-clustered bootstrap needs every prompt"
        )
    cert = certificate_checks(records, args.targets)
    results, breakdown, csv_rows = evaluate(
        records, args.group_modes, args.targets, n_val, n_test, counts, int(args.boot)
    )

    modes = sorted({str(r["query_scaling_mode"]) for r in records})
    scaling_summary = {
        "modes": modes,
        "query_scales": sorted({round(float(r["query_scale"]), 12) for r in records}),
        "sources": sorted({str(r.get("query_scale_source", "unknown")) for r in records}),
        "max_abs_diff": max((s["max_abs_diff"] for s in scaling), default=float("nan")),
        "checked_heads": len(scaling),
        "ambiguous_heads": int(sum(1 for s in scaling if s["ambiguous"])),
        "worst": sorted(scaling, key=lambda s: s["max_abs_diff"], reverse=True)[:8],
        "note": ("queries are multiplied by 1/sqrt(d) before q @ K^T"
                 if modes == ["scaled"] else
                 "queries are used unscaled (they already include the attention scale)"
                 if modes == ["raw"] else
                 "mixed or custom per-head query scales; the numeric query_scale "
                 "and the string query_scaling_mode are stored on every record"),
    }
    layers = sorted({int(r["layer"]) for r in records})
    heads = sorted({int(r["head"]) for r in records})
    n_query_records = len({
        (int(r["prompt_idx"]), int(r["layer"]), int(r["head"]), int(r["qpos"]))
        for r in records
    })
    out = {
        "schema": "kv-gap/stop-attention-v1",
        "git_commit": git_commit(),
        "seed": int(args.seed),
        "boot": int(args.boot),
        "runtime_sec": time.perf_counter() - t0,
        "peak_rss_mb": peak_rss_mb(),
        "config": {
            **vars(args),
            "group_modes": list(args.group_modes),
            "targets": list(args.targets),
            "routings": list(ROUTINGS),
        },
        "targets": [float(t) for t in args.targets],
        "routings": list(ROUTINGS),
        "routing_tags": dict(ROUTING_TAGS),
        "method_roles": method_roles(),
        "notes": {
            "primary_metric": "rel_err",
            "secondary_metric": "missed_mass (exact total-variation error)",
            "safe_rules": ("mass_safe_* bounds the missed attention mass and "
                           "rel_safe_* bounds the relative output error; both bare "
                           "readings are equal_error_curve_safe_stop (threshold "
                           "interpolated on the test frontier), while *_guaranteed "
                           "evaluates the certificate at the target itself"),
            "oracle_routing": "oracle_order routing uses exact attention mass",
            "change_columns": ("change_vs_fixed uses the same routing order; "
                               "change_vs_fixed_mass_bound uses fixed with mass_bound routing"),
            "bootstrap": ("prompt-clustered multinomial over held-out test prompts; "
                          "the same resample matrix is paired across every method. "
                          "Exact equal-error reads use the first frontier column "
                          "with mean error >= target (searchsorted 'left'), the "
                          "same convention as interp_frontier"),
            "split": ("first n_val sorted prompts tune _tuned thresholds and are "
                      "not reported; all reported results and CIs use the remaining "
                      "test prompts. fixed is fixed_baseline, oracle is "
                      "oracle_stopping_ceiling, *_tuned is deployable_val_tuned, "
                      "*_guaranteed is certified_exact_stop. The bare "
                      "patience_*/score_gap/*_safe_* entries are "
                      "equal_error_curve_* readings: their threshold is "
                      "interpolated on the test frontier until the mean error "
                      "equals the target exactly, mirroring ivf_tune's "
                      "equal-recall reading. They are oracle-threshold curves, "
                      "not online methods, and must not be read as deployable."),
        },
        "input": {
            "dir": str(input_dir),
            "n_files": n_prompts,
            "n_prompts": n_prompts,
            "prompts": [p.stem for p in files],
            "val_prompts": [p.stem for p in files[:n_val]],
            "test_prompts": [p.stem for p in files[n_val:]],
            "n_val": n_val,
            "n_test": n_test,
            "val_fraction": float(args.val_fraction),
            "n_records": len(records),
            "n_query_records": n_query_records,
            "layers": layers,
            "heads": heads,
            "group_modes": list(args.group_modes),
            "recent_window": int(args.recent_window),
            "sink_tokens": int(args.sink_tokens),
        },
        "scaling": scaling_summary,
        "cert_violations": cert,
        "results": results,
        "breakdown": breakdown,
    }
    write_json(pathlib.Path(args.output), out)
    if args.csv:
        write_csv(pathlib.Path(args.csv), csv_rows)
        print(f"wrote {len(csv_rows)} per-query CSV rows to {args.csv}")

    total = cert["total_violations"]
    print(f"certificate violations: {total} (steps checked: {cert['steps_checked']})")
    if total:
        for name, count in cert["violations"].items():
            if count:
                print(f"  {name}: {count}")
    probe = results.get("rel_err", {}).get(f"{float(args.targets[0]):.2f}", {}).get(
        args.group_modes[0], {}
    ).get("mass_bound", {})
    if probe:
        bits = []
        for name in ("fixed", "oracle", "patience_mass_p2", safe_rule_name("rel_err", "ball")):
            if name in probe:
                bits.append(f"{name} kv={probe[name]['kv_frac']:.3f} err={probe[name]['err']:.4f}")
        print("  " + " | ".join(bits))
    print(f"wrote {args.output} in {out['runtime_sec']:.1f}s")
    if total:
        raise SystemExit(1)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="P-STOP: adaptive KV fetch stopping on attention .npz dumps"
    )
    parser.add_argument("--input", required=True, help="directory of prompt .npz files")
    parser.add_argument("--output", required=True, help="summary JSON path")
    parser.add_argument("--csv", default=None, help="optional per-query summary CSV")
    parser.add_argument(
        "--groups", default="block16,block32,kmeans16",
        help="comma-separated blockN / kmeansN group modes",
    )
    parser.add_argument("--recent-window", type=int, default=8,
                        help="recent tokens always fetched (0 means just the current token)")
    parser.add_argument("--sink-tokens", type=int, default=0,
                        help="leading sink tokens always fetched")
    parser.add_argument("--targets", default="0.05,0.10,0.20",
                        help="relative-error and missed-mass targets")
    parser.add_argument("--val-fraction", type=float, default=0.5,
                        help="fraction of sorted prompts used to tune _tuned thresholds")
    parser.add_argument("--max-prompts", type=int, default=0)
    parser.add_argument("--max-heads", type=int, default=0)
    parser.add_argument("--workers", type=int,
                        default=min(12, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boot", type=int, default=2000)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.recent_window < 0:
        parser.error("--recent-window must be non-negative")
    if args.sink_tokens < 0:
        parser.error("--sink-tokens must be non-negative")
    if not (0.0 <= args.val_fraction <= 1.0):
        parser.error("--val-fraction must be in [0, 1]")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.boot < 0:
        parser.error("--boot must be non-negative")
    try:
        args.group_modes = parse_group_modes(args.groups)
    except ValueError as exc:
        parser.error(str(exc))
    targets = []
    for raw in str(args.targets).split(","):
        if raw.strip():
            value = float(raw)
            if not (0.0 <= value <= 1.0):
                parser.error("targets must lie in [0, 1]")
            targets.append(value)
    if not targets:
        parser.error("at least one target is required")
    args.targets = targets
    run(args)


if __name__ == "__main__":
    main()
