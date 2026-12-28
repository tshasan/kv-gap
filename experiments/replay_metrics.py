#!/usr/bin/env python3
"""Replay KV-cache eviction and merging on collected attention tensors.

Input is a directory of `.npz` files written by `collect_attention.py`.  The
core functions operate on plain Python lists, so the directional check in
`checks/check_replay_metrics.py` runs without numpy or torch.

Methods compared per head and query:

* cumulative-attention eviction (H2O-style history scores; strictly prior rows)
* observation-window eviction (SnapKV-style; strictly prior window plus a
  recent-token reserve)
* oracle eviction (current query row; query-aware ceiling, not online)
* merging without the count bias (online)
* merging with `log |C|` (online)
* merging with exact conditional values (`merge_bias_exactval`; an offline
  weight-only diagnostic, not an online compressed cache method)
* `evict_window_merge_rem`: exact recent/top-window slots plus log-biased
  merged clusters for the remainder, at the same total slot budget
* certified fallback (exact attention when the TV certificate fails)

TV for merging is cluster-level; TV for eviction is token-level.  Output error
is in value space and is comparable across methods.  The JSON summary labels
both and assigns each method a role; the CSV keeps every per-query record.
It also carries per-head/per-layer means and run metadata (wall-clock, peak
RSS, git commit, seed).

Only `certified@*` methods are marked `"certified": true` in the JSON
summary; `evict_*`, `merge_*`, and `evict_window_merge_rem` carry
`"certified": false` with `tv_bound`/`out_bound`/`violations` set to `None`,
so an uncertified method can never be read as "0 violations".  The CSV keeps
the raw numeric per-record bounds for diagnostics.

The query scale is `meta["query_scale"]` when present and
`1/sqrt(head_dim)` otherwise, unless `meta["queries_are_scaled"]` says the
saved queries already carry it.  Soft-capped or sliding-window metadata is
rejected, and every replayed head checks its recomputed softmax against the
stored attention row.

Example:

    .venv/bin/python experiments/replay_metrics.py \
        --input experiments/results/attention/gpt2 \
        --output experiments/results/replay_gpt2.json \
        --budgets 0.15,0.25 --targets 0.1,0.2,0.5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time
from typing import Mapping, Sequence

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import certified_kv as CK


# Stored attention is compared against a recomputed softmax row; anything above
# this tolerance means the replay and the collector disagree about scaling.
PARITY_TOLERANCE = 2e-3


# ---------------------------------------------------------------------------
# Query scaling and stored-attention parity


def attention_geometry(
    meta: Mapping[str, object] | None,
    head_dim: int,
    *,
    query_scale: float | None = None,
    queries_are_scaled: bool | None = None,
) -> dict[str, object]:
    """Resolve the softmax query scale for one saved prompt file.

    Order: explicit override, then `meta["query_scale"]`, then
    `1 / sqrt(head_dim)`.  `meta["queries_are_scaled"]` says whether the saved
    query rows already carry that scale.

    Soft-capped or sliding-window attention is not modelled by the unweighted
    dot-product replay, so those metadata raise a `ValueError` instead of
    letting `evict_oracle` silently disagree with the recomputed softmax.
    """
    meta = {} if meta is None else dict(meta)
    unsupported = []
    if meta.get("attn_logit_softcapping") is not None:
        unsupported.append(
            f"attn_logit_softcapping={meta['attn_logit_softcapping']!r}"
        )
    if meta.get("sliding_window") is not None:
        unsupported.append(f"sliding_window={meta['sliding_window']!r}")
    if unsupported:
        raise ValueError(
            "unsupported attention metadata for unweighted dot-product replay: "
            + ", ".join(unsupported)
            + "; soft-capped or sliding-window attention is not modelled, so "
            "the stored attention rows cannot be replayed faithfully"
        )
    if query_scale is not None:
        scale = float(query_scale)
        source = "override"
    elif meta.get("query_scale") is not None:
        scale = float(meta["query_scale"])
        source = "meta.query_scale"
    else:
        scale = 1.0 / math.sqrt(float(head_dim))
        source = "1/sqrt(head_dim)"
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"query scale must be positive and finite, got {scale!r}")
    if queries_are_scaled is None:
        already_scaled = bool(meta.get("queries_are_scaled", False))
    else:
        already_scaled = bool(queries_are_scaled)
    return {
        "query_scale": scale,
        "scale_source": source,
        "queries_are_scaled": already_scaled,
        "head_dim": int(head_dim),
    }


def effective_query(
    query: Sequence[float], geometry: Mapping[str, object]
) -> list[float]:
    """Apply the resolved query scale unless the saved queries already have it."""
    if geometry.get("queries_are_scaled"):
        return [float(x) for x in query]
    scale = float(geometry["query_scale"])
    return [float(x) * scale for x in query]


def softmax_parity_max_abs_diff(
    keys: Sequence[Sequence[float]],
    query: Sequence[float],
    attn_row: Sequence[float],
    geometry: Mapping[str, object],
    *,
    visible: int | None = None,
) -> float:
    """Max |recomputed softmax - stored attention| on the visible prefix.

    The stored row is renormalized over the visible prefix, so a collector
    that writes a full-length row with zeros after the query position and a
    synthetic row that assigns mass to future keys are both handled.
    """
    n_visible = len(keys) if visible is None else min(int(visible), len(keys))
    if n_visible <= 0:
        raise ValueError("parity check needs at least one visible key")
    q = effective_query(query, geometry)
    weights = CK.softmax([CK.dot(q, keys[i]) for i in range(n_visible)])
    if len(attn_row) < n_visible:
        raise ValueError(
            f"stored attention row is shorter than the visible prefix "
            f"({len(attn_row)} < {n_visible})"
        )
    stored = [float(x) for x in attn_row[:n_visible]]
    mass = sum(stored)
    if mass <= 0.0:
        raise ValueError("stored attention row has no mass on the visible prefix")
    return max(abs(a - b / mass) for a, b in zip(weights, stored))


def verify_query_parity(
    keys: Sequence[Sequence[float]],
    queries: Sequence[Sequence[float]],
    attn: Sequence[Sequence[float]],
    qpos: Sequence[int],
    geometry: Mapping[str, object],
    *,
    row: int = 0,
    tolerance: float = PARITY_TOLERANCE,
) -> dict[str, object]:
    """Raise unless the recomputed softmax matches the stored attention row."""
    row = int(row)
    if not queries:
        raise ValueError("parity check needs at least one saved query")
    if not 0 <= row < len(queries):
        raise ValueError(f"parity row {row} is out of range for {len(queries)} queries")
    t = int(qpos[row])
    visible = min(t + 1, len(keys))
    diff = softmax_parity_max_abs_diff(
        keys, queries[row], attn[row], geometry, visible=visible
    )
    if diff > tolerance:
        raise ValueError(
            f"recomputed softmax disagrees with stored attn at row {row} "
            f"(qpos={t}, visible={visible}): max_abs_diff={diff:.3g} > "
            f"tolerance={tolerance:g}, query_scale={geometry['query_scale']!r} "
            f"from {geometry['scale_source']}, "
            f"queries_are_scaled={geometry['queries_are_scaled']}; pass the "
            "collector's query_scale or fix the saved queries before replaying"
        )
    return {
        "row": row,
        "qpos": t,
        "visible": visible,
        "max_abs_diff": diff,
        "tolerance": float(tolerance),
        "query_scale": geometry["query_scale"],
        "scale_source": geometry["scale_source"],
        "queries_are_scaled": geometry["queries_are_scaled"],
    }


# ---------------------------------------------------------------------------
# Core metrics


def _softmax_with_mask(logits: Sequence[float], keep: set[int] | None = None) -> list[float]:
    if keep is not None:
        logits = [x if i in keep else -math.inf for i, x in enumerate(logits)]
    return CK.softmax(logits)


def _topk(scores: Sequence[float], k: int) -> set[int]:
    k = max(1, min(k, len(scores)))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return set(order[:k])


def _select_with_recent(scores: Sequence[float], visible: int, budget: int,
                        recent_window: int) -> set[int]:
    """Top scores plus a reserve for recent tokens, always including `t`.

    Keeps the most recent `r = min(recent_window, max(1, budget // 2))` tokens
    when `recent_window > 0`; with `recent_window == 0` keeps only `t` itself.
    The remaining slots are filled by the highest-scoring strictly earlier
    tokens.  The result always has `min(budget, visible)` tokens and always
    contains the self-attending token `visible - 1`.
    """
    total = min(max(1, budget), visible)
    if recent_window > 0:
        r = min(recent_window, max(1, total // 2))
    else:
        r = 1
    r = min(r, total)
    keep = set(range(visible - r, visible))
    remaining = total - r
    if remaining > 0:
        candidates = sorted(
            range(0, visible - r),
            key=lambda i: float(scores[i]),
            reverse=True,
        )
        keep.update(candidates[:remaining])
    assert len(keep) == total
    assert visible - 1 in keep
    return keep


def _recent_reserve(budget: int, recent_window: int) -> int:
    """Effective recent-token reserve, matching `_select_with_recent`."""
    total = max(1, budget)
    if recent_window > 0:
        return min(recent_window, max(1, total // 2), total)
    return 1


def _hybrid_budget_split(budget: int, recent_window: int) -> tuple[int, int]:
    """Split an equal total slot budget into exact and merged slots.

    `B_keep + B_merge == B`.  The recent reserve is always exact; the slots
    above it are split about 50/50 between exact window eviction and merged
    remainder clusters.  When the whole budget fits in the recent window (or
    there is only one slot), the split degenerates to pure eviction.
    """
    total = max(1, budget)
    if total <= 1 or (recent_window > 0 and total <= recent_window):
        return total, 0
    reserve = _recent_reserve(total, recent_window)
    keep = min(total, max(1, reserve + (total - reserve) // 2))
    return keep, total - keep


def _hybrid_plan(
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    scores: Sequence[float],
    visible: int,
    budget: int,
    recent_window: int,
    *,
    compress_fn=None,
    refine_steps: int = 2,
):
    """Build the exact/merged hybrid cache for one query.

    Returns `(exact_indices, remainder_cache_or_None, total_slots)`.  The
    remainder cache stores at most `B_merge` clusters, so the realized cache
    never exceeds the shared budget `B = min(max(1, budget), visible)`.
    """
    total = min(max(1, budget), visible)
    keep_budget, merge_budget = _hybrid_budget_split(total, recent_window)
    exact = _select_with_recent(scores, visible, keep_budget, recent_window)
    remainder = [i for i in range(visible) if i not in exact]
    if merge_budget <= 0 or not remainder:
        return exact, None, len(exact)
    compress = compress_fn or CK.compress
    cache = compress(
        [keys[i] for i in remainder],
        [values[i] for i in remainder],
        min(merge_budget, len(remainder)),
        refine_steps=refine_steps,
    )
    return exact, cache, len(exact) + cache.slots


def _hybrid_attention(
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    exact: set[int] | Sequence[int],
    cache: CK.CertifiedKVCache | None,
    q: CK.Vector,
):
    """Attention over exact tokens plus log-count-biased merged clusters."""
    exact_idx = sorted(exact)
    logits = [CK.dot(q, keys[i]) for i in exact_idx]
    value_rows = [values[i] for i in exact_idx]
    if cache is not None:
        logits.extend(
            CK.dot(q, c.rep_key) + math.log(c.count)
            for c in cache.clusters
        )
        value_rows.extend(c.rep_value for c in cache.clusters)
    weights = CK.softmax(logits)
    return weights, _output(weights, value_rows), exact_idx


def _cluster_weights(cache: CK.CertifiedKVCache, q: CK.Vector,
                     *, bias: bool) -> list[float]:
    logits = [
        CK.dot(q, c.rep_key) + (math.log(c.count) if bias else 0.0)
        for c in cache.clusters
    ]
    return CK.softmax(logits)


def _output(weights: Sequence[float], values: Sequence[Sequence[float]],
            indices: Sequence[int] | None = None) -> CK.Vector:
    if indices is None:
        indices = range(len(values))
    dim = len(values[0])
    return tuple(
        sum(w * values[i][j] for w, i in zip(weights, indices))
        for j in range(dim)
    )


def evaluate_head(
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    queries: Sequence[Sequence[float]],
    attn: Sequence[Sequence[float]],
    qpos: Sequence[int],
    *,
    budget_ratio: float,
    targets: Sequence[float],
    prompt_id: str = "",
    layer: int = 0,
    head: int = 0,
    refine_steps: int = 2,
    compress_fn=None,
    recent_window: int = 8,
    cum_attn: Sequence[Sequence[float]] | None = None,
    win_attn: Sequence[Sequence[float]] | None = None,
    meta: Mapping[str, object] | None = None,
    query_scale: float | None = None,
    queries_are_scaled: bool | None = None,
    verify_parity: bool = False,
    parity_tolerance: float = PARITY_TOLERANCE,
) -> list[dict[str, object]]:
    """Evaluate every saved query of one head.

    `attn[r]` is the full attention row for `qpos[r]`; entries after the query
    position are zero.  For each query we rebuild the cache from the visible
    prefix, so no future keys leak into the compression.

    Historical eviction never reads `attn[row]`.  `cum_attn[row]` and
    `win_attn[row]` (when saved by the collector) hold strictly prior attention
    for `qpos[row]`; without them a row is scored only from earlier saved rows.
    Optimized `attn[row]` is used exclusively by the explicitly labeled oracle.

    The query scale comes from `attention_geometry`: `query_scale` override,
    then `meta["query_scale"]`, then `1/sqrt(head_dim)`, and
    `meta["queries_are_scaled"]` says whether the saved queries already carry
    it.  With `verify_parity=True` the first saved row is recomputed from the
    keys and compared against the stored `attn` row, so a scaling mismatch
    raises instead of silently corrupting the oracle.
    """
    if len(keys) != len(values):
        raise ValueError("keys and values must have the same length")
    if len(queries) != len(attn):
        raise ValueError("queries and attn must have the same length")
    if cum_attn is not None and len(cum_attn) != len(queries):
        raise ValueError("cum_attn and queries must have the same length")
    if win_attn is not None and len(win_attn) != len(queries):
        raise ValueError("win_attn and queries must have the same length")
    dim = len(keys[0])
    geometry = attention_geometry(
        meta, dim, query_scale=query_scale,
        queries_are_scaled=queries_are_scaled,
    )
    if verify_parity:
        verify_query_parity(
            keys, queries, attn, qpos, geometry, tolerance=parity_tolerance
        )
    records: list[dict[str, object]] = []

    for row, t_raw in enumerate(qpos):
        t = int(t_raw)
        if t < 0 or t >= len(keys):
            raise ValueError("query position out of range")
        visible = t + 1
        budget = max(1, int(round(budget_ratio * visible)))
        # Effective query for the Lean model (one scale for every method).
        q = tuple(effective_query(queries[row], geometry))
        kv = keys[:visible]
        vv = values[:visible]
        qeff_norm = CK.norm(q)

        exact_weights = CK.softmax([CK.dot(q, k) for k in kv])
        exact_out = _output(exact_weights, vv)

        # --- eviction scores -------------------------------------------------
        # Historical scores are strictly past.  With saved cum/win rows every
        # query is scoreable; otherwise only rows with earlier saved rows are.
        # The oracle is the only method that reads the current query row.
        eviction_sets: dict[str, set[int]] = {}
        if cum_attn is not None:
            eviction_sets["evict_cumulative"] = _select_with_recent(
                cum_attn[row][:visible], visible, budget, recent_window
            )
        elif row > 0:
            n_scores = len(attn[row])
            history = [
                sum(float(attn[prior][i]) for prior in range(row))
                for i in range(n_scores)
            ]
            eviction_sets["evict_cumulative"] = _select_with_recent(
                history[:visible], visible, budget, recent_window
            )
        window_scores = None
        if win_attn is not None:
            window_scores = win_attn[row][:visible]
        elif row > 0:
            window_scores = attn[row - 1][:visible]
        if window_scores is not None:
            eviction_sets["evict_window"] = _select_with_recent(
                window_scores, visible, budget, recent_window
            )
        # Query-aware oracle ceiling, explicitly not an online method.
        eviction_sets["evict_oracle"] = _topk(attn[row][:visible], budget)
        for method, keep in eviction_sets.items():
            w = _softmax_with_mask([CK.dot(q, k) for k in kv], keep)
            out = _output(w, vv)
            records.append({
                "prompt": prompt_id, "layer": layer, "head": head,
                "qpos": t, "budget_ratio": budget_ratio, "method": method,
                "tv": CK.tv_dist(exact_weights, w),
                "out": CK.norm(CK.sub(exact_out, out)),
                "rho": 0.0, "R": qeff_norm, "tv_bound": 0.0,
                "out_bound": 0.0, "violation": 0, "fallback": 0,
                "fetch_fraction": 0.0,
            })

        # Exact window slots plus merged remainder, at the same total budget.
        # Scores never read `attn[row]`, so the current query cannot leak into
        # the slot selection.
        if window_scores is not None:
            exact_idx, rem_cache, _ = _hybrid_plan(
                keys, values, window_scores, visible, budget, recent_window,
                compress_fn=compress_fn, refine_steps=refine_steps,
            )
            hyb_w, hyb_out, exact_idx = _hybrid_attention(
                keys, values, exact_idx, rem_cache, q
            )
            if rem_cache is None:
                # Pure-eviction degeneration: compare token-level distributions
                # on the full visible support, exactly like `evict_window`.
                hyb_full = [0.0] * visible
                for idx, weight in zip(exact_idx, hyb_w):
                    hyb_full[idx] = weight
                hyb_tv = CK.tv_dist(exact_weights, hyb_full)
            else:
                exact_hybrid = [exact_weights[i] for i in exact_idx]
                # The remainder cache members index into the sorted remainder
                # list; recover their global token positions for exact masses.
                remainder = [i for i in range(visible) if i not in set(exact_idx)]
                exact_hybrid.extend(
                    sum(exact_weights[remainder[m]] for m in c.members)
                    for c in rem_cache.clusters
                )
                hyb_tv = CK.tv_dist(exact_hybrid, hyb_w)
            records.append({
                "prompt": prompt_id, "layer": layer, "head": head,
                "qpos": t, "budget_ratio": budget_ratio,
                "method": "evict_window_merge_rem",
                "tv": hyb_tv,
                "out": CK.norm(CK.sub(exact_out, hyb_out)),
                "rho": 0.0 if rem_cache is None else rem_cache.max_key_radius,
                "R": qeff_norm, "tv_bound": 0.0, "out_bound": 0.0,
                "violation": 0, "fallback": 0, "fetch_fraction": 0.0,
            })

        # --- merging ---------------------------------------------------------
        compress = compress_fn or CK.compress
        cache = compress(kv, vv, min(budget, visible), refine_steps=refine_steps)
        # One certificate per query: reused by both merge variants and by the
        # diagnostic below instead of being recomputed inside the hot loop.
        cert = cache.certificate(q)
        exact_mass, exact_means = cache._cluster_exact_stats(q)
        for method, bias in (("merge_nobias", False), ("merge_bias", True)):
            w = _cluster_weights(cache, q, bias=bias)
            out = _output(w, [c.rep_value for c in cache.clusters])
            merge_tv = CK.tv_dist(exact_mass, w)
            merge_out = CK.norm(CK.sub(_output(exact_mass, exact_means), out))
            records.append({
                "prompt": prompt_id, "layer": layer, "head": head,
                "qpos": t, "budget_ratio": budget_ratio, "method": method,
                "tv": merge_tv,
                "out": merge_out,
                "rho": cache.max_key_radius, "R": qeff_norm,
                "tv_bound": cert.tv_bound,
                "out_bound": cert.output_bound,
                "violation": int(
                    merge_tv > cert.tv_bound + 1e-9 or
                    merge_out > cert.output_bound + 1e-9
                ),
                "fallback": 0,
                "fetch_fraction": 0.0,
            })

        # Offline diagnostic only: same clusters and log-count bias, but exact
        # conditional values from the uncompressed cold cache.  This is a
        # weight-only / exact-value diagnostic, not an online compressed method.
        exact_value_cache = CK.CertifiedKVCache(
            clusters=cache.clusters,
            cold_keys=cache.cold_keys,
            cold_values=cache.cold_values,
            value_mode="exact",
        )
        ev_out, ev_w, _ = exact_value_cache.merged_attention(q)
        ev_cert = exact_value_cache.certificate(q)
        ev_tv = CK.tv_dist(exact_mass, ev_w)
        ev_err = CK.norm(CK.sub(exact_out, ev_out))
        records.append({
            "prompt": prompt_id, "layer": layer, "head": head,
            "qpos": t, "budget_ratio": budget_ratio,
            "method": "merge_bias_exactval",
            "tv": ev_tv,
            "out": ev_err,
            "rho": cache.max_key_radius, "R": qeff_norm,
            "tv_bound": ev_cert.tv_bound,
            "out_bound": ev_cert.output_bound,
            "violation": int(
                ev_tv > ev_cert.tv_bound + 1e-9 or
                ev_err > ev_cert.output_bound + 1e-9
            ),
            "fallback": 0,
            "fetch_fraction": 0.0,
        })

        # --- certified fallback at each target ------------------------------
        for target in targets:
            answer = cache.answer(q, target_tv=target)
            if answer["mode"] == "exact":
                tv = 0.0
                out = 0.0
            else:
                tv = CK.tv_dist(exact_mass, answer["weights"])
                out = CK.norm(CK.sub(exact_out, answer["output"]))
            records.append({
                "prompt": prompt_id, "layer": layer, "head": head,
                "qpos": t, "budget_ratio": budget_ratio,
                "method": f"certified@{target:g}",
                "tv": tv,
                "out": out,
                "rho": cache.max_key_radius, "R": qeff_norm,
                "tv_bound": answer["certificate"].tv_bound,
                "out_bound": answer["certificate"].output_bound,
                "violation": int(
                    tv > answer["certificate"].tv_bound + 1e-9 or
                    out > answer["certificate"].output_bound + 1e-9
                ),
                "fallback": int(answer["mode"] == "exact"),
                "fetch_fraction": float(answer["fetch_fraction"]),
            })

            partial = cache.answer_partial(q, target_tv=target)
            if partial["mode"] == "exact":
                ptv = 0.0
                pout = 0.0
            else:
                ptv = CK.tv_dist(exact_mass, partial["weights"])
                pout = CK.norm(CK.sub(exact_out, partial["output"]))
            records.append({
                "prompt": prompt_id, "layer": layer, "head": head,
                "qpos": t, "budget_ratio": budget_ratio,
                "method": f"certified_partial@{target:g}",
                "tv": ptv,
                "out": pout,
                "rho": cache.max_key_radius, "R": qeff_norm,
                "tv_bound": partial["certificate"].tv_bound,
                "out_bound": partial["certificate"].output_bound,
                "violation": int(
                    ptv > partial["certificate"].tv_bound + 1e-9 or
                    pout > partial["certificate"].output_bound + 1e-9
                ),
                "fallback": int(partial["mode"] == "exact"),
                "fetch_fraction": float(partial["fetch_fraction"]),
            })

    return records


# ---------------------------------------------------------------------------
# Aggregation


METHOD_ROLES = {
    "evict_cumulative": "online_eviction",
    "evict_window": "online_eviction",
    "evict_window_merge_rem": "online_hybrid",
    "evict_oracle": "oracle_ceiling",
    "merge_nobias": "online_merge",
    "merge_bias": "online_merge",
    # Offline weight-only diagnostic: uses exact conditional values from the
    # uncompressed cold cache, so it is not a realizable online method.
    "merge_bias_exactval": "offline_diagnostic",
}


CERTIFIED_METHOD_PREFIXES = ("certified@", "certified_partial@")


def _method_role(name: str) -> str:
    if name in METHOD_ROLES:
        return METHOD_ROLES[name]
    if name.startswith(CERTIFIED_METHOD_PREFIXES):
        return "certified_fallback"
    return "other"


def is_certified_method(name: str) -> bool:
    """Only the certified fallbacks carry a guarantee for every query.

    `evict_*` and `merge_*` records store a bound for diagnostics, but they
    never fall back when the bound fails, so their summary fields are reported
    as `None` rather than as a misleading "0 violations".
    """
    return name.startswith(CERTIFIED_METHOD_PREFIXES)


def _mean_ci(rows: Sequence[dict[str, object]], key: str,
             rng: random.Random, n_boot: int = 1000) -> dict[str, object]:
    """Bootstrap CI, clustered by prompt when at least two prompts exist."""
    values = [float(r[key]) for r in rows]
    prompts = sorted({str(r.get("prompt", "")) for r in rows})
    n_prompts = len(prompts)
    if not values:
        return {
            "mean": None, "ci95": [None, None], "n": 0,
            "n_prompts": n_prompts,
            "ci_level": "prompt" if n_prompts >= 2 else "record",
        }
    mean = sum(values) / len(values)

    if n_prompts >= 2:
        grouped: dict[str, list[float]] = {p: [] for p in prompts}
        for r in rows:
            grouped[str(r.get("prompt", ""))].append(float(r[key]))
        boots = []
        for _ in range(n_boot):
            chosen = [prompts[rng.randrange(n_prompts)] for _ in range(n_prompts)]
            pooled = [x for p in chosen for x in grouped[p]]
            boots.append(sum(pooled) / len(pooled))
        ci_level = "prompt"
    else:
        if len(values) < 2:
            return {
                "mean": mean, "ci95": [mean, mean], "n": len(values),
                "n_prompts": n_prompts, "ci_level": "record",
            }
        boots = []
        for _ in range(n_boot):
            sample = [values[rng.randrange(len(values))] for _ in range(len(values))]
            boots.append(sum(sample) / len(sample))
        ci_level = "record"

    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot) - 1]
    return {
        "mean": mean, "ci95": [lo, hi], "n": len(values),
        "n_prompts": n_prompts, "ci_level": ci_level,
    }


def _grouped_means(rows: Sequence[dict[str, object]], key_fn) -> dict[str, object]:
    """Plain per-group means for diagnostics (no bootstrap)."""
    grouped: dict[str, list[float]] = {}
    for r in rows:
        key = key_fn(r)
        acc = grouped.setdefault(key, [0.0, 0.0, 0.0])
        acc[0] += float(r["tv"])
        acc[1] += float(r["out"])
        acc[2] += 1.0
    return {
        key: {
            "tv": acc[0] / acc[2],
            "out": acc[1] / acc[2],
            "n": int(acc[2]),
        }
        for key, acc in sorted(grouped.items())
    }


def _peak_rss_mb() -> float | None:
    try:
        import resource
        usage = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB, macOS reports bytes.
        if sys.platform == "darwin":
            return usage / (1024.0 * 1024.0)
        return usage / 1024.0
    except Exception:
        return None


def _git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=pathlib.Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=5,
        )
        commit = proc.stdout.strip()
        return commit or None
    except Exception:
        return None


def summarize(records: Sequence[dict[str, object]],
              *, targets: Sequence[float], seed: int = 0,
              runtime_sec: float | None = None,
              peak_rss_mb: float | None = None,
              git_commit: str | None = None) -> dict[str, object]:
    rng = random.Random(seed)
    by_budget: dict[str, dict[str, object]] = {}
    budgets = sorted({float(r["budget_ratio"]) for r in records})
    methods = sorted({str(r["method"]) for r in records})
    method_roles = {method: _method_role(method) for method in methods}
    for budget in budgets:
        subset = [r for r in records if float(r["budget_ratio"]) == budget]
        method_summary: dict[str, object] = {}
        per_head: dict[str, object] = {}
        per_layer: dict[str, object] = {}
        for method in methods:
            rows = [r for r in subset if r["method"] == method]
            if not rows:
                continue
            certified = is_certified_method(method)
            entry: dict[str, object] = {
                "tv": _mean_ci(rows, "tv", rng),
                "out": _mean_ci(rows, "out", rng),
                "rho": _mean_ci(rows, "rho", rng),
                "R": _mean_ci(rows, "R", rng),
                "certified": certified,
                "fallback": _mean_ci(rows, "fallback", rng),
                "fetch_fraction": _mean_ci(rows, "fetch_fraction", rng),
                "n": len(rows),
            }
            if certified:
                entry["tv_bound"] = _mean_ci(rows, "tv_bound", rng)
                entry["out_bound"] = _mean_ci(rows, "out_bound", rng)
                entry["violations"] = int(
                    sum(int(r["violation"]) for r in rows)
                )
            else:
                # Uncertified methods: keep the per-record diagnostics in the
                # CSV, but never summarize them as "0 violations" in JSON.
                entry["tv_bound"] = None
                entry["out_bound"] = None
                entry["violations"] = None
            method_summary[method] = entry
            per_head[method] = _grouped_means(
                rows, lambda r: f"{int(r['layer'])}:{int(r['head'])}"
            )
            per_layer[method] = _grouped_means(
                rows, lambda r: str(int(r["layer"]))
            )
        by_budget[f"{budget:.3f}"] = {
            "methods": method_summary,
            "per_head": per_head,
            "per_layer": per_layer,
            "n_records": len(subset),
        }
    return {
        "targets": list(targets),
        "seed": seed,
        "runtime_sec": 0.0 if runtime_sec is None else runtime_sec,
        "peak_rss_mb": _peak_rss_mb() if peak_rss_mb is None else peak_rss_mb,
        "git_commit": _git_commit() if git_commit is None else git_commit,
        "n_records": len(records),
        "method_roles": method_roles,
        "budgets": by_budget,
    }


# ---------------------------------------------------------------------------
# NPZ loading and CLI


def load_npz(path: pathlib.Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Load one prompt file.  numpy is imported lazily so checks stay light."""
    import numpy as np

    data = np.load(path, allow_pickle=False)
    raw = data["meta"].item()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    meta = json.loads(raw)
    keys = data["keys"].astype(np.float64).tolist()
    values = data["values"].astype(np.float64).tolist()
    queries = data["queries"].astype(np.float64).tolist()
    attn = data["attn"].astype(np.float64).tolist()
    qpos = data["qpos"].astype(int).tolist()
    layer_indices = data["layer_indices"].astype(int).tolist()
    head_indices = data["head_indices"].astype(int).tolist()
    cum_attn = (
        data["cum_attn"].astype(np.float64).tolist()
        if "cum_attn" in data.files else None
    )
    win_attn = (
        data["win_attn"].astype(np.float64).tolist()
        if "win_attn" in data.files else None
    )
    heads = []
    for li, layer in enumerate(layer_indices):
        for hi, head in enumerate(head_indices):
            heads.append({
                "keys": keys[li][hi],
                "values": values[li][hi],
                "queries": queries[li][hi],
                "attn": attn[li][hi],
                "cum_attn": None if cum_attn is None else cum_attn[li][hi],
                "win_attn": None if win_attn is None else win_attn[li][hi],
                "qpos": qpos,
                "layer": layer,
                "head": head,
                "meta": meta,
            })
    return meta, heads


def evaluate_task(task):
    """Top-level worker for multiprocessing (must be picklable)."""
    head, budget, targets, prompt_id, refine_steps, recent_window = task
    return evaluate_head(
        head["keys"], head["values"], head["queries"], head["attn"], head["qpos"],
        budget_ratio=budget, targets=targets, prompt_id=prompt_id,
        layer=int(head["layer"]), head=int(head["head"]),
        refine_steps=refine_steps, recent_window=recent_window,
        cum_attn=head.get("cum_attn"), win_attn=head.get("win_attn"),
        meta=head.get("meta"),
    )


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    budgets = [float(x) for x in args.budgets.split(",") if x.strip()]
    targets = [float(x) for x in args.targets.split(",") if x.strip()]
    input_dir = pathlib.Path(args.input)
    files = sorted(input_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"no .npz files under {input_dir}")
    if args.max_prompts:
        files = files[:args.max_prompts]

    workers = max(1, int(args.workers))
    compress_fn = None
    if args.device != "cpu":
        if workers > 1:
            print("note: a non-CPU device uses the sequential path; setting workers=1")
            workers = 1
        import gpu_kv
        if args.device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise SystemExit(
                    "CUDA is not available. On NixOS, export the driver library "
                    "path first: experiments/gpu_env.sh .venv/bin/python ..."
                )
        compress_fn = lambda k, v, b, refine_steps: gpu_kv.compress_torch(
            k, v, b, device=args.device, refine_steps=refine_steps
        )

    tasks = []
    parity_checks: list[dict[str, object]] = []
    scaling: dict[str, object] = {}
    parity_tolerance = float(args.parity_tolerance)
    for path in files:
        meta, heads = load_npz(path)
        if args.max_heads:
            heads = heads[:args.max_heads]
        prompt_id = str(meta["prompt_id"])
        for head in heads:
            # One parity check per head: a scale mismatch must fail loudly
            # here instead of silently corrupting `evict_oracle` below.
            geometry = attention_geometry(meta, len(head["keys"][0]))
            scaling[prompt_id] = {
                "query_scale": geometry["query_scale"],
                "scale_source": geometry["scale_source"],
                "queries_are_scaled": geometry["queries_are_scaled"],
                "head_dim": geometry["head_dim"],
            }
            parity = verify_query_parity(
                head["keys"], head["queries"], head["attn"], head["qpos"],
                geometry, tolerance=parity_tolerance,
            )
            parity_checks.append({
                "prompt": prompt_id,
                "layer": int(head["layer"]),
                "head": int(head["head"]),
                **parity,
            })
            for budget in budgets:
                tasks.append((head, budget, targets, prompt_id,
                              args.refine_steps, args.recent_window))

    records: list[dict[str, object]] = []
    if workers > 1:
        # Each `head` carries `meta`, so every worker resolves the same scale
        # the parity check above just validated.
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, recs in enumerate(pool.map(evaluate_task, tasks, chunksize=1), 1):
                records.extend(recs)
                if i % 20 == 0 or i == len(tasks):
                    print(f"replayed {i}/{len(tasks)} head-budget tasks: "
                          f"{len(records)} records")
    else:
        for i, task in enumerate(tasks, 1):
            head, budget, task_targets, prompt_id, refine_steps, recent_window = task
            records.extend(evaluate_head(
                head["keys"], head["values"], head["queries"],
                head["attn"], head["qpos"],
                budget_ratio=budget, targets=task_targets,
                prompt_id=prompt_id,
                layer=int(head["layer"]), head=int(head["head"]),
                refine_steps=refine_steps,
                compress_fn=compress_fn,
                recent_window=recent_window,
                cum_attn=head.get("cum_attn"), win_attn=head.get("win_attn"),
                meta=head.get("meta"),
            ))
            if i % 20 == 0 or i == len(tasks):
                print(f"replayed {i}/{len(tasks)} head-budget tasks: "
                      f"{len(records)} records")

    summary = summarize(
        records, targets=targets, seed=args.seed,
        runtime_sec=time.perf_counter() - started,
        peak_rss_mb=_peak_rss_mb(),
        git_commit=_git_commit(),
    )
    summary["scaling"] = scaling
    summary["parity"] = {
        "tolerance": parity_tolerance,
        "n_checks": len(parity_checks),
        "max_abs_diff": max(
            (float(c["max_abs_diff"]) for c in parity_checks), default=None
        ),
        "checks": parity_checks,
    }
    summary["config"] = {
        "input": str(input_dir),
        "budgets": budgets,
        "targets": targets,
        "refine_steps": args.refine_steps,
        "recent_window": args.recent_window,
        "device": args.device,
        "workers": workers,
        "max_prompts": args.max_prompts,
        "max_heads": args.max_heads,
        "seed": args.seed,
        "parity_tolerance": parity_tolerance,
    }
    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out}")

    if args.csv:
        csv_path = pathlib.Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        print(f"wrote {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="experiments/results/attention/gpt2")
    parser.add_argument("--output", default="experiments/results/replay_gpt2.json")
    parser.add_argument("--csv", default="experiments/results/replay_gpt2.csv")
    parser.add_argument("--budgets", default="0.15,0.25")
    parser.add_argument("--targets", default="0.1,0.2,0.5")
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--max-heads", type=int, default=None)
    parser.add_argument("--refine-steps", type=int, default=2)
    parser.add_argument("--recent-window", type=int, default=8,
                        help="tokens always reserved for recent positions")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--workers", type=int,
                        default=min(12, os.cpu_count() or 1),
                        help="CPU worker processes; use 1 for the GPU path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--parity-tolerance", type=float, default=PARITY_TOLERANCE,
        help="max |recomputed softmax - stored attn| on the first saved row",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
