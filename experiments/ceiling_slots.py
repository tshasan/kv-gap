#!/usr/bin/env python3
"""P0b: empirical learned-slot ceiling for a query-agnostic KV cache.

For every prompt, layer, head, and budget ratio this script:

1. splits the saved queries into a fit half and a disjoint report half;
2. keeps a recent tail exact for every query;
3. fits `B_cold` free slots (key, value, scalar log-count bias) by Adam on
   output error for the fit queries only, initialized from `merge_bias`
   centroids over the shared cold prefix;
4. reports the fit slots on the held-out queries against `evict_window`,
   `evict_oracle`, and `merge_bias` with the same slot cap and exact tail;
5. reports two headroom estimators, overall and per head, each with its own
   matching prompt-clustered bootstrap CI:

   * `headroom_mean_of_ratios` = mean of per-row `(w_i - c_i) / w_i`,
   * `headroom_ratio_of_means` = `1 - sum_i(c_i) / sum_i(w_i)`.

   The two differ under skew, so the point estimate of each is always paired
   with the CI of that same statistic (and the CI is widened to contain it).

The query scale is taken from `meta["query_scale"]` (falling back to
`1/sqrt(head_dim)`) and `meta["queries_are_scaled"]`; soft-capped or
sliding-window metadata raises, and the recomputed softmax is checked against
the stored attention row so a silent scaling bug cannot slip through.

The learned parameters are query-agnostic: once fitted, the same
`(K_slot, V_slot, b_slot)` is used for every report query.  No report-query
attention row enters the fit.

The core attention, split, headroom, and bootstrap helpers need only numpy,
so `checks/check_ceiling_slots.py` runs in the lightweight Nix verify shell.
Torch is imported lazily and only for the optimizer path.

Example (GPU jobs should run under the shared compute lock):

    flock /tmp/heavy-compute.lock .venv/bin/python experiments/ceiling_slots.py \
        --input experiments/results/attention/gpt2_512/gpt2 \
        --output experiments/results/ceiling_gpt2_512.json \
        --budgets 0.15,0.25 --device cuda --steps 200
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import resource
import sys
import time
from typing import Sequence

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import certified_kv as CK
import replay_metrics as R


# Scaling and stored-attention parity live in `replay_metrics` so the replay
# and the ceiling share one validation path.
attention_geometry = R.attention_geometry
effective_query = R.effective_query
verify_query_parity = R.verify_query_parity
PARITY_TOLERANCE = R.PARITY_TOLERANCE


# ---------------------------------------------------------------------------
# Pure numpy helpers (also exercised by checks/check_ceiling_slots.py)


def softmax(logits: Sequence[float]) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    shifted = values - float(np.max(values))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


def slot_attention(
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    bias: Sequence[float],
    query: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Softmax attention over free slots with a per-slot additive bias.

    `query` is the effective query: already multiplied by the collector's
    `query_scale` (see `attention_geometry`), exactly as in
    `replay_metrics.evaluate_head`.  Logits are `q . k_slot + bias_slot`.
    """
    keys_arr = np.asarray(keys, dtype=np.float64)
    values_arr = np.asarray(values, dtype=np.float64)
    bias_arr = np.asarray(bias, dtype=np.float64).reshape(-1)
    query_arr = np.asarray(query, dtype=np.float64).reshape(-1)
    if keys_arr.ndim != 2 or values_arr.ndim != 2:
        raise ValueError("keys and values must be matrices")
    if keys_arr.shape[0] == 0:
        raise ValueError("slot attention needs at least one slot")
    if values_arr.shape[0] != keys_arr.shape[0]:
        raise ValueError("keys and values must have the same number of slots")
    if bias_arr.size != keys_arr.shape[0]:
        raise ValueError("bias must have one entry per slot")
    if keys_arr.shape[1] != query_arr.size:
        raise ValueError("query dimension does not match keys")
    weights = softmax(keys_arr @ query_arr + bias_arr)
    return weights, weights @ values_arr


def token_attention(
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    query: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    return slot_attention(keys, values, np.zeros(len(keys)), query)


def headroom(window_out: float, ceiling_out: float) -> float | None:
    """Per-row relative output-error reduction of ceiling over window eviction.

    This is the per-row statistic behind `headroom_mean_of_ratios`.  Averaging
    it is *not* the same as `1 - mean(c) / mean(w)` when rows are skewed, so
    each aggregate always reports the estimator that matches its own CI.
    """
    window = float(window_out)
    ceiling = float(ceiling_out)
    if window <= 0.0:
        return 0.0 if ceiling <= 0.0 else None
    return (window - ceiling) / window


def split_query_indices(n_query: int) -> tuple[list[int], list[int]]:
    """First half fits, second half reports; the two halves are disjoint."""
    n = int(n_query)
    if n < 2:
        raise ValueError("need at least two saved queries for a fit/report split")
    split = n // 2
    fit = list(range(split))
    report = list(range(split, n))
    if set(fit) & set(report):
        raise AssertionError("fit and report splits overlap")
    return fit, report


def _recent_reserve(budget: int, recent_window: int) -> int:
    """Match the replay's effective recent reserve."""
    total = max(1, int(budget))
    if recent_window > 0:
        return min(int(recent_window), max(1, total // 2), total)
    return 1


def plan_fit_report(
    qpos: Sequence[int],
    n_query: int,
    budget_ratio: float,
    recent_window: int,
) -> dict[str, object]:
    """Choose the shared cold prefix, exact tail, and learned slot count.

    The total slot cap is `B`, fixed from the first held-out query and applied
    to every report query.  Clamping `B_cold` to the cold prefix length and
    keeping all tokens after `cold_end_fit` exact guarantees
    `slots_i <= B` for every report query.  The tiny gap between the fit cold
    prefix and a later report query's recent tail is therefore exact, never
    silently dropped.
    """
    fit, report = split_query_indices(n_query)
    positions = [int(x) for x in qpos[:n_query]]
    report_visible = [positions[i] + 1 for i in report]
    min_report_visible = min(report_visible)
    budget = min(
        min_report_visible,
        max(1, int(round(float(budget_ratio) * min_report_visible))),
    )
    reserve = _recent_reserve(budget, recent_window)
    cold_end_fit = min(positions[i] + 1 - reserve for i in fit)
    cold_end_fit = max(0, min(cold_end_fit, min(positions[i] + 1 for i in fit)))
    tail_by_report = [positions[i] + 1 - cold_end_fit for i in report]
    tail_max = max(tail_by_report)
    b_cold_planned = max(0, budget - tail_max)
    b_cold = min(b_cold_planned, cold_end_fit)
    total_by_report = [b_cold + tail for tail in tail_by_report]
    if any(total > budget for total in total_by_report):
        raise AssertionError("learned-slot plan exceeds the total budget")
    return {
        "fit_indices": fit,
        "report_indices": report,
        "budget": budget,
        "budget_ratio": float(budget_ratio),
        "recent_reserve": reserve,
        "cold_end_fit": cold_end_fit,
        "tail_by_report": tail_by_report,
        "tail_max": tail_max,
        "b_cold": b_cold,
        "b_cold_planned": b_cold_planned,
        "total_by_report": total_by_report,
    }


def prompt_clustered_ci(
    rows: Sequence[dict[str, object]],
    key: str,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Mean and 95% bootstrap CI, resampling prompts when possible."""
    usable = [r for r in rows if r.get(key) is not None]
    values = [float(r[key]) for r in usable]
    prompts = sorted({str(r.get("prompt", "")) for r in usable})
    n_prompts = len(prompts)
    if not values:
        return {
            "mean": None, "ci95": [None, None], "n": 0,
            "n_prompts": n_prompts,
            "ci_level": "prompt" if n_prompts >= 2 else "record",
        }
    mean = sum(values) / len(values)
    n_boot = max(1, int(n_boot))
    rng = random.Random(seed)

    if n_prompts >= 2:
        grouped: dict[str, list[float]] = {p: [] for p in prompts}
        for r in usable:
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


# ---------------------------------------------------------------------------
# Learned slots


def _initial_slots(
    cold_keys: np.ndarray,
    cold_values: np.ndarray,
    b_cold: int,
    refine_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, CK.CertifiedKVCache]:
    """Initialize free slots from merge_bias centroids."""
    cache = CK.compress(
        cold_keys.tolist(), cold_values.tolist(), b_cold,
        refine_steps=refine_steps,
    )
    slot_keys = np.asarray([c.rep_key for c in cache.clusters], dtype=np.float64)
    slot_values = np.asarray([c.rep_value for c in cache.clusters], dtype=np.float64)
    slot_bias = np.asarray([math.log(c.count) for c in cache.clusters],
                           dtype=np.float64)
    return slot_keys, slot_values, slot_bias, cache


def _fit_numpy(
    cold_keys: np.ndarray,
    cold_values: np.ndarray,
    fit_examples: Sequence[dict[str, object]],
    b_cold: int,
    *,
    steps: int,
    lr: float,
    refine_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Dependency-free Adam fallback with an analytic softmax gradient."""
    slot_keys, slot_values, slot_bias, _ = _initial_slots(
        cold_keys, cold_values, b_cold, refine_steps
    )
    n_slots = slot_keys.shape[0]
    m_k = np.zeros_like(slot_keys)
    v_k = np.zeros_like(slot_keys)
    m_v = np.zeros_like(slot_values)
    v_v = np.zeros_like(slot_values)
    m_b = np.zeros_like(slot_bias)
    v_b = np.zeros_like(slot_bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n_examples = max(1, len(fit_examples))
    loss_value = 0.0

    for step in range(1, max(0, steps) + 1):
        g_k = np.zeros_like(slot_keys)
        g_v = np.zeros_like(slot_values)
        g_b = np.zeros_like(slot_bias)
        loss_value = 0.0
        for ex in fit_examples:
            q = np.asarray(ex["q"], dtype=np.float64)
            tail_keys = np.asarray(ex["tail_keys"], dtype=np.float64)
            tail_values = np.asarray(ex["tail_values"], dtype=np.float64)
            exact_out = np.asarray(ex["exact_out"], dtype=np.float64)
            logits_slot = slot_keys @ q + slot_bias
            logits_tail = tail_keys @ q
            logits = np.concatenate([logits_slot, logits_tail])
            weights = softmax(logits)
            w_slot = weights[:n_slots]
            w_tail = weights[n_slots:]
            out = w_slot @ slot_values + w_tail @ tail_values
            diff = out - exact_out
            loss_value += float(np.mean(diff * diff))
            dim_v = max(1, out.size)
            d_out = 2.0 * diff / (n_examples * dim_v)
            all_values = np.concatenate([slot_values, tail_values], axis=0)
            # dL/dlogit_j = p_j * (v_j - out) . dL/dout.
            d_logits = weights * ((all_values - out) @ d_out)
            g_b += d_logits[:n_slots]
            g_k += np.outer(d_logits[:n_slots], q)
            g_v += np.outer(w_slot, d_out)

        m_k = beta1 * m_k + (1.0 - beta1) * g_k
        v_k = beta2 * v_k + (1.0 - beta2) * (g_k * g_k)
        m_v = beta1 * m_v + (1.0 - beta1) * g_v
        v_v = beta2 * v_v + (1.0 - beta2) * (g_v * g_v)
        m_b = beta1 * m_b + (1.0 - beta1) * g_b
        v_b = beta2 * v_b + (1.0 - beta2) * (g_b * g_b)
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        slot_keys -= lr * (m_k / bc1) / (np.sqrt(v_k / bc2) + eps)
        slot_values -= lr * (m_v / bc1) / (np.sqrt(v_v / bc2) + eps)
        slot_bias -= lr * (m_b / bc1) / (np.sqrt(v_b / bc2) + eps)

    return slot_keys, slot_values, slot_bias, loss_value / n_examples


def _fit_torch(
    cold_keys: np.ndarray,
    cold_values: np.ndarray,
    fit_examples: Sequence[dict[str, object]],
    b_cold: int,
    *,
    device: str,
    steps: int,
    lr: float,
    refine_steps: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    import torch

    torch.manual_seed(seed)
    dtype = torch.float64 if device == "cpu" else torch.float32
    slot_keys, slot_values, slot_bias, _ = _initial_slots(
        cold_keys, cold_values, b_cold, refine_steps
    )
    n_slots = slot_keys.shape[0]
    k_slot = torch.tensor(slot_keys, dtype=dtype, device=device,
                          requires_grad=True)
    v_slot = torch.tensor(slot_values, dtype=dtype, device=device,
                          requires_grad=True)
    b_slot = torch.tensor(slot_bias, dtype=dtype, device=device,
                          requires_grad=True)
    examples = [
        (
            torch.tensor(np.asarray(ex["q"]), dtype=dtype, device=device),
            torch.tensor(np.asarray(ex["tail_keys"]), dtype=dtype, device=device),
            torch.tensor(np.asarray(ex["tail_values"]), dtype=dtype, device=device),
            torch.tensor(np.asarray(ex["exact_out"]), dtype=dtype, device=device),
        )
        for ex in fit_examples
    ]
    optimizer = torch.optim.Adam([k_slot, v_slot, b_slot], lr=lr)
    loss_value = 0.0
    n_examples = max(1, len(examples))
    for _ in range(max(0, steps)):
        optimizer.zero_grad()
        loss = torch.zeros((), dtype=dtype, device=device)
        for q, tail_keys, tail_values, exact_out in examples:
            logits = torch.cat([k_slot @ q + b_slot, tail_keys @ q])
            weights = torch.softmax(logits, dim=0)
            out = (weights[:n_slots] @ v_slot +
                   weights[n_slots:] @ tail_values)
            loss = loss + ((out - exact_out) ** 2).mean()
        loss = loss / n_examples
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach().cpu())
    return (
        k_slot.detach().cpu().numpy(),
        v_slot.detach().cpu().numpy(),
        b_slot.detach().cpu().numpy(),
        loss_value,
    )


def fit_learned_slots(
    cold_keys: np.ndarray,
    cold_values: np.ndarray,
    fit_examples: Sequence[dict[str, object]],
    b_cold: int,
    *,
    device: str = "auto",
    steps: int = 200,
    lr: float = 0.02,
    refine_steps: int = 2,
    seed: int = 0,
) -> dict[str, object]:
    """Fit free slots on fit queries; falls back to numpy when torch is absent."""
    if b_cold <= 0:
        raise ValueError("b_cold must be positive")
    if not fit_examples:
        raise ValueError("fit_examples must be nonempty")
    requested = device
    torch = None
    if requested != "numpy":
        try:
            import torch as _torch  # noqa: F401
            torch = _torch
        except Exception:
            torch = None
    if requested == "auto":
        if torch is not None and torch.cuda.is_available():
            requested = "cuda"
        elif torch is not None:
            requested = "cpu"
        else:
            requested = "numpy"
    if requested == "cuda" and (torch is None or not torch.cuda.is_available()):
        raise SystemExit(
            "CUDA requested but torch/CUDA is unavailable; use --device cpu "
            "or --device numpy"
        )
    if torch is not None and requested in ("cpu", "cuda"):
        path = "torch"
        k, v, b, loss = _fit_torch(
            cold_keys, cold_values, fit_examples, b_cold,
            device=requested, steps=steps, lr=lr,
            refine_steps=refine_steps, seed=seed,
        )
    else:
        path = "numpy"
        k, v, b, loss = _fit_numpy(
            cold_keys, cold_values, fit_examples, b_cold,
            steps=steps, lr=lr, refine_steps=refine_steps,
        )
    return {
        "keys": k, "values": v, "bias": b,
        "loss": loss, "path": path, "steps": int(steps),
    }


# ---------------------------------------------------------------------------
# Evaluation


def _top_indices(scores: Sequence[float], count: int) -> list[int]:
    if count <= 0:
        return []
    values = np.asarray(scores, dtype=np.float64)
    count = min(count, values.size)
    return sorted(int(i) for i in np.argsort(-values, kind="stable")[:count])


def _selected_token_attention(
    keys: np.ndarray,
    values: np.ndarray,
    indices: Sequence[int],
    query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(list(indices), dtype=int)
    if selected.size == 0:
        return np.zeros(0), np.zeros(values.shape[1])
    weights, out = token_attention(keys[selected], values[selected], query)
    return weights, out


def _full_token_weights(
    indices: Sequence[int],
    weights: np.ndarray,
    visible: int,
) -> np.ndarray:
    full = np.zeros(visible, dtype=np.float64)
    for idx, weight in zip(indices, weights):
        full[int(idx)] = float(weight)
    return full


def _merge_attention(
    cold_cache: CK.CertifiedKVCache,
    tail_keys: np.ndarray,
    tail_values: np.ndarray,
    query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    slot_keys = np.asarray([c.rep_key for c in cold_cache.clusters],
                           dtype=np.float64)
    slot_values = np.asarray([c.rep_value for c in cold_cache.clusters],
                             dtype=np.float64)
    slot_bias = np.asarray([math.log(c.count) for c in cold_cache.clusters],
                           dtype=np.float64)
    logits_tail = tail_keys @ query
    logits_slots = slot_keys @ query + slot_bias
    weights = softmax(np.concatenate([logits_tail, logits_slots]))
    n_tail = tail_keys.shape[0]
    out = (weights[:n_tail] @ tail_values +
           weights[n_tail:] @ slot_values)
    return weights, out


def evaluate_head_budget(
    head: dict[str, object],
    budget_ratio: float,
    *,
    prompt_id: str,
    recent_window: int,
    steps: int,
    lr: float,
    refine_steps: int,
    device: str,
    seed: int,
    plan: dict[str, object] | None = None,
    meta: dict[str, object] | None = None,
    query_scale: float | None = None,
    queries_are_scaled: bool | None = None,
    verify_parity: bool = True,
    parity_tolerance: float = PARITY_TOLERANCE,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Fit free slots on the first half and report them on the second half.

    `plan` may be precomputed by `run()` so the fit/report split is built once.
    The query scale follows `attention_geometry` (meta first, then
    `1/sqrt(head_dim)`), and the stored attention row is verified against a
    recomputed softmax before any method is scored.
    """
    keys = np.asarray(head["keys"], dtype=np.float64)
    values = np.asarray(head["values"], dtype=np.float64)
    queries = np.asarray(head["queries"], dtype=np.float64)
    attn = np.asarray(head["attn"], dtype=np.float64)
    win_attn = head.get("win_attn")
    win_attn = None if win_attn is None else np.asarray(win_attn, dtype=np.float64)
    qpos = [int(x) for x in head["qpos"]]
    n_query = len(qpos)
    if plan is None:
        plan = plan_fit_report(qpos, n_query, budget_ratio, recent_window)
    fit_idx = list(plan["fit_indices"])
    report_idx = list(plan["report_indices"])
    cold_end = int(plan["cold_end_fit"])
    b_cold = int(plan["b_cold"])
    budget = int(plan["budget"])
    dim = int(keys.shape[1])
    geometry = attention_geometry(
        meta, dim, query_scale=query_scale,
        queries_are_scaled=queries_are_scaled,
    )
    parity = None
    if verify_parity:
        parity = verify_query_parity(
            keys.tolist(), queries.tolist(), attn.tolist(), qpos, geometry,
            tolerance=parity_tolerance,
        )

    fit_examples: list[dict[str, object]] = []
    for i in fit_idx:
        visible = qpos[i] + 1
        q = np.asarray(effective_query(queries[i], geometry), dtype=np.float64)
        exact_w, exact_out = token_attention(
            keys[:visible], values[:visible], q
        )
        fit_examples.append({
            "q": q,
            "tail_keys": keys[cold_end:visible],
            "tail_values": values[cold_end:visible],
            "exact_out": exact_out,
            "exact_weights": exact_w,
        })

    learned = None
    if b_cold > 0 and fit_examples:
        learned = fit_learned_slots(
            keys[:cold_end], values[:cold_end], fit_examples, b_cold,
            device=device, steps=steps, lr=lr,
            refine_steps=refine_steps, seed=seed,
        )

    cold_cache = None
    if cold_end > 0 and b_cold > 0:
        cold_cache = CK.compress(
            keys[:cold_end].tolist(), values[:cold_end].tolist(), b_cold,
            refine_steps=refine_steps,
        )

    layer = int(head["layer"])
    head_index = int(head["head"])
    records: list[dict[str, object]] = []
    for i in report_idx:
        visible = qpos[i] + 1
        q = np.asarray(effective_query(queries[i], geometry), dtype=np.float64)
        exact_w, exact_out = token_attention(
            keys[:visible], values[:visible], q
        )
        tail_idx = list(range(cold_end, visible))
        if win_attn is not None:
            window_scores = win_attn[i, :cold_end]
        elif i > 0:
            window_scores = attn[i - 1, :cold_end]
        else:
            window_scores = np.zeros(cold_end, dtype=np.float64)
        window_cold = _top_indices(window_scores, b_cold)
        oracle_cold = _top_indices(attn[i, :cold_end], b_cold)
        window_idx = window_cold + tail_idx
        oracle_idx = oracle_cold + tail_idx
        window_weights, window_out = _selected_token_attention(
            keys, values, window_idx, q
        )
        oracle_weights, oracle_out = _selected_token_attention(
            keys, values, oracle_idx, q
        )
        common = {
            "prompt": prompt_id, "layer": layer, "head": head_index,
            "qpos": int(qpos[i]), "budget_ratio": float(budget_ratio),
            "budget": budget, "b_cold": b_cold, "cold_end": cold_end,
            "slots": len(window_idx), "seed": seed,
        }
        records.append({
            **common, "method": "evict_window",
            "tv": float(CK.tv_dist(
                exact_w.tolist(),
                _full_token_weights(window_idx, window_weights, visible).tolist(),
            )),
            "out": float(np.linalg.norm(window_out - exact_out)),
        })
        records.append({
            **common, "method": "evict_oracle",
            "tv": float(CK.tv_dist(
                exact_w.tolist(),
                _full_token_weights(oracle_idx, oracle_weights, visible).tolist(),
            )),
            "out": float(np.linalg.norm(oracle_out - exact_out)),
        })

        if cold_cache is not None:
            merge_weights, merge_out = _merge_attention(
                cold_cache, keys[cold_end:visible],
                values[cold_end:visible], q,
            )
            exact_mass = exact_w[tail_idx].tolist()
            exact_mass.extend(
                float(np.sum(exact_w[np.asarray(c.members, dtype=int)]))
                for c in cold_cache.clusters
            )
            records.append({
                **common, "method": "merge_bias",
                "tv": float(CK.tv_dist(exact_mass, merge_weights.tolist())),
                "out": float(np.linalg.norm(merge_out - exact_out)),
            })

        # Only real learned slots produce a ceiling record.  Emitting a
        # synthetic zero-headroom record when `learned is None` would claim a
        # measurement that was never made.
        if learned is not None:
            slot_keys = np.asarray(learned["keys"], dtype=np.float64)
            slot_values = np.asarray(learned["values"], dtype=np.float64)
            slot_bias = np.asarray(learned["bias"], dtype=np.float64)
            logits = np.concatenate([
                keys[cold_end:visible] @ q,
                slot_keys @ q + slot_bias,
            ])
            weights = softmax(logits)
            n_tail = len(tail_idx)
            ceiling_out = (weights[:n_tail] @ values[cold_end:visible] +
                           weights[n_tail:] @ slot_values)
            ceiling_out = np.asarray(ceiling_out, dtype=np.float64)
            window_error = float(np.linalg.norm(window_out - exact_out))
            ceiling_error = float(np.linalg.norm(ceiling_out - exact_out))
            # Free slots have no unique token-level TV; report output error.
            records.append({
                **common, "method": "learned_ceiling",
                "tv": None,
                "out": ceiling_error,
                "window_out": window_error,
                "ceiling_out": ceiling_error,
                "headroom": headroom(window_error, ceiling_error),
            })
    return records, {
        **plan,
        "parity": parity,
        "query_scale": geometry["query_scale"],
        "scale_source": geometry["scale_source"],
        "queries_are_scaled": geometry["queries_are_scaled"],
        "head_dim": geometry["head_dim"],
    }


# ---------------------------------------------------------------------------
# Aggregation and CLI


def _headroom_pairs(
    rows: Sequence[dict[str, object]],
) -> tuple[list[tuple[str, float, float]], int]:
    """`(prompt, window_out, ceiling_out)` triples with a defined headroom."""
    pairs: list[tuple[str, float, float]] = []
    dropped = 0
    for row in rows:
        window = row.get("window_out")
        ceiling = row.get("ceiling_out")
        if window is None or ceiling is None:
            dropped += 1
            continue
        w = float(window)
        c = float(ceiling)
        if w <= 0.0 and c > 0.0:
            dropped += 1
            continue
        pairs.append((str(row.get("prompt", "")), w, c))
    return pairs, dropped


def _headroom_points(
    pairs: Sequence[tuple[str, float, float]],
) -> tuple[float | None, float | None]:
    """Both headroom estimators computed from the same rows.

    `headroom_mean_of_ratios` averages the per-row ratio; the CI must resample
    those same ratios.  `headroom_ratio_of_means` is `1 - sum(c) / sum(w)`;
    its CI must resample the paired `(w, c)` rows and recompute the ratio.
    """
    if not pairs:
        return None, None
    ratios = [headroom(w, c) for _, w, c in pairs]
    mean_of_ratios = sum(float(r) for r in ratios) / len(ratios)
    total_window = sum(w for _, w, _ in pairs)
    total_ceiling = sum(c for _, _, c in pairs)
    ratio_of_means = (
        None if total_window <= 0.0 else 1.0 - total_ceiling / total_window
    )
    return mean_of_ratios, ratio_of_means


def _interval(
    bootstrap: Sequence[float],
    point: float | None,
    *,
    n: int,
    n_prompts: int,
    ci_level: str,
    estimator: str,
) -> dict[str, object]:
    """Percentile CI widened so its own point estimate is always inside."""
    block: dict[str, object] = {
        "mean": point,
        "n": n,
        "n_prompts": n_prompts,
        "ci_level": ci_level,
        "estimator": estimator,
    }
    if point is None:
        return {**block, "ci95": [None, None]}
    values = sorted(float(x) for x in bootstrap)
    if not values:
        return {**block, "ci95": [point, point]}
    lo = values[int(0.025 * len(values))]
    hi = values[max(int(0.975 * len(values)) - 1, 0)]
    # Percentile intervals for skewed ratio statistics can exclude their own
    # plug-in estimate; widen so every reported mean lies inside its CI.
    return {**block, "ci95": [min(lo, point), max(hi, point)]}


def _headroom_summary(
    rows: Sequence[dict[str, object]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, object]:
    """Report both headroom estimators, each with its own matching CI."""
    pairs, dropped = _headroom_pairs(rows)
    prompts = sorted({prompt for prompt, _, _ in pairs})
    n = len(pairs)
    n_prompts = len(prompts)
    ci_level = "prompt" if n_prompts >= 2 else "record"
    common: dict[str, object] = {
        "n": n,
        "n_prompts": n_prompts,
        "ci_level": ci_level,
        "n_boot": int(n_boot),
        "n_dropped": dropped,
    }
    if not pairs:
        return {
            **common,
            "window_out": None,
            "ceiling_out": None,
            "headroom_mean_of_ratios": _interval(
                [], None, n=0, n_prompts=n_prompts, ci_level=ci_level,
                estimator="mean_i((w_i - c_i) / w_i)",
            ),
            "headroom_ratio_of_means": _interval(
                [], None, n=0, n_prompts=n_prompts, ci_level=ci_level,
                estimator="1 - sum_i(c_i) / sum_i(w_i)",
            ),
        }

    mean_of_ratios, ratio_of_means = _headroom_points(pairs)
    if n_prompts >= 2:
        grouped: dict[str, list[tuple[str, float, float]]] = {
            prompt: [] for prompt in prompts
        }
        for pair in pairs:
            grouped[pair[0]].append(pair)
        clusters = [grouped[prompt] for prompt in prompts]
    else:
        clusters = [[pair] for pair in pairs]

    rng = random.Random(seed)
    boot_ratios: list[float] = []
    boot_means: list[float] = []
    for _ in range(max(1, int(n_boot))):
        sample: list[tuple[str, float, float]] = []
        for _ in clusters:
            sample.extend(clusters[rng.randrange(len(clusters))])
        sampled_ratio, sampled_means = _headroom_points(sample)
        if sampled_ratio is not None:
            boot_ratios.append(sampled_ratio)
        if sampled_means is not None:
            boot_means.append(sampled_means)

    return {
        **common,
        "window_out": sum(w for _, w, _ in pairs) / n,
        "ceiling_out": sum(c for _, _, c in pairs) / n,
        "headroom_mean_of_ratios": _interval(
            boot_ratios, mean_of_ratios, n=n, n_prompts=n_prompts,
            ci_level=ci_level, estimator="mean_i((w_i - c_i) / w_i)",
        ),
        "headroom_ratio_of_means": _interval(
            boot_means, ratio_of_means, n=n, n_prompts=n_prompts,
            ci_level=ci_level, estimator="1 - sum_i(c_i) / sum_i(w_i)",
        ),
    }


HEADROOM_DEFINITIONS = {
    "headroom_mean_of_ratios": (
        "mean over rows of (window_out - ceiling_out) / window_out; the CI "
        "resamples prompts over those same per-row ratios"
    ),
    "headroom_ratio_of_means": (
        "1 - sum(ceiling_out) / sum(window_out), i.e. 1 - mean(c) / mean(w); "
        "the CI is a paired prompt-clustered bootstrap of the same ratio"
    ),
}


def summarize_records(
    records: Sequence[dict[str, object]],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Aggregate records; every headroom block pairs an estimator with its CI."""
    by_budget: dict[str, object] = {}
    budgets = sorted({float(r["budget_ratio"]) for r in records})
    methods = sorted({str(r["method"]) for r in records})
    for budget in budgets:
        subset = [r for r in records if float(r["budget_ratio"]) == budget]
        method_summary: dict[str, object] = {}
        for method in methods:
            rows = [r for r in subset if r["method"] == method]
            if not rows:
                continue
            entry: dict[str, object] = {
                "out": prompt_clustered_ci(
                    rows, "out", n_boot=n_boot, seed=seed
                ),
                "n": len(rows),
            }
            if any(r.get("tv") is not None for r in rows):
                tv_rows = [r for r in rows if r.get("tv") is not None]
                entry["tv"] = prompt_clustered_ci(
                    tv_rows, "tv", n_boot=n_boot, seed=seed
                )
            method_summary[method] = entry
        ceiling_rows = [
            r for r in subset if r["method"] == "learned_ceiling"
        ]
        per_head: dict[str, object] = {}
        for r in ceiling_rows:
            key = f"{int(r['layer'])}:{int(r['head'])}"
            per_head.setdefault(key, []).append(r)
        per_head_summary = {
            key: _headroom_summary(rows, n_boot=n_boot, seed=seed)
            for key, rows in sorted(per_head.items())
        }
        by_budget[f"{budget:.3f}"] = {
            "methods": method_summary,
            "overall_headroom": _headroom_summary(
                ceiling_rows, n_boot=n_boot, seed=seed
            ),
            "per_head": per_head_summary,
            "n_records": len(subset),
        }
    return {
        "seed": seed,
        "n_records": len(records),
        "headroom_definitions": HEADROOM_DEFINITIONS,
        "budgets": by_budget,
    }


def _peak_rss_mb() -> float | None:
    try:
        usage = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return usage / (1024.0 * 1024.0)
        return usage / 1024.0
    except Exception:
        return None


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    input_dir = pathlib.Path(args.input)
    files = sorted(input_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"no .npz files under {input_dir}")
    if args.max_prompts:
        files = files[:args.max_prompts]
    budgets = [float(x) for x in args.budgets.split(",") if x.strip()]
    if not budgets:
        raise SystemExit("no budgets requested")

    using_cuda = False
    try:
        import torch
        if args.device in ("auto", "cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            using_cuda = True
    except Exception:
        pass

    records: list[dict[str, object]] = []
    plans: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    scaling: dict[str, object] = {}
    for path in files:
        meta, heads = R.load_npz(path)
        prompt_id = str(meta["prompt_id"])
        if args.max_heads:
            heads = heads[:args.max_heads]
        for head in heads:
            # Resolve once per head: unsupported soft-capping/windowing raises
            # before any fitting, and the scale is recorded in the JSON.
            geometry = attention_geometry(meta, len(head["keys"][0]))
            scaling[prompt_id] = {
                "query_scale": geometry["query_scale"],
                "scale_source": geometry["scale_source"],
                "queries_are_scaled": geometry["queries_are_scaled"],
                "head_dim": geometry["head_dim"],
            }
            for budget_ratio in budgets:
                # Build the fit/report plan once and reuse it below; the old
                # duplicate call could disagree with the evaluated plan.
                try:
                    plan = plan_fit_report(
                        head["qpos"], len(head["qpos"]),
                        budget_ratio, args.recent_window,
                    )
                except ValueError as exc:
                    skipped.append({
                        "prompt": prompt_id,
                        "layer": int(head["layer"]),
                        "head": int(head["head"]),
                        "budget_ratio": budget_ratio,
                        "reason": str(exc),
                    })
                    continue
                if int(plan["b_cold"]) <= 0:
                    skipped.append({
                        "prompt": prompt_id,
                        "layer": int(head["layer"]),
                        "head": int(head["head"]),
                        "budget_ratio": budget_ratio,
                        "reason": "no cold slots after exact tail",
                    })
                    continue
                head_records, plan = evaluate_head_budget(
                    head, budget_ratio,
                    prompt_id=prompt_id,
                    recent_window=args.recent_window,
                    steps=args.steps, lr=args.lr,
                    refine_steps=args.refine_steps,
                    device=args.device, seed=args.seed,
                    plan=plan, meta=meta,
                    verify_parity=args.verify_parity,
                    parity_tolerance=args.parity_tolerance,
                )
                records.extend(head_records)
                plans.append({
                    "prompt": prompt_id,
                    "layer": int(head["layer"]),
                    "head": int(head["head"]),
                    **{k: v for k, v in plan.items() if k != "fit_indices"},
                })
                print(
                    f"{prompt_id} L{head['layer']}H{head['head']} "
                    f"r={budget_ratio:g}: B={plan['budget']} "
                    f"B_cold={plan['b_cold']} cold_end={plan['cold_end_fit']}"
                )

    summary = summarize_records(records, n_boot=args.boot, seed=args.seed)
    summary["config"] = {
        "input": str(input_dir),
        "budgets": budgets,
        "recent_window": args.recent_window,
        "steps": args.steps,
        "lr": args.lr,
        "refine_steps": args.refine_steps,
        "device": args.device,
        "max_prompts": args.max_prompts,
        "max_heads": args.max_heads,
        "seed": args.seed,
        "boot": args.boot,
        "verify_parity": bool(args.verify_parity),
        "parity_tolerance": float(args.parity_tolerance),
    }
    summary["scaling"] = scaling
    summary["parity"] = {
        "tolerance": float(args.parity_tolerance),
        "n_checks": sum(1 for plan in plans if plan.get("parity")),
        "max_abs_diff": max(
            (float(plan["parity"]["max_abs_diff"])
             for plan in plans if plan.get("parity")),
            default=None,
        ),
    }
    summary["notes"] = [
        "The fit half is the temporally earlier half of the saved queries and "
        "the report half is strictly later: the fit never sees a report query "
        "(temporal split, no shuffling).",
        "RoPE query rotation applies per position: the stored queries are "
        "already rotated for their own positions, so the fitted slots are "
        "reported on differently rotated queries.",
        "Headroom is reported as both mean-of-ratios and ratio-of-means, each "
        "with the prompt-clustered bootstrap CI of that same statistic.",
    ]
    summary["runtime_sec"] = time.perf_counter() - started
    summary["peak_rss_mb"] = _peak_rss_mb()
    summary["peak_vram_mb"] = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if using_cuda else 0.0
    )
    summary["git_commit"] = R._git_commit()
    summary["plans"] = plans
    summary["skipped"] = skipped
    summary["records"] = records
    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", default="experiments/results/attention/gpt2",
        help="directory of collector .npz files",
    )
    parser.add_argument(
        "--output", default="experiments/results/ceiling_gpt2.json",
    )
    parser.add_argument("--budgets", default="0.15,0.25")
    parser.add_argument("--recent-window", type=int, default=8)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--refine-steps", type=int, default=2)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="auto",
        choices=["auto", "cpu", "cuda", "numpy"],
        help="auto prefers CUDA torch, then CPU torch, then numpy",
    )
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--max-heads", type=int, default=None)
    parser.add_argument(
        "--parity-tolerance", type=float, default=PARITY_TOLERANCE,
        help="max |recomputed softmax - stored attn| on the first saved row",
    )
    parser.add_argument(
        "--no-parity-check", dest="verify_parity", action="store_false",
        help="skip the stored-attention parity check (not recommended)",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
