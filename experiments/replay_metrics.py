#!/usr/bin/env python3
"""Replay KV-cache eviction and merging on collected attention tensors.

Input is a directory of `.npz` files written by `collect_attention.py`.  The
core functions operate on plain Python lists, so the directional check in
`checks/check_replay_metrics.py` runs without numpy or torch.

Methods compared per head and query:

* cumulative-attention eviction (H2O-style history scores)
* observation-window eviction (SnapKV-style proxy; previous query row)
* oracle eviction (current query row; query-aware ceiling, not online)
* merging without the count bias
* merging with `log |C|`
* certified fallback (exact attention when the TV certificate fails)

TV for merging is cluster-level; TV for eviction is token-level.  Output error
is in value space and is comparable across methods.  The JSON summary labels
both, and the CSV keeps every per-query record.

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
import sys
from typing import Sequence

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import certified_kv as CK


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
) -> list[dict[str, object]]:
    """Evaluate every saved query of one head.

    `attn[r]` is the full attention row for `qpos[r]`; entries after the query
    position are zero.  For each query we rebuild the cache from the visible
    prefix, so no future keys leak into the compression.
    """
    if len(keys) != len(values):
        raise ValueError("keys and values must have the same length")
    if len(queries) != len(attn):
        raise ValueError("queries and attn must have the same length")
    dim = len(keys[0])
    scale = 1.0 / math.sqrt(dim)
    records: list[dict[str, object]] = []

    for row, t_raw in enumerate(qpos):
        t = int(t_raw)
        if t < 0 or t >= len(keys):
            raise ValueError("query position out of range")
        visible = t + 1
        budget = max(1, int(round(budget_ratio * visible)))
        q_raw = queries[row]
        q = tuple(x * scale for x in q_raw)  # effective query for the Lean model
        kv = keys[:visible]
        vv = values[:visible]
        qeff_norm = CK.norm(q)

        exact_weights = CK.softmax([CK.dot(q, k) for k in kv])
        exact_out = _output(exact_weights, vv)

        # --- eviction scores -------------------------------------------------
        # History row: first saved query (a prefix observation).  Window row:
        # previous saved query.  Oracle row: current query (not online).
        history = attn[0]
        window = attn[max(0, row - 1)]
        oracle = attn[row]
        eviction_sets = {
            "evict_cumulative": _topk(history[:visible], budget),
            "evict_window": _topk(window[:visible], budget),
            "evict_oracle": _topk(oracle[:visible], budget),
        }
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

        # --- merging ---------------------------------------------------------
        compress = compress_fn or CK.compress
        cache = compress(kv, vv, min(budget, visible), refine_steps=refine_steps)
        exact_mass, exact_means = cache._cluster_exact_stats(q)
        for method, bias in (("merge_nobias", False), ("merge_bias", True)):
            w = _cluster_weights(cache, q, bias=bias)
            out = _output(w, [c.rep_value for c in cache.clusters])
            records.append({
                "prompt": prompt_id, "layer": layer, "head": head,
                "qpos": t, "budget_ratio": budget_ratio, "method": method,
                "tv": CK.tv_dist(exact_mass, w),
                "out": CK.norm(CK.sub(
                    _output(exact_mass, exact_means),
                    out,
                )),
                "rho": cache.max_key_radius, "R": qeff_norm,
                "tv_bound": cache.certificate(q).tv_bound,
                "out_bound": cache.certificate(q).output_bound,
                "violation": int(
                    CK.tv_dist(exact_mass, w) >
                    cache.certificate(q).tv_bound + 1e-9 or
                    CK.norm(CK.sub(_output(exact_mass, exact_means), out)) >
                    cache.certificate(q).output_bound + 1e-9
                ),
                "fallback": 0,
                "fetch_fraction": 0.0,
            })

        # Key-only merging: same clusters and log-count bias, exact values.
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


def _mean_ci(values: Sequence[float], rng: random.Random,
             n_boot: int = 1000) -> dict[str, object]:
    if not values:
        return {"mean": None, "ci95": [None, None], "n": 0}
    mean = sum(values) / len(values)
    if len(values) < 2:
        return {"mean": mean, "ci95": [mean, mean], "n": len(values)}
    boots = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(len(values))] for _ in range(len(values))]
        boots.append(sum(sample) / len(sample))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot) - 1]
    return {"mean": mean, "ci95": [lo, hi], "n": len(values)}


def summarize(records: Sequence[dict[str, object]],
              *, targets: Sequence[float], seed: int = 0) -> dict[str, object]:
    rng = random.Random(seed)
    by_budget: dict[str, dict[str, object]] = {}
    budgets = sorted({float(r["budget_ratio"]) for r in records})
    methods = sorted({str(r["method"]) for r in records})
    for budget in budgets:
        subset = [r for r in records if float(r["budget_ratio"]) == budget]
        method_summary: dict[str, object] = {}
        for method in methods:
            rows = [r for r in subset if r["method"] == method]
            if not rows:
                continue
            method_summary[method] = {
                "tv": _mean_ci([float(r["tv"]) for r in rows], rng),
                "out": _mean_ci([float(r["out"]) for r in rows], rng),
                "rho": _mean_ci([float(r["rho"]) for r in rows], rng),
                "R": _mean_ci([float(r["R"]) for r in rows], rng),
                "tv_bound": _mean_ci([float(r["tv_bound"]) for r in rows], rng),
                "out_bound": _mean_ci([float(r["out_bound"]) for r in rows], rng),
                "violations": int(sum(int(r["violation"]) for r in rows)),
                "fallback": _mean_ci([float(r["fallback"]) for r in rows], rng),
                "fetch_fraction": _mean_ci(
                    [float(r.get("fetch_fraction", 0.0)) for r in rows], rng
                ),
                "n": len(rows),
            }
        by_budget[f"{budget:.3f}"] = {
            "methods": method_summary,
            "n_records": len(subset),
        }
    return {
        "targets": list(targets),
        "n_records": len(records),
        "budgets": by_budget,
    }


# ---------------------------------------------------------------------------
# NPZ loading and CLI


def load_npz(path: pathlib.Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Load one prompt file.  numpy is imported lazily so checks stay light."""
    import numpy as np

    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    keys = data["keys"].astype(np.float64).tolist()
    values = data["values"].astype(np.float64).tolist()
    queries = data["queries"].astype(np.float64).tolist()
    attn = data["attn"].astype(np.float64).tolist()
    qpos = data["qpos"].astype(int).tolist()
    layer_indices = data["layer_indices"].astype(int).tolist()
    head_indices = data["head_indices"].astype(int).tolist()
    heads = []
    for li, layer in enumerate(layer_indices):
        for hi, head in enumerate(head_indices):
            heads.append({
                "keys": keys[li][hi],
                "values": values[li][hi],
                "queries": queries[li][hi],
                "attn": attn[li][hi],
                "qpos": qpos,
                "layer": layer,
                "head": head,
            })
    return meta, heads


def evaluate_task(task):
    """Top-level worker for multiprocessing (must be picklable)."""
    head, budget, targets, prompt_id, refine_steps = task
    return evaluate_head(
        head["keys"], head["values"], head["queries"], head["attn"], head["qpos"],
        budget_ratio=budget, targets=targets, prompt_id=prompt_id,
        layer=int(head["layer"]), head=int(head["head"]),
        refine_steps=refine_steps,
    )


def run(args: argparse.Namespace) -> None:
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
    for path in files:
        meta, heads = load_npz(path)
        if args.max_heads:
            heads = heads[:args.max_heads]
        for head in heads:
            for budget in budgets:
                tasks.append((head, budget, targets, meta["prompt_id"],
                              args.refine_steps))

    records: list[dict[str, object]] = []
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, recs in enumerate(pool.map(evaluate_task, tasks, chunksize=1), 1):
                records.extend(recs)
                if i % 20 == 0 or i == len(tasks):
                    print(f"replayed {i}/{len(tasks)} head-budget tasks: "
                          f"{len(records)} records")
    else:
        for i, task in enumerate(tasks, 1):
            head, budget, task_targets, prompt_id, refine_steps = task
            records.extend(evaluate_head(
                head["keys"], head["values"], head["queries"],
                head["attn"], head["qpos"],
                budget_ratio=budget, targets=task_targets,
                prompt_id=prompt_id,
                layer=int(head["layer"]), head=int(head["head"]),
                refine_steps=refine_steps,
                compress_fn=compress_fn,
            ))
            if i % 20 == 0 or i == len(tasks):
                print(f"replayed {i}/{len(tasks)} head-budget tasks: "
                      f"{len(records)} records")

    summary = summarize(records, targets=targets, seed=args.seed)
    summary["config"] = {
        "input": str(input_dir),
        "budgets": budgets,
        "targets": targets,
        "refine_steps": args.refine_steps,
        "device": args.device,
        "workers": workers,
        "max_prompts": args.max_prompts,
        "max_heads": args.max_heads,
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
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--workers", type=int,
                        default=min(12, os.cpu_count() or 1),
                        help="CPU worker processes; use 1 for the GPU path")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
