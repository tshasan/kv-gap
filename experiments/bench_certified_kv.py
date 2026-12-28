#!/usr/bin/env python3
"""Synthetic comparison of eviction, biased merging, and certified fallback.

This benchmark is deliberately dependency-free.  It is not a substitute for a
real LLM passkey test; it is the controlled measurement layer that isolates the
mechanisms proved in Lean: history-based eviction, missing count bias, and the
query-aware certificate.

Run:
    python3 experiments/bench_certified_kv.py
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Sequence

import certified_kv as CK


@dataclass
class Scenario:
    name: str
    keys: list[CK.Vector]
    values: list[CK.Vector]
    prefix_queries: list[CK.Vector]
    final_queries: list[CK.Vector]
    budget: int
    target_tv: float = 0.5


def random_vector(rng: random.Random, dim: int, scale: float = 1.0) -> CK.Vector:
    return tuple(scale * rng.gauss(0.0, 1.0) for _ in range(dim))


def clustered_scenario(rng: random.Random, n: int = 192, dim: int = 12,
                       n_centers: int = 8, radius: float = 0.15) -> Scenario:
    centers = [random_vector(rng, dim) for _ in range(n_centers)]
    keys = []
    for _ in range(n):
        c = rng.choice(centers)
        keys.append(tuple(x + rng.gauss(0.0, radius) for x in c))
    values = [random_vector(rng, dim) for _ in range(n)]
    prefix = [random_vector(rng, dim) for _ in range(8)]
    final = [random_vector(rng, dim) for _ in range(32)]
    return Scenario("clustered", keys, values, prefix, final, budget=16)


def duplicate_scenario(rng: random.Random, unique: int = 8, repeats: int = 24,
                       dim: int = 8) -> Scenario:
    base = [random_vector(rng, dim) for _ in range(unique)]
    keys = [k for k in base for _ in range(repeats)]
    values = [random_vector(rng, dim) for _ in keys]
    prefix = [random_vector(rng, dim) for _ in range(8)]
    final = [random_vector(rng, dim) for _ in range(32)]
    return Scenario("duplicates", keys, values, prefix, final, budget=unique)


def duplicate_gap_scenario(rng: random.Random, m: int = 32, dim: int = 8) -> Scenario:
    # Unequal cluster sizes are where the missing log-count bias appears.
    k0 = random_vector(rng, dim)
    k1 = random_vector(rng, dim)
    keys = [k0] * m + [k1]
    values = [random_vector(rng, dim) for _ in keys]
    prefix = [random_vector(rng, dim) for _ in range(8)]
    final = [random_vector(rng, dim) for _ in range(32)]
    return Scenario("duplicate_gap", keys, values, prefix, final, budget=2,
                    target_tv=0.1)


def orthonormal_scenario(rng: random.Random, dim: int = 48) -> Scenario:
    keys = []
    for i in range(dim):
        keys.append(tuple(1.0 if j == i else 0.0 for j in range(dim)))
    values = [random_vector(rng, dim) for _ in range(dim)]
    prefix = [random_vector(rng, dim) for _ in range(8)]
    final = [random_vector(rng, dim) for _ in range(32)]
    return Scenario("orthonormal", keys, values, prefix, final, budget=12)


def eviction_trap_scenario(budget: int = 16, eps: float = 0.1) -> Scenario:
    # key 0 is e0, every other key is e1.  Prefix -e0 makes key 0 vanish from
    # cumulative attention; final c*e0 makes it dominate.
    keys = [(1.0, 0.0)] + [(0.0, 1.0)] * budget
    values = [(1.0, 0.0)] + [(-1.0, 0.0)] * budget
    c = math.log((1.0 - eps) * budget / eps + 1.0)
    prefix = [(-1.0, 0.0)] * 4
    final = [(c, 0.0) for _ in range(16)]
    return Scenario("eviction_trap", keys, values, prefix, final,
                    budget=budget, target_tv=0.1)


def cumulative_scores(keys: Sequence[CK.Vector],
                      prefix_queries: Sequence[CK.Vector]) -> list[float]:
    scores = [0.0] * len(keys)
    for q in prefix_queries:
        w = CK.softmax([CK.dot(q, k) for k in keys])
        scores = [a + b for a, b in zip(scores, w)]
    return scores


def eviction_attention(keys: Sequence[CK.Vector],
                       values: Sequence[CK.Vector],
                       q: CK.Vector,
                       keep: Sequence[int]) -> tuple[CK.Vector, list[float], list[float]]:
    keep_set = set(keep)
    logits = [CK.dot(q, k) for k in keys]
    kept_logits = [logits[i] if i in keep_set else -math.inf for i in range(len(keys))]
    weights = CK.softmax(kept_logits)
    out = tuple(
        sum(w * v[j] for w, v in zip(weights, values))
        for j in range(len(values[0]))
    )
    return out, weights, logits


def cluster_weights(cache: CK.CertifiedKVCache, q: CK.Vector,
                    *, bias: bool) -> list[float]:
    logits = [CK.dot(q, c.rep_key) + (math.log(c.count) if bias else 0.0)
              for c in cache.clusters]
    return CK.softmax(logits)


def exact_cluster_mass(cache: CK.CertifiedKVCache, q: CK.Vector) -> list[float]:
    _, weights, _ = cache.exact_attention(q)
    return [sum(weights[i] for i in c.members) for c in cache.clusters]


def evaluate(scenario: Scenario) -> dict[str, object]:
    rng = random.Random(1234)
    keys, values = scenario.keys, scenario.values
    cache = CK.compress(keys, values, scenario.budget)
    exact_value_cache = CK.compress(keys, values, scenario.budget, value_mode="exact")
    scores = cumulative_scores(keys, scenario.prefix_queries)
    keep = sorted(range(len(keys)), key=lambda i: scores[i], reverse=True)[:scenario.budget]

    rows: dict[str, list[float]] = {
        "evict_tv": [], "evict_out": [],
        "nobias_tv": [], "nobias_out": [],
        "bias_tv": [], "bias_out": [],
        "cert_tv": [], "cert_out": [], "cert_output_bound": [],
        "cert_bound": [], "cert_violation": [],
        "cert_exact_fallback": [],
        "partial_fetch_fraction": [], "partial_tv": [], "partial_out": [],
        "partial_cert_tv": [], "partial_cert_out": [],
        "partial_violation": [],
        "exactval_tv": [], "exactval_out": [], "exactval_bound": [],
        "exactval_violation": [],
    }

    for q in scenario.final_queries:
        exact_out, exact_w, _ = cache.exact_attention(q)
        exact_cluster = exact_cluster_mass(cache, q)

        ev_out, ev_w, _ = eviction_attention(keys, values, q, keep)
        rows["evict_tv"].append(CK.tv_dist(exact_w, ev_w))
        rows["evict_out"].append(CK.norm(tuple(a - b for a, b in zip(exact_out, ev_out))))

        nb_w = cluster_weights(cache, q, bias=False)
        nb_out = tuple(
            sum(w * c.rep_value[j] for w, c in zip(nb_w, cache.clusters))
            for j in range(len(values[0]))
        )
        rows["nobias_tv"].append(CK.tv_dist(exact_cluster, nb_w))
        rows["nobias_out"].append(
            CK.norm(tuple(a - b for a, b in zip(exact_out, nb_out)))
        )

        b_w = cluster_weights(cache, q, bias=True)
        b_out = tuple(
            sum(w * c.rep_value[j] for w, c in zip(b_w, cache.clusters))
            for j in range(len(values[0]))
        )
        rows["bias_tv"].append(CK.tv_dist(exact_cluster, b_w))
        rows["bias_out"].append(
            CK.norm(tuple(a - b for a, b in zip(exact_out, b_out)))
        )

        cert = cache.certificate(q)
        rows["cert_bound"].append(cert.tv_bound)
        rows["cert_output_bound"].append(cert.output_bound)
        rows["cert_tv"].append(rows["bias_tv"][-1])
        rows["cert_out"].append(rows["bias_out"][-1])
        rows["cert_violation"].append(
            1.0 if rows["bias_tv"][-1] > cert.tv_bound + 1e-9 else 0.0
        )

        ans = cache.answer(q, target_tv=scenario.target_tv)
        rows["cert_exact_fallback"].append(1.0 if ans["mode"] == "exact" else 0.0)

        ans_partial = cache.answer_partial(q, target_tv=scenario.target_tv)
        pcert = ans_partial["certificate"]
        partial_tv = CK.tv_dist(exact_cluster, ans_partial["weights"])
        partial_out = CK.norm(CK.sub(exact_out, ans_partial["output"]))
        rows["partial_fetch_fraction"].append(ans_partial["fetch_fraction"])
        rows["partial_tv"].append(partial_tv)
        rows["partial_out"].append(partial_out)
        rows["partial_cert_tv"].append(pcert.tv_bound)
        rows["partial_cert_out"].append(pcert.output_bound)
        rows["partial_violation"].append(
            1.0 if partial_tv > pcert.tv_bound + 1e-9 or
            partial_out > pcert.output_bound + 1e-9 else 0.0
        )

        # Key-only merging: same merged weights, exact conditional values.
        ev_cert = exact_value_cache.certificate(q)
        ev_tv = exact_value_cache.tv_vs_exact(q)
        ev_out = exact_value_cache.output_error_vs_exact(q)
        rows["exactval_tv"].append(ev_tv)
        rows["exactval_out"].append(ev_out)
        rows["exactval_bound"].append(ev_cert.output_bound)
        rows["exactval_violation"].append(
            1.0 if ev_tv > ev_cert.tv_bound + 1e-9 or
            ev_out > ev_cert.output_bound + 1e-9 else 0.0
        )

    summary = {
        "scenario": scenario.name,
        "n_keys": len(keys),
        "dim": len(keys[0]),
        "budget": scenario.budget,
        "slots_used": cache.slots,
        "rho": cache.max_key_radius,
        "rho_v": cache.max_value_radius,
        "M": cache.value_norm_bound,
    }
    for key, vals in rows.items():
        summary[key] = mean(vals) if vals else 0.0
    return summary


def main() -> None:
    rng = random.Random(2024)
    scenarios = [
        clustered_scenario(rng),
        duplicate_scenario(rng),
        duplicate_gap_scenario(rng),
        orthonormal_scenario(rng),
        eviction_trap_scenario(),
    ]
    results = [evaluate(s) for s in scenarios]
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "bench_certified_kv.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    header = (
        f"{'scenario':18s} {'slots':>5s} {'rho':>7s} "
        f"{'evictTV':>8s} {'noBiasTV':>9s} {'biasTV':>7s} "
        f"{'evictOut':>9s} {'noBiasOut':>10s} {'biasOut':>8s} {'outBound':>9s} "
        f"{'exactValOut':>11s} {'exactValBnd':>11s} "
        f"{'fallback':>9s} {'partFetch':>9s} {'partTV':>8s} {'partOut':>8s} "
        f"{'viol':>5s}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['scenario']:18s} {r['slots_used']:5d} {r['rho']:7.3f} "
            f"{r['evict_tv']:8.4f} {r['nobias_tv']:9.4f} {r['bias_tv']:7.4f} "
            f"{r['evict_out']:9.4f} {r['nobias_out']:10.4f} {r['bias_out']:8.4f} "
            f"{r['cert_output_bound']:9.4f} "
            f"{r['exactval_out']:11.4f} {r['exactval_bound']:11.4f} "
            f"{r['cert_exact_fallback']:9.2f} {r['partial_fetch_fraction']:9.2f} "
            f"{r['partial_tv']:8.4f} {r['partial_out']:8.4f} "
            f"{r['cert_violation'] + r['partial_violation']:5.2f}"
        )
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
