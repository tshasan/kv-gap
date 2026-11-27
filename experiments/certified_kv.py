#!/usr/bin/env python3
"""Certified KV-cache compression: reference implementation.

This is the executable counterpart of the Lean development:

* `KvGap.kv_log_biased_merging_tv_bound`
  -> `CertifiedKVCache.tv_bound` and `log(count)` in `merged_attention`.

* `KvGap.kv_log_biased_merging_output_bound`
  -> `CertifiedKVCache.output_bound`.

* `KvGap.orthogonal_eviction_floor`
  -> `slots_needed_for_tv`, a warning that a fixed small budget cannot
     guarantee a small worst-case error on high-rank keys.

The implementation is intentionally dependency-free so the certified
decisions can be tested without a deep-learning runtime.  A tensor backend can
reuse `Cluster`, `CertifiedKVCache.certificate`, and the fallback rule.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable, Sequence

Vector = tuple[float, ...]


# ---------------------------------------------------------------------------
# Small vector helpers


def _check_vector(v: Sequence[float], dim: int, what: str) -> Vector:
    if len(v) != dim:
        raise ValueError(f"{what} has dimension {len(v)}, expected {dim}")
    return tuple(float(x) for x in v)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(a: Sequence[float]) -> float:
    return math.sqrt(dot(a, a))


def dist(a: Sequence[float], b: Sequence[float]) -> float:
    return norm(tuple(x - y for x, y in zip(a, b)))


def mean(vectors: Sequence[Sequence[float]]) -> Vector:
    if not vectors:
        raise ValueError("mean of an empty collection")
    n = len(vectors)
    return tuple(sum(v[j] for v in vectors) / n for j in range(len(vectors[0])))


def softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [x / total for x in exps]


def tv_dist(p: Sequence[float], q: Sequence[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def required_radius(target_tv: float, query_norm: float) -> float:
    """Largest cluster radius that certifies `TV <= target_tv`.

    From the Lean theorem: TV <= tanh(R * rho / 2).
    """
    if target_tv <= 0.0:
        return 0.0
    if target_tv >= 1.0:
        return math.inf
    if query_norm <= 0.0:
        return math.inf
    return 2.0 * math.atanh(target_tv) / query_norm


def slots_needed_for_tv(query_norm: float, target_tv: float) -> float:
    """Worst-case slot lower bound from the orthonormal floor.

    On B+1 orthonormal keys, some query of norm R has TV at least
    e^R / (e^R + B).  Returning the B needed for the target makes the
    infeasibility of very small budgets explicit.
    """
    if target_tv <= 0.0:
        return math.inf
    if target_tv >= 1.0:
        return 0.0
    e = math.exp(max(0.0, query_norm))
    return e * (1.0 - target_tv) / target_tv


# ---------------------------------------------------------------------------
# Clusters and cache


@dataclass(frozen=True)
class Cluster:
    rep_key: Vector
    rep_value: Vector
    count: int
    key_radius: float
    value_radius: float
    members: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.count <= 0:
            raise ValueError("cluster count must be positive")
        if self.key_radius < 0.0 or self.value_radius < 0.0:
            raise ValueError("radii must be nonnegative")


@dataclass(frozen=True)
class Certificate:
    tv_bound: float
    output_bound: float
    query_norm: float
    max_key_radius: float
    max_value_radius: float
    value_norm_bound: float

    def satisfies(self, target_tv: float | None, target_output: float | None) -> bool:
        if target_tv is not None and self.tv_bound > target_tv:
            return False
        if target_output is not None and self.output_bound > target_output:
            return False
        return True


@dataclass
class CertifiedKVCache:
    clusters: list[Cluster]
    cold_keys: list[Vector]
    cold_values: list[Vector]
    target_tv: float | None = None

    @property
    def slots(self) -> int:
        return len(self.clusters)

    @property
    def max_key_radius(self) -> float:
        return max((c.key_radius for c in self.clusters), default=0.0)

    @property
    def max_value_radius(self) -> float:
        return max((c.value_radius for c in self.clusters), default=0.0)

    @property
    def max_rep_value_norm(self) -> float:
        return max((norm(c.rep_value) for c in self.clusters), default=0.0)

    @property
    def max_original_value_norm(self) -> float:
        return max((norm(v) for v in self.cold_values), default=0.0)

    @property
    def value_norm_bound(self) -> float:
        """M covering both original values and merged representatives.

        The Lean output theorem assumes `‖v i‖ ≤ M` and `‖vBar c‖ ≤ M`.
        Using the max of both makes the certificate discharge both hypotheses.
        """
        return max(self.max_rep_value_norm, self.max_original_value_norm)

    def certificate(self, q: Sequence[float]) -> Certificate:
        dim = len(self.cold_keys[0]) if self.cold_keys else len(self.clusters[0].rep_key)
        qv = _check_vector(q, dim, "query")
        r = norm(qv)
        rho = self.max_key_radius
        rho_v = self.max_value_radius
        m = self.value_norm_bound
        tvb = math.tanh(r * rho / 2.0)
        outb = 2.0 * m * tvb + rho_v
        return Certificate(tvb, outb, r, rho, rho_v, m)

    def tv_bound(self, q: Sequence[float]) -> float:
        return self.certificate(q).tv_bound

    def output_bound(self, q: Sequence[float]) -> float:
        return self.certificate(q).output_bound

    def tv_bound_for_norm(self, query_norm: float) -> float:
        return math.tanh(query_norm * self.max_key_radius / 2.0)

    def output_bound_for_norm(self, query_norm: float) -> float:
        return (2.0 * self.value_norm_bound *
                self.tv_bound_for_norm(query_norm) + self.max_value_radius)

    def merged_attention(self, q: Sequence[float]) -> tuple[Vector, list[float], list[float]]:
        """Log-biased merged attention.

        The `+ log(count)` term is the count correction proved necessary by the
        zero-radius merging gap in `KvGap.EvictionTrap`.
        """
        qv = _check_vector(q, len(self.clusters[0].rep_key), "query")
        logits = [dot(qv, c.rep_key) + math.log(c.count) for c in self.clusters]
        weights = softmax(logits)
        out = tuple(
            sum(w * c.rep_value[j] for w, c in zip(weights, self.clusters))
            for j in range(len(self.clusters[0].rep_value))
        )
        return out, weights, logits

    def exact_attention(self, q: Sequence[float]) -> tuple[Vector, list[float], list[float]]:
        if not self.cold_keys:
            raise ValueError("exact fallback requested but cold storage is empty")
        qv = _check_vector(q, len(self.cold_keys[0]), "query")
        logits = [dot(qv, k) for k in self.cold_keys]
        weights = softmax(logits)
        out = tuple(
            sum(w * v[j] for w, v in zip(weights, self.cold_values))
            for j in range(len(self.cold_values[0]))
        )
        return out, weights, logits

    def answer(
        self,
        q: Sequence[float],
        *,
        target_tv: float | None = None,
        target_output: float | None = None,
    ) -> dict[str, object]:
        """Return a certified answer, falling back to exact attention if needed."""
        cert = self.certificate(q)
        target_tv = self.target_tv if target_tv is None else target_tv
        use_merged = cert.satisfies(target_tv, target_output)
        if use_merged:
            out, weights, logits = self.merged_attention(q)
            mode = "merged"
        else:
            out, weights, logits = self.exact_attention(q)
            mode = "exact"
        return {
            "mode": mode,
            "output": out,
            "weights": weights,
            "logits": logits,
            "certificate": cert,
        }

    def tv_vs_exact(self, q: Sequence[float]) -> float:
        """TV between the merged cluster distribution and exact cluster mass.

        This is the quantity bounded by the Lean theorem.  The exact attention
        weights are aggregated over each cluster's original keys.
        """
        _, wm, _ = self.merged_attention(q)
        _, we, _ = self.exact_attention(q)
        exact_cluster = [sum(we[i] for i in c.members) for c in self.clusters]
        return tv_dist(wm, exact_cluster)

    def output_error_vs_exact(self, q: Sequence[float]) -> float:
        om, _, _ = self.merged_attention(q)
        oe, _, _ = self.exact_attention(q)
        return norm(tuple(a - b for a, b in zip(om, oe)))


# ---------------------------------------------------------------------------
# Clustering


def _farthest_first_centers(keys: Sequence[Vector], budget: int) -> list[Vector]:
    n = len(keys)
    budget = min(budget, n)
    # Start from the longest key; this is deterministic and keeps the origin
    # from becoming an arbitrary first center.
    first = max(range(n), key=lambda i: (norm(keys[i]), -i))
    centers = [keys[first]]
    chosen = {first}
    while len(centers) < budget:
        best_i = -1
        best_d = -1.0
        for i, key in enumerate(keys):
            if i in chosen:
                continue
            d = min(dist(key, c) for c in centers)
            if d > best_d:
                best_d = d
                best_i = i
        if best_i < 0:
            break
        centers.append(keys[best_i])
        chosen.add(best_i)
    return centers


def _assign(keys: Sequence[Vector], centers: Sequence[Vector]) -> list[int]:
    labels: list[int] = []
    for key in keys:
        best = 0
        best_d = dist(key, centers[0])
        for j in range(1, len(centers)):
            d = dist(key, centers[j])
            if d < best_d:
                best = j
                best_d = d
        labels.append(best)
    return labels


def _build_clusters(
    keys: Sequence[Vector],
    values: Sequence[Vector],
    labels: Sequence[int],
    n_centers: int,
) -> list[Cluster]:
    clusters: list[Cluster] = []
    for j in range(n_centers):
        idx = [i for i, label in enumerate(labels) if label == j]
        if not idx:
            continue
        rep_key = mean([keys[i] for i in idx])
        rep_value = mean([values[i] for i in idx])
        key_radius = max(dist(keys[i], rep_key) for i in idx)
        value_radius = max(dist(values[i], rep_value) for i in idx)
        clusters.append(Cluster(rep_key, rep_value, len(idx), key_radius,
                                value_radius, tuple(idx)))
    return clusters


def compress(
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    budget: int,
    *,
    refine_steps: int = 4,
) -> CertifiedKVCache:
    """Compress keys/values into at most `budget` log-biased clusters.

    This uses deterministic farthest-first initialization followed by Lloyd
    refinement.  The important part is not the clusterer: it is that every
    cluster carries its count and radius, so the Lean bound is computable at
    query time.
    """
    if not keys or not values:
        raise ValueError("keys and values must be nonempty")
    if len(keys) != len(values):
        raise ValueError("keys and values must have the same length")
    if budget <= 0:
        raise ValueError("budget must be positive")
    dim_k = len(keys[0])
    dim_v = len(values[0])
    ks = [_check_vector(k, dim_k, "key") for k in keys]
    vs = [_check_vector(v, dim_v, "value") for v in values]

    budget = min(budget, len(ks))
    centers = _farthest_first_centers(ks, budget)
    labels = _assign(ks, centers)

    for _ in range(max(0, refine_steps)):
        new_centers: list[Vector] = []
        for j in range(len(centers)):
            idx = [i for i, label in enumerate(labels) if label == j]
            new_centers.append(mean([ks[i] for i in idx]) if idx else centers[j])
        new_labels = _assign(ks, new_centers)
        if new_labels == labels and new_centers == centers:
            break
        centers, labels = new_centers, new_labels

    clusters = _build_clusters(ks, vs, labels, len(centers))
    return CertifiedKVCache(clusters=clusters, cold_keys=ks, cold_values=vs)


def compress_to_target(
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    *,
    target_tv: float,
    query_norm: float,
    max_slots: int,
    refine_steps: int = 4,
) -> CertifiedKVCache:
    """Use the smallest slot budget that certifies the target TV error.

    Returns the best cache found.  If the target is infeasible within
    `max_slots`, the returned cache's certificate reports the residual risk.
    """
    if max_slots <= 0:
        raise ValueError("max_slots must be positive")
    target_tv = min(max(target_tv, 0.0), 0.999999999)
    best = compress(keys, values, 1, refine_steps=refine_steps)
    if required_radius(target_tv, query_norm) == math.inf:
        return best
    for slots in range(2, min(max_slots, len(keys)) + 1):
        best = compress(keys, values, slots, refine_steps=refine_steps)
        # Check at the requested query norm via a unit vector proxy.
        rho = best.max_key_radius
        if math.tanh(query_norm * rho / 2.0) <= target_tv:
            return best
    return best


# ---------------------------------------------------------------------------
# Multi-head budget allocation


def allocate_slots(
    heads: Sequence[tuple[Sequence[Sequence[float]], Sequence[Sequence[float]]]],
    total_slots: int,
    *,
    target_tv: float | None = None,
    query_norms: Sequence[float] | None = None,
    refine_steps: int = 2,
) -> list[CertifiedKVCache]:
    """Greedily spend slots on the heads with the largest certified error.

    This is a simple, deterministic allocator.  It is not claimed optimal; its
    purpose is to make the certificate a first-class budget signal instead of
    giving every head the same compression ratio.
    """
    n_heads = len(heads)
    if n_heads == 0:
        return []
    if total_slots < n_heads:
        raise ValueError("total_slots must be at least the number of heads")
    norms = list(query_norms) if query_norms is not None else [1.0] * n_heads
    if len(norms) != n_heads:
        raise ValueError("query_norms must match heads")

    slots = [1] * n_heads
    caches = [
        compress(keys, values, 1, refine_steps=refine_steps)
        for keys, values in heads
    ]
    while sum(slots) < total_slots:
        residual = [caches[i].tv_bound_for_norm(norms[i]) for i in range(n_heads)]
        if target_tv is not None and max(residual, default=0.0) <= target_tv:
            break
        # Pick the head with the largest residual that can still be split.
        candidates = [i for i in range(n_heads) if slots[i] < len(heads[i][0])]
        if not candidates:
            break
        i = max(candidates, key=lambda j: residual[j])
        slots[i] += 1
        caches[i] = compress(heads[i][0], heads[i][1], slots[i],
                             refine_steps=refine_steps)
    return caches


# ---------------------------------------------------------------------------
# Diagnostics / small benchmark


def random_vector(rng: random.Random, dim: int) -> Vector:
    return tuple(rng.gauss(0.0, 1.0) for _ in range(dim))


def main() -> None:
    rng = random.Random(0)
    n, dim = 256, 16
    keys = [random_vector(rng, dim) for _ in range(n)]
    values = [random_vector(rng, dim) for _ in range(n)]
    cache = compress(keys, values, budget=32)
    print(f"slots={cache.slots} rho={cache.max_key_radius:.4f} "
          f"rho_v={cache.max_value_radius:.4f} M={cache.value_norm_bound:.4f}")
    worst_tv = 0.0
    worst_out = 0.0
    violations = 0
    for _ in range(200):
        q = random_vector(rng, dim)
        cert = cache.certificate(q)
        tv = cache.tv_vs_exact(q)
        out = cache.output_error_vs_exact(q)
        worst_tv = max(worst_tv, tv)
        worst_out = max(worst_out, out)
        if tv > cert.tv_bound + 1e-9 or out > cert.output_bound + 1e-9:
            violations += 1
    print(f"sampled worst TV={worst_tv:.6f}, worst output error={worst_out:.6f}")
    print(f"certificate violations: {violations}/200")
    print(f"orthonormal floor for R=4, target=0.1: "
          f"B >= {slots_needed_for_tv(4.0, 0.1):.3e} slots")


if __name__ == "__main__":
    main()
