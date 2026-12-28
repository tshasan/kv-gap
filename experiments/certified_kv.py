#!/usr/bin/env python3
"""Certified KV-cache compression: reference implementation.

This is the executable counterpart of the Lean development:

* `TauGap.kv_log_biased_merging_tv_bound`
  -> `CertifiedKVCache.tv_bound` and `log(count)` in `merged_attention`.

* `TauGap.kv_log_biased_merging_output_bound_centered`
  -> `CertifiedKVCache.output_bound`, with representatives centered at their
     mean.  Centering is valid because both attention weight vectors sum to
     one; the Lean theorem's original-value hypothesis is unused.
     `value_mode="exact"` is an offline weight-only / exact-conditional-value
     diagnostic: it calls `_cluster_exact_stats(q)` over the full uncompressed
     `cold_keys` and `cold_values`, so it is not a realizable online compressed
     cache mode.  Coarser partitions (smaller `B`, down to `B=1`) reduce the
     error toward zero because more averaging happens inside exact conditional
     means.

* `TauGap.orthogonal_eviction_floor`
  -> `slots_needed_for_tv`, a warning that a fixed small budget cannot
     guarantee a small worst-case error on high-rank keys.

`answer` is all-or-nothing exact fallback; `answer_partial` fetches the
largest-radius clusters first and uses a hybrid exact/merged distribution.  The
cache keeps the full cold keys and values so fallback is possible, so this
module measures error and fetch fraction, not memory saving.

The implementation is intentionally dependency-free so the certified
decisions can be tested without a deep-learning runtime.  A tensor backend can
reuse `Cluster`, `CertifiedKVCache.certificate`, and the fallback rule.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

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


def sub(a: Sequence[float], b: Sequence[float]) -> Vector:
    return tuple(x - y for x, y in zip(a, b))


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
    n_clusters: int = 0
    safe_clusters: tuple[int, ...] = ()
    fetched_clusters: tuple[int, ...] = ()

    def satisfies(self, target_tv: float | None, target_output: float | None) -> bool:
        if target_tv is not None and self.tv_bound > target_tv:
            return False
        if target_output is not None and self.output_bound > target_output:
            return False
        return True

    @property
    def fetch_fraction(self) -> float:
        if self.n_clusters <= 0:
            return 0.0
        return len(self.fetched_clusters) / self.n_clusters


@dataclass
class CertifiedKVCache:
    clusters: list[Cluster]
    cold_keys: list[Vector]
    cold_values: list[Vector]
    target_tv: float | None = None
    value_mode: str = "mean"

    def __post_init__(self) -> None:
        if self.value_mode not in ("mean", "exact"):
            raise ValueError("value_mode must be 'mean' or 'exact'")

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
    def value_center(self) -> Vector:
        """Common value shift used to tighten the output bound.

        Exact and merged attention both sum to one, so the output difference is
        unchanged if every value and representative is shifted by the same
        vector.  Centering representatives around their mean is therefore
        allowed, and is much tighter than bounding absolute value norms.
        """
        return mean([c.rep_value for c in self.clusters]) if self.clusters else ()

    @property
    def max_rep_value_norm(self) -> float:
        """Absolute representative norm (diagnostic only)."""
        return max((norm(c.rep_value) for c in self.clusters), default=0.0)

    @property
    def max_original_value_norm(self) -> float:
        """Absolute original value norm (diagnostic only)."""
        return max((norm(v) for v in self.cold_values), default=0.0)

    @property
    def centered_original_value_norm(self) -> float:
        """Centered original value radius (pre-query bound for exact values)."""
        if not self.cold_values:
            return 0.0
        center = self.value_center
        return max(norm(sub(v, center)) for v in self.cold_values)

    @property
    def centered_rep_value_norm(self) -> float:
        """`M` for the output theorem after centering representatives.

        The Lean theorem only needs `‖vBar c‖ ≤ M`; its original-value
        hypothesis is unused.  Centering makes the bound shift-invariant.
        """
        if not self.clusters:
            return 0.0
        center = self.value_center
        return max(norm(sub(c.rep_value, center)) for c in self.clusters)

    @property
    def value_norm_bound(self) -> float:
        return self.centered_rep_value_norm

    def certificate(self, q: Sequence[float]) -> Certificate:
        dim = len(self.cold_keys[0]) if self.cold_keys else len(self.clusters[0].rep_key)
        qv = _check_vector(q, dim, "query")
        r = norm(qv)
        rho = self.max_key_radius
        if self.value_mode == "exact":
            # Offline weight-only diagnostic: `_cluster_exact_stats(qv)` reads
            # the full uncompressed cold cache and computes exact conditional
            # value means, so the value-perturbation term is zero and M bounds
            # those means.  This is not a realizable online compressed cache
            # mode; smaller B (down to B=1) averages more keys inside each
            # conditional mean and drives the error toward zero.
            _, exact_means = self._cluster_exact_stats(qv)
            center = mean(exact_means)
            m = max(norm(sub(v, center)) for v in exact_means)
            rho_v = 0.0
        else:
            m = self.value_norm_bound
            rho_v = self.max_value_radius
        tvb = math.tanh(r * rho / 2.0)
        outb = 2.0 * m * tvb + rho_v
        n = len(self.clusters)
        return Certificate(tvb, outb, r, rho, rho_v, m,
                           n_clusters=n, safe_clusters=tuple(range(n)),
                           fetched_clusters=())

    def tv_bound(self, q: Sequence[float]) -> float:
        return self.certificate(q).tv_bound

    def output_bound(self, q: Sequence[float]) -> float:
        return self.certificate(q).output_bound

    def tv_bound_for_norm(self, query_norm: float) -> float:
        return math.tanh(query_norm * self.max_key_radius / 2.0)

    def output_bound_for_norm(self, query_norm: float) -> float:
        tvb = self.tv_bound_for_norm(query_norm)
        if self.value_mode == "exact":
            m = max(self.centered_rep_value_norm,
                    self.centered_original_value_norm)
            return 2.0 * m * tvb
        return 2.0 * self.value_norm_bound * tvb + self.max_value_radius

    def merged_attention(self, q: Sequence[float]) -> tuple[Vector, list[float], list[float]]:
        """Log-biased merged attention.

        The `+ log(count)` term is the count correction proved necessary by the
        zero-radius merging gap in `TauGap.EvictionTrap`.  With
        `value_mode="exact"` the output uses `_cluster_exact_stats` over the
        full cold cache; that is an offline diagnostic, not an online mode.
        """
        qv = _check_vector(q, len(self.clusters[0].rep_key), "query")
        logits = [dot(qv, c.rep_key) + math.log(c.count) for c in self.clusters]
        weights = softmax(logits)
        dim_v = len(self.clusters[0].rep_value)
        if self.value_mode == "exact":
            _, exact_means = self._cluster_exact_stats(qv)
            out = tuple(
                sum(w * exact_means[idx][j] for idx, w in enumerate(weights))
                for j in range(dim_v)
            )
        else:
            out = tuple(
                sum(w * c.rep_value[j] for w, c in zip(weights, self.clusters))
                for j in range(dim_v)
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

    def _cluster_exact_stats(
        self, q: Sequence[float]
    ) -> tuple[list[float], list[Vector]]:
        """Exact cluster masses and exact conditional value means.

        This reads every uncompressed key and value in `cold_keys` and
        `cold_values`, so it is only available in the offline diagnostic used
        by `value_mode="exact"`; it is not an online compressed-cache path.
        """
        if not self.cold_keys:
            raise ValueError("exact cluster stats require cold storage")
        qv = _check_vector(q, len(self.cold_keys[0]), "query")
        weights = softmax([dot(qv, k) for k in self.cold_keys])
        dim_v = len(self.cold_values[0])
        masses: list[float] = []
        means: list[Vector] = []
        for c in self.clusters:
            ids = c.members
            mass = sum(weights[i] for i in ids)
            masses.append(mass)
            if mass <= 0.0:
                means.append(c.rep_value)
                continue
            means.append(tuple(
                sum(weights[i] * self.cold_values[i][j] for i in ids) / mass
                for j in range(dim_v)
            ))
        return masses, means

    def _cluster_log_weights(
        self, q: Sequence[float], safe: set[int]
    ) -> list[float]:
        """Unnormalized log cluster weights for a partial-fallback set.

        Safe clusters use `q·kBar + log(count)`.  Fetched clusters use the exact
        log mass `log sum_i exp(q·k_i)`.  The ratio between the exact weight and
        the hybrid weight is 1 on fetched clusters and within `exp(±Rρ_c)` on
        safe clusters, so the global TV bound depends only on the safe radii.
        """
        if not self.cold_keys:
            raise ValueError("partial fallback requires cold storage")
        qv = _check_vector(q, len(self.cold_keys[0]), "query")
        logits: list[float] = []
        for idx, c in enumerate(self.clusters):
            if idx in safe:
                logits.append(dot(qv, c.rep_key) + math.log(c.count))
            else:
                vals = [dot(qv, self.cold_keys[i]) for i in c.members]
                peak = max(vals)
                logits.append(peak + math.log(
                    sum(math.exp(v - peak) for v in vals)
                ))
        return logits

    def partial_attention(
        self, q: Sequence[float], safe: Sequence[int]
    ) -> tuple[Vector, list[float], list[float]]:
        """Hybrid attention: merged weights for safe clusters, exact for fetched."""
        n = len(self.clusters)
        safe_set = set(safe)
        if any(i < 0 or i >= n for i in safe_set):
            raise ValueError("safe cluster index out of range")
        logits = self._cluster_log_weights(q, safe_set)
        weights = softmax(logits)
        dim_v = len(self.clusters[0].rep_value)
        if self.value_mode == "exact":
            _, exact_means = self._cluster_exact_stats(q)
            out = tuple(
                sum(w * exact_means[idx][j] for idx, w in enumerate(weights))
                for j in range(dim_v)
            )
        elif len(safe_set) == n:
            out = tuple(
                sum(w * c.rep_value[j] for w, c in zip(weights, self.clusters))
                for j in range(dim_v)
            )
        else:
            _, exact_means = self._cluster_exact_stats(q)
            out = tuple(
                sum(
                    w * (c.rep_value[j] if idx in safe_set else exact_means[idx][j])
                    for idx, (w, c) in enumerate(zip(weights, self.clusters))
                )
                for j in range(dim_v)
            )
        return out, weights, logits

    def partial_certificate(self, q: Sequence[float], safe: Sequence[int]) -> Certificate:
        """Certificate for a partial-fallback set.

        Fetched clusters are exact, so their ratio is 1 and their value error is
        zero.  The TV bound uses only the largest safe key radius, and the
        output bound uses only the largest safe value radius.  `M` covers the
        safe representatives and the fetched exact conditional value means,
        because both appear in the weight-error term.
        """
        n = len(self.clusters)
        safe_set = set(safe)
        if any(i < 0 or i >= n for i in safe_set):
            raise ValueError("safe cluster index out of range")
        safe_idx = sorted(safe_set)
        fetched_idx = [i for i in range(n) if i not in safe_set]
        dim = len(self.cold_keys[0]) if self.cold_keys else len(self.clusters[0].rep_key)
        qv = _check_vector(q, dim, "query")
        r = norm(qv)
        if safe_idx:
            safe_clusters = [self.clusters[i] for i in safe_idx]
            rho = max(c.key_radius for c in safe_clusters)
        else:
            rho = 0.0
        if self.value_mode == "exact":
            # Offline weight-only diagnostic: values are exact conditional
            # means computed by `_cluster_exact_stats(q)` from the full cold
            # cache, so only the weight-error term remains.  M covers those
            # exact conditional means.  This is not a deployable online mode;
            # coarser partitions (smaller B, down to B=1) average more keys in
            # each conditional mean and reduce the error toward zero.
            _, exact_means = self._cluster_exact_stats(q)
            center = mean(exact_means)
            m = max(norm(sub(v, center)) for v in exact_means)
            rho_v = 0.0
        else:
            if safe_idx:
                rho_v = max(c.value_radius for c in safe_clusters)
                center = mean([c.rep_value for c in safe_clusters])
                m_safe = max(norm(sub(c.rep_value, center)) for c in safe_clusters)
            else:
                rho_v = 0.0
                center = self.value_center
                m_safe = 0.0
            if fetched_idx:
                _, exact_means = self._cluster_exact_stats(q)
                m_fetched = max(norm(sub(exact_means[i], center))
                                for i in fetched_idx)
            else:
                m_fetched = 0.0
            m = max(m_safe, m_fetched)
        tvb = math.tanh(r * rho / 2.0)
        outb = 2.0 * m * tvb + rho_v
        return Certificate(tvb, outb, r, rho, rho_v, m,
                           n_clusters=n, safe_clusters=tuple(safe_idx),
                           fetched_clusters=tuple(fetched_idx))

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
            "fetch_fraction": 0.0 if use_merged else 1.0,
            "safe_clusters": tuple(range(len(self.clusters))) if use_merged else (),
            "fetched_clusters": () if use_merged else tuple(range(len(self.clusters))),
        }

    def answer_partial(
        self,
        q: Sequence[float],
        *,
        target_tv: float | None = None,
        target_output: float | None = None,
    ) -> dict[str, object]:
        """Certified answer with per-cluster fallback.

        Starts from the fully merged cache and fetches the largest-radius
        clusters until the certificate meets the target.  This is a greedy
        allocator, not an optimal one; it exists to measure the fetch fraction
        that a per-cluster certificate would require.
        """
        cert = self.certificate(q)
        target_tv = self.target_tv if target_tv is None else target_tv
        n = len(self.clusters)
        if cert.satisfies(target_tv, target_output):
            out, weights, logits = self.merged_attention(q)
            return {
                "mode": "merged",
                "output": out,
                "weights": weights,
                "logits": logits,
                "certificate": cert,
                "fetch_fraction": 0.0,
                "safe_clusters": tuple(range(n)),
                "fetched_clusters": (),
            }

        safe = set(range(n))
        order = sorted(
            range(n),
            key=lambda i: (self.clusters[i].key_radius,
                           self.clusters[i].value_radius),
            reverse=True,
        )
        for idx in order:
            safe.discard(idx)
            cert = self.partial_certificate(q, safe)
            if cert.satisfies(target_tv, target_output):
                break

        out, weights, logits = self.partial_attention(q, safe)
        if not safe:
            mode = "exact"
        elif len(safe) == n:
            mode = "merged"
        else:
            mode = "partial"
        return {
            "mode": mode,
            "output": out,
            "weights": weights,
            "logits": logits,
            "certificate": cert,
            "fetch_fraction": cert.fetch_fraction,
            "safe_clusters": tuple(sorted(safe)),
            "fetched_clusters": cert.fetched_clusters,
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
        return norm(sub(om, oe))

    def partial_tv_vs_exact(self, q: Sequence[float], safe: Sequence[int]) -> float:
        _, wh, _ = self.partial_attention(q, safe)
        masses, _ = self._cluster_exact_stats(q)
        return tv_dist(wh, masses)

    def partial_output_error_vs_exact(
        self, q: Sequence[float], safe: Sequence[int]
    ) -> float:
        op, _, _ = self.partial_attention(q, safe)
        oe, _, _ = self.exact_attention(q)
        return norm(sub(op, oe))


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
    # Maintain each point's distance to the nearest chosen center.  Updating
    # one distance array per new center is O(n * B * d); recomputing the min
    # over all centers each step is O(n * B^2 * d) and dominates long replays.
    min_dist = [dist(key, keys[first]) for key in keys]
    while len(centers) < budget:
        best_i = -1
        best_d = -1.0
        for i in range(n):
            if i in chosen:
                continue
            if min_dist[i] > best_d:
                best_d = min_dist[i]
                best_i = i
        if best_i < 0:
            break
        new_center = keys[best_i]
        centers.append(new_center)
        chosen.add(best_i)
        for i in range(n):
            if i in chosen:
                continue
            d = dist(keys[i], new_center)
            if d < min_dist[i]:
                min_dist[i] = d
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
    value_mode: str = "mean",
) -> CertifiedKVCache:
    """Compress keys/values into at most `budget` log-biased clusters.

    This uses deterministic farthest-first initialization followed by Lloyd
    refinement.  The important part is not the clusterer: it is that every
    cluster carries its count and radius, so the Lean bound is computable at
    query time.  `value_mode="exact"` is an offline diagnostic only; see the
    module docstring.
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
    return CertifiedKVCache(clusters=clusters, cold_keys=ks, cold_values=vs,
                            value_mode=value_mode)


def compress_to_target(
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    *,
    target_tv: float,
    query_norm: float,
    max_slots: int,
    refine_steps: int = 4,
    value_mode: str = "mean",
) -> CertifiedKVCache:
    """Use the smallest slot budget that certifies the target TV error.

    Returns the best cache found.  If the target is infeasible within
    `max_slots`, the returned cache's certificate reports the residual risk.
    """
    if max_slots <= 0:
        raise ValueError("max_slots must be positive")
    target_tv = min(max(target_tv, 0.0), 0.999999999)
    best = compress(keys, values, 1, refine_steps=refine_steps,
                    value_mode=value_mode)
    if required_radius(target_tv, query_norm) == math.inf:
        return best
    for slots in range(2, min(max_slots, len(keys)) + 1):
        best = compress(keys, values, slots, refine_steps=refine_steps,
                        value_mode=value_mode)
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
    target_output: float | None = None,
    query_norms: Sequence[float] | None = None,
    refine_steps: int = 2,
    value_mode: str = "mean",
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
        compress(keys, values, 1, refine_steps=refine_steps,
                 value_mode=value_mode)
        for keys, values in heads
    ]
    while sum(slots) < total_slots:
        tv_res = [caches[i].tv_bound_for_norm(norms[i]) for i in range(n_heads)]
        out_res = [caches[i].output_bound_for_norm(norms[i]) for i in range(n_heads)]
        tv_ok = target_tv is None or max(tv_res, default=0.0) <= target_tv
        out_ok = (target_output is None or
                  max(out_res, default=0.0) <= target_output)
        if tv_ok and out_ok:
            break
        # If the output target is the binding constraint, spend the next slot
        # on the head with the largest output residual; otherwise use TV.
        residual = out_res if (target_output is not None and not out_ok) else tv_res
        # Pick the head with the largest residual that can still be split.
        candidates = [i for i in range(n_heads) if slots[i] < len(heads[i][0])]
        if not candidates:
            break
        i = max(candidates, key=lambda j: residual[j])
        slots[i] += 1
        caches[i] = compress(heads[i][0], heads[i][1], slots[i],
                             refine_steps=refine_steps, value_mode=value_mode)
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
