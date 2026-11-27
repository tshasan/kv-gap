#!/usr/bin/env python3
"""Adversarial checks for the certified KV reference implementation."""

import importlib.util
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "certified_kv", ROOT / "experiments" / "certified_kv.py"
)
CK = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = CK
SPEC.loader.exec_module(CK)


def test_duplicate_bias() -> None:
    m = 16
    k0 = (1.0, 0.0)
    k1 = (0.0, 1.0)
    keys = [k0] * m + [k1]
    values = [(1.0, 0.0)] * m + [(0.0, 1.0)]
    cache = CK.compress(keys, values, budget=2)
    q = (2.0, 0.25)
    # With the log-count bias the merged distribution matches exact attention.
    tv_biased = cache.tv_vs_exact(q)
    assert tv_biased < 1e-12, tv_biased

    # Without the bias the zero-radius gap is visible.
    exact_logits = [CK.dot(q, k) for k in keys]
    exact = CK.softmax(exact_logits)
    exact_cluster = [sum(exact[:m]), exact[m]]
    no_bias = CK.softmax([CK.dot(q, k0), CK.dot(q, k1)])
    got = CK.tv_dist(exact_cluster, no_bias)
    delta = CK.dot(q, k1) - CK.dot(q, k0)
    want = ((m - 1) * math.exp(delta)) / (
        (m + math.exp(delta)) * (1.0 + math.exp(delta))
    )
    assert abs(got - want) < 1e-12, (got, want)
    print(f"duplicate bias: biased TV={tv_biased:.3g}, unbiased TV={got:.6f}")


def test_certificate_on_random_queries() -> None:
    rng = random.Random(7)
    n, dim = 96, 8
    keys = [CK.random_vector(rng, dim) for _ in range(n)]
    values = [CK.random_vector(rng, dim) for _ in range(n)]
    cache = CK.compress(keys, values, budget=16)
    for _ in range(100):
        q = CK.random_vector(rng, dim)
        cert = cache.certificate(q)
        assert cache.tv_vs_exact(q) <= cert.tv_bound + 1e-10
        assert cache.output_error_vs_exact(q) <= cert.output_bound + 1e-10
    print(f"certificate random: rho={cache.max_key_radius:.4f}, 100 queries OK")


def test_partial_fallback() -> None:
    rng = random.Random(17)
    n, dim = 96, 8
    keys = [CK.random_vector(rng, dim) for _ in range(n)]
    values = [CK.random_vector(rng, dim) for _ in range(n)]
    cache = CK.compress(keys, values, budget=16)
    nclusters = len(cache.clusters)
    for _ in range(20):
        q = CK.random_vector(rng, dim)

        # All safe must reproduce the full certificate.
        cert_all = cache.partial_certificate(q, range(nclusters))
        full = cache.certificate(q)
        assert abs(cert_all.tv_bound - full.tv_bound) < 1e-12
        assert abs(cert_all.output_bound - full.output_bound) < 1e-12

        # Fetching every cluster is exact.
        cert_none = cache.partial_certificate(q, [])
        assert cert_none.tv_bound == 0.0
        assert cert_none.output_bound == 0.0
        assert cache.partial_tv_vs_exact(q, []) < 1e-10
        assert cache.partial_output_error_vs_exact(q, []) < 1e-10

        # Arbitrary safe subsets must satisfy the partial certificate.
        for _ in range(3):
            safe = [i for i in range(nclusters) if rng.random() < 0.5]
            cert = cache.partial_certificate(q, safe)
            tv = cache.partial_tv_vs_exact(q, safe)
            out = cache.partial_output_error_vs_exact(q, safe)
            assert tv <= cert.tv_bound + 1e-9, (tv, cert.tv_bound, safe)
            assert out <= cert.output_bound + 1e-9, (out, cert.output_bound, safe)

        # Target 0 forces the exact path; target 1 allows the merged path.
        exact = cache.answer_partial(q, target_tv=0.0)
        assert exact["mode"] == "exact"
        assert exact["fetch_fraction"] == 1.0
        merged = cache.answer_partial(q, target_tv=1.0)
        assert merged["mode"] == "merged"
        assert merged["fetch_fraction"] == 0.0
    print(f"partial fallback: {nclusters} clusters, random subsets OK")


def test_exact_value_mode() -> None:
    rng = random.Random(23)
    n, dim = 64, 6
    keys = [CK.random_vector(rng, dim) for _ in range(n)]
    values = [CK.random_vector(rng, dim) for _ in range(n)]
    cache = CK.compress(keys, values, budget=12, value_mode="exact")
    for _ in range(30):
        q = CK.random_vector(rng, dim)
        cert = cache.certificate(q)
        assert cache.tv_vs_exact(q) <= cert.tv_bound + 1e-9
        assert cache.output_error_vs_exact(q) <= cert.output_bound + 1e-9
    print("exact-value mode: 30 queries OK")


def test_radius_formula() -> None:
    for target in (0.01, 0.1, 0.5, 0.9):
        for r in (0.25, 1.0, 4.0):
            rho = CK.required_radius(target, r)
            assert math.tanh(r * rho / 2.0) <= target + 1e-12
            if rho > 0:
                assert math.tanh(r * (rho * 0.99) / 2.0) <= target + 1e-12
    print("radius formula: target/query-norm inversions OK")


def test_fallback_and_floor() -> None:
    keys = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]
    values = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]
    cache = CK.compress(keys, values, budget=2)
    q = (1.0, 0.0)
    exact = cache.answer(q, target_tv=0.0)
    assert exact["mode"] == "exact"
    merged = cache.answer(q, target_tv=1.0)
    assert merged["mode"] == "merged"

    # Orthogonal floor: B+1 keys, B slots, error at least e^R/(e^R+B).
    for b in (1, 2, 4):
        r = 2.0
        floor = math.exp(r) / (math.exp(r) + b)
        assert CK.slots_needed_for_tv(r, floor * 0.5) > b
    print("fallback and orthonormal floor: OK")


def test_compress_to_target() -> None:
    keys = [(math.cos(i), math.sin(i)) for i in range(32)]
    values = [(1.0, 0.0)] * 32
    cache = CK.compress_to_target(
        keys, values, target_tv=0.5, query_norm=1.0, max_slots=8
    )
    cert = cache.certificate((1.0, 0.0))
    assert cert.tv_bound <= 0.5 + 1e-12, (cache.slots, cert.tv_bound)
    print(f"compress-to-target: slots={cache.slots}, TV bound={cert.tv_bound:.4f}")


def test_budget_allocation() -> None:
    rng = random.Random(11)
    low = [((1.0, 0.0), CK.random_vector(rng, 2)) for _ in range(32)]
    high = [(CK.random_vector(rng, 2), CK.random_vector(rng, 2))
            for _ in range(32)]
    heads = [([k for k, _ in low], [v for _, v in low]),
             ([k for k, _ in high], [v for _, v in high])]
    caches = CK.allocate_slots(heads, total_slots=12, query_norms=[1.0, 1.0])
    assert len(caches) == 2
    assert sum(c.slots for c in caches) <= 12
    assert caches[1].max_key_radius >= caches[0].max_key_radius

    out_caches = CK.allocate_slots(
        heads, total_slots=12, query_norms=[1.0, 1.0], target_output=1.0
    )
    assert len(out_caches) == 2
    assert sum(c.slots for c in out_caches) <= 12
    if sum(c.slots for c in out_caches) < 12:
        assert max(c.output_bound_for_norm(1.0) for c in out_caches) <= 1.0 + 1e-9
    print(f"budget allocation: slots={[c.slots for c in caches]}, "
          f"output-target slots={[c.slots for c in out_caches]}")


def main() -> None:
    test_duplicate_bias()
    test_certificate_on_random_queries()
    test_partial_fallback()
    test_exact_value_mode()
    test_radius_formula()
    test_fallback_and_floor()
    test_compress_to_target()
    test_budget_allocation()
    print("certified-kv checks: OK")


if __name__ == "__main__":
    main()
