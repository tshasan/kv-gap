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
    low = [((1.0, 0.0), (1.0, 0.0)) for _ in range(32)]
    high = [((CK.random_vector(rng, 2)), (1.0, 0.0)) for _ in range(32)]
    heads = [([k for k, _ in low], [v for _, v in high]),
             ([k for k, _ in high], [v for _, v in low])]
    caches = CK.allocate_slots(heads, total_slots=12, query_norms=[1.0, 1.0])
    assert len(caches) == 2
    assert sum(c.slots for c in caches) <= 12
    assert caches[1].max_key_radius >= caches[0].max_key_radius
    print(f"budget allocation: slots={[c.slots for c in caches]}")


def main() -> None:
    test_duplicate_bias()
    test_certificate_on_random_queries()
    test_radius_formula()
    test_fallback_and_floor()
    test_compress_to_target()
    test_budget_allocation()
    print("certified-kv checks: OK")


if __name__ == "__main__":
    main()
