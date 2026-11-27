#!/usr/bin/env python3
"""Directional checks for the synthetic certified-KV benchmark."""

import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import bench_certified_kv as B  # noqa: E402


def main() -> None:
    rng = random.Random(2024)
    results = {
        r["scenario"]: r
        for r in map(B.evaluate, [
            B.clustered_scenario(rng),
            B.duplicate_scenario(rng),
            B.duplicate_gap_scenario(rng),
            B.orthonormal_scenario(rng),
            B.eviction_trap_scenario(),
        ])
    }

    clustered = results["clustered"]
    assert clustered["bias_tv"] < clustered["nobias_tv"]
    assert clustered["bias_out"] < clustered["nobias_out"]

    gap = results["duplicate_gap"]
    assert gap["nobias_tv"] > 0.01
    assert gap["bias_tv"] < 1e-9
    assert gap["bias_out"] < 1e-9
    assert gap["exactval_out"] < 1e-9

    ortho = results["orthonormal"]
    assert ortho["bias_tv"] < ortho["nobias_tv"]
    assert ortho["bias_out"] < ortho["nobias_out"]

    trap = results["eviction_trap"]
    assert trap["evict_tv"] > 0.5
    assert trap["bias_tv"] < 1e-9
    assert trap["evict_out"] > 1.0
    assert trap["bias_out"] < 1e-9
    assert trap["exactval_out"] < 1e-9

    for name, r in results.items():
        assert r["cert_violation"] == 0.0, name
        assert r["partial_violation"] == 0.0, name
        assert r["exactval_violation"] == 0.0, name
        assert 0.0 <= r["partial_fetch_fraction"] <= 1.0, name
        # Partial fallback can only fetch less than the all-or-nothing path.
        assert r["partial_fetch_fraction"] <= r["cert_exact_fallback"] + 1e-12, name
    print("bench-certified-kv directional checks: OK")


if __name__ == "__main__":
    main()
