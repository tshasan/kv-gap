#!/usr/bin/env python3
"""Replay the eviction blindspot and the zero-radius merging gap."""

import math


def softmax(xs):
    z = sum(math.exp(x) for x in xs)
    return [math.exp(x) / z for x in xs]


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def check_eviction(B: int = 4, eps: float = 0.1) -> None:
    # keys: k0 = e0, kj = e1 for j >= 1.  Prefix q = -e0; final q = c e0.
    c = math.log((1.0 - eps) * B / eps + 1.0)
    p_prefix = softmax([-1.0] + [0.0] * B)
    assert all(p_prefix[0] < p_prefix[j] for j in range(1, B + 1))

    p = softmax([c] + [0.0] * B)
    q_evict = [0.0] + [1.0 / B] * B
    assert p[0] > 1.0 - eps
    assert tv(p, q_evict) > 1.0 - eps
    # values: v0 = e0, vj = -e0, so the output gap is 2 p0 in norm.
    output_gap = abs(2.0 * p[0])
    assert output_gap > 2.0 * (1.0 - eps)
    print(f"B={B} eps={eps}: p0={p[0]:.6f}, TV={tv(p, q_evict):.6f}, "
          f"output gap={output_gap:.6f}")


def check_zero_radius_gap(m: int = 16) -> None:
    for delta in (0.0, 0.3, math.log(math.sqrt(m))):
        e = math.exp(delta)
        exact = softmax([math.log(float(m)), delta])
        unbiased = softmax([0.0, delta])
        got = tv(exact, unbiased)
        want = (m - 1) * e / ((m + e) * (1.0 + e))
        assert abs(got - want) < 1e-12
    e = math.sqrt(m)
    exact = softmax([math.log(float(m)), math.log(e)])
    unbiased = softmax([0.0, math.log(e)])
    got = tv(exact, unbiased)
    want = (math.sqrt(m) - 1.0) / (math.sqrt(m) + 1.0)
    assert abs(got - want) < 1e-12
    biased = softmax([math.log(float(m)), math.log(e)])
    assert tv(exact, biased) == 0.0
    print(f"m={m}: zero-radius gap at Delta=log sqrt(m) is {got:.6f}; "
          "adding log m gives 0")


def main() -> None:
    check_eviction()
    check_zero_radius_gap()
    print("eviction-trap witnesses: OK")


if __name__ == "__main__":
    main()
