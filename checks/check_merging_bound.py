#!/usr/bin/env python3
"""Replay the sharpness witness for softmax_tvDist_le_tanh."""

import math


def softmax(xs):
    z = sum(math.exp(x) for x in xs)
    return [math.exp(x) / z for x in xs]


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def main() -> None:
    for delta in (0.0, 0.05, 0.5, 1.0, 2.0, 5.0):
        # w = (1, e^delta), wHat = (e^delta, 1)
        w = (1.0, math.exp(delta))
        w_hat = (math.exp(delta), 1.0)
        assert all(math.exp(-delta) * b <= a <= math.exp(delta) * b
                   for a, b in zip(w, w_hat))
        got = tv(softmax([math.log(a) for a in w]),
                 softmax([math.log(a) for a in w_hat]))
        want = math.tanh(delta / 2.0)
        assert abs(got - want) < 1e-12, (delta, got, want)
        print(f"delta={delta:4.2f}  TV={got:.12f}  tanh(delta/2)={want:.12f}")
    print("merging-bound sharpness witness: OK")


if __name__ == "__main__":
    main()
