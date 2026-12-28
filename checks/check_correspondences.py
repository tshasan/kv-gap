#!/usr/bin/env python3
"""Replay the classical identities cited in the paper (Related work and the
"Merging and eviction" appendix of paper/main.tex).

1. Birkhoff-Hilbert bound: TV(softmax x, softmax(x + d)) <= tanh(osc(d) / 4),
   osc(d) = max d - min d, attained by two-level perturbations.
2. The merging bound tanh(R*rho/2) is the case osc = 2*R*rho.
3. The worst unbiased merging gap (sqrt m - 1)/(sqrt m + 1) equals
   tanh(log m / 4) (osc = log m) and the maximum over Delta of
   (m-1) e^Delta / ((m + e^Delta)(1 + e^Delta)).
4. epsilon-DP form: (e^eps - 1)/(e^eps + 1) = tanh(eps / 2).

Pure Python, fixed seed.
"""

import math
import random


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    z = sum(e)
    return [v / z for v in e]


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def check_hilbert_bound(trials: int = 20000) -> None:
    rng = random.Random(0)
    worst = 0.0
    for _ in range(trials):
        n = rng.randint(2, 7)
        x = [rng.gauss(0.0, 3.0) for _ in range(n)]
        scale = rng.uniform(0.0, 5.0)
        d = [rng.uniform(-1.0, 1.0) * scale for _ in range(n)]
        if rng.random() < 0.3:  # two-level (extremal) perturbations
            top = max(abs(v) for v in d)
            d = [math.copysign(top, v) for v in d]
        osc = max(d) - min(d)
        if osc < 1e-9:
            continue
        got = tv(softmax(x), softmax([a + b for a, b in zip(x, d)]))
        bound = math.tanh(osc / 4.0)
        assert got <= bound + 1e-12, (x, d, got, bound)
        worst = max(worst, got / bound)
    # Sharpness: two points, logits (-osc/4, +osc/4) shifted by (+osc/2, -osc/2).
    for osc in (0.1, 1.0, 3.0, 8.0):
        got = tv(softmax([-osc / 4, osc / 4]), softmax([osc / 4, -osc / 4]))
        assert abs(got - math.tanh(osc / 4)) < 1e-12, (osc, got)
    print(f"Hilbert bound: {trials} trials, max TV/tanh(osc/4) = {worst:.6f} (<= 1); "
          "two-point witness attains it")


def check_merging_case() -> None:
    for r_rho in (0.1, 0.5, 1.5, 4.0):
        assert abs(math.tanh(2 * r_rho / 4) - math.tanh(r_rho / 2)) < 1e-15
    print("merging case: tanh(2*R*rho/4) = tanh(R*rho/2)")


def check_unbiased_gap() -> None:
    for m in (2, 4, 9, 100, 10_000):
        closed = (math.sqrt(m) - 1) / (math.sqrt(m) + 1)
        hilbert = math.tanh(math.log(m) / 4)
        # The maximizer is Delta = log sqrt(m); scan around it as well.
        best = 0.0
        for i in range(-2000, 2001):
            delta = 0.5 * math.log(m) + i * 1e-3
            e = math.exp(delta)
            best = max(best, (m - 1) * e / ((m + e) * (1 + e)))
        assert abs(closed - hilbert) < 1e-12, (m, closed, hilbert)
        assert abs(best - closed) < 1e-9, (m, best, closed)
        print(f"m={m:>6}: (sqrt m-1)/(sqrt m+1) = tanh(log m/4) = {closed:.9f}; scan max {best:.9f}")


def check_dp_form() -> None:
    for eps in (0.1, 1.0, 1.3, 5.0):
        assert abs((math.exp(eps) - 1) / (math.exp(eps) + 1) - math.tanh(eps / 2)) < 1e-12
    print("DP form: (e^eps-1)/(e^eps+1) = tanh(eps/2)")


def main() -> None:
    check_hilbert_bound()
    check_merging_case()
    check_unbiased_gap()
    check_dp_form()
    print("correspondence identities: OK")


if __name__ == "__main__":
    main()
