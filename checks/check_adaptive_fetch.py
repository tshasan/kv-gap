#!/usr/bin/env python3
"""Replay numerical witnesses for the theorems in TauGap/AdaptiveFetch.lean.

  * cluster_mass_upper_bound / cluster_mass_lower_bound
  * cluster_log_mass_upper_bound            (log-space ball certificate)
  * cluster_box_mass_upper_bound            (Quest axis-aligned box certificate)
  * temperature_lse_sandwich                 (tau in {0.01, 0.1, 1.0, 5.0})
  * sparse_fetch_tv_eq_unfetched_mass        (exact identity)
  * sparse_fetch_tv_le_mass_bound
  * sparse_fetch_output_bound                (centered values, tight and slack)
  * sparse_fetch_output_bound_per_token      (per-token numerator bound and its
                                              `min` with the mass-ratio bound)

The Lean statements use `softmaxDist (fun i => exp (s i))`, `sparseSoftmax`
(renormalized over `S`), `tvDist` and `EuclideanSpace ℝ (Fin d)`, mirrored here
with plain Python floats and tuples.
"""

import math
import random

TOL = 1e-9


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def smul(r, a):
    return tuple(r * x for x in a)


def add(*vs):
    return tuple(sum(coords) for coords in zip(*vs))


def unit(rng, d):
    while True:
        v = tuple(rng.gauss(0.0, 1.0) for _ in range(d))
        n = norm(v)
        if n > 1e-6:
            return smul(1.0 / n, v)


def softmax(scores):
    """`softmaxDist (fun i => exp (s i))`.  Shifted by the max for stability."""
    top = max(scores)
    e = [math.exp(s - top) for s in scores]
    z = sum(e)
    return [x / z for x in e], math.log(z) + top  # distribution, log of the unshifted sum


def sparse_softmax(scores, S):
    """`sparseSoftmax`: full softmax renormalized over the fetched set `S`."""
    zs = sum(math.exp(scores[i]) for i in S)
    return [math.exp(scores[i]) / zs if i in S else 0.0 for i in range(len(scores))]


def tv(p, q):
    """`tvDist`."""
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


# ---------------------------------------------------------------------------
# Temperature-tau sandwich
# ---------------------------------------------------------------------------

def check_cluster_mass_and_temperature(rng):
    d = 4
    worst_upper = 0.0
    worst_lower = 0.0
    worst_sandwich = 0.0
    lines = []
    for _ in range(100):
        R = rng.uniform(0.2, 3.0)
        rho = rng.uniform(0.01, 1.5)
        c = tuple(rng.uniform(-2.0, 2.0) for _ in range(d))
        q = smul(R * rng.uniform(0.05, 1.0), unit(rng, d))
        assert norm(q) <= R + 1e-12
        m = rng.randint(1, 12)
        keys = [add(c, smul(rho * rng.uniform(0.0, 1.0), unit(rng, d))) for _ in range(m)]
        assert all(norm(add(k, smul(-1.0, c))) <= rho + 1e-12 for k in keys)

        scores = [dot(q, k) for k in keys]
        c_score = dot(q, c)
        radius = R * rho
        # |<q,k_i> - <q,c>| <= R rho is the pointwise core of both mass bounds.
        assert all(abs(s - c_score) <= radius + 1e-9 for s in scores)

        mass = sum(math.exp(s) for s in scores)
        upper = m * math.exp(c_score + radius)
        lower = m * math.exp(c_score - radius)
        assert mass <= upper * (1.0 + 1e-9) + TOL, (mass, upper)
        assert lower <= mass * (1.0 + 1e-9) + TOL, (lower, mass)
        worst_upper = max(worst_upper, mass / upper)
        worst_lower = max(worst_lower, lower / mass)

        for tau in (0.01, 0.1, 1.0, 5.0):
            _, log_mass_tau = softmax([s / tau for s in scores])
            lse = tau * log_mass_tau
            residual = abs(lse - (c_score + tau * math.log(m)))
            assert residual <= radius + 1e-8, (tau, residual, radius)
            worst_sandwich = max(worst_sandwich, residual / radius if radius else 0.0)
            # tau = 1 is the count-biased attention score <q,c> + log |C|.
            if tau == 1.0:
                assert abs((lse - c_score) - math.log(m)) <= radius + 1e-8
            # tau -> 0 converges to max routing through the cluster: the tempered
            # log-sum-exp is squeezed between the max score and max + tau*log|C|.
            if tau == 0.01:
                assert max(scores) - 1e-12 <= lse <= max(scores) + tau * math.log(m) + 1e-12
                assert abs(max(scores) - c_score) <= radius + 1e-8

    # Tight witness: every key sits at the extreme point c + rho * q/|q|, so the
    # representative score is <q,c> + R*rho exactly (and -R*rho for the mirror).
    R, rho, m = 1.7, 0.6, 9
    q = smul(R, unit(rng, d))
    c = (0.3, -0.4, 1.1, 0.2)
    qhat = smul(1.0 / norm(q), q)
    c_score = dot(q, c)
    radius = R * rho
    for sign in (+1.0, -1.0):
        keys = [add(c, smul(sign * rho, qhat)) for _ in range(m)]
        scores = [dot(q, k) for k in keys]
        assert all(abs(s - (c_score + sign * radius)) <= 1e-12 for s in scores)
        mass = sum(math.exp(s) for s in scores)
        if sign > 0:
            assert abs(mass - m * math.exp(c_score + radius)) <= 1e-9 * mass
        else:
            assert abs(mass - m * math.exp(c_score - radius)) <= 1e-9 * mass
        for tau in (0.01, 0.1, 1.0, 5.0):
            _, log_mass_tau = softmax([s / tau for s in scores])
            lse = tau * log_mass_tau
            residual = abs(lse - (c_score + tau * math.log(m)))
            # The sandwich is attained exactly on this witness.
            assert abs(residual - radius) <= 1e-8, (tau, residual, radius)
            lines.append(f"  tau={tau:<5} tight residual={residual:.9f} (R*rho={radius:.9f})")

    print(f"mass bounds: {worst_upper:.6f} of upper and {worst_lower:.6f} of lower reached; "
          f"sandwich residual reached {worst_sandwich:.6f} of R*rho")
    print("temperature-tau sandwich tight witness (all keys at c + rho*q/|q|):")
    for line in lines[:4]:
        print(line)


# ---------------------------------------------------------------------------
# Sparse-fetch adaptive stopping certificate
# ---------------------------------------------------------------------------

def masses(scores, S):
    zs = sum(math.exp(scores[i]) for i in S)
    zu = sum(math.exp(scores[i]) for i in range(len(scores)) if i not in S)
    return zs, zu


def check_sparse_fetch_tv(rng):
    exact_tests = 0
    worst_slack = 0.0
    for trial in range(200):
        n = rng.randint(1, 32)
        dv = 3
        scores = [rng.uniform(-3.0, 3.0) for _ in range(n)]
        size = rng.choice([0, n - 1, rng.randint(0, n - 1), rng.randint(0, n - 1)])
        size = max(0, min(size, n - 1))  # S must be nonempty
        S = set(rng.sample(range(n), size + 1))
        ZS, ZU = masses(scores, S)
        full, _ = softmax(scores)
        sparse = sparse_softmax(scores, S)
        assert abs(sum(full) - 1.0) <= 1e-12
        assert abs(sum(sparse) - 1.0) <= 1e-12
        assert abs((ZS + ZU) - sum(math.exp(s) for s in scores)) <= 1e-9 * (ZS + ZU)

        # sparse_fetch_tv_eq_unfetched_mass: exact identity.
        exact = ZU / (ZS + ZU)
        assert abs(tv(full, sparse) - exact) <= 1e-12, (trial, tv(full, sparse), exact)
        exact_tests += 1

        # sparse_fetch_tv_le_mass_bound: tight (ZU_ub = ZU) and slack certificates.
        for factor in (1.0, 1.25, 3.0):
            ZU_ub = factor * ZU + (0.0 if factor == 1.0 else 0.1)
            assert ZU_ub >= ZU - 1e-15
            bound = ZU_ub / (ZS + ZU_ub)
            assert tv(full, sparse) <= bound + 1e-12, (trial, factor)
            if factor == 1.0:
                assert abs(tv(full, sparse) - bound) <= 1e-12
            else:
                worst_slack = max(worst_slack, tv(full, sparse) / bound)

    # Degenerate check: fetching everything leaves the distribution unchanged.
    scores = [0.4, -1.2, 2.1]
    full, _ = softmax(scores)
    S = {0, 1, 2}
    ZS, ZU = masses(scores, S)
    assert ZU == 0.0
    assert tv(full, sparse_softmax(scores, S)) <= 1e-15
    assert ZU / (ZS + ZU) == 0.0
    print(f"sparse-fetch TV: {exact_tests} exact identity checks; slack certificates "
          f"reach at most {worst_slack:.4f} of their bound")


def check_sparse_fetch_output(rng):
    dv = 3
    tight_cases = 0

    # Tight witness: one unfetched token, all fetched values equal to the sparse
    # output, and D_U = |v_unfetched - o_S|.  The bound is attained.
    for trial in range(50):
        n = rng.randint(2, 12)
        scores = [rng.uniform(-2.0, 2.0) for _ in range(n)]
        S = set(rng.sample(range(n), n - 1))
        unfetched = [i for i in range(n) if i not in S]
        assert len(unfetched) == 1
        oS = tuple(rng.uniform(-1.0, 1.0) for _ in range(dv))
        D_U = rng.uniform(0.1, 2.0)
        v = [oS for _ in range(n)]
        direction = unit(rng, dv)
        v[unfetched[0]] = add(oS, smul(D_U, direction))
        assert all(norm(add(v[i], smul(-1.0, oS))) <= D_U + 1e-12 for i in unfetched)

        ZS, ZU = masses(scores, S)
        full, _ = softmax(scores)
        sparse = sparse_softmax(scores, S)
        o_full = tuple(sum(full[i] * v[i][j] for i in range(n)) for j in range(dv))
        o_sparse = tuple(sum(sparse[i] * v[i][j] for i in range(n)) for j in range(dv))
        assert norm(add(o_sparse, smul(-1.0, oS))) <= 1e-12
        err = norm(add(o_full, smul(-1.0, o_sparse)))
        ZU_ub = ZU
        bound = ZU_ub / (ZS + ZU_ub) * D_U
        assert err <= bound + 1e-12, (err, bound)
        assert abs(err - bound) <= 1e-10 * max(1.0, bound) + 1e-12, (err, bound)
        tight_cases += 1

    # Fetched values may be arbitrarily large as long as their weighted mean is
    # o_S: the certificate is centered and never sees them.
    scores = [0.7, 0.7, -0.3]  # equal fetched scores => equal sparse weights
    S = {0, 1}
    full, _ = softmax(scores)
    sparse = sparse_softmax(scores, S)
    ZS, ZU = masses(scores, S)
    oS = (0.25, -0.5, 1.0)
    D_U = 0.8
    v_u = add(oS, smul(D_U, (0.0, 0.6, 0.8)))
    errs = []
    for bump in (1.0, 1e3, 1e6):
        v = [add(oS, smul(bump, (1.0, 0.0, 0.0))),
             add(oS, smul(-bump, (1.0, 0.0, 0.0))), v_u]
        o_full = tuple(sum(full[i] * v[i][j] for i in range(3)) for j in range(dv))
        o_sparse = tuple(sum(sparse[i] * v[i][j] for i in range(3)) for j in range(dv))
        assert norm(add(o_sparse, smul(-1.0, oS))) <= 1e-9 * max(1.0, bump)
        errs.append(norm(add(o_full, smul(-1.0, o_sparse))))
    bound = ZU / (ZS + ZU) * D_U
    assert all(abs(err - bound) <= 1e-9 for err in errs), (errs, bound)

    # Slack witness: many unfetched tokens with independent directions and a
    # relaxed mass certificate.  The inequality is strict but never violated.
    for trial in range(100):
        n = rng.randint(2, 24)
        scores = [rng.uniform(-2.5, 2.5) for _ in range(n)]
        S = set(rng.sample(range(n), rng.randint(1, n - 1)))
        unfetched = [i for i in range(n) if i not in S]
        oS = tuple(rng.uniform(-1.0, 1.0) for _ in range(dv))
        D_U = rng.uniform(0.0, 2.0)
        v = [oS for _ in range(n)]
        for i in unfetched:
            v[i] = add(oS, smul(D_U, unit(rng, dv)))
        ZS, ZU = masses(scores, S)
        full, _ = softmax(scores)
        sparse = sparse_softmax(scores, S)
        o_full = tuple(sum(full[i] * v[i][j] for i in range(n)) for j in range(dv))
        o_sparse = tuple(sum(sparse[i] * v[i][j] for i in range(n)) for j in range(dv))
        err = norm(add(o_full, smul(-1.0, o_sparse)))
        for ZU_ub in (ZU, ZU * rng.uniform(1.0, 2.0) + 0.05):
            bound = ZU_ub / (ZS + ZU_ub) * D_U
            assert err <= bound + 1e-12, (trial, err, bound)
        # The exact certificate without relaxation is the theorem's ZU/(ZS+ZU).
        assert err <= ZU / (ZS + ZU) * D_U + 1e-12

    print(f"sparse-fetch output: {tight_cases} attained-bound checks; "
          f"centered values stay invariant for |v_fetched| up to 1e6")


# ---------------------------------------------------------------------------
# Log-space ball bound and Quest axis-aligned box certificate
# ---------------------------------------------------------------------------

def logsumexp(values):
    """Stable `log (∑ exp v)`, the quantity bounded in log space."""
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def check_cluster_log_mass(rng):
    """`cluster_log_mass_upper_bound`: log (∑_C exp <q,k>) ≤ <q,c> + log |C| + R ρ."""
    d = 4
    worst_ratio = 0.0
    for _ in range(100):
        R = rng.uniform(0.2, 3.0)
        rho = rng.uniform(0.01, 1.5)
        c = tuple(rng.uniform(-2.0, 2.0) for _ in range(d))
        q = smul(R * rng.uniform(0.05, 1.0), unit(rng, d))
        assert norm(q) <= R + 1e-12
        m = rng.randint(1, 12)
        keys = [add(c, smul(rho * rng.uniform(0.0, 1.0), unit(rng, d))) for _ in range(m)]
        scores = [dot(q, k) for k in keys]
        c_score = dot(q, c)
        radius = R * rho
        # |<q,k> - <q,c>| <= R*rho is the pointwise chain the Lean proof uses.
        assert all(abs(s - c_score) <= radius + 1e-9 for s in scores)
        log_mass = logsumexp(scores)
        bound = c_score + math.log(m) + radius
        assert log_mass <= bound + 1e-9 * max(1.0, abs(bound)), (log_mass, bound)
        if radius > 0.0:
            worst_ratio = max(worst_ratio, (log_mass - c_score - math.log(m)) / radius)

        # The `ball` branch of `log_mass_upper_bounds` is this statement with
        # c = key_mean, R = ||q||, rho = largest key radius.
        mean = tuple(sum(k[j] for k in keys) / m for j in range(d))
        rho_max = max(norm(add(k, smul(-1.0, mean))) for k in keys)
        code_ball = dot(q, mean) + math.log(m) + norm(q) * rho_max
        assert log_mass <= code_ball + 1e-9 * max(1.0, abs(code_ball))

    # Tight witness: every key at c + rho*q/|q| makes the log bound an equality.
    R, rho, m = 1.4, 0.7, 5
    c = (0.2, -0.5, 0.9, 0.1)
    q = smul(R, unit(rng, d))
    qhat = smul(1.0 / norm(q), q)
    keys = [add(c, smul(rho, qhat)) for _ in range(m)]
    log_mass = logsumexp([dot(q, k) for k in keys])
    bound = dot(q, c) + math.log(m) + R * rho
    assert abs(log_mass - bound) <= 1e-9 * max(1.0, abs(bound)), (log_mass, bound)
    print(f"log-mass ball bound: tight up to {abs(log_mass - bound):.2e} with all keys at"
          f" c + rho*q/|q|; random clusters reach {worst_ratio:.6f} of R*rho")


def check_cluster_box_mass(rng):
    """`cluster_box_mass_upper_bound`: the Quest axis-aligned box mass certificate."""
    d = 4
    worst = -math.inf
    for _ in range(100):
        m = rng.randint(1, 16)
        kmin = [rng.uniform(-2.0, 1.0) for _ in range(d)]
        kmax = [kmin[j] + rng.uniform(0.0, 1.5) for j in range(d)]
        keys = [tuple(rng.uniform(kmin[j], kmax[j]) for j in range(d)) for _ in range(m)]
        # Signed queries so both branches of the coordinate-wise `max` are used.
        q = tuple(x * rng.choice([-1.0, 1.0])
                  for x in smul(rng.uniform(0.2, 2.5), unit(rng, d)))
        scores = [dot(q, k) for k in keys]
        log_mass = logsumexp(scores)
        log_bound = sum(max(q[j] * kmin[j], q[j] * kmax[j]) for j in range(d))
        bound = log_bound + math.log(m)  # log of the Lean right-hand side
        assert log_mass <= bound + 1e-9 * max(1.0, abs(bound)), (log_mass, bound)
        worst = max(worst, log_mass - bound)
        # The exponent is the exact maximum of <q,y> over the box, at the corner
        # that `log_mass_upper_bounds`' box branch implicitly maximises over.
        corner = tuple(kmin[j] if q[j] < 0.0 else kmax[j] for j in range(d))
        assert abs(dot(q, corner) - log_bound) <= 1e-12
        assert all(kmin[j] - 1e-12 <= k[j] <= kmax[j] + 1e-12
                   for k in keys for j in range(d))

    # Tight witness: the cluster collapses onto the maximising corner, so the mass
    # bound (and the `∑ max(q*kmin, q*kmax) + log |C|` log form used by the code)
    # is attained exactly.
    m = 6
    kmin = (-1.0, 0.5, -0.25, 2.0)
    kmax = (0.5, 1.5, 0.75, 3.0)
    q = (1.3, -0.8, 2.1, -0.4)
    corner = tuple(kmin[j] if q[j] < 0.0 else kmax[j] for j in range(d))
    log_mass = logsumexp([dot(q, corner) for _ in range(m)])
    log_bound = sum(max(q[j] * kmin[j], q[j] * kmax[j]) for j in range(d))
    assert abs(log_mass - (log_bound + math.log(m))) <= 1e-12
    print(f"Quest box certificate: max(log_mass - bound) over random boxes = {worst:.3e}"
          f" (<= 0); corner witness log_mass = {log_mass:.9f} = box bound")


# ---------------------------------------------------------------------------
# Per-token sparse-fetch output certificate
# ---------------------------------------------------------------------------

def check_sparse_fetch_output_per_token(rng):
    """`sparse_fetch_output_bound_per_token` and its `min` with the mass-ratio form."""
    dv = 3
    alt_tighter = 0
    ratio_tighter = 0
    aligned = 0

    def output(weights, values):
        return tuple(sum(weights[i] * values[i][j] for i in range(len(values)))
                     for j in range(dv))

    for trial in range(120):
        n = rng.randint(2, 24)
        scores = [rng.uniform(-2.5, 2.5) for _ in range(n)]
        S = set(rng.sample(range(n), rng.randint(1, n - 1)))
        unfetched = [i for i in range(n) if i not in S]
        v = [tuple(rng.uniform(-1.5, 1.5) for _ in range(dv)) for _ in range(n)]
        ZS, ZU = masses(scores, S)
        full, _ = softmax(scores)
        sparse = sparse_softmax(scores, S)
        o_full = output(full, v)
        o_S = output(sparse, v)
        err = norm(add(o_full, smul(-1.0, o_S)))   # ||o_full - o_S||
        # Tight per-token data: u_i = exp(s_i) and d_u_i = ||v_i - o_S||.
        d_u = {i: norm(add(v[i], smul(-1.0, o_S))) for i in unfetched}
        u = {i: math.exp(scores[i]) for i in unfetched}
        bound_token = sum(u[i] * d_u[i] for i in unfetched) / ZS
        assert err <= bound_token + 1e-12 * max(1.0, bound_token), (trial, err, bound_token)

        # The mass-ratio certificate of `sparse_fetch_output_bound`, and the `min`.
        D_U = max(d_u.values())
        bound_ratio = ZU / (ZS + ZU) * D_U
        assert err <= bound_ratio + 1e-12, (trial, err, bound_ratio)
        assert err <= min(bound_token, bound_ratio) + 1e-12
        alt_tighter += int(bound_token < bound_ratio)
        ratio_tighter += int(bound_ratio < bound_token)

        # Inflated per-token bounds are still upper bounds, so the certificate holds.
        u2 = {i: u[i] * rng.uniform(1.0, 4.0) + 0.1 for i in unfetched}
        d2 = {i: d_u[i] * rng.uniform(1.0, 4.0) + 0.05 for i in unfetched}
        assert all(u2[i] >= math.exp(scores[i]) for i in unfetched)
        assert all(d2[i] >= d_u[i] for i in unfetched)
        bound2 = sum(u2[i] * d2[i] for i in unfetched) / ZS
        assert err <= bound2 + 1e-12 * max(1.0, bound2)

    # Aligned tight witness: all unfetched deviations share one direction, so the
    # triangle inequality is an equality and err = (∑ e_i d_i) / Z, while the
    # certificate reads (∑ e_i d_i) / Z_S.  The remaining factor is exactly the
    # evicted fraction Z_S / Z = 1 - Z_U / Z.
    for _ in range(40):
        n = rng.randint(3, 16)
        scores = [rng.uniform(-2.0, 2.0) for _ in range(n)]
        S = set(rng.sample(range(n), rng.randint(1, n - 1)))
        unfetched = [i for i in range(n) if i not in S]
        o_S = tuple(rng.uniform(-1.0, 1.0) for _ in range(dv))
        direction = unit(rng, dv)
        v = [o_S for _ in range(n)]       # fetched values: their weighted mean is o_S
        dist = {i: rng.uniform(0.1, 2.0) for i in unfetched}
        for i in unfetched:
            v[i] = add(o_S, smul(dist[i], direction))
        sparse = sparse_softmax(scores, S)
        full, _ = softmax(scores)
        ZS, ZU = masses(scores, S)
        assert norm(add(output(sparse, v), smul(-1.0, o_S))) <= 1e-12
        err = norm(add(output(full, v), smul(-1.0, o_S)))
        numerator = sum(math.exp(scores[i]) * dist[i] for i in unfetched)
        assert abs(err - numerator / (ZS + ZU)) <= 1e-10 * max(1.0, err)
        bound = numerator / ZS
        assert abs(err - bound * ZS / (ZS + ZU)) <= 1e-10 * max(1.0, bound)
        aligned += 1

    # Degenerate case: fetching everything leaves no unfetched term to bound.
    assert masses([0.3, -0.8, 1.4], {0, 1, 2})[1] == 0.0
    print(f"per-token output: {aligned} aligned tight cases (err/bound = Z_S/Z); "
          f"numerator bound tighter {alt_tighter}x, mass-ratio bound tighter "
          f"{ratio_tighter}x, min valid in all")


def main() -> None:
    rng = random.Random(2024)
    check_cluster_mass_and_temperature(rng)
    check_cluster_log_mass(rng)
    check_cluster_box_mass(rng)
    check_sparse_fetch_tv(rng)
    check_sparse_fetch_output(rng)
    check_sparse_fetch_output_per_token(rng)
    print("adaptive-fetch witnesses: OK")


if __name__ == "__main__":
    main()
