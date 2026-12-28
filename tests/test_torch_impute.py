import numpy as np
import pytest

torch = pytest.importorskip("torch")

from taugap import BlockSummary, drop_torch, impute, impute_torch

ATOL = 1e-6


def t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def exact_attention(q, K, V, tau):
    s = K @ q / tau
    w = np.exp(s - s.max())
    return (w / w.sum()) @ V


def random_case(rng, d=8, dv=5, nf=7, nb=6, scale=1.0):
    q = rng.normal(size=d) * scale
    Kf = rng.normal(size=(nf, d))
    Vf = rng.normal(size=(nf, dv))
    C = rng.normal(size=(nb, d))
    n = rng.integers(1, 40, size=nb)
    Vbar = rng.normal(size=(nb, dv))
    return q, Kf, Vf, C, n, Vbar


def test_matches_numpy_impute():
    rng = np.random.default_rng(0)
    for _ in range(50):
        tau = rng.uniform(0.2, 3.0)
        q, Kf, Vf, C, n, Vbar = random_case(rng, scale=rng.uniform(0.1, 20))
        sums = [BlockSummary(c, 0.0, int(m), v) for c, m, v in zip(C, n, Vbar)]
        ref = impute(q, Kf, Vf, sums, tau)
        out = impute_torch(t(q), t(Kf), t(Vf), t(C), t(n), t(Vbar), tau)
        np.testing.assert_allclose(out.numpy(), ref, atol=ATOL, rtol=0)


def test_batched_matches_per_query():
    rng = np.random.default_rng(1)
    H, Q, d, dv, nf, nb, tau = 3, 4, 8, 5, 9, 6, 1.7
    q = rng.normal(size=(H, Q, d))
    Kf = rng.normal(size=(H, 1, nf, d))       # shared across the Q queries of a head
    Vf = rng.normal(size=(H, 1, nf, dv))
    C = rng.normal(size=(H, 1, nb, d))
    n = rng.integers(1, 40, size=(H, 1, nb))
    Vbar = rng.normal(size=(H, 1, nb, dv))
    out = impute_torch(t(q), t(Kf), t(Vf), t(C), t(n), t(Vbar), tau)
    assert out.shape == (H, Q, dv)
    for h in range(H):
        sums = [BlockSummary(c, 0.0, int(m), v) for c, m, v in zip(C[h, 0], n[h, 0], Vbar[h, 0])]
        for i in range(Q):
            ref = impute(q[h, i], Kf[h, 0], Vf[h, 0], sums, tau)
            np.testing.assert_allclose(out[h, i].numpy(), ref, atol=ATOL, rtol=0)


def test_large_scores_are_stable():
    rng = np.random.default_rng(2)
    q, Kf, Vf, C, n, Vbar = random_case(rng, scale=500.0)
    out = impute_torch(t(q), t(Kf), t(Vf), t(C), t(n), t(Vbar), 0.05)
    assert torch.isfinite(out).all()
    sums = [BlockSummary(c, 0.0, int(m), v) for c, m, v in zip(C, n, Vbar)]
    np.testing.assert_allclose(out.numpy(), impute(q, Kf, Vf, sums, 0.05), atol=ATOL, rtol=0)


def test_no_unread_blocks_is_exact_attention():
    rng = np.random.default_rng(3)
    q, Kf, Vf, _, _, _ = random_case(rng)
    d, dv = Kf.shape[1], Vf.shape[1]
    ref = exact_attention(q, Kf, Vf, 1.3)
    out = impute_torch(t(q), t(Kf), t(Vf), t(np.zeros((0, d))), t(np.zeros(0)),
                       t(np.zeros((0, dv))), 1.3)
    np.testing.assert_allclose(out.numpy(), ref, atol=ATOL, rtol=0)
    # zero-count blocks are ignored too
    _, _, _, C, _, Vbar = random_case(rng)
    out0 = impute_torch(t(q), t(Kf), t(Vf), t(C), t(np.zeros(len(C))), t(Vbar), 1.3)
    np.testing.assert_allclose(out0.numpy(), ref, atol=ATOL, rtol=0)
    np.testing.assert_allclose(drop_torch(t(q), t(Kf), t(Vf), 1.3).numpy(), ref,
                               atol=ATOL, rtol=0)


def test_single_token_blocks_are_exact_attention():
    # radius 0: every unread block is one token, so centroid = key, value mean = value
    rng = np.random.default_rng(4)
    d, dv, N, tau = 8, 5, 20, 0.9
    q = rng.normal(size=d)
    K = rng.normal(size=(N, d))
    V = rng.normal(size=(N, dv))
    ref = exact_attention(q, K, V, tau)
    for nf in (0, 1, 7, N - 1):
        out = impute_torch(t(q), t(K[:nf]), t(V[:nf]), t(K[nf:]), t(np.ones(N - nf)),
                           t(V[nf:]), tau)
        np.testing.assert_allclose(out.numpy(), ref, atol=ATOL, rtol=0)


def test_drop_with_mask():
    rng = np.random.default_rng(5)
    q, Kf, Vf, _, _, _ = random_case(rng)
    mask = np.arange(len(Kf)) < 4
    out = drop_torch(t(q), t(Kf), t(Vf), 0.7, fetched_mask=torch.as_tensor(mask))
    np.testing.assert_allclose(out.numpy(), exact_attention(q, Kf[:4], Vf[:4], 0.7),
                               atol=ATOL, rtol=0)
