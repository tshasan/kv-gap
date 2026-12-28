import numpy as np
import pytest

from taugap.certify import (
    BlockSummary,
    certifiable,
    imputation_certificate,
    impute,
    price_window,
    radius_threshold,
    sparse_certificate,
    window_root,
)


def instance(rng, d=4, nb=5, m=4, nf=6, rho=0.5, tau=1.0):
    q = rng.normal(size=d)
    cents = rng.normal(size=(nb, d))
    keys = []
    for c in cents:
        u = rng.normal(size=(m, d))
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        keys.append(c + rho * u * rng.uniform(0, 1, (m, 1)))
    Kf = rng.normal(size=(nf, d))
    sums = [BlockSummary(c, rho, m, rng.normal(size=3)) for c in cents]
    return q, Kf, np.array(keys), sums, tau


def tv_true(q, Kf, keys, tau):
    s = np.concatenate([Kf @ q, (keys.reshape(-1, len(q)) @ q)]) / tau
    p = np.exp(s - s.max()); p /= p.sum()
    nf = len(Kf)
    sp = np.zeros_like(p); sp[:nf] = p[:nf] / p[:nf].sum()
    return p, sp, nf


def test_certificates_sound():
    rng = np.random.default_rng(0)
    for t in range(300):
        rho = rng.uniform(0.01, 1.5); tau = rng.uniform(0.3, 2)
        q, Kf, keys, sums, tau = instance(rng, rho=rho, tau=tau)
        p, sp, _ = tv_true(q, Kf, keys, tau)
        sc = Kf @ q
        tv_sparse = 0.5 * np.abs(p - sp).sum()
        assert sparse_certificate(q, sums, sc, None, tau) >= tv_sparse - 1e-12
        # imputed weights
        m = keys.shape[1]
        s = np.concatenate([sc, np.repeat([q @ b.centroid for b in sums], m)]) / tau
        w = np.exp(s - s.max()); w /= w.sum()
        tv_imp = 0.5 * np.abs(p - w).sum()
        assert imputation_certificate(q, sums, sc, None, tau) >= tv_imp - 1e-12


def test_mask():
    rng = np.random.default_rng(1)
    q, Kf, _, sums, tau = instance(rng)
    sc = Kf @ q
    mask = np.arange(len(sc)) < 3
    assert sparse_certificate(q, sums, sc, mask, tau) == pytest.approx(
        sparse_certificate(q, sums, sc[:3], None, tau))


def test_impute_matches_weights():
    rng = np.random.default_rng(2)
    q, Kf, keys, sums, tau = instance(rng)
    Vf = rng.normal(size=(len(Kf), 3))
    out = impute(q, Kf, Vf, sums, tau)
    m = keys.shape[1]
    s = np.concatenate([Kf @ q, np.repeat([q @ b.centroid for b in sums], m)]) / tau
    w = np.exp(s - s.max()); w /= w.sum()
    V = np.vstack([Vf, np.repeat([b.value_mean for b in sums], m, axis=0)])
    assert np.allclose(out, w @ V)


def test_imputation_beats_sparse_worst_case():
    # worst-case twins (all unread keys lifted): imputation error <= (1-e^-a) * sparse error
    rng = np.random.default_rng(3)
    for _ in range(200):
        d = 3; q = rng.normal(size=d); tau = rng.uniform(0.3, 2); r = rng.uniform(0.05, 1.5)
        nf, nu = 4, 5
        Kf = rng.normal(size=(nf, d)); C = rng.normal(size=(nu, d))
        a = np.linalg.norm(q) * r / tau
        sf = Kf @ q / tau; sc = C @ q / tau
        lifted = np.concatenate([sf, sc + a]); imp = np.concatenate([sf, sc])
        def norm(s): w = np.exp(s - s.max()); return w / w.sum()
        p = norm(lifted)
        sp = np.zeros_like(p); sp[:nf] = norm(sf)
        e_sp = 0.5 * np.abs(p - sp).sum()
        e_imp = 0.5 * np.abs(p - norm(imp)).sum()
        assert e_imp <= (1 - np.exp(-a)) * e_sp + 1e-12


def test_window_root_identities():
    for k in range(2, 50):
        x = window_root(k)
        assert (k - 1) * (k - 2) * x**2 + (k - 1) * x - 1 == pytest.approx(0, abs=1e-12)
        assert price_window(k, x * 0.99) and not price_window(k, x * 1.01)
    assert window_root(2) == pytest.approx(1)
    k = 3
    assert window_root(k) == pytest.approx(
        (np.sqrt((k - 1) * (5 * k - 9)) - (k - 1)) / (2 * (k - 1) * (k - 2)))
    phi_inv = (np.sqrt(5) - 1) / 2
    assert (10**7 - 1) * window_root(10**7) == pytest.approx(phi_inv, rel=1e-6)
    assert np.log(1 / window_root(10**6)) - np.log(10**6 - 1) == pytest.approx(
        np.log((1 + np.sqrt(5)) / 2), abs=1e-5)


def test_certifiable():
    q = np.array([1.0, 0, 0])
    s = [BlockSummary(np.zeros(3), 1.0, 2) for _ in range(4)]
    thr = np.log(1 / window_root(4))
    assert certifiable(q, s, tau=2 / thr * 0.99)
    assert not certifiable(q, s, tau=2 / thr * 1.01)


def test_radius_threshold_values():
    assert radius_threshold(3, 0.1) == pytest.approx(0.19643, abs=5e-6)
    assert radius_threshold(4, 0.05) == pytest.approx(0.21636, abs=5e-6)
    assert radius_threshold(5, 1.0) == 0
