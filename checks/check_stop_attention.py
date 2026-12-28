#!/usr/bin/env python3
"""Witness and unit checks for the P-STOP adaptive KV fetch benchmark.

Pure Python + numpy; no torch, no model checkpoint, no attention dump needed.
Run with:

    nix develop -c python3 checks/check_stop_attention.py

The checks cover:
  (a) ball/box mass and centred output certificates, and the safe-rel-stop
      guarantee, on random and adversarial distributions;
  (b) the Lagrangian budget oracle against brute-force enumeration;
  (c) patience / score-gap stopping against explicit step-by-step loops;
  (d) a synthetic bimodal easy/hard query set where adaptive patience saves
      more than 30% of KV reads at equal output error, while the safe ball
      stop pays the price of certainty;
  (e) the ``log |C|`` bias fixing routing on an imbalanced cluster pair;
  (f) collector metadata (``query_scale``/``queries_are_scaled``) resolving and
      verifying the query scaling before attention rows are trusted;
  (g) the shared ball/box log-mass bound helper used by routing and prefix
      certificates, the metric-specific safe-rule names, the honest method-role
      labels, and the exact bootstrap equality convention.
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import stop_attention as S  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers


def make_groups(cold: np.ndarray, cuts: list[int]) -> list[np.ndarray]:
    if cold.size == 0:
        return []
    parts = np.split(cold, [c for c in cuts if 0 < c < cold.size])
    return [p for p in parts if p.size]


def check_certificates(
    keys: np.ndarray,
    values: np.ndarray,
    q: np.ndarray,
    groups: list[np.ndarray],
    fixed: np.ndarray,
    label: str,
    order: np.ndarray | None = None,
) -> None:
    rec = S.sweep_arrays(q, keys, values, groups, fixed, order=order)
    missed = rec["missed_mass"]
    out = rec["out_err"]
    for name, bound in (
        ("mass_ub_ball", rec["mass_ub_ball"]),
        ("mass_ub_box", rec["mass_ub_box"]),
    ):
        assert np.isfinite(bound).all(), (label, name, bound)
        excess = float(np.max(missed - bound))
        assert excess <= 1e-5, (label, name, excess)
    for name, bound in (
        ("out_ub_ball", rec["out_ub_ball"]),
        ("out_ub_box", rec["out_ub_box"]),
    ):
        assert np.isfinite(bound).all(), (label, name, bound)
        excess = float(np.max(out - bound))
        assert excess <= 1e-4, (label, name, excess)
    for t in (0.05, 0.10, 0.20):
        p = S.mass_safe_stop_one(rec["mass_ub_ball"], t)
        assert float(missed[p]) <= t + 1e-9, (label, "mass ball", t, p, missed[p])
        p = S.mass_safe_stop_one(rec["mass_ub_box"], t)
        assert float(missed[p]) <= t + 1e-9, (label, "mass box", t, p, missed[p])
        p = S.rel_safe_stop_one(rec["out_ub_ball"], rec["o_norm"], t)
        assert float(rec["rel_err"][p]) <= t + 1e-9, (label, "rel ball", t, p, rec["rel_err"][p])
        p = S.rel_safe_stop_one(rec["out_ub_box"], rec["o_norm"], t)
        assert float(rec["rel_err"][p]) <= t + 1e-9, (label, "rel box", t, p, rec["rel_err"][p])


def ref_patience(signal: np.ndarray, delta: float, pat: int) -> int:
    g = len(signal) - 1
    streak = 0
    for p in range(1, g + 1):
        streak = streak + 1 if signal[p] <= delta else 0
        if streak >= pat:
            return p
    return g


def ref_score_gap(gaps: np.ndarray, tau: float) -> int:
    g = len(gaps) - 1
    for p in range(1, g + 1):
        if gaps[p] >= tau:
            return p
    return g


def build_bimodal() -> tuple[list[dict], int]:
    """Keys with large radii but group logits controlled by query direction.

    Easy queries see two high-mass groups followed by almost-zero mass.  Hard
    queries see equal mass in every group and group values on a circle, so the
    running output keeps moving until the last group.  The orthogonal spread
    makes the ball radius (and therefore the safe mass bound) enormous without
    changing either query's group logits.
    """
    n_groups, per, d, dv = 20, 4, 8, 2
    a = np.full(n_groups, -10.0)
    a[0], a[1] = 5.0, 4.5
    # Zero-mean spread of norm 20 in the directions orthogonal to both queries.
    # Equal radius in every group keeps the mass-bound score controlled by the
    # group mean instead of radius noise, and makes the ball bound enormous.
    spread = np.zeros((per, d))
    spread[0, 2] = 20.0
    spread[1, 2] = -20.0
    spread[2, 3] = 20.0
    spread[3, 3] = -20.0
    keys = []
    values = []
    for c in range(n_groups):
        kg = np.zeros((per, d))
        kg[:, 0] = a[c]
        kg += spread
        keys.append(kg)
        theta = 2.0 * math.pi * c / n_groups
        v = np.array([1.0 + math.cos(theta), math.sin(theta)])
        values.append(np.tile(v, (per, 1)))
    keys = np.vstack(keys)
    values = np.vstack(values)
    groups = [np.arange(c * per, (c + 1) * per) for c in range(n_groups)]
    fixed = np.empty(0, dtype=np.int64)
    q_easy = np.zeros(d)
    q_easy[0] = 1.0
    q_hard = np.zeros(d)
    q_hard[1] = 1.0
    records: list[dict] = []
    for prompt in range(10):
        for kind, q in (("easy", q_easy), ("hard", q_hard)):
            stats = S.summarize_groups(q, keys, values, groups)
            fl, _ = S.summarize_set(q, keys, values, fixed)
            orders, scores = S.routing_orders(q, stats, fl)
            rec = S.sweep_arrays(
                q, keys, values, groups, fixed,
                order=orders["mass_bound"], order_name="mass_bound",
            )
            rec.update({
                "prompt_idx": prompt,
                "layer": 0,
                "head": 0 if kind == "easy" else 1,
                "qpos": 0,
                "prompt": f"bimodal_{prompt:02d}",
                "group_mode": "block4",
                "routing": "mass_bound",
            })
            records.append(rec)
    return records, n_groups


# ---------------------------------------------------------------------------
# Tests


def test_scaling_detection() -> None:
    rng = np.random.default_rng(0)
    n, d, nq = 40, 8, 4
    keys = rng.normal(size=(n, d))
    qpos = np.arange(n - nq, n)
    queries = rng.normal(size=(nq, d)) * 5.0
    canonical = 1.0 / math.sqrt(d)
    attn_scaled = np.zeros((nq, n))
    attn_raw = np.zeros((nq, n))
    for r in range(nq):
        t = int(qpos[r])
        attn_scaled[r, : t + 1] = S.softmax((queries[r] * canonical) @ keys[: t + 1].T)
        attn_raw[r, : t + 1] = S.softmax(queries[r] @ keys[: t + 1].T)

    # No metadata: the saved attention rows decide.
    got = S.detect_query_scaling(keys, queries, attn_scaled, qpos)
    assert got["mode"] == "scaled", got
    assert got["source"] == "attention_rows", got
    assert abs(got["query_scale"] - canonical) < 1e-15, got
    assert got["max_abs_diff"] < 1e-10, got
    got = S.detect_query_scaling(keys, queries, attn_raw, qpos)
    assert got["mode"] == "raw", got
    assert got["query_scale"] == 1.0, got
    assert got["max_abs_diff"] < 1e-10, got

    # Collector metadata is read first and stored numerically, with a string
    # label beside it (never a string under the numeric ``query_scale`` key).
    got = S.detect_query_scaling(
        keys, queries, attn_scaled, qpos,
        meta={"query_scale": canonical, "queries_are_scaled": False},
    )
    assert got["mode"] == "scaled" and got["source"] == "meta.query_scale", got
    assert abs(got["query_scale"] - canonical) < 1e-15, got
    assert got["max_abs_diff"] < 1e-10, got
    got = S.detect_query_scaling(
        keys, queries, attn_raw, qpos, meta={"queries_are_scaled": True},
    )
    assert got["mode"] == "raw" and got["source"] == "meta.queries_are_scaled", got
    assert got["query_scale"] == 1.0, got
    assert got["max_abs_diff"] < 1e-10, got
    got = S.detect_query_scaling(keys, queries, attn_raw, qpos, meta={"query_scale": 1.0})
    assert got["mode"] == "raw" and got["query_scale"] == 1.0, got

    # A custom (RoPE-style) collector scale is applied exactly as given.
    custom = 0.7
    attn_custom = np.zeros((nq, n))
    for r in range(nq):
        t = int(qpos[r])
        attn_custom[r, : t + 1] = S.softmax((queries[r] * custom) @ keys[: t + 1].T)
    got = S.detect_query_scaling(keys, queries, attn_custom, qpos, meta={"query_scale": custom})
    assert got["mode"] == "custom", got
    assert abs(got["query_scale"] - custom) < 1e-15, got
    assert got["max_abs_diff"] < 1e-10, got

    # Legacy dumps stored a string label under the numeric key: move it.
    meta = S.normalize_meta_query_scale({"query_scale": "scaled"})
    assert "query_scale" not in meta and meta["query_scaling_mode"] == "scaled", meta
    meta = S.normalize_meta_query_scale({"query_scale": canonical})
    assert meta["query_scale"] == canonical, meta

    # A wrong hint must fail loudly and name softcap / sliding-window causes.
    for bad_meta in (
        {"query_scale": 1.0},                    # wrong factor for a scaled dump
        {"queries_are_scaled": True},            # wrong flag for a scaled dump
        {"query_scale": 0.7, "softcap": 30.0},   # softcap dump: no scale fixes it
        {"query_scale": 0.7, "sliding_window": 128},
    ):
        try:
            S.detect_query_scaling(keys, queries, attn_scaled, qpos, meta=bad_meta)
        except RuntimeError as exc:
            msg = str(exc)
            assert "softmax" in msg and "softcap" in msg and "sliding window" in msg, msg
            assert "query_scale" in msg, msg
        else:
            raise AssertionError(f"expected a scaling error for {bad_meta}")
    for bad_meta in (
        {"query_scale": "bogus"},
        {"query_scale": -1.0},
        {"query_scaling_mode": "sideways"},
    ):
        try:
            S.detect_query_scaling(keys, queries, attn_scaled, qpos, meta=bad_meta)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected a ValueError for {bad_meta}")
    print(
        f"scaling detection: rows + meta.query_scale/queries_are_scaled honored, "
        f"maxdiff={got['max_abs_diff']:.2e}, wrong hints rejected"
    )


def test_certificates() -> None:
    rng = np.random.default_rng(1)
    for trial in range(20):
        n = int(rng.integers(2, 80))
        d = int(rng.integers(1, 10))
        dv = int(rng.integers(1, 10))
        scale = 10.0 ** float(rng.uniform(-4, 3))
        keys = rng.normal(size=(n, d)) * scale
        values = rng.normal(size=(n, dv)) * scale
        q = rng.normal(size=d) * 10.0 ** float(rng.uniform(-4, 3))
        n_fixed = int(rng.integers(0, min(5, n) + 1))
        fixed = np.sort(rng.choice(n, size=n_fixed, replace=False))
        cold = np.setdiff1d(np.arange(n), fixed)
        if cold.size:
            k = int(rng.integers(1, min(8, cold.size) + 1))
            cuts = sorted(rng.choice(np.arange(1, cold.size), size=max(0, k - 1), replace=False).tolist())
            groups = make_groups(cold, cuts)
        else:
            groups = []
        check_certificates(keys, values, q, groups, fixed, f"random{trial}")
        if groups:
            # A non-identity routing order exercises the permutation-sensitive
            # output certificate; the bound must hold for every fetch order.
            perm = rng.permutation(len(groups))
            check_certificates(keys, values, q, groups, fixed,
                               f"random{trial}-perm", order=perm)

    # Adversarial: extreme antipodal keys, unequal cluster radii, zero query,
    # zero values, duplicate keys and a huge-norm query.
    keys = np.array([
        [1e3, 0, 0], [-1e3, 0, 0], [0, 1e3, 0],
        [0, -1e3, 0], [0, 0, 1e3], [0, 0, -1e3],
    ], dtype=float)
    values = np.array([
        [1e3, 0], [-1e3, 0], [0, 1e3],
        [0, -1e3], [1e3, 1e3], [-1e3, -1e3],
    ], dtype=float)
    groups = [np.array([0]), np.array([1, 2, 3]), np.array([4, 5])]
    for label, q in (
        ("antipodal", np.array([1e3, -1e3, 1.0])),
        ("zero-query", np.zeros(3)),
        ("huge-query", np.array([1e6, 2e6, 3e6])),
    ):
        check_certificates(keys, values, q, groups, np.empty(0, dtype=np.int64), label)
        check_certificates(keys, values, q, groups, np.empty(0, dtype=np.int64),
                           label + "-reverse", order=np.array([2, 1, 0]))

    keys0 = np.zeros((10, 3))
    values0 = np.zeros((10, 4))
    groups0 = [np.arange(0, 5), np.arange(5, 10)]
    check_certificates(keys0, values0, np.ones(3), groups0,
                       np.empty(0, dtype=np.int64), "all-zero")
    # A group that is a single point (zero radius) and a duplicated-key group.
    dup_keys = np.vstack([np.ones((6, 2)), np.array([[0.0, 1.0]])])
    dup_values = np.vstack([np.ones((6, 2)), np.array([[1.0, -1.0]])])
    dup_groups = [np.arange(6), np.array([6])]
    check_certificates(dup_keys, dup_values, np.array([2.0, 0.5]), dup_groups,
                       np.empty(0, dtype=np.int64), "duplicate-radius")

    # The benchmark's own audit must report zero violations on these witnesses.
    audit_records = []
    for i, (kk, vv, qq, gg) in enumerate((
        (keys, values, np.array([1e3, -1e3, 1.0]), groups),
        (keys0, values0, np.ones(3), groups0),
        (dup_keys, dup_values, np.array([2.0, 0.5]), dup_groups),
    )):
        rec = S.sweep_arrays(qq, kk, vv, gg, np.empty(0, dtype=np.int64),
                             order=np.arange(len(gg))[::-1])
        rec.update({"prompt_idx": 0, "layer": 0, "head": i, "qpos": 0})
        audit_records.append(rec)
    audit = S.certificate_checks(audit_records, [0.05, 0.10, 0.20])
    assert audit["total_violations"] == 0, audit
    assert audit["steps_checked"] > 0
    assert audit["scope"] == "val_and_test", audit
    print("certificates: random + adversarial mass/output/rel-safe checks passed; "
          f"audit scope={audit['scope']} steps={audit['steps_checked']} violations=0")


def test_patience_and_score_gap() -> None:
    rng = np.random.default_rng(2)
    n, width = 40, 12
    lengths = rng.integers(0, width, size=n)
    signal = np.full((n, width), np.inf)
    gaps = np.full((n, width), np.inf)
    for i in range(n):
        g = int(lengths[i])
        if g:
            signal[i, 1:g + 1] = 10.0 ** rng.uniform(-8, 2, size=g)
            gaps[i, 1:g] = rng.uniform(0, 50, size=max(0, g - 1))
        if g >= 1:
            gaps[i, g] = np.inf
    for pat in (1, 2, 3):
        for delta in (0.0, 1e-6, 1e-3, 0.1, 1.0, 10.0):
            got = S.patience_stops(signal, lengths, delta, pat)
            want = np.array([
                ref_patience(signal[i, : int(lengths[i]) + 1], delta, pat)
                for i in range(n)
            ])
            assert np.array_equal(got, want), (pat, delta, got, want)
            for i in range(n):
                one = S.patience_stop_one(signal[i, : int(lengths[i]) + 1], delta, pat)
                assert one == want[i], (i, pat, delta, one, want[i])
    for tau in (0.0, 0.5, 7.0, 40.0, np.inf):
        got = S.score_gap_stops(gaps, lengths, tau)
        want = np.array([
            ref_score_gap(gaps[i, : int(lengths[i]) + 1], tau) for i in range(n)
        ])
        assert np.array_equal(got, want), (tau, got, want)
        for i in range(n):
            one = S.score_gap_stop_one(gaps[i, : int(lengths[i]) + 1], tau)
            assert one == want[i], (i, tau, one, want[i])
    print("stopping loops: patience_out/mass/score_gap match explicit references")


def test_oracle_bruteforce() -> None:
    # Two queries with different trade-off slopes.  The supported optimum at
    # target 0.15 is A_low + B_high: mean err 0.15, mean work 1.0.
    err = np.array([
        [0.0, 0.1],   # A: low-error/fetch, high-error/no-fetch
        [0.0, 0.3],   # B: switch happens at lambda=0.05
    ])
    kv = np.array([
        [1.0, 0.0],
        [6.0, 0.0],
    ])
    for target, want_work, want_err in (
        (0.15, 0.5, 0.15),
        (0.20, 0.0, 0.20),
        (0.00, 3.5, 0.0),
    ):
        picks, lam, achieved, met = S.oracle_pick(err, kv, target)
        got_work = float(kv[np.arange(2), picks].mean())
        got_err = float(err[np.arange(2), picks].mean())
        # brute force over all 2^2 per-query choices
        best = math.inf
        for a in (0, 1):
            for b in (0, 1):
                e = float(err[[0, 1], [a, b]].mean())
                w = float(kv[[0, 1], [a, b]].mean())
                if e <= target + 1e-12 and w < best:
                    best = w
        assert abs(got_work - best) < 1e-12, (target, got_work, best, picks, lam)
        assert abs(got_work - want_work) < 1e-12, (target, got_work, want_work)
        assert abs(got_err - want_err) < 1e-12, (target, got_err, want_err)
        assert abs(achieved - got_err) < 1e-12
        assert met == (achieved <= target + 1e-12)
    print("oracle: Lagrangian picks match brute-force optimum on designed convex example")


def test_bimodal_adaptive_saves_kv() -> None:
    records, n_groups = build_bimodal()
    fixed = S.fixed_rule_curves(records)
    pat_out = S.patience_rule_curves(records, "step_out_delta", 2)
    pat_mass = S.patience_rule_curves(records, "step_mass_gain", 2)
    safe_ball = S.safe_rule_curves(records, "ball", "rel_err")
    safe_box = S.safe_rule_curves(records, "box", "rel_err")
    # Relative-error readings must not masquerade as missed-mass ones.
    assert safe_ball.name == "rel_safe_ball", safe_ball.name
    assert safe_box.name == "rel_safe_box", safe_box.name
    assert S.safe_rule_curves(records, "ball", "missed_mass").name == "mass_safe_ball"
    assert S.safe_rule_curves(records, "box", "missed_mass").name == "mass_safe_box"

    target = 0.05
    fixed_kv = float(S.point_curve_stats(fixed.curves["rel_err"], target)["kv"])
    pat_out_kv = float(S.point_curve_stats(pat_out.curves["rel_err"], target)["kv"])
    pat_mass_kv = float(S.point_curve_stats(pat_mass.curves["rel_err"], target)["kv"])
    assert pat_out_kv <= 0.70 * fixed_kv, (pat_out_kv, fixed_kv)
    assert pat_mass_kv <= 0.70 * fixed_kv, (pat_mass_kv, fixed_kv)

    # Exact safe stop at the target: full fetch is required on the hard query,
    # and the huge ball radii keep the bound above the target on the easy one.
    col = int(np.argmin(np.abs(safe_ball.params - target)))
    pidx = safe_ball.pidx[:, col]
    safe_kv = float(np.mean([r["kv_frac"][int(p)] for r, p in zip(records, pidx)]))
    safe_err = float(np.mean([r["rel_err"][int(p)] for r, p in zip(records, pidx)]))
    assert safe_err <= target + 1e-9, (safe_err, target)
    assert safe_kv > 0.90, safe_kv
    assert safe_kv > 1.5 * pat_mass_kv, (safe_kv, pat_mass_kv)
    assert safe_kv > fixed_kv, (safe_kv, fixed_kv)

    box_col = int(np.argmin(np.abs(safe_box.params - target)))
    box_kv = float(np.mean([
        r["kv_frac"][int(p)] for r, p in zip(records, safe_box.pidx[:, box_col])
    ]))
    assert box_kv < safe_kv, (box_kv, safe_kv)

    # Equal-error interpolation itself must be monotone and bracketed.
    st = S.point_curve_stats(fixed.curves["rel_err"], target)
    assert st["target_met"] and st["bracket_err"][0] <= st["err"] <= st["bracket_err"][1]
    print(
        f"bimodal: target={target:.2f} fixed={fixed_kv:.3f}, "
        f"patience_out={pat_out_kv:.3f} (-{100*(1-pat_out_kv/fixed_kv):.0f}%), "
        f"patience_mass={pat_mass_kv:.3f} (-{100*(1-pat_mass_kv/fixed_kv):.0f}%), "
        f"safe_ball={safe_kv:.3f} (price of certainty), safe_box={box_kv:.3f}"
    )


def test_variable_g_fixed() -> None:
    rng = np.random.default_rng(3)
    records = []
    for i, n in enumerate((12, 25)):
        d = 4
        keys = rng.normal(size=(n, d))
        values = rng.normal(size=(n, 3))
        q = rng.normal(size=d)
        fixed = np.array([0])
        cold = np.setdiff1d(np.arange(n), fixed)
        groups = [cold[j:j + 4] for j in range(0, len(cold), 4)]
        rec = S.sweep_arrays(q, keys, values, groups, fixed)
        rec.update({"prompt_idx": i, "layer": 0, "head": i, "qpos": n - 1})
        records.append(rec)
    fixed = S.fixed_rule_curves(records)
    max_g = max(int(r["G"]) for r in records)
    assert fixed.pidx.shape == (2, max_g + 1), fixed.pidx.shape
    for i, rec in enumerate(records):
        for k in range(max_g + 1):
            assert fixed.pidx[i, k] == min(k, int(rec["G"])), (i, k, fixed.pidx[i, k])
    st = S.point_curve_stats(fixed.curves["rel_err"], 0.2)
    assert math.isfinite(st["kv"]) and st["target_met"], st
    print(f"variable G: fixed k clamped at G_q (max G={max_g})")


def test_log_bias_routing() -> None:
    k0 = np.array([1.0, 0.0])
    k1 = np.array([0.0, 1.0])
    keys = np.vstack([np.tile(k0, (10, 1)), k1[None, :]])
    values = np.vstack([np.tile(np.array([1.0, 0.0]), (10, 1)), np.array([[0.0, 1.0]])])
    groups = [np.arange(0, 10), np.array([10])]
    q = np.array([0.2, 2.0])
    stats = S.summarize_groups(q, keys, values, groups)
    fl, fc = S.summarize_set(q, keys, values, np.empty(0, dtype=np.int64))
    orders, scores = S.routing_orders(q, stats, fl)

    assert orders["mean"][0] == 1, orders  # plain mean prefers the singleton
    assert orders["bias"][0] == 0, orders  # log|C| prefers the 10-key cluster
    assert np.array_equal(orders["bias"], orders["oracle_order"]), orders
    assert np.array_equal(orders["mass_bound"], orders["oracle_order"]), orders
    assert np.array_equal(orders["quest_box"], orders["oracle_order"]), orders

    err_mean = S.sweep_arrays(q, keys, values, groups, np.empty(0, dtype=np.int64),
                              order=orders["mean"], order_name="mean")["rel_err"][1]
    err_bias = S.sweep_arrays(q, keys, values, groups, np.empty(0, dtype=np.int64),
                              order=orders["bias"], order_name="bias")["rel_err"][1]
    assert err_bias < 0.8 * err_mean, (err_bias, err_mean)
    print(f"log-count bias: first-group rel_err mean={err_mean:.3f} -> bias={err_bias:.3f}")


def test_bound_helper_identity() -> None:
    """routing_scores and prefix_sweep must read ONE ball/box log-mass helper."""
    rng = np.random.default_rng(4)
    for trial in range(12):
        n = int(rng.integers(2, 60))
        d = int(rng.integers(1, 9))
        dv = int(rng.integers(1, 6))
        keys = rng.normal(size=(n, d)) * 10.0 ** float(rng.uniform(-3, 2))
        values = rng.normal(size=(n, dv))
        q = rng.normal(size=d) * 10.0 ** float(rng.uniform(-3, 3))
        n_fixed = int(rng.integers(0, min(4, n) + 1))
        fixed = np.sort(rng.choice(n, size=n_fixed, replace=False))
        cold = np.setdiff1d(np.arange(n), fixed)
        if cold.size:
            k = int(rng.integers(1, min(6, cold.size) + 1))
            cuts = sorted(rng.choice(np.arange(1, cold.size), size=max(0, k - 1),
                                     replace=False).tolist())
            groups = make_groups(cold, cuts)
        else:
            groups = []
        stats = S.summarize_groups(q, keys, values, groups)
        fl, fc = S.summarize_set(q, keys, values, fixed)
        scores = S.routing_scores(q, stats, fl)
        ball, box = S.log_mass_upper_bounds(q, stats)
        assert np.array_equal(scores["mass_bound"], ball), trial
        assert np.array_equal(scores["quest_box"], box), trial

        order = np.arange(len(groups), dtype=np.int64)
        sweep = S.prefix_sweep(q, stats, fl, fc, order, ball[order], n, int(fixed.size))
        assert np.array_equal(sweep["log_mass_ub_ball"], ball), trial
        assert np.array_equal(sweep["log_mass_ub_box"], box), trial
        assert np.array_equal(sweep["log_mass_ub_ball"], scores["mass_bound"]), trial
        assert np.array_equal(sweep["log_mass_ub_box"], scores["quest_box"]), trial
        # routing order and certificate order are the same permutation
        assert np.array_equal(
            np.argsort(-scores["mass_bound"], kind="stable"),
            np.argsort(-sweep["log_mass_ub_ball"], kind="stable"),
        ), trial
        # bias is the ball bound without the radius term
        assert np.allclose(
            scores["bias"], ball - float(np.linalg.norm(q)) * stats.key_radius
        ), trial
    print("bound helper: mass_bound/quest_box identical across routing_scores and "
          "prefix_sweep certificates")


def _ref_left_interp(e: np.ndarray, w: np.ndarray, t: float) -> float:
    """Reference equal-error read with ``searchsorted(..., 'left')``."""
    j = int(np.searchsorted(e, t, side="left"))
    if j == 0:
        return float(w[0])
    if j == e.size:
        return float(w[-1])
    f = (t - e[j - 1]) / max(e[j] - e[j - 1], 1e-300)
    return float(w[j - 1] + f * (w[j] - w[j - 1]))


def test_boot_equality_convention() -> None:
    # Duplicate errors at the target: '<' must pick the first equal column, the
    # same column ``interp_frontier``'s searchsorted(..., 'left') picks, not the
    # last one that the old '<=' convention selected.
    err = np.array([[0.1, 0.2, 0.2, 0.4]])
    kv = np.array([[1.0, 0.9, 0.5, 0.2]])
    curve = S.Curve(name="boot-eq", params=np.arange(4, dtype=float), metric="rel_err",
                    err=err, kv=kv, prompt_idx=np.zeros(1, dtype=np.int64), n_prompts=1)
    counts = np.ones((1, 1), dtype=np.float64)
    got = float(S.boot_kv_targets(curve, [0.2], counts)[0.2][0])
    assert abs(got - 0.9) < 1e-15, got   # first column with e >= target
    assert abs(got - 0.5) > 1e-6, got    # not the old '<=' column

    # Random frontiers: the bootstrap must agree with searchsorted(..., 'left').
    rng = np.random.default_rng(5)
    for trial in range(20):
        c = int(rng.integers(2, 12))
        be = np.sort(rng.uniform(0.0, 1.0, size=c))
        bw = np.minimum.accumulate(rng.uniform(0.1, 1.0, size=c))
        curve = S.Curve(name="boot", params=np.arange(c, dtype=float), metric="rel_err",
                        err=be[None, :], kv=bw[None, :],
                        prompt_idx=np.zeros(1, dtype=np.int64), n_prompts=1)
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            got = float(S.boot_kv_targets(curve, [t], counts)[t][0])
            want = _ref_left_interp(be, bw, t)
            assert abs(got - want) < 1e-12, (trial, t, got, want)
    print("bootstrap equal-error read: '<' matches searchsorted(..., 'left')")


def test_method_roles_and_names() -> None:
    roles = S.method_roles()
    assert roles["fixed"] == "fixed_baseline", roles
    assert roles["oracle"] == "oracle_stopping_ceiling", roles
    for name in ("patience_out_p1", "patience_out_p2", "patience_mass_p3", "score_gap"):
        assert roles[name].startswith("equal_error_curve_"), (name, roles[name])
        assert roles[f"{name}_tuned"] == "deployable_val_tuned", (name, roles)
        assert f"{name}_guaranteed" not in roles
    for metric in ("missed_mass", "rel_err"):
        for bound in ("ball", "box"):
            name = S.safe_rule_name(metric, bound)
            assert roles[name] == "equal_error_curve_safe_stop", (name, roles)
            assert roles[f"{name}_tuned"] == "deployable_val_tuned", (name, roles)
            assert roles[f"{name}_guaranteed"] == "certified_exact_stop", (name, roles)
    assert "mass_safe_ball" in roles and "rel_safe_ball" in roles, roles
    for name, role in roles.items():
        assert "online" not in role, (name, role)
        if name.endswith("_tuned"):
            assert role == "deployable_val_tuned", (name, role)
        elif name.endswith("_guaranteed"):
            assert role == "certified_exact_stop", (name, role)

    # End-to-end: evaluate() emits metric-specific rule keys, and the
    # per-head/per-layer breakdown lists the same safe-rule names.
    records, _ = build_bimodal()
    counts = S.boot_counts(5, 2, 0)
    results, breakdown, _rows = S.evaluate(
        records, ["block4"], [0.05], n_val=5, n_test_prompts=5, counts=counts, boot=2
    )
    rel_block = results["rel_err"]["0.05"]["block4"]["mass_bound"]
    mass_block = results["missed_mass"]["0.05"]["block4"]["mass_bound"]
    for bound in ("ball", "box"):
        for suffix in ("", "_tuned", "_guaranteed"):
            assert f"rel_safe_{bound}{suffix}" in rel_block, sorted(rel_block)
            assert f"mass_safe_{bound}{suffix}" in mass_block, sorted(mass_block)
    for grouping in ("by_head", "by_layer"):
        sub = breakdown["rel_err"]["0.05"]["block4"]["mass_bound"][grouping]
        for key in sub:
            assert "rel_safe_ball" in sub[key] and "rel_safe_box" in sub[key], (key, sub[key])
            assert "mass_safe_ball" not in sub[key], (key, sub[key])
    assert "patience_out_p2_tuned" in rel_block, sorted(rel_block)
    print("method roles + metric-specific safe names: equal-error curve readings, "
          "deployable val-tuned, certified exact stop")


def test_frontier_and_split() -> None:
    curve = S.Curve(
        name="synthetic", params=np.arange(4, dtype=float), metric="rel_err",
        err=np.array([[0.1, 0.2, 0.3, 0.4]]),
        kv=np.array([[1.0, 0.8, 0.9, 0.2]]),
        prompt_idx=np.zeros(1, dtype=np.int64), n_prompts=1,
    )
    st = S.point_curve_stats(curve, 0.25)
    assert st["status"] == "interpolated", st
    assert abs(st["kv"] - 0.65) < 1e-12, st
    assert S.point_curve_stats(curve, 0.05)["kv"] == 1.0
    assert S.point_curve_stats(curve, 0.5)["kv"] == 0.2
    frontier = S.build_frontier(np.array([0.1, 0.2, 0.3, 0.4]),
                                np.array([1.0, 0.8, 0.9, 0.2]))
    assert frontier["dropped"] == 1, frontier
    assert S.split_prompts(10, 0.5) == (5, 5)
    assert S.split_prompts(3, 0.5) == (1, 2)
    assert S.split_prompts(1, 0.5) == (0, 1)
    print("frontier interpolation and prompt split: OK")


def main() -> None:
    t0 = time.perf_counter()
    test_scaling_detection()
    test_certificates()
    test_patience_and_score_gap()
    test_oracle_bruteforce()
    test_bimodal_adaptive_saves_kv()
    test_variable_g_fixed()
    test_log_bias_routing()
    test_frontier_and_split()
    test_bound_helper_identity()
    test_boot_equality_convention()
    test_method_roles_and_names()
    dt = time.perf_counter() - t0
    assert dt < 2.0, f"checks took {dt:.2f}s; keep them under 2s"
    print(f"all stop_attention checks passed in {dt:.2f}s")


if __name__ == "__main__":
    main()
