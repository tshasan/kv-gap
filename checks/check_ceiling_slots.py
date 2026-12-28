#!/usr/bin/env python3
"""Pure-numpy checks for the P0b learned-slot ceiling."""

import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import ceiling_slots as C  # noqa: E402


def main() -> None:
    # (a) Slot attention: logits are q.k + bias and weights sum to one.
    keys = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    values = np.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    bias = np.asarray([0.0, math.log(2.0), -1.0])
    query = np.asarray([0.5, -0.25])
    expected_logits = keys @ query + bias
    expected_weights = np.exp(expected_logits - expected_logits.max())
    expected_weights = expected_weights / expected_weights.sum()
    weights, output = C.slot_attention(keys, values, bias, query)
    assert np.allclose(weights, expected_weights), (weights, expected_weights)
    assert math.isclose(float(weights.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert np.allclose(output, expected_weights @ values), (output, values)

    # Zero bias must reproduce ordinary token attention.
    zero_weights, zero_output = C.slot_attention(
        keys, values, np.zeros(len(keys)), query
    )
    token_weights, token_output = C.token_attention(keys, values, query)
    assert np.allclose(token_weights, zero_weights), (token_weights, zero_weights)
    assert np.allclose(token_output, zero_output), (token_output, zero_output)

    # (b) Fit/report splits are disjoint and cover every saved query.
    for n_query in range(2, 33):
        fit, report = C.split_query_indices(n_query)
        assert set(fit).isdisjoint(report), (n_query, fit, report)
        assert sorted(fit + report) == list(range(n_query))
        assert fit == list(range(n_query // 2))
        assert report == list(range(n_query // 2, n_query))

    qpos = list(range(500, 508))
    plan = C.plan_fit_report(qpos, len(qpos), 0.15, recent_window=8)
    assert set(plan["fit_indices"]).isdisjoint(plan["report_indices"])
    assert plan["cold_end_fit"] <= (
        min(qpos[i] + 1 for i in plan["fit_indices"]) -
        plan["recent_reserve"]
    )
    for idx, tail, total in zip(
        plan["report_indices"], plan["tail_by_report"],
        plan["total_by_report"],
    ):
        assert tail == qpos[idx] + 1 - plan["cold_end_fit"], (idx, tail)
        assert total == plan["b_cold"] + tail
        assert total <= plan["budget"], (idx, total, plan)
    assert plan["b_cold"] >= 1, plan

    # (c) Headroom is the relative output-error reduction.
    assert math.isclose(C.headroom(0.2, 0.1), 0.5, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(C.headroom(0.2, 0.3), -0.5, rel_tol=0.0, abs_tol=1e-12)
    assert C.headroom(0.0, 0.0) == 0.0
    assert C.headroom(0.0, 1.0) is None

    # (d) Prompt-clustered CIs resample prompts, are deterministic for a fixed
    # seed, and fall back to record level for one prompt.
    rows = [
        {"prompt": "a", "out": 1.0},
        {"prompt": "a", "out": 1.0},
        {"prompt": "b", "out": 1.0},
        {"prompt": "b", "out": 1.0},
    ]
    ci = C.prompt_clustered_ci(rows, "out", n_boot=500, seed=0)
    assert ci["mean"] == 1.0
    assert ci["ci95"] == [1.0, 1.0], ci
    assert ci["n"] == 4 and ci["n_prompts"] == 2
    assert ci["ci_level"] == "prompt"
    again = C.prompt_clustered_ci(rows, "out", n_boot=500, seed=0)
    assert ci == again

    varied = [
        {"prompt": "a", "out": 1.0},
        {"prompt": "a", "out": 2.0},
        {"prompt": "b", "out": 3.0},
        {"prompt": "b", "out": 4.0},
    ]
    varied_ci = C.prompt_clustered_ci(varied, "out", n_boot=2000, seed=0)
    assert math.isclose(varied_ci["mean"], 2.5, rel_tol=0.0, abs_tol=1e-12)
    lo, hi = varied_ci["ci95"]
    assert lo <= varied_ci["mean"] <= hi, varied_ci
    assert 1.0 <= lo <= hi <= 4.0, varied_ci

    single = C.prompt_clustered_ci(
        [{"prompt": "a", "out": 1.0}, {"prompt": "a", "out": 2.0}],
        "out", n_boot=200, seed=0,
    )
    assert single["ci_level"] == "record", single
    assert single["n_prompts"] == 1

    # (e) The numpy Adam fallback runs and keeps the requested slot count.
    cold_keys = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    cold_values = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    q = np.asarray([1.0, 0.0])
    _, exact_out = C.token_attention(cold_keys, cold_values, q)
    fit = C._fit_numpy(
        cold_keys, cold_values,
        [{
            "q": q,
            "tail_keys": np.zeros((0, 2)),
            "tail_values": np.zeros((0, 2)),
            "exact_out": exact_out,
        }],
        2, steps=5, lr=0.05, refine_steps=0,
    )
    slot_keys, slot_values, slot_bias, loss = fit
    assert slot_keys.shape == (2, 2), slot_keys.shape
    assert slot_values.shape == (2, 2), slot_values.shape
    assert slot_bias.shape == (2,), slot_bias.shape
    assert math.isfinite(loss), loss

    # (f) Query scaling comes from metadata (fallback 1/sqrt(head_dim)),
    # scaled queries are not scaled twice, and soft-capped/windowed attention
    # is rejected instead of silently mismatching the stored rows.
    dim = 4
    default_geometry = C.attention_geometry({}, dim)
    assert math.isclose(
        default_geometry["query_scale"], 1.0 / math.sqrt(dim),
        rel_tol=0.0, abs_tol=1e-15,
    )
    assert default_geometry["scale_source"] == "1/sqrt(head_dim)"
    assert default_geometry["queries_are_scaled"] is False

    meta_geometry = C.attention_geometry(
        {"query_scale": 0.125, "queries_are_scaled": True}, dim
    )
    assert meta_geometry["query_scale"] == 0.125, meta_geometry
    assert meta_geometry["scale_source"] == "meta.query_scale", meta_geometry
    assert meta_geometry["queries_are_scaled"] is True, meta_geometry

    raw_query = np.asarray([1.0, -2.0, 0.5, 0.25])
    assert np.allclose(
        C.effective_query(raw_query, default_geometry),
        raw_query / math.sqrt(dim),
    )
    assert np.allclose(
        C.effective_query(raw_query, meta_geometry), raw_query
    )

    for unsupported in ({"attn_logit_softcapping": 30.0},
                        {"sliding_window": 8}):
        try:
            C.attention_geometry(unsupported, dim)
        except ValueError as exc:
            assert "unsupported" in str(exc).lower(), exc
        else:
            raise AssertionError(
                f"expected unsupported metadata {unsupported} to raise"
            )

    # Recomputed softmax must match the stored attention row, so a scaling bug
    # can never pass silently.
    parity_keys = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    parity_queries = np.asarray([[2.0, 0.5], [-0.5, 1.5]])
    parity_qpos = [1, 2]
    parity_geometry = C.attention_geometry({}, 2)

    def stored_rows(scale: float) -> list[list[float]]:
        rows = []
        for query, t in zip(parity_queries, parity_qpos):
            logits = parity_keys[:t + 1] @ (query * scale)
            exps = np.exp(logits - logits.max())
            row = np.zeros(len(parity_keys))
            row[:t + 1] = exps / exps.sum()
            rows.append(row.tolist())
        return rows

    good_rows = stored_rows(parity_geometry["query_scale"])
    parity = C.verify_query_parity(
        parity_keys.tolist(), parity_queries.tolist(), good_rows,
        parity_qpos, parity_geometry,
    )
    assert parity["max_abs_diff"] < 1e-12, parity
    assert parity["query_scale"] == parity_geometry["query_scale"]
    try:
        C.verify_query_parity(
            parity_keys.tolist(), parity_queries.tolist(),
            stored_rows(0.125), parity_qpos, parity_geometry,
        )
    except ValueError as exc:
        assert "disagrees" in str(exc), exc
    else:
        raise AssertionError("expected a query-scale mismatch to raise")
    # The same rows pass once the geometry matches the collector's scale.
    matched = C.verify_query_parity(
        parity_keys.tolist(), parity_queries.tolist(), stored_rows(0.125),
        parity_qpos, C.attention_geometry({"query_scale": 0.125}, 2),
    )
    assert matched["max_abs_diff"] < 1e-12, matched

    # (g) Both headroom estimators are reported with their own matching CI on
    # skewed rows, where mean-of-ratios and ratio-of-means genuinely differ.
    skewed = [
        {"prompt": "p1", "window_out": 1.0, "ceiling_out": 0.9},
        {"prompt": "p2", "window_out": 1.0, "ceiling_out": 0.9},
        {"prompt": "p3", "window_out": 1.0, "ceiling_out": 0.9},
        {"prompt": "p4", "window_out": 0.01, "ceiling_out": 0.0},
    ]
    headroom_summary = C._headroom_summary(skewed, n_boot=2000, seed=0)
    mean_of_ratios = headroom_summary["headroom_mean_of_ratios"]
    ratio_of_means = headroom_summary["headroom_ratio_of_means"]
    assert math.isclose(
        mean_of_ratios["mean"], 0.325, rel_tol=0.0, abs_tol=1e-12
    ), mean_of_ratios
    assert math.isclose(
        ratio_of_means["mean"], 1.0 - 0.675 / 0.7525,
        rel_tol=0.0, abs_tol=1e-12,
    ), ratio_of_means
    assert math.isclose(
        ratio_of_means["mean"],
        C.headroom(headroom_summary["window_out"],
                   headroom_summary["ceiling_out"]),
        rel_tol=0.0, abs_tol=1e-12,
    ), ratio_of_means
    for block in (mean_of_ratios, ratio_of_means):
        lo, hi = block["ci95"]
        assert lo is not None and hi is not None, block
        assert lo <= block["mean"] <= hi, block
    # Each CI belongs to its own estimator: swapping them would put the
    # ratio-of-means point estimate outside its CI.
    assert mean_of_ratios["ci95"][0] == ratio_of_means["ci95"][0]
    assert math.isclose(
        mean_of_ratios["ci95"][1], 0.775, rel_tol=0.0, abs_tol=1e-12
    ), mean_of_ratios
    assert math.isclose(
        ratio_of_means["ci95"][1], 0.12621359223300976,
        rel_tol=0.0, abs_tol=1e-12,
    ), ratio_of_means
    assert mean_of_ratios["mean"] - ratio_of_means["mean"] > 0.2
    assert mean_of_ratios["ci95"][1] > ratio_of_means["ci95"][1]

    # A single prompt falls back to record-level resampling and keeps the
    # point/CI pairing intact.
    single_prompt = C._headroom_summary(
        [dict(row, prompt="solo") for row in skewed], n_boot=500, seed=0
    )
    assert single_prompt["ci_level"] == "record", single_prompt
    for name in ("headroom_mean_of_ratios", "headroom_ratio_of_means"):
        block = single_prompt[name]
        assert block["ci_level"] == "record", block
        lo, hi = block["ci95"]
        assert lo <= block["mean"] <= hi, block

    # (h) The same estimator/CI pairing holds overall and per head.
    def ceiling_record(prompt, layer, head, window, ceiling):
        return {
            "prompt": prompt, "layer": layer, "head": head, "qpos": 0,
            "budget_ratio": 0.15, "budget": 8, "b_cold": 4, "cold_end": 16,
            "slots": 8, "seed": 0, "method": "learned_ceiling", "tv": None,
            "out": ceiling, "window_out": window, "ceiling_out": ceiling,
            "headroom": C.headroom(window, ceiling),
        }

    skewed_records = [
        ceiling_record(prompt, 0, 0, window, ceiling)
        for prompt, window, ceiling in (
            ("p1", 1.0, 0.9), ("p2", 1.0, 0.9),
            ("p3", 1.0, 0.9), ("p4", 0.01, 0.0),
        )
    ] + [
        ceiling_record(prompt, 0, 1, window, ceiling)
        for prompt, window, ceiling in (
            ("p1", 0.2, 0.1), ("p2", 0.2, 0.1),
            ("p3", 0.2, 0.1), ("p4", 0.3, 0.2),
        )
    ]
    aggregated = C.summarize_records(skewed_records, n_boot=1000, seed=0)
    budget_summary = aggregated["budgets"]["0.150"]
    blocks = [budget_summary["overall_headroom"]]
    blocks.extend(budget_summary["per_head"].values())
    for block in blocks:
        for name in ("headroom_mean_of_ratios", "headroom_ratio_of_means"):
            entry = block[name]
            lo, hi = entry["ci95"]
            assert lo is not None and hi is not None, (name, entry)
            assert lo <= entry["mean"] <= hi, (name, entry)
    assert math.isclose(
        budget_summary["per_head"]["0:0"]["headroom_mean_of_ratios"]["mean"],
        0.325, rel_tol=0.0, abs_tol=1e-12,
    )

    print("ceiling slots: slot math, split, headroom, CI, scaling, parity, "
          "numpy fit OK")


if __name__ == "__main__":
    main()
