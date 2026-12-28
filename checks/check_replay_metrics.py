#!/usr/bin/env python3
"""Directional and regression checks for the replay metrics, using lists only."""

import json
import math
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import certified_kv as CK  # noqa: E402
import replay_metrics as R  # noqa: E402


def softmax(xs):
    z = sum(math.exp(x) for x in xs)
    return [math.exp(x) / z for x in xs]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def attn_row(q, keys):
    scale = 1.0 / math.sqrt(len(keys[0]))
    return softmax([dot(q, k) * scale for k in keys])


def get(records, method, t):
    return [r for r in records if r["method"] == method and r["qpos"] == t]


def main() -> None:
    # Eight duplicate keys plus one competing key: unequal cluster occupancy,
    # so the log-count bias is visible.
    k0 = (1.0, 0.0)
    k1 = (0.0, 1.0)
    keys = [k0] * 4 + [k1] + [k0] * 4
    values = [(1.0, 0.0)] * 4 + [(0.0, 1.0)] + [(1.0, 0.0)] * 4
    q_history = (-1.0, 0.5)   # favours k1
    q_current = (2.0, 0.5)    # favours k0
    queries = [q_history, q_current]
    attn = [attn_row(q_history, keys), attn_row(q_current, keys)]
    qpos = [len(keys) - 2, len(keys) - 1]
    budget_ratio = 2.0 / len(keys)

    def evaluate(**kwargs):
        return R.evaluate_head(
            keys, values, queries, kwargs.pop("attn", attn), qpos,
            budget_ratio=budget_ratio,
            targets=[0.0, 1.0],
            prompt_id=kwargs.pop("prompt_id", "synthetic"),
            layer=0, head=0,
            **kwargs,
        )

    records = evaluate()

    for t in qpos:
        bias = get(records, "merge_bias", t)[0]
        nobias = get(records, "merge_nobias", t)[0]
        assert bias["tv"] < 1e-9, bias
        assert nobias["tv"] > 0.01, nobias
        assert bias["out"] < nobias["out"] + 1e-9, (bias, nobias)

    oracle = get(records, "evict_oracle", qpos[-1])[0]
    history = get(records, "evict_cumulative", qpos[-1])[0]
    assert oracle["tv"] >= 0.0 and history["tv"] >= 0.0

    # Regression (a): the self-attending token is always retained, including
    # when every prior score is zero and when only the current token fits.
    for visible in range(1, 15):
        for budget in range(1, visible + 2):
            for recent_window in (0, 1, 2, 3, 8, 20):
                scores = [float(i) for i in range(visible)]
                keep = R._select_with_recent(
                    scores, visible, budget, recent_window
                )
                assert len(keep) == min(budget, visible), (
                    visible, budget, recent_window, keep
                )
                assert visible - 1 in keep, (visible, budget, recent_window, keep)
                assert keep <= set(range(visible))
                zero_keep = R._select_with_recent(
                    [0.0] * visible, visible, budget, recent_window
                )
                assert visible - 1 in zero_keep

    # Regression (b): without saved cum/win rows, row 0 has no historical
    # eviction records and row 1 reads strictly prior attention, not attn[1].
    assert not get(records, "evict_cumulative", qpos[0])
    assert not get(records, "evict_window", qpos[0])
    assert get(records, "evict_oracle", qpos[0])

    oracle_probe = [0.0] * len(keys)
    oracle_probe[4] = 1.0
    modified_attn = [attn[0], oracle_probe]
    modified = evaluate(attn=modified_attn)
    for method in ("evict_cumulative", "evict_window",
                   "evict_window_merge_rem"):
        prior = get(records, method, qpos[-1])[0]
        changed = get(modified, method, qpos[-1])[0]
        assert prior["tv"] == changed["tv"], (method, prior, changed)
        assert prior["out"] == changed["out"], (method, prior, changed)
        assert not get(modified, method, qpos[0])

    # The hybrid never exceeds the shared budget.  At a budget inside the
    # recent window it must reproduce `evict_window` exactly.
    hybrid = get(records, "evict_window_merge_rem", qpos[-1])[0]
    window = get(records, "evict_window", qpos[-1])[0]
    assert hybrid["tv"] == window["tv"], (hybrid, window)
    assert hybrid["out"] == window["out"], (hybrid, window)
    for visible in range(1, 24):
        local_keys = [(float(i), 1.0) for i in range(visible)]
        local_values = [(1.0, float(i)) for i in range(visible)]
        local_scores = [float(visible - i) for i in range(visible)]
        for budget in range(1, visible + 2):
            for recent_window in (0, 1, 2, 3, 8, 20):
                total = min(max(1, budget), visible)
                keep_budget, merge_budget = R._hybrid_budget_split(
                    total, recent_window
                )
                assert keep_budget + merge_budget == total, (
                    total, recent_window, keep_budget, merge_budget
                )
                exact, cache, slots = R._hybrid_plan(
                    local_keys, local_values, local_scores, visible,
                    budget, recent_window, refine_steps=0,
                )
                assert slots <= total, (visible, budget, recent_window, slots)
                assert exact <= set(range(visible))
                assert visible - 1 in exact, (visible, budget, exact)
                if cache is not None:
                    assert slots == len(exact) + cache.slots
                    assert cache.slots <= merge_budget

    # Regression (c): explicit cum_attn/win_attn score every row, including
    # row 0, and are used instead of the current query row attn[row].
    cum_attn = [[0.0] * len(keys), attn[0]]
    win_attn = [[0.0] * len(keys), attn[0]]
    historical = evaluate(cum_attn=cum_attn, win_attn=win_attn)
    for t in qpos:
        assert get(historical, "evict_cumulative", t)
        assert get(historical, "evict_window", t)

    historical_mod = evaluate(
        attn=modified_attn, cum_attn=cum_attn, win_attn=win_attn
    )
    for method in ("evict_cumulative", "evict_window",
                   "evict_window_merge_rem"):
        for t in qpos:
            before = get(historical, method, t)[0]
            after = get(historical_mod, method, t)[0]
            assert before["tv"] == after["tv"], (method, t, before, after)
            assert before["out"] == after["out"], (method, t, before, after)
    assert get(historical, "evict_window_merge_rem", qpos[0])
    assert get(historical_mod, "evict_oracle", qpos[-1])[0]["tv"] != \
        get(historical, "evict_oracle", qpos[-1])[0]["tv"]

    # Certified fallback still behaves as before.
    exact = get(historical, "certified@0", qpos[-1])[0]
    # At radius zero the merged cache is already exact, so the answer may be
    # "merged" rather than "exact"; either way the realized error is zero.
    assert exact["fallback"] in (0, 1)
    assert exact["tv"] == 0.0 and exact["out"] == 0.0
    merged = get(historical, "certified@1", qpos[-1])[0]
    assert merged["fallback"] == 0
    assert merged["tv"] <= merged["tv_bound"] + 1e-9
    assert merged["out"] <= merged["out_bound"] + 1e-9

    # Regression (d): multi-prompt summaries use prompt-clustered bootstrap CIs
    # and report accurate counts.  A single prompt falls back to record level.
    records_multi = historical + [
        {**r, "prompt": "synthetic_b"} for r in historical
    ]
    summary = R.summarize(records_multi, targets=[0.0, 1.0], seed=0)
    assert summary["n_records"] == len(records_multi)
    assert summary["budgets"]
    budget_key = next(iter(summary["budgets"]))
    methods = summary["budgets"][budget_key]["methods"]
    for name in ("evict_oracle", "merge_bias", "merge_nobias", "certified@0"):
        assert name in methods, name
    for name, entry in methods.items():
        expected = [
            r for r in records_multi
            if r["method"] == name and
            f"{float(r['budget_ratio']):.3f}" == budget_key
        ]
        assert entry["n"] == len(expected), (name, entry["n"], len(expected))
        assert entry["tv"]["n"] == len(expected)
        assert entry["tv"]["n_prompts"] == 2, (name, entry["tv"])
        assert entry["tv"]["ci_level"] == "prompt", (name, entry["tv"])
        lo, hi = entry["tv"]["ci95"]
        assert lo <= entry["tv"]["mean"] <= hi, (name, entry["tv"])

    single = R.summarize(historical, targets=[0.0, 1.0], seed=0)
    single_budget = next(iter(single["budgets"]))
    single_methods = single["budgets"][single_budget]["methods"]
    for name, entry in single_methods.items():
        assert entry["tv"]["ci_level"] == "record", (name, entry["tv"])
        assert entry["tv"]["n_prompts"] == 1, (name, entry["tv"])

    # Regression (e): method roles distinguish online methods, oracle ceilings,
    # and the offline exact-value diagnostic.
    roles = summary["method_roles"]
    assert roles["merge_bias_exactval"] == "offline_diagnostic", roles
    assert roles["evict_oracle"] == "oracle_ceiling", roles
    assert roles["evict_cumulative"] == "online_eviction", roles
    assert roles["evict_window"] == "online_eviction", roles
    assert roles["evict_window_merge_rem"] == "online_hybrid", roles
    assert roles["merge_bias"] == "online_merge", roles
    assert roles["merge_nobias"] == "online_merge", roles
    for name, role in roles.items():
        if name.startswith("certified"):
            assert role == "certified_fallback", (name, role)

    # Regression (f): per-head/per-layer means match the per-record means, and
    # the run metadata keys are present.
    records_diverse = records_multi + [
        {**r, "prompt": "synthetic_c", "layer": 1, "head": 1}
        for r in historical
    ]
    diverse = R.summarize(records_diverse, targets=[0.0, 1.0], seed=0)
    assert "runtime_sec" in diverse and "peak_rss_mb" in diverse
    assert "git_commit" in diverse and diverse["seed"] == 0
    diverse_budget = next(iter(diverse["budgets"]))
    entry = diverse["budgets"][diverse_budget]
    assert entry["per_head"] and entry["per_layer"], entry
    for method, groups in entry["per_head"].items():
        assert groups, method
        for key, value in groups.items():
            layer, head = (int(x) for x in key.split(":"))
            expected = [
                r for r in records_diverse
                if r["method"] == method
                and f"{float(r['budget_ratio']):.3f}" == diverse_budget
                and int(r["layer"]) == layer and int(r["head"]) == head
            ]
            assert value["n"] == len(expected), (method, key, value, expected)
            assert math.isclose(
                value["tv"],
                sum(float(r["tv"]) for r in expected) / len(expected),
                rel_tol=0.0, abs_tol=1e-12,
            ), (method, key, value)
            assert math.isclose(
                value["out"],
                sum(float(r["out"]) for r in expected) / len(expected),
                rel_tol=0.0, abs_tol=1e-12,
            ), (method, key, value)
    for method, groups in entry["per_layer"].items():
        assert groups, method
        for key, value in groups.items():
            layer = int(key)
            expected = [
                r for r in records_diverse
                if r["method"] == method
                and f"{float(r['budget_ratio']):.3f}" == diverse_budget
                and int(r["layer"]) == layer
            ]
            assert value["n"] == len(expected), (method, key, value, expected)
            assert math.isclose(
                value["tv"],
                sum(float(r["tv"]) for r in expected) / len(expected),
                rel_tol=0.0, abs_tol=1e-12,
            ), (method, key, value)
            assert math.isclose(
                value["out"],
                sum(float(r["out"]) for r in expected) / len(expected),
                rel_tol=0.0, abs_tol=1e-12,
            ), (method, key, value)

    # Regression (g): `.npz` metadata loads whether numpy returns `bytes` or
    # `str`, and every head carries the metadata for scale resolution.
    import numpy as np

    meta_payload = {
        "prompt_id": "bytes_meta", "query_scale": 0.125,
        "queries_are_scaled": True,
    }
    with tempfile.TemporaryDirectory() as tmp:
        npz_path = pathlib.Path(tmp) / "bytes_meta.npz"
        np.savez_compressed(
            npz_path,
            keys=np.zeros((1, 1, 3, 2), dtype=np.float32),
            values=np.zeros((1, 1, 3, 2), dtype=np.float32),
            queries=np.zeros((1, 1, 2, 2), dtype=np.float32),
            attn=np.zeros((1, 1, 2, 3), dtype=np.float32),
            qpos=np.asarray([1, 2]),
            layer_indices=np.asarray([0]),
            head_indices=np.asarray([0]),
            meta=np.array(json.dumps(meta_payload).encode("utf-8")),
        )
        raw_meta = np.load(npz_path, allow_pickle=False)["meta"].item()
        assert isinstance(raw_meta, bytes), type(raw_meta)
        loaded_meta, loaded_heads = R.load_npz(npz_path)
    assert loaded_meta == meta_payload, loaded_meta
    assert len(loaded_heads) == 1, loaded_heads
    assert loaded_heads[0]["meta"] == meta_payload, loaded_heads[0]
    assert loaded_heads[0]["qpos"] == [1, 2], loaded_heads[0]

    # Regression (h): the query scale comes from overrides, then metadata,
    # then 1/sqrt(head_dim); soft-capped/windowed metadata is rejected and the
    # stored attention row is verified so a silent scaling bug cannot pass.
    dim = len(keys[0])
    default_geometry = R.attention_geometry({}, dim)
    assert math.isclose(
        default_geometry["query_scale"], 1.0 / math.sqrt(dim),
        rel_tol=0.0, abs_tol=1e-15,
    ), default_geometry
    assert default_geometry["scale_source"] == "1/sqrt(head_dim)"
    assert default_geometry["queries_are_scaled"] is False

    meta_geometry = R.attention_geometry(
        {"query_scale": 0.125, "queries_are_scaled": True}, dim
    )
    assert math.isclose(meta_geometry["query_scale"], 0.125), meta_geometry
    assert meta_geometry["scale_source"] == "meta.query_scale", meta_geometry
    assert meta_geometry["queries_are_scaled"] is True, meta_geometry

    overridden = R.attention_geometry(
        {"query_scale": 3.0}, dim, query_scale=0.5
    )
    assert math.isclose(overridden["query_scale"], 0.5), overridden
    assert overridden["scale_source"] == "override", overridden

    for unsupported in ({"attn_logit_softcapping": 30.0},
                        {"sliding_window": 4}):
        try:
            R.attention_geometry(unsupported, dim)
        except ValueError as exc:
            assert "unsupported" in str(exc), exc
        else:
            raise AssertionError(
                f"expected unsupported metadata {unsupported} to raise"
            )

    assert R.effective_query(q_history, default_geometry) == [
        x / math.sqrt(dim) for x in q_history
    ]
    assert R.effective_query(q_history, meta_geometry) == list(q_history)

    scale_meta = {"query_scale": 0.125}
    scaled_geometry = R.attention_geometry(scale_meta, dim)

    def scaled_rows(scale: float) -> list[list[float]]:
        return [
            softmax([dot(query, key) * scale for key in keys])
            for query in queries
        ]

    parity = R.verify_query_parity(
        keys, queries, scaled_rows(scaled_geometry["query_scale"]),
        qpos, scaled_geometry,
    )
    assert parity["max_abs_diff"] < 1e-12, parity
    assert parity["query_scale"] == 0.125, parity
    try:
        R.verify_query_parity(keys, queries, attn, qpos, scaled_geometry)
    except ValueError as exc:
        assert "disagrees" in str(exc), exc
    else:
        raise AssertionError("expected a query-scale mismatch to raise")

    try:
        R.evaluate_head(
            keys, values, queries, attn, qpos,
            budget_ratio=budget_ratio, targets=[], meta=scale_meta,
            verify_parity=True,
        )
    except ValueError as exc:
        assert "disagrees" in str(exc), exc
    else:
        raise AssertionError("expected evaluate_head parity to raise")

    scaled_records = R.evaluate_head(
        keys, values, queries, scaled_rows(0.125), qpos,
        budget_ratio=budget_ratio, targets=[], meta=scale_meta,
        prompt_id="scaled", verify_parity=True,
    )
    assert get(scaled_records, "merge_bias", qpos[-1])[0]["tv"] < 1e-9

    # Regression (i): only `certified@*` methods are certified.  Uncertified
    # methods must not look like "0 violations" in the JSON summary, while the
    # per-record (CSV) bounds stay numeric.
    for name in ("evict_cumulative", "evict_window", "evict_oracle",
                 "evict_window_merge_rem", "merge_nobias", "merge_bias",
                 "merge_bias_exactval"):
        entry = methods[name]
        assert entry["certified"] is False, (name, entry)
        assert entry["tv_bound"] is None, (name, entry)
        assert entry["out_bound"] is None, (name, entry)
        assert entry["violations"] is None, (name, entry)
    for name in ("certified@0", "certified@1"):
        entry = methods[name]
        assert entry["certified"] is True, (name, entry)
        assert isinstance(entry["violations"], int), (name, entry)
        assert entry["tv_bound"]["mean"] is not None, (name, entry)
        assert entry["out_bound"]["mean"] is not None, (name, entry)
    for record in historical:
        assert isinstance(record["tv_bound"], float), record
        assert isinstance(record["out_bound"], float), record
        assert isinstance(record["violation"], int), record

    # Regression (j): the merged cache is certified once per query, not once
    # per merge variant (`targets=[]` leaves only the merge certificate).
    class _CountingCache:
        def __init__(self, inner):
            self._inner = inner
            self.certificate_calls = 0

        def certificate(self, query):
            self.certificate_calls += 1
            return self._inner.certificate(query)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    counters = []

    def counting_compress(local_keys, local_values, budget, refine_steps):
        counter = _CountingCache(
            CK.compress(local_keys, local_values, budget,
                        refine_steps=refine_steps)
        )
        counters.append(counter)
        return counter

    R.evaluate_head(
        keys, values, queries, attn, qpos,
        budget_ratio=budget_ratio, targets=[], prompt_id="counting",
        layer=0, head=0, compress_fn=counting_compress,
    )
    assert counters, counters
    calls = [counter.certificate_calls for counter in counters]
    assert max(calls) == 1, calls
    assert sum(calls) == len(qpos), calls

    print(f"replay metrics: {len(records)} records, "
          f"{len(methods)} methods, directional and regression checks OK")


if __name__ == "__main__":
    main()
