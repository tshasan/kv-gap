#!/usr/bin/env python3
"""Directional checks for the replay metrics, using synthetic lists only."""

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import replay_metrics as R  # noqa: E402


def softmax(xs):
    z = sum(math.exp(x) for x in xs)
    return [math.exp(x) / z for x in xs]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def attn_row(q, keys):
    scale = 1.0 / math.sqrt(len(keys[0]))
    return softmax([dot(q, k) * scale for k in keys])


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

    records = R.evaluate_head(
        keys, values, queries, attn, qpos,
        budget_ratio=2.0 / len(keys),
        targets=[0.0, 1.0],
        prompt_id="synthetic", layer=0, head=0,
    )

    def get(method, t):
        return [r for r in records if r["method"] == method and r["qpos"] == t]

    for t in qpos:
        bias = get("merge_bias", t)[0]
        nobias = get("merge_nobias", t)[0]
        assert bias["tv"] < 1e-9, bias
        assert nobias["tv"] > 0.01, nobias
        assert bias["out"] < nobias["out"] + 1e-9, (bias, nobias)

    oracle = get("evict_oracle", qpos[-1])[0]
    history = get("evict_cumulative", qpos[-1])[0]
    assert oracle["tv"] <= history["tv"] + 1e-12, (oracle, history)

    exact = get("certified@0", qpos[-1])[0]
    # At radius zero the merged cache is already exact, so the answer may be
    # "merged" rather than "exact"; either way the realized error is zero.
    assert exact["fallback"] in (0, 1)
    assert exact["tv"] == 0.0 and exact["out"] == 0.0
    merged = get("certified@1", qpos[-1])[0]
    assert merged["fallback"] == 0
    assert merged["tv"] <= merged["tv_bound"] + 1e-9
    assert merged["out"] <= merged["out_bound"] + 1e-9

    summary = R.summarize(records, targets=[0.0, 1.0], seed=0)
    assert summary["n_records"] == len(records)
    assert summary["budgets"]
    budget_key = next(iter(summary["budgets"]))
    methods = summary["budgets"][budget_key]["methods"]
    for name in ("evict_oracle", "merge_bias", "merge_nobias", "certified@0"):
        assert name in methods, name
    print(f"replay metrics: {len(records)} records, "
          f"{len(methods)} methods, directional checks OK")


if __name__ == "__main__":
    main()
