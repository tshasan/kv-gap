#!/usr/bin/env python3
"""CPU-only checks for the RoPE/GQA collector and long-context prompts.

Everything here is NumPy + the Python standard library.  The real collector is
imported without torch/transformers because its heavy imports are lazy; the
attention-history accumulator is exercised with NumPy arrays through the same
callback interface used by the torch path.
"""

from __future__ import annotations

import pathlib
import random
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import collect_attention as C  # noqa: E402
import rope_collector as R  # noqa: E402


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(x)
    return exp / exp.sum(axis=-1, keepdims=True)


def test_rope_rotation_and_band_identities() -> None:
    rng = np.random.default_rng(0)
    head_dim = 16
    half = head_dim // 2
    seq_len = 7
    x = rng.normal(size=(seq_len, head_dim))
    theta = rng.uniform(-3.0, 3.0, size=(seq_len, half))
    cos = np.concatenate((np.cos(theta), np.cos(theta)), axis=-1)
    sin = np.concatenate((np.sin(theta), np.sin(theta)), axis=-1)
    rotated = R.apply_rope_np(x, cos, sin)

    # Rotation preserves each pair norm, hence the whole vector norm and every
    # half-split band norm.
    np.testing.assert_allclose(
        np.linalg.norm(rotated, axis=-1), np.linalg.norm(x, axis=-1),
        rtol=1e-12, atol=1e-12,
    )
    np.testing.assert_allclose(
        R.band_vector_norms(rotated), R.band_vector_norms(x),
        rtol=1e-12, atol=1e-12,
    )

    # Explicit half-split pair rotation:
    # y_b = x_b cos - x_{b+h} sin, y_{b+h} = x_{b+h} cos + x_b sin.
    for b, (i, j) in enumerate(R.band_pairs(head_dim)):
        np.testing.assert_allclose(
            rotated[:, i], x[:, i] * cos[:, i] - x[:, j] * sin[:, i],
            rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            rotated[:, j], x[:, j] * cos[:, i] + x[:, i] * sin[:, i],
            rtol=1e-12, atol=1e-12,
        )
        assert i == b and j == b + half

    q = rng.normal(size=(5, head_dim))
    q_bands = R.band_vector_norms(q)
    np.testing.assert_allclose(
        (q_bands * q_bands).sum(axis=-1),
        (q * q).sum(axis=-1),
        rtol=1e-12, atol=1e-12,
    )


def test_band_radius_cauchy_schwarz() -> None:
    rng = np.random.default_rng(1)
    head_dim = 8
    half = head_dim // 2
    block_size = 16
    n_blocks = 3
    seq_len = block_size * n_blocks
    q = rng.normal(size=(head_dim,))
    k = rng.normal(size=(seq_len, head_dim))

    radii = R.block_key_radii(k, block_size=block_size)[0]  # [blocks, bands]
    q_norms = R.band_vector_norms(q)
    q_full_norm = np.linalg.norm(q)
    np.testing.assert_allclose(
        (q_norms * q_norms).sum(), q_full_norm * q_full_norm,
        rtol=1e-12, atol=1e-12,
    )

    bands = np.stack((k[:, :half], k[:, half:]), axis=-1)  # [seq, bands, 2]
    q_bands = np.stack((q[:half], q[half:]), axis=-1)
    np.testing.assert_allclose(
        np.linalg.norm(q_bands, axis=-1), q_norms,
        rtol=1e-12, atol=1e-12,
    )

    for block in range(n_blocks):
        sl = slice(block * block_size, (block + 1) * block_size)
        block_bands = bands[sl]
        centroid = block_bands.mean(axis=0)
        rho_b = np.linalg.norm(block_bands - centroid, axis=-1).max(axis=0)
        np.testing.assert_allclose(radii[block], rho_b, rtol=1e-12, atol=1e-12)
        centroid_full = np.concatenate((centroid[:, 0], centroid[:, 1]))
        rho = float(np.linalg.norm(rho_b))
        band_bound = float(np.dot(q_norms, rho_b))
        # Per-band Cauchy-Schwarz plus the block radius bound used by the
        # certificate: sum_b ||q_b|| rho_b <= ||q|| rho.
        assert band_bound <= q_full_norm * rho + 1e-12, (
            block, band_bound, q_full_norm * rho
        )
        for i in range(block_size):
            delta = k[sl.start + i] - centroid_full
            lhs = abs(float(np.dot(q, delta)))
            assert lhs <= band_bound + 1e-12, (block, i, lhs, band_bound)
            assert lhs <= q_full_norm * float(np.linalg.norm(delta)) + 1e-12


def test_block_key_radii_remainder() -> None:
    rng = np.random.default_rng(3)
    head_dim = 10
    half = head_dim // 2
    seq_len = 37
    block_size = 16
    n_heads = 2
    k = rng.normal(size=(n_heads, seq_len, head_dim))

    radii = R.block_key_radii(k, block_size=block_size)
    n_blocks = (seq_len + block_size - 1) // block_size
    assert n_blocks == 3
    assert seq_len - (n_blocks - 1) * block_size == 5  # non-multiple tail
    assert radii.shape == (n_heads, n_blocks, half)

    for head in range(n_heads):
        bands = np.stack((k[head, :, :half], k[head, :, half:]), axis=-1)
        for block in range(n_blocks):
            start = block * block_size
            stop = min(start + block_size, seq_len)
            block_bands = bands[start:stop]
            centroid = block_bands.mean(axis=0)
            expected = np.linalg.norm(block_bands - centroid, axis=-1).max(axis=0)
            np.testing.assert_allclose(
                radii[head, block], expected, rtol=1e-12, atol=1e-12
            )
        # A single head passed as [seq, head_dim] is promoted to one head.
        np.testing.assert_allclose(
            R.block_key_radii(k[head], block_size=block_size)[0],
            radii[head],
            rtol=1e-12,
            atol=1e-12,
        )


def test_band_stats_merge_and_finalize() -> None:
    rng = np.random.default_rng(4)
    head_dim = 8
    block_size = 16
    seq_len = 37
    n_heads = 2
    n_query = 5
    q1 = rng.normal(size=(n_heads, n_query, head_dim))
    k1 = rng.normal(size=(n_heads, seq_len, head_dim))
    q2 = rng.normal(size=(1, 3, head_dim))
    k2 = rng.normal(size=(1, seq_len, head_dim))
    scale = head_dim**-0.5

    stats1 = R.rope_band_stats(q1, k1, block_size=block_size)
    stats2 = R.rope_band_stats(q2, k2, block_size=block_size)
    n_blocks = (seq_len + block_size - 1) // block_size

    q_norms1 = R.band_vector_norms(q1)
    radii1 = R.block_key_radii(k1, block_size=block_size)
    np.testing.assert_allclose(
        stats1["q_norm_sum"], q_norms1.sum(axis=(0, 1)), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        stats1["q_norm_scaled_sum"],
        stats1["q_norm_sum"] * scale,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        stats1["key_radius_sum"],
        radii1.sum(axis=(0, 1)),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        stats1["key_radius_max"],
        radii1.max(axis=(0, 1)),
        rtol=1e-12,
        atol=1e-12,
    )
    assert stats1["head_dim"] == head_dim
    assert stats1["num_bands"] == head_dim // 2
    assert stats1["block_size"] == block_size
    assert np.isclose(stats1["scale"], scale)
    assert stats1["q_norm_count"] == n_heads * n_query
    assert stats1["key_block_count"] == n_heads * n_blocks

    # A custom query scale is carried through both the raw and scaled sums.
    scaled = R.rope_band_stats(q1, k1, block_size=block_size, scale=0.25)
    np.testing.assert_allclose(
        scaled["q_norm_scaled_sum"],
        stats1["q_norm_sum"] * 0.25,
        rtol=1e-12,
        atol=1e-12,
    )

    merged = R.merge_band_stats([stats1, None, stats2])
    assert merged is not None
    np.testing.assert_allclose(
        merged["q_norm_sum"],
        stats1["q_norm_sum"] + stats2["q_norm_sum"],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        merged["q_norm_scaled_sum"],
        stats1["q_norm_scaled_sum"] + stats2["q_norm_scaled_sum"],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        merged["key_radius_sum"],
        stats1["key_radius_sum"] + stats2["key_radius_sum"],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        merged["key_radius_max"],
        np.maximum(stats1["key_radius_max"], stats2["key_radius_max"]),
        rtol=1e-12,
        atol=1e-12,
    )
    assert merged["q_norm_count"] == n_heads * n_query + 3
    assert merged["key_block_count"] == (n_heads + 1) * n_blocks
    assert R.merge_band_stats([None, None]) is None
    assert R.finalize_band_stats(None) is None

    final = R.finalize_band_stats(merged)
    assert final is not None
    assert final["pairing"] == "half_split"
    assert final["head_scope"] == "selected_heads"
    assert final["selected_heads"] is True
    assert final["q_space"] == "post_rope_selected_heads_all_positions"
    assert final["key_space"] == "post_rope_selected_heads"
    assert final["head_dim"] == head_dim
    assert final["num_bands"] == head_dim // 2
    assert final["block_size"] == block_size
    assert np.isclose(final["query_scale"], scale)
    assert final["q_norm_count"] == merged["q_norm_count"]
    assert final["key_block_count"] == merged["key_block_count"]
    assert len(final["bands"]) == head_dim // 2
    for b, band in enumerate(final["bands"]):
        assert band["band"] == b
        assert np.isclose(
            band["q_norm_mean"], merged["q_norm_sum"][b] / merged["q_norm_count"]
        )
        assert np.isclose(
            band["q_norm_scaled_mean"],
            merged["q_norm_scaled_sum"][b] / merged["q_norm_count"],
        )
        assert np.isclose(
            band["key_radius_mean"],
            merged["key_radius_sum"][b] / merged["key_block_count"],
        )
        assert np.isclose(band["key_radius_max"], merged["key_radius_max"][b])


def test_gqa_head_mapping() -> None:
    for num_heads, num_kv in ((12, 2), (32, 8), (8, 8), (6, 1), (16, 4)):
        groups = R.gqa_num_groups(num_heads, num_kv)
        mapping = R.gqa_kv_head_map(num_heads, num_kv)
        assert len(mapping) == num_heads
        expanded = [
            kv_head
            for kv_head in range(num_kv)
            for _ in range(groups)
        ]
        for q_head in range(num_heads):
            expected = q_head // groups
            assert mapping[q_head] == expected
            assert R.gqa_kv_head_for_q_head(q_head, num_heads, num_kv) == expected
            assert expanded[q_head] == expected
        assert groups * num_kv == num_heads


def test_chunked_history_matches_full_matrix() -> None:
    rng = np.random.default_rng(2)
    n_heads, seq_len, head_dim = 2, 19, 4
    q = rng.normal(size=(n_heads, seq_len, head_dim))
    k = rng.normal(size=(n_heads, seq_len, head_dim))
    scale = head_dim**-0.5
    scores = np.einsum("hqd,hkd->hqk", q, k) * scale
    causal = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    full = softmax(np.where(causal[None, :, :], -np.inf, scores))

    qpos = [0, 3, seq_len - 5, seq_len - 1]
    obs_window = 4
    naive_cum = np.zeros((n_heads, len(qpos), seq_len))
    naive_win = np.zeros((n_heads, len(qpos), seq_len))
    for row, t in enumerate(qpos):
        if t > 0:
            naive_cum[:, row] = full[:, :t, :].sum(axis=1)
            if obs_window > 0:
                start = max(0, t - obs_window)
                naive_win[:, row] = full[:, start:t, :].mean(axis=1)

    def rows_fn(start: int, end: int) -> np.ndarray:
        return full[:, start:end, :]

    for chunk_size in (1, 2, 3, 5, 128):
        cum, win = R.accumulate_history(
            rows_fn,
            seq_len=seq_len,
            qpos=qpos,
            obs_window=obs_window,
            chunk_size=chunk_size,
            n_heads=n_heads,
            zeros=lambda shape: np.zeros(shape, dtype=np.float64),
            row_sum=lambda rows: rows.sum(axis=1),
        )
        np.testing.assert_allclose(cum, naive_cum, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(win, naive_win, rtol=1e-12, atol=1e-12)

    # obs_window == 0 gives a zero window but the same cumulative history.
    cum_zero, win_zero = R.accumulate_history(
        rows_fn,
        seq_len=seq_len,
        qpos=qpos,
        obs_window=0,
        chunk_size=4,
        n_heads=n_heads,
        zeros=lambda shape: np.zeros(shape, dtype=np.float64),
        row_sum=lambda rows: rows.sum(axis=1),
    )
    np.testing.assert_allclose(cum_zero, naive_cum, rtol=1e-12, atol=1e-12)
    assert np.all(win_zero == 0.0)


class FakeTokenizer:
    """Character-level tokenizer so long prompts can be checked without HF."""

    def __init__(self) -> None:
        self._index: dict[str, int] = {}
        self._chars: list[str] = []

    def __call__(self, text: str, add_special_tokens: bool = True,
                 return_tensors: str | None = None):
        ids = []
        for char in text:
            if char not in self._index:
                self._index[char] = len(self._chars)
                self._chars.append(char)
            ids.append(self._index[char])
        return {"input_ids": ids}

    def decode(self, ids) -> str:
        return "".join(self._chars[int(i)] for i in ids)


def test_filler_scaling_and_long_prompts() -> None:
    sentences = C._filler_sentences(random.Random(0), 1200)
    assert len(sentences) == 1200
    assert len(set(sentences)) == 1200
    assert all(sentence.endswith(" ") and sentence.strip() for sentence in sentences)

    tokenizer = FakeTokenizer()
    for max_tokens in (256, 2048, 4096, 8192):
        prompt = C.make_passkey_prompt(
            tokenizer, max_tokens, random.Random(7), "31415"
        )
        ids = tokenizer(prompt)["input_ids"]
        decoded = tokenizer.decode(ids)
        assert len(ids) <= max_tokens, (max_tokens, len(ids))
        assert "31415" in decoded
        assert decoded.endswith(
            "Question: What is the secret passkey?\nAnswer:"
        )
        if max_tokens >= 2048:
            # The packer should not leave large holes in a long context.
            assert len(ids) >= max_tokens - 128, (max_tokens, len(ids))


def main() -> None:
    test_rope_rotation_and_band_identities()
    test_band_radius_cauchy_schwarz()
    test_block_key_radii_remainder()
    test_band_stats_merge_and_finalize()
    test_gqa_head_mapping()
    test_chunked_history_matches_full_matrix()
    test_filler_scaling_and_long_prompts()
    print(
        "rope collector: rotation/band/block-remainder/band-stats/GQA/"
        "chunked-history/long-prompt checks OK"
    )


if __name__ == "__main__":
    main()
