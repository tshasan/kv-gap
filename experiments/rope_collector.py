#!/usr/bin/env python3
"""Hook-based RoPE/GQA attention collector for HuggingFace causal LMs.

The collector never asks the model for an ``L x L`` attention matrix.  It runs
the model with the fast SDPA attention backend, hooks each selected decoder
layer's ``self_attn`` module to capture its post-layernorm hidden states and
the model's position embeddings, then replays only the projections and RoPE on
those tensors.  Attention rows are materialized only for the ``n_query`` saved
query positions, in fp32.

Supported layouts are the standard HuggingFace RoPE models with
``model.model.layers[i].self_attn`` and ``q_proj``/``k_proj``/``v_proj``:
Qwen2, Qwen3, Llama, Mistral, Gemma2, and Gemma3 (plus compatible checkpoints).
Gemma2's logit soft-capping forces the eager backend, because SDPA does not
implement soft-capping.

The saved arrays follow ``collect_attention.py``'s schema:

    keys       [n_layers, n_heads, seq, head_dim]   (post-RoPE, GQA-expanded)
    values     [n_layers, n_heads, seq, head_dim]
    queries    [n_layers, n_heads, n_query, head_dim]   (unscaled, post-RoPE)
    attn       [n_layers, n_heads, n_query, seq]         (exact causal rows)
    cum_attn   [n_layers, n_heads, n_query, seq]         (strictly prior sums)
    win_attn   [n_layers, n_heads, n_query, seq]         (strictly prior means)
    qpos       [n_query]

``queries`` stay unscaled so ``replay_metrics.py`` can apply its usual
``1/sqrt(head_dim)`` scaling.  Attention is computed internally with scaled
queries, i.e. ``softmax((q * head_dim**-0.5) @ k.T) == attn``.  With
``skip_history=True`` (the ``--skip-history`` CLI flag) the two history arrays
are omitted entirely.  That flag is required to avoid the ``O(L**2)`` history
FLOPs on long contexts: ``cum_attn``/``win_attn`` replay rows for every
strictly prior position, whereas the sampled attention rows cost only
``O(n_query * L)`` per layer/head.

The module also provides pure NumPy helpers for the RoPE band statistics and
the chunked history accumulator, so the CPU-only check suite can exercise the
same code without importing torch or downloading weights.
"""

from __future__ import annotations

import importlib
import json
import math
import pathlib
import platform
import resource
import subprocess
from typing import Any, Callable, Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Pure NumPy helpers (safe to import without torch/transformers)


def band_pairs(head_dim: int) -> list[tuple[int, int]]:
    """Half-split RoPE dimension pairs ``(b, b + head_dim // 2)``."""
    if head_dim <= 0 or head_dim % 2:
        raise ValueError(f"head_dim must be a positive even number, got {head_dim}")
    half = head_dim // 2
    return [(b, b + half) for b in range(half)]


def band_vector_norms(x: np.ndarray, head_dim: int | None = None) -> np.ndarray:
    """Norm of each half-split 2-D RoPE band vector.

    ``x`` has shape ``[..., head_dim]``; the result has shape
    ``[..., head_dim // 2]``.  For a vector ``q``,
    ``sum_b ||q_b||**2 == ||q||**2``.
    """
    arr = np.asarray(x)
    if head_dim is None:
        head_dim = int(arr.shape[-1])
    if head_dim % 2 or arr.shape[-1] < head_dim:
        raise ValueError((arr.shape, head_dim))
    half = head_dim // 2
    first = arr[..., :half]
    second = arr[..., half:head_dim]
    return np.sqrt(first * first + second * second)


def rotate_half_np(x: np.ndarray) -> np.ndarray:
    """NumPy reference for the usual half-split ``rotate_half``."""
    if x.shape[-1] % 2:
        raise ValueError(x.shape)
    half = x.shape[-1] // 2
    return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def apply_rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply half-split RoPE exactly as HuggingFace's ``apply_rotary_pos_emb``."""
    return x * cos + rotate_half_np(x) * sin


def block_key_radii(k: np.ndarray, block_size: int = 16) -> np.ndarray:
    """Per-band key radius inside each contiguous key block.

    ``k`` has shape ``[n_heads, seq, head_dim]`` (a single head is promoted).
    Keys are grouped into blocks of ``block_size`` tokens.  For every block and
    every RoPE band we take the centroid of the 2-D band vectors and the maximum
    Euclidean distance to that centroid.  The result is
    ``[n_heads, n_blocks, head_dim // 2]``.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    arr = np.asarray(k, dtype=np.float64)
    promoted = arr.ndim == 2
    if promoted:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"expected [heads, seq, head_dim], got {arr.shape}")
    n_heads, seq_len, head_dim = arr.shape
    if head_dim % 2:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    half = head_dim // 2
    radii: list[np.ndarray] = []
    if seq_len == 0:
        return np.zeros((n_heads, 0, half), dtype=np.float64)
    for h in range(n_heads):
        # [seq, bands, 2]
        bands = np.stack(
            (arr[h, :, :half], arr[h, :, half:]), axis=-1
        )
        head_parts: list[np.ndarray] = []
        n_full = seq_len // block_size
        if n_full:
            blocks = bands[: n_full * block_size].reshape(
                n_full, block_size, half, 2
            )
            centroids = blocks.mean(axis=1)
            dist = np.linalg.norm(blocks - centroids[:, None, :, :], axis=-1)
            head_parts.append(dist.max(axis=1))
        remainder = seq_len - n_full * block_size
        if remainder:
            last = bands[n_full * block_size :]
            centroid = last.mean(axis=0)
            dist = np.linalg.norm(last - centroid, axis=-1)
            head_parts.append(dist.max(axis=0)[None, :])
        radii.append(np.concatenate(head_parts, axis=0))
    return np.stack(radii, axis=0)


def rope_band_stats(
    q: np.ndarray,
    k: np.ndarray,
    block_size: int = 16,
    scale: float | None = None,
) -> dict[str, Any]:
    """Accumulate per-RoPE-band query norms and block key radii.

    ``q`` is ``[n_heads, n_query, head_dim]``; ``k`` is
    ``[n_heads, seq, head_dim]``.  The returned dictionary holds sums and
    counts (not means), so stats from several layers/prompts can be merged
    exactly with :func:`merge_band_stats`.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    if q_arr.ndim == 2:
        q_arr = q_arr[None, ...]
    if k_arr.ndim == 2:
        k_arr = k_arr[None, ...]
    if q_arr.ndim != 3 or k_arr.ndim != 3:
        raise ValueError((q_arr.shape, k_arr.shape))
    if q_arr.shape[0] != k_arr.shape[0]:
        raise ValueError("q and k must have the same selected head count")
    head_dim = int(q_arr.shape[-1])
    if k_arr.shape[-1] != head_dim:
        raise ValueError("q and k head_dim differ")
    if scale is None:
        scale = head_dim**-0.5
    q_norms = band_vector_norms(q_arr, head_dim)
    radii = block_key_radii(k_arr, block_size=block_size)
    q_sum = q_norms.sum(axis=(0, 1))
    if radii.size:
        radius_sum = radii.sum(axis=(0, 1))
        radius_max = radii.max(axis=(0, 1))
    else:
        radius_sum = np.zeros(head_dim // 2, dtype=np.float64)
        radius_max = np.zeros(head_dim // 2, dtype=np.float64)
    return {
        "head_dim": head_dim,
        "num_bands": head_dim // 2,
        "block_size": int(block_size),
        "scale": float(scale),
        "q_norm_sum": q_sum,
        "q_norm_scaled_sum": q_sum * float(scale),
        "q_norm_count": int(q_arr.shape[0] * q_arr.shape[1]),
        "key_radius_sum": radius_sum,
        "key_radius_max": radius_max,
        "key_block_count": int(radii.shape[0] * radii.shape[1]),
    }


def merge_band_stats(items: Iterable[dict[str, Any] | None]) -> dict[str, Any] | None:
    """Merge per-layer/per-prompt band accumulators."""
    merged: dict[str, Any] | None = None
    for item in items:
        if item is None:
            continue
        if merged is None:
            merged = {
                "head_dim": int(item["head_dim"]),
                "num_bands": int(item["num_bands"]),
                "block_size": int(item["block_size"]),
                "scale": float(item["scale"]),
                "q_norm_sum": np.array(item["q_norm_sum"], dtype=np.float64),
                "q_norm_scaled_sum": np.array(
                    item["q_norm_scaled_sum"], dtype=np.float64
                ),
                "q_norm_count": int(item["q_norm_count"]),
                "key_radius_sum": np.array(
                    item["key_radius_sum"], dtype=np.float64
                ),
                "key_radius_max": np.array(
                    item["key_radius_max"], dtype=np.float64
                ),
                "key_block_count": int(item["key_block_count"]),
            }
            continue
        if (int(item["head_dim"]) != merged["head_dim"]
                or int(item["block_size"]) != merged["block_size"]):
            raise ValueError("cannot merge incompatible RoPE band stats")
        if not math.isclose(float(item["scale"]), merged["scale"], rel_tol=1e-9):
            raise ValueError("cannot merge band stats with different query scales")
        merged["q_norm_sum"] += np.asarray(item["q_norm_sum"], dtype=np.float64)
        merged["q_norm_scaled_sum"] += np.asarray(
            item["q_norm_scaled_sum"], dtype=np.float64
        )
        merged["q_norm_count"] += int(item["q_norm_count"])
        merged["key_radius_sum"] += np.asarray(
            item["key_radius_sum"], dtype=np.float64
        )
        merged["key_radius_max"] = np.maximum(
            merged["key_radius_max"],
            np.asarray(item["key_radius_max"], dtype=np.float64),
        )
        merged["key_block_count"] += int(item["key_block_count"])
    return merged


def finalize_band_stats(stats: dict[str, Any] | None) -> dict[str, Any] | None:
    """Turn accumulated band sums into the compact manifest summary."""
    if stats is None:
        return None
    n_q = max(1, int(stats["q_norm_count"]))
    n_blocks = max(1, int(stats["key_block_count"]))
    bands = []
    for b in range(int(stats["num_bands"])):
        bands.append({
            "band": b,
            "q_norm_mean": float(stats["q_norm_sum"][b]) / n_q,
            "q_norm_scaled_mean": float(stats["q_norm_scaled_sum"][b]) / n_q,
            "key_radius_mean": float(stats["key_radius_sum"][b]) / n_blocks,
            "key_radius_max": float(stats["key_radius_max"][b]),
        })
    return {
        "pairing": "half_split",
        "head_scope": "selected_heads",
        "selected_heads": True,
        "q_space": "post_rope_selected_heads_all_positions",
        "key_space": "post_rope_selected_heads",
        "head_dim": int(stats["head_dim"]),
        "num_bands": int(stats["num_bands"]),
        "block_size": int(stats["block_size"]),
        "query_scale": float(stats["scale"]),
        "q_norm_count": int(stats["q_norm_count"]),
        "key_block_count": int(stats["key_block_count"]),
        "bands": bands,
    }


def gqa_num_groups(num_attention_heads: int, num_key_value_heads: int) -> int:
    """Number of query heads sharing one KV head."""
    if num_key_value_heads <= 0:
        raise ValueError("num_key_value_heads must be positive")
    if num_attention_heads % num_key_value_heads:
        raise ValueError(
            f"{num_attention_heads} query heads are not divisible into "
            f"{num_key_value_heads} KV heads"
        )
    return num_attention_heads // num_key_value_heads


def gqa_kv_head_map(
    num_attention_heads: int, num_key_value_heads: int
) -> list[int]:
    """Mapping from query head index to KV head index."""
    groups = gqa_num_groups(num_attention_heads, num_key_value_heads)
    return [head // groups for head in range(num_attention_heads)]


def gqa_kv_head_for_q_head(
    q_head: int, num_attention_heads: int, num_key_value_heads: int
) -> int:
    """Single-query-head convenience wrapper around :func:`gqa_kv_head_map`."""
    if not 0 <= q_head < num_attention_heads:
        raise IndexError(q_head)
    return gqa_kv_head_map(num_attention_heads, num_key_value_heads)[q_head]


def accumulate_history(
    rows_fn: Callable[[int, int], Any],
    *,
    seq_len: int,
    qpos: Sequence[int],
    obs_window: int,
    chunk_size: int,
    n_heads: int,
    zeros: Callable[[tuple[int, int, int]], Any],
    row_sum: Callable[[Any], Any],
) -> tuple[Any, Any]:
    """Chunked strictly-prior cumulative/window attention.

    ``rows_fn(start, end)`` must return attention rows for source query
    positions ``start .. end-1`` with shape ``[n_heads, end-start, seq_len]``.
    The implementation works with both NumPy and torch arrays by taking
    ``zeros`` and ``row_sum`` callbacks; no ``L x L`` tensor is ever allocated
    when ``chunk_size`` is small.  Chunk boundaries never change the result.
    """
    if obs_window < 0:
        raise ValueError("obs_window must be non-negative")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    qpos_list = [int(t) for t in qpos]
    for t in qpos_list:
        if t < 0 or t >= seq_len:
            raise ValueError(f"query position {t} outside [0, {seq_len})")
    n_query = len(qpos_list)
    cum = zeros((n_heads, n_query, seq_len))
    win_sum = zeros((n_heads, n_query, seq_len))
    win_count = [0] * n_query
    max_t = max(qpos_list) if qpos_list else 0
    for start in range(0, max_t, chunk_size):
        end = min(start + chunk_size, max_t)
        if end <= start:
            continue
        rows = rows_fn(start, end)
        for row_index, t in enumerate(qpos_list):
            if t <= start:
                continue
            hi = min(end, t)
            if hi <= start:
                continue
            cum[:, row_index, :] += row_sum(rows[:, : hi - start, :])
            if obs_window > 0:
                lo = max(start, t - obs_window)
                if hi > lo:
                    win_sum[:, row_index, :] += row_sum(
                        rows[:, lo - start : hi - start, :]
                    )
                    win_count[row_index] += hi - lo
    if obs_window > 0:
        for row_index, count in enumerate(win_count):
            if count > 0:
                win_sum[:, row_index, :] /= count
    return cum, win_sum


# ---------------------------------------------------------------------------
# Model / torch helpers (torch is imported lazily)


def _torch():
    import torch

    return torch


def detect_arch(model: Any) -> str | None:
    """Return ``"gpt2"``, ``"rope"``, or ``None`` for an unsupported layout."""
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return "gpt2"
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        if len(model.model.layers) and hasattr(model.model.layers[0], "self_attn"):
            return "rope"
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        if (len(model.language_model.layers)
                and hasattr(model.language_model.layers[0], "self_attn")):
            return "rope"
    return None


def resolve_layers(model: Any) -> tuple[Any, Any]:
    """Return ``(layers, core_model)`` for a RoPE causal LM."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers, model.model
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers, model.language_model
    raise ValueError(
        "unsupported model layout: expected model.model.layers or "
        "model.language_model.layers with self_attn modules"
    )


def rope_model_metadata(model: Any) -> dict[str, int]:
    """Head/GQA metadata for a RoPE causal LM."""
    config = model.config
    num_heads = int(config.num_attention_heads)
    num_kv = int(getattr(config, "num_key_value_heads", num_heads))
    head_dim = int(
        getattr(config, "head_dim", None)
        or config.hidden_size // config.num_attention_heads
    )
    return {
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv,
        "head_dim": head_dim,
        "kv_group_size": gqa_num_groups(num_heads, num_kv),
    }


def torch_dtype_name(dtype: Any) -> str:
    """Map a torch dtype (or its string) to ``bf16``/``fp16``/``fp32``."""
    name = str(dtype).replace("torch.", "")
    return {
        "bfloat16": "bf16",
        "float16": "fp16",
        "float32": "fp32",
    }.get(name, name)


def resolve_dtype(
    requested: str, device: str, arch: str
) -> tuple[str, Any]:
    """Resolve the CLI dtype to ``(name, torch dtype)``."""
    torch = _torch()
    name = requested
    if name == "auto":
        name = "bf16" if (arch == "rope" and device == "cuda") else "fp32"
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"unsupported dtype {name!r}")
    return name, mapping[name]


def suggest_attn_implementation(config: Any) -> str:
    """Use SDPA unless the architecture requires eager logit soft-capping."""
    if getattr(config, "attn_logit_softcapping", None) is not None:
        return "eager"
    return "sdpa"


def _rotary_apply_fn(attn_module: Any) -> Callable[..., Any]:
    """Get the exact ``apply_rotary_pos_emb`` used by this model family."""
    module = importlib.import_module(type(attn_module).__module__)
    fn = getattr(module, "apply_rotary_pos_emb", None)
    if fn is not None:
        return fn
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    return apply_rotary_pos_emb


def _attention_geometry(attn_module: Any) -> tuple[int, float, float | None, int | None]:
    config = attn_module.config
    head_dim = int(
        getattr(attn_module, "head_dim", None)
        or getattr(config, "head_dim", None)
        or config.hidden_size // config.num_attention_heads
    )
    scale = float(getattr(attn_module, "scaling", head_dim**-0.5))
    softcap = getattr(attn_module, "attn_logit_softcapping", None)
    sliding = getattr(attn_module, "sliding_window", None)
    return (
        head_dim,
        scale,
        None if softcap is None else float(softcap),
        None if sliding is None else int(sliding),
    )


def attention_config_metadata(
    model: Any, layer_indices: Sequence[int]
) -> dict[str, Any]:
    """Per-layer attention settings that change the saved rows.

    The lists are aligned with ``layer_indices`` so a Gemma2/3 soft-capped or
    sliding-window layer can never be silently replayed as ordinary causal
    attention.  ``is_causal`` documents the mask used by this collector.
    """
    layers, _ = resolve_layers(model)
    softcaps: list[float | None] = []
    windows: list[int | None] = []
    for index in layer_indices:
        _, _, softcap, sliding = _attention_geometry(layers[index].self_attn)
        softcaps.append(softcap)
        windows.append(sliding)
    return {
        "attn_logit_softcapping": softcaps,
        "sliding_window": windows,
        "is_causal": True,
    }


def capture_layer_inputs(
    model: Any,
    layer_indices: Sequence[int],
    input_ids: Any,
    attention_mask: Any | None = None,
    *,
    output_attentions: bool = False,
    return_outputs: bool = False,
) -> Any:
    """Run one model forward and capture ``(hidden_states, position_embeddings)``.

    The hook is a forward pre-hook on each selected ``self_attn`` module, so no
    attention matrix is requested from the model.  If a model does not pass
    ``position_embeddings`` into ``self_attn`` (older Transformers releases),
    the embeddings are recomputed from the core model's ``rotary_emb``.
    """
    torch = _torch()
    layers, core = resolve_layers(model)
    captured: dict[int, tuple[Any, tuple[Any, Any]]] = {}

    def make_hook(layer_index: int):
        def hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = kwargs.get("hidden_states")
            if hidden is None and args:
                hidden = args[0]
            position_embeddings = kwargs.get("position_embeddings")
            if position_embeddings is None:
                for value in args[1:]:
                    if (isinstance(value, (tuple, list)) and len(value) == 2
                            and all(torch.is_tensor(v) for v in value)):
                        position_embeddings = value
                        break
            if position_embeddings is None:
                position_ids = kwargs.get("position_ids")
                rotary = getattr(core, "rotary_emb", None)
                if rotary is not None and position_ids is not None:
                    position_embeddings = rotary(hidden, position_ids)
            if hidden is None or position_embeddings is None:
                raise RuntimeError(
                    "could not capture hidden_states/position_embeddings for "
                    f"layer {layer_index}"
                )
            captured[layer_index] = (
                hidden.detach(),
                (position_embeddings[0].detach(),
                 position_embeddings[1].detach()),
            )
        return hook

    handles = [
        layers[index].self_attn.register_forward_pre_hook(
            make_hook(index), with_kwargs=True
        )
        for index in layer_indices
    ]
    try:
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
                output_attentions=output_attentions,
            )
    finally:
        for handle in handles:
            handle.remove()
    missing = [index for index in layer_indices if index not in captured]
    if missing:
        raise RuntimeError(f"self_attn hooks did not fire for layers {missing}")
    if return_outputs:
        return captured, outputs
    return captured


def project_rope_qkv(
    attn_module: Any,
    hidden_states: Any,
    position_embeddings: tuple[Any, Any],
) -> tuple[Any, Any, Any]:
    """Replay ``q_proj``/``k_proj``/``v_proj``, QK-norm, and RoPE exactly."""
    config = attn_module.config
    batch, seq_len, _ = hidden_states.shape
    head_dim = int(
        getattr(attn_module, "head_dim", None)
        or getattr(config, "head_dim", None)
        or config.hidden_size // config.num_attention_heads
    )
    num_heads = int(config.num_attention_heads)
    num_kv = int(getattr(config, "num_key_value_heads", num_heads))

    query = attn_module.q_proj(hidden_states).view(
        batch, seq_len, num_heads, head_dim
    )
    key = attn_module.k_proj(hidden_states).view(
        batch, seq_len, num_kv, head_dim
    )
    value = attn_module.v_proj(hidden_states).view(
        batch, seq_len, num_kv, head_dim
    )
    q_norm = getattr(attn_module, "q_norm", None)
    k_norm = getattr(attn_module, "k_norm", None)
    if q_norm is not None:
        query = q_norm(query)
    if k_norm is not None:
        key = k_norm(key)

    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    cos, sin = position_embeddings
    query, key = _rotary_apply_fn(attn_module)(query, key, cos, sin)
    return query.detach(), key.detach(), value.detach()


def select_gqa_heads(
    query: Any,
    key: Any,
    value: Any,
    head_indices: Sequence[int],
    num_key_value_groups: int,
) -> tuple[Any, Any, Any]:
    """Expand KV heads with ``repeat_interleave`` and select query heads."""
    torch = _torch()
    if num_key_value_groups > 1:
        key = key.repeat_interleave(num_key_value_groups, dim=1)
        value = value.repeat_interleave(num_key_value_groups, dim=1)
    index = torch.as_tensor(list(head_indices), device=query.device, dtype=torch.long)
    return (
        query.index_select(1, index),
        key.index_select(1, index),
        value.index_select(1, index),
    )


def causal_attention_rows(
    query: Any,
    key: Any,
    qpos: Sequence[int] | Any,
    *,
    scale: float,
    softcap: float | None = None,
    sliding_window: int | None = None,
    chunk_size: int = 128,
    logit_dtype: Any | None = None,
) -> Any:
    """Exact causal attention rows for selected queries.

    ``query`` and ``key`` have shape ``[n_heads, seq, head_dim]`` after GQA
    expansion.  Only ``len(qpos)`` rows are materialized.  With
    ``logit_dtype is None`` the logits are computed in fp32 after scaling the
    queries; passing a model dtype instead reproduces the eager reference's
    matmul precision (used only by the parity checker).
    """
    torch = _torch()
    if query.ndim != 3 or key.ndim != 3:
        raise ValueError((query.shape, key.shape))
    if query.shape != key.shape:
        raise ValueError("query and key shapes differ after GQA expansion")
    n_heads, seq_len, _ = query.shape
    q_index = torch.as_tensor(qpos, device=query.device, dtype=torch.long).flatten()
    key_pos = torch.arange(seq_len, device=query.device)
    chunks: list[Any] = []
    step = max(1, int(chunk_size))
    for start in range(0, int(q_index.numel()), step):
        positions = q_index[start : start + step]
        if logit_dtype is None:
            q_work = query[:, positions].float() * float(scale)
            k_work = key.float()
            logits = torch.matmul(q_work, k_work.transpose(1, 2))
        else:
            q_work = query[:, positions].to(logit_dtype)
            k_work = key.to(logit_dtype)
            logits = torch.matmul(q_work, k_work.transpose(1, 2)) * float(scale)
        if softcap is not None:
            logits = torch.tanh(logits / float(softcap)) * float(softcap)
        mask = key_pos.unsqueeze(0) > positions.unsqueeze(1)
        if sliding_window is not None and sliding_window > 0:
            mask = mask | (
                key_pos.unsqueeze(0) <= positions.unsqueeze(1) - int(sliding_window)
            )
        logits = logits.masked_fill(mask.unsqueeze(0), float("-inf"))
        weights = torch.softmax(logits, dim=-1, dtype=torch.float32)
        if logit_dtype is not None:
            weights = weights.to(logit_dtype).float()
        chunks.append(weights)
    if not chunks:
        return torch.zeros(
            (n_heads, 0, seq_len), dtype=torch.float32, device=query.device
        )
    return torch.cat(chunks, dim=1)


def _fp64_attention_rows(
    query: Any,
    key: Any,
    qpos: Sequence[int] | Any,
    *,
    scale: float,
    softcap: float | None = None,
    sliding_window: int | None = None,
    chunk_size: int = 128,
) -> Any:
    """Reference causal rows computed entirely in float64.

    Used by :func:`verify_rope_parity` to score the saved fp32 rows against a
    high-precision replay of the exact hooked post-RoPE ``(q, k)`` tensors.
    """
    torch = _torch()
    n_heads, seq_len, _ = query.shape
    q_index = torch.as_tensor(
        qpos, device=query.device, dtype=torch.long
    ).flatten()
    key_pos = torch.arange(seq_len, device=query.device)
    chunks: list[Any] = []
    step = max(1, int(chunk_size))
    for start in range(0, int(q_index.numel()), step):
        positions = q_index[start : start + step]
        q_work = query[:, positions].to(torch.float64) * float(scale)
        k_work = key.to(torch.float64)
        logits = torch.matmul(q_work, k_work.transpose(1, 2))
        if softcap is not None:
            logits = torch.tanh(logits / float(softcap)) * float(softcap)
        mask = key_pos.unsqueeze(0) > positions.unsqueeze(1)
        if sliding_window is not None and sliding_window > 0:
            mask = mask | (
                key_pos.unsqueeze(0) <= positions.unsqueeze(1) - int(sliding_window)
            )
        logits = logits.masked_fill(mask.unsqueeze(0), float("-inf"))
        chunks.append(torch.softmax(logits, dim=-1))
    if not chunks:
        return torch.zeros(
            (n_heads, 0, seq_len), dtype=torch.float64, device=query.device
        )
    return torch.cat(chunks, dim=1)


def collect_rope_prompt(
    model: Any,
    input_ids: Any,
    attention_mask: Any | None,
    layer_indices: Sequence[int],
    head_indices: Sequence[int],
    n_query: int,
    obs_window: int,
    skip_history: bool,
    history_chunk: int = 128,
    band_block: int = 16,
) -> dict[str, Any]:
    """Collect one prompt's keys, values, queries, attention, and history."""
    torch = _torch()
    layers, _ = resolve_layers(model)
    seq_len = int(input_ids.shape[1])
    assert attention_mask is None or bool(attention_mask.all()), (
        "RoPE collector requires an all-ones attention_mask (no padding); "
        "remove padding tokens from the prompt instead of masking them"
    )
    n_query = max(1, min(int(n_query), seq_len))
    qpos = torch.arange(
        seq_len - n_query, seq_len, device=input_ids.device, dtype=torch.long
    )
    qpos_list = [int(t) for t in qpos.tolist()]
    captured = capture_layer_inputs(
        model, layer_indices, input_ids, attention_mask
    )

    keys_out: list[np.ndarray] = []
    values_out: list[np.ndarray] = []
    queries_out: list[np.ndarray] = []
    attn_out: list[np.ndarray] = []
    cum_out: list[np.ndarray] = []
    win_out: list[np.ndarray] = []
    band_items: list[dict[str, Any]] = []

    for layer_index in layer_indices:
        attn_module = layers[layer_index].self_attn
        # Drop the full-sequence hidden states immediately after replaying this
        # layer so long prompts do not accumulate one copy per selected layer.
        hidden_states, position_embeddings = captured.pop(layer_index)
        with torch.inference_mode():
            query, key, value = project_rope_qkv(
                attn_module, hidden_states, position_embeddings
            )
        groups = int(
            getattr(
                attn_module,
                "num_key_value_groups",
                gqa_num_groups(
                    int(attn_module.config.num_attention_heads),
                    int(getattr(
                        attn_module.config, "num_key_value_heads",
                        attn_module.config.num_attention_heads,
                    )),
                ),
            )
        )
        query, key, value = select_gqa_heads(
            query, key, value, head_indices, groups
        )
        query = query[0]
        key = key[0]
        value = value[0]
        head_dim, scale, softcap, sliding = _attention_geometry(attn_module)

        attn_rows = causal_attention_rows(
            query,
            key,
            qpos,
            scale=scale,
            softcap=softcap,
            sliding_window=sliding,
            chunk_size=history_chunk,
        )
        query_saved = query[:, qpos, :].float().cpu().numpy()
        key_saved = key.float().cpu().numpy()
        value_saved = value.float().cpu().numpy()
        keys_out.append(key_saved)
        values_out.append(value_saved)
        queries_out.append(query_saved)
        attn_out.append(attn_rows.float().cpu().numpy())

        if not skip_history:
            def rows_fn(
                start: int,
                end: int,
                _query=query,
                _key=key,
                _scale=scale,
                _softcap=softcap,
                _sliding=sliding,
            ):
                positions = torch.arange(
                    start, end, device=_query.device, dtype=torch.long
                )
                return causal_attention_rows(
                    _query,
                    _key,
                    positions,
                    scale=_scale,
                    softcap=_softcap,
                    sliding_window=_sliding,
                    chunk_size=history_chunk,
                )

            def zeros_fn(shape: tuple[int, int, int], _device=query.device):
                return torch.zeros(shape, dtype=torch.float32, device=_device)

            cum, win = accumulate_history(
                rows_fn,
                seq_len=seq_len,
                qpos=qpos_list,
                obs_window=obs_window,
                chunk_size=history_chunk,
                n_heads=len(head_indices),
                zeros=zeros_fn,
                row_sum=lambda rows: rows.sum(dim=1),
            )
            cum_out.append(cum.float().cpu().numpy())
            win_out.append(win.float().cpu().numpy())

        band_items.append(
            rope_band_stats(
                query.float().cpu().numpy(),
                key_saved,
                block_size=band_block,
                scale=scale,
            )
        )

    result: dict[str, Any] = {
        "keys": np.stack(keys_out, axis=0),
        "values": np.stack(values_out, axis=0),
        "queries": np.stack(queries_out, axis=0),
        "attn": np.stack(attn_out, axis=0),
        "qpos": qpos.cpu().numpy(),
        "band_stats": merge_band_stats(band_items),
    }
    if not skip_history:
        result["cum_attn"] = np.stack(cum_out, axis=0)
        result["win_attn"] = np.stack(win_out, axis=0)
    return result


def _parity_input_ids(tokenizer: Any, device: str, max_tokens: int = 64) -> Any:
    torch = _torch()
    base = "The quick brown fox jumps over the lazy dog. "
    repeats = max(4, max_tokens // 8 + 4)
    ids = tokenizer(base * repeats, add_special_tokens=False)["input_ids"]
    if not ids:
        raise RuntimeError("parity tokenizer returned no tokens")
    while len(ids) < max_tokens:
        ids = ids + ids
    ids = [int(token) for token in ids[:max_tokens]]
    return torch.tensor([ids], dtype=torch.long, device=device)


def verify_rope_parity(
    model: Any,
    tokenizer: Any,
    device: str,
    layer_indices: Sequence[int],
    head_indices: Sequence[int],
    *,
    max_tokens: int = 64,
    n_query: int = 8,
    return_details: bool = False,
) -> float | dict[str, Any]:
    """Check hooked attention against the model's eager ``output_attentions``.

    Three separate numbers are reported so a bf16 eager-reference mismatch is
    never confused with a structural bug:

    * ``structural_max_abs_diff`` compares the hooked q/k/RoPE/GQA replay,
      computed in the model's matmul dtype, against eager attention on *all*
      heads and *all* query positions.
    * ``saved_vs_fp64_max_abs_diff`` compares the fp32 attention rows that the
      collector actually saves against an fp64 replay of the exact same hooked
      post-RoPE ``(q, k)`` tensors.  This measures saved-data accuracy and must
      be ``<= 1e-4`` in fp32 (typically ``< 1e-5``).  In bf16 the layer-0
      Qwen2.5 attention sink can push logits above ``1e4``, so fp32 softmax
      versus an fp64 replay legitimately differs by a few ``1e-4``; the
      non-fp32 saved-row tolerance is therefore ``5e-4``.
    * ``saved_vs_eager_max_abs_diff`` compares those fp32 rows against the
      model-dtype eager rows for diagnostics only.  In bf16, eager attention
      rounds ``q @ k.T`` before softmax; Qwen2.5 rows with large logits can
      therefore shift probability mass substantially.  The fp32 ``q @ k.T``
      on the exact same post-RoPE tensors stays faithful to fp64, so a large
      value here is expected in bf16 and is not a structural failure.

    Structural tolerance is ``5e-3`` in bf16 and ``1e-4`` in fp32; saved rows
    must match the fp64 reference to ``1e-4`` in fp32 and ``5e-4`` in bf16.
    """
    torch = _torch()
    model_dtype = next(model.parameters()).dtype
    dtype_name = torch_dtype_name(model_dtype)
    structural_tolerance = 1e-4 if model_dtype == torch.float32 else 5e-3
    saved_tolerance = 1e-4 if model_dtype == torch.float32 else 5e-4
    input_ids = _parity_input_ids(tokenizer, device, max_tokens=max_tokens)
    seq_len = int(input_ids.shape[1])
    n_query = max(1, min(int(n_query), seq_len))
    qpos = torch.arange(
        seq_len - n_query, seq_len, device=device, dtype=torch.long
    )
    all_positions = torch.arange(seq_len, device=device, dtype=torch.long)
    layers, _ = resolve_layers(model)
    old_impl = getattr(model.config, "_attn_implementation", None) or "eager"

    hooked_structural: list[Any] = []
    saved_fp32: list[Any] = []
    saved_fp64: list[Any] = []
    changed_impl = old_impl != "eager"
    if changed_impl:
        model.set_attn_implementation("eager")
        model.config._attn_implementation = "eager"
    try:
        # Capture hooks and eager attention in the *same* forward, so later
        # layers see exactly the eager hidden states.
        captured, outputs = capture_layer_inputs(
            model,
            layer_indices,
            input_ids,
            None,
            output_attentions=True,
            return_outputs=True,
        )
    finally:
        if changed_impl:
            model.set_attn_implementation(old_impl)
            model.config._attn_implementation = old_impl

    for layer_index in layer_indices:
        attn_module = layers[layer_index].self_attn
        hidden_states, position_embeddings = captured.pop(layer_index)
        with torch.inference_mode():
            query, key, _ = project_rope_qkv(
                attn_module, hidden_states, position_embeddings
            )
        groups = int(
            getattr(
                attn_module,
                "num_key_value_groups",
                gqa_num_groups(
                    int(attn_module.config.num_attention_heads),
                    int(getattr(
                        attn_module.config, "num_key_value_heads",
                        attn_module.config.num_attention_heads,
                    )),
                ),
            )
        )
        # Structural parity covers every query head and every query position;
        # the saved-row checks use only the selected heads/query positions.
        num_heads = int(query.shape[1])
        query_all, key_all, _ = select_gqa_heads(
            query, key, key, range(num_heads), groups
        )
        query_all = query_all[0]
        key_all = key_all[0]
        selected = torch.as_tensor(
            list(head_indices), device=device, dtype=torch.long
        )
        query_sel = query_all.index_select(0, selected)
        key_sel = key_all.index_select(0, selected)
        _, scale, softcap, sliding = _attention_geometry(attn_module)
        common = dict(
            scale=scale,
            softcap=softcap,
            sliding_window=sliding,
            chunk_size=128,
        )
        # Compute the structural reference for every query row: this keeps
        # the matmul shape identical to the eager reference, so fp32 results
        # are not perturbed by a different GEMM algorithm on an 8-row slice.
        hooked_structural.append(
            causal_attention_rows(
                query_all, key_all, all_positions,
                logit_dtype=model_dtype, **common,
            ).cpu()
        )
        saved_fp32.append(
            causal_attention_rows(query_sel, key_sel, qpos, **common).cpu()
        )
        saved_fp64.append(
            _fp64_attention_rows(query_sel, key_sel, qpos, **common).cpu()
        )

    structural_max = 0.0
    saved_vs_fp64_max = 0.0
    saved_vs_eager_max = 0.0
    per_layer: list[dict[str, float]] = []
    for offset, layer_index in enumerate(layer_indices):
        eager_all = outputs.attentions[layer_index][0].float().cpu()
        eager_rows = eager_all.index_select(
            0, torch.as_tensor(list(head_indices))
        )[:, qpos.cpu(), :]
        structural = float(
            (hooked_structural[offset] - eager_all).abs().max().item()
        )
        saved_vs_fp64 = float(
            (saved_fp32[offset].double() - saved_fp64[offset]).abs().max().item()
        )
        saved_vs_eager = float(
            (saved_fp32[offset] - eager_rows).abs().max().item()
        )
        structural_max = max(structural_max, structural)
        saved_vs_fp64_max = max(saved_vs_fp64_max, saved_vs_fp64)
        saved_vs_eager_max = max(saved_vs_eager_max, saved_vs_eager)
        per_layer.append({
            "layer": int(layer_index),
            "structural_max_abs_diff": structural,
            "saved_vs_fp64_max_abs_diff": saved_vs_fp64,
            "saved_vs_eager_max_abs_diff": saved_vs_eager,
        })

    passed = (
        structural_max <= structural_tolerance
        and saved_vs_fp64_max <= saved_tolerance
    )
    details = {
        "structural_max_abs_diff": structural_max,
        "saved_vs_fp64_max_abs_diff": saved_vs_fp64_max,
        "saved_vs_eager_max_abs_diff": saved_vs_eager_max,
        "structural_tolerance": structural_tolerance,
        "saved_vs_fp64_tolerance": saved_tolerance,
        # Manifest-style names, kept here too for direct callers.
        "parity_structural_max_abs_diff": structural_max,
        "parity_saved_vs_fp64_max_abs_diff": saved_vs_fp64_max,
        "parity_saved_vs_eager_bf16_max_abs_diff": saved_vs_eager_max,
        # Backwards-compatible aliases for older callers/tests.
        "max_abs_diff": structural_max,
        "tolerance": structural_tolerance,
        "passed": passed,
        "model_dtype": dtype_name,
        "n_tokens": seq_len,
        "n_query": n_query,
        "layer_indices": list(layer_indices),
        "head_indices": list(head_indices),
        "per_layer": per_layer,
    }
    if not passed:
        raise RuntimeError(
            "RoPE parity check failed: "
            f"structural={structural_max:.6g} (tol {structural_tolerance:g}), "
            f"saved_fp32_vs_fp64={saved_vs_fp64_max:.6g} "
            f"(tol {saved_tolerance:g}); saved_fp32_vs_eager_{dtype_name}="
            f"{saved_vs_eager_max:.6g} (diagnostic only)"
        )
    return details if return_details else structural_max


# ---------------------------------------------------------------------------
# Process metadata


def git_commit() -> str | None:
    """Best-effort current commit hash."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=pathlib.Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def peak_rss_mb() -> float:
    """Peak resident set size in MiB (Linux/macOS aware)."""
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        value /= 2**20
    else:
        value /= 1024.0
    return value


def peak_vram_mb() -> float:
    """Peak allocated CUDA memory in MiB, or 0 when CUDA is unused."""
    torch = _torch()
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (2**20))


def model_slug(name: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def write_json(path: pathlib.Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")
