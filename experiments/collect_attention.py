#!/usr/bin/env python3
"""Collect per-head queries, keys, values, and attention for a small model.

This is the measurement front end for the taugap replay.  The GPT-2 path uses
`c_attn` directly (GPT-2 has no RoPE), so its tensors are directly comparable to
the Lean model.  RoPE/GQA models (Qwen2, Qwen3, Llama, Mistral, Gemma2/3) use
`rope_collector.py`, which hooks each `self_attn` module and reconstructs only
the sampled query rows; it never asks the model for an `L x L` attention matrix.

The collector saves a compact `.npz` per prompt:

    keys        [n_layers, n_heads, seq, head_dim]
    values      [n_layers, n_heads, seq, head_dim]
    queries     [n_layers, n_heads, n_query, head_dim]   (last n_query positions)
    attn        [n_layers, n_heads, n_query, seq]        (those query rows)
    cum_attn    [n_layers, n_heads, n_query, seq]        (strictly prior sums)
    win_attn    [n_layers, n_heads, n_query, seq]        (strictly prior window means)
    qpos        [n_query]                               (absolute positions)

`cum_attn[:, :, r, :]` sums attention over queries `0 .. t-1` for the saved
position `t = qpos[r]`, and `win_attn[:, :, r, :]` averages over the strictly
prior observation window `[max(0, t - obs_window), t)`.  Both are zero at
`t == 0`; neither ever contains the self-attention row `attn[r]`.  Replay can
therefore score historical eviction without leaking the current query.

Use `replay_metrics.py` to turn these tensors into a JSON/CSV summary.

Example smoke run:

    .venv/bin/python experiments/collect_attention.py \
        --model gpt2 --num-prompts 3 --max-tokens 256 \
        --max-layers 2 --max-heads 4 --n-query 8 --obs-window 8

Raw tensors are written under `experiments/results/attention/` and are ignored
by git; the replay JSON is committed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import time

try:
    import numpy as np
except ImportError:  # the pure-Python prompt builder must stay importable
    np = None

try:
    import torch
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
    )
except ImportError:  # CPU-only check environments have neither torch nor HF
    torch = None
    AutoConfig = None
    AutoModelForCausalLM = None
    AutoTokenizer = None

import rope_collector


HEADER = "Read the following document carefully and remember the secret passkey.\n\n"
QUERY_SUFFIX = "\nQuestion: What is the secret passkey?\nAnswer:"

# Varied filler templates.  Filler is generated deterministically from `rng`,
# but the slots are wide enough that repeated sentences are rare: the context
# should not consist of exact duplicates.
FILLER_TEMPLATES = [
    "The {team} in {city} logged {number} {item}s on {date} for {project}. ",
    "On {date}, {city} reported {number} {item}s assigned to {project}. ",
    "Note {code}: {team} will review {project} in {city} on {date}. ",
    "{team} archived {number} {item} records for {project} on {date}. ",
    "An audit in {city} on {date} found {number} {item}s listed under {project}. ",
    "The {city} office scheduled a {action} for {project} on {date}. ",
    "{team} noted that {project} needs {number} {item}s before {date}. ",
    "During the {action} at {city}, {team} counted {number} {item}s for {project}. ",
    "Reference {code} records {number} {item}s shipped from {city} on {date}. ",
    "{team} compared {number} {item}s from {project} with the {city} ledger on {date}. ",
    "The {action} in {city} was filed under {project} on {date}. ",
    "A memo from {team} on {date} mentions {number} {item}s held in {city} for {project}. ",
    "Item {code} lists {project} activity in {city} on {date} with {number} {item}s. ",
    "The {project} review in {city} on {date} covered {number} {item}s and one {action}. ",
    "{team} moved {number} {item}s from {city} to the {project} site on {date}. ",
    "On {date}, the {city} warehouse returned {number} {item}s to {project}. ",
    "Note {code}: {team} approved a {action} in {city} for {project} on {date}. ",
    "The {city} log for {project} shows {number} {item}s checked by {team} on {date}. ",
    "{team} will repeat the {action} in {city} on {date} after {project} updates {number} {item}s. ",
    "A {action} summary for {project} was sent to {team} in {city} on {date}. ",
]

DATES = [
    "12 March 2019", "3 July 2021", "28 January 2020", "17 September 2022",
    "5 November 2018", "23 April 2023", "9 August 2017", "31 October 2021",
    "14 February 2019", "2 June 2020", "19 December 2022", "7 May 2018",
    "26 March 2024", "11 July 2016", "30 September 2023", "4 January 2021",
    "22 November 2019", "16 April 2015", "8 October 2020", "25 February 2024",
    "6 June 2017", "13 December 2018", "1 September 2021", "18 July 2013",
]
TEAMS = [
    "the north warehouse team", "the instrumentation group",
    "the evening shift crew", "the regional logistics team",
    "the calibration unit", "the archive staff",
    "the field operations team", "the procurement desk",
    "the safety committee", "the port coordination team",
    "the data maintenance group", "the eastern depot team",
    "the quality review panel", "the dispatch office",
    "the facilities crew", "the supplier liaison team",
]
CITIES = [
    "Aarhus", "Bristol", "Cork", "Dresden", "Eindhoven", "Freiburg",
    "Ghent", "Hamburg", "Innsbruck", "Jyvaskyla", "Krakow", "Leiden",
    "Malmo", "Nantes", "Ostrava", "Porto",
]
PROJECTS = [
    "Project Lantern", "Project Meridian", "Project Harbor", "Project Beacon",
    "Project Atlas", "Project Cedar", "Project Falcon", "Project Granite",
    "Project Horizon", "Project Iris", "Project Juniper", "Project Kilo",
    "Project Lumen", "Project Marble", "Project Nimbus", "Project Orchard",
]
ITEMS = [
    "crate", "pallet", "parcel", "container", "toolkit", "spare part",
    "sample", "folder", "label", "battery", "sensor", "manual", "filter",
    "valve",
]
ACTIONS = [
    "inventory check", "maintenance round", "delivery review", "safety briefing",
    "stock transfer", "quality inspection", "schedule adjustment",
    "record cleanup", "equipment test", "supplier call", "route planning",
    "training session", "audit follow-up", "capacity review",
]


def _token_count(tokenizer, text: str) -> int:
    """Tokenizer length without special tokens (GPT-2 adds none by default)."""
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _decoded_token_count(tokenizer, text: str) -> int:
    """Length with the same defaults the collector uses for encoding."""
    return len(tokenizer(text)["input_ids"])


def _filler_sentences(rng: random.Random, count: int) -> list[str]:
    """Generate deterministic, varied, distinct filler sentences.

    The slot space is large, but the fallback serial guarantees termination
    even for pathological ``count`` values (e.g. long-context prompts).
    """
    if count <= 0:
        return []
    sentences: list[str] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = count * 20 + 1000
    while len(sentences) < count and attempts < max_attempts:
        attempts += 1
        template = rng.choice(FILLER_TEMPLATES)
        sentence = template.format(
            team=rng.choice(TEAMS),
            city=rng.choice(CITIES),
            project=rng.choice(PROJECTS),
            item=rng.choice(ITEMS),
            action=rng.choice(ACTIONS),
            date=rng.choice(DATES),
            number=rng.randrange(2, 480),
            code=f"{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randrange(100, 999)}",
        )
        if sentence in seen:
            continue
        seen.add(sentence)
        sentences.append(sentence)
    serial = 0
    while len(sentences) < count:
        serial += 1
        sentence = (
            "The {city} log entry {serial} records {number} {item}s for "
            "{project} on {date}. "
        ).format(
            city=rng.choice(CITIES),
            serial=serial,
            number=rng.randrange(2, 480),
            item=rng.choice(ITEMS),
            project=rng.choice(PROJECTS),
            date=rng.choice(DATES),
        )
        if sentence in seen:
            continue
        seen.add(sentence)
        sentences.append(sentence)
    return sentences


def make_passkey_prompt(tokenizer, max_tokens: int, rng: random.Random,
                        passkey: str) -> str:
    """Build a token-budgeted passkey prompt with the secret near the middle.

    Filler is generated from ``rng`` and packed using per-sentence token counts
    instead of re-tokenizing the growing prefix after every sentence.  A
    calibration pass uses the exact tokenizer count to fill the remaining
    budget without repeatedly encoding the whole prompt.  This keeps 2k--8k
    token contexts fast and still guarantees a length of at most ``max_tokens``
    with the passkey sentence and query suffix intact.
    """
    passkey_sentence = f"The secret passkey is {passkey}. "
    fixed_tokens = _token_count(tokenizer, HEADER + passkey_sentence + QUERY_SUFFIX)
    filler_budget = max_tokens - fixed_tokens - 1  # one-token safety margin
    if filler_budget < 2:
        raise ValueError(
            f"max_tokens={max_tokens} is too small for the passkey prompt"
        )

    # Enough sentences for the worst case where a tokenizer makes very few
    # tokens per sentence.  Generating strings is cheap; tokenizing each one
    # only once is what keeps long prompts fast.
    pool = _filler_sentences(rng, max(512, max_tokens))
    sentence_counts = [_token_count(tokenizer, sentence) for sentence in pool]

    first_half: list[str] = []
    second_half: list[str] = []
    first_counts: list[int] = []
    second_counts: list[int] = []
    index = 0
    first_tokens = 0
    total_tokens = 0
    # Individual sentences tokenize slightly longer than their concatenation
    # (BPE merges across boundaries), so aim a little above the exact budget.
    approx_budget = int(filler_budget * 1.05) + 1
    half_budget = approx_budget // 2
    while index < len(pool) and first_tokens < half_budget:
        first_half.append(pool[index])
        first_counts.append(sentence_counts[index])
        first_tokens += sentence_counts[index]
        total_tokens += sentence_counts[index]
        index += 1
    while index < len(pool) and total_tokens < approx_budget:
        second_half.append(pool[index])
        second_counts.append(sentence_counts[index])
        total_tokens += sentence_counts[index]
        index += 1

    def build(first: list[str], second: list[str]) -> str:
        return HEADER + "".join(first) + passkey_sentence + "".join(second) + QUERY_SUFFIX

    prompt = build(first_half, second_half)
    while _decoded_token_count(tokenizer, prompt) > max_tokens and second_half:
        second_half.pop()
        total_tokens -= second_counts.pop()
        prompt = build(first_half, second_half)
    while _decoded_token_count(tokenizer, prompt) > max_tokens and first_half:
        first_half.pop()
        total_tokens -= first_counts.pop()
        prompt = build(first_half, second_half)

    # Calibrate per-sentence counts against the exact joined-prompt count, then
    # fill the remaining budget without re-encoding a candidate for every
    # leftover sentence.  A bounded second pass handles tokenizer-specific
    # merge rates without risking an unbounded loop.
    remaining = [
        (pool[j], sentence_counts[j]) for j in range(index, len(pool))
    ]
    for _ in range(3):
        exact_count = _decoded_token_count(tokenizer, prompt)
        if not remaining or exact_count >= max_tokens - 1:
            break
        ratio = exact_count / max(1, total_tokens)
        appended = False
        kept: list[tuple[str, int]] = []
        for sentence, count in remaining:
            if exact_count + ratio * count <= max_tokens:
                second_half.append(sentence)
                second_counts.append(count)
                total_tokens += count
                exact_count += ratio * count
                appended = True
            else:
                kept.append((sentence, count))
        remaining = kept
        if not appended:
            break
        prompt = build(first_half, second_half)

    while _decoded_token_count(tokenizer, prompt) > max_tokens and second_half:
        second_half.pop()
        prompt = build(first_half, second_half)
    while _decoded_token_count(tokenizer, prompt) > max_tokens and first_half:
        first_half.pop()
        prompt = build(first_half, second_half)

    ids = tokenizer(prompt)["input_ids"]
    seq_len = len(ids)
    decoded = tokenizer.decode(ids)
    assert seq_len <= max_tokens, (seq_len, max_tokens)
    assert passkey in decoded, passkey
    assert decoded.endswith("Question: What is the secret passkey?\nAnswer:"), decoded[-120:]
    return prompt


def model_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def parse_selection(value: str | int | None, total: int, label: str) -> list[int]:
    """Parse a leading-count or an explicit comma-separated index list.

    ``--max-layers 2`` keeps the historical ``[0, 1]`` behavior, while
    ``--max-layers 0,9,18,27`` selects exactly those indices.  Explicit
    indices are range-checked instead of silently truncated.
    """
    if value is None:
        return list(range(total))
    if isinstance(value, int):
        return list(range(min(value, total)))
    text = str(value).strip()
    if not text:
        return list(range(total))
    if "," not in text:
        return list(range(min(int(text), total)))
    indices: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        index = int(part)
        if not 0 <= index < total:
            raise ValueError(
                f"{label} index {index} is outside [0, {total})"
            )
        if index in indices:
            raise ValueError(f"duplicate {label} index {index}")
        indices.append(index)
    if not indices:
        raise ValueError(f"no {label} indices in {value!r}")
    return indices


def gpt2_qkv(model: torch.nn.Module, input_ids: torch.Tensor,
             attention_mask: torch.Tensor) -> tuple[dict[int, tuple[torch.Tensor, ...]], object]:
    """Run a GPT-2 forward pass and capture per-layer q, k, v.

    `c_attn` returns `[batch, seq, 3 * hidden]`; split and reshape to
    `[batch, heads, seq, head_dim]`.  The cache uses the same layout, but we
    avoid depending on its version-specific Python API.
    """
    config = model.config
    n_head = int(config.n_head)
    n_embd = int(config.n_embd)
    head_dim = n_embd // n_head
    captured: dict[int, tuple[torch.Tensor, ...]] = {}

    def make_hook(layer_index: int):
        def hook(_module, _inputs, output: torch.Tensor) -> None:
            batch, seq, _ = output.shape
            qkv = output.view(batch, seq, 3, n_head, head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, batch, heads, seq, head_dim]
            captured[layer_index] = (
                qkv[0].detach(),
                qkv[1].detach(),
                qkv[2].detach(),
            )
        return hook

    handles = []
    for layer_index, block in enumerate(model.transformer.h):
        handles.append(block.attn.c_attn.register_forward_hook(make_hook(layer_index)))
    try:
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                use_cache=True,
                return_dict=True,
            )
    finally:
        for handle in handles:
            handle.remove()
    return captured, outputs


def _config_arch_hint(config) -> str | None:
    if config is None:
        return None
    model_type = str(getattr(config, "model_type", ""))
    if model_type == "gpt2":
        return "gpt2"
    if (hasattr(config, "num_attention_heads")
            and hasattr(config, "num_key_value_heads")):
        return "rope"
    if hasattr(config, "n_head") and hasattr(config, "n_embd"):
        return "gpt2"
    architectures = " ".join(getattr(config, "architectures", None) or [])
    if "GPT2" in architectures:
        return "gpt2"
    if "CausalLM" in architectures:
        return "rope"
    return None


def _load_config(model_name: str):
    if AutoConfig is None:
        return None
    try:
        return AutoConfig.from_pretrained(model_name)
    except Exception:
        return None


def _load_model(model_name: str, dtype, attn_implementation: str | None):
    kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, **kwargs
        )
    except TypeError:
        # Older Transformers releases call the same argument torch_dtype.
        return AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, **kwargs
        )


def collect(args: argparse.Namespace) -> None:
    if torch is None or AutoModelForCausalLM is None:
        raise SystemExit(
            "collect_attention.py needs torch and transformers; run it in .venv."
        )
    run_started = time.perf_counter()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if args.obs_window < 0:
        raise SystemExit("--obs-window must be non-negative")
    if args.history_chunk <= 0:
        raise SystemExit("--history-chunk must be positive")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rng = random.Random(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = _load_config(args.model)
    if args.arch == "auto":
        arch_hint = _config_arch_hint(config)
    else:
        arch_hint = args.arch
    dtype_name, dtype = rope_collector.resolve_dtype(
        args.dtype, device, arch_hint or "gpt2"
    )
    if arch_hint == "rope":
        attn_implementation = rope_collector.suggest_attn_implementation(config)
    elif arch_hint == "gpt2":
        attn_implementation = "eager"
    else:
        attn_implementation = None
    model = _load_model(args.model, dtype, attn_implementation)
    model.to(device)
    model.eval()

    arch = rope_collector.detect_arch(model)
    if arch is None:
        raise SystemExit(
            "unsupported model layout: expected GPT-2 model.transformer.h or "
            "a RoPE causal LM with model.model.layers[*].self_attn"
        )
    if args.arch != "auto" and arch != args.arch:
        raise SystemExit(
            f"--arch {args.arch} requested but the loaded model looks like {arch}"
        )
    if args.dtype == "auto" and arch == "rope" and device == "cuda":
        if dtype_name != "bf16":
            dtype_name, dtype = rope_collector.resolve_dtype(
                "auto", device, arch
            )
            model.to(dtype)
    elif args.dtype == "auto" and arch == "gpt2" and dtype_name != "fp32":
        dtype_name, dtype = rope_collector.resolve_dtype("auto", device, arch)
        model.to(dtype)
    if arch == "rope":
        if rope_collector.suggest_attn_implementation(model.config) == "eager":
            model.set_attn_implementation("eager")
        else:
            model.set_attn_implementation("sdpa")
    elif arch == "gpt2":
        model.set_attn_implementation("eager")

    out_dir = pathlib.Path(args.output_dir) / model_slug(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    if arch == "gpt2":
        n_layers_total = len(model.transformer.h)
        n_heads_total = int(model.config.n_head)
        model_meta = {
            "num_attention_heads": n_heads_total,
            "num_key_value_heads": n_heads_total,
            "head_dim": int(model.config.n_embd) // n_heads_total,
            "kv_group_size": 1,
        }
    else:
        model_meta = rope_collector.rope_model_metadata(model)
        n_layers_total = len(rope_collector.resolve_layers(model)[0])
        n_heads_total = int(model_meta["num_attention_heads"])
    layer_indices = parse_selection(args.max_layers, n_layers_total, "layer")
    head_indices = parse_selection(args.max_heads, n_heads_total, "head")
    if arch == "rope":
        model_meta.update(
            rope_collector.attention_config_metadata(model, layer_indices)
        )
        first_attn = rope_collector.resolve_layers(model)[0][
            layer_indices[0]
        ].self_attn
        query_scale = float(getattr(
            first_attn, "scaling", float(model_meta["head_dim"]) ** -0.5
        ))
    else:
        model_meta.update({
            "attn_logit_softcapping": [None] * len(layer_indices),
            "sliding_window": [None] * len(layer_indices),
            "is_causal": True,
        })
        query_scale = float(model_meta["head_dim"]) ** -0.5
    # Saved queries are always post-RoPE/projection but unscaled; replay applies
    # query_scale itself.  Keep this identical for GPT-2 and RoPE checkpoints.
    model_meta["query_scale"] = query_scale
    model_meta["queries_are_scaled"] = False
    kv_head_for_q_head = [
        int(h) // int(model_meta["kv_group_size"]) for h in head_indices
    ]
    git_commit = rope_collector.git_commit()

    manifest = {
        "model": args.model,
        "device": device,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "n_query": args.n_query,
        "obs_window": args.obs_window,
        "layer_indices": layer_indices,
        "head_indices": head_indices,
        "arch": arch,
        "dtype": dtype_name,
        "skip_history": bool(args.skip_history),
        "git_commit": git_commit,
        "prompts": [],
    }
    manifest.update(model_meta)
    manifest["kv_head_for_q_head"] = kv_head_for_q_head
    if arch == "rope":
        manifest["rope_bands"] = None

    if args.verify_parity:
        if arch == "rope":
            details = rope_collector.verify_rope_parity(
                model, tokenizer, device, layer_indices, head_indices,
                return_details=True,
            )
            manifest["parity_structural_max_abs_diff"] = details[
                "structural_max_abs_diff"
            ]
            manifest["parity_saved_vs_fp64_max_abs_diff"] = details[
                "saved_vs_fp64_max_abs_diff"
            ]
            manifest["parity_saved_vs_eager_bf16_max_abs_diff"] = details[
                "saved_vs_eager_max_abs_diff"
            ]
            manifest["parity_structural_tolerance"] = details[
                "structural_tolerance"
            ]
            manifest["parity_saved_vs_fp64_tolerance"] = details[
                "saved_vs_fp64_tolerance"
            ]
            manifest["parity_passed"] = details["passed"]
            manifest["parity_model_dtype"] = details["model_dtype"]
            print(
                "parity structural (all heads/positions, model dtype vs "
                "eager): {:.3g} (tol {:g})".format(
                    details["structural_max_abs_diff"],
                    details["structural_tolerance"],
                )
            )
            print(
                "parity saved fp32 rows vs fp64 reference: {:.3g} "
                "(tol {:g})".format(
                    details["saved_vs_fp64_max_abs_diff"],
                    details["saved_vs_fp64_tolerance"],
                )
            )
            print(
                "parity saved fp32 rows vs eager {} (diagnostic; bf16 eager "
                "rounds q@k.T before softmax): {:.3g}".format(
                    details["model_dtype"],
                    details["saved_vs_eager_max_abs_diff"],
                )
            )
        else:
            manifest["parity_structural_max_abs_diff"] = None
            manifest["parity_saved_vs_fp64_max_abs_diff"] = None
            manifest["parity_saved_vs_eager_bf16_max_abs_diff"] = None

    band_items = []
    for prompt_index in range(args.num_prompts):
        prompt_started = time.perf_counter()
        passkey = f"{rng.randrange(10**5):05d}"
        prompt = make_passkey_prompt(
            tokenizer, args.max_tokens, rng, passkey
        )
        # No truncation here: the builder already fits the query suffix, and a
        # silent cut would invalidate every replay record.
        encoded = tokenizer(prompt, return_tensors="pt").to(device)
        seq_len = int(encoded["input_ids"].shape[1])
        decoded = tokenizer.decode(encoded["input_ids"][0].tolist())
        assert seq_len <= args.max_tokens, (prompt_index, seq_len, args.max_tokens)
        assert passkey in decoded, (prompt_index, passkey)
        assert decoded.endswith("Question: What is the secret passkey?\nAnswer:"), \
            decoded[-120:]

        prompt_id = f"passkey_{prompt_index:03d}"
        path = out_dir / f"{prompt_id}.npz"
        meta_common = {
            "model": args.model,
            "prompt_id": prompt_id,
            "passkey": passkey,
            "seq_len": seq_len,
            "obs_window": args.obs_window,
            "layer_indices": layer_indices,
            "head_indices": head_indices,
            "arch": arch,
            "dtype": dtype_name,
            "git_commit": git_commit,
            "skip_history": bool(args.skip_history),
            **model_meta,
        }

        if arch == "gpt2":
            captured, outputs = gpt2_qkv(
                model, encoded["input_ids"], encoded["attention_mask"]
            )
            n_query = min(args.n_query, seq_len)
            qpos = torch.arange(seq_len - n_query, seq_len)
            qpos_list = [int(t) for t in qpos.tolist()]

            keys = []
            values = []
            queries = []
            attn = []
            cum_attn = []
            win_attn = []
            for layer_index in layer_indices:
                q_all, k_all, v_all = captured[layer_index]
                queries.append(
                    q_all[0, head_indices][:, qpos, :].float().cpu().numpy()
                )
                keys.append(k_all[0, head_indices].float().cpu().numpy())
                values.append(v_all[0, head_indices].float().cpu().numpy())
                layer_attn = outputs.attentions[layer_index][0].float()
                attn.append(
                    layer_attn[head_indices][:, qpos, :].cpu().numpy()
                )

                if not args.skip_history:
                    # Strictly causal history scores, never `attn[r]` itself.
                    cum_rows = []
                    win_rows = []
                    for t in qpos_list:
                        if t == 0:
                            zeros = torch.zeros(
                                (len(head_indices), seq_len),
                                dtype=layer_attn.dtype,
                                device=layer_attn.device,
                            )
                            cum_rows.append(zeros)
                            win_rows.append(zeros.clone())
                        else:
                            cum_rows.append(
                                layer_attn[head_indices, :t, :].sum(dim=1)
                            )
                            if args.obs_window == 0:
                                win_rows.append(torch.zeros(
                                    (len(head_indices), seq_len),
                                    dtype=layer_attn.dtype,
                                    device=layer_attn.device,
                                ))
                            else:
                                start = max(0, t - args.obs_window)
                                win_rows.append(
                                    layer_attn[head_indices, start:t, :].mean(dim=1)
                                )
                    cum_attn.append(torch.stack(cum_rows, dim=1).cpu().numpy())
                    win_attn.append(torch.stack(win_rows, dim=1).cpu().numpy())

            payload = {
                "keys": np.stack(keys, axis=0).astype(np.float32),
                "values": np.stack(values, axis=0).astype(np.float32),
                "queries": np.stack(queries, axis=0).astype(np.float32),
                "attn": np.stack(attn, axis=0).astype(np.float32),
                "qpos": qpos.cpu().numpy(),
                "layer_indices": np.asarray(layer_indices),
                "head_indices": np.asarray(head_indices),
            }
            if not args.skip_history:
                payload["cum_attn"] = np.stack(cum_attn, axis=0).astype(np.float32)
                payload["win_attn"] = np.stack(win_attn, axis=0).astype(np.float32)
        else:
            result = rope_collector.collect_rope_prompt(
                model,
                encoded["input_ids"],
                encoded["attention_mask"],
                layer_indices,
                head_indices,
                args.n_query,
                args.obs_window,
                args.skip_history,
                history_chunk=args.history_chunk,
            )
            n_query = int(result["qpos"].shape[0])
            payload = {
                "keys": result["keys"].astype(np.float32),
                "values": result["values"].astype(np.float32),
                "queries": result["queries"].astype(np.float32),
                "attn": result["attn"].astype(np.float32),
                "qpos": result["qpos"],
                "layer_indices": np.asarray(layer_indices),
                "head_indices": np.asarray(head_indices),
            }
            if "cum_attn" in result:
                payload["cum_attn"] = result["cum_attn"].astype(np.float32)
                payload["win_attn"] = result["win_attn"].astype(np.float32)
            if result.get("band_stats") is not None:
                band_items.append(result["band_stats"])

        prompt_wall_time_sec = time.perf_counter() - prompt_started
        meta_common.update({
            "n_query": n_query,
            "kv_head_for_q_head": kv_head_for_q_head,
            "prompt_wall_time_sec": prompt_wall_time_sec,
            "peak_vram_mb": rope_collector.peak_vram_mb(),
            "peak_rss_mb": rope_collector.peak_rss_mb(),
        })

        np.savez_compressed(
            path,
            **payload,
            meta=np.asarray(json.dumps(meta_common)),
        )
        manifest["prompts"].append({
            "prompt_id": prompt_id,
            "passkey": passkey,
            "seq_len": seq_len,
            "n_query": n_query,
            "file": str(path),
            "prompt_wall_time_sec": prompt_wall_time_sec,
        })
        print(f"{prompt_id}: seq={seq_len} arch={arch} layers={len(layer_indices)} "
              f"heads={len(head_indices)} -> {path}")

    if arch == "rope":
        manifest["rope_bands"] = rope_collector.finalize_band_stats(
            rope_collector.merge_band_stats(band_items)
        )
    manifest["wall_time_sec"] = time.perf_counter() - run_started
    manifest["peak_vram_mb"] = rope_collector.peak_vram_mb()
    manifest["peak_rss_mb"] = rope_collector.peak_rss_mb()
    manifest_path = out_dir / "manifest.json"
    rope_collector.write_json(manifest_path, manifest)
    print(f"wrote {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--num-prompts", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--n-query", type=int, default=8,
                        help="number of final query positions to save")
    parser.add_argument("--obs-window", type=int, default=8,
                        help="strictly prior query rows for the observation window")
    parser.add_argument(
        "--max-layers", default="2",
        help="number of leading layers, or comma-separated layer indices",
    )
    parser.add_argument(
        "--max-heads", default="4",
        help="number of leading heads, or comma-separated head indices",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--arch", default="auto", choices=["auto", "gpt2", "rope"],
                        help="model layout; auto detects GPT-2 vs RoPE/GQA")
    parser.add_argument("--dtype", default="auto",
                        choices=["auto", "bf16", "fp16", "fp32"],
                        help="auto: bf16 for RoPE on CUDA, fp32 otherwise")
    parser.add_argument("--skip-history", action="store_true",
                        help="omit cum_attn/win_attn (fast long-context P-STOP runs)")
    parser.add_argument("--verify-parity", action="store_true",
                        help="check hooked attention against eager output_attentions")
    parser.add_argument("--history-chunk", type=int, default=128,
                        help="query rows per chunk for cum_attn/win_attn")
    parser.add_argument("--output-dir", default="experiments/results/attention")
    args = parser.parse_args()
    collect(args)


if __name__ == "__main__":
    main()
