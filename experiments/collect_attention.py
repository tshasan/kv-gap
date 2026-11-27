#!/usr/bin/env python3
"""Collect per-head queries, keys, values, and attention for a small model.

This is the measurement front end for the KV-gap replay.  It is deliberately
limited to GPT-2-style models: their `c_attn` projection exposes the exact
query/key/value vectors used by the attention layer (GPT-2 has no RoPE), which
makes the collected tensors directly comparable to the Lean model.

The collector saves a compact `.npz` per prompt:

    keys      [n_layers, n_heads, seq, head_dim]
    values    [n_layers, n_heads, seq, head_dim]
    queries   [n_layers, n_heads, n_query, head_dim]   (last n_query positions)
    attn      [n_layers, n_heads, n_query, seq]        (those query rows)
    qpos      [n_query]                               (absolute positions)

Use `replay_metrics.py` to turn these tensors into a JSON/CSV summary.

Example smoke run:

    .venv/bin/python experiments/collect_attention.py \
        --model gpt2 --num-prompts 3 --max-tokens 256 \
        --max-layers 2 --max-heads 4 --n-query 8

Raw tensors are written under `experiments/results/attention/` and are ignored
by git; the replay JSON is committed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


FILLER = [
    "The archive contains routine maintenance notes and scheduling details. ",
    "Engineers reviewed the logs, compared timestamps, and recorded the outcome. ",
    "The weather was unremarkable, and the afternoon passed without incident. ",
    "A short summary was filed with the operations team for later reference. ",
    "Several unrelated documents were stored alongside the main report. ",
    "The committee will meet again after the quarterly review is complete. ",
]


def make_passkey_prompt(rng: random.Random, target_chars: int, passkey: str) -> str:
    """Build a synthetic passkey prompt with the secret near the middle."""
    filler = []
    while sum(len(x) for x in filler) < target_chars:
        filler.append(rng.choice(FILLER))
    depth = len(filler) // 2
    parts = filler[:depth]
    parts.append(f"The secret passkey is {passkey}. ")
    parts.extend(filler[depth:])
    body = "".join(parts)
    return (
        "Read the following document carefully and remember the secret passkey.\n\n"
        f"{body}\n"
        "Question: What is the secret passkey?\n"
        "Answer:"
    )


def model_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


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


def collect(args: argparse.Namespace) -> None:
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    rng = random.Random(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, attn_implementation="eager"
    ).to(device)
    model.eval()

    if not (hasattr(model, "transformer") and hasattr(model.transformer, "h")):
        raise SystemExit(
            "collect_attention.py currently supports GPT-2-style models only "
            "(model.transformer.h[*].attn.c_attn).  Add a RoPE-aware collector "
            "before running Qwen/Llama."
        )

    out_dir = pathlib.Path(args.output_dir) / model_slug(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_layers_total = len(model.transformer.h)
    n_heads_total = int(model.config.n_head)
    max_layers = n_layers_total if args.max_layers is None else min(args.max_layers, n_layers_total)
    max_heads = n_heads_total if args.max_heads is None else min(args.max_heads, n_heads_total)
    layer_indices = list(range(max_layers))
    head_indices = list(range(max_heads))

    manifest = {
        "model": args.model,
        "device": device,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "n_query": args.n_query,
        "layer_indices": layer_indices,
        "head_indices": head_indices,
        "prompts": [],
    }

    for prompt_index in range(args.num_prompts):
        passkey = f"{rng.randrange(10**5):05d}"
        prompt = make_passkey_prompt(
            rng, target_chars=args.max_tokens * 4, passkey=passkey
        )
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_tokens,
        ).to(device)

        captured, outputs = gpt2_qkv(
            model, encoded["input_ids"], encoded["attention_mask"]
        )
        seq_len = int(encoded["input_ids"].shape[1])
        n_query = min(args.n_query, seq_len)
        qpos = torch.arange(seq_len - n_query, seq_len)

        keys = []
        values = []
        queries = []
        attn = []
        for layer_index in layer_indices:
            q_all, k_all, v_all = captured[layer_index]
            # [heads, seq, head_dim] -> [heads, n_query, head_dim]
            queries.append(q_all[0, head_indices][:, qpos, :].cpu().numpy())
            keys.append(k_all[0, head_indices].cpu().numpy())
            values.append(v_all[0, head_indices].cpu().numpy())
            layer_attn = outputs.attentions[layer_index][0]  # [heads, seq, seq]
            attn.append(layer_attn[head_indices][:, qpos, :].cpu().numpy())

        keys_arr = np.stack(keys, axis=0).astype(np.float32)
        values_arr = np.stack(values, axis=0).astype(np.float32)
        queries_arr = np.stack(queries, axis=0).astype(np.float32)
        attn_arr = np.stack(attn, axis=0).astype(np.float32)

        prompt_id = f"passkey_{prompt_index:03d}"
        path = out_dir / f"{prompt_id}.npz"
        np.savez_compressed(
            path,
            keys=keys_arr,
            values=values_arr,
            queries=queries_arr,
            attn=attn_arr,
            qpos=qpos.cpu().numpy(),
            layer_indices=np.asarray(layer_indices),
            head_indices=np.asarray(head_indices),
            meta=np.asarray(json.dumps({
                "model": args.model,
                "prompt_id": prompt_id,
                "passkey": passkey,
                "seq_len": seq_len,
                "n_query": n_query,
                "layer_indices": layer_indices,
                "head_indices": head_indices,
            })),
        )
        manifest["prompts"].append({
            "prompt_id": prompt_id,
            "passkey": passkey,
            "seq_len": seq_len,
            "n_query": n_query,
            "file": str(path),
        })
        print(f"{prompt_id}: seq={seq_len} layers={len(layer_indices)} "
              f"heads={len(head_indices)} -> {path}")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--num-prompts", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--n-query", type=int, default=8,
                        help="number of final query positions to save")
    parser.add_argument("--max-layers", type=int, default=2)
    parser.add_argument("--max-heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-dir", default="experiments/results/attention")
    args = parser.parse_args()
    collect(args)


if __name__ == "__main__":
    main()
