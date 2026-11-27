# KV-Gap TODO

## ✅ Done

- [x] Lean definitions: softmax, TV distance, positive part
- [x] Sharp `tanh(Rρ/2)` merging bound
- [x] Sharpness witness for the abstract softmax bound
- [x] `log |C|` output bound, including the centered/shift-invariant version
- [x] Eviction blindspot construction
- [x] Zero-radius merging gap formulas
- [x] Orthogonal eviction floor
- [x] Orthogonal covering-radius floor
- [x] Axiom audit: **82** theorem declarations, standard axioms only
- [x] Pure-Python certified reference implementation
- [x] Value centering, representative-only `M`, and `value_mode="exact"` (key-only merging)
- [x] Per-cluster partial fallback (`answer_partial`) and output-aware slot allocation
- [x] Synthetic benchmark, directional checks, and updated JSON results
- [x] Initial prior-art scan, `paper/refs.bib`, and `paper/related_work.md`
- [x] `experiments/collect_attention.py` (GPT-2-style models)
- [x] `experiments/replay_metrics.py` with eviction, merging, exact-value merging, certified and partial fallback
- [x] `checks/check_replay_metrics.py`
- [x] GPT-2 **validation** replay: 10 prompts, 512 tokens, 2 layers × 4 heads, 8 queries/head
- [x] GPU collection helper (`experiments/gpu_env.sh`, `experiments/gpu_kv.py`) and CUDA torch path
- [x] CPU multiprocessing replay (12 workers) and O(n·B·d) farthest-first optimization
- [x] Committed validation JSON/CSV under `experiments/results/`
- [x] Nix flake: dev/ML shells, `nix run .#verify`, bench/replay/paper/demo/collect apps, sandboxed Python check
- [x] Resource allocation: `LEAN_NUM_THREADS=$(nproc)`, `--workers $(nproc)`, GPU collection, CPU multiprocessing replay, O(n·B·d) farthest-first

---

## P0 — Decide whether the method is viable on real models

**Goal:** measure real `ρ`, `R`, fallback rate, and biased-vs-unbiased TV before spending on `kvpress`.

- [x] Install `torch` + `transformers` in a local `uv` environment
- [x] Add `experiments/collect_attention.py`
  - [x] CLI: model, prompts, max tokens, output path
  - [x] eager attention
  - [x] save keys, values, queries, attention weights per layer/head
  - [x] small model first (GPT-2); Qwen/Llama needs a RoPE-aware collector
- [x] Add `experiments/replay_metrics.py`
  - [x] H2O-style cumulative-attention eviction
  - [x] SnapKV-style observation-window eviction
  - [x] oracle (query-aware) eviction, labelled separately
  - [x] merging without bias
  - [x] merging with `log |C|`
  - [x] key-only merging with exact values
  - [x] certified fallback and partial fallback
  - [x] per-head `ρ`
  - [x] per-query `R`
  - [x] empirical TV and output error
  - [x] fallback rate at targets `0.1`, `0.2`, `0.5`
- [x] Add `checks/check_replay_metrics.py`
- [ ] Run on 50 prompts × 512–2048 tokens, all layers/heads (10 prompts × 512 tokens is done)
- [x] Write results to `experiments/results/replay_gpt2_512.json` and `.csv`

**Validation result (GPT-2, 10 prompts × 512 tokens, 15% / 25% budget, 7,680 records per method):**

- [x] biased merging TV ≥2× lower than no-bias: **2.66× / 2.55×** lower
- [x] biased merging competitive with *online* eviction: key-only merging output error 0.185 / 0.211, versus cumulative 0.526 / 0.474 and window 0.403 / 0.332; mean-value merging is worse (0.517 / 0.426)
- [ ] key-only merging competitive with the *oracle*: **no** — oracle output error is 0.099 / 0.048, better than 0.185 / 0.211 at 25%
- [ ] fallback rate below ~50% at a useful target: **fails** — global certificate 100%; partial fetch 75–89%
- [x] no certificate violations on the certified/biased paths (0 across 15,360 records); the no-bias path is not covered but stayed below the loose bound in this run

**Decision:** P0 is partially passed. The count bias and key-only merging are worth pursuing; the runtime certificate is the blocker. Do not start a full `kvpress` baseline campaign yet.

---

## P1 — Make the certificate useful

**Problem:** the global-max certificate falls back to exact attention too often (100% on GPT-2 validation; 75–89% of clusters even with partial fallback).

- [x] Implement per-cluster risk: `tanh(R * ρ_c / 2)` for the safe set
- [ ] Restrict to active/high-mass clusters
- [x] Simulate partial fallback:
  - [x] merge safe clusters
  - [x] fetch exact keys/values for risky clusters
- [x] Define and test a partial-fallback certificate
- [ ] Formalize the partial-fallback bound in Lean (if the certificate becomes the product)
- [x] Re-run the real-model validation replay
- [ ] Compare strict vs relaxed certificate fallback rates at 0.1/0.2/0.5
- [ ] Try empirical query-norm quantiles instead of worst-case `R`
- [ ] Try a sketch-based or randomized certificate (cf. VerKV / Error Certificates)
- [ ] Measure the fetch cost and wall-clock overhead of partial fallback

**Gate before P2:**

- [ ] fallback/fetch rate below ~30% at a useful error target
- [ ] measured TV still within the certified bound
- [ ] estimated memory saving is non-trivial

---

## P2 — Minimal real cache integration

**Goal:** prove the method works inside a real HuggingFace cache.

- [ ] Add a custom HF cache layer or attention hook
- [ ] Store cluster reps, counts, radii
- [ ] Add `log(count)` bias before softmax
- [ ] Add exact fallback path
- [ ] Add key-only (exact-value) output path
- [ ] Add passkey/needle test at 15–25% KV budget
- [ ] Compare against:
  - [ ] full cache
  - [ ] H2O-style eviction
  - [ ] SnapKV-style eviction
  - [ ] no-bias merging
- [ ] Measure:
  - [ ] retrieval accuracy
  - [ ] per-head TV
  - [ ] fallback/fetch rate
  - [ ] wall-clock overhead
  - [ ] actual memory saving

**Gate before P3:**

- [ ] retrieval accuracy within a few points of full cache
- [ ] at least 2× real KV memory reduction
- [ ] fallback rate reported and acceptable

---

## P3 — Prior-art close reading

- [x] Initial scan recorded in `paper/refs.bib`
- [x] Related-work table in `paper/related_work.md`
- [x] Read KeepKV abstract and Appendix A.4 error-bound section
- [x] Read abstracts of Error Certificates, VerKV, VeriCache, CORE, SelKV
- [ ] Read KeepKV, CORE, SelKV, Error Certificates in full
- [ ] Inspect `kvpress` press APIs and baselines
- [ ] Confirm novelty claim before submitting the paper
- [ ] Decide whether the contribution is the Lean bound/floors, the count bias, or a system

---

## P4 — Full baseline comparison with `kvpress`

Only after P0–P2 show a real signal.

- [ ] Add/fork a certified merging press
- [ ] Compare against:
  - [ ] `ObservedAttentionPress` / H2O-like
  - [ ] `SnapKVPress`
  - [ ] `StreamingLLMPress`
  - [ ] `TOVAPress`
  - [ ] `PyramidKVPress`
  - [ ] `CompactorPress`
  - [ ] KeepKV-style merging if available
- [ ] Equal KV budgets
- [ ] 95% bootstrap CIs
- [ ] Multiple seeds
- [ ] Validation/test split separate
- [ ] Report oracle vs online methods separately

---

## P5 — Full evaluation and paper

- [ ] Passkey/needle at multiple budgets
- [ ] LongBench or equivalent
- [ ] Per-head TV vs certificate
- [ ] Certificate violation rate
- [ ] Latency / throughput / memory
- [ ] Ablations:
  - [ ] no bias
  - [ ] global max radius
  - [ ] per-cluster risk
  - [ ] partial fallback
  - [ ] exact values vs mean values
  - [ ] quantization + merging
- [x] Paper draft (`paper/main.tex`)
- [x] Appendix mapping theorem → Lean declaration
- [x] Limitations section
- [x] Sync README to verified results
- [x] Compile the PDF and add the 10-prompt validation numbers

---

## Do not do yet

- [ ] Do not expand Lean further before the certificate question is settled
- [ ] Do not optimize pure-Python clustering
- [ ] Do not build vLLM/llama.cpp integration
- [ ] Do not run full LongBench/serving sweep
- [ ] Do not claim real-world superiority before P0/P2
- [ ] Do not compare against ten `kvpress` baselines at once

---

## Immediate next action

> Run the GPT-2 replay on 50 prompts × 512–2048 tokens with all layers/heads, and add a Qwen2.5-0.5B collector with RoPE-aware q/k extraction. In parallel, test a tighter certificate: per-cluster/mass-weighted, empirical `R` quantiles, or a sketch-based estimate.

The 10-prompt validation says the count bias works and key-only merging beats online eviction (but not the oracle). The open question is whether a certificate can certify that at a useful fetch rate.
