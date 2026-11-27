# PROMPTS.md

Run Prompt 1 first. Prompts 2, 3, and 4 can run in parallel after Prompt 1 passes. Run Prompt 5 last.

---

## Prompt 1 — Core definitions and `tanh(R * ρ / 2)` bound

```text
Read `AGENTS.md`.

Implement `KvGap/Basic.lean` and `KvGap/MergingBound.lean`, import both in `KvGap.lean`, and register all main theorems in `checks/AuditAxioms.lean`.

1. `KvGap/Basic.lean`:
   - For `w : ι → ℝ` with `∀ i, 0 < w i` on `[Fintype ι] [Nonempty ι]`, define:
     `softmaxDist w i := w i / ∑ j, w j`
   - Define `tvDist p q := (1 / 2 : ℝ) * ∑ i, |p i - q i|`.
   - Prove `0 ≤ tvDist p q`, `∑ i, softmaxDist w i = 1`, `0 < softmaxDist w i`, and `tvDist p q = ∑ i ∈ Finset.univ.filter (fun i => q i ≤ p i), (p i - q i)` when both sum to `1`.

2. `KvGap/MergingBound.lean`:
   - `softmax_tvDist_le_tanh`: if `w wHat : ι → ℝ` are positive and `Real.exp (-δ) * wHat i ≤ w i ≤ Real.exp δ * wHat i` for `δ ≥ 0`, then `tvDist (softmaxDist w) (softmaxDist wHat) ≤ Real.tanh (δ / 2)`.
   - `softmax_tvDist_tanh_sharp`: for every `δ ≥ 0`, construct positive `w wHat : Fin 2 → ℝ` satisfying the same bounds with `tvDist (softmaxDist w) (softmaxDist wHat) = Real.tanh (δ / 2)`.
   - `kv_log_biased_merging_tv_bound`: given keys `k : Fin T → EuclideanSpace ℝ (Fin d)`, surjective `assign : Fin T → Fin B`, cluster sizes `m c`, representatives `kBar`, and `∀ i, ‖k i - kBar (assign i)‖ ≤ ρ` (`ρ ≥ 0`), let
     `wFull q c := ∑ i ∈ Finset.univ.filter (fun i => assign i = c), Real.exp (inner ℝ q (k i))`
     `wMerged q c := Real.exp (inner ℝ q (kBar c) + Real.log (m c : ℝ))`
     Prove that for every `q` with `‖q‖ ≤ R` (`R ≥ 0`), `tvDist (softmaxDist (wFull q)) (softmaxDist (wMerged q)) ≤ Real.tanh (R * ρ / 2)`.
   - `kv_log_biased_merging_output_bound`: if `‖v i‖ ≤ M` and `‖v i - vBar (assign i)‖ ≤ ρ_v`, then the norm difference between exact and merged attention outputs is at most `2 * M * Real.tanh (R * ρ / 2) + ρ_v`.

3. Add `checks/check_merging_bound.py` replaying the sharpness witness. Run `lake build` and `lake env lean checks/AuditAxioms.lean`.
```

---

## Prompt 2 — Eviction blindspot and unbiased merging gap

```text
Read `AGENTS.md`.

Create `KvGap/EvictionTrap.lean`, import it in `KvGap.lean`, and register all main theorems in `checks/AuditAxioms.lean`.

1. `heavy_hitter_eviction_trap`:
   - For every `B ≥ 2`, `d ≥ 2`, and `ε ∈ (0, 1)`, construct unit-norm keys `k : Fin (B + 1) → EuclideanSpace ℝ (Fin d)`, prefix query `q_prefix`, final query `q_final`, and unit-norm values `v` such that:
     (a) Key `0` has strictly smaller prefix attention than every `j ≠ 0` (so cumulative-attention eviction drops `0` and keeps `{1, ..., B}`).
     (b) On `q_final`, exact full attention puts weight `> 1 - ε` on key `0`.
     (c) Evicting key `0` gives TV error `> 1 - ε` and value-output error `> 2 * (1 - ε)`.

2. `naive_merging_zero_radius_gap`:
   - For `m ≥ 1` duplicate keys at `k_0` (`ρ = 0`) and 1 key at `k_1` with logit gap `Δ = inner ℝ q k_1 - inner ℝ q k_0`:
     - Prove exact TV error between weights `(m, Real.exp Δ)` and unbiased merged weights `(1, Real.exp Δ)` is `((m : ℝ) - 1) * Real.exp Δ / ((m + Real.exp Δ) * (1 + Real.exp Δ))`.
     - Prove that at `Δ = Real.log (Real.sqrt m)`, this equals `(Real.sqrt m - 1) / (Real.sqrt m + 1)`.
     - Prove that adding scalar bias `Real.log m` to cluster `0` gives TV error `0`.

3. Add `checks/check_eviction_trap.py` replaying both constructions. Run `lake build` and `lake env lean checks/AuditAxioms.lean`.
```

---

## Prompt 3 — Orthogonal-key floor

```text
Read `AGENTS.md`.

Create `KvGap/OrthogonalFloor.lean`, import it in `KvGap.lean`, and register all main theorems in `checks/AuditAxioms.lean`.

Given `T = B + 1 ≤ d` mutually orthonormal keys `k : Fin (B + 1) → EuclideanSpace ℝ (Fin d)`:

1. `orthogonal_eviction_floor`: for any retained set `S : Finset (Fin (B + 1))` with `S.card ≤ B` and any `R > 0`, there exists `q` with `‖q‖ = R` such that an evicted key `i* ∉ S` has exact softmax weight `Real.exp R / (Real.exp R + B)` and `tvDist exact evicted ≥ Real.exp R / (Real.exp R + B)`.

2. `orthogonal_covering_radius_floor`: for any `assign : Fin (B + 1) → Fin B` and `kBar : Fin B → EuclideanSpace ℝ (Fin d)`, there exist `i ≠ j` with `assign i = assign j` and `max ‖k i - kBar (assign i)‖ ‖k j - kBar (assign j)‖ ≥ 1 / Real.sqrt 2`.

3. `orthogonal_covering_radius_sharp`: the midpoint `(1/2 : ℝ) • (k i + k j)` attains `1 / Real.sqrt 2` for both keys.

Run `lake build` and `lake env lean checks/AuditAxioms.lean`.
```

---

## Prompt 4 — LLM measurement and interactive demo

```text
Read `AGENTS.md`.

1. `experiments/run_kv_gap.py`:
   - PyTorch + `transformers` script (CLI `--model`, default `Qwen/Qwen2.5-1.5B-Instruct`, `--seed`, MPS/CUDA/CPU).
   - Passkey / needle retrieval test with repeated distractors.
   - Compare at equal KV budgets (e.g. 15% and 25% of context):
     (a) Full KV cache
     (b) Cumulative-attention eviction (H2O + recent window)
     (c) Farthest-first key merging without log-count bias
     (d) Farthest-first key merging with `log(|C_c|)` bias
   - Save JSON/CSV under `experiments/results/` with retrieval accuracy (95% bootstrap CIs), per-head attention TV distance, and the fraction of heads satisfying `TV_empirical ≤ tanh(R * ρ / 2)`.

2. `demo/index.html`:
   - Single-file, dependency-free HTML/CSS/JS.
   - 2D unit-circle key space with draggable query `q`, sliders for `R` and `ρ`, cache slot view, attention bar chart, and `TV` vs `tanh(R * ρ / 2)` readout.
   - Mode toggle: `Eviction (H2O)` / `Merging (no bias)` / `Merging (+log m)`.
```

---

## Prompt 5 — Paper and final audit

```text
Read `AGENTS.md`.

1. Use `.agents/skills/prover-scout/scripts/scout.py` to check prior art (including KeepKV `arXiv:2504.09936` and recent KV-cache merging/eviction theory) and populate `paper/refs.bib`.
2. Write `paper/main.tex` in a plain, concise style with an appendix mapping each theorem to its Lean declaration and an explicit Limitations section.
3. Sync `README.md` to the verified theorems, audit counts, and measured numbers.
4. Run `lake build`, `lake env lean checks/AuditAxioms.lean`, and all `checks/check_*.py` scripts.
```
