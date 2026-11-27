# PROMPTS.md — Research & Formalization Prompts for `kv-gap`

Run **Prompt 1** first to establish `KvGap/Basic.lean` and the core `tanh(R * ρ / 2)` theorem.
Prompts **2, 3, and 4** can then be run in parallel. Run **Prompt 5** once all proofs, experiments, and the demo are in place.

Always instruct the agent to read `AGENTS.md` first.

---

## Prompt 1 — Core Definitions + Sharp `tanh(R * ρ / 2)` Merging Bound (Theorem 2)

```text
Read `AGENTS.md` first and follow every rule strictly.

You are formalizing the core theorem of `kv-gap` in Lean 4 (with Mathlib v4.24.0):

Task:
Implement `KvGap/Basic.lean` and `KvGap/MergingBound.lean`, import both in `KvGap.lean`, and register all main theorems in `checks/AuditAxioms.lean`.

1. **Definitions (`KvGap/Basic.lean`):**
   - For strictly positive weights `w : ι → ℝ` (`∀ i, 0 < w i`) on a `Nonempty` `[Fintype ι]`, define:
     `softmaxDist w i := w i / ∑ j, w j`
   - Define total-variation distance between `p q : ι → ℝ`:
     `tvDist p q := (1 / 2 : ℝ) * ∑ i, |p i - q i|`
   - Prove basic lemmas: `0 ≤ tvDist p q`, `∑ i, softmaxDist w i = 1`, `0 < softmaxDist w i`, and the positive-part identity:
     `tvDist p q = ∑ i ∈ Finset.univ.filter (fun i => q i ≤ p i), (p i - q i)` whenever `∑ i, p i = 1` and `∑ i, q i = 1`.

2. **Sharp Softmax Perturbation Theorem (`KvGap/MergingBound.lean`):**
   - **Upper bound (`softmax_tvDist_le_tanh`):** Let `w wHat : ι → ℝ` be strictly positive on a nonempty `Fintype ι`, and let `δ ≥ 0`. If for all `i`,
     `Real.exp (-δ) * wHat i ≤ w i` and `w i ≤ Real.exp δ * wHat i`,
     then:
     `tvDist (softmaxDist w) (softmaxDist wHat) ≤ Real.tanh (δ / 2)`
     (and prove `Real.tanh (δ / 2) = (Real.exp δ - 1) / (Real.exp δ + 1)`).
   - **Exact sharpness (`softmax_tvDist_tanh_sharp`):** For every `δ ≥ 0`, construct explicit strictly positive weights `w wHat : Fin 2 → ℝ` satisfying the multiplicative `exp(±δ)` bounds such that:
     `tvDist (softmaxDist w) (softmaxDist wHat) = Real.tanh (δ / 2)`.

3. **KV-Cache Log-Biased Key-Merging Corollary (`KvGap/MergingBound.lean`):**
   - Given keys `k : Fin T → EuclideanSpace ℝ (Fin d)`, a surjective partition `assign : Fin T → Fin B` (every cluster `c` nonempty, with cardinality `m c`), representatives `kBar : Fin B → EuclideanSpace ℝ (Fin d)`, and radius `ρ ≥ 0` with `∀ i, ‖k i - kBar (assign i)‖ ≤ ρ`:
   - Define exact cluster-aggregated weights for query `q`:
     `wFull q c := ∑ i ∈ Finset.univ.filter (fun i => assign i = c), Real.exp (inner ℝ q (k i))`
   - Define log-biased merged weights:
     `wMerged q c := Real.exp (inner ℝ q (kBar c) + Real.log (m c : ℝ))`
   - Prove (`kv_log_biased_merging_tv_bound`): for EVERY query `q` with `‖q‖ ≤ R` (`R ≥ 0`),
     `tvDist (softmaxDist (wFull q)) (softmaxDist (wMerged q)) ≤ Real.tanh (R * ρ / 2)`.
   - Prove the **value-output corollary (`kv_log_biased_merging_output_bound`)**: if values `v : Fin T → EuclideanSpace ℝ (Fin d_v)` satisfy `‖v i‖ ≤ M` (`M ≥ 0`) and cluster representatives `vBar : Fin B → EuclideanSpace ℝ (Fin d_v)` satisfy `‖v i - vBar (assign i)‖ ≤ ρ_v` (`ρ_v ≥ 0`), then:
     `‖(∑ i, α_full i • v i) - (∑ c, α_merged c • vBar c)‖ ≤ 2 * M * Real.tanh (R * ρ / 2) + ρ_v`.

4. **Verification:**
   - Add an exact-arithmetic Python check `checks/check_merging_bound.py` replaying the sharpness witness.
   - Run `lake build` and `lake env lean checks/AuditAxioms.lean` and ensure zero `sorry` and zero unexpected axioms.
```

---

## Prompt 2 — Heavy-Hitter Eviction Blindspot & Naive Merging Gap (Theorems 1 & 3)

```text
Read `AGENTS.md` first and follow every rule strictly.

Continuing `kv-gap` (using `KvGap/Basic.lean` and `KvGap/MergingBound.lean`):

Task:
Create `KvGap/EvictionTrap.lean`, import it in `KvGap.lean`, and register all main theorems in `checks/AuditAxioms.lean`.

1. **Theorem 1 — Heavy-Hitter / Cumulative-Attention Eviction Blindspot (`heavy_hitter_eviction_trap`):**
   - Model an online KV-cache of budget `B ≥ 2` over `B + 1` unit-norm keys in `EuclideanSpace ℝ (Fin d)` (`d ≥ 2`).
   - A heavy-hitter policy (H2O / Scissorhands) scores each key by its cumulative softmax attention over prefix queries and evicts the key with the strictly smallest score.
   - Prove that for every `B ≥ 2`, `d ≥ 2`, and `ε ∈ (0, 1)`, there exist unit-norm keys `k : Fin (B + 1) → EuclideanSpace ℝ (Fin d)`, a prefix query `q_prefix`, a final query `q_final`, and unit-norm values `v : Fin (B + 1) → EuclideanSpace ℝ (Fin d)` such that:
     (a) Key `0` has strictly smaller prefix attention than every key `j ≠ 0` (so heavy-hitter eviction drops key `0` and keeps `{1, ..., B}`).
     (b) On `q_final`, exact full attention places weight `> 1 - ε` on key `0`.
     (c) Evicting key `0` produces total-variation error `> 1 - ε` against exact full attention on `q_final`, and value-output error `> 2 * (1 - ε)`.

2. **Theorem 3 — Zero-Radius Failure of Naive Unbiased Merging (`naive_merging_zero_radius_gap`):**
   - Consider `m + 1` keys (`m ≥ 1`) where `m` keys are exact copies of `k_0` (cluster radius `ρ = 0`) and 1 key is `k_1`.
   - For a query `q` with logit gap `Δ = inner ℝ q k_1 - inner ℝ q k_0`:
     - Exact cluster distribution has weights `(m, Real.exp Δ)`.
     - Naive merging (no `Real.log m` bias) has weights `(1, Real.exp Δ)`.
   - Prove the exact closed-form TV error:
     `tvDist exact naive = ((m : ℝ) - 1) * Real.exp Δ / ((m + Real.exp Δ) * (1 + Real.exp Δ))`.
   - Prove that at `Δ = Real.log (Real.sqrt m)`, the naive merging TV error equals `(Real.sqrt m - 1) / (Real.sqrt m + 1)` (which approaches `1` as `m → ∞`).
   - Prove that adding the single scalar bias `Real.log m` to cluster `0` gives `tvDist exact biased = 0`.

3. **Verification:**
   - Add `checks/check_eviction_trap.py` replaying both constructions numerically.
   - Run `lake build` and `lake env lean checks/AuditAxioms.lean`.
```

---

## Prompt 3 — The Orthogonal-Key Floor (Theorem 4)

```text
Read `AGENTS.md` first and follow every rule strictly.

Continuing `kv-gap` (using `KvGap/Basic.lean` and `KvGap/MergingBound.lean`):

Task:
Create `KvGap/OrthogonalFloor.lean`, import it in `KvGap.lean`, and register all main theorems in `checks/AuditAxioms.lean`.

Suppose `T = B + 1 ≤ d` and `k : Fin (B + 1) → EuclideanSpace ℝ (Fin d)` are mutually orthonormal (`∀ i, ‖k i‖ = 1` and `∀ i j, i ≠ j → inner ℝ (k i) (k j) = 0`).

1. **Eviction Floor (`orthogonal_eviction_floor`):**
   - For ANY retained subset `S : Finset (Fin (B + 1))` with `S.card ≤ B` and ANY `R > 0`, there exists a query `q` with `‖q‖ = R` such that:
     - Some evicted key `i* ∉ S` receives exact softmax weight `Real.exp R / (Real.exp R + B)`.
     - Comparing exact attention against evicted attention (supported on `S`) gives `tvDist exact evicted ≥ Real.exp R / (Real.exp R + B)`.

2. **Covering-Radius Floor (`orthogonal_covering_radius_floor`):**
   - For ANY partition `assign : Fin (B + 1) → Fin B` and ANY representatives `kBar : Fin B → EuclideanSpace ℝ (Fin d)`, prove (via pigeonhole) that there exist `i ≠ j` with `assign i = assign j` such that:
     `max ‖k i - kBar (assign i)‖ ‖k j - kBar (assign j)‖ ≥ 1 / Real.sqrt 2`.
   - Also prove attainment (`orthogonal_covering_radius_sharp`): the midpoint `(1/2 : ℝ) • (k i + k j)` achieves `‖k i - mid‖ = 1 / Real.sqrt 2` and `‖k j - mid‖ = 1 / Real.sqrt 2`.

3. **Verification:**
   - Run `lake build` and `lake env lean checks/AuditAxioms.lean`.
```

---

## Prompt 4 — Real-World LLM Benchmark + Interactive Demo (`demo/index.html`)

```text
Read `AGENTS.md` first and follow every rule strictly.

Build the empirical verification and interactive browser demo for `kv-gap`.

Deliverables:

1. **Real-World LLM Benchmark (`experiments/run_kv_gap.py`):**
   - PyTorch + HuggingFace `transformers` script (configurable `--model`, default `Qwen/Qwen2.5-1.5B-Instruct`, supporting MPS/CUDA/CPU, fixed `--seed`).
   - Needle-in-a-Haystack / passkey retrieval benchmark with distractor repetitions so attention-based eviction encounters redundant heavy hitters.
   - Compare 4 KV-cache compression modes at identical cache budgets (e.g. 15% and 25% of context length):
     (a) Full KV cache (exact baseline)
     (b) Heavy-Hitter eviction (H2O: keep top-B by cumulative attention + small recent window)
     (c) Naive farthest-first key merging (average keys/values per cluster, NO log-count bias)
     (d) Log-biased farthest-first key merging (add `log(|C_c|)` bias to merged key logits)
   - Save machine-readable results to `experiments/results/` (JSON + summary table):
     - Retrieval accuracy with 95% bootstrap confidence intervals
     - Empirical per-head attention TV distance vs. full attention
     - Exact verification rate of the Lean theorem `TV_empirical ≤ tanh(R * ρ / 2)` across all measured layers and heads.

2. **Interactive Single-File Demo (`demo/index.html`):**
   - Zero-dependency, self-contained HTML/CSS/JS file.
   - Left panel: 2D unit-circle key space with draggable final query `q`, sliders for query norm `R` and cluster spread `ρ`, and animated token stream.
   - Right panel: live KV-cache slot bar, exact vs. compressed attention bar chart, and a live `TV` vs. certified `tanh(R * ρ / 2)` gauge.
   - One-click mode switcher:
     1. **Heavy-Hitter (H2O)** — watch duplicate prefix tokens fill the cache and evict the unique needle; final query crashes.
     2. **Naive Merging (no bias)** — needle survives, but duplicate cluster loses weight and TV spikes.
     3. **Log-Biased Merging (+log m)** — duplicates collapse into 1 slot with a `+log(m)` badge, needle survives, and `TV` stays strictly below the certified `tanh(R * ρ / 2)` ceiling no matter where the user drags `q`.
```

---

## Prompt 5 — Paper Draft, Final Audit & Release Polish

```text
Read `AGENTS.md` first and follow every rule strictly.

Once Prompts 1–4 are complete:
1. Write a concise, rigorous LaTeX paper in `paper/main.tex` (with `paper/refs.bib`) following the style of `centroid-gap`:
   - Clear statement of every theorem with an appendix mapping each theorem to its exact Lean declaration in `KvGap`.
   - Honest Limitations section (worst-case constructions vs. typical behavior, exact model/hardware/seed details, float32 vs. exact real arithmetic).
2. Update `README.md` so every theorem, number, and verification command matches the actual repo state.
3. Run the full verification suite:
   - `lake build`
   - `lake env lean checks/AuditAxioms.lean`
   - all `python3 checks/check_*.py` scripts
   Confirm zero `sorry`, zero unexpected axioms, and clean `git status`.
```
