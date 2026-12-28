import TauGap.MassStopOptimal
import TauGap.PriceWindow

/-!
# TauGap.ExactMean

Exact-mean block summaries (block mean `c_j`, radius `ρ_j`, count `n_j`): the attained
cosh bound, instance optimality of the safe-prefix mass stop for it, and the price of
certainty under exact means.

## (1) Vector attainment
* `exact_mean_vector_attained`: for every block size `m` (no condition on `q` or `τ`), the
  keys `c + sgn(m,t) (ρ/‖q‖) q` (`⌊m/2⌋` keys on each side, one at `c` for odd `m`) have
  exact mean `c`, radius `≤ ρ`, and give equality in
  `TauGap.PriceWindow.sum_exp_inner_le_exact_mean`.
* `exact_mean_vector_attained_odd`: the same for `m = 2n + 1` in the pairs-plus-centre form
  indexed by `Option (Fin n × Bool)` (`q ≠ 0`).

## (2) The exact-mean class in the safe-prefix framework of `TauGap.MassStopOptimal`
* `ExactMeanClass b c ρ`: block means exactly `c_j`, keys within `ρ_j` of `c_j`.
* `exactMeanBound`: `U S = ∑_{j ∉ S} exp ⟨q, c_j⟩ ((n_j mod 2) + 2⌊n_j/2⌋ cosh (‖q‖ρ_j))`.
  Scores are `⟨q, K_i⟩` as in `TauGap.MassStopOptimal`; a temperature is absorbed by
  using `q / τ`.
* `exactMeanBound_sound`, `exactMeanBound_attained` (`BoundSound`, `BoundAttained`);
  `exactmean_safe_prefix_mass_stop_instance_optimal` is the corollary of
  `safe_prefix_mass_stop_instance_optimal`, and `exactMeanSafeRule` is the sound stop.

## (3) Price of certainty under exact means
Write `y = sech (‖q‖ρ/τ)`.  All `k` blocks have the exact-mean summary (mean `0`, exact
radius `ρ`, count `2n`).  A block of `±ρ q/‖q‖` pairs has mass `2n cosh (‖q‖ρ/τ)` (the
maximum for mean `0`); a block of `±ρ w` pairs with a unit `w ⊥ q` has mass `2n` (the
minimum for mean `0`, by Jensen).  `emBase` has block `0` high and the rest low; the twin
for an unfetched block `j` makes `j` high as well.
* `emBase_fetchTV_first`: fetching block `0` gives `TV = (k-1)y/(1+(k-1)y)` (`emOracle`).
* `exactmean_price_of_certainty`: if `ε < 1/(2+(k-2)y)` (`emTwin`), every sound exact-mean
  certificate declares on `emBase` only at `S = univ`.
* `exactmean_price_of_certainty_headline`: the combined statement on the window
  `emOracle ≤ ε < emTwin`.
* `exactmean_window_nonempty_iff`: the window is nonempty iff `y < windowRoot k`, the ball
  window of `TauGap.PriceWindow` with `x = exp (-2‖q‖ρ/τ)` replaced by `y = sech (‖q‖ρ/τ)`.
* `exactmean_window_subset_ball`: `x ≤ y`, so the exact-mean window lies inside the ball
  window.
* `exactmean_window_low_temperature`, `exactmean_price_of_certainty_low_temperature`: as
  `τ → 0⁺` (with `‖q‖ρ > 0`) `y → 0` and the window tends to `[0, 1/2)`.

The cosh bound is the chord step of Hoeffding's lemma and of the Edmundson–Madansky
inequality; the twin argument follows the adversarial-twin method for exact IVF stopping
and Fagin, Lotem and Naor's instance-optimality arguments.
-/

noncomputable section

namespace TauGap.ExactMean

open Finset Filter Topology
open scoped BigOperators

/-- Key vectors. -/
abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)

/-! ## The `±` pattern on `N` slots -/

/-- Sign pattern for `N` slots with `h` pairs: `+1` on the first `h` slots, `-1` on the next
`h`, `0` after. -/
def sgnH (h r : ℕ) : ℝ := if r < h then 1 else if r < 2 * h then -1 else 0

/-- The sign pattern for a block of `N` keys: `⌊N/2⌋` pairs, plus one `0` if `N` is odd. -/
def sgn (N r : ℕ) : ℝ := sgnH (N / 2) r

theorem abs_sgn_le (N r : ℕ) : |sgn N r| ≤ 1 := by
  unfold sgn sgnH; split_ifs <;> norm_num

private theorem sum_range_sgnH (h e : ℕ) (F : ℝ → ℝ) :
    ∑ r ∈ range (h + h + e), F (sgnH h r) = h * F 1 + h * F (-1) + e * F 0 := by
  rw [Finset.sum_range_add, Finset.sum_range_add]
  have h1 : ∑ x ∈ range h, F (sgnH h x) = h * F 1 := by
    rw [Finset.sum_congr rfl (g := fun _ => F 1) fun x hx => by
      rw [Finset.mem_range] at hx; simp [sgnH, hx]]
    simp
  have h2 : ∑ x ∈ range h, F (sgnH h (h + x)) = h * F (-1) := by
    rw [Finset.sum_congr rfl (g := fun _ => F (-1)) fun x hx => by
      rw [Finset.mem_range] at hx
      have a : ¬ h + x < h := by omega
      have b : h + x < 2 * h := by omega
      simp [sgnH, a, b]]
    simp
  have h3 : ∑ x ∈ range e, F (sgnH h (h + h + x)) = e * F 0 := by
    rw [Finset.sum_congr rfl (g := fun _ => F 0) fun x _ => by
      have a : ¬ h + h + x < h := by omega
      have b : ¬ h + h + x < 2 * h := by omega
      simp [sgnH, a, b]]
    simp
  rw [h1, h2, h3]

/-- Counting identity: `∑_{r < N} F (sgn N r) = ⌊N/2⌋ F 1 + ⌊N/2⌋ F (-1) + (N mod 2) F 0`. -/
theorem sum_range_sgn (N : ℕ) (F : ℝ → ℝ) :
    ∑ r ∈ range N, F (sgn N r) =
      ((N / 2 : ℕ) : ℝ) * F 1 + ((N / 2 : ℕ) : ℝ) * F (-1) + ((N % 2 : ℕ) : ℝ) * F 0 := by
  have hN : N / 2 + N / 2 + N % 2 = N := by omega
  have h := sum_range_sgnH (N / 2) (N % 2) F
  rw [hN] at h
  exact h

/-- The sign pattern sums to zero. -/
theorem sum_range_sgn_zero (N : ℕ) : ∑ r ∈ range N, sgn N r = 0 := by
  have h := sum_range_sgn N id
  simp only [id] at h
  rw [h]; ring

/-- The cosh factor `(N mod 2) + 2 ⌊N/2⌋ cosh r`. -/
def coshFactor (N : ℕ) (r : ℝ) : ℝ :=
  ((N % 2 : ℕ) : ℝ) + 2 * ((N / 2 : ℕ) : ℝ) * Real.cosh r

theorem coshFactor_nonneg (N : ℕ) (r : ℝ) : 0 ≤ coshFactor N r := by
  unfold coshFactor
  have := Real.cosh_pos r
  positivity

/-- `∑_{r < N} exp (sgn N r · a) = coshFactor N a`. -/
theorem sum_range_exp_sgn (N : ℕ) (a : ℝ) :
    ∑ r ∈ range N, Real.exp (sgn N r * a) = coshFactor N a := by
  have h := sum_range_sgn N fun s => Real.exp (s * a)
  simp only at h
  rw [h, coshFactor, Real.cosh_eq]
  simp only [one_mul, neg_one_mul, zero_mul, Real.exp_zero]
  ring

/-! ## (1) Vector attainment for every block size -/

section Keys

variable {d : ℕ}

/-- The key `c + σ (ρ/‖q‖) q`: `σ = ±1` gives the two extremal keys, `σ = 0` the centre. -/
def emKey (q c : Vec d) (ρ σ : ℝ) : Vec d := c + σ • ((ρ / ‖q‖) • q)

theorem inner_emKey (q c : Vec d) (ρ σ : ℝ) :
    inner ℝ q (emKey q c ρ σ) = inner ℝ q c + σ * (‖q‖ * ρ) := by
  unfold emKey
  rw [inner_add_right, inner_smul_right, inner_smul_right, real_inner_self_eq_norm_sq]
  by_cases hq : ‖q‖ = 0
  · simp [hq]
  · field_simp

theorem norm_emKey_sub (q c : Vec d) {ρ σ : ℝ} (hρ : 0 ≤ ρ) (hσ : |σ| ≤ 1) :
    ‖emKey q c ρ σ - c‖ ≤ ρ := by
  unfold emKey
  rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs]
  have hv : ‖(ρ / ‖q‖) • q‖ ≤ ρ := by
    have := TauGap.MassStop.ballMaximizer_mem q c hρ
    unfold TauGap.MassStop.ballMaximizer at this
    rwa [add_sub_cancel_left] at this
  calc |σ| * ‖(ρ / ‖q‖) • q‖ ≤ 1 * ρ :=
        mul_le_mul hσ hv (norm_nonneg _) zero_le_one
    _ = ρ := one_mul ρ

/-- **Attainment of the exact-mean bound, vectors, every block size `m`.**  The keys
`c + sgn(m, t) (ρ/‖q‖) q` (`⌊m/2⌋` keys on each side and, for odd `m`, one key at `c`)
have exact mean `c`, lie within `ρ` of `c`, and attain the bound of
`TauGap.PriceWindow.sum_exp_inner_le_exact_mean` with equality:
`∑ exp (⟨q, K_t⟩ / τ) = exp (⟨q, c⟩ / τ) · ((m mod 2) + 2 ⌊m/2⌋ cosh (‖q‖ ρ / τ))`.
No hypothesis on `q` or `τ` is needed (for `q = 0` all keys are at `c`). -/
theorem exact_mean_vector_attained (m : ℕ) (q c : Vec d) {ρ : ℝ} (hρ : 0 ≤ ρ) (τ : ℝ) :
    ∑ t : Fin m, emKey q c ρ (sgn m t) = (m : ℝ) • c ∧
    (∀ t : Fin m, ‖emKey q c ρ (sgn m t) - c‖ ≤ ρ) ∧
    ∑ t : Fin m, Real.exp (inner ℝ q (emKey q c ρ (sgn m t)) / τ) =
      Real.exp (inner ℝ q c / τ) * coshFactor m (‖q‖ * ρ / τ) := by
  refine ⟨?_, fun t => norm_emKey_sub q c hρ (abs_sgn_le _ _), ?_⟩
  · simp only [emKey]
    rw [Finset.sum_add_distrib, ← Finset.sum_smul,
      Fin.sum_univ_eq_sum_range (fun r => sgn m r), sum_range_sgn_zero, zero_smul, add_zero,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ]
  · have he : ∀ t : Fin m, Real.exp (inner ℝ q (emKey q c ρ (sgn m t)) / τ) =
        Real.exp (inner ℝ q c / τ) * Real.exp (sgn m t * (‖q‖ * ρ / τ)) := by
      intro t
      rw [inner_emKey, ← Real.exp_add]
      congr 1; ring
    rw [Finset.sum_congr rfl fun t _ => he t, ← Finset.mul_sum,
      Fin.sum_univ_eq_sum_range (fun r => Real.exp (sgn m r * (‖q‖ * ρ / τ))),
      sum_range_exp_sgn]

/-- **Attainment, vectors, odd `m = 2n + 1`, in the pairs-plus-centre form.**  For `q ≠ 0`,
`n` keys at `c + (ρ/‖q‖) q`, `n` at `c - (ρ/‖q‖) q` and one at `c` have exact mean `c`,
lie within `ρ` of `c`, and give
`∑ exp (⟨q, K_i⟩ / τ) = exp (⟨q, c⟩ / τ) · (2n cosh (‖q‖ ρ / τ) + 1)`, which is the bound of
`sum_exp_inner_le_exact_mean` for `m = 2n + 1` (`(m mod 2) = 1`, `⌊m/2⌋ = n`). -/
theorem exact_mean_vector_attained_odd {q : Vec d} (hq : q ≠ 0) (c : Vec d)
    {ρ : ℝ} (hρ : 0 ≤ ρ) (τ : ℝ) (n : ℕ) :
    let K : Option (Fin n × Bool) → Vec d := fun p =>
      match p with
      | none => c
      | some p => if p.2 then c + (ρ / ‖q‖) • q else c - (ρ / ‖q‖) • q
    ∑ p, K p = ((2 * n + 1 : ℕ) : ℝ) • c ∧
    (∀ p, ‖K p - c‖ ≤ ρ) ∧
    ∑ p, Real.exp (inner ℝ q (K p) / τ) =
      Real.exp (inner ℝ q c / τ) * ((2 * n : ℝ) * Real.cosh (‖q‖ * ρ / τ) + 1) := by
  intro K
  have h := TauGap.PriceWindow.exact_mean_vector_attained_even hq c hρ τ n
  simp only at h
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨?_, ?_, ?_⟩
  · rw [Fintype.sum_option]
    simp only [K]
    rw [h1, add_comm, Nat.cast_succ, add_smul, one_smul, add_comm]
  · intro p
    cases p with
    | none => simp [K, hρ]
    | some p => simp only [K]; exact (h2 p).le
  · rw [Fintype.sum_option]
    simp only [K]
    rw [h3]; ring

end Keys

/-! ## (2) The exact-mean summary class in the safe-prefix framework -/

section Class

open TauGap.MassStop

variable {n k d : ℕ}

/-- Key arrays consistent with exact-mean summaries: block `j`'s keys have mean exactly
`c j` (`∑_{b i = j} K i = |block j| • c j`) and lie within `ρ j` of `c j`. -/
def ExactMeanClass (b : Fin n → Fin k) (c : Fin k → Vec d) (ρ : Fin k → ℝ)
    (K : Fin n → Vec d) : Prop :=
  (∀ j, ∑ i ∈ univ.filter (fun i => b i = j), K i = (blockCount b j : ℝ) • c j) ∧
  ∀ i, ‖K i - c (b i)‖ ≤ ρ (b i)

/-- The cosh bound on the unfetched mass:
`U S = ∑_{j ∉ S} exp ⟨q, c_j⟩ · ((n_j mod 2) + 2 ⌊n_j/2⌋ cosh (‖q‖ ρ_j))`, `n_j = |block j|`.
(The temperature is absorbed in the query: use `q / τ`.) -/
def exactMeanBound (q : Vec d) (b : Fin n → Fin k) (c : Fin k → Vec d) (ρ : Fin k → ℝ)
    (S : Finset (Fin k)) : ℝ :=
  ∑ j ∈ Sᶜ, Real.exp (inner ℝ q (c j)) * coshFactor (blockCount b j) (‖q‖ * ρ j)

theorem exactMeanBound_nonneg (q : Vec d) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (S : Finset (Fin k)) : 0 ≤ exactMeanBound q b c ρ S :=
  Finset.sum_nonneg fun _ _ => mul_nonneg (Real.exp_pos _).le (coshFactor_nonneg _ _)

/-- Sum over the unfetched tokens, grouped by unfetched block. -/
private theorem sum_compl_tok_fiberwise (b : Fin n → Fin k) (S : Finset (Fin k))
    (f : Fin n → ℝ) :
    ∑ i ∈ (tok b S)ᶜ, f i = ∑ j ∈ Sᶜ, ∑ i ∈ univ.filter (fun i => b i = j), f i := by
  rw [← Finset.sum_fiberwise_of_maps_to (s := (tok b S)ᶜ) (t := Sᶜ) (g := b)
    (fun i hi => by simpa [mem_tok] using hi)]
  refine Finset.sum_congr rfl fun j hj => ?_
  refine Finset.sum_congr ?_ fun _ _ => rfl
  ext i
  simp only [Finset.mem_filter, Finset.mem_compl, mem_tok, Finset.mem_univ, true_and]
  constructor
  · exact fun h => h.2
  · intro h
    exact ⟨by rw [h]; simpa using hj, h⟩

/-- **The cosh bound is sound** on the exact-mean class (nonnegative radii). -/
theorem exactMeanBound_sound (q : Vec d) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (hρ : ∀ j, 0 ≤ ρ j) :
    BoundSound q b (exactMeanBound q b c ρ) (ExactMeanClass b c ρ) := by
  intro K S hK
  unfold unfetchedMass exactMeanBound
  rw [sum_compl_tok_fiberwise]
  refine Finset.sum_le_sum fun j _ => ?_
  have h := TauGap.PriceWindow.sum_exp_inner_le_exact_mean (univ.filter fun i => b i = j) K q
    (c j) 1 (hρ j) (hK.1 j) (fun i hi => by
      have := hK.2 i
      rwa [(Finset.mem_filter.1 hi).2] at this)
  simp only [div_one] at h
  unfold score coshFactor blockCount
  exact h

/-- Enumeration of the tokens of block `j`. -/
def blockEquiv (b : Fin n → Fin k) (j : Fin k) : {i // b i = j} ≃ Fin (blockCount b j) :=
  (Fintype.equivFin _).trans (finCongr (by rw [blockCount, Fintype.card_subtype]))

/-- Position of token `i` inside its block. -/
def blockRank (b : Fin n → Fin k) (i : Fin n) : ℕ := (blockEquiv b (b i) ⟨i, rfl⟩ : ℕ)

private theorem blockRank_eq (b : Fin n → Fin k) (j : Fin k) (x : {i // b i = j}) :
    blockRank b x.1 = (blockEquiv b j x : ℕ) := by
  obtain ⟨i, rfl⟩ := x
  rfl

/-- A block sum of a function of the rank is a sum over `range |block j|`. -/
theorem sum_block_rank (b : Fin n → Fin k) (j : Fin k) (G : ℕ → ℝ) :
    ∑ i ∈ univ.filter (fun i => b i = j), G (blockRank b i) =
      ∑ r ∈ range (blockCount b j), G r := by
  rw [Finset.sum_subtype (univ.filter fun i => b i = j) (p := fun i => b i = j) (by simp)]
  rw [Finset.sum_congr rfl fun x _ => by rw [blockRank_eq b j x]]
  rw [← Fin.sum_univ_eq_sum_range]
  exact Equiv.sum_comp (blockEquiv b j) (fun r : Fin (blockCount b j) => G r)

/-- The extremal variant of `K`: fetched blocks unchanged; every unfetched block `j`
replaced by `⌊n_j/2⌋` keys at `c_j + (ρ_j/‖q‖) q`, as many at `c_j - (ρ_j/‖q‖) q`, and one
at `c_j` if `n_j` is odd. -/
def extremalVariant (q : Vec d) (b : Fin n → Fin k) (c : Fin k → Vec d) (ρ : Fin k → ℝ)
    (K : Fin n → Vec d) (S : Finset (Fin k)) : Fin n → Vec d := fun i =>
  if b i ∈ S then K i else emKey q (c (b i)) (ρ (b i)) (sgn (blockCount b (b i)) (blockRank b i))

/-- **The cosh bound is attained** on the exact-mean class: the extremal variant stays in
the class (block means preserved), agrees on the fetched blocks, and its unfetched mass
equals `exactMeanBound`. -/
theorem exactMeanBound_attained (q : Vec d) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (hρ : ∀ j, 0 ≤ ρ j) :
    BoundAttained q b (exactMeanBound q b c ρ) (ExactMeanClass b c ρ) := by
  classical
  intro K S hK
  refine ⟨extremalVariant q b c ρ K S, ⟨?_, ?_⟩, ?_, ?_⟩
  · intro j
    by_cases hj : j ∈ S
    · rw [← hK.1 j]
      refine Finset.sum_congr rfl fun i hi => ?_
      have hbi : b i = j := (Finset.mem_filter.1 hi).2
      simp [extremalVariant, hbi, hj]
    · have hterm : ∀ i ∈ univ.filter (fun i => b i = j), extremalVariant q b c ρ K S i =
          c j + sgn (blockCount b j) (blockRank b i) • ((ρ j / ‖q‖) • q) := by
        intro i hi
        have hbi : b i = j := (Finset.mem_filter.1 hi).2
        simp [extremalVariant, hbi, hj, emKey]
      rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib, ← Finset.sum_smul,
        sum_block_rank b j (fun r => sgn (blockCount b j) r), sum_range_sgn_zero, zero_smul,
        add_zero, Finset.sum_const, ← Nat.cast_smul_eq_nsmul ℝ]
      rfl
  · intro i
    by_cases hi : b i ∈ S
    · simpa [extremalVariant, hi] using hK.2 i
    · simpa [extremalVariant, hi] using norm_emKey_sub q (c (b i)) (hρ (b i)) (abs_sgn_le _ _)
  · intro i hi
    simp [extremalVariant, hi]
  · unfold unfetchedMass exactMeanBound
    rw [sum_compl_tok_fiberwise]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hjS : j ∉ S := by simpa using hj
    have hterm : ∀ i ∈ univ.filter (fun i => b i = j),
        Real.exp (score q (extremalVariant q b c ρ K S) i) =
          Real.exp (inner ℝ q (c j)) *
            Real.exp (sgn (blockCount b j) (blockRank b i) * (‖q‖ * ρ j)) := by
      intro i hi
      have hbi : b i = j := (Finset.mem_filter.1 hi).2
      simp only [score, extremalVariant, hbi, hjS, if_false, inner_emKey, Real.exp_add]
    rw [Finset.sum_congr rfl hterm, ← Finset.mul_sum,
      sum_block_rank b j (fun r => Real.exp (sgn (blockCount b j) r * (‖q‖ * ρ j))),
      sum_range_exp_sgn]

/-- **Instance optimality of the exact-mean safe-prefix mass stop (fixed order).**  With
exact-mean summaries (means `c`, nonnegative radii `ρ`, block counts) and the cosh bound
`exactMeanBound`, any rule sound on the exact-mean class that visits the blocks in the
same order and stops after `r` steps (with some token fetched) makes at least as many
steps as the cosh safe-prefix stop.  That stop is itself sound on the class
(`exactMeanSafeRule`). -/
theorem exactmean_safe_prefix_mass_stop_instance_optimal {q : Vec d} {b : Fin n → Fin k}
    {ε : ℝ} {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j)
    (R : MassRuleOn q b ε (ExactMeanClass b c ρ)) (rank : Fin k → ℕ) {K : Fin n → Vec d}
    (hK : ExactMeanClass b c ρ K) {r : ℕ} (hS : (tok b (prefixBlocks rank r)).Nonempty)
    (hstop : R.stop K (prefixBlocks rank r)) :
    safeStopIndex q b ε (exactMeanBound q b c ρ) rank K ≤ r :=
  safe_prefix_mass_stop_instance_optimal R (exactMeanBound_attained q b c ρ hρ) rank hK hS
    hstop

/-- The cosh safe-prefix stop as a sound rule on the exact-mean class. -/
def exactMeanSafeRule (q : Vec d) (b : Fin n → Fin k) (ε : ℝ) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (hρ : ∀ j, 0 ≤ ρ j) : MassRuleOn q b ε (ExactMeanClass b c ρ) :=
  safeMassRule q b ε (exactMeanBound q b c ρ) (ExactMeanClass b c ρ)
    (exactMeanBound_nonneg q b c ρ) (exactMeanBound_sound q b c ρ hρ)

end Class

/-! ## (3) The price of certainty under exact means -/

section Price

open TauGap.MassPrice (Cache fetchTV blockMass unfetchedFrac AgreeOn topKey
  fetchTV_eq_unfetchedFrac fetchTV_empty blockMass_pos oracleValue twinThreshold)
open TauGap.PriceWindow (oracleX twinX windowPoly windowRoot window_nonempty_iff_x)

variable {d k m : ℕ}

/-- The cache is consistent with exact-mean summaries: block `j` has mean exactly `c j`,
its keys lie within `ρ j` of `c j`, and the radius is attained. -/
def ExactConsistent (c : Fin k → Vec d) (ρ : Fin k → ℝ) (D : Cache d k m) : Prop :=
  (∀ j, ∑ t, D j t = (m : ℝ) • c j) ∧ (∀ j t, ‖D j t - c j‖ ≤ ρ j) ∧
    ∀ j, ∃ t, ‖D j t - c j‖ = ρ j

/-- A certificate that knows the exact-mean summaries (means `c`, exact radii `ρ`,
count `m`) and the keys of the fetched blocks, and that is sound on every cache
consistent with those summaries. -/
structure EMCertificate (q : Vec d) (τ : ℝ) (c : Fin k → Vec d) (ρ : Fin k → ℝ) (ε : ℝ)
    (m : ℕ) where
  declare : Cache d k m → Finset (Fin k) → Prop
  agree : ∀ D D' S, ExactConsistent c ρ D → ExactConsistent c ρ D' → AgreeOn D D' S →
    declare D S → declare D' S
  sound : ∀ D S, ExactConsistent c ρ D → declare D S → fetchTV q τ D S ≤ ε

/-- `n` keys at `v` followed by `n` keys at `-v`. -/
def pairBlock (v : Vec d) (n : ℕ) : Fin (2 * n) → Vec d := fun t => if t.val < n then v else -v

theorem sum_pairBlock {β : Type*} [AddCommMonoid β] (v : Vec d) (n : ℕ) (G : Vec d → β) :
    ∑ t : Fin (2 * n), G (pairBlock v n t) = n • G v + n • G (-v) := by
  have h := Fin.sum_univ_eq_sum_range (fun r => G (if r < n then v else -v)) (2 * n)
  simp only [pairBlock]
  have h1 : ∑ x ∈ range n, G (if x < n then v else -v) = n • G v := by
    rw [Finset.sum_congr rfl (g := fun _ => G v) fun x hx => by
      rw [Finset.mem_range] at hx; simp [hx]]
    simp
  have h2 : ∑ x ∈ range n, G (if n + x < n then v else -v) = n • G (-v) := by
    rw [Finset.sum_congr rfl (g := fun _ => G (-v)) fun x _ => by simp]
    simp
  rw [h, two_mul, Finset.sum_range_add, h1, h2]

/-- The exact-mean twin family: blocks satisfying `P` are `±ρ q/‖q‖` pairs (mass
`2n cosh (‖q‖ρ/τ)`, the maximum for mean `0`), the others are `±ρ w` pairs with `w ⊥ q`
(mass `2n`, the minimum for mean `0`).  All blocks have mean `0` and radius `ρ`. -/
noncomputable def emCache (q w : Vec d) (ρ : ℝ) (n : ℕ) (P : Fin k → Prop) [DecidablePred P] :
    Cache d k (2 * n) :=
  fun j => if P j then pairBlock (topKey q ρ) n else pairBlock (ρ • w) n

/-- The exact-mean instance: block `0` high, all other blocks low. -/
noncomputable def emBase (q w : Vec d) (ρ : ℝ) (n : ℕ) : Cache d k (2 * n) :=
  emCache q w ρ n fun j => j.val = 0

private theorem inner_topKey' {q : Vec d} (hq : q ≠ 0) (ρ : ℝ) :
    inner ℝ q (topKey q ρ) = ‖q‖ * ρ := by
  have hn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
  simp only [topKey, inner_smul_right, real_inner_self_eq_norm_sq]
  field_simp

private theorem norm_topKey' {q : Vec d} (hq : q ≠ 0) {ρ : ℝ} (hρ : 0 ≤ ρ) :
    ‖topKey q ρ‖ = ρ := by
  have hn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
  simp only [topKey, norm_smul, norm_inv, Real.norm_eq_abs, abs_norm, abs_of_nonneg hρ]
  field_simp

theorem emCache_consistent {q w : Vec d} (hq : q ≠ 0) (hw : ‖w‖ = 1) {ρ : ℝ} (hρ : 0 ≤ ρ)
    {n : ℕ} (hn : 0 < n) (P : Fin k → Prop) [DecidablePred P] :
    ExactConsistent (fun _ => 0) (fun _ => ρ) (emCache q w ρ n P) := by
  have hnorm : ∀ j (t : Fin (2 * n)), ‖emCache q w ρ n P j t - 0‖ = ρ := by
    intro j t
    have h1 : ‖ρ • w‖ = ρ := by rw [norm_smul, hw, Real.norm_eq_abs, abs_of_nonneg hρ, mul_one]
    by_cases hj : P j <;> by_cases ht : t.val < n <;>
      simp [emCache, pairBlock, hj, ht, norm_topKey' hq hρ, h1]
  refine ⟨fun j => ?_, fun j t => (hnorm j t).le, fun j => ⟨⟨0, by omega⟩, hnorm j _⟩⟩
  by_cases hj : P j
  · simp only [emCache, hj, if_true]
    have h := sum_pairBlock (topKey q ρ) n id
    simp only [id] at h
    rw [h]; simp
  · simp only [emCache, hj, if_false]
    have h := sum_pairBlock (ρ • w) n id
    simp only [id] at h
    rw [h]; simp

/-- Exact block masses of the twin family. -/
private theorem blockMass_emCache {q w : Vec d} (hq : q ≠ 0) (hqw : inner ℝ q w = 0)
    (ρ τ : ℝ) (n : ℕ) (P : Fin k → Prop) [DecidablePred P] (j : Fin k) :
    blockMass q τ (emCache q w ρ n P) j =
      if P j then ((2 * n : ℕ) : ℝ) * Real.cosh (‖q‖ * ρ / τ) else ((2 * n : ℕ) : ℝ) := by
  unfold blockMass
  by_cases hj : P j
  · simp only [emCache, hj, if_true]
    rw [sum_pairBlock (topKey q ρ) n fun v => Real.exp (inner ℝ q v / τ)]
    simp only [inner_neg_right, inner_topKey' hq, nsmul_eq_mul, Real.cosh_eq, neg_div]
    push_cast; ring
  · simp only [emCache, hj, if_false]
    rw [sum_pairBlock (ρ • w) n fun v => Real.exp (inner ℝ q v / τ)]
    simp only [inner_neg_right, inner_smul_right, hqw, nsmul_eq_mul]
    push_cast; simp; ring

/-- Sum over `univ.erase a` of a function constant off `a`. -/
private theorem sum_erase_const (f : Fin k → ℝ) (a : Fin k) (b : ℝ)
    (h : ∀ i, i ≠ a → f i = b) :
    ∑ i ∈ univ.erase a, f i = ((k : ℝ) - 1) * b := by
  rw [Finset.sum_congr rfl fun i hi => h i (Finset.ne_of_mem_erase hi), Finset.sum_const,
    Finset.card_erase_of_mem (Finset.mem_univ a), Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  have : 1 ≤ k := Nat.one_le_iff_ne_zero.mpr (by rintro rfl; exact a.elim0)
  rw [Nat.cast_sub this, Nat.cast_one]

/-- Sum of a function equal to `fa` at `a`, `fb` at `b ≠ a`, and `c` elsewhere. -/
private theorem sum_two_point (f : Fin k → ℝ) {a b : Fin k} (hab : b ≠ a) (fa fb c : ℝ)
    (ha : f a = fa) (hb : f b = fb) (h : ∀ i, i ≠ a → i ≠ b → f i = c) :
    ∑ i, f i = fa + fb + ((k : ℝ) - 2) * c := by
  have hb' : b ∈ univ.erase a := Finset.mem_erase.mpr ⟨hab, Finset.mem_univ b⟩
  have hk : 2 ≤ k := by
    have := Finset.card_le_univ ({a, b} : Finset (Fin k))
    rw [Finset.card_pair hab.symm, Fintype.card_fin] at this
    exact this
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a), ← Finset.add_sum_erase _ _ hb',
    Finset.sum_congr rfl fun i hi => h i (Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hi))
      (Finset.ne_of_mem_erase hi),
    Finset.sum_const, Finset.card_erase_of_mem hb',
    Finset.card_erase_of_mem (Finset.mem_univ a), Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, ha, hb]
  rw [Nat.sub_sub, Nat.cast_sub (show 1 + 1 ≤ k by omega)]
  push_cast
  ring

/-- `y = sech (‖q‖ ρ / τ) = 1 / cosh (‖q‖ ρ / τ)`, the exact-mean analogue of
`x = exp (-2 ‖q‖ ρ / τ)`. -/
noncomputable def emX (q : Vec d) (ρ τ : ℝ) : ℝ := (Real.cosh (‖q‖ * ρ / τ))⁻¹

/-- The exact-mean one-block oracle value `(k-1) y / (1 + (k-1) y)`, `y = sech (‖q‖ρ/τ)`;
equivalently `(k-1) / (cosh (‖q‖ρ/τ) + k - 1)`. -/
noncomputable def emOracle (k : ℕ) (q : Vec d) (ρ τ : ℝ) : ℝ := oracleX k (emX q ρ τ)

/-- The exact-mean twin threshold `1 / (2 + (k-2) y)`, `y = sech (‖q‖ρ/τ)`;
equivalently `cosh / (2 cosh + k - 2)`. -/
noncomputable def emTwin (k : ℕ) (q : Vec d) (ρ τ : ℝ) : ℝ := twinX k (emX q ρ τ)

theorem emX_pos (q : Vec d) (ρ τ : ℝ) : 0 < emX q ρ τ := inv_pos.2 (Real.cosh_pos _)

theorem emX_le_one (q : Vec d) (ρ τ : ℝ) : emX q ρ τ ≤ 1 :=
  inv_le_one_of_one_le₀ (Real.one_le_cosh _)

theorem cosh_mul_emX (q : Vec d) (ρ τ : ℝ) : Real.cosh (‖q‖ * ρ / τ) * emX q ρ τ = 1 :=
  mul_inv_cancel₀ (Real.cosh_pos _).ne'

private theorem blockMass_emCache' {q w : Vec d} (hq : q ≠ 0) (hqw : inner ℝ q w = 0)
    (ρ τ : ℝ) (n : ℕ) (P : Fin k → Prop) [DecidablePred P] (j : Fin k) :
    blockMass q τ (emCache q w ρ n P) j =
      if P j then ((2 * n : ℕ) : ℝ) * Real.cosh (‖q‖ * ρ / τ)
      else ((2 * n : ℕ) : ℝ) * (Real.cosh (‖q‖ * ρ / τ) * emX q ρ τ) := by
  rw [blockMass_emCache hq hqw, cosh_mul_emX, mul_one]

/-- **Twin bound (exact means).**  If block `j` is unfetched, the twin with block `j`
also high has unfetched fraction at least `1 / (2 + (k-2) y)`. -/
private theorem em_twin_frac_ge {q w : Vec d} (hq : q ≠ 0) (hqw : inner ℝ q w = 0)
    {ρ τ : ℝ} (hk : 2 ≤ k) {n : ℕ} (hn : 0 < n) {S : Finset (Fin k)} {j : Fin k}
    (hj : j ∉ S) :
    emTwin k q ρ τ ≤ unfetchedFrac q τ (emCache q w ρ n fun i => i.val = 0 ∨ i = j) S := by
  set A := Real.cosh (‖q‖ * ρ / τ) with hA
  set x := emX q ρ τ with hx
  have hApos : 0 < A := Real.cosh_pos _
  have hxpos : 0 < x := emX_pos q ρ τ
  have hx1 : x ≤ 1 := emX_le_one q ρ τ
  set M : ℝ := ((2 * n : ℕ) : ℝ) with hM
  have hmpos : (0 : ℝ) < M := by rw [hM]; exact_mod_cast (show 0 < 2 * n by omega)
  set D := emCache q w ρ n fun i : Fin k => i.val = 0 ∨ i = j
  have hBM : ∀ i, blockMass q τ D i =
      if (i.val = 0 ∨ i = j) then M * A else M * (A * x) := fun i =>
    blockMass_emCache' hq hqw ρ τ n _ i
  have hpos : ∀ i, 0 < blockMass q τ D i := blockMass_pos q τ D (by omega)
  set a : Fin k := ⟨0, by omega⟩
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have htot : ∑ i, blockMass q τ D i ≤ M * A * (2 + ((k : ℝ) - 2) * x) := by
    by_cases hja : j = a
    · have h := sum_erase_const (blockMass q τ D) a (M * (A * x))
        (by
          intro i hi
          rw [hBM]
          have : ¬ (i.val = 0 ∨ i = j) := by
            rintro (h | h)
            · exact hi (Fin.ext h)
            · exact hi (h.trans hja)
          simp [this])
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a), h, hBM]
      simp only [show a.val = 0 from rfl, true_or, if_true]
      nlinarith [mul_nonneg (mul_pos hmpos hApos).le (sub_nonneg.mpr hx1)]
    · have h := sum_two_point (blockMass q τ D) hja (M * A) (M * A)
        (M * (A * x)) (by rw [hBM]; simp [a]) (by rw [hBM]; simp)
        (by
          intro i hia hij
          rw [hBM]
          have : ¬ (i.val = 0 ∨ i = j) := by
            rintro (h | h)
            · exact hia (Fin.ext h)
            · exact hij h
          simp [this])
      rw [h]
      nlinarith
  have hjU : M * A ≤ ∑ i ∈ Sᶜ, blockMass q τ D i := by
    have := Finset.single_le_sum (fun i _ => (hpos i).le) (Finset.mem_compl.mpr hj)
    rw [hBM] at this
    simpa using this
  have htotpos : 0 < ∑ i, blockMass q τ D i :=
    Finset.sum_pos (fun i _ => hpos i) ⟨a, Finset.mem_univ _⟩
  have hden : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  unfold emTwin twinX unfetchedFrac
  rw [← hx, div_le_div_iff₀ hden htotpos]
  calc 1 * ∑ i, blockMass q τ D i ≤ M * A * (2 + ((k : ℝ) - 2) * x) := by
        rw [one_mul]; exact htot
    _ ≤ (∑ i ∈ Sᶜ, blockMass q τ D i) * (2 + ((k : ℝ) - 2) * x) :=
        mul_le_mul_of_nonneg_right hjU hden.le

private theorem emTwin_le_half {q : Vec d} {ρ τ : ℝ} (hk : 2 ≤ k) :
    emTwin k q ρ τ ≤ 1 / 2 := by
  unfold emTwin twinX
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  apply one_div_le_one_div_of_le (by norm_num)
  nlinarith [emX_pos q ρ τ]

/-- **Price of certainty under exact means.**  Let `k ≥ 2` blocks of `m = 2n ≥ 2` keys
share the exact-mean summary (mean `0`, exact radius `ρ ≥ 0`), let `q ≠ 0`, let `w` be a
unit vector orthogonal to `q` (this needs dimension `d ≥ 2`), and let
`ε < 1 / (2 + (k-2) sech (‖q‖ρ/τ))`.  Then every sound exact-mean certificate declares on
`emBase` only after fetching all `k` blocks.  No sign condition on `τ` is used. -/
theorem exactmean_price_of_certainty {q w : Vec d} (hq : q ≠ 0) (hw : ‖w‖ = 1)
    (hqw : inner ℝ q w = 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) {n : ℕ} (hn : 0 < n) (hρ : 0 ≤ ρ)
    (hε : ε < emTwin k q ρ τ)
    (C : EMCertificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε (2 * n))
    {S : Finset (Fin k)} (hS : C.declare (emBase q w ρ n) S) : S = univ := by
  by_contra hne
  obtain ⟨j, hj⟩ : ∃ j, j ∉ S := by
    by_contra h
    push_neg at h
    exact hne (Finset.eq_univ_iff_forall.mpr h)
  set D' := emCache (k := k) q w ρ n fun i => i.val = 0 ∨ i = j
  have hagree : AgreeOn (emBase (k := k) q w ρ n) D' S := by
    intro i hi
    have hij : i ≠ j := fun h => hj (h ▸ hi)
    simp [emBase, D', emCache, hij]
  have hD' := C.agree _ _ S (emCache_consistent hq hw hρ hn _)
    (emCache_consistent hq hw hρ hn _) hagree hS
  have hsound := C.sound D' S (emCache_consistent hq hw hρ hn _) hD'
  rcases S.eq_empty_or_nonempty with hSe | hSne
  · rw [hSe, fetchTV_empty q τ D' (by omega) (by omega)] at hsound
    have := emTwin_le_half (q := q) (ρ := ρ) (τ := τ) hk
    linarith
  · rw [fetchTV_eq_unfetchedFrac q τ D' (by omega) hSne] at hsound
    have := em_twin_frac_ge hq hqw hk hn hj (w := w) (ρ := ρ) (τ := τ)
    linarith

/-- Fetching block `0` of `emBase` alone gives `TV = (k-1) y / (1 + (k-1) y)`,
`y = sech (‖q‖ρ/τ)`. -/
theorem emBase_fetchTV_first {q w : Vec d} (hq : q ≠ 0) (hqw : inner ℝ q w = 0) (ρ τ : ℝ)
    (hk : 1 ≤ k) {n : ℕ} (hn : 0 < n) :
    fetchTV q τ (emBase (k := k) q w ρ n) {⟨0, hk⟩} = emOracle k q ρ τ := by
  set a : Fin k := ⟨0, hk⟩
  set A := Real.cosh (‖q‖ * ρ / τ)
  set x := emX q ρ τ with hx
  have hApos : 0 < A := Real.cosh_pos _
  have hxpos : 0 < x := emX_pos q ρ τ
  set M : ℝ := ((2 * n : ℕ) : ℝ) with hM
  have hmpos : (0 : ℝ) < M := by rw [hM]; exact_mod_cast (show 0 < 2 * n by omega)
  set D := emBase (k := k) q w ρ n
  have hBM : ∀ i, blockMass q τ D i = if i.val = 0 then M * A else M * (A * x) := fun i =>
    blockMass_emCache' hq hqw ρ τ n _ i
  have hrest : ∀ i, i ≠ a → blockMass q τ D i = M * (A * x) := by
    intro i hi
    rw [hBM]
    have : ¬ i.val = 0 := fun h => hi (Fin.ext h)
    simp [this]
  have hU := sum_erase_const (blockMass q τ D) a _ hrest
  have h0 : blockMass q τ D a = M * A := by rw [hBM]; simp [a]
  rw [fetchTV_eq_unfetchedFrac q τ D (by omega) (Finset.singleton_nonempty a)]
  unfold unfetchedFrac emOracle oracleX
  rw [Finset.compl_singleton, hU, ← Finset.add_sum_erase _ _ (Finset.mem_univ a), hU, h0, ← hx]
  have hk1 : (0 : ℝ) ≤ (k : ℝ) - 1 := by
    have : (1 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have hden : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  field_simp

/-- **Headline (exact means).**  For `k ≥ 2`, `m = 2n ≥ 2`, `q ≠ 0`, a unit `w ⊥ q`,
`ρ ≥ 0`, write `y = sech (‖q‖ρ/τ)` and assume `(k-1) y / (1 + (k-1) y) ≤ ε < 1 / (2 + (k-2) y)`.
On `emBase` (all blocks with the same exact-mean summary: mean `0`, exact radius `ρ`,
count `2n`):
1. the cache is consistent with the exact-mean summaries;
2. the top-scoring key is in block `0`;
3. fetching block `0` alone gives `TV ≤ ε`;
4. every sound exact-mean certificate declares only after fetching all `k` blocks. -/
theorem exactmean_price_of_certainty_headline {q w : Vec d} (hq : q ≠ 0) (hw : ‖w‖ = 1)
    (hqw : inner ℝ q w = 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) {n : ℕ} (hn : 0 < n) (hρ : 0 ≤ ρ)
    (hlo : emOracle k q ρ τ ≤ ε) (hhi : ε < emTwin k q ρ τ) :
    ExactConsistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) (emBase (k := k) q w ρ n) ∧
    (∀ (j : Fin k) (t : Fin (2 * n)), inner ℝ q (emBase (k := k) q w ρ n j t) ≤
      inner ℝ q (emBase (k := k) q w ρ n ⟨0, by omega⟩ ⟨0, by omega⟩)) ∧
    fetchTV q τ (emBase (k := k) q w ρ n) {(⟨0, by omega⟩ : Fin k)} ≤ ε ∧
    ∀ C : EMCertificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε (2 * n),
      ∀ S : Finset (Fin k), C.declare (emBase q w ρ n) S → S = univ := by
  refine ⟨emCache_consistent hq hw hρ hn _, ?_, ?_, fun C S hS =>
    exactmean_price_of_certainty hq hw hqw hk hn hρ hhi C hS⟩
  · intro j t
    have h0 : 0 ≤ ‖q‖ * ρ := mul_nonneg (norm_nonneg _) hρ
    have hw0 : inner ℝ q (ρ • w) = 0 := by rw [inner_smul_right, hqw, mul_zero]
    by_cases hj : j.val = 0 <;> by_cases ht : t.val < n <;>
      simp [emBase, emCache, pairBlock, hj, ht, hn, inner_neg_right, inner_topKey' hq, hw0] <;>
      linarith
  · rw [emBase_fetchTV_first (k := k) hq hqw ρ τ (by omega) hn]; exact hlo

/-! ### The exact-mean window -/

/-- **Exact-mean window.**  For `k ≥ 2`, some `ε` satisfies
`emOracle ≤ ε < emTwin` iff `(k-1)(k-2) y² + (k-1) y - 1 < 0`, iff `y < windowRoot k`,
with `y = sech (‖q‖ ρ / τ)`: the ball window of `TauGap.PriceWindow` with
`x = exp (-2‖q‖ρ/τ)` replaced by `y`. -/
theorem exactmean_window_nonempty_iff (hk : 2 ≤ k) (q : Vec d) (ρ τ : ℝ) :
    ((∃ ε : ℝ, emOracle k q ρ τ ≤ ε ∧ ε < emTwin k q ρ τ) ↔ windowPoly k (emX q ρ τ) < 0) ∧
    ((∃ ε : ℝ, emOracle k q ρ τ ≤ ε ∧ ε < emTwin k q ρ τ) ↔ emX q ρ τ < windowRoot k) :=
  window_nonempty_iff_x hk (emX_pos q ρ τ).le

/-- `exp (-2a) ≤ sech a` for `a ≥ 0`. -/
theorem exp_neg_two_mul_le_sech {a : ℝ} (ha : 0 ≤ a) :
    Real.exp (-2 * a) ≤ (Real.cosh a)⁻¹ := by
  have h1 : Real.cosh a ≤ Real.exp (2 * a) := by
    rw [Real.cosh_eq]
    have e1 : Real.exp a ≤ Real.exp (2 * a) := Real.exp_le_exp.2 (by linarith)
    have e2 : Real.exp (-a) ≤ Real.exp (2 * a) := Real.exp_le_exp.2 (by linarith)
    linarith
  rw [show -2 * a = -(2 * a) by ring, Real.exp_neg]
  exact inv_anti₀ (Real.cosh_pos a) h1

/-- **The exact-mean window sits inside the ball window.**  For `k ≥ 2`, `ρ ≥ 0`, `τ > 0`:
`oracleValue ≤ emOracle` and `emTwin ≤ twinThreshold`.  Knowing exact means makes the
certificate's job easier, so the range of `ε` where certainty costs all `k` blocks
shrinks. -/
theorem exactmean_window_subset_ball (hk : 2 ≤ k) (q : Vec d) {ρ τ : ℝ} (hρ : 0 ≤ ρ)
    (hτ : 0 < τ) :
    oracleValue k q ρ τ ≤ emOracle k q ρ τ ∧ emTwin k q ρ τ ≤ twinThreshold k q ρ τ := by
  have ha : 0 ≤ ‖q‖ * ρ / τ := div_nonneg (mul_nonneg (norm_nonneg _) hρ) hτ.le
  have hxy : Real.exp (-2 * (‖q‖ * ρ) / τ) ≤ emX q ρ τ := by
    have := exp_neg_two_mul_le_sech ha
    rwa [show -2 * (‖q‖ * ρ / τ) = -2 * (‖q‖ * ρ) / τ by ring] at this
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ)
  set y := emX q ρ τ
  have hx0 : 0 < x := Real.exp_pos _
  have hk1 : (1 : ℝ) ≤ (k : ℝ) - 1 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  unfold oracleValue twinThreshold emOracle emTwin oracleX twinX
  constructor
  · rw [div_le_div_iff₀ (by nlinarith) (by nlinarith)]
    nlinarith
  · apply one_div_le_one_div_of_le (by nlinarith)
    nlinarith

/-- **The `τ → 0⁺` limit (exact means).**  If `‖q‖ ρ > 0` then `sech (‖q‖ρ/τ) → 0`, so
the exact-mean window `[emOracle, emTwin)` tends to `[0, 1/2)`, the same limit as the ball
window. -/
theorem exactmean_window_low_temperature (k : ℕ) {q : Vec d} {ρ : ℝ} (hqρ : 0 < ‖q‖ * ρ) :
    Tendsto (fun τ => emX q ρ τ) (𝓝[>] 0) (𝓝 0) ∧
    Tendsto (fun τ => emOracle k q ρ τ) (𝓝[>] 0) (𝓝 0) ∧
    Tendsto (fun τ => emTwin k q ρ τ) (𝓝[>] 0) (𝓝 (1 / 2)) := by
  have hf : Tendsto (fun τ : ℝ => ‖q‖ * ρ / τ) (𝓝[>] 0) atTop := by
    have := (tendsto_inv_nhdsGT_zero (𝕜 := ℝ)).const_mul_atTop hqρ
    simpa [div_eq_mul_inv] using this
  have hcosh : Tendsto Real.cosh atTop atTop := by
    refine tendsto_atTop_mono (fun t => ?_) (Real.tendsto_exp_atTop.atTop_div_const two_pos)
    rw [Real.cosh_eq]
    have := Real.exp_pos (-t)
    linarith
  have hlim : Tendsto (fun τ => emX q ρ τ) (𝓝[>] 0) (𝓝 0) :=
    (hcosh.comp hf).inv_tendsto_atTop
  have hO : Tendsto (fun x => oracleX k x) (𝓝 0) (𝓝 0) := by
    have := ((tendsto_const_nhds (x := (k : ℝ) - 1)).mul (tendsto_id (x := 𝓝 (0 : ℝ)))).div
      ((tendsto_const_nhds (x := (1 : ℝ))).add
        ((tendsto_const_nhds (x := (k : ℝ) - 1)).mul (tendsto_id (x := 𝓝 (0 : ℝ))))) (by simp)
    simpa [oracleX] using this
  have hT : Tendsto (fun x => twinX k x) (𝓝 0) (𝓝 (1 / 2)) := by
    have := ((tendsto_const_nhds (x := (2 : ℝ))).add
        ((tendsto_const_nhds (x := (k : ℝ) - 2)).mul (tendsto_id (x := 𝓝 (0 : ℝ))))).inv₀
      (by simp)
    simpa [twinX, one_div] using this
  exact ⟨hlim, hO.comp hlim, hT.comp hlim⟩

/-- **Low temperature (exact means).**  For `k ≥ 2`, `m = 2n ≥ 2`, `q ≠ 0`, a unit
`w ⊥ q`, `ρ > 0` and `0 < ε < 1/2`: for all sufficiently small `τ > 0`, fetching block `0`
of `emBase` gives `TV ≤ ε`, yet every sound exact-mean certificate fetches all `k`
blocks. -/
theorem exactmean_price_of_certainty_low_temperature {q w : Vec d} (hq : q ≠ 0)
    (hw : ‖w‖ = 1) (hqw : inner ℝ q w = 0) {ρ ε : ℝ} (hk : 2 ≤ k) {n : ℕ} (hn : 0 < n)
    (hρ : 0 < ρ) (hε0 : 0 < ε) (hε : ε < 1 / 2) :
    ∀ᶠ τ in 𝓝[>] (0 : ℝ),
      fetchTV q τ (emBase (k := k) q w ρ n) {(⟨0, by omega⟩ : Fin k)} ≤ ε ∧
      ∀ C : EMCertificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε (2 * n),
        ∀ S : Finset (Fin k), C.declare (emBase q w ρ n) S → S = univ := by
  have hqρ : 0 < ‖q‖ * ρ := mul_pos (norm_pos_iff.mpr hq) hρ
  obtain ⟨-, hO, hT⟩ := exactmean_window_low_temperature k hqρ
  have h1 := (tendsto_order.1 hO).2 ε hε0
  have h2 := (tendsto_order.1 hT).1 ε hε
  filter_upwards [h1, h2] with τ hlo hhi
  obtain ⟨-, -, h3, h4⟩ :=
    exactmean_price_of_certainty_headline (k := k) hq hw hqw hk hn hρ.le hlo.le hhi
  exact ⟨h3, h4⟩

end Price

end TauGap.ExactMean
