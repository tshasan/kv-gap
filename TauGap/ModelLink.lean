import TauGap.ExactMean

/-!
# TauGap.ModelLink

Links the two formal models of summary-only block-sparse attention, and closes three
gaps of the exact-mean price of certainty.

## (1) The link between the two models

* `TauGap.MassPrice` (price of certainty): a cache `Cache d k m` of `k` blocks of `m` keys,
  logits `⟨q, ·⟩ / τ`, tokens flattened to `Fin (k * m)` by `finProdFinEquiv`, `Consistent`
  (ball summaries with attained radius), `Certificate`, `fetchTV`.
* `TauGap.MassStop` (instance optimality): a key array `Fin n → Vec d`, a block map `b`,
  scores `⟨q, ·⟩` with no temperature, `BallClass`, `MassRuleOn`, `fetchError`.

The translation sends a cache `D` to the key array `flatKeys D` with block map
`flatBlock k m` and query `τ⁻¹ • q` (the temperature is absorbed in the query).

* `fetchError_flat`: `fetchError (τ⁻¹ • q) (flatBlock k m) (flatKeys D) S = fetchTV q τ D S`.
* `consistent_iff_attainedBall`: `Consistent c ρ D` iff `flatKeys D` lies in the ball class
  and every block attains its radius (`AttainedBall`).
* `agreeOn_iff`: `AgreeOn D D' S` iff `AgreeOnFetched (flatBlock k m) (flatKeys D) (flatKeys D') S`.
* `ruleToCertificate`, `certificateToRule`: a `MassRuleOn` sound on a class containing all
  flattened consistent caches is a `Certificate`; a `Certificate` is a `MassRuleOn` on
  `AttainedBall`; both translations keep the decision (`certificateToRule_stop`).
* `safeAt_flat_iff`, `ballSafeRule_stop_iff`: the ball safe-prefix condition of
  `TauGap.MassStop` (for `τ⁻¹ • q`) is exactly the declare condition of
  `TauGap.MassPrice.ballCertificate` (for `q`, `τ > 0`).
* `ballBound_attained_attainedBall`: for `q ≠ 0` the ball bound is attained on the smaller
  class `AttainedBall`, so `certificate_ball_instance_optimal`: every sound `Certificate`
  (the rule class of the price theorem) visiting blocks in a fixed order fetches at least as
  many prefix steps as the ball safe-prefix stop.
* **Headline** `ball_stop_optimal_and_price`: on the ball class, the ball safe-prefix stop is
  instance optimal among fixed-order sound rules, and on `baseCache` inside the window
  `oracleValue ≤ ε < twinThreshold` one block suffices, yet every sound rule, the
  instance-optimal stop included, fetches all `k` blocks.
* (4) `ball_threshold_sharp_massStop`, `ball_proper_stop_iff`: the sharpness of
  `mass_price_threshold_sharp`, transported to the `MassStop` safe rule; a sound rule can
  stop on `baseCache` before fetching every block iff `twinThreshold ≤ ε`.

## (2) Exact-mean sharpness
* `coshCertificate`: the sound cosh certificate in the cache model (per-block bound
  `exp (⟨q, c_j⟩/τ) ((m mod 2) + 2⌊m/2⌋ cosh (‖q‖ρ_j/τ))`).
* `exactmean_threshold_sharp`: once `ε ≥ emTwin`, it declares on `emBase` at `univ.erase 1`.
* `exactmean_proper_stop_iff`: a sound exact-mean certificate can stop on `emBase` before
  fetching all blocks iff `emTwin ≤ ε`.

## (3) Exact means for every block size, odd `m` in particular
* `emGenBase q w ρ m`: block `0` is `⌊m/2⌋` keys at `+ρq/‖q‖`, as many at `-ρq/‖q‖` and (odd
  `m`) one at the mean `0`; the other blocks are the same pattern along a unit `w ⊥ q`.
  `emRatio m = m / ((m mod 2) + 2⌊m/2⌋ cosh (‖q‖ρ/τ))`.
* `exactmean_price_general`, `exactmean_threshold_sharp_general`,
  `exactmean_price_general_headline` for every `m ≥ 2`;
  `emRatio_odd : emRatio (2n+1) = (2n+1)/(2n cosh (‖q‖ρ/τ) + 1)`,
  `exactmean_price_of_certainty_odd` (window with that ratio) and `emX_le_emRatio_odd`
  (the odd window sits inside the even one).

The twin argument goes back to the adversary arguments behind instance optimality in
Fagin, Lotem and Naor (PODS 2001 / JCSS 2003); the cosh bound is the Hoeffding /
Edmundson–Madansky bound for a convex function of a variable with known mean and range.
-/

noncomputable section

namespace TauGap.ModelLink

open Finset Filter Topology
open scoped BigOperators
open TauGap.MassStop (score tok mem_tok AgreeOnFetched fetchError MassRuleOn SafeAt
  BoundSound BoundAttained safeMassRule prefixBlocks safeStopIndex blockCount BallClass
  safe_prefix_mass_stop_instance_optimal ballBound_sound ballBound_nonneg ballMaximizer
  inner_ballMaximizer ballMaximizer_mem)
open TauGap.MassPrice (Cache logits tokensOf fetchTV blockMass unfetchedFrac Consistent
  AgreeOn Certificate baseCache ballCertificate oracleValue twinThreshold
  fetchTV_eq_unfetchedFrac fetchTV_empty blockMass_pos topKey signCache_consistent
  mass_price_of_certainty mass_price_threshold_sharp baseCache_fetchTV_first)
open TauGap.PriceWindow (oracleX twinX windowRoot window_nonempty_iff_x)
open TauGap.ExactMean (ExactConsistent EMCertificate emBase emCache pairBlock sum_pairBlock
  emX emTwin emOracle emX_pos emX_le_one coshFactor coshFactor_nonneg sgn abs_sgn_le
  sum_range_sgn_zero emKey inner_emKey exact_mean_vector_attained
  exactmean_price_of_certainty emCache_consistent)

/-- Key vectors. -/
abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)

variable {d k m : ℕ}

/-! ## (1) The translation -/

section Link

/-- Block of a flattened token. -/
def flatBlock (k m : ℕ) (i : Fin (k * m)) : Fin k := (finProdFinEquiv.symm i).1

/-- The key array of a cache, on the flattened tokens. -/
def flatKeys (D : Cache d k m) : Fin (k * m) → Vec d :=
  fun i => D (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2

/-- The cache of a key array on `Fin (k * m)`. -/
def unflatten (K : Fin (k * m) → Vec d) : Cache d k m :=
  fun j t => K (finProdFinEquiv (j, t))

theorem flatKeys_unflatten (K : Fin (k * m) → Vec d) : flatKeys (unflatten K) = K := by
  funext i; simp only [flatKeys, unflatten, Prod.mk.eta, Equiv.apply_symm_apply]

theorem unflatten_flatKeys (D : Cache d k m) : unflatten (flatKeys D) = D := by
  funext j t; simp [flatKeys, unflatten]

theorem flatBlock_mk (j : Fin k) (t : Fin m) : flatBlock k m (finProdFinEquiv (j, t)) = j := by
  simp [flatBlock]

theorem flatKeys_mk (D : Cache d k m) (j : Fin k) (t : Fin m) :
    flatKeys D (finProdFinEquiv (j, t)) = D j t := by
  simp [flatKeys]

theorem tok_flat (S : Finset (Fin k)) : tok (flatBlock k m) S = tokensOf (m := m) S := rfl

/-- The scores of the flattened keys for the query `τ⁻¹ • q` are the logits `⟨q, ·⟩/τ`. -/
theorem score_flat (q : Vec d) (τ : ℝ) (D : Cache d k m) :
    score (τ⁻¹ • q) (flatKeys D) = logits q τ D := by
  funext i
  simp only [score, logits, flatKeys, real_inner_smul_left]
  ring

/-- **The two error notions agree.** -/
theorem fetchError_flat (q : Vec d) (τ : ℝ) (D : Cache d k m) (S : Finset (Fin k)) :
    fetchError (τ⁻¹ • q) (flatBlock k m) (flatKeys D) S = fetchTV q τ D S := by
  unfold fetchError fetchTV
  rw [score_flat, tok_flat]

/-- Every block of the flattened cache has `m` tokens. -/
theorem blockCount_flat (j : Fin k) : blockCount (flatBlock k m) j = m := by
  unfold blockCount flatBlock
  rw [Finset.card_filter, ← Equiv.sum_comp (finProdFinEquiv : Fin k × Fin m ≃ Fin (k * m))]
  simp only [Equiv.symm_apply_apply]
  rw [Fintype.sum_prod_type]
  rw [Finset.sum_eq_single j (fun b _ hb => by simp [hb]) (by simp)]
  simp

/-- Summing a function of (block, slot) over the tokens of the blocks satisfying `P`. -/
theorem sum_tokens_filter {β : Type*} [AddCommMonoid β] (f : Fin k → Fin m → β)
    (P : Fin k → Prop) [DecidablePred P] :
    ∑ i ∈ univ.filter (fun i : Fin (k * m) => P (flatBlock k m i)),
        f (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2 =
      ∑ j ∈ univ.filter P, ∑ t, f j t := by
  rw [Finset.sum_filter, Finset.sum_filter,
    ← Equiv.sum_comp (finProdFinEquiv : Fin k × Fin m ≃ Fin (k * m))]
  simp only [flatBlock, Equiv.symm_apply_apply]
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs <;> simp

/-- The sum over the tokens of one block. -/
theorem sum_block_flat {β : Type*} [AddCommMonoid β] (f : Fin k → Fin m → β) (j : Fin k) :
    ∑ i ∈ univ.filter (fun i : Fin (k * m) => flatBlock k m i = j),
        f (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2 = ∑ t, f j t := by
  rw [sum_tokens_filter f (· = j), Finset.filter_eq' univ j, if_pos (mem_univ j),
    Finset.sum_singleton]

/-- The exact fetched mass of the flattened keys is the sum of the fetched block masses. -/
theorem fetchedMass_flat (q : Vec d) (τ : ℝ) (D : Cache d k m) (S : Finset (Fin k)) :
    fetchedMass (score (τ⁻¹ • q) (flatKeys D)) (tok (flatBlock k m) S) =
      ∑ j ∈ S, blockMass q τ D j := by
  rw [score_flat]
  have h := sum_tokens_filter (fun j t => Real.exp (inner ℝ q (D j t) / τ)) (· ∈ S)
  rw [Finset.filter_mem_eq_inter, univ_inter] at h
  simpa [fetchedMass, tok, logits, blockMass] using h

/-- Key arrays in the ball class whose blocks all attain their radius. -/
def AttainedBall (c : Fin k → Vec d) (ρ : Fin k → ℝ) (K : Fin (k * m) → Vec d) : Prop :=
  BallClass (flatBlock k m) c ρ K ∧ ∀ j, ∃ i, flatBlock k m i = j ∧ ‖K i - c j‖ = ρ j

/-- **Consistency is the ball class with attained radius.** -/
theorem consistent_iff_attainedBall (c : Fin k → Vec d) (ρ : Fin k → ℝ) (D : Cache d k m) :
    Consistent c ρ D ↔ AttainedBall c ρ (flatKeys D) := by
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨fun i => h1 _ _, fun j => ?_⟩
    obtain ⟨t, ht⟩ := h2 j
    exact ⟨finProdFinEquiv (j, t), flatBlock_mk j t, by rw [flatKeys_mk]; exact ht⟩
  · rintro ⟨h1, h2⟩
    refine ⟨fun j t => ?_, fun j => ?_⟩
    · have := h1 (finProdFinEquiv (j, t))
      rwa [flatKeys_mk, flatBlock_mk] at this
    · obtain ⟨i, rfl, hi⟩ := h2 j
      exact ⟨(finProdFinEquiv.symm i).2, hi⟩

theorem ballClass_of_consistent {c : Fin k → Vec d} {ρ : Fin k → ℝ} {D : Cache d k m}
    (h : Consistent c ρ D) : BallClass (flatBlock k m) c ρ (flatKeys D) :=
  ((consistent_iff_attainedBall c ρ D).1 h).1

theorem consistent_unflatten {c : Fin k → Vec d} {ρ : Fin k → ℝ} {K : Fin (k * m) → Vec d}
    (h : AttainedBall c ρ K) : Consistent c ρ (unflatten K) := by
  rw [consistent_iff_attainedBall, flatKeys_unflatten]; exact h

/-- **Agreement on the fetched blocks is the same in both models.** -/
theorem agreeOn_iff (D D' : Cache d k m) (S : Finset (Fin k)) :
    AgreeOn D D' S ↔ AgreeOnFetched (flatBlock k m) (flatKeys D) (flatKeys D') S := by
  constructor
  · intro h i hi
    exact congrFun (h _ hi) _
  · intro h j hj
    funext t
    have := h (finProdFinEquiv (j, t)) (by rw [flatBlock_mk]; exact hj)
    rwa [flatKeys_mk, flatKeys_mk] at this

/-- A `MassRuleOn` sound on any class `P` that contains every flattened consistent cache is
a `Certificate` (in particular every rule on the ball class). -/
def ruleToCertificate {q : Vec d} {τ ε : ℝ} {c : Fin k → Vec d} {ρ : Fin k → ℝ}
    {P : (Fin (k * m) → Vec d) → Prop} (R : MassRuleOn (τ⁻¹ • q) (flatBlock k m) ε P)
    (hP : ∀ D, Consistent c ρ D → P (flatKeys D)) : Certificate q τ c ρ ε m where
  declare D S := R.stop (flatKeys D) S
  agree D D' S hD hD' h hs :=
    R.agree _ _ S (hP D hD) (hP D' hD') hs ((agreeOn_iff D D' S).1 h)
  sound D S hD hs := by
    rw [← fetchError_flat]; exact R.sound _ S (hP D hD) hs

theorem ruleToCertificate_declare {q : Vec d} {τ ε : ℝ} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} {P : (Fin (k * m) → Vec d) → Prop}
    (R : MassRuleOn (τ⁻¹ • q) (flatBlock k m) ε P)
    (hP : ∀ D, Consistent c ρ D → P (flatKeys D)) (D : Cache d k m) (S : Finset (Fin k)) :
    (ruleToCertificate R hP).declare D S ↔ R.stop (flatKeys D) S := Iff.rfl

/-- A `Certificate` is a `MassRuleOn` on the attained ball class. -/
def certificateToRule {q : Vec d} {τ ε : ℝ} {c : Fin k → Vec d} {ρ : Fin k → ℝ}
    (C : Certificate q τ c ρ ε m) :
    MassRuleOn (τ⁻¹ • q) (flatBlock k m) ε (AttainedBall c ρ) where
  stop K S := C.declare (unflatten K) S
  agree K K' S hK hK' hs h := C.agree _ _ S (consistent_unflatten hK)
    (consistent_unflatten hK')
    ((agreeOn_iff _ _ S).2 (by rwa [flatKeys_unflatten, flatKeys_unflatten])) hs
  sound K S hK hs := by
    have := C.sound _ S (consistent_unflatten hK) hs
    rwa [← fetchError_flat, flatKeys_unflatten] at this

theorem certificateToRule_stop {q : Vec d} {τ ε : ℝ} {c : Fin k → Vec d} {ρ : Fin k → ℝ}
    (C : Certificate q τ c ρ ε m) (D : Cache d k m) (S : Finset (Fin k)) :
    (certificateToRule C).stop (flatKeys D) S ↔ C.declare D S := by
  show C.declare (unflatten (flatKeys D)) S ↔ _
  rw [unflatten_flatKeys]

theorem tok_flat_nonempty_iff (hm : 0 < m) (S : Finset (Fin k)) :
    (tok (flatBlock k m) S).Nonempty ↔ S.Nonempty := by
  constructor
  · rintro ⟨i, hi⟩
    exact ⟨_, mem_tok.1 hi⟩
  · rintro ⟨j, hj⟩
    exact ⟨finProdFinEquiv (j, ⟨0, hm⟩), mem_tok.2 (by rw [flatBlock_mk]; exact hj)⟩

/-- The `MassStop` ball bound for `τ⁻¹ • q` is the sum of the `MassPrice` per-block ball
bounds. -/
theorem ballBound_flat (q : Vec d) {τ : ℝ} (hτ : 0 < τ) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (S : Finset (Fin k)) :
    TauGap.MassStop.ballBound (τ⁻¹ • q) (flatBlock k m) c ρ S =
      ∑ j ∈ Sᶜ, TauGap.MassPrice.ballBound q τ c ρ m j := by
  unfold TauGap.MassStop.ballBound TauGap.MassPrice.ballBound
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [blockCount_flat, real_inner_smul_left, norm_smul, Real.norm_eq_abs,
    abs_of_pos (inv_pos.2 hτ)]
  congr 2
  field_simp

/-- **The ball safe condition is the ball certificate's test.** -/
theorem safeAt_flat_iff (q : Vec d) {τ : ℝ} (hτ : 0 < τ) (ε : ℝ) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (D : Cache d k m) (S : Finset (Fin k)) :
    SafeAt (τ⁻¹ • q) (flatBlock k m) ε (TauGap.MassStop.ballBound (τ⁻¹ • q) (flatBlock k m) c ρ)
        (flatKeys D) S ↔
      (∑ j ∈ Sᶜ, TauGap.MassPrice.ballBound q τ c ρ m j) /
        (∑ j ∈ S, blockMass q τ D j + ∑ j ∈ Sᶜ, TauGap.MassPrice.ballBound q τ c ρ m j) ≤ ε := by
  unfold SafeAt
  rw [fetchedMass_flat, ballBound_flat q hτ]

/-- The ball safe-prefix stop of `TauGap.MassStop`, for the query `τ⁻¹ • q`. -/
def ballSafeRule (q : Vec d) (τ ε : ℝ) (c : Fin k → Vec d) (ρ : Fin k → ℝ) :
    MassRuleOn (τ⁻¹ • q) (flatBlock k m) ε (BallClass (flatBlock k m) c ρ) :=
  safeMassRule _ _ ε _ _ (ballBound_nonneg _ _ c ρ) (ballBound_sound _ _ c ρ)

/-- **The `MassStop` ball safe rule and the `MassPrice` ball certificate take the same
decision** on every cache (`m ≥ 1`, `τ > 0`). -/
theorem ballSafeRule_stop_iff (q : Vec d) {τ : ℝ} (hτ : 0 < τ) (ε : ℝ) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (hm : 0 < m) (D : Cache d k m) (S : Finset (Fin k)) :
    (ballSafeRule q τ ε c ρ).stop (flatKeys D) S ↔ (ballCertificate q hτ c ρ ε hm).declare D S := by
  show (tok _ S).Nonempty ∧ SafeAt _ _ _ _ _ S ↔ S.Nonempty ∧ _
  rw [tok_flat_nonempty_iff hm, safeAt_flat_iff q hτ]

/-- Sum over the unfetched tokens, grouped by unfetched block (copy of the private lemma of
`TauGap.MassStop`). -/
private theorem sum_compl_tok_fiberwise {n : ℕ} (b : Fin n → Fin k) (S : Finset (Fin k))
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

/-- **The ball bound is attained on the attained ball class** (`q ≠ 0`, `m ≥ 1`, `ρ ≥ 0`):
moving every key of an unfetched block to `c_j + (ρ_j/‖q‖) q` keeps the radius attained. -/
theorem ballBound_attained_attainedBall {q : Vec d} (hq : q ≠ 0) (hm : 0 < m)
    (c : Fin k → Vec d) (ρ : Fin k → ℝ) (hρ : ∀ j, 0 ≤ ρ j) :
    BoundAttained q (flatBlock k m) (TauGap.MassStop.ballBound q (flatBlock k m) c ρ)
      (AttainedBall c ρ) := by
  classical
  intro K S hK
  set b := flatBlock k m
  have hmax : ∀ j, ‖ballMaximizer q (c j) (ρ j) - c j‖ = ρ j := by
    intro j
    have hn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
    simp only [ballMaximizer, add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_div,
      abs_norm, abs_of_nonneg (hρ j)]
    field_simp
  refine ⟨fun i => if b i ∈ S then K i else ballMaximizer q (c (b i)) (ρ (b i)),
    ⟨?_, ?_⟩, ?_, ?_⟩
  · intro i
    by_cases hi : b i ∈ S
    · simpa [hi] using hK.1 i
    · simpa [hi] using ballMaximizer_mem q (c (b i)) (hρ (b i))
  · intro j
    by_cases hj : j ∈ S
    · obtain ⟨i, hij, hi⟩ := hK.2 j
      refine ⟨i, hij, ?_⟩
      have : b i ∈ S := by rw [show b i = j from hij]; exact hj
      simpa [this] using hi
    · refine ⟨finProdFinEquiv (j, ⟨0, hm⟩), flatBlock_mk j _, ?_⟩
      have hb : b (finProdFinEquiv (j, ⟨0, hm⟩)) = j := flatBlock_mk j _
      simp only [hb, hj, if_false]
      exact hmax j
  · intro i hi
    simp [hi]
  · unfold unfetchedMass TauGap.MassStop.ballBound
    rw [sum_compl_tok_fiberwise]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hjS : j ∉ S := by simpa using hj
    have hterm : ∀ i ∈ univ.filter (fun i => b i = j),
        Real.exp (score q (fun i => if b i ∈ S then K i else
          ballMaximizer q (c (b i)) (ρ (b i))) i) =
          Real.exp (inner ℝ q (c j) + ‖q‖ * ρ j) := by
      intro i hi
      have hbi : b i = j := (Finset.mem_filter.mp hi).2
      simp only [score, hbi, hjS, if_false, inner_ballMaximizer]
    rw [Finset.sum_congr rfl hterm, Finset.sum_const, nsmul_eq_mul, blockCount]

/-- **Instance optimality against price-model certificates.**  Every sound `Certificate`
(ball summaries with attained radius, the rule class of `mass_price_of_certainty`) that
visits blocks in a fixed order and declares after `r` prefix steps on a consistent cache
makes at least as many steps as the ball safe-prefix stop.  Hypotheses: `q ≠ 0`,
`τ ≠ 0`, `m ≥ 1`, `ρ ≥ 0`, and some token fetched. -/
theorem certificate_ball_instance_optimal {q : Vec d} (hq : q ≠ 0) {τ ε : ℝ} (hτ : τ ≠ 0)
    (hm : 0 < m) {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j)
    (C : Certificate q τ c ρ ε m) (rank : Fin k → ℕ) {D : Cache d k m}
    (hD : Consistent c ρ D) {r : ℕ} (hS : (prefixBlocks rank r).Nonempty)
    (hdecl : C.declare D (prefixBlocks rank r)) :
    safeStopIndex (τ⁻¹ • q) (flatBlock k m) ε
      (TauGap.MassStop.ballBound (τ⁻¹ • q) (flatBlock k m) c ρ) rank (flatKeys D) ≤ r := by
  have hq' : τ⁻¹ • q ≠ 0 := smul_ne_zero (inv_ne_zero hτ) hq
  exact safe_prefix_mass_stop_instance_optimal (certificateToRule C)
    (ballBound_attained_attainedBall hq' hm c ρ hρ) rank
    ((consistent_iff_attainedBall c ρ D).1 hD) ((tok_flat_nonempty_iff hm _).2 hS)
    ((certificateToRule_stop C D _).2 hdecl)

private theorem oracleValue_nonneg (hk : 1 ≤ k) (q : Vec d) (ρ τ : ℝ) :
    0 ≤ oracleValue k q ρ τ := by
  unfold oracleValue
  have hk1 : (0 : ℝ) ≤ (k : ℝ) - 1 := by
    have : (1 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have := Real.exp_pos (-2 * (‖q‖ * ρ) / τ)
  positivity

/-- **Headline: instance optimality and the price of certainty about one object.**  Let
`k ≥ 2`, `m ≥ 1`, `q ≠ 0`, `ρ ≥ 0`, `τ > 0`, `x = exp (-2‖q‖ρ/τ)` and
`(k-1)x/(1+(k-1)x) ≤ ε < 1/(2+(k-2)x)`.  Work in the `TauGap.MassStop` model with the
query `τ⁻¹ • q`, the flattened block map, centroids `0` and radii `ρ`, and let `K₀` be the
flattened `baseCache`.
1. `K₀` is in the ball class, with every radius attained;
2. (instance optimality) every rule sound on the ball class that visits blocks in a fixed
   order and stops after `r` steps on a key array of the class makes at least as many steps
   as the ball safe-prefix stop;
3. fetching block `0` of `K₀` alone gives total variation `≤ ε`;
4. (price of certainty) every rule sound on the ball class stops on `K₀` only at `univ`;
5. for every visiting order, the ball safe-prefix stop halts on `K₀`, and the prefix at
   which it halts is all `k` blocks. -/
theorem ball_stop_optimal_and_price {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hρ : 0 ≤ ρ) (hτ : 0 < τ) (hlo : oracleValue k q ρ τ ≤ ε)
    (hhi : ε < twinThreshold k q ρ τ) :
    AttainedBall (fun _ => 0) (fun _ => ρ) (flatKeys (baseCache (k := k) (m := m) q ρ)) ∧
    (∀ (R : MassRuleOn (τ⁻¹ • q) (flatBlock k m) ε
        (BallClass (flatBlock k m) (fun _ => (0 : Vec d)) (fun _ => ρ)))
      (rank : Fin k → ℕ) (K : Fin (k * m) → Vec d) (r : ℕ),
      BallClass (flatBlock k m) (fun _ => 0) (fun _ => ρ) K →
      (tok (flatBlock k m) (prefixBlocks rank r)).Nonempty →
      R.stop K (prefixBlocks rank r) →
      safeStopIndex (τ⁻¹ • q) (flatBlock k m) ε
        (TauGap.MassStop.ballBound (τ⁻¹ • q) (flatBlock k m) (fun _ => 0) (fun _ => ρ))
        rank K ≤ r) ∧
    fetchError (τ⁻¹ • q) (flatBlock k m) (flatKeys (baseCache (k := k) (m := m) q ρ))
      {(⟨0, by omega⟩ : Fin k)} ≤ ε ∧
    (∀ (R : MassRuleOn (τ⁻¹ • q) (flatBlock k m) ε
        (BallClass (flatBlock k m) (fun _ => (0 : Vec d)) (fun _ => ρ))) (S : Finset (Fin k)),
      R.stop (flatKeys (baseCache q ρ)) S → S = univ) ∧
    (∀ rank : Fin k → ℕ,
      (∃ r, (tok (flatBlock k m) (prefixBlocks rank r)).Nonempty ∧
        SafeAt (τ⁻¹ • q) (flatBlock k m) ε
          (TauGap.MassStop.ballBound (τ⁻¹ • q) (flatBlock k m) (fun _ => 0) (fun _ => ρ))
          (flatKeys (baseCache (k := k) (m := m) q ρ)) (prefixBlocks rank r)) ∧
      prefixBlocks rank (safeStopIndex (τ⁻¹ • q) (flatBlock k m) ε
          (TauGap.MassStop.ballBound (τ⁻¹ • q) (flatBlock k m) (fun _ => 0) (fun _ => ρ))
          rank (flatKeys (baseCache (k := k) (m := m) q ρ))) = univ) := by
  have hcons := signCache_consistent (k := k) (m := m) hq hρ hm (fun j : Fin k => j.val = 0)
  have hP : ∀ D : Cache d k m, Consistent (fun _ => 0) (fun _ => ρ) D →
      BallClass (flatBlock k m) (fun _ => (0 : Vec d)) (fun _ => ρ) (flatKeys D) :=
    fun D h => ballClass_of_consistent h
  have hprice : ∀ (R : MassRuleOn (τ⁻¹ • q) (flatBlock k m) ε
      (BallClass (flatBlock k m) (fun _ => (0 : Vec d)) (fun _ => ρ))) (S : Finset (Fin k)),
      R.stop (flatKeys (baseCache q ρ)) S → S = univ := fun R S h =>
    mass_price_of_certainty hq hk hm hρ hτ hhi (ruleToCertificate R hP) h
  refine ⟨(consistent_iff_attainedBall _ _ _).1 hcons, ?_, ?_, hprice, ?_⟩
  · intro R rank K r hK hS hstop
    exact safe_prefix_mass_stop_instance_optimal R
      (TauGap.MassStop.ballBound_attained _ _ _ _ fun _ => hρ) rank hK hS hstop
  · rw [fetchError_flat, baseCache_fetchTV_first hq ρ (by omega) hm]; exact hlo
  · intro rank
    have hε0 : 0 ≤ ε := (oracleValue_nonneg (by omega) q ρ τ).trans hlo
    have hhalt : ∃ r, (tok (flatBlock k m) (prefixBlocks rank r)).Nonempty ∧
        SafeAt (τ⁻¹ • q) (flatBlock k m) ε
          (TauGap.MassStop.ballBound (τ⁻¹ • q) (flatBlock k m) (fun _ => 0) (fun _ => ρ))
          (flatKeys (baseCache (k := k) (m := m) q ρ)) (prefixBlocks rank r) := by
      have huniv : prefixBlocks rank (univ.sup rank + 1) = univ := by
        ext j
        simp only [prefixBlocks, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
        exact Nat.lt_succ_of_le (Finset.le_sup (f := rank) (Finset.mem_univ j))
      refine ⟨univ.sup rank + 1, ?_, ?_⟩
      · rw [huniv, tok_flat_nonempty_iff hm]
        exact ⟨⟨0, by omega⟩, Finset.mem_univ _⟩
      · unfold SafeAt
        rw [huniv]
        simp only [TauGap.MassStop.ballBound, Finset.compl_univ, Finset.sum_empty, add_zero,
          zero_div]
        exact hε0
    refine ⟨hhalt, ?_⟩
    have hmem := Nat.sInf_mem hhalt
    exact hprice (ballSafeRule q τ ε _ _) _ hmem

/-! ## (4) Ball sharpness in the `MassStop` model -/

/-- **Sharpness, `MassStop` form.**  If `twinThreshold ≤ ε` (`k ≥ 2`, `m ≥ 1`, `q ≠ 0`,
`τ > 0`), the ball safe rule of `TauGap.MassStop` (query `τ⁻¹ • q`, flattened blocks)
stops on the flattened `baseCache` after fetching every block except block `1`. -/
theorem ball_threshold_sharp_massStop {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hτ : 0 < τ) (hε : twinThreshold k q ρ τ ≤ ε) :
    (ballSafeRule q τ ε (fun _ => (0 : Vec d)) (fun _ => ρ)).stop
      (flatKeys (baseCache (k := k) (m := m) q ρ)) (univ.erase ⟨1, by omega⟩) ∧
    univ.erase (⟨1, by omega⟩ : Fin k) ≠ univ := by
  obtain ⟨h1, h2⟩ := mass_price_threshold_sharp (m := m) hq hk hm hτ hε
  exact ⟨(ballSafeRule_stop_iff q hτ ε _ _ hm _ _).2 h1, h2⟩

/-- **Exact threshold, ball summaries.**  For `k ≥ 2`, `m ≥ 1`, `q ≠ 0`, `ρ ≥ 0`, `τ > 0`:
some sound ball-class rule of `TauGap.MassStop` stops on the flattened `baseCache` before
fetching every block iff `twinThreshold ≤ ε`. -/
theorem ball_proper_stop_iff {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) (hm : 0 < m)
    (hρ : 0 ≤ ρ) (hτ : 0 < τ) :
    (∃ R : MassRuleOn (τ⁻¹ • q) (flatBlock k m) ε
        (BallClass (flatBlock k m) (fun _ => (0 : Vec d)) (fun _ => ρ)),
      ∃ S, S ≠ univ ∧ R.stop (flatKeys (baseCache (k := k) (m := m) q ρ)) S) ↔
      twinThreshold k q ρ τ ≤ ε := by
  constructor
  · rintro ⟨R, S, hS, hstop⟩
    by_contra h
    push_neg at h
    exact hS (mass_price_of_certainty hq hk hm hρ hτ h
      (ruleToCertificate R fun D h => ballClass_of_consistent h) hstop)
  · intro h
    obtain ⟨h1, h2⟩ := ball_threshold_sharp_massStop (m := m) hq hk hm hτ h
    exact ⟨_, _, h2, h1⟩

end Link

/-! ## Two-type caches: a generic twin argument -/

section TwoType

/-- A cache whose blocks satisfying `P` are `H` and whose other blocks are `L`. -/
def twoType (H L : Fin m → Vec d) (P : Fin k → Prop) [DecidablePred P] : Cache d k m :=
  fun j => if P j then H else L

/-- Score mass of one block of keys. -/
def massOf (q : Vec d) (τ : ℝ) (B : Fin m → Vec d) : ℝ :=
  ∑ t, Real.exp (inner ℝ q (B t) / τ)

theorem massOf_pos (q : Vec d) (τ : ℝ) (B : Fin m → Vec d) (hm : 0 < m) : 0 < massOf q τ B := by
  haveI : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  exact Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

theorem blockMass_twoType (q : Vec d) (τ : ℝ) (H L : Fin m → Vec d) (P : Fin k → Prop)
    [DecidablePred P] (j : Fin k) :
    blockMass q τ (twoType H L P) j = if P j then massOf q τ H else massOf q τ L := by
  by_cases hj : P j <;> simp [blockMass, twoType, massOf, hj]

private theorem sum_erase_const (f : Fin k → ℝ) (a : Fin k) (b : ℝ)
    (h : ∀ i, i ≠ a → f i = b) :
    ∑ i ∈ univ.erase a, f i = ((k : ℝ) - 1) * b := by
  rw [Finset.sum_congr rfl fun i hi => h i (Finset.ne_of_mem_erase hi), Finset.sum_const,
    Finset.card_erase_of_mem (Finset.mem_univ a), Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  have : 1 ≤ k := Nat.one_le_iff_ne_zero.mpr (by rintro rfl; exact a.elim0)
  rw [Nat.cast_sub this, Nat.cast_one]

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

/-- **Generic twin bound.**  With `0 < M_L ≤ M_H` and block `j` unfetched, the twin with
blocks `0` and `j` high has unfetched fraction at least `1/(2 + (k-2) M_L/M_H)`. -/
theorem twoType_twin_frac_ge {q : Vec d} {τ : ℝ} {H L : Fin m → Vec d} (hk : 2 ≤ k)
    (hm : 0 < m) (hle : massOf q τ L ≤ massOf q τ H) {S : Finset (Fin k)} {j : Fin k}
    (hj : j ∉ S) :
    twinX k (massOf q τ L / massOf q τ H) ≤
      unfetchedFrac q τ (twoType H L fun i : Fin k => i.val = 0 ∨ i = j) S := by
  set A := massOf q τ H
  set B := massOf q τ L
  have hA : 0 < A := massOf_pos q τ H hm
  have hB : 0 < B := massOf_pos q τ L hm
  set D := twoType (k := k) H L fun i : Fin k => i.val = 0 ∨ i = j
  have hBM : ∀ i, blockMass q τ D i = if (i.val = 0 ∨ i = j) then A else B := fun i =>
    blockMass_twoType q τ H L _ i
  have hpos : ∀ i, 0 < blockMass q τ D i := blockMass_pos q τ D hm
  set a : Fin k := ⟨0, by omega⟩
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have htot : ∑ i, blockMass q τ D i ≤ 2 * A + ((k : ℝ) - 2) * B := by
    by_cases hja : j = a
    · have h := sum_erase_const (blockMass q τ D) a B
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
      nlinarith
    · have h := sum_two_point (blockMass q τ D) hja A A B (by rw [hBM]; simp [a])
        (by rw [hBM]; simp)
        (by
          intro i hia hij
          rw [hBM]
          have : ¬ (i.val = 0 ∨ i = j) := by
            rintro (h | h)
            · exact hia (Fin.ext h)
            · exact hij h
          simp [this])
      rw [h]
      linarith
  have hjU : A ≤ ∑ i ∈ Sᶜ, blockMass q τ D i := by
    have := Finset.single_le_sum (fun i _ => (hpos i).le) (Finset.mem_compl.mpr hj)
    rw [hBM] at this
    simpa using this
  have htotpos : 0 < ∑ i, blockMass q τ D i :=
    Finset.sum_pos (fun i _ => hpos i) ⟨a, Finset.mem_univ _⟩
  have hx0 : 0 ≤ B / A := (div_pos hB hA).le
  have hden : 0 < 2 + ((k : ℝ) - 2) * (B / A) := by nlinarith
  have hAx : A * (2 + ((k : ℝ) - 2) * (B / A)) = 2 * A + ((k : ℝ) - 2) * B := by
    field_simp
  unfold twinX unfetchedFrac
  rw [div_le_div_iff₀ hden htotpos, one_mul]
  calc ∑ i, blockMass q τ D i ≤ A * (2 + ((k : ℝ) - 2) * (B / A)) := by rw [hAx]; exact htot
    _ ≤ (∑ i ∈ Sᶜ, blockMass q τ D i) * (2 + ((k : ℝ) - 2) * (B / A)) :=
        mul_le_mul_of_nonneg_right hjU hden.le

private theorem twinX_le_half (hk : 2 ≤ k) {x : ℝ} (hx : 0 ≤ x) : twinX k x ≤ 1 / 2 := by
  unfold twinX
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  apply one_div_le_one_div_of_le (by norm_num)
  nlinarith

/-- **Generic price of certainty for two-type caches.**  Let `Cons` be any summary class
containing every two-type cache built from `H` and `L`, with `M_L ≤ M_H`.  If
`ε < 1/(2 + (k-2) M_L/M_H)`, a decision rule that is invariant under agreement on the
fetched blocks among `Cons`-caches and sound on `Cons` declares on the base cache (block `0`
high, the rest low) only at `S = univ`. -/
theorem twoType_price {q : Vec d} {τ ε : ℝ} (hk : 2 ≤ k) (hm : 0 < m) {H L : Fin m → Vec d}
    (hle : massOf q τ L ≤ massOf q τ H) {Cons : Cache d k m → Prop}
    (hCons : ∀ (P : Fin k → Prop) [DecidablePred P], Cons (twoType H L P))
    (declare : Cache d k m → Finset (Fin k) → Prop)
    (agree : ∀ D D' S, Cons D → Cons D' → AgreeOn D D' S → declare D S → declare D' S)
    (sound : ∀ D S, Cons D → declare D S → fetchTV q τ D S ≤ ε)
    (hε : ε < twinX k (massOf q τ L / massOf q τ H)) {S : Finset (Fin k)}
    (hS : declare (twoType H L fun j : Fin k => j.val = 0) S) : S = univ := by
  by_contra hne
  obtain ⟨j, hj⟩ : ∃ j, j ∉ S := by
    by_contra h
    push_neg at h
    exact hne (Finset.eq_univ_iff_forall.mpr h)
  set D' := twoType (k := k) H L fun i : Fin k => i.val = 0 ∨ i = j
  have hagree : AgreeOn (twoType (k := k) H L fun i : Fin k => i.val = 0) D' S := by
    intro i hi
    have hij : i ≠ j := fun h => hj (h ▸ hi)
    simp [D', twoType, hij]
  have hD' := agree _ _ S (hCons _) (hCons _) hagree hS
  have hsound := sound D' S (hCons _) hD'
  have hx0 : 0 ≤ massOf q τ L / massOf q τ H :=
    (div_pos (massOf_pos q τ L hm) (massOf_pos q τ H hm)).le
  rcases S.eq_empty_or_nonempty with hSe | hSne
  · rw [hSe, fetchTV_empty q τ D' (by omega) hm] at hsound
    have := twinX_le_half hk hx0
    linarith
  · rw [fetchTV_eq_unfetchedFrac q τ D' hm hSne] at hsound
    have := twoType_twin_frac_ge hk hm hle hj (q := q) (τ := τ) (H := H) (L := L)
    linarith

/-- Fetching block `0` of the two-type base cache gives `TV = (k-1)x/(1+(k-1)x)`,
`x = M_L/M_H`. -/
theorem twoType_fetchTV_first (q : Vec d) (τ : ℝ) (H L : Fin m → Vec d) (hk : 1 ≤ k)
    (hm : 0 < m) :
    fetchTV q τ (twoType (k := k) H L fun j : Fin k => j.val = 0) {⟨0, hk⟩} =
      oracleX k (massOf q τ L / massOf q τ H) := by
  set a : Fin k := ⟨0, hk⟩
  set A := massOf q τ H
  set B := massOf q τ L
  have hA : 0 < A := massOf_pos q τ H hm
  have hB : 0 < B := massOf_pos q τ L hm
  set D := twoType (k := k) H L fun j : Fin k => j.val = 0
  have hBM : ∀ i, blockMass q τ D i = if i.val = 0 then A else B := fun i =>
    blockMass_twoType q τ H L _ i
  have hrest : ∀ i, i ≠ a → blockMass q τ D i = B := by
    intro i hi
    rw [hBM]
    have : ¬ i.val = 0 := fun h => hi (Fin.ext h)
    simp [this]
  have hU := sum_erase_const (blockMass q τ D) a _ hrest
  have h0 : blockMass q τ D a = A := by rw [hBM]; simp [a]
  rw [fetchTV_eq_unfetchedFrac q τ D hm (Finset.singleton_nonempty a)]
  unfold unfetchedFrac oracleX
  rw [Finset.compl_singleton, hU, ← Finset.add_sum_erase _ _ (Finset.mem_univ a), hU, h0]
  have hk1 : (0 : ℝ) ≤ (k : ℝ) - 1 := by
    have : (1 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have hden : 0 < A + ((k : ℝ) - 1) * B := by nlinarith
  have hden' : 0 < 1 + ((k : ℝ) - 1) * (B / A) := by
    have : 0 ≤ B / A := (div_pos hB hA).le
    nlinarith
  rw [div_eq_div_iff hden.ne' hden'.ne']
  field_simp

/-- A summary-bound certificate test: declare at nonempty `S` when
`∑_{j ∉ S} B_j / (Z_S + ∑_{j ∉ S} B_j) ≤ ε`.  (`ballCertificate` is this test with the
ball bound.) -/
def boundDeclare (q : Vec d) (τ ε : ℝ) (B : Fin k → ℝ) (D : Cache d k m)
    (S : Finset (Fin k)) : Prop :=
  S.Nonempty ∧ (∑ j ∈ Sᶜ, B j) / (∑ j ∈ S, blockMass q τ D j + ∑ j ∈ Sᶜ, B j) ≤ ε

/-- **Generic sharpness.**  If the per-block bound of block `1` equals `M_H` and
`1/(2 + (k-2) M_L/M_H) ≤ ε`, the bound test declares on the two-type base cache at
`univ.erase 1`. -/
theorem twoType_sharp {q : Vec d} {τ ε : ℝ} (hk : 2 ≤ k) (hm : 0 < m) {H L : Fin m → Vec d}
    {B : Fin k → ℝ} (hB1 : B ⟨1, by omega⟩ = massOf q τ H)
    (hε : twinX k (massOf q τ L / massOf q τ H) ≤ ε) :
    boundDeclare q τ ε B (twoType (k := k) H L fun j : Fin k => j.val = 0)
      (univ.erase ⟨1, by omega⟩) := by
  set b : Fin k := ⟨1, by omega⟩
  set a : Fin k := ⟨0, by omega⟩
  have hab : a ≠ b := by simp [a, b, Fin.ext_iff]
  refine ⟨⟨a, Finset.mem_erase.mpr ⟨hab, Finset.mem_univ _⟩⟩, ?_⟩
  set A := massOf q τ H
  set C := massOf q τ L
  have hA : 0 < A := massOf_pos q τ H hm
  have hC : 0 < C := massOf_pos q τ L hm
  have hcompl : (univ.erase b)ᶜ = {b} := by ext i; simp
  set D := twoType (k := k) H L fun j : Fin k => j.val = 0
  have hBM : ∀ i, blockMass q τ D i = if i.val = 0 then A else C := fun i =>
    blockMass_twoType q τ H L _ i
  have htot := sum_two_point (blockMass q τ D) hab.symm A C C (by rw [hBM]; simp [a])
    (by rw [hBM]; simp [b])
    (by
      intro i hia _
      rw [hBM]
      have : ¬ i.val = 0 := fun h => hia (Fin.ext h)
      simp [this])
  have hS : ∑ i ∈ univ.erase b, blockMass q τ D i = A + ((k : ℝ) - 2) * C := by
    have h := Finset.add_sum_erase univ (blockMass q τ D) (Finset.mem_univ b)
    have hbv : blockMass q τ D b = C := by rw [hBM]; simp [b]
    rw [htot, hbv] at h
    linarith
  rw [hcompl, Finset.sum_singleton, hB1, hS]
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have heq : A / (A + ((k : ℝ) - 2) * C + A) = twinX k (C / A) := by
    unfold twinX
    have hden : 0 < 2 + ((k : ℝ) - 2) * (C / A) := by
      have : 0 ≤ C / A := (div_pos hC hA).le
      nlinarith
    rw [div_eq_div_iff (by nlinarith) hden.ne']
    field_simp
    ring
  rw [heq]; exact hε

end TwoType

/-! ## (2) Exact-mean sharpness -/

section ExactSharp

/-- The cosh bound on the mass of block `j` for exact-mean summaries:
`exp (⟨q, c_j⟩/τ) ((m mod 2) + 2⌊m/2⌋ cosh (‖q‖ρ_j/τ))`. -/
def coshBlockBound (q : Vec d) (τ : ℝ) (c : Fin k → Vec d) (ρ : Fin k → ℝ) (m : ℕ)
    (j : Fin k) : ℝ :=
  Real.exp (inner ℝ q (c j) / τ) * coshFactor m (‖q‖ * ρ j / τ)

theorem blockMass_le_coshBlockBound {q : Vec d} {τ : ℝ} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {D : Cache d k m} (hD : ExactConsistent c ρ D)
    (j : Fin k) : blockMass q τ D j ≤ coshBlockBound q τ c ρ m j := by
  have h := TauGap.PriceWindow.sum_exp_inner_le_exact_mean univ (D j) q (c j) τ (hρ j)
    (by rw [Finset.card_univ, Fintype.card_fin]; exact hD.1 j) (fun t _ => hD.2.1 j t)
  rw [Finset.card_univ, Fintype.card_fin] at h
  exact h

/-- **The cosh certificate** (exact-mean summaries, cache model): declare at nonempty `S`
when `U/(Z_S + U) ≤ ε` with `U = ∑_{j ∉ S} coshBlockBound j`.  It is sound on every
exact-mean-consistent cache. -/
def coshCertificate (q : Vec d) (τ : ℝ) (c : Fin k → Vec d) (ρ : Fin k → ℝ) (ε : ℝ)
    (hρ : ∀ j, 0 ≤ ρ j) (hm : 0 < m) : EMCertificate q τ c ρ ε m where
  declare := boundDeclare q τ ε (coshBlockBound q τ c ρ m)
  agree D D' S _ _ h hd := by
    refine ⟨hd.1, ?_⟩
    have : ∑ j ∈ S, blockMass q τ D' j = ∑ j ∈ S, blockMass q τ D j :=
      Finset.sum_congr rfl fun j hj => by simp [blockMass, h j hj]
    show _ / (_ + _) ≤ ε
    rw [this]; exact hd.2
  sound D S hD hd := by
    rw [fetchTV_eq_unfetchedFrac q τ D hm hd.1]
    unfold unfetchedFrac
    rw [← Finset.sum_add_sum_compl S]
    set Z := ∑ j ∈ S, blockMass q τ D j
    set U := ∑ j ∈ Sᶜ, blockMass q τ D j
    set V := ∑ j ∈ Sᶜ, coshBlockBound q τ c ρ m j
    have hZ : 0 < Z := Finset.sum_pos (fun j _ => blockMass_pos q τ D hm j) hd.1
    have hU : 0 ≤ U := Finset.sum_nonneg fun j _ => (blockMass_pos q τ D hm j).le
    have hUV : U ≤ V := Finset.sum_le_sum fun j _ => blockMass_le_coshBlockBound hρ hD j
    refine le_trans ?_ hd.2
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    nlinarith

private theorem inner_topKey'' {q : Vec d} (hq : q ≠ 0) (ρ : ℝ) :
    inner ℝ q (topKey q ρ) = ‖q‖ * ρ := by
  have hn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
  simp only [topKey, inner_smul_right, real_inner_self_eq_norm_sq]
  field_simp

private theorem massOf_pairBlock (q : Vec d) (τ : ℝ) (v : Vec d) (n : ℕ) :
    massOf q τ (pairBlock v n) =
      (n : ℝ) * Real.exp (inner ℝ q v / τ) + (n : ℝ) * Real.exp (-(inner ℝ q v) / τ) := by
  unfold massOf
  rw [sum_pairBlock v n fun v => Real.exp (inner ℝ q v / τ)]
  simp only [inner_neg_right, nsmul_eq_mul]

theorem massOf_high {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ) (n : ℕ) :
    massOf q τ (pairBlock (topKey q ρ) n) = ((2 * n : ℕ) : ℝ) * Real.cosh (‖q‖ * ρ / τ) := by
  rw [massOf_pairBlock, inner_topKey'' hq, Real.cosh_eq, neg_div]
  push_cast; ring

theorem massOf_low {q w : Vec d} (hqw : inner ℝ q w = 0) (ρ τ : ℝ) (n : ℕ) :
    massOf q τ (pairBlock (ρ • w) n) = ((2 * n : ℕ) : ℝ) := by
  rw [massOf_pairBlock, inner_smul_right, hqw]
  simp; ring

theorem emBase_eq_twoType (q w : Vec d) (ρ : ℝ) (n : ℕ) :
    emBase (k := k) q w ρ n =
      twoType (pairBlock (topKey q ρ) n) (pairBlock (ρ • w) n) fun j : Fin k => j.val = 0 :=
  rfl

theorem emX_eq_ratio {q w : Vec d} (hq : q ≠ 0) (hqw : inner ℝ q w = 0) (ρ τ : ℝ) {n : ℕ}
    (hn : 0 < n) :
    massOf q τ (pairBlock (ρ • w) n) / massOf q τ (pairBlock (topKey q ρ) n) = emX q ρ τ := by
  rw [massOf_high hq, massOf_low hqw, emX]
  have h2n : ((2 * n : ℕ) : ℝ) ≠ 0 := by
    have : 0 < 2 * n := by omega
    exact_mod_cast this.ne'
  have hc := (Real.cosh_pos (‖q‖ * ρ / τ)).ne'
  field_simp

/-- **Exact-mean sharpness.**  For `k ≥ 2`, `m = 2n ≥ 2`, `q ≠ 0`, `w ⊥ q`, `ρ ≥ 0`: if
`emTwin = 1/(2 + (k-2) sech (‖q‖ρ/τ)) ≤ ε`, the sound cosh certificate declares on
`emBase` after fetching every block except block `1`.  So the threshold of
`exactmean_price_of_certainty` is exact for this instance.  No condition on `τ`. -/
theorem exactmean_threshold_sharp {q w : Vec d} (hq : q ≠ 0) (hqw : inner ℝ q w = 0)
    {ρ τ ε : ℝ} (hk : 2 ≤ k) {n : ℕ} (hn : 0 < n) (hρ : 0 ≤ ρ) (hε : emTwin k q ρ τ ≤ ε) :
    (coshCertificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε (fun _ => hρ)
        (by omega : 0 < 2 * n)).declare (emBase q w ρ n) (univ.erase ⟨1, by omega⟩) ∧
    univ.erase (⟨1, by omega⟩ : Fin k) ≠ univ := by
  refine ⟨?_, fun h => by
    have hb : (⟨1, by omega⟩ : Fin k) ∈ univ.erase ⟨1, by omega⟩ := by
      rw [h]; exact Finset.mem_univ _
    simp at hb⟩
  show boundDeclare _ _ _ _ _ _
  rw [emBase_eq_twoType]
  refine twoType_sharp hk (by omega) ?_ ?_
  · rw [massOf_high hq]
    simp only [coshBlockBound, inner_zero_right, zero_div, Real.exp_zero, one_mul, coshFactor]
    have h1 : 2 * n % 2 = 0 := by omega
    have h2 : 2 * n / 2 = n := by omega
    rw [h1, h2]; push_cast; ring
  · rw [emX_eq_ratio hq hqw ρ τ hn]; exact hε

/-- **Exact threshold, exact means.**  For `k ≥ 2`, `m = 2n ≥ 2`, `q ≠ 0`, a unit `w ⊥ q`,
`ρ ≥ 0`: some sound exact-mean certificate declares on `emBase` before fetching every
block iff `emTwin ≤ ε`. -/
theorem exactmean_proper_stop_iff {q w : Vec d} (hq : q ≠ 0) (hw : ‖w‖ = 1)
    (hqw : inner ℝ q w = 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) {n : ℕ} (hn : 0 < n) (hρ : 0 ≤ ρ) :
    (∃ C : EMCertificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε (2 * n),
      ∃ S, S ≠ univ ∧ C.declare (emBase q w ρ n) S) ↔ emTwin k q ρ τ ≤ ε := by
  constructor
  · rintro ⟨C, S, hS, hd⟩
    by_contra h
    push_neg at h
    exact hS (exactmean_price_of_certainty hq hw hqw hk hn hρ h C hd)
  · intro h
    obtain ⟨h1, h2⟩ := exactmean_threshold_sharp (k := k) hq hqw hk hn hρ h (w := w)
    exact ⟨_, _, h2, h1⟩

end ExactSharp

/-! ## (3) Exact means for every block size; odd `m` -/

section General

/-- The high block for exact mean `0`: `⌊m/2⌋` keys at `+ρq/‖q‖`, as many at `-ρq/‖q‖`,
and (odd `m`) one key at `0`. -/
def emHigh (q : Vec d) (ρ : ℝ) (m : ℕ) : Fin m → Vec d := fun t => emKey q 0 ρ (sgn m t)

/-- The low block for exact mean `0`: the same sign pattern along `ρ w`. -/
def emLow (w : Vec d) (ρ : ℝ) (m : ℕ) : Fin m → Vec d := fun t => sgn m t • (ρ • w)

/-- The exact-mean twin family for block size `m`: blocks satisfying `P` high, others low. -/
def emGen (q w : Vec d) (ρ : ℝ) (m : ℕ) (P : Fin k → Prop) [DecidablePred P] : Cache d k m :=
  twoType (emHigh q ρ m) (emLow w ρ m) P

/-- The exact-mean instance for block size `m`: block `0` high, the others low. -/
def emGenBase (q w : Vec d) (ρ : ℝ) (m : ℕ) : Cache d k m :=
  emGen q w ρ m fun j : Fin k => j.val = 0

/-- The low/high mass ratio `m / ((m mod 2) + 2⌊m/2⌋ cosh (‖q‖ρ/τ))`. -/
def emRatio (m : ℕ) (q : Vec d) (ρ τ : ℝ) : ℝ := (m : ℝ) / coshFactor m (‖q‖ * ρ / τ)

theorem coshFactor_ge (m : ℕ) (a : ℝ) : (m : ℝ) ≤ coshFactor m a := by
  unfold coshFactor
  have h : ((m % 2 : ℕ) : ℝ) + 2 * ((m / 2 : ℕ) : ℝ) = m := by
    exact_mod_cast Nat.mod_add_div m 2
  have h0 : (0 : ℝ) ≤ ((m / 2 : ℕ) : ℝ) := Nat.cast_nonneg _
  nlinarith [Real.one_le_cosh a]

private theorem sum_sgn_fin (m : ℕ) : ∑ t : Fin m, sgn m t = 0 := by
  rw [Fin.sum_univ_eq_sum_range (fun r => sgn m r)]
  exact sum_range_sgn_zero m

private theorem sgn_zero (hm : 2 ≤ m) : sgn m 0 = 1 := by
  simp [sgn, TauGap.ExactMean.sgnH, show 0 < m / 2 by omega]

theorem massOf_emHigh (q : Vec d) {ρ : ℝ} (hρ : 0 ≤ ρ) (τ : ℝ) (m : ℕ) :
    massOf q τ (emHigh q ρ m) = coshFactor m (‖q‖ * ρ / τ) := by
  have h := (exact_mean_vector_attained m q 0 hρ τ).2.2
  rw [inner_zero_right, zero_div, Real.exp_zero, one_mul] at h
  exact h

theorem massOf_emLow {q w : Vec d} (hqw : inner ℝ q w = 0) (ρ τ : ℝ) (m : ℕ) :
    massOf q τ (emLow w ρ m) = m := by
  unfold massOf emLow
  simp [inner_smul_right, hqw]

theorem emRatio_eq {q w : Vec d} (hqw : inner ℝ q w = 0) {ρ : ℝ} (hρ : 0 ≤ ρ) (τ : ℝ)
    (m : ℕ) : massOf q τ (emLow w ρ m) / massOf q τ (emHigh q ρ m) = emRatio m q ρ τ := by
  rw [massOf_emHigh q hρ, massOf_emLow hqw]; rfl

theorem emRatio_nonneg (m : ℕ) (q : Vec d) (ρ τ : ℝ) : 0 ≤ emRatio m q ρ τ :=
  div_nonneg (Nat.cast_nonneg _) (coshFactor_nonneg _ _)

theorem emGen_consistent {q w : Vec d} (hq : q ≠ 0) (hw : ‖w‖ = 1) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (hm : 2 ≤ m) (P : Fin k → Prop) [DecidablePred P] :
    ExactConsistent (fun _ => 0) (fun _ => ρ) (emGen q w ρ m P) := by
  have hA := exact_mean_vector_attained m q 0 hρ 1
  have hlow : ∀ t : Fin m, ‖emLow w ρ m t - 0‖ = |sgn m t| * ρ := by
    intro t
    rw [sub_zero, emLow, norm_smul, norm_smul, hw, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_nonneg hρ, mul_one]
  have hs0 : sgn m ((⟨0, by omega⟩ : Fin m) : ℕ) = 1 := sgn_zero hm
  have hhigh0 : ‖emHigh q ρ m ⟨0, by omega⟩ - 0‖ = ρ := by
    have hn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
    simp only [emHigh, hs0, emKey, zero_add, sub_zero, one_smul, norm_smul, Real.norm_eq_abs,
      abs_div, abs_norm, abs_of_nonneg hρ]
    field_simp
  refine ⟨fun j => ?_, fun j t => ?_, fun j => ⟨⟨0, by omega⟩, ?_⟩⟩
  · by_cases hj : P j
    · simp only [emGen, twoType, hj, if_true]
      exact hA.1
    · simp only [emGen, twoType, hj, if_false, emLow]
      rw [← Finset.sum_smul, sum_sgn_fin, zero_smul, smul_zero]
  · by_cases hj : P j
    · simp only [emGen, twoType, hj, if_true]
      exact hA.2.1 t
    · simp only [emGen, twoType, hj, if_false]
      rw [hlow]
      have := abs_sgn_le m t
      nlinarith
  · by_cases hj : P j
    · simp only [emGen, twoType, hj, if_true]
      exact hhigh0
    · simp only [emGen, twoType, hj, if_false]
      rw [hlow, hs0, abs_one, one_mul]

/-- **Price of certainty under exact means, every block size `m ≥ 2`.**  For `k ≥ 2`,
`q ≠ 0`, a unit `w ⊥ q`, `ρ ≥ 0` and `ε < 1/(2 + (k-2) emRatio m)`, every sound
exact-mean certificate declares on `emGenBase` only after fetching all `k` blocks. -/
theorem exactmean_price_general {q w : Vec d} (hq : q ≠ 0) (hw : ‖w‖ = 1)
    (hqw : inner ℝ q w = 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) (hm : 2 ≤ m) (hρ : 0 ≤ ρ)
    (hε : ε < twinX k (emRatio m q ρ τ))
    (C : EMCertificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε m)
    {S : Finset (Fin k)} (hS : C.declare (emGenBase q w ρ m) S) : S = univ := by
  refine twoType_price hk (by omega) ?_ (Cons := ExactConsistent (fun _ => 0) (fun _ => ρ))
    (fun P _ => emGen_consistent hq hw hρ hm P) C.declare C.agree C.sound
    (by rwa [emRatio_eq hqw hρ]) hS
  rw [massOf_emHigh q hρ, massOf_emLow hqw]
  exact coshFactor_ge m _

/-- Fetching block `0` of `emGenBase` alone gives `TV = (k-1)y/(1+(k-1)y)`,
`y = emRatio m`. -/
theorem emGenBase_fetchTV_first {q w : Vec d} (hqw : inner ℝ q w = 0) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (τ : ℝ) (hk : 1 ≤ k) (hm : 0 < m) :
    fetchTV q τ (emGenBase (k := k) q w ρ m) {⟨0, hk⟩} = oracleX k (emRatio m q ρ τ) := by
  rw [← emRatio_eq hqw hρ]
  exact twoType_fetchTV_first q τ _ _ hk hm

/-- **Sharpness, every block size `m ≥ 1`.**  If `1/(2 + (k-2) emRatio m) ≤ ε`, the sound
cosh certificate declares on `emGenBase` at `univ.erase 1`. -/
theorem exactmean_threshold_sharp_general {q w : Vec d} (hqw : inner ℝ q w = 0)
    {ρ τ ε : ℝ} (hk : 2 ≤ k) (hm : 0 < m) (hρ : 0 ≤ ρ)
    (hε : twinX k (emRatio m q ρ τ) ≤ ε) :
    (coshCertificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε (fun _ => hρ)
        hm).declare (emGenBase q w ρ m) (univ.erase ⟨1, by omega⟩) := by
  show boundDeclare _ _ _ _ _ _
  refine twoType_sharp hk hm ?_ (by rwa [emRatio_eq hqw hρ])
  rw [massOf_emHigh q hρ]
  simp only [coshBlockBound, inner_zero_right, zero_div, Real.exp_zero, one_mul]

/-- **Headline, exact means, every block size `m ≥ 2`.**  For `k ≥ 2`, `q ≠ 0`, a unit
`w ⊥ q`, `ρ ≥ 0`, `y = emRatio m q ρ τ` and `(k-1)y/(1+(k-1)y) ≤ ε < 1/(2+(k-2)y)`:
1. `emGenBase` is consistent with the exact-mean summaries (mean `0`, exact radius `ρ`);
2. its top-scoring key is key `0` of block `0`;
3. fetching block `0` alone gives `TV ≤ ε`;
4. every sound exact-mean certificate fetches all `k` blocks.
The upper end is exact: see `exactmean_threshold_sharp_general`. -/
theorem exactmean_price_general_headline {q w : Vec d} (hq : q ≠ 0) (hw : ‖w‖ = 1)
    (hqw : inner ℝ q w = 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) (hm : 2 ≤ m) (hρ : 0 ≤ ρ)
    (hlo : oracleX k (emRatio m q ρ τ) ≤ ε) (hhi : ε < twinX k (emRatio m q ρ τ)) :
    ExactConsistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) (emGenBase (k := k) q w ρ m) ∧
    (∀ (j : Fin k) (t : Fin m), inner ℝ q (emGenBase (k := k) q w ρ m j t) ≤
      inner ℝ q (emGenBase (k := k) q w ρ m ⟨0, by omega⟩ ⟨0, by omega⟩)) ∧
    fetchTV q τ (emGenBase (k := k) q w ρ m) {(⟨0, by omega⟩ : Fin k)} ≤ ε ∧
    ∀ C : EMCertificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε m,
      ∀ S : Finset (Fin k), C.declare (emGenBase q w ρ m) S → S = univ := by
  refine ⟨emGen_consistent hq hw hρ hm _, ?_, ?_, fun C S hS =>
    exactmean_price_general hq hw hqw hk hm hρ hhi C hS⟩
  · intro j t
    have h0 : 0 ≤ ‖q‖ * ρ := mul_nonneg (norm_nonneg _) hρ
    have hs0 : sgn m ((⟨0, by omega⟩ : Fin m) : ℕ) = 1 := sgn_zero hm
    have htop : inner ℝ q (emGenBase (k := k) q w ρ m ⟨0, by omega⟩ ⟨0, by omega⟩) =
        ‖q‖ * ρ := by
      simp only [emGenBase, emGen, twoType, if_true, emHigh, inner_emKey, inner_zero_right, hs0]
      ring
    rw [htop]
    have hst := abs_sgn_le m t
    have hst' : sgn m t ≤ 1 := (abs_le.1 hst).2
    by_cases hj : j.val = 0
    · simp only [emGenBase, emGen, twoType, hj, if_true, emHigh, inner_emKey, inner_zero_right]
      nlinarith
    · simp only [emGenBase, emGen, twoType, hj, if_false, emLow, inner_smul_right, hqw]
      linarith
  · rw [emGenBase_fetchTV_first hqw hρ τ (by omega) (by omega)]; exact hlo

/-- `emRatio (2n+1) = (2n+1) / (2n cosh (‖q‖ρ/τ) + 1)`. -/
theorem emRatio_odd (n : ℕ) (q : Vec d) (ρ τ : ℝ) :
    emRatio (2 * n + 1) q ρ τ = (2 * n + 1 : ℝ) / (2 * n * Real.cosh (‖q‖ * ρ / τ) + 1) := by
  have h1 : (2 * n + 1) % 2 = 1 := by omega
  have h2 : (2 * n + 1) / 2 = n := by omega
  simp only [emRatio, coshFactor, h1, h2]
  push_cast
  ring_nf

/-- `emRatio (2n) = sech (‖q‖ρ/τ)` for `n ≥ 1`: the even case is `TauGap.ExactMean`'s `emX`. -/
theorem emRatio_even {n : ℕ} (hn : 0 < n) (q : Vec d) (ρ τ : ℝ) :
    emRatio (2 * n) q ρ τ = emX q ρ τ := by
  have h1 : (2 * n) % 2 = 0 := by omega
  have h2 : (2 * n) / 2 = n := by omega
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hc := (Real.cosh_pos (‖q‖ * ρ / τ)).ne'
  simp only [emRatio, coshFactor, h1, h2, emX]
  push_cast
  field_simp
  ring

/-- **Price of certainty under exact means, odd block size `m = 2n+1`** (`n` pairs and one
key at the mean).  For `k ≥ 2`, `n ≥ 1`, `q ≠ 0`, a unit `w ⊥ q`, `ρ ≥ 0`, write
`y = (2n+1)/(2n cosh (‖q‖ρ/τ) + 1)` and assume `(k-1)y/(1+(k-1)y) ≤ ε < 1/(2+(k-2)y)`.
Then `emGenBase` is exact-mean consistent, fetching block `0` gives `TV ≤ ε`, and every
sound exact-mean certificate fetches all `k` blocks. -/
theorem exactmean_price_of_certainty_odd {q w : Vec d} (hq : q ≠ 0) (hw : ‖w‖ = 1)
    (hqw : inner ℝ q w = 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) {n : ℕ} (hn : 0 < n) (hρ : 0 ≤ ρ)
    (hlo : oracleX k ((2 * n + 1 : ℝ) / (2 * n * Real.cosh (‖q‖ * ρ / τ) + 1)) ≤ ε)
    (hhi : ε < twinX k ((2 * n + 1 : ℝ) / (2 * n * Real.cosh (‖q‖ * ρ / τ) + 1))) :
    ExactConsistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ)
      (emGenBase (k := k) q w ρ (2 * n + 1)) ∧
    fetchTV q τ (emGenBase (k := k) q w ρ (2 * n + 1)) {(⟨0, by omega⟩ : Fin k)} ≤ ε ∧
    ∀ C : EMCertificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε (2 * n + 1),
      ∀ S : Finset (Fin k), C.declare (emGenBase q w ρ (2 * n + 1)) S → S = univ := by
  rw [← emRatio_odd] at hlo hhi
  obtain ⟨h1, -, h3, h4⟩ :=
    exactmean_price_general_headline (k := k) hq hw hqw hk (by omega) hρ hlo hhi
  exact ⟨h1, h3, h4⟩

/-- The odd window is nonempty iff `y < windowRoot k`, `y = emRatio (2n+1)`. -/
theorem exactmean_odd_window_nonempty_iff (hk : 2 ≤ k) (n : ℕ) (q : Vec d) (ρ τ : ℝ) :
    (∃ ε : ℝ, oracleX k (emRatio (2 * n + 1) q ρ τ) ≤ ε ∧
        ε < twinX k (emRatio (2 * n + 1) q ρ τ)) ↔
      emRatio (2 * n + 1) q ρ τ < windowRoot k :=
  (window_nonempty_iff_x hk (emRatio_nonneg _ q ρ τ)).2

/-- `sech (‖q‖ρ/τ) ≤ (2n+1)/(2n cosh (‖q‖ρ/τ) + 1)`: one key pinned at the mean makes the
low/high ratio larger. -/
theorem emX_le_emRatio_odd (n : ℕ) (q : Vec d) (ρ τ : ℝ) :
    emX q ρ τ ≤ emRatio (2 * n + 1) q ρ τ := by
  rw [emRatio_odd, emX]
  set a := Real.cosh (‖q‖ * ρ / τ)
  have ha : 1 ≤ a := Real.one_le_cosh _
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  rw [inv_eq_one_div, div_le_div_iff₀ (by linarith) (by nlinarith)]
  nlinarith

/-- **The odd window ends no later than the even one**: `1/(2+(k-2)y_odd) ≤ emTwin`. -/
theorem twinX_odd_le_emTwin (hk : 2 ≤ k) (n : ℕ) (q : Vec d) (ρ τ : ℝ) :
    twinX k (emRatio (2 * n + 1) q ρ τ) ≤ emTwin k q ρ τ := by
  unfold emTwin twinX
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have h := emX_le_emRatio_odd n q ρ τ
  have h0 := emX_pos q ρ τ
  apply one_div_le_one_div_of_le (by nlinarith)
  nlinarith

end General

end TauGap.ModelLink
