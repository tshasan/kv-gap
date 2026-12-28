import TauGap.AnyOutputPrice

/-!
# TauGap.AnyOutputAttain

The any-output price of certainty `r*` of `TauGap.AnyOutput.any_output_price` is **exact**:
on the price instance with one key per block and one unfetched block `j ≠ 0`, an explicit
output rule is certified to exactly `r*`, so `r*` is the minimax certified TV error there.

## Why

With every block but one token `t` fetched, all twins share the fetched logits, and the
full softmax of a twin is the mixture `(1 - μ) · p_S + μ · δ_t` of the sparse softmax
`p_S` over the fetched tokens and the point mass at `t`, where `μ` is the mass of `t`
(`softmax_eq_mixOut`).  Two such mixtures are at TV distance exactly `|θ - θ'|`
(`tvDist_mixOut`).  So the twin set is a TV segment parametrized by `μ`, which is monotone
in the unfetched logit, and its Chebyshev centre is the midpoint mixture.

## Results

* Finite model (`Fin n` tokens, token `t` unfetched, its logit ranging over `[lo, hi]`,
  all other logits fixed): `finite_radius_isLeast` — the least `ε` for which some single
  output is within `ε` of the softmax of every twin is
  `(massOf Z hi - massOf Z lo) / 2`, `massOf Z v = e^v / (Z + e^v)`, `Z` the fetched mass.
* Instance (`baseCache` with `m = 1`, `S = univ.erase j`, `j ≠ 0`, `q ≠ 0`, `ρ ≥ 0`,
  `τ > 0`, `k ≥ 2`): `attainRule_certified` — the rule
  `(1 - θ*) · p_S + θ* · δ_{token j}`, `θ* = (x/(1+(k-1)x) + 1/(2+(k-2)x)) / 2`, is a
  `CacheRule` certified to `r*`; `any_output_price_sharp` — `r*` is the least `ε` for
  which some `CacheRule` is certified to `ε` at `(baseCache, univ.erase j)`.

Link between the two: in the instance the unfetched logit is `⟨q, key_j⟩ / τ` with
`‖key_j‖ = ρ`, so by Cauchy–Schwarz it lies in `[-‖q‖ρ/τ, ‖q‖ρ/τ]`, which is the
interval `[lo, hi]` of the finite model; the endpoints are attained by `∓ρ q/‖q‖`.

The optimal output being the Chebyshev centre of the information set is the classical
central-algorithm fact of information-based complexity (Traub, Wasilkowski and
Woźniakowski); what is computed here is that centre for this softmax instance.
-/

namespace TauGap.AnyOutputAttain

open Finset
open scoped BigOperators
open TauGap.MassPrice TauGap.AnyOutput

/-! ## Mixtures of the sparse softmax with a point mass -/

section Mixture

variable {n : ℕ}

/-- Point mass at token `t`. -/
def pointMass (t : Fin n) : Fin n → ℝ := fun i => if i = t then 1 else 0

/-- `(1 - θ) · p_S + θ · δ_t`, with `p_S` the sparse softmax over every token but `t`. -/
noncomputable def mixOut (θ : ℝ) (s : Fin n → ℝ) (t : Fin n) : Fin n → ℝ :=
  fun i => (1 - θ) * sparseSoftmax s (univ.erase t) i + θ * pointMass t i

/-- Softmax mass of token `t`. -/
noncomputable def massAt (s : Fin n → ℝ) (t : Fin n) : ℝ :=
  Real.exp (s t) / ∑ i, Real.exp (s i)

/-- Mass of a token at logit `v` when the other tokens carry mass `Z`. -/
noncomputable def massOf (Z v : ℝ) : ℝ := Real.exp v / (Z + Real.exp v)

private theorem sum_exp_split (s : Fin n → ℝ) (t : Fin n) :
    ∑ i, Real.exp (s i) = Real.exp (s t) + fetchedMass s (univ.erase t) := by
  unfold fetchedMass
  exact (Finset.add_sum_erase _ _ (Finset.mem_univ t)).symm

theorem massAt_eq_massOf (s : Fin n → ℝ) (t : Fin n) :
    massAt s t = massOf (fetchedMass s (univ.erase t)) (s t) := by
  unfold massAt massOf
  rw [sum_exp_split, add_comm]

/-- The full softmax is the mixture with weight the mass of `t`. -/
theorem softmax_eq_mixOut (s : Fin n → ℝ) {t : Fin n} (hT : (univ.erase t).Nonempty) :
    softmaxDist (fun i => Real.exp (s i)) = mixOut (massAt s t) s t := by
  have hZT : 0 < fetchedMass s (univ.erase t) := fetchedMass_pos hT
  have hsplit := sum_exp_split s t
  have het := Real.exp_pos (s t)
  have hZ : 0 < ∑ i, Real.exp (s i) := by rw [hsplit]; linarith
  funext i
  unfold softmaxDist mixOut massAt pointMass
  by_cases hi : i = t
  · subst hi
    rw [sparseSoftmax_of_not_mem (by simp)]
    simp
  · rw [sparseSoftmax_of_mem (by simp [hi])]
    simp only [hi, if_false, mul_zero, add_zero]
    rw [hsplit] at hZ ⊢
    field_simp
    ring

/-- Two mixtures are at TV distance `|θ - θ'|`. -/
theorem tvDist_mixOut (θ θ' : ℝ) (s : Fin n → ℝ) {t : Fin n}
    (hT : (univ.erase t).Nonempty) :
    tvDist (mixOut θ s t) (mixOut θ' s t) = |θ - θ'| := by
  have hZT : 0 < fetchedMass s (univ.erase t) := fetchedMass_pos hT
  unfold tvDist
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ t)]
  have ht : mixOut θ s t t - mixOut θ' s t t = θ - θ' := by
    unfold mixOut pointMass
    rw [sparseSoftmax_of_not_mem (by simp)]
    simp
  have hrest : ∀ i ∈ univ.erase t, |mixOut θ s t i - mixOut θ' s t i| =
      |θ - θ'| * (Real.exp (s i) / fetchedMass s (univ.erase t)) := by
    intro i hi
    have hit : i ≠ t := Finset.ne_of_mem_erase hi
    unfold mixOut pointMass
    rw [sparseSoftmax_of_mem hi]
    simp only [hit, if_false, mul_zero, add_zero]
    rw [show (1 - θ) * (Real.exp (s i) / fetchedMass s (univ.erase t)) -
        (1 - θ') * (Real.exp (s i) / fetchedMass s (univ.erase t)) =
        (θ' - θ) * (Real.exp (s i) / fetchedMass s (univ.erase t)) by ring,
      abs_mul, abs_sub_comm, abs_of_pos (div_pos (Real.exp_pos _) hZT)]
  rw [ht, Finset.sum_congr rfl hrest, ← Finset.mul_sum, ← Finset.sum_div]
  have : (∑ i ∈ univ.erase t, Real.exp (s i)) / fetchedMass s (univ.erase t) = 1 :=
    div_self hZT.ne'
  rw [this]
  ring

/-- The mixture depends only on the logits of the tokens other than `t`. -/
theorem mixOut_congr (θ : ℝ) {s s' : Fin n → ℝ} {t : Fin n}
    (h : ∀ i, i ≠ t → s i = s' i) : mixOut θ s t = mixOut θ s' t := by
  have hF : fetchedMass s (univ.erase t) = fetchedMass s' (univ.erase t) :=
    Finset.sum_congr rfl fun i hi => by rw [h i (Finset.ne_of_mem_erase hi)]
  funext i
  unfold mixOut sparseSoftmax
  by_cases hi : i ∈ univ.erase t
  · rw [if_pos hi, if_pos hi, hF, h i (Finset.ne_of_mem_erase hi)]
  · rw [if_neg hi, if_neg hi]

theorem massOf_mono {Z : ℝ} (hZ : 0 < Z) {v v' : ℝ} (h : v ≤ v') :
    massOf Z v ≤ massOf Z v' := by
  unfold massOf
  have h1 := Real.exp_pos v
  have h2 := Real.exp_pos v'
  have h3 := Real.exp_le_exp.mpr h
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith

/-- Twins of `s₀` in the finite model: same logits off `t`, logit of `t` in `[lo, hi]`. -/
def finiteTwins (s₀ : Fin n → ℝ) (t : Fin n) (lo hi : ℝ) : Set (Fin n → ℝ) :=
  {s | (∀ i, i ≠ t → s i = s₀ i) ∧ lo ≤ s t ∧ s t ≤ hi}

/-- **Finite model, upper bound.**  The midpoint mixture is within
`(massOf Z hi - massOf Z lo) / 2` of the softmax of every twin. -/
theorem finite_midpoint_certified (s₀ : Fin n → ℝ) {t : Fin n}
    (hT : (univ.erase t).Nonempty) {lo hi : ℝ} {s : Fin n → ℝ}
    (hs : s ∈ finiteTwins s₀ t lo hi) :
    tvDist (mixOut ((massOf (fetchedMass s₀ (univ.erase t)) lo +
        massOf (fetchedMass s₀ (univ.erase t)) hi) / 2) s₀ t)
      (softmaxDist fun i => Real.exp (s i)) ≤
      (massOf (fetchedMass s₀ (univ.erase t)) hi -
        massOf (fetchedMass s₀ (univ.erase t)) lo) / 2 := by
  obtain ⟨hoff, hlo, hhi⟩ := hs
  have hF : fetchedMass s (univ.erase t) = fetchedMass s₀ (univ.erase t) :=
    Finset.sum_congr rfl fun i hi => by rw [hoff i (Finset.ne_of_mem_erase hi)]
  have hZ : 0 < fetchedMass s₀ (univ.erase t) := fetchedMass_pos hT
  rw [softmax_eq_mixOut s hT, mixOut_congr _ (fun i hi => (hoff i hi).symm),
    tvDist_mixOut _ _ _ hT, massAt_eq_massOf, hF]
  have h1 := massOf_mono hZ hlo
  have h2 := massOf_mono hZ hhi
  rw [abs_le]
  constructor <;> linarith

/-- **Finite model, exact radius.**  If `lo ≤ hi`, the least `ε` such that one output is
within `ε` in TV of the softmax of every twin is `(massOf Z hi - massOf Z lo) / 2`,
with `Z` the fetched mass. -/
theorem finite_radius_isLeast (s₀ : Fin n → ℝ) {t : Fin n}
    (hT : (univ.erase t).Nonempty) {lo hi : ℝ} (hlh : lo ≤ hi) :
    IsLeast {ε | ∃ p : Fin n → ℝ, ∀ s ∈ finiteTwins s₀ t lo hi,
        tvDist p (softmaxDist fun i => Real.exp (s i)) ≤ ε}
      ((massOf (fetchedMass s₀ (univ.erase t)) hi -
        massOf (fetchedMass s₀ (univ.erase t)) lo) / 2) := by
  refine ⟨⟨_, fun s hs => finite_midpoint_certified s₀ hT hs⟩, ?_⟩
  rintro ε ⟨p, hp⟩
  set Z := fetchedMass s₀ (univ.erase t)
  have hmem : ∀ v, lo ≤ v → v ≤ hi → Function.update s₀ t v ∈ finiteTwins s₀ t lo hi :=
    fun v h1 h2 => ⟨fun i hi => Function.update_of_ne hi _ _, by simpa using h1,
      by simpa using h2⟩
  have hsm : ∀ v, softmaxDist (fun i => Real.exp (Function.update s₀ t v i)) =
      mixOut (massOf Z v) s₀ t := by
    intro v
    rw [softmax_eq_mixOut _ hT, massAt_eq_massOf,
      mixOut_congr _ (fun i hi => Function.update_of_ne hi _ _)]
    have : fetchedMass (Function.update s₀ t v) (univ.erase t) = Z :=
      Finset.sum_congr rfl fun i hi => by
        rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]
    rw [this, Function.update_self]
  have hlo := hp _ (hmem lo le_rfl hlh)
  have hhi := hp _ (hmem hi hlh le_rfl)
  rw [hsm] at hlo hhi
  have hd := half_tvDist_le_max p (mixOut (massOf Z lo) s₀ t) (mixOut (massOf Z hi) s₀ t)
  rw [tvDist_mixOut _ _ _ hT, abs_sub_comm] at hd
  have hZ : 0 < Z := fetchedMass_pos hT
  have hmono := massOf_mono hZ hlh
  rw [abs_of_nonneg (by linarith)] at hd
  exact hd.trans (max_le hlo hhi)

end Mixture

/-! ## The price instance with one key per block -/

section Instance

variable {d k : ℕ}

/-- The token of block `j` when every block holds one key. -/
def tok (j : Fin k) : Fin (k * 1) := finProdFinEquiv (j, 0)

theorem tokensOf_erase (j : Fin k) :
    tokensOf (m := 1) (univ.erase j) = univ.erase (tok j) := by
  ext i
  simp only [tokensOf, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_erase,
    and_true]
  constructor
  · rintro h rfl
    simp [tok] at h
  · intro h h'
    apply h
    unfold tok
    rw [← Equiv.symm_apply_eq]
    exact Prod.ext h' (Subsingleton.elim _ _)

/-- The output rule `(1 - θ) · p_S + θ · δ_t`: the sparse softmax over the fetched tokens
mixed with a fixed point mass.  It reads only the fetched keys. -/
noncomputable def mixRule (q : Vec d) (τ : ℝ) (c : Fin k → Vec d) (ρ : Fin k → ℝ) {m : ℕ}
    (θ : ℝ) (t : Fin (k * m)) : CacheRule c ρ m where
  out D S := fun i =>
    (1 - θ) * sparseSoftmax (logits q τ D) (tokensOf (m := m) S) i + θ * pointMass t i
  agree D D' S hD hD' h := by
    have := (sparseRule (m := m) q τ c ρ).agree D D' S hD hD' h
    change sparseSoftmax (logits q τ D) (tokensOf (m := m) S) =
      sparseSoftmax (logits q τ D') (tokensOf (m := m) S) at this
    simp only [this]

/-- The optimal mixture weight `θ* = (x/(1+(k-1)x) + 1/(2+(k-2)x)) / 2`,
`x = exp (-2 ‖q‖ ρ / τ)`: the midpoint of the extreme masses of the unfetched block. -/
noncomputable def thetaStar (k : ℕ) (q : Vec d) (ρ τ : ℝ) : ℝ :=
  (Real.exp (-2 * (‖q‖ * ρ) / τ) / (1 + ((k : ℝ) - 1) * Real.exp (-2 * (‖q‖ * ρ) / τ)) +
    1 / (2 + ((k : ℝ) - 2) * Real.exp (-2 * (‖q‖ * ρ) / τ))) / 2

private theorem at_inner_topKey {q : Vec d} (hq : q ≠ 0) (ρ : ℝ) :
    inner ℝ q (topKey q ρ) = ‖q‖ * ρ := by
  have hn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
  simp only [topKey, inner_smul_right, real_inner_self_eq_norm_sq]
  field_simp

private theorem at_exp_neg_eq (a τ : ℝ) :
    Real.exp (-a / τ) = Real.exp (a / τ) * Real.exp (-2 * a / τ) := by
  rw [← Real.exp_add]; congr 1; ring

private theorem at_blockMass_base {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ) (i : Fin k) :
    blockMass q τ (baseCache (m := 1) q ρ) i =
      if i.val = 0 then Real.exp (‖q‖ * ρ / τ)
      else Real.exp (‖q‖ * ρ / τ) * Real.exp (-2 * (‖q‖ * ρ) / τ) := by
  rw [← at_exp_neg_eq]
  by_cases hi : i.val = 0 <;>
    simp [blockMass, baseCache, signCache, hi, inner_neg_right, at_inner_topKey hq]

private theorem at_sum_exp_logits (q : Vec d) (τ : ℝ) {m : ℕ} (D : Cache d k m) :
    ∑ i, Real.exp (logits q τ D i) = ∑ j, blockMass q τ D j := by
  rw [← Equiv.sum_comp (finProdFinEquiv : Fin k × Fin m ≃ Fin (k * m))]
  simp only [logits, Equiv.symm_apply_apply]
  rw [Fintype.sum_prod_type]
  rfl

/-- Fetched block mass of `baseCache` off block `j ≠ 0`: `A + (k-2) A x`. -/
private theorem at_sum_erase_base {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ) (hk : 2 ≤ k)
    {j : Fin k} (hj : j.val ≠ 0) :
    ∑ i ∈ univ.erase j, blockMass q τ (baseCache (m := 1) q ρ) i =
      Real.exp (‖q‖ * ρ / τ) +
        ((k : ℝ) - 2) * (Real.exp (‖q‖ * ρ / τ) * Real.exp (-2 * (‖q‖ * ρ) / τ)) := by
  set a : Fin k := ⟨0, by omega⟩
  have ha : a ∈ univ.erase j :=
    Finset.mem_erase.mpr ⟨fun h => hj (by rw [← h]), Finset.mem_univ _⟩
  rw [← Finset.add_sum_erase _ _ ha, at_blockMass_base hq]
  have hrest : ∀ i ∈ (univ.erase j).erase a, blockMass q τ (baseCache (m := 1) q ρ) i =
      Real.exp (‖q‖ * ρ / τ) * Real.exp (-2 * (‖q‖ * ρ) / τ) := by
    intro i hi
    rw [at_blockMass_base hq]
    have : ¬ i.val = 0 := fun h => Finset.ne_of_mem_erase hi (Fin.ext h)
    simp [this]
  rw [Finset.sum_congr rfl hrest, Finset.sum_const, Finset.card_erase_of_mem ha,
    Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, show k - 1 - 1 = k - 2 by omega, Nat.cast_sub hk]
  simp [a]

/-- **Attainment.**  On `baseCache` with one key per block, `q ≠ 0`, `τ > 0`,
`k ≥ 2` and the fetched set `univ.erase j` with `j ≠ 0`, the rule
`(1 - θ*) · p_S + θ* · δ_{token j}` is certified to exactly `r* = radiusThreshold k q ρ τ`:
its output is within `r*` in TV of the full softmax of every consistent cache that agrees
with `baseCache` off block `j`. -/
theorem attainRule_certified {q : Vec d} (hq : q ≠ 0) {ρ τ : ℝ} (hk : 2 ≤ k)
    (hτ : 0 < τ) {j : Fin k} (hj : j.val ≠ 0) :
    CertifiedAt (mixRule q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) (m := 1)
        (thetaStar k q ρ τ) (tok j))
      (fullSoftmax q τ) (radiusThreshold k q ρ τ) (baseCache q ρ) (univ.erase j) := by
  intro D' hD' hA
  set a : Fin k := ⟨0, by omega⟩
  have haj : a ≠ j := fun h => hj (by rw [← h])
  have hT : (univ.erase (tok j)).Nonempty :=
    ⟨tok a, Finset.mem_erase.mpr ⟨fun h => haj (by
      have := congrArg (fun i => (finProdFinEquiv.symm i).1) h
      simpa [tok] using this), Finset.mem_univ _⟩⟩
  change tvDist (fun i => (1 - thetaStar k q ρ τ) *
      sparseSoftmax (logits q τ D') (tokensOf (m := 1) (univ.erase j)) i +
      thetaStar k q ρ τ * pointMass (tok j) i) (fullSoftmax q τ D') ≤ _
  rw [tokensOf_erase]
  change tvDist (mixOut (thetaStar k q ρ τ) (logits q τ D') (tok j))
    (softmaxDist fun i => Real.exp (logits q τ D' i)) ≤ _
  rw [softmax_eq_mixOut _ hT, tvDist_mixOut _ _ _ hT]
  -- the mass of the unfetched token
  set A := Real.exp (‖q‖ * ρ / τ) with hAdef
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ) with hxdef
  set w := Real.exp (inner ℝ q (D' j 0) / τ) with hwdef
  set C := A + ((k : ℝ) - 2) * (A * x) with hC
  have hmass : massAt (logits q τ D') (tok j) = w / (w + C) := by
    unfold massAt
    rw [at_sum_exp_logits, ← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
    have h1 : Real.exp (logits q τ D' (tok j)) = w := by simp [logits, tok, w]
    have h2 : blockMass q τ D' j = w := by simp [blockMass, w]
    have h3 : ∑ i ∈ univ.erase j, blockMass q τ D' i =
        ∑ i ∈ univ.erase j, blockMass q τ (baseCache (m := 1) q ρ) i :=
      Finset.sum_congr rfl fun i hi => by unfold blockMass; rw [hA i hi]
    rw [h1, h2, h3, at_sum_erase_base hq ρ τ hk hj]
  rw [hmass]
  -- the unfetched logit lies in `[-‖q‖ρ/τ, ‖q‖ρ/τ]`
  have hnorm : ‖D' j 0‖ ≤ ρ := by simpa using hD'.1 j 0
  have hin : |inner ℝ q (D' j 0)| ≤ ‖q‖ * ρ :=
    (abs_real_inner_le_norm q _).trans (mul_le_mul_of_nonneg_left hnorm (norm_nonneg q))
  have hwhi : w ≤ A := Real.exp_le_exp.mpr
    (div_le_div_of_nonneg_right (le_of_abs_le hin) hτ.le)
  have hwlo : A * x ≤ w := by
    rw [hAdef, hxdef, ← at_exp_neg_eq]
    exact Real.exp_le_exp.mpr (div_le_div_of_nonneg_right
      (by linarith [neg_abs_le (inner ℝ q (D' j 0))]) hτ.le)
  have hApos : 0 < A := Real.exp_pos _
  have hxpos : 0 < x := Real.exp_pos _
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by linarith
  have hwpos : 0 < w := Real.exp_pos _
  have hCpos : 0 < C := by rw [hC]; positivity
  have hD : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  have hD' : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  have hc : 0 ≤ 1 + ((k : ℝ) - 2) * x := by nlinarith
  have hlo : x / (1 + ((k : ℝ) - 1) * x) ≤ w / (w + C) := by
    rw [div_le_div_iff₀ hD (by linarith), hC]
    nlinarith [mul_le_mul_of_nonneg_right hwlo hc]
  have hhi : w / (w + C) ≤ 1 / (2 + ((k : ℝ) - 2) * x) := by
    rw [div_le_div_iff₀ (by linarith) hD', hC]
    nlinarith [mul_le_mul_of_nonneg_right hwhi hc]
  have hr : radiusThreshold k q ρ τ =
      (1 / (2 + ((k : ℝ) - 2) * x) - x / (1 + ((k : ℝ) - 1) * x)) / 2 := by
    unfold radiusThreshold radiusThresholdOf
    rw [← hxdef]
    have e1 := hD.ne'
    have e2 := hD'.ne'
    rw [div_sub_div _ _ e2 e1, div_div,
      div_eq_div_iff (mul_ne_zero (mul_ne_zero two_ne_zero e1) e2)
        (mul_ne_zero (mul_ne_zero e2 e1) two_ne_zero)]
    ring
  have ht : thetaStar k q ρ τ =
      (x / (1 + ((k : ℝ) - 1) * x) + 1 / (2 + ((k : ℝ) - 2) * x)) / 2 := rfl
  rw [hr, ht, abs_le]
  constructor <;> linarith

/-- **The any-output price is sharp.**  On `baseCache` with one key per block, for
`q ≠ 0`, `ρ ≥ 0`, `τ > 0`, `k ≥ 2` and the fetched set `univ.erase j` with `j ≠ 0`:
`r* = radiusThreshold k q ρ τ` is the least `ε` for which some output rule (any real
vector computed from the summaries and the fetched keys) is certified to `ε`.  The lower
bound is `TauGap.AnyOutput.any_output_price`; the minimizer is `mixRule … (thetaStar …)
(tok j)` (`attainRule_certified`). -/
theorem any_output_price_sharp {q : Vec d} (hq : q ≠ 0) {ρ τ : ℝ} (hk : 2 ≤ k)
    (hρ : 0 ≤ ρ) (hτ : 0 < τ) {j : Fin k} (hj : j.val ≠ 0) :
    IsLeast {ε | ∃ R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) 1,
        CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) (univ.erase j)}
      (radiusThreshold k q ρ τ) := by
  refine ⟨⟨_, attainRule_certified hq hk hτ hj⟩, ?_⟩
  rintro ε ⟨R, hR⟩
  have hS : univ.erase j ≠ univ := fun h => by
    have := Finset.mem_univ j
    rw [← h] at this
    simp at this
  exact any_output_price hq hk one_pos hρ R hS hR

end Instance

end TauGap.AnyOutputAttain
