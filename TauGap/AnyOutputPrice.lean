import TauGap.Adversary

/-!
# TauGap.AnyOutputPrice

The price of certainty holds against **every output rule**, not only the renormalized
sparse softmax.

## Setting

An estimator fetches a set `S` of blocks and then outputs an arbitrary real vector on
the tokens (in particular any probability distribution: imputed, interpolated, ...).
The only constraint is that the output is a function of the fetched view: two caches
consistent with the summaries that agree on the fetched blocks get the same output
(`OutputRule`).  Its *certified error* at `(D, S)` is the worst total-variation distance
between its output and the full softmax of a consistent cache agreeing with `D` on `S`.

## Results

* General (any class, any output rule; `half_tvDist_le_of_certified`,
  `half_diam_le_certified`, `half_diam_le_twinSup`): the certified error is at least half
  the TV distance between the full softmaxes of any two twins, i.e. at least half the
  TV diameter of the twin set (radius ≥ diameter / 2).  `interpolatory_certified`: an
  output equal to the target of some twin has certified error at most the diameter.
* Instance (`baseCache`, all centroids `0`, radii `ρ`, `k ≥ 2` blocks of `m ≥ 1` keys;
  `any_output_price`): for every `S ≠ univ` and every output rule, the certified error
  is at least
  `r* = (1 - x)(1 + (k-2) x) / (2 (1 + (k-1) x)(2 + (k-2) x))`, `x = exp (-2 ‖q‖ ρ / τ)`.
  The twin pair is `baseCache` and the cache moving one unfetched block `j ≠ 0` to the
  top key (or, if block `0` is unfetched, moving block `0` to the bottom key).
* `any_output_price_headline`: if `oracleValue ≤ ε < r*`, fetching block `0` alone meets
  `ε` for the sparse output, yet every certified estimator (any output rule, any fetch
  order) must have fetched all `k` blocks.
* `radiusThreshold_le_half_twinThreshold`: `r* ≤ (1 / (2 + (k-2) x)) / 2`, so the any-output
  threshold is at most half of the sparse-output threshold of
  `TauGap.MassPrice.mass_price_of_certainty`; `tendsto_radiusThreshold`: `r* → 1/4` as
  `τ → 0⁺` (the sparse threshold tends to `1/2`).
* `any_output_price_low_temperature`: for every `ρ > 0` and `0 < ε < 1/4`, the headline
  holds for all sufficiently small `τ > 0`.
* `sparseRule`: the renormalized sparse softmax is one such output rule.

The bound "radius of information ≥ half its diameter" is the classical
information-based-complexity fact (Traub, Wasilkowski and Woźniakowski); the twin
construction is the adversary argument of Fagin, Lotem and Naor.  The exactness of `r*`
(that some output attains it) is not formalized here.
-/

namespace TauGap.AnyOutput

open Finset Filter Topology
open scoped BigOperators
open TauGap.MassPrice

/-! ## Total-variation facts -/

section TV

variable {ι : Type*} [Fintype ι]

theorem tvDist_comm (p q : ι → ℝ) : tvDist p q = tvDist q p := by
  unfold tvDist
  congr 1
  exact Finset.sum_congr rfl fun i _ => abs_sub_comm _ _

theorem tvDist_triangle (p q r : ι → ℝ) : tvDist p r ≤ tvDist p q + tvDist q r := by
  unfold tvDist
  rw [← mul_add, ← Finset.sum_add_distrib]
  exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => abs_sub_le _ _ _)
    (by norm_num)

/-- For vectors with equal total sum, `p(A) - q(A) ≤ TV(p, q)` for every set `A`. -/
theorem sum_sub_le_tvDist [DecidableEq ι] {p q : ι → ℝ} (h : ∑ i, p i = ∑ i, q i)
    (A : Finset ι) : ∑ i ∈ A, (p i - q i) ≤ tvDist p q := by
  have h1 : ∑ i ∈ A, (p i - q i) ≤ ∑ i ∈ A, |p i - q i| :=
    Finset.sum_le_sum fun i _ => le_abs_self _
  have h2 : ∑ i ∈ Aᶜ, (q i - p i) ≤ ∑ i ∈ Aᶜ, |p i - q i| :=
    Finset.sum_le_sum fun i _ => by rw [abs_sub_comm]; exact le_abs_self _
  have h3 : ∑ i ∈ Aᶜ, (q i - p i) = ∑ i ∈ A, (p i - q i) := by
    have e1 := Finset.sum_add_sum_compl A p
    have e2 := Finset.sum_add_sum_compl A q
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib]
    linarith
  have h4 := Finset.sum_add_sum_compl A (fun i => |p i - q i|)
  unfold tvDist
  linarith

/-- TV between probability vectors is at most `1`. -/
theorem tvDist_le_one {p q : ι → ℝ} (hp0 : ∀ i, 0 ≤ p i) (hq0 : ∀ i, 0 ≤ q i)
    (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1) : tvDist p q ≤ 1 := by
  unfold tvDist
  have h : ∑ i, |p i - q i| ≤ ∑ i, (p i + q i) := Finset.sum_le_sum fun i _ => by
    rw [abs_le]; constructor <;> linarith [hp0 i, hq0 i]
  rw [Finset.sum_add_distrib, hp, hq] at h
  linarith

end TV

/-! ## Radius ≥ diameter / 2, for any class and any output rule -/

section Radius

variable {X F ι : Type*} [Fintype ι]

/-- Two-point form: for any output `p`, `max (TV(p, a), TV(p, b)) ≥ TV(a, b) / 2`. -/
theorem half_tvDist_le_max (p a b : ι → ℝ) :
    tvDist a b / 2 ≤ max (tvDist p a) (tvDist p b) := by
  have h := tvDist_triangle a p b
  rw [tvDist_comm a p] at h
  have := le_max_left (tvDist p a) (tvDist p b)
  have := le_max_right (tvDist p a) (tvDist p b)
  linarith

/-- **Radius ≥ diameter / 2 (set form).**  If a single output `p` is within `ε` in TV of
the target `P x` of every `x ∈ T`, then `TV(P x, P y) ≤ 2 ε` for all `x, y ∈ T`. -/
theorem half_tvDist_le_of_certified {T : Set X} (P : X → ι → ℝ) {p : ι → ℝ} {ε : ℝ}
    (hcert : ∀ x ∈ T, tvDist p (P x) ≤ ε) {x y : X} (hx : x ∈ T) (hy : y ∈ T) :
    tvDist (P x) (P y) / 2 ≤ ε :=
  (half_tvDist_le_max p _ _).trans (max_le (hcert x hx) (hcert y hy))

/-- **Interpolatory outputs are within the diameter.**  If the TV diameter of the
targets over `T` is at most `δ`, the output `P x₀` of any `x₀ ∈ T` is within `δ` of every
target in `T`.  With `half_tvDist_le_of_certified`, such an output is within a factor
`2` of the best certifiable error. -/
theorem interpolatory_certified {T : Set X} (P : X → ι → ℝ) {δ : ℝ}
    (hdiam : ∀ x ∈ T, ∀ y ∈ T, tvDist (P x) (P y) ≤ δ) {x₀ : X} (hx₀ : x₀ ∈ T) :
    ∀ x ∈ T, tvDist (P x₀) (P x) ≤ δ := fun x hx => hdiam x₀ hx₀ x hx

/-- An output rule on a class `P` with fetched-view relation `A`: any real vector on `ι`,
computed from the fetched view (equal on instances of `P` with the same view). -/
structure OutputRule (P : X → Prop) (A : X → X → F → Prop) (ι : Type*) where
  out : X → F → ι → ℝ
  agree : ∀ K K' S, P K → P K' → A K K' S → out K S = out K' S

/-- The rule is certified to `ε` at `(K, S)` for the target map `target`: on every twin
`K'` (in `P`, same view as `K`) its output is within `ε` of `target K'`. -/
def CertifiedAt {P : X → Prop} {A : X → X → F → Prop} (R : OutputRule P A ι)
    (target : X → ι → ℝ) (ε : ℝ) (K : X) (S : F) : Prop :=
  ∀ K', P K' → A K K' S → tvDist (R.out K' S) (target K') ≤ ε

/-- **Radius ≥ diameter / 2 (output-rule form).**  For any class `P`, any view relation
`A`, any target map and any output rule, if the rule is certified to `ε` at `(K, S)`
with `P K`, then `TV(target K₁, target K₂) ≤ 2 ε` for any two twins `K₁, K₂` of `K`. -/
theorem half_diam_le_certified {P : X → Prop} {A : X → X → F → Prop}
    (R : OutputRule P A ι) (target : X → ι → ℝ) {ε : ℝ} {K : X} {S : F} (hK : P K)
    (hcert : CertifiedAt R target ε K S) {K₁ K₂ : X} (h₁ : P K₁) (hA₁ : A K K₁ S)
    (h₂ : P K₂) (hA₂ : A K K₂ S) :
    tvDist (target K₁) (target K₂) / 2 ≤ ε := by
  refine half_tvDist_le_of_certified (T := {K' | P K' ∧ A K K' S}) target
    (p := R.out K S) ?_ ⟨h₁, hA₁⟩ ⟨h₂, hA₂⟩
  rintro K' ⟨hK', hA'⟩
  rw [R.agree K K' S hK hK' hA']
  exact hcert K' hK' hA'

/-- **Radius ≥ diameter / 2 (twin-supremum form).**  If the rule's error is bounded on
`P` by some `B`, its twin supremum (the certified error, `TauGap.Adversary.twinSup`) is at
least half the TV distance between the targets of any two twins. -/
theorem half_diam_le_twinSup {P : X → Prop} {A : X → X → F → Prop}
    (R : OutputRule P A ι) (target : X → ι → ℝ) {B : ℝ}
    (hB : ∀ K S, P K → tvDist (R.out K S) (target K) ≤ B) {K : X} {S : F} (hK : P K)
    {K₁ K₂ : X} (h₁ : P K₁) (hA₁ : A K K₁ S) (h₂ : P K₂) (hA₂ : A K K₂ S) :
    tvDist (target K₁) (target K₂) / 2 ≤
      TauGap.Adversary.twinSup P A (fun K S => tvDist (R.out K S) (target K)) K S :=
  half_diam_le_certified R target hK
    (fun _ hK' hA' => TauGap.Adversary.err_le_twinSup
      (err := fun K S => tvDist (R.out K S) (target K)) hB hK' hA') h₁ hA₁ h₂ hA₂

end Radius

/-! ## The price instance -/

section Price

variable {d k m : ℕ}

/-- Full softmax attention of a cache over its flattened tokens. -/
noncomputable def fullSoftmax (q : Vec d) (τ : ℝ) (D : Cache d k m) : Fin (k * m) → ℝ :=
  softmaxDist fun i => Real.exp (logits q τ D i)

/-- Output rules on caches consistent with centroids `c` and exact radii `ρ`, viewing the
keys of the fetched blocks. -/
abbrev CacheRule (c : Fin k → Vec d) (ρ : Fin k → ℝ) (m : ℕ) :=
  OutputRule (Consistent (m := m) c ρ) AgreeOn (Fin (k * m))

/-- `r*(k, x) = (1 - x)(1 + (k-2) x) / (2 (1 + (k-1) x)(2 + (k-2) x))`. -/
noncomputable def radiusThresholdOf (k : ℕ) (x : ℝ) : ℝ :=
  (1 - x) * (1 + ((k : ℝ) - 2) * x) /
    (2 * (1 + ((k : ℝ) - 1) * x) * (2 + ((k : ℝ) - 2) * x))

/-- The any-output threshold `r*` at `x = exp (-2 ‖q‖ ρ / τ)`. -/
noncomputable def radiusThreshold (k : ℕ) (q : Vec d) (ρ τ : ℝ) : ℝ :=
  radiusThresholdOf k (Real.exp (-2 * (‖q‖ * ρ) / τ))

private theorem ao_sum_tokens_filter (f : Fin k → Fin m → ℝ) (P : Fin k → Prop)
    [DecidablePred P] :
    ∑ i ∈ univ.filter (fun i : Fin (k * m) => P (finProdFinEquiv.symm i).1),
        f (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2 =
      ∑ j ∈ univ.filter P, ∑ t, f j t := by
  rw [Finset.sum_filter, Finset.sum_filter,
    ← Equiv.sum_comp (finProdFinEquiv : Fin k × Fin m ≃ Fin (k * m))]
  simp only [Equiv.symm_apply_apply]
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs <;> simp

private theorem ao_sum_exp_logits (q : Vec d) (τ : ℝ) (D : Cache d k m) :
    ∑ i, Real.exp (logits q τ D i) = ∑ j, blockMass q τ D j := by
  rw [← Equiv.sum_comp (finProdFinEquiv : Fin k × Fin m ≃ Fin (k * m))]
  simp only [logits, Equiv.symm_apply_apply]
  rw [Fintype.sum_prod_type]
  rfl

/-- The full-softmax probability of block `j` is its mass fraction. -/
theorem blockProb_eq (q : Vec d) (τ : ℝ) (D : Cache d k m) (j : Fin k) :
    ∑ i ∈ tokensOf (m := m) {j}, fullSoftmax q τ D i =
      blockMass q τ D j / ∑ j', blockMass q τ D j' := by
  have h := ao_sum_tokens_filter (m := m) (fun j t => Real.exp (inner ℝ q (D j t) / τ))
    (· ∈ ({j} : Finset (Fin k)))
  have hf : univ.filter (· ∈ ({j} : Finset (Fin k))) = {j} := by ext; simp
  rw [hf, Finset.sum_singleton] at h
  unfold fullSoftmax softmaxDist
  rw [← Finset.sum_div, ao_sum_exp_logits]
  congr 1

private theorem ao_inner_topKey {q : Vec d} (hq : q ≠ 0) (ρ : ℝ) :
    inner ℝ q (topKey q ρ) = ‖q‖ * ρ := by
  have hn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
  simp only [topKey, inner_smul_right, real_inner_self_eq_norm_sq]
  field_simp

private theorem ao_exp_neg_eq (a τ : ℝ) :
    Real.exp (-a / τ) = Real.exp (a / τ) * Real.exp (-2 * a / τ) := by
  rw [← Real.exp_add]; congr 1; ring

private theorem ao_blockMass_signCache {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ)
    (P : Fin k → Prop) [DecidablePred P] (j : Fin k) :
    blockMass q τ (signCache (m := m) q ρ P) j =
      if P j then (m : ℝ) * Real.exp (‖q‖ * ρ / τ)
      else (m : ℝ) * (Real.exp (‖q‖ * ρ / τ) * Real.exp (-2 * (‖q‖ * ρ) / τ)) := by
  rw [← ao_exp_neg_eq]
  by_cases hj : P j <;>
    simp [blockMass, signCache, hj, inner_neg_right, ao_inner_topKey hq]

private theorem ao_sum_erase_const (f : Fin k → ℝ) (a : Fin k) (b : ℝ)
    (h : ∀ i, i ≠ a → f i = b) :
    ∑ i ∈ univ.erase a, f i = ((k : ℝ) - 1) * b := by
  rw [Finset.sum_congr rfl fun i hi => h i (Finset.ne_of_mem_erase hi), Finset.sum_const,
    Finset.card_erase_of_mem (Finset.mem_univ a), Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  have : 1 ≤ k := Nat.one_le_iff_ne_zero.mpr (by rintro rfl; exact a.elim0)
  rw [Nat.cast_sub this, Nat.cast_one]

private theorem ao_sum_two_point (f : Fin k → ℝ) {a b : Fin k} (hab : b ≠ a) (fa fb c : ℝ)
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

private theorem fullSoftmax_sum (q : Vec d) (τ : ℝ) (D : Cache d k m) (hk : 0 < k)
    (hm : 0 < m) : ∑ i, fullSoftmax q τ D i = 1 := by
  haveI : Nonempty (Fin (k * m)) := ⟨⟨0, Nat.mul_pos hk hm⟩⟩
  exact softmaxDist_sum fun _ => Real.exp_pos _

/-- **Twin pair, block `j ≠ 0` unfetched.**  The TV between the full softmax of
`baseCache` and of the twin moving block `j` to `+topKey` is at least `2 r*`
(it equals the block-`j` mass difference `1/(2+(k-2)x) - x/(1+(k-1)x)`). -/
theorem two_radius_le_tv_twin {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ) (hk : 2 ≤ k) (hm : 0 < m)
    {j : Fin k} (hj : j.val ≠ 0) :
    2 * radiusThreshold k q ρ τ ≤
      tvDist (fullSoftmax q τ (baseCache (m := m) q ρ))
        (fullSoftmax q τ (signCache (m := m) q ρ fun i => i.val = 0 ∨ i = j)) := by
  set A := Real.exp (‖q‖ * ρ / τ) with hA
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ) with hx
  have hApos : 0 < A := Real.exp_pos _
  have hxpos : 0 < x := Real.exp_pos _
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  set a : Fin k := ⟨0, by omega⟩
  have hja : j ≠ a := fun h => hj (by rw [h])
  set D := baseCache (m := m) q ρ
  set D' := signCache (m := m) q ρ fun i => i.val = 0 ∨ i = j
  have hBM : ∀ i, blockMass q τ D i =
      if i.val = 0 then (m : ℝ) * A else (m : ℝ) * (A * x) := fun i =>
    ao_blockMass_signCache hq ρ τ (fun j : Fin k => j.val = 0) i
  have hBM' : ∀ i, blockMass q τ D' i =
      if (i.val = 0 ∨ i = j) then (m : ℝ) * A else (m : ℝ) * (A * x) := fun i =>
    ao_blockMass_signCache hq ρ τ (fun i : Fin k => i.val = 0 ∨ i = j) i
  have htot : ∑ i, blockMass q τ D i = (m : ℝ) * A + ((k : ℝ) - 1) * ((m : ℝ) * (A * x)) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a),
      ao_sum_erase_const (blockMass q τ D) a ((m : ℝ) * (A * x)) (by
        intro i hi
        rw [hBM]
        have : ¬ i.val = 0 := fun h => hi (Fin.ext h)
        simp [this]), hBM]
    simp [a]
  have htot' : ∑ i, blockMass q τ D' i =
      (m : ℝ) * A + (m : ℝ) * A + ((k : ℝ) - 2) * ((m : ℝ) * (A * x)) :=
    ao_sum_two_point (blockMass q τ D') hja _ _ _ (by rw [hBM']; simp [a])
      (by rw [hBM']; simp)
      (by
        intro i hia hij
        rw [hBM']
        have : ¬ (i.val = 0 ∨ i = j) := by
          rintro (h | h)
          · exact hia (Fin.ext h)
          · exact hij h
        simp [this])
  have hj1 : blockMass q τ D j = (m : ℝ) * (A * x) := by rw [hBM]; simp [hj]
  have hj2 : blockMass q τ D' j = (m : ℝ) * A := by rw [hBM']; simp
  rw [tvDist_comm]
  refine le_trans ?_ (sum_sub_le_tvDist
    ((fullSoftmax_sum q τ D' (by omega) hm).trans (fullSoftmax_sum q τ D (by omega) hm).symm)
    (tokensOf (m := m) {j}))
  rw [Finset.sum_sub_distrib, blockProb_eq, blockProb_eq, htot, htot', hj1, hj2]
  have hD : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  have hD' : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  have hmA : 0 < (m : ℝ) * A := mul_pos hmpos hApos
  have e1 : (m : ℝ) * A / ((m : ℝ) * A + (m : ℝ) * A + ((k : ℝ) - 2) * ((m : ℝ) * (A * x))) =
      1 / (2 + ((k : ℝ) - 2) * x) := by
    rw [div_eq_div_iff (by nlinarith) hD'.ne']; ring
  have e2 : (m : ℝ) * (A * x) / ((m : ℝ) * A + ((k : ℝ) - 1) * ((m : ℝ) * (A * x))) =
      x / (1 + ((k : ℝ) - 1) * x) := by
    rw [div_eq_div_iff (by nlinarith) hD.ne']; ring
  rw [e1, e2]
  apply le_of_eq
  unfold radiusThreshold radiusThresholdOf
  rw [← hx]
  have h1 := hD.ne'
  have h2 := hD'.ne'
  rw [div_sub_div _ _ h2 h1, ← mul_div_assoc,
    div_eq_div_iff (mul_ne_zero (mul_ne_zero two_ne_zero h1) h2) (mul_ne_zero h2 h1)]
  ring

/-- **Twin pair, block `0` unfetched.**  The TV between the full softmax of `baseCache`
and of the cache with every block at `-topKey` is at least `2 r*` (it is at least
`1/(1+(k-1)x) - 1/k`, which exceeds `2 r*` by `(k-2)(1-x)² / (k D D')`). -/
theorem two_radius_le_tv_allBottom {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ) (hk : 2 ≤ k)
    (hm : 0 < m) :
    2 * radiusThreshold k q ρ τ ≤
      tvDist (fullSoftmax q τ (baseCache (m := m) q ρ))
        (fullSoftmax q τ (signCache (m := m) q ρ fun _ : Fin k => False)) := by
  set A := Real.exp (‖q‖ * ρ / τ) with hA
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ) with hx
  have hApos : 0 < A := Real.exp_pos _
  have hxpos : 0 < x := Real.exp_pos _
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by linarith
  set a : Fin k := ⟨0, by omega⟩
  set D := baseCache (m := m) q ρ
  set D' := signCache (m := m) q ρ fun _ : Fin k => False
  have hBM : ∀ i, blockMass q τ D i =
      if i.val = 0 then (m : ℝ) * A else (m : ℝ) * (A * x) := fun i =>
    ao_blockMass_signCache hq ρ τ (fun j : Fin k => j.val = 0) i
  have hBM' : ∀ i, blockMass q τ D' i = (m : ℝ) * (A * x) := fun i =>
    (ao_blockMass_signCache (m := m) hq ρ τ (fun _ : Fin k => False) i).trans
      (if_neg not_false)
  have htot : ∑ i, blockMass q τ D i = (m : ℝ) * A + ((k : ℝ) - 1) * ((m : ℝ) * (A * x)) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a),
      ao_sum_erase_const (blockMass q τ D) a ((m : ℝ) * (A * x)) (by
        intro i hi
        rw [hBM]
        have : ¬ i.val = 0 := fun h => hi (Fin.ext h)
        simp [this]), hBM]
    simp [a]
  have htot' : ∑ i, blockMass q τ D' i = (k : ℝ) * ((m : ℝ) * (A * x)) := by
    simp only [hBM', Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have h0 : blockMass q τ D a = (m : ℝ) * A := by rw [hBM]; simp [a]
  refine le_trans ?_ (sum_sub_le_tvDist
    ((fullSoftmax_sum q τ D (by omega) hm).trans (fullSoftmax_sum q τ D' (by omega) hm).symm)
    (tokensOf (m := m) {a}))
  rw [Finset.sum_sub_distrib, blockProb_eq, blockProb_eq, htot, htot', h0, hBM' a]
  have hD : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  have hD' : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  have hkpos : (0 : ℝ) < k := by linarith
  have hmA : 0 < (m : ℝ) * A := mul_pos hmpos hApos
  have e1 : (m : ℝ) * A / ((m : ℝ) * A + ((k : ℝ) - 1) * ((m : ℝ) * (A * x))) =
      1 / (1 + ((k : ℝ) - 1) * x) := by
    rw [div_eq_div_iff (by nlinarith) hD.ne']; ring
  have e2 : (m : ℝ) * (A * x) / ((k : ℝ) * ((m : ℝ) * (A * x))) = 1 / (k : ℝ) := by
    rw [div_eq_div_iff (by positivity) hkpos.ne']; ring
  rw [e1, e2]
  have key : 1 / (1 + ((k : ℝ) - 1) * x) - 1 / (k : ℝ) - 2 * radiusThreshold k q ρ τ =
      ((k : ℝ) - 2) * (1 - x) ^ 2 /
        ((k : ℝ) * (1 + ((k : ℝ) - 1) * x) * (2 + ((k : ℝ) - 2) * x)) := by
    unfold radiusThreshold radiusThresholdOf
    rw [← hx]
    have h1 := hD.ne'
    have h2 := hD'.ne'
    have h3 := hkpos.ne'
    field_simp
    ring
  have hnn : 0 ≤ ((k : ℝ) - 2) * (1 - x) ^ 2 /
      ((k : ℝ) * (1 + ((k : ℝ) - 1) * x) * (2 + ((k : ℝ) - 2) * x)) :=
    div_nonneg (mul_nonneg hk2 (sq_nonneg _)) (by positivity)
  linarith

/-- **Price of certainty against every output rule.**  Let `k ≥ 2` blocks of `m ≥ 1`
keys share the summary (centroid `0`, exact radius `ρ ≥ 0`), `q ≠ 0`, and
`x = exp (-2 ‖q‖ ρ / τ)`.  For every fetched set `S ≠ univ` and every output rule `R`
(any real vector computed from the summaries and the fetched keys), if `R` is certified
to `ε` at `(baseCache, S)` — its output is within `ε` in TV of the full softmax of every
consistent cache agreeing with `baseCache` on `S` — then
`ε ≥ r* = (1 - x)(1 + (k-2) x) / (2 (1 + (k-1) x)(2 + (k-2) x))`. -/
theorem any_output_price {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) (hm : 0 < m)
    (hρ : 0 ≤ ρ) (R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m)
    {S : Finset (Fin k)} (hS : S ≠ univ)
    (hcert : CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) S) :
    radiusThreshold k q ρ τ ≤ ε := by
  have hbase : Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) (baseCache (m := m) q ρ) :=
    signCache_consistent (m := m) hq hρ hm (fun j : Fin k => j.val = 0)
  have hrefl : AgreeOn (baseCache (m := m) q ρ) (baseCache q ρ) S := fun _ _ => rfl
  set a : Fin k := ⟨0, by omega⟩
  by_cases h0 : a ∈ S
  · obtain ⟨j, hj⟩ : ∃ j, j ∉ S := by
      by_contra h
      push_neg at h
      exact hS (Finset.eq_univ_iff_forall.mpr h)
    have hjv : j.val ≠ 0 := fun h => hj (by
      have : j = a := Fin.ext h
      rw [this]; exact h0)
    have hagree : AgreeOn (baseCache (m := m) q ρ)
        (signCache (m := m) q ρ fun i => i.val = 0 ∨ i = j) S := by
      intro i hi
      have hij : i ≠ j := fun h => hj (h ▸ hi)
      funext t
      simp [baseCache, signCache, hij]
    have h := half_diam_le_certified R (fullSoftmax q τ) hbase hcert hbase hrefl
      (signCache_consistent hq hρ hm _) hagree
    have := two_radius_le_tv_twin (m := m) hq ρ τ hk hm hjv
    linarith
  · have hagree : AgreeOn (baseCache (m := m) q ρ)
        (signCache (m := m) q ρ fun _ : Fin k => False) S := by
      intro i hi
      have hi0 : ¬ i.val = 0 := fun h => h0 (by
        have : i = a := Fin.ext h
        rw [← this]; exact hi)
      funext t
      simp [baseCache, signCache, hi0]
    have h := half_diam_le_certified R (fullSoftmax q τ) hbase hcert hbase hrefl
      (signCache_consistent hq hρ hm _) hagree
    have := two_radius_le_tv_allBottom (m := m) hq ρ τ hk hm
    linarith

/-- **Twin-supremum form.**  If the rule's TV error is bounded on consistent caches by
some `B` (for instance `B = 1` when its outputs are probability vectors, by
`tvDist_le_one`), its certified error (twin supremum) on `baseCache` at every
`S ≠ univ` is at least `r*`. -/
theorem radiusThreshold_le_twinSup {q : Vec d} (hq : q ≠ 0) {ρ τ B : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hρ : 0 ≤ ρ) (R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m)
    (hB : ∀ D S, Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) D →
      tvDist (R.out D S) (fullSoftmax q τ D) ≤ B)
    {S : Finset (Fin k)} (hS : S ≠ univ) :
    radiusThreshold k q ρ τ ≤
      TauGap.Adversary.twinSup (Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ))
        AgreeOn (fun D S => tvDist (R.out D S) (fullSoftmax q τ D)) (baseCache q ρ) S :=
  any_output_price hq hk hm hρ R hS fun _ hD hA =>
    TauGap.Adversary.err_le_twinSup (err := fun D S => tvDist (R.out D S) (fullSoftmax q τ D))
      hB hD hA

/-- **Headline.**  For `k ≥ 2`, `m ≥ 1`, `q ≠ 0`, `ρ ≥ 0` and
`oracleValue ≤ ε < r*`: fetching block `0` of `baseCache` alone already gives
`TV(full, sparse) ≤ ε`, yet every estimator that outputs anything computed from the
summaries and the fetched keys, fetched in any order, and is certified to `ε` at the
set `S` it stopped at, has `S = univ`. -/
theorem any_output_price_headline {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hρ : 0 ≤ ρ) (hlo : oracleValue k q ρ τ ≤ ε)
    (hhi : ε < radiusThreshold k q ρ τ) :
    fetchTV q τ (baseCache (k := k) (m := m) q ρ) {(⟨0, by omega⟩ : Fin k)} ≤ ε ∧
    ∀ R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m, ∀ S : Finset (Fin k),
      CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) S → S = univ := by
  refine ⟨?_, fun R S hc => ?_⟩
  · rw [baseCache_fetchTV_first (k := k) (m := m) hq ρ (by omega) hm]; exact hlo
  · by_contra hS
    have := any_output_price hq hk hm hρ R hS hc
    linarith

/-- `r*` is at most half the sparse-output threshold `1 / (2 + (k-2) x)`. -/
theorem radiusThreshold_le_half_twinThreshold (q : Vec d) (ρ τ : ℝ) (hk : 2 ≤ k) :
    radiusThreshold k q ρ τ ≤ twinThreshold k q ρ τ / 2 := by
  unfold radiusThreshold radiusThresholdOf twinThreshold
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ)
  have hxpos : 0 < x := Real.exp_pos _
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have hD : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  have hD' : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  rw [div_le_iff₀ (by positivity)]
  have hnum : (1 - x) * (1 + ((k : ℝ) - 2) * x) ≤ 1 + ((k : ℝ) - 1) * x := by
    nlinarith [mul_pos hxpos hxpos]
  have e : 1 / (2 + ((k : ℝ) - 2) * x) / 2 *
      (2 * (1 + ((k : ℝ) - 1) * x) * (2 + ((k : ℝ) - 2) * x)) = 1 + ((k : ℝ) - 1) * x := by
    field_simp
  rw [e]; exact hnum

/-- `r* → 1/4` as `τ → 0⁺` when `‖q‖ ρ > 0`. -/
theorem tendsto_radiusThreshold {q : Vec d} {ρ : ℝ} (hqρ : 0 < ‖q‖ * ρ) :
    Tendsto (fun τ => radiusThreshold k q ρ τ) (𝓝[>] 0) (𝓝 (1 / 4)) := by
  have hlim : Tendsto (fun τ : ℝ => Real.exp (-2 * (‖q‖ * ρ) / τ)) (𝓝[>] 0) (𝓝 0) := by
    have h1 : Tendsto (fun τ : ℝ => τ⁻¹) (𝓝[>] 0) atTop := tendsto_inv_nhdsGT_zero
    have h2 : Tendsto (fun τ : ℝ => -2 * (‖q‖ * ρ) / τ) (𝓝[>] 0) atBot := by
      have := h1.const_mul_atTop_of_neg (r := -2 * (‖q‖ * ρ)) (by linarith)
      simpa [div_eq_mul_inv] using this
    exact Real.tendsto_exp_atBot.comp h2
  have h : Tendsto (fun τ => radiusThreshold k q ρ τ) (𝓝[>] 0)
      (𝓝 ((1 - 0) * (1 + ((k : ℝ) - 2) * 0) /
        (2 * (1 + ((k : ℝ) - 1) * 0) * (2 + ((k : ℝ) - 2) * 0)))) := by
    unfold radiusThreshold radiusThresholdOf
    exact ((tendsto_const_nhds.sub hlim).mul
      (tendsto_const_nhds.add (tendsto_const_nhds.mul hlim))).div
      ((tendsto_const_nhds.mul (tendsto_const_nhds.add (tendsto_const_nhds.mul hlim))).mul
        (tendsto_const_nhds.add (tendsto_const_nhds.mul hlim))) (by norm_num)
  convert h using 2
  norm_num

/-- **Low temperature.**  For `k ≥ 2`, `m ≥ 1`, `q ≠ 0`, `ρ > 0` and `0 < ε < 1/4`, for all
sufficiently small `τ > 0`: block `0` alone meets `ε` for the sparse output, yet every
certified estimator, with any output rule, fetches all `k` blocks of `baseCache`. -/
theorem any_output_price_low_temperature {q : Vec d} (hq : q ≠ 0) {ρ ε : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hρ : 0 < ρ) (hε0 : 0 < ε) (hε : ε < 1 / 4) :
    ∀ᶠ τ in 𝓝[>] (0 : ℝ),
      fetchTV q τ (baseCache (k := k) (m := m) q ρ) {(⟨0, by omega⟩ : Fin k)} ≤ ε ∧
      ∀ R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m, ∀ S : Finset (Fin k),
        CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) S → S = univ := by
  have hqρ : 0 < ‖q‖ * ρ := mul_pos (norm_pos_iff.mpr hq) hρ
  have hlim : Tendsto (fun τ : ℝ => Real.exp (-2 * (‖q‖ * ρ) / τ)) (𝓝[>] 0) (𝓝 0) := by
    have h1 : Tendsto (fun τ : ℝ => τ⁻¹) (𝓝[>] 0) atTop := tendsto_inv_nhdsGT_zero
    have h2 : Tendsto (fun τ : ℝ => -2 * (‖q‖ * ρ) / τ) (𝓝[>] 0) atBot := by
      have := h1.const_mul_atTop_of_neg (r := -2 * (‖q‖ * ρ)) (by linarith)
      simpa [div_eq_mul_inv] using this
    exact Real.tendsto_exp_atBot.comp h2
  have hδ : 0 < ε * (1 - 2 * ε) / ((k : ℝ) - 1) := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    apply div_pos (mul_pos hε0 (by linarith)) (by linarith)
  have hev := (tendsto_order.1 hlim).2 _ hδ
  have hev' := (tendsto_order.1 (tendsto_radiusThreshold (k := k) hqρ)).1 ε hε
  filter_upwards [hev, hev'] with τ hτx hτr
  obtain ⟨hlo, -⟩ := mass_price_of_certainty_explicit (q := q) (ρ := ρ) (τ := τ) hk hε0
    (by linarith) hτx.le
  exact any_output_price_headline (m := m) hq hk hm hρ.le hlo hτr

/-! ## The renormalized sparse softmax is an output rule -/

/-- The renormalized sparse softmax over the fetched tokens, as an output rule (it reads
only the fetched keys). -/
noncomputable def sparseRule (q : Vec d) (τ : ℝ) (c : Fin k → Vec d) (ρ : Fin k → ℝ) :
    CacheRule c ρ m where
  out D S := sparseSoftmax (logits q τ D) (tokensOf (m := m) S)
  agree D D' S _ _ h := by
    have hl : ∀ i ∈ tokensOf (m := m) S, logits q τ D i = logits q τ D' i := by
      intro i hi
      have hi' : (finProdFinEquiv.symm i).1 ∈ S := (Finset.mem_filter.mp hi).2
      simp only [logits, h _ hi']
    have hF : fetchedMass (logits q τ D) (tokensOf (m := m) S) =
        fetchedMass (logits q τ D') (tokensOf (m := m) S) := by
      unfold fetchedMass
      exact Finset.sum_congr rfl fun i hi => by rw [hl i hi]
    funext i
    unfold sparseSoftmax
    split_ifs with hi
    · rw [hl i hi, hF]
    · rfl

end Price

end TauGap.AnyOutput
