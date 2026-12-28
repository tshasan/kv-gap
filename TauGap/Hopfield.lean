import TauGap.AdaptiveFetch

/-!
# TauGap.Hopfield

The modern (dense, continuous) Hopfield network of Ramsauer et al., "Hopfield Networks
is All You Need" (2020), stated over the softmax and sparse-fetch definitions of
`TauGap.Basic` and `TauGap.AdaptiveFetch`.

Stored patterns are `X : Fin n → EuclideanSpace ℝ (Fin d)`, the state (query) is
`ξ`, and `β` is the inverse temperature.

* **Energy and update.**  `energy β X ξ = -(1/β) * log (∑ i, exp (β ⟪x_i, ξ⟫)) + ½ ‖ξ‖²`
  (Ramsauer et al.'s energy without its additive constants, which do not affect the
  gradient), and `update β X ξ = ∑ i, softmax (β ⟪x_i, ξ⟫)_i • x_i`.  The update is, by
  definition, softmax attention with keys = values = `X`, query `ξ` and score scale `β`
  (`update_eq_attention`).  For `β ≠ 0` and `n > 0` the energy has gradient
  `ξ - update β X ξ` (`hasGradientAt_energy`), so the fixed points of the update are
  exactly the stationary points of the energy (`gradient_energy_eq_zero_iff`).

* **Sparse (summary-based) retrieval.**  Computing the update from a fetched subset `S`
  of patterns is `sparseSoftmax` attention, so `sparse_fetch_output_bound` and
  `sparse_fetch_output_bound_per_token` apply verbatim with scores `β ⟪x_i, ξ⟫`, i.e.
  with `β` in the role of `1/τ` (`hopfield_sparse_update_bound`,
  `hopfield_sparse_update_bound_per_token`).  When the patterns are grouped into blocks
  with centres and radii, the unfetched mass is bounded by the block summaries alone
  (`hopfield_block_unfetched_mass_le`, the per-block certificate of
  `cluster_mass_upper_bound` at query `β • ξ`), giving a fully summary-based
  certificate (`hopfield_block_sparse_update_bound`).

* **One-step retrieval.**  If pattern `i₀` beats every other pattern in score by at least
  `Δ`, its softmax weight is at least `1 / (1 + (n-1) e^{-Δ})`
  (`hopfield_retrieval_weight`) and `‖update β X ξ - x_{i₀}‖ ≤ M * ε / (1 + ε)` with
  `ε = (n-1) e^{-Δ}` and `M` a bound on `‖x_i - x_{i₀}‖` (`hopfield_one_step_retrieval`);
  with `M` a bound on all `‖x_i‖` this gives the `2 M ε / (1 + ε)` form
  (`hopfield_one_step_retrieval_norm`).  A separation-plus-proximity hypothesis in the
  style of Ramsauer et al. (Theorem 4 / Lemma A-type retrieval) supplies `Δ`
  (`hopfield_one_step_retrieval_of_separation`).  These are the one-step retrieval
  guarantees of Ramsauer et al., in a clean finite form.
-/

namespace TauGap

namespace Hopfield

open Finset
open scoped BigOperators

variable {n d dv : ℕ}

/-! ## Definitions -/

/-- Generic softmax attention output with scores `s` and values `v`. -/
noncomputable def attention (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv)) :
    EuclideanSpace ℝ (Fin dv) :=
  ∑ i, softmaxDist (fun i => Real.exp (s i)) i • v i

/-- Hopfield scores `β ⟪x_i, ξ⟫`. -/
noncomputable def score (β : ℝ) (X : Fin n → EuclideanSpace ℝ (Fin d))
    (ξ : EuclideanSpace ℝ (Fin d)) (i : Fin n) : ℝ :=
  β * inner ℝ (X i) ξ

/-- The modern Hopfield update `T ξ = ∑ i, softmax (β ⟪x_i, ξ⟫)_i • x_i`
(Ramsauer et al. 2020). -/
noncomputable def update (β : ℝ) (X : Fin n → EuclideanSpace ℝ (Fin d))
    (ξ : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  ∑ i, softmaxDist (fun i => Real.exp (score β X ξ i)) i • X i

/-- The modern Hopfield energy `E ξ = -(1/β) log ∑ i, exp (β ⟪x_i, ξ⟫) + ½ ‖ξ‖²`
(Ramsauer et al. 2020, without the additive constants `β⁻¹ log n + ½ M²`). -/
noncomputable def energy (β : ℝ) (X : Fin n → EuclideanSpace ℝ (Fin d))
    (ξ : EuclideanSpace ℝ (Fin d)) : ℝ :=
  -(1 / β) * Real.log (∑ i, Real.exp (score β X ξ i)) + (1 / 2) * ‖ξ‖ ^ 2

/-- The sparse Hopfield update computed from the fetched patterns `S` only. -/
noncomputable def sparseUpdate (β : ℝ) (X : Fin n → EuclideanSpace ℝ (Fin d))
    (S : Finset (Fin n)) (ξ : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  ∑ i, sparseSoftmax (score β X ξ) S i • X i

/-! ## The update is attention -/

/-- **The Hopfield update is attention** with keys = values = `X`, query `ξ` and score
scale `β`. -/
theorem update_eq_attention (β : ℝ) (X : Fin n → EuclideanSpace ℝ (Fin d))
    (ξ : EuclideanSpace ℝ (Fin d)) :
    update β X ξ = attention (fun i => β * inner ℝ (X i) ξ) X := rfl

/-- The Hopfield score is the attention score of the scaled query `β • ξ` against key
`x_i`, i.e. the score `⟪q, k_i⟫` used by `cluster_mass_upper_bound`. -/
theorem score_eq_inner_smul (β : ℝ) (X : Fin n → EuclideanSpace ℝ (Fin d))
    (ξ : EuclideanSpace ℝ (Fin d)) (i : Fin n) :
    score β X ξ i = inner ℝ (β • ξ) (X i) := by
  rw [score, real_inner_smul_left, real_inner_comm]

/-- At `β = 1/τ` the Hopfield score is the temperature-`τ` attention score
`⟪x_i, ξ⟫ / τ`. -/
theorem score_inv_temp (τ : ℝ) (X : Fin n → EuclideanSpace ℝ (Fin d))
    (ξ : EuclideanSpace ℝ (Fin d)) (i : Fin n) :
    score (1 / τ) X ξ i = inner ℝ (X i) ξ / τ := by
  rw [score]; ring

/-! ## Gradient of the energy -/

/-- **Gradient of the modern Hopfield energy** (Ramsauer et al. 2020): for `β ≠ 0` and
at least one stored pattern, `∇E(ξ) = ξ - T(ξ)`. -/
theorem hasGradientAt_energy {β : ℝ} (hβ : β ≠ 0) (hn : 0 < n)
    (X : Fin n → EuclideanSpace ℝ (Fin d)) (ξ : EuclideanSpace ℝ (Fin d)) :
    HasGradientAt (energy β X) (ξ - update β X ξ) ξ := by
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  rw [hasGradientAt_iff_hasFDerivAt]
  have hscore : ∀ i : Fin n, HasFDerivAt (fun η => score β X η i)
      (β • innerSL ℝ (X i)) ξ := by
    intro i
    have h := ((innerSL ℝ (X i)).hasFDerivAt (x := ξ)).const_mul β
    simpa [score] using h
  have hZ : HasFDerivAt (fun η => ∑ i, Real.exp (score β X η i))
      (∑ i, Real.exp (score β X ξ i) • (β • innerSL ℝ (X i))) ξ := by
    have h := HasFDerivAt.sum (u := Finset.univ) fun i _ => (hscore i).exp
    convert h using 1
    funext η
    simp only [Finset.sum_apply]
  have hZpos : 0 < ∑ i, Real.exp (score β X ξ i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty
  have hlog := hZ.log hZpos.ne'
  have hnorm : HasFDerivAt (fun η : EuclideanSpace ℝ (Fin d) => ‖η‖ ^ 2)
      (2 • innerSL ℝ ξ) ξ := (hasStrictFDerivAt_norm_sq ξ).hasFDerivAt
  have hE := (hlog.const_mul (-(1 / β))).add (hnorm.const_mul (1 / 2))
  refine hE.congr_fderiv (ContinuousLinearMap.ext fun v => ?_)
  set Z := ∑ i, Real.exp (score β X ξ i) with hZdef
  simp only [ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.sum_apply, innerSL_apply, InnerProductSpace.toDual_apply,
    smul_eq_mul, nsmul_eq_mul, update, inner_sub_left, sum_inner, real_inner_smul_left,
    softmaxDist]
  rw [Finset.mul_sum, Finset.mul_sum]
  have hsum : ∑ i, -(1 / β) * (Z⁻¹ * (Real.exp (score β X ξ i) * (β * inner ℝ (X i) v)))
      = ∑ i, -(Real.exp (score β X ξ i) / Z * inner ℝ (X i) v) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    field_simp
  rw [hsum, Finset.sum_neg_distrib, ← hZdef]
  push_cast
  ring

/-- The gradient of the energy is `ξ - T ξ`. -/
theorem gradient_energy {β : ℝ} (hβ : β ≠ 0) (hn : 0 < n)
    (X : Fin n → EuclideanSpace ℝ (Fin d)) (ξ : EuclideanSpace ℝ (Fin d)) :
    gradient (energy β X) ξ = ξ - update β X ξ :=
  (hasGradientAt_energy hβ hn X ξ).gradient

/-- **Fixed points are stationary points.**  `ξ` is a stationary point of the energy
exactly when it is a fixed point of the Hopfield (attention) update. -/
theorem gradient_energy_eq_zero_iff {β : ℝ} (hβ : β ≠ 0) (hn : 0 < n)
    (X : Fin n → EuclideanSpace ℝ (Fin d)) (ξ : EuclideanSpace ℝ (Fin d)) :
    gradient (energy β X) ξ = 0 ↔ update β X ξ = ξ := by
  rw [gradient_energy hβ hn, sub_eq_zero, eq_comm]

/-! ## Sparse (summary-based) retrieval -/

/-- **Sparse Hopfield update certificate.**  `sparse_fetch_output_bound` with scores
`β ⟪x_i, ξ⟫` (so `β` plays the role of `1/τ`) and values = patterns: if every unfetched
pattern is within `D_U` of the sparse update and `Z_U ≤ ZU_ub`, then
`‖T ξ - T_S ξ‖ ≤ ZU_ub / (Z_S + ZU_ub) * D_U`. -/
theorem hopfield_sparse_update_bound {β : ℝ} {X : Fin n → EuclideanSpace ℝ (Fin d)}
    {ξ : EuclideanSpace ℝ (Fin d)} {S : Finset (Fin n)} (hS : S.Nonempty)
    {D_U ZU_ub : ℝ} (hD_U : 0 ≤ D_U) (hZU_ub : 0 ≤ ZU_ub)
    (hv : ∀ i, i ∉ S → ‖X i - sparseUpdate β X S ξ‖ ≤ D_U)
    (hZU_le : unfetchedMass (score β X ξ) S ≤ ZU_ub) :
    ‖update β X ξ - sparseUpdate β X S ξ‖ ≤
      (ZU_ub / (fetchedMass (score β X ξ) S + ZU_ub)) * D_U :=
  sparse_fetch_output_bound hS hD_U hZU_ub hv hZU_le

/-- **Per-pattern sparse Hopfield update certificate.**
`sparse_fetch_output_bound_per_token` with scores `β ⟪x_i, ξ⟫`. -/
theorem hopfield_sparse_update_bound_per_token {β : ℝ}
    {X : Fin n → EuclideanSpace ℝ (Fin d)} {ξ : EuclideanSpace ℝ (Fin d)}
    {S : Finset (Fin n)} (hS : S.Nonempty) {d_u u : Fin n → ℝ}
    (hd_u : ∀ i, i ∉ S → 0 ≤ d_u i ∧ ‖X i - sparseUpdate β X S ξ‖ ≤ d_u i)
    (hu : ∀ i, i ∉ S → Real.exp (score β X ξ i) ≤ u i) :
    ‖update β X ξ - sparseUpdate β X S ξ‖ ≤
      (∑ i ∈ Sᶜ, u i * d_u i) / fetchedMass (score β X ξ) S :=
  sparse_fetch_output_bound_per_token hS hd_u hu

/-- **Block-summary bound on the unfetched mass.**  Group the patterns into blocks by
`blk`, with centre `c b` and radius `ρ b` (`‖x_i - c (blk i)‖ ≤ ρ (blk i)`), and fetch
the blocks in `F`.  If `β ≥ 0` and `‖ξ‖ ≤ R`, the unfetched score mass is at most
`∑_{b ∉ F} |block b| * exp (β ⟪c b, ξ⟫ + β R ρ b)`, a quantity computed from block
summaries only.  This is `cluster_mass_upper_bound`'s certificate at query `β • ξ`,
summed over unfetched blocks. -/
theorem hopfield_block_unfetched_mass_le {β : ℝ} (hβ : 0 ≤ β)
    {X : Fin n → EuclideanSpace ℝ (Fin d)} {ξ : EuclideanSpace ℝ (Fin d)} {R : ℝ}
    (hξ : ‖ξ‖ ≤ R) {B : ℕ} (blk : Fin n → Fin B) (c : Fin B → EuclideanSpace ℝ (Fin d))
    (ρ : Fin B → ℝ) (hρ : ∀ i, ‖X i - c (blk i)‖ ≤ ρ (blk i)) (F : Finset (Fin B)) :
    unfetchedMass (score β X ξ) (univ.filter fun i => blk i ∈ F) ≤
      ∑ b ∈ Fᶜ, ((univ.filter fun i => blk i = b).card : ℝ) *
        Real.exp (β * inner ℝ (c b) ξ + β * R * ρ b) := by
  unfold unfetchedMass
  rw [Finset.compl_filter]
  rw [← Finset.sum_fiberwise_of_maps_to (s := univ.filter fun i => ¬ blk i ∈ F)
    (t := Fᶜ) (g := blk) (fun i hi => by simpa using hi)]
  refine Finset.sum_le_sum fun b _ => ?_
  have hpt : ∀ i ∈ (univ.filter fun i => ¬ blk i ∈ F).filter (fun i => blk i = b),
      score β X ξ i ≤ β * inner ℝ (c b) ξ + β * R * ρ b := by
    intro i hi
    have hib : blk i = b := (Finset.mem_filter.mp hi).2
    have hρi : ‖X i - c b‖ ≤ ρ b := by simpa [hib] using hρ i
    have hinner : inner ℝ (X i - c b) ξ ≤ R * ρ b := by
      calc inner ℝ (X i - c b) ξ ≤ ‖X i - c b‖ * ‖ξ‖ := real_inner_le_norm _ _
        _ ≤ ρ b * R := mul_le_mul hρi hξ (norm_nonneg _) ((norm_nonneg _).trans hρi)
        _ = R * ρ b := mul_comm _ _
    rw [inner_sub_left] at hinner
    have := mul_le_mul_of_nonneg_left hinner hβ
    unfold score
    nlinarith
  calc
    ∑ i ∈ (univ.filter fun i => ¬ blk i ∈ F).filter (fun i => blk i = b),
        Real.exp (score β X ξ i)
        ≤ ∑ _i ∈ (univ.filter fun i => ¬ blk i ∈ F).filter (fun i => blk i = b),
            Real.exp (β * inner ℝ (c b) ξ + β * R * ρ b) :=
      Finset.sum_le_sum fun i hi => Real.exp_le_exp.mpr (hpt i hi)
    _ = (((univ.filter fun i => ¬ blk i ∈ F).filter (fun i => blk i = b)).card : ℝ) *
          Real.exp (β * inner ℝ (c b) ξ + β * R * ρ b) := by
      rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ ((univ.filter fun i => blk i = b).card : ℝ) *
          Real.exp (β * inner ℝ (c b) ξ + β * R * ρ b) := by
      refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
      exact_mod_cast Finset.card_le_card fun i hi => by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
        exact hi.2

/-- **Summary-based sparse Hopfield retrieval.**  Fetch the blocks in `F` (a nonempty
set of patterns), keep only block summaries `(c b, ρ b, |block b|)` for the rest.  With
`β ≥ 0`, `‖ξ‖ ≤ R` and every unfetched pattern within `D_U` of the sparse update,
`‖T ξ - T_S ξ‖ ≤ ZU_ub / (Z_S + ZU_ub) * D_U` where `ZU_ub` is the block-summary mass
bound of `hopfield_block_unfetched_mass_le`. -/
theorem hopfield_block_sparse_update_bound {β : ℝ} (hβ : 0 ≤ β)
    {X : Fin n → EuclideanSpace ℝ (Fin d)} {ξ : EuclideanSpace ℝ (Fin d)} {R : ℝ}
    (hξ : ‖ξ‖ ≤ R) {B : ℕ} (blk : Fin n → Fin B) (c : Fin B → EuclideanSpace ℝ (Fin d))
    (ρ : Fin B → ℝ) (hρ : ∀ i, ‖X i - c (blk i)‖ ≤ ρ (blk i)) (F : Finset (Fin B))
    (hS : (univ.filter fun i => blk i ∈ F).Nonempty) {D_U : ℝ} (hD_U : 0 ≤ D_U)
    (hv : ∀ i, blk i ∉ F →
      ‖X i - sparseUpdate β X (univ.filter fun i => blk i ∈ F) ξ‖ ≤ D_U) :
    ‖update β X ξ - sparseUpdate β X (univ.filter fun i => blk i ∈ F) ξ‖ ≤
      ((∑ b ∈ Fᶜ, ((univ.filter fun i => blk i = b).card : ℝ) *
          Real.exp (β * inner ℝ (c b) ξ + β * R * ρ b)) /
        (fetchedMass (score β X ξ) (univ.filter fun i => blk i ∈ F) +
          ∑ b ∈ Fᶜ, ((univ.filter fun i => blk i = b).card : ℝ) *
            Real.exp (β * inner ℝ (c b) ξ + β * R * ρ b))) * D_U := by
  refine hopfield_sparse_update_bound hS hD_U ?_ (fun i hi => hv i (by simpa using hi))
    (hopfield_block_unfetched_mass_le hβ hξ blk c ρ hρ F)
  exact Finset.sum_nonneg fun b _ => mul_nonneg (Nat.cast_nonneg _) (Real.exp_pos _).le

/-! ## One-step retrieval under a score gap -/

/-- **Softmax weight under a score gap.**  If score `s i₀` exceeds every other score by
at least `Δ`, its softmax weight is at least `1 / (1 + (n-1) e^{-Δ})`. -/
theorem softmax_weight_ge_of_gap {s : Fin n → ℝ} {i₀ : Fin n} {Δ : ℝ}
    (hgap : ∀ i, i ≠ i₀ → Δ ≤ s i₀ - s i) :
    1 / (1 + ((n : ℝ) - 1) * Real.exp (-Δ)) ≤
      softmaxDist (fun i => Real.exp (s i)) i₀ := by
  have hn : 1 ≤ n := i₀.pos
  set e0 := Real.exp (s i₀) with he0
  have he0pos : 0 < e0 := Real.exp_pos _
  have hsplit : ∑ i, Real.exp (s i) = e0 + ∑ i ∈ univ.erase i₀, Real.exp (s i) :=
    (Finset.add_sum_erase _ _ (Finset.mem_univ _)).symm
  have hrest : ∑ i ∈ univ.erase i₀, Real.exp (s i) ≤
      ((n : ℝ) - 1) * (e0 * Real.exp (-Δ)) := by
    calc
      ∑ i ∈ univ.erase i₀, Real.exp (s i) ≤ ∑ _i ∈ univ.erase i₀, e0 * Real.exp (-Δ) := by
        refine Finset.sum_le_sum fun i hi => ?_
        rw [he0, ← Real.exp_add]
        exact Real.exp_le_exp.mpr (by linarith [hgap i (Finset.ne_of_mem_erase hi)])
      _ = ((n : ℝ) - 1) * (e0 * Real.exp (-Δ)) := by
        rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ _),
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_sub hn, Nat.cast_one]
  have ha : 0 ≤ ((n : ℝ) - 1) * Real.exp (-Δ) := by
    have : (1 : ℝ) ≤ n := by exact_mod_cast hn
    exact mul_nonneg (by linarith) (Real.exp_pos _).le
  have hZpos : 0 < ∑ i, Real.exp (s i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) ⟨i₀, Finset.mem_univ _⟩
  unfold softmaxDist
  rw [div_le_div_iff₀ (by linarith) hZpos]
  nlinarith

/-- The complementary weight: `1 - p_{i₀} ≤ ε / (1 + ε)` with `ε = (n-1) e^{-Δ}`. -/
theorem one_sub_softmax_weight_le_of_gap {s : Fin n → ℝ} {i₀ : Fin n} {Δ : ℝ}
    (hgap : ∀ i, i ≠ i₀ → Δ ≤ s i₀ - s i) :
    1 - softmaxDist (fun i => Real.exp (s i)) i₀ ≤
      ((n : ℝ) - 1) * Real.exp (-Δ) / (1 + ((n : ℝ) - 1) * Real.exp (-Δ)) := by
  have h := softmax_weight_ge_of_gap hgap
  have hn : (1 : ℝ) ≤ n := by exact_mod_cast i₀.pos
  have ha : 0 ≤ ((n : ℝ) - 1) * Real.exp (-Δ) :=
    mul_nonneg (by linarith) (Real.exp_pos _).le
  have hid : ((n : ℝ) - 1) * Real.exp (-Δ) / (1 + ((n : ℝ) - 1) * Real.exp (-Δ)) =
      1 - 1 / (1 + ((n : ℝ) - 1) * Real.exp (-Δ)) := by
    field_simp
    ring
  rw [hid]
  linarith

/-- **Attention output under a score gap.**  If score `s i₀` beats every other score by
at least `Δ` and every value is within `M` of `v i₀`, then
`‖attention s v - v i₀‖ ≤ M * ε / (1 + ε)` with `ε = (n-1) e^{-Δ}`. -/
theorem attention_sub_le_of_gap {s : Fin n → ℝ} {v : Fin n → EuclideanSpace ℝ (Fin dv)}
    {i₀ : Fin n} {Δ M : ℝ} (hgap : ∀ i, i ≠ i₀ → Δ ≤ s i₀ - s i)
    (hM : ∀ i, ‖v i - v i₀‖ ≤ M) :
    ‖attention s v - v i₀‖ ≤
      M * (((n : ℝ) - 1) * Real.exp (-Δ) / (1 + ((n : ℝ) - 1) * Real.exp (-Δ))) := by
  haveI : Nonempty (Fin n) := ⟨i₀⟩
  set p : Fin n → ℝ := softmaxDist fun i => Real.exp (s i) with hp
  have hpos : ∀ i, 0 < Real.exp (s i) := fun i => Real.exp_pos _
  have hp1 : ∑ i, p i = 1 := softmaxDist_sum hpos
  have hp0 : ∀ i, 0 ≤ p i := softmaxDist_nonneg hpos
  have hM0 : 0 ≤ M := by simpa using hM i₀
  have hid : attention s v - v i₀ = ∑ i, p i • (v i - v i₀) := by
    simp only [attention, smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hp]
    rw [softmaxDist_sum hpos, one_smul]
  have hnorm : ‖∑ i, p i • (v i - v i₀)‖ ≤ ∑ i, p i * ‖v i - v i₀‖ := by
    refine (norm_sum_le _ _).trans (le_of_eq ?_)
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hp0 i)]
  have hsplit : ∑ i, p i * ‖v i - v i₀‖ = ∑ i ∈ univ.erase i₀, p i * ‖v i - v i₀‖ := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
    simp
  have hsplit1 : ∑ i ∈ univ.erase i₀, p i = 1 - p i₀ := by
    rw [← hp1, ← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
    ring
  have hle : ∑ i ∈ univ.erase i₀, p i * ‖v i - v i₀‖ ≤ (1 - p i₀) * M := by
    rw [← hsplit1, Finset.sum_mul]
    exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hM i) (hp0 i)
  have hw := one_sub_softmax_weight_le_of_gap (s := s) hgap
  rw [hid]
  calc
    ‖∑ i, p i • (v i - v i₀)‖ ≤ (1 - p i₀) * M := by
      rw [hsplit] at hnorm; exact hnorm.trans hle
    _ ≤ _ := by rw [mul_comm]; exact mul_le_mul_of_nonneg_left hw hM0

/-- **Hopfield retrieval weight** (Ramsauer et al. 2020).  If
`β ⟪x_{i₀}, ξ⟫ - β ⟪x_i, ξ⟫ ≥ Δ` for every `i ≠ i₀`, the update puts softmax weight at
least `1 / (1 + (n-1) e^{-Δ})` on pattern `i₀`. -/
theorem hopfield_retrieval_weight {β : ℝ} {X : Fin n → EuclideanSpace ℝ (Fin d)}
    {ξ : EuclideanSpace ℝ (Fin d)} {i₀ : Fin n} {Δ : ℝ}
    (hgap : ∀ i, i ≠ i₀ → Δ ≤ β * inner ℝ (X i₀) ξ - β * inner ℝ (X i) ξ) :
    1 / (1 + ((n : ℝ) - 1) * Real.exp (-Δ)) ≤
      softmaxDist (fun i => Real.exp (score β X ξ i)) i₀ :=
  softmax_weight_ge_of_gap hgap

/-- **One-step Hopfield retrieval** (Ramsauer et al. 2020, clean finite form).  If
`β ⟪x_{i₀}, ξ⟫ - β ⟪x_i, ξ⟫ ≥ Δ` for every `i ≠ i₀` and `‖x_i - x_{i₀}‖ ≤ M` for all
`i`, then `‖T ξ - x_{i₀}‖ ≤ M * ε / (1 + ε)` with `ε = (n-1) e^{-Δ}`. -/
theorem hopfield_one_step_retrieval {β : ℝ} {X : Fin n → EuclideanSpace ℝ (Fin d)}
    {ξ : EuclideanSpace ℝ (Fin d)} {i₀ : Fin n} {Δ M : ℝ}
    (hgap : ∀ i, i ≠ i₀ → Δ ≤ β * inner ℝ (X i₀) ξ - β * inner ℝ (X i) ξ)
    (hM : ∀ i, ‖X i - X i₀‖ ≤ M) :
    ‖update β X ξ - X i₀‖ ≤
      M * (((n : ℝ) - 1) * Real.exp (-Δ) / (1 + ((n : ℝ) - 1) * Real.exp (-Δ))) :=
  attention_sub_le_of_gap (s := score β X ξ) hgap hM

/-- **One-step Hopfield retrieval, norm-bounded patterns.**  With the score gap `Δ` of
`hopfield_one_step_retrieval` and `‖x_i‖ ≤ M` for all `i`,
`‖T ξ - x_{i₀}‖ ≤ 2 M ε / (1 + ε)` with `ε = (n-1) e^{-Δ}` (the `2 ε M` form of
Ramsauer et al. 2020, with the sharper factor `1 / (1 + ε)`). -/
theorem hopfield_one_step_retrieval_norm {β : ℝ} {X : Fin n → EuclideanSpace ℝ (Fin d)}
    {ξ : EuclideanSpace ℝ (Fin d)} {i₀ : Fin n} {Δ M : ℝ}
    (hgap : ∀ i, i ≠ i₀ → Δ ≤ β * inner ℝ (X i₀) ξ - β * inner ℝ (X i) ξ)
    (hM : ∀ i, ‖X i‖ ≤ M) :
    ‖update β X ξ - X i₀‖ ≤
      2 * M * ((n : ℝ) - 1) * Real.exp (-Δ) / (1 + ((n : ℝ) - 1) * Real.exp (-Δ)) := by
  have h := hopfield_one_step_retrieval (β := β) (ξ := ξ) (M := 2 * M) hgap
    (fun i => (norm_sub_le _ _).trans (by linarith [hM i, hM i₀]))
  calc _ ≤ _ := h
    _ = _ := by ring

/-- **Retrieval from separation and proximity** (in the style of Ramsauer et al. 2020,
Theorem 4).  Suppose pattern `i₀` is separated, `sep ≤ ⟪x_{i₀}, x_{i₀}⟫ - ⟪x_i, x_{i₀}⟫`
for `i ≠ i₀`, all patterns lie within `M` of `x_{i₀}`, and the state is within `r` of
`x_{i₀}`.  Then for `β ≥ 0`, with `ε = (n-1) exp (-β (sep - M r))`,
`‖T ξ - x_{i₀}‖ ≤ M * ε / (1 + ε)`. -/
theorem hopfield_one_step_retrieval_of_separation {β : ℝ} (hβ : 0 ≤ β)
    {X : Fin n → EuclideanSpace ℝ (Fin d)} {ξ : EuclideanSpace ℝ (Fin d)} {i₀ : Fin n}
    {sep M r : ℝ}
    (hsep : ∀ i, i ≠ i₀ → sep ≤ inner ℝ (X i₀) (X i₀) - inner ℝ (X i) (X i₀))
    (hM : ∀ i, ‖X i - X i₀‖ ≤ M) (hξ : ‖ξ - X i₀‖ ≤ r) :
    ‖update β X ξ - X i₀‖ ≤
      M * (((n : ℝ) - 1) * Real.exp (-(β * (sep - M * r))) /
        (1 + ((n : ℝ) - 1) * Real.exp (-(β * (sep - M * r))))) := by
  refine hopfield_one_step_retrieval ?_ hM
  intro i hi
  have hM0 : 0 ≤ M := (norm_nonneg _).trans (hM i)
  -- ⟪x₀ - x_i, ξ⟫ = ⟪x₀ - x_i, x₀⟫ + ⟪x₀ - x_i, ξ - x₀⟫
  have hdecomp : inner ℝ (X i₀) ξ - inner ℝ (X i) ξ =
      (inner ℝ (X i₀) (X i₀) - inner ℝ (X i) (X i₀)) + inner ℝ (X i₀ - X i) (ξ - X i₀) := by
    simp only [inner_sub_left, inner_sub_right]
    ring
  have herr : -(M * r) ≤ inner ℝ (X i₀ - X i) (ξ - X i₀) := by
    have h1 := abs_real_inner_le_norm (X i₀ - X i) (ξ - X i₀)
    have h2 : ‖X i₀ - X i‖ * ‖ξ - X i₀‖ ≤ M * r := by
      rw [norm_sub_rev]
      exact mul_le_mul (hM i) hξ (norm_nonneg _) hM0
    linarith [(abs_le.mp h1).1]
  have hlow : sep - M * r ≤ inner ℝ (X i₀) ξ - inner ℝ (X i) ξ := by
    rw [hdecomp]; linarith [hsep i hi]
  have := mul_le_mul_of_nonneg_left hlow hβ
  linarith

end Hopfield

end TauGap
