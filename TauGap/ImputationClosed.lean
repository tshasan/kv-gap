import TauGap.ImputationExact

/-!
# TauGap.ImputationClosed

Closing the remaining gaps of `TauGap.ImputationExact` on the certified error of centroid
imputation with ball summaries.

Notation (equal unfetched radii `r`): `x = e^a`, `a = ‖q‖ r / τ`, `Z = Z_S` the exact
fetched mass, `U = U_c` the imputed unfetched mass, `N = Z + U`, `E = x Z + U`,
`G = x Z + x² U`, and for a lifted imputed mass `t`, `D(t) = Z + x t + (U - t)/x`
(`vD`).  `ImputationExact.imputation_certErr_uniform_exact` shows that the certified
error is `max_T max (gLift t_T, gLower t_T)` over sets `T` of unfetched tokens.

**(1) Shape of `gLift`, `gLower` and the exact clamped closed form.**
* `gLift_sub`, `gLower_sub`: exact difference quotients
  `gLift s - gLift t = (s - t) (E / (D s D t) - 1/N)` and
  `gLower s - gLower t = (s - t) (G / (x D s · x D t) - 1/N)`.
* `gLift_concaveOn`, `gLower_concaveOn`: both are concave on `t ≥ 0`.
* Unimodality: `gLift` increases on `[0, tLift]` and decreases on `[tLift, ∞)`,
  `gLower` increases on `[0, tLower]` and decreases on `[tLower, ∞)`, with
  `tLift = (x √(N E) - E)/(x² - 1)` (`D(tLift) = √(N E)`) and
  `tLower = (√(N G) - E)/(x² - 1)` (`x D(tLower) = √(N G)`).
* Slack identities (`gLiftStar_sub_gLift`, `gLowerStar_sub_gLower`):
  `gLiftStar - gLift t = (x² - 1)(t - tLift)² / (x N D(t))`,
  `gLowerStar - gLower t = (x² - 1)(t - tLower)² / (N · x D(t))`.
  So `gLift tLift = gLiftStar`, `gLower tLower = gLowerStar`.
* `tLift ≥ 0` and `tLower ≤ U` always; `tLift ≤ U ↔ N E ≤ (Z + x U)²` and
  `0 ≤ tLower ↔ E² ≤ N G`.  The clamped points are `t₁ = min tLift U` and
  `t₂ = max tLower 0`, and `closedForm = max (gLift t₁) (gLower t₂)`;
  `closedForm_eq_piecewise` spells out the four cases.
* `imputation_certErr_le_closedForm`: `certErr ≤ closedForm`.
* `imputation_certErr_ge_closedForm_sub`: if `tLift` (when `≤ U`) and `tLower` (when
  `≥ 0`) are each within `δ` of the imputed mass of some unfetched token set, then
  `closedForm - (x² - 1) δ² / (x Z N) ≤ certErr`.  With `δ = 0` (the optimum is a
  subset mass: divisible mass) this is equality.
* `imputation_certErr_small_tokens`: if every unfetched token has imputed weight
  `≤ δ`, the same two-sided bound holds (quadratic in the token granularity), so the
  closed form is the exact limit of many small tokens.
* `imputation_certErr_bracket`: in the discrete case the certified error equals
  `max (gLift t⁻, gLift t⁺, gLower s⁻, gLower s⁺)` where `t⁻ ≤ t₁ ≤ t⁺` and
  `s⁻ ≤ t₂ ≤ s⁺` are the subset masses bracketing the clamped optima; such brackets
  always exist.

**(2) Sharp dominance constant.**  `imputation_sparse_ratio_bounds` (equal radii):
`(1 - e^{-a}) (1 - μ) E_sp ≤ E_imp ≤ (1 - e^{-a}) E_sp`, `μ = U/(Z + U)`.
`ratio_tendsto_of_bounds` turns this into `E_imp / E_sp → 1 - e^{-a}` along any filter
on which `μ → 0`, and `imputation_sparse_constant_sharp` exhibits, for every `a ≥ 0`,
`ε > 0`, a two-token instance with `E_sp > 0` and `E_imp ≥ (1 - e^{-a} - ε) E_sp`.

**(3) Unequal radii.**  If every unfetched radius lies in `[rmin, rmax]`, the certified
error lies between the equal-radius certified errors at `rmin` (on the imputed key array,
which is a twin) and at `rmax`: `imputation_certErr_hetero_lower` gives every `gLift`,
`gLower` value at `x = e^{‖q‖ rmin/τ}` as a lower bound, and
`imputation_certErr_hetero_upper` gives `closedForm` at `x = e^{‖q‖ rmax/τ}` (and the
discrete `max_T` form there) as an upper bound.

**(4) Twin radius.**  `mirror_tvDist_ge`: for log-symmetric weights `w w' = u²` with
`w/u ∈ [e^{-a}, e^{a}]`, `TV(P_w, P_{w'}) ≥ (1 + e^{-2a}) TV(P_w, P_u)`.
`imputation_vs_twinRadius` (any radii `≤ r`): `(1 + e^{-2a}) E_imp ≤ twinDiam` and
`E_imp ≤ (2 / (1 + e^{-2a})) twinRadius = (1 + tanh a) twinRadius`, together with
`twinRadius ≤ E_imp`.  This sharpens the interpolatory factor `2` to `1 + tanh a`.
-/

noncomputable section

namespace TauGap.ImputationClosed

open Finset
open scoped BigOperators
open TauGap.MassStop TauGap.Imputation TauGap.ImputationExact

/-! ## (1) Real algebra: difference quotients, concavity, unimodality, slack -/

section RealAlgebra

/-- Unconstrained maximizer of `gLift`: `D(tLift) = √(N E)`. -/
def tLift (x Z U : ℝ) : ℝ :=
  (x * Real.sqrt ((Z + U) * (x * Z + U)) - (x * Z + U)) / (x ^ 2 - 1)

/-- Unconstrained maximizer of `gLower`: `x D(tLower) = √(N G)`. -/
def tLower (x Z U : ℝ) : ℝ :=
  (Real.sqrt ((Z + U) * (x * Z + x ^ 2 * U)) - (x * Z + U)) / (x ^ 2 - 1)

/-- The clamped closed form: `max (gLift (min tLift U)) (gLower (max tLower 0))`. -/
def closedForm (x Z U : ℝ) : ℝ :=
  max (gLift x Z U (min (tLift x Z U) U)) (gLower x Z U (max (tLower x Z U) 0))

variable {x Z U : ℝ}

theorem x_vD_eq (hx : 0 < x) (t : ℝ) : x * vD x Z U t = (x * Z + U) + (x ^ 2 - 1) * t := by
  rw [x_mul_vD hx]; ring

theorem vD_pos_of_nonneg (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {t : ℝ} (ht : 0 ≤ t) :
    0 < vD x Z U t := by
  have hx0 : 0 < x := by linarith
  have h := x_vD_eq (Z := Z) (U := U) hx0 t
  have : 0 < x * vD x Z U t := by
    rw [h]
    have : 0 ≤ (x ^ 2 - 1) * t := mul_nonneg (by nlinarith) ht
    have : 0 < x * Z := mul_pos hx0 hZ
    linarith
  exact pos_of_mul_pos_right this hx0.le

theorem vD_ge (hx : 1 < x) {t : ℝ} (ht : 0 ≤ t) (htU : t ≤ U) :
    Z ≤ vD x Z U t := by
  unfold vD
  have : 0 ≤ (U - t) / x := div_nonneg (by linarith) (by linarith)
  have : 0 ≤ x * t := mul_nonneg (by linarith) ht
  linarith

theorem x_vD_ge (hx : 1 < x) (hU : 0 ≤ U) {t : ℝ} (ht : 0 ≤ t) :
    x * Z ≤ x * vD x Z U t := by
  rw [x_vD_eq (by linarith)]
  have : 0 ≤ (x ^ 2 - 1) * t := mul_nonneg (by nlinarith) ht
  linarith

/-- **Difference quotient of `gLift`.** -/
theorem gLift_sub (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {s t : ℝ} (hs : 0 ≤ s)
    (ht : 0 ≤ t) :
    gLift x Z U s - gLift x Z U t =
      (s - t) * ((x * Z + U) / (vD x Z U s * vD x Z U t) - 1 / (Z + U)) := by
  have hx0 : 0 < x := by linarith
  have hDs := vD_pos_of_nonneg hx hZ hU hs
  have hDt := vD_pos_of_nonneg hx hZ hU ht
  have hN : 0 < Z + U := by linarith
  have es := x_vD_eq (Z := Z) (U := U) hx0 s
  have et := x_vD_eq (Z := Z) (U := U) hx0 t
  set Ds := vD x Z U s
  set Dt := vD x Z U t
  have h1 : x * s / Ds - x * t / Dt = (s - t) * (x * Z + U) / (Ds * Dt) := by
    rw [div_sub_div _ _ hDs.ne' hDt.ne', div_eq_div_iff (mul_ne_zero hDs.ne' hDt.ne')
      (mul_ne_zero hDs.ne' hDt.ne')]
    linear_combination (Ds * Dt) * s * et - (Ds * Dt) * t * es
  unfold gLift
  have : x * s / Ds - s / (Z + U) - (x * t / Dt - t / (Z + U)) =
      (x * s / Ds - x * t / Dt) - (s / (Z + U) - t / (Z + U)) := by ring
  rw [this, h1]
  have hN0 : Z + U ≠ 0 := hN.ne'
  field_simp

/-- **Difference quotient of `gLower`.** -/
theorem gLower_sub (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {s t : ℝ} (hs : 0 ≤ s)
    (ht : 0 ≤ t) :
    gLower x Z U s - gLower x Z U t =
      (s - t) * ((x * Z + x ^ 2 * U) / ((x * vD x Z U s) * (x * vD x Z U t)) -
        1 / (Z + U)) := by
  have hx0 : 0 < x := by linarith
  have hYs := mul_pos hx0 (vD_pos_of_nonneg hx hZ hU hs)
  have hYt := mul_pos hx0 (vD_pos_of_nonneg hx hZ hU ht)
  have hN : 0 < Z + U := by linarith
  have es := x_vD_eq (Z := Z) (U := U) hx0 s
  have et := x_vD_eq (Z := Z) (U := U) hx0 t
  set Ys := x * vD x Z U s
  set Yt := x * vD x Z U t
  have h1 : (U - s) / Ys - (U - t) / Yt = (t - s) * (x * Z + x ^ 2 * U) / (Ys * Yt) := by
    rw [div_sub_div _ _ hYs.ne' hYt.ne', div_eq_div_iff (mul_ne_zero hYs.ne' hYt.ne')
      (mul_ne_zero hYs.ne' hYt.ne')]
    linear_combination (Ys * Yt) * (U - s) * et - (Ys * Yt) * (U - t) * es
  unfold gLower
  have : (U - s) / (Z + U) - (U - s) / Ys - ((U - t) / (Z + U) - (U - t) / Yt) =
      ((U - s) / (Z + U) - (U - t) / (Z + U)) - ((U - s) / Ys - (U - t) / Yt) := by ring
  rw [this, h1]
  have hN0 : Z + U ≠ 0 := hN.ne'
  field_simp
  ring

/-- Two auxiliary square roots. -/
theorem sq_sqrt_NE (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) :
    Real.sqrt ((Z + U) * (x * Z + U)) ^ 2 = (Z + U) * (x * Z + U) :=
  Real.sq_sqrt (mul_nonneg (by linarith) (by nlinarith))

theorem sq_sqrt_NG (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) :
    Real.sqrt ((Z + U) * (x * Z + x ^ 2 * U)) ^ 2 = (Z + U) * (x * Z + x ^ 2 * U) :=
  Real.sq_sqrt (mul_nonneg (by linarith) (by positivity))

/-- `x D(tLift) = x √(N E)`. -/
theorem x_vD_tLift (hx : 1 < x) :
    x * vD x Z U (tLift x Z U) = x * Real.sqrt ((Z + U) * (x * Z + U)) := by
  have hβ : x ^ 2 - 1 ≠ 0 := by nlinarith
  rw [x_vD_eq (by linarith)]
  unfold tLift
  rw [mul_div_cancel₀ _ hβ]
  ring

/-- `x D(tLower) = √(N G)`. -/
theorem x_vD_tLower (hx : 1 < x) :
    x * vD x Z U (tLower x Z U) = Real.sqrt ((Z + U) * (x * Z + x ^ 2 * U)) := by
  have hβ : x ^ 2 - 1 ≠ 0 := by nlinarith
  rw [x_vD_eq (by linarith)]
  unfold tLower
  rw [mul_div_cancel₀ _ hβ]
  ring

/-- The unconstrained maximizer of `gLift` is nonnegative. -/
theorem tLift_nonneg (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) : 0 ≤ tLift x Z U := by
  have hσ := sq_sqrt_NE hx hZ hU
  have hσ0 := Real.sqrt_nonneg ((Z + U) * (x * Z + U))
  set σ := Real.sqrt ((Z + U) * (x * Z + U))
  have hβ : 0 < x ^ 2 - 1 := by nlinarith
  have hE : 0 < x * Z + U := by nlinarith
  have hx0 : 0 < x := by linarith
  have h1 : (x * Z + U) ≤ x ^ 2 * (Z + U) := by
    nlinarith [mul_pos (mul_pos hx0 hZ) (sub_pos.mpr hx), mul_nonneg hU hβ.le]
  have h2 : (x * Z + U) ^ 2 ≤ (x * σ) ^ 2 := by
    rw [mul_pow, hσ]
    nlinarith
  have h3 : x * Z + U ≤ x * σ := by nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ x) hσ0]
  unfold tLift
  exact div_nonneg (by linarith) hβ.le

/-- The unconstrained maximizer of `gLower` is at most `U`. -/
theorem tLower_le (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) : tLower x Z U ≤ U := by
  have hβ : 0 < x ^ 2 - 1 := by nlinarith
  have hG : 0 ≤ x * Z + x ^ 2 * U := by positivity
  have hNG : Z + U ≤ x * Z + x ^ 2 * U := by nlinarith
  have hs : Real.sqrt ((Z + U) * (x * Z + x ^ 2 * U)) ≤ x * Z + x ^ 2 * U := by
    rw [Real.sqrt_le_left hG]
    nlinarith
  unfold tLower
  rw [div_le_iff₀ hβ]
  nlinarith

/-- When the unconstrained optimum of `gLift` is feasible. -/
theorem tLift_le_iff (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) :
    tLift x Z U ≤ U ↔ (Z + U) * (x * Z + U) ≤ (Z + x * U) ^ 2 := by
  have hβ : 0 < x ^ 2 - 1 := by nlinarith
  have hx0 : 0 < x := by linarith
  have e1 : tLift x Z U ≤ U ↔ Real.sqrt ((Z + U) * (x * Z + U)) ≤ Z + x * U := by
    unfold tLift
    rw [div_le_iff₀ hβ]
    constructor
    · intro h
      by_contra h'
      push_neg at h'
      nlinarith [mul_lt_mul_of_pos_left h' hx0]
    · intro h
      nlinarith [mul_le_mul_of_nonneg_left h hx0.le]
  rw [e1, Real.sqrt_le_left (by positivity)]

/-- When the unconstrained optimum of `gLower` is feasible. -/
theorem zero_le_tLower_iff (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) :
    0 ≤ tLower x Z U ↔ (x * Z + U) ^ 2 ≤ (Z + U) * (x * Z + x ^ 2 * U) := by
  have hβ : 0 < x ^ 2 - 1 := by nlinarith
  have e1 : 0 ≤ tLower x Z U ↔ x * Z + U ≤ Real.sqrt ((Z + U) * (x * Z + x ^ 2 * U)) := by
    unfold tLower
    rw [le_div_iff₀ hβ, zero_mul, sub_nonneg]
  rw [e1, Real.le_sqrt (by nlinarith) (mul_nonneg (by linarith) (by positivity))]

/-- **Slack of `gLift`.**  For `t ≥ 0`:
`gLiftStar - gLift t = (x² - 1) (t - tLift)² / (x N D(t))`. -/
theorem gLiftStar_sub_gLift (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {t : ℝ} (ht : 0 ≤ t) :
    gLiftStar x Z U - gLift x Z U t =
      (x ^ 2 - 1) * (t - tLift x Z U) ^ 2 / (x * (Z + U) * vD x Z U t) := by
  have hx0 : 0 < x := by linarith
  have hD := vD_pos_of_nonneg hx hZ hU ht
  have hN : 0 < Z + U := by linarith
  have hβ : 0 < x ^ 2 - 1 := by nlinarith
  have hσ := sq_sqrt_NE hx hZ hU
  have et := x_vD_eq (Z := Z) (U := U) hx0 t
  have hd : x * (vD x Z U t - Real.sqrt ((Z + U) * (x * Z + U))) =
      (x ^ 2 - 1) * (t - tLift x Z U) := by
    unfold tLift
    rw [mul_sub, mul_sub, mul_div_cancel₀ _ hβ.ne']
    linear_combination et
  unfold gLiftStar gLift
  set D := vD x Z U t
  set σ := Real.sqrt ((Z + U) * (x * Z + U))
  set N := Z + U
  set E := x * Z + U
  set β := x ^ 2 - 1
  set τ' := tLift x Z U
  have es : β * t = x * D - E := by linear_combination -et
  have hg : x * t / D - t / N = (x * D - E) * (x * N - D) / (β * D * N) := by
    rw [div_sub_div _ _ hD.ne' hN.ne', div_eq_div_iff (mul_ne_zero hD.ne' hN.ne')
      (by positivity)]
    linear_combination (D * N * (x * N - D)) * es
  have key : (x * N - σ) ^ 2 * D - N * (x * D - E) * (x * N - D) = x * N * (D - σ) ^ 2 := by
    linear_combination (D - x * N) * hσ
  rw [hg]
  have h2 : (x * N - σ) ^ 2 / (β * N ^ 2) - (x * D - E) * (x * N - D) / (β * D * N) =
      x * (D - σ) ^ 2 / (β * N * D) := by
    rw [div_sub_div _ _ (by positivity) (by positivity), div_eq_div_iff (by positivity)
      (by positivity)]
    linear_combination (β ^ 2 * N ^ 2 * D) * key
  rw [h2, div_eq_div_iff (by positivity) (by positivity)]
  linear_combination (N * D * (x * (D - σ) + β * (t - τ'))) * hd

/-- **Slack of `gLower`.**  For `t ≥ 0`:
`gLowerStar - gLower t = (x² - 1) (t - tLower)² / (N · x D(t))`. -/
theorem gLowerStar_sub_gLower (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {t : ℝ} (ht : 0 ≤ t) :
    gLowerStar x Z U - gLower x Z U t =
      (x ^ 2 - 1) * (t - tLower x Z U) ^ 2 / ((Z + U) * (x * vD x Z U t)) := by
  have hx0 : 0 < x := by linarith
  have hY := mul_pos hx0 (vD_pos_of_nonneg hx hZ hU ht)
  have hN : 0 < Z + U := by linarith
  have hβ : 0 < x ^ 2 - 1 := by nlinarith
  have hσ := sq_sqrt_NG hx hZ hU
  have et := x_vD_eq (Z := Z) (U := U) hx0 t
  have hd : x * vD x Z U t - Real.sqrt ((Z + U) * (x * Z + x ^ 2 * U)) =
      (x ^ 2 - 1) * (t - tLower x Z U) := by
    unfold tLower
    rw [mul_sub, mul_div_cancel₀ _ hβ.ne']
    linear_combination et
  unfold gLowerStar gLower
  set Y := x * vD x Z U t
  set σ := Real.sqrt ((Z + U) * (x * Z + x ^ 2 * U))
  set N := Z + U
  set G := x * Z + x ^ 2 * U
  set β := x ^ 2 - 1
  set τ' := tLower x Z U
  have eU : β * (U - t) = G - Y := by linear_combination et
  have hg : (U - t) / N - (U - t) / Y = (G - Y) * (Y - N) / (β * N * Y) := by
    rw [div_sub_div _ _ hN.ne' hY.ne', div_eq_div_iff (mul_ne_zero hN.ne' hY.ne')
      (by positivity)]
    linear_combination (N * Y * (Y - N)) * eU
  have key : (σ - N) ^ 2 * Y - N * (G - Y) * (Y - N) = N * (Y - σ) ^ 2 := by
    linear_combination (Y - N) * hσ
  rw [hg]
  have h2 : (σ - N) ^ 2 / (β * N ^ 2) - (G - Y) * (Y - N) / (β * N * Y) =
      (Y - σ) ^ 2 / (β * N * Y) := by
    rw [div_sub_div _ _ (by positivity) (by positivity), div_eq_div_iff (by positivity)
      (by positivity)]
    linear_combination (β ^ 2 * N ^ 2 * Y) * key
  rw [h2, div_eq_div_iff (by positivity) (by positivity)]
  linear_combination (N * Y * ((Y - σ) + β * (t - τ'))) * hd

/-- The relaxed optimum of `gLift` is attained at `tLift`. -/
theorem gLift_tLift (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) :
    gLift x Z U (tLift x Z U) = gLiftStar x Z U := by
  have h := gLiftStar_sub_gLift hx hZ hU (tLift_nonneg hx hZ hU)
  rw [sub_self, zero_pow two_ne_zero, mul_zero, zero_div] at h
  linarith

/-- The relaxed optimum of `gLower` is attained at `tLower` when `tLower ≥ 0`. -/
theorem gLower_tLower (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) (h0 : 0 ≤ tLower x Z U) :
    gLower x Z U (tLower x Z U) = gLowerStar x Z U := by
  have h := gLowerStar_sub_gLower hx hZ hU h0
  rw [sub_self, zero_pow two_ne_zero, mul_zero, zero_div] at h
  linarith

/-- `D` is monotone. -/
theorem vD_le_vD (hx : 1 < x) {s t : ℝ} (hst : s ≤ t) : vD x Z U s ≤ vD x Z U t := by
  have hx0 : 0 < x := by linarith
  have h1 := x_vD_eq (Z := Z) (U := U) hx0 s
  have h2 := x_vD_eq (Z := Z) (U := U) hx0 t
  have : x * vD x Z U s ≤ x * vD x Z U t := by
    rw [h1, h2]
    nlinarith [mul_le_mul_of_nonneg_left hst (by nlinarith : (0:ℝ) ≤ x ^ 2 - 1)]
  exact le_of_mul_le_mul_left this hx0

/-- **`gLift` is increasing on `[0, tLift]`.** -/
theorem gLift_mono (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {t s : ℝ} (ht : 0 ≤ t)
    (hts : t ≤ s) (hs : s ≤ tLift x Z U) : gLift x Z U t ≤ gLift x Z U s := by
  have hx0 : 0 < x := by linarith
  have hs0 : 0 ≤ s := ht.trans hts
  have h := gLift_sub hx hZ hU hs0 ht
  have hDt := vD_pos_of_nonneg hx hZ hU ht
  have hDs := vD_pos_of_nonneg hx hZ hU hs0
  have hσ := sq_sqrt_NE hx hZ hU
  have hσ0 := Real.sqrt_nonneg ((Z + U) * (x * Z + U))
  have hsσ : vD x Z U s ≤ Real.sqrt ((Z + U) * (x * Z + U)) := by
    have := vD_le_vD (Z := Z) (U := U) hx hs
    have h2 := x_vD_tLift (Z := Z) (U := U) hx
    have : x * vD x Z U (tLift x Z U) = x * Real.sqrt ((Z + U) * (x * Z + U)) := h2
    nlinarith
  have htσ : vD x Z U t ≤ vD x Z U s := vD_le_vD hx hts
  have hprod : vD x Z U s * vD x Z U t ≤ (Z + U) * (x * Z + U) := by
    rw [← hσ, sq]
    exact mul_le_mul hsσ (htσ.trans hsσ) hDt.le hσ0
  have hc : 0 ≤ (x * Z + U) / (vD x Z U s * vD x Z U t) - 1 / (Z + U) := by
    rw [sub_nonneg, div_le_div_iff₀ (by linarith) (mul_pos hDs hDt)]
    linarith
  nlinarith [mul_nonneg (sub_nonneg.mpr hts) hc]

/-- **`gLift` is decreasing on `[tLift, ∞)`.** -/
theorem gLift_anti (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {t s : ℝ}
    (hs : tLift x Z U ≤ s) (hst : s ≤ t) : gLift x Z U t ≤ gLift x Z U s := by
  have hs0 : 0 ≤ s := (tLift_nonneg hx hZ hU).trans hs
  have ht0 : 0 ≤ t := hs0.trans hst
  have h := gLift_sub hx hZ hU ht0 hs0
  have hDt := vD_pos_of_nonneg hx hZ hU ht0
  have hDs := vD_pos_of_nonneg hx hZ hU hs0
  have hσ := sq_sqrt_NE hx hZ hU
  have hσ0 := Real.sqrt_nonneg ((Z + U) * (x * Z + U))
  have hsσ : Real.sqrt ((Z + U) * (x * Z + U)) ≤ vD x Z U s := by
    have := vD_le_vD (Z := Z) (U := U) hx hs
    have h2 := x_vD_tLift (Z := Z) (U := U) hx
    nlinarith
  have htσ : vD x Z U s ≤ vD x Z U t := vD_le_vD hx hst
  have hprod : (Z + U) * (x * Z + U) ≤ vD x Z U t * vD x Z U s := by
    rw [← hσ, sq]
    exact mul_le_mul (hsσ.trans htσ) hsσ hσ0 hDt.le
  have hc : (x * Z + U) / (vD x Z U t * vD x Z U s) - 1 / (Z + U) ≤ 0 := by
    rw [sub_nonpos, div_le_div_iff₀ (mul_pos hDt hDs) (by linarith)]
    linarith
  nlinarith [mul_nonneg (sub_nonneg.mpr hst) (neg_nonneg.mpr hc)]

/-- **`gLower` is increasing on `[0, tLower]`.** -/
theorem gLower_mono (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {t s : ℝ} (ht : 0 ≤ t)
    (hts : t ≤ s) (hs : s ≤ tLower x Z U) : gLower x Z U t ≤ gLower x Z U s := by
  have hx0 : 0 < x := by linarith
  have hs0 : 0 ≤ s := ht.trans hts
  have h := gLower_sub hx hZ hU hs0 ht
  have hYt := mul_pos hx0 (vD_pos_of_nonneg hx hZ hU ht)
  have hYs := mul_pos hx0 (vD_pos_of_nonneg hx hZ hU hs0)
  have hσ := sq_sqrt_NG hx hZ hU
  have hσ0 := Real.sqrt_nonneg ((Z + U) * (x * Z + x ^ 2 * U))
  have hsσ : x * vD x Z U s ≤ Real.sqrt ((Z + U) * (x * Z + x ^ 2 * U)) := by
    rw [← x_vD_tLower (Z := Z) (U := U) hx]
    exact mul_le_mul_of_nonneg_left (vD_le_vD hx hs) hx0.le
  have htσ : x * vD x Z U t ≤ x * vD x Z U s :=
    mul_le_mul_of_nonneg_left (vD_le_vD hx hts) hx0.le
  have hprod : (x * vD x Z U s) * (x * vD x Z U t) ≤ (Z + U) * (x * Z + x ^ 2 * U) := by
    rw [← hσ, sq]
    exact mul_le_mul hsσ (htσ.trans hsσ) hYt.le hσ0
  have hc : 0 ≤ (x * Z + x ^ 2 * U) / ((x * vD x Z U s) * (x * vD x Z U t)) -
      1 / (Z + U) := by
    rw [sub_nonneg, div_le_div_iff₀ (by linarith) (mul_pos hYs hYt)]
    linarith
  nlinarith [mul_nonneg (sub_nonneg.mpr hts) hc]

/-- **`gLower` is decreasing on `[max tLower 0, ∞)`.** -/
theorem gLower_anti (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {t s : ℝ} (hs0 : 0 ≤ s)
    (hs : tLower x Z U ≤ s) (hst : s ≤ t) : gLower x Z U t ≤ gLower x Z U s := by
  have hx0 : 0 < x := by linarith
  have ht0 : 0 ≤ t := hs0.trans hst
  have h := gLower_sub hx hZ hU ht0 hs0
  have hYt := mul_pos hx0 (vD_pos_of_nonneg hx hZ hU ht0)
  have hYs := mul_pos hx0 (vD_pos_of_nonneg hx hZ hU hs0)
  have hσ := sq_sqrt_NG hx hZ hU
  have hσ0 := Real.sqrt_nonneg ((Z + U) * (x * Z + x ^ 2 * U))
  have hsσ : Real.sqrt ((Z + U) * (x * Z + x ^ 2 * U)) ≤ x * vD x Z U s := by
    rw [← x_vD_tLower (Z := Z) (U := U) hx]
    exact mul_le_mul_of_nonneg_left (vD_le_vD hx hs) hx0.le
  have htσ : x * vD x Z U s ≤ x * vD x Z U t :=
    mul_le_mul_of_nonneg_left (vD_le_vD hx hst) hx0.le
  have hprod : (Z + U) * (x * Z + x ^ 2 * U) ≤ (x * vD x Z U t) * (x * vD x Z U s) := by
    rw [← hσ, sq]
    exact mul_le_mul (hsσ.trans htσ) hsσ hσ0 hYt.le
  have hc : (x * Z + x ^ 2 * U) / ((x * vD x Z U t) * (x * vD x Z U s)) -
      1 / (Z + U) ≤ 0 := by
    rw [sub_nonpos, div_le_div_iff₀ (mul_pos hYt hYs) (by linarith)]
    linarith
  nlinarith [mul_nonneg (sub_nonneg.mpr hst) (neg_nonneg.mpr hc)]

/-- **`gLift` is concave on `t ≥ 0`.** -/
theorem gLift_concaveOn (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) :
    ConcaveOn ℝ (Set.Ici 0) (gLift x Z U) := by
  refine concaveOn_of_slope_anti_adjacent (convex_Ici 0) ?_
  intro p r w hp hw hpr hrw
  have hp0 : (0 : ℝ) ≤ p := hp
  have hr0 : 0 ≤ r := hp0.trans hpr.le
  have hw0 : (0 : ℝ) ≤ w := hw
  rw [gLift_sub hx hZ hU hw0 hr0, gLift_sub hx hZ hU hr0 hp0,
    mul_div_cancel_left₀ _ (sub_ne_zero.mpr (ne_of_gt hrw)),
    mul_div_cancel_left₀ _ (sub_ne_zero.mpr (ne_of_gt hpr))]
  have hDp := vD_pos_of_nonneg hx hZ hU hp0
  have hDr := vD_pos_of_nonneg hx hZ hU hr0
  have hDw := vD_pos_of_nonneg hx hZ hU hw0
  have hle : vD x Z U r * vD x Z U p ≤ vD x Z U w * vD x Z U r := by
    rw [mul_comm (vD x Z U w)]
    exact mul_le_mul_of_nonneg_left (vD_le_vD hx (hpr.trans hrw).le) hDr.le
  have := div_le_div_of_nonneg_left (by nlinarith : (0:ℝ) ≤ x * Z + U)
    (mul_pos hDr hDp) hle
  linarith

/-- **`gLower` is concave on `t ≥ 0`.** -/
theorem gLower_concaveOn (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) :
    ConcaveOn ℝ (Set.Ici 0) (gLower x Z U) := by
  have hx0 : 0 < x := by linarith
  refine concaveOn_of_slope_anti_adjacent (convex_Ici 0) ?_
  intro p r w hp hw hpr hrw
  have hp0 : (0 : ℝ) ≤ p := hp
  have hr0 : 0 ≤ r := hp0.trans hpr.le
  have hw0 : (0 : ℝ) ≤ w := hw
  rw [gLower_sub hx hZ hU hw0 hr0, gLower_sub hx hZ hU hr0 hp0,
    mul_div_cancel_left₀ _ (sub_ne_zero.mpr (ne_of_gt hrw)),
    mul_div_cancel_left₀ _ (sub_ne_zero.mpr (ne_of_gt hpr))]
  have hYp := mul_pos hx0 (vD_pos_of_nonneg hx hZ hU hp0)
  have hYr := mul_pos hx0 (vD_pos_of_nonneg hx hZ hU hr0)
  have hle : (x * vD x Z U r) * (x * vD x Z U p) ≤ (x * vD x Z U w) * (x * vD x Z U r) := by
    rw [mul_comm (x * vD x Z U w)]
    exact mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (vD_le_vD hx (hpr.trans hrw).le) hx0.le) hYr.le
  have := div_le_div_of_nonneg_left (by positivity : (0:ℝ) ≤ x * Z + x ^ 2 * U)
    (mul_pos hYr hYp) hle
  linarith

/-! ### Clamping -/

theorem min_tLift_mem (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) :
    0 ≤ min (tLift x Z U) U ∧ min (tLift x Z U) U ≤ U :=
  ⟨le_min (tLift_nonneg hx hZ hU) hU, min_le_right _ _⟩

theorem max_tLower_mem (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) :
    0 ≤ max (tLower x Z U) 0 ∧ max (tLower x Z U) 0 ≤ U :=
  ⟨le_max_right _ _, max_le (tLower_le hx hZ hU) hU⟩

/-- `gLift` is decreasing on `[min tLift U, U]`. -/
theorem gLift_anti_clamp (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {t s : ℝ}
    (hs : min (tLift x Z U) U ≤ s) (hst : s ≤ t) (htU : t ≤ U) :
    gLift x Z U t ≤ gLift x Z U s := by
  rcases le_total (tLift x Z U) U with h | h
  · rw [min_eq_left h] at hs
    exact gLift_anti hx hZ hU hs hst
  · rw [min_eq_right h] at hs
    have : s = t := le_antisymm hst (htU.trans hs)
    rw [this]

/-- `gLower` is increasing on `[0, max tLower 0]`. -/
theorem gLower_mono_clamp (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {t s : ℝ} (ht : 0 ≤ t)
    (hts : t ≤ s) (hs : s ≤ max (tLower x Z U) 0) : gLower x Z U t ≤ gLower x Z U s := by
  rcases le_total 0 (tLower x Z U) with h | h
  · rw [max_eq_left h] at hs
    exact gLower_mono hx hZ hU ht hts hs
  · rw [max_eq_right h] at hs
    have : t = s := le_antisymm hts (hs.trans ht)
    rw [this]

/-- **Exact maximum of `gLift` on `[0, U]`**: attained at `min tLift U`. -/
theorem gLift_le_clamp (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {t : ℝ} (ht : 0 ≤ t)
    (htU : t ≤ U) : gLift x Z U t ≤ gLift x Z U (min (tLift x Z U) U) := by
  rcases le_total t (min (tLift x Z U) U) with h | h
  · exact gLift_mono hx hZ hU ht h (min_le_left _ _)
  · exact gLift_anti_clamp hx hZ hU le_rfl h htU

/-- **Exact maximum of `gLower` on `[0, U]`**: attained at `max tLower 0`. -/
theorem gLower_le_clamp (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) {t : ℝ} (ht : 0 ≤ t) : gLower x Z U t ≤ gLower x Z U (max (tLower x Z U) 0) := by
  rcases le_total t (max (tLower x Z U) 0) with h | h
  · exact gLower_mono_clamp hx hZ hU ht h le_rfl
  · exact gLower_anti hx hZ hU (le_max_right _ _) (le_max_left _ _) h

theorem gLift_at_U : gLift x Z U U = x * U / (Z + x * U) - U / (Z + U) := by
  unfold gLift vD
  simp

theorem gLower_at_zero (hx : 0 < x) :
    gLower x Z U 0 = U / (Z + U) - U / (x * Z + U) := by
  unfold gLower
  rw [x_mul_vD hx]
  simp

/-- **The clamped closed form, piecewise.**  With `N = Z + U`, `E = x Z + U`,
`G = x Z + x² U`:
`closedForm = max (if N E ≤ (Z + x U)² then gLiftStar else x U/(Z + x U) - U/N)
(if E² ≤ N G then gLowerStar else U/N - U/E)`. -/
theorem closedForm_eq_piecewise (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) :
    closedForm x Z U =
      max (if (Z + U) * (x * Z + U) ≤ (Z + x * U) ^ 2 then gLiftStar x Z U
          else x * U / (Z + x * U) - U / (Z + U))
        (if (x * Z + U) ^ 2 ≤ (Z + U) * (x * Z + x ^ 2 * U) then gLowerStar x Z U
          else U / (Z + U) - U / (x * Z + U)) := by
  have hx0 : 0 < x := by linarith
  unfold closedForm
  congr 1
  · split_ifs with h
    · rw [min_eq_left ((tLift_le_iff hx hZ hU).mpr h), gLift_tLift hx hZ hU]
    · have : ¬ tLift x Z U ≤ U := fun h' => h ((tLift_le_iff hx hZ hU).mp h')
      rw [min_eq_right (le_of_not_ge this), gLift_at_U]
  · split_ifs with h
    · rw [max_eq_left ((zero_le_tLower_iff hx hZ hU).mpr h), gLower_tLower hx hZ hU
        ((zero_le_tLower_iff hx hZ hU).mpr h)]
    · have : ¬ 0 ≤ tLower x Z U := fun h' => h ((zero_le_tLower_iff hx hZ hU).mp h')
      rw [max_eq_right (le_of_not_ge this), gLower_at_zero hx0]

/-- The clamped closed form is at most the relaxed one of `ImputationExact`. -/
theorem closedForm_le_star (hx : 1 < x) (hZ : 0 < Z) (hU : 0 ≤ U) :
    closedForm x Z U ≤ max (gLiftStar x Z U) (gLowerStar x Z U) := by
  obtain ⟨h1, h2⟩ := min_tLift_mem hx hZ hU
  obtain ⟨h3, h4⟩ := max_tLower_mem hx hZ hU
  exact max_le_max (gLift_le_star hx hZ h1 h2) (gLower_le_star hx hZ h3 h4)

end RealAlgebra

/-! ## Generic helpers -/

section Helpers

/-- Greedy subset sums: if every weight in `s` lies in `[0, δ]`, every `t ∈ [0, ∑_s f]` is
within `δ` above some subset sum. -/
theorem exists_subset_sum_near {ι : Type*} [DecidableEq ι] (f : ι → ℝ) {δ : ℝ}
    (hδ : 0 ≤ δ) (s : Finset ι) (hf : ∀ i ∈ s, 0 ≤ f i ∧ f i ≤ δ) {t : ℝ} (ht : 0 ≤ t)
    (hts : t ≤ ∑ i ∈ s, f i) :
    ∃ T ⊆ s, ∑ i ∈ T, f i ≤ t ∧ t ≤ ∑ i ∈ T, f i + δ := by
  induction s using Finset.induction_on with
  | empty =>
    refine ⟨∅, Finset.empty_subset _, ?_, ?_⟩
    · simp only [Finset.sum_empty]; exact ht
    · simp only [Finset.sum_empty] at hts ⊢; linarith
  | insert a s ha ih =>
    rw [Finset.sum_insert ha] at hts
    have hf' : ∀ i ∈ s, 0 ≤ f i ∧ f i ≤ δ := fun i hi => hf i (Finset.mem_insert_of_mem hi)
    rcases le_or_gt t (∑ i ∈ s, f i) with h | h
    · obtain ⟨T, hT, h1, h2⟩ := ih hf' h
      exact ⟨T, hT.trans (Finset.subset_insert _ _), h1, h2⟩
    · refine ⟨s, Finset.subset_insert _ _, h.le, ?_⟩
      have := (hf a (Finset.mem_insert_self _ _)).2
      linarith

private theorem quad_div_le {β e δ den d0 : ℝ} (hβ : 0 ≤ β) (he : |e| ≤ δ) (hd0 : 0 < d0)
    (hden : d0 ≤ den) : β * e ^ 2 / den ≤ β * δ ^ 2 / d0 := by
  have h1 : e ^ 2 ≤ δ ^ 2 := by
    have := abs_le.mp he
    exact sq_le_sq' this.1 this.2
  exact div_le_div₀ (mul_nonneg hβ (sq_nonneg _)) (mul_le_mul_of_nonneg_left h1 hβ) hd0 hden

/-- Squeeze for ratios: two-sided bounds `c (1 - μ) E_s ≤ E_i ≤ c E_s` with `E_s > 0` and
`μ → 0` give `E_i / E_s → c`. -/
theorem ratio_tendsto_of_bounds {α : Type*} {l : Filter α} {Ei Es μ : α → ℝ} {c : ℝ}
    (hlow : ∀ i, c * (1 - μ i) * Es i ≤ Ei i) (hup : ∀ i, Ei i ≤ c * Es i)
    (hpos : ∀ i, 0 < Es i) (hμ : Filter.Tendsto μ l (nhds 0)) :
    Filter.Tendsto (fun i => Ei i / Es i) l (nhds c) := by
  have hg : Filter.Tendsto (fun i => c * (1 - μ i)) l (nhds c) := by
    have := (tendsto_const_nhds (x := (1 : ℝ)).sub hμ).const_mul c
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le hg tendsto_const_nhds (fun i => ?_)
    (fun i => ?_)
  · exact (le_div_iff₀ (hpos i)).mpr (hlow i)
  · exact (div_le_iff₀ (hpos i)).mpr (hup i)

/-- `2 / (1 + e^{-2a}) = 1 + tanh a`. -/
theorem two_div_one_add_exp_eq (a : ℝ) :
    2 / (1 + Real.exp (-(2 * a))) = 1 + Real.tanh a := by
  have ht : Real.tanh a = (Real.exp (2 * a) - 1) / (Real.exp (2 * a) + 1) := by
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    have h : Real.exp (2 * a) = Real.exp a * Real.exp a := by
      rw [← Real.exp_add]; ring_nf
    rw [h, Real.exp_neg]
    have hpos : Real.exp a ≠ 0 := (Real.exp_pos a).ne'
    field_simp
  rw [ht, Real.exp_neg]
  have h1 : 0 < Real.exp (2 * a) := Real.exp_pos _
  field_simp
  ring

end Helpers

/-! ## Equal radii: clamped closed form, granularity, brackets -/

section Uniform

variable {n k d : ℕ}

private theorem basic_facts {b : Fin n → Fin k} {c : Fin k → Vec d} {K : Fin n → Vec d}
    {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d) (τ : ℝ) :
    0 < fetchedZ q τ b K S ∧ 0 ≤ imputedU q τ b c S ∧
      ∀ T ⊆ (tok b S)ᶜ, 0 ≤ ∑ i ∈ T, impW q τ b c K S i ∧
        ∑ i ∈ T, impW q τ b c K S i ≤ imputedU q τ b c S := by
  have hw : ∀ i, 0 < impW q τ b c K S i := fun _ => Real.exp_pos _
  refine ⟨?_, ?_, fun T hT => ⟨Finset.sum_nonneg fun i _ => (hw i).le, ?_⟩⟩
  · rw [← sum_tok_impW q τ b c K S]
    exact Finset.sum_pos (fun i _ => hw i) hS
  · rw [← sum_compl_tok_impW q τ b c K S]
    exact Finset.sum_nonneg fun i _ => (hw i).le
  · rw [← sum_compl_tok_impW q τ b c K S]
    exact Finset.sum_le_sum_of_subset_of_nonneg hT fun i _ _ => (hw i).le

private theorem one_lt_exp_of_pos {a : ℝ} (ha : 0 < a) : 1 < Real.exp a := by
  have := Real.add_one_le_exp a
  linarith

/-- **Clamped closed form is an upper bound (equal radii).**  Under the hypotheses of
`imputation_certErr_uniform_exact` and `a = ‖q‖ r/τ > 0`:
`certErr(imputed) ≤ closedForm x Z U = max (gLift (min tLift U)) (gLower (max tLower 0))`.
This improves `imputation_certErr_uniform_le_star` whenever a constraint `t ∈ [0, U]`
binds. -/
theorem imputation_certErr_le_closedForm (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d)
    {τ : ℝ} (hτ : 0 < τ) {r : ℝ} (hru : ∀ j ∉ S, ρ j = r) (ha : 0 < ‖q‖ * r / τ) :
    certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
      closedForm (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S) := by
  obtain ⟨-, T, hT, hE⟩ := imputation_certErr_uniform_exact hn hρ hK hS q hτ hru
  obtain ⟨hZ, hU, hsum⟩ := basic_facts (c := c) (K := K) hS q τ
  have hx := one_lt_exp_of_pos ha
  obtain ⟨ht0, htU⟩ := hsum T hT
  rw [hE]
  exact max_le_max (gLift_le_clamp hx hZ hU ht0 htU) (gLower_le_clamp hx hZ hU ht0)

/-- **Clamped closed form is exact up to the subset-mass gap (equal radii).**  Suppose
the relaxed optima are approximated by unfetched token sets: if `tLift ≤ U` some set has
imputed mass within `δ` of `tLift`, and if `tLower ≥ 0` some set has imputed mass within
`δ` of `tLower`.  Then
`closedForm - (x² - 1) δ² / (x Z (Z + U)) ≤ certErr(imputed) ≤ closedForm`.
With `δ = 0` (each relaxed optimum is a subset mass) the closed form is exact; when a
constraint binds, the clamped point `U` or `0` is always a subset mass. -/
theorem imputation_certErr_ge_closedForm_sub (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d)
    {τ : ℝ} (hτ : 0 < τ) {r : ℝ} (hru : ∀ j ∉ S, ρ j = r) (ha : 0 < ‖q‖ * r / τ)
    {δ : ℝ}
    (h1 : tLift (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S) ≤
        imputedU q τ b c S →
      ∃ T ⊆ (tok b S)ᶜ, |∑ i ∈ T, impW q τ b c K S i -
        tLift (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)| ≤ δ)
    (h2 : 0 ≤ tLower (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S) →
      ∃ T ⊆ (tok b S)ᶜ, |∑ i ∈ T, impW q τ b c K S i -
        tLower (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)| ≤ δ) :
    closedForm (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S) -
        (Real.exp (‖q‖ * r / τ) ^ 2 - 1) * δ ^ 2 /
          (Real.exp (‖q‖ * r / τ) * fetchedZ q τ b K S *
            (fetchedZ q τ b K S + imputedU q τ b c S)) ≤
        certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ∧
      certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
        closedForm (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S) := by
  refine ⟨?_, imputation_certErr_le_closedForm hn hρ hK hS q hτ hru ha⟩
  obtain ⟨hlow, -⟩ := imputation_certErr_uniform_exact hn hρ hK hS q hτ hru
  obtain ⟨hZ, hU, hsum⟩ := basic_facts (c := c) (K := K) hS q τ
  have hx := one_lt_exp_of_pos ha
  set x := Real.exp (‖q‖ * r / τ)
  set Z := fetchedZ q τ b K S
  set U := imputedU q τ b c S
  set E := certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S)
  set κ := (x ^ 2 - 1) * δ ^ 2 / (x * Z * (Z + U))
  have hx0 : 0 < x := by linarith
  have hβ : 0 ≤ x ^ 2 - 1 := by nlinarith
  have hκ : 0 ≤ κ := div_nonneg (mul_nonneg hβ (sq_nonneg _)) (by positivity)
  have hd0 : 0 < x * Z * (Z + U) := by positivity
  have hfull : ∑ i ∈ (tok b S)ᶜ, impW q τ b c K S i = U := sum_compl_tok_impW q τ b c K S
  have hA : gLift x Z U (min (tLift x Z U) U) - κ ≤ E := by
    rcases le_total (tLift x Z U) U with h | h
    · obtain ⟨T, hT, hTδ⟩ := h1 h
      obtain ⟨ht0, htU⟩ := hsum T hT
      rw [min_eq_left h, gLift_tLift hx hZ hU]
      have hsl := gLiftStar_sub_gLift hx hZ hU ht0
      have hb : (x ^ 2 - 1) * (∑ i ∈ T, impW q τ b c K S i - tLift x Z U) ^ 2 /
          (x * (Z + U) * vD x Z U (∑ i ∈ T, impW q τ b c K S i)) ≤ κ := by
        refine quad_div_le hβ hTδ hd0 ?_
        have := vD_ge (Z := Z) hx ht0 htU
        have : x * Z * (Z + U) ≤ x * (Z + U) * vD x Z U (∑ i ∈ T, impW q τ b c K S i) := by
          nlinarith [mul_le_mul_of_nonneg_left this (by positivity : (0:ℝ) ≤ x * (Z + U))]
        exact this
      have := (hlow T hT).1
      linarith
    · rw [min_eq_right h]
      have := (hlow _ (subset_refl _)).1
      rw [hfull] at this
      linarith
  have hB : gLower x Z U (max (tLower x Z U) 0) - κ ≤ E := by
    rcases le_total 0 (tLower x Z U) with h | h
    · obtain ⟨T, hT, hTδ⟩ := h2 h
      obtain ⟨ht0, htU⟩ := hsum T hT
      rw [max_eq_left h, gLower_tLower hx hZ hU h]
      have hsl := gLowerStar_sub_gLower hx hZ hU ht0
      have hb : (x ^ 2 - 1) * (∑ i ∈ T, impW q τ b c K S i - tLower x Z U) ^ 2 /
          ((Z + U) * (x * vD x Z U (∑ i ∈ T, impW q τ b c K S i))) ≤ κ := by
        refine quad_div_le hβ hTδ hd0 ?_
        have := x_vD_ge (Z := Z) hx hU ht0
        nlinarith [mul_le_mul_of_nonneg_left this (by positivity : (0:ℝ) ≤ Z + U)]
      have := (hlow T hT).2
      linarith
    · rw [max_eq_right h]
      have := (hlow ∅ (Finset.empty_subset _)).2
      rw [Finset.sum_empty] at this
      linarith
  unfold closedForm
  rcases le_total (gLift x Z U (min (tLift x Z U) U)) (gLower x Z U (max (tLower x Z U) 0))
    with h | h
  · rw [max_eq_right h]; exact hB
  · rw [max_eq_left h]; exact hA

/-- **Many small tokens (divisible limit).**  If every unfetched token has imputed weight
`e^{⟨q, c_{b i}⟩/τ} ≤ δ`, then
`closedForm - (x² - 1) δ² / (x Z (Z + U)) ≤ certErr(imputed) ≤ closedForm`:
the clamped closed form is the exact certified error up to an error quadratic in the
token granularity. -/
theorem imputation_certErr_small_tokens (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d)
    {τ : ℝ} (hτ : 0 < τ) {r : ℝ} (hru : ∀ j ∉ S, ρ j = r) (ha : 0 < ‖q‖ * r / τ)
    {δ : ℝ} (hδ0 : 0 ≤ δ) (hδ : ∀ i ∉ tok b S, impW q τ b c K S i ≤ δ) :
    closedForm (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S) -
        (Real.exp (‖q‖ * r / τ) ^ 2 - 1) * δ ^ 2 /
          (Real.exp (‖q‖ * r / τ) * fetchedZ q τ b K S *
            (fetchedZ q τ b K S + imputedU q τ b c S)) ≤
        certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ∧
      certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
        closedForm (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S) := by
  obtain ⟨hZ, hU, -⟩ := basic_facts (c := c) (K := K) hS q τ
  have hx := one_lt_exp_of_pos ha
  have hf : ∀ i ∈ (tok b S)ᶜ, 0 ≤ impW q τ b c K S i ∧ impW q τ b c K S i ≤ δ :=
    fun i hi => ⟨(Real.exp_pos _).le, hδ i (by simpa using hi)⟩
  have near : ∀ t : ℝ, 0 ≤ t → t ≤ imputedU q τ b c S →
      ∃ T ⊆ (tok b S)ᶜ, |∑ i ∈ T, impW q τ b c K S i - t| ≤ δ := by
    intro t ht htU
    rw [← sum_compl_tok_impW q τ b c K S] at htU
    obtain ⟨T, hT, h1, h2⟩ := exists_subset_sum_near (impW q τ b c K S) hδ0 _ hf ht htU
    refine ⟨T, hT, abs_le.mpr ⟨by linarith, by linarith⟩⟩
  exact imputation_certErr_ge_closedForm_sub hn hρ hK hS q hτ hru ha
    (fun h => near _ (tLift_nonneg hx hZ hU) h)
    (fun h => near _ h (tLower_le hx hZ hU))

/-- Brackets always exist: for every `p ∈ [0, U]` there are unfetched token sets whose
imputed masses `t⁻ ≤ p ≤ t⁺` are adjacent among all subset masses around `p`. -/
theorem exists_bracket {b : Fin n → Fin k} {c : Fin k → Vec d} {K : Fin n → Vec d}
    {S : Finset (Fin k)} (q : Vec d) (τ : ℝ) {p : ℝ} (hp0 : 0 ≤ p)
    (hpU : p ≤ imputedU q τ b c S) :
    ∃ Tm ⊆ (tok b S)ᶜ, ∃ Tp ⊆ (tok b S)ᶜ,
      ∑ i ∈ Tm, impW q τ b c K S i ≤ p ∧ p ≤ ∑ i ∈ Tp, impW q τ b c K S i ∧
      ∀ T ⊆ (tok b S)ᶜ, ∑ i ∈ T, impW q τ b c K S i ≤ ∑ i ∈ Tm, impW q τ b c K S i ∨
        ∑ i ∈ Tp, impW q τ b c K S i ≤ ∑ i ∈ T, impW q τ b c K S i := by
  set f : Finset (Fin n) → ℝ := fun T => ∑ i ∈ T, impW q τ b c K S i
  set L := (univ : Finset (Finset (Fin n))).filter fun T => T ⊆ (tok b S)ᶜ ∧ f T ≤ p
  set H := (univ : Finset (Finset (Fin n))).filter fun T => T ⊆ (tok b S)ᶜ ∧ p ≤ f T
  have hL : L.Nonempty := ⟨∅, by simp [L, f, hp0]⟩
  have hH : H.Nonempty := ⟨(tok b S)ᶜ, by
    simp only [H, Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨subset_refl _, by simpa [f, sum_compl_tok_impW] using hpU⟩⟩
  obtain ⟨Tm, hTm, hmax⟩ := Finset.exists_max_image L f hL
  obtain ⟨Tp, hTp, hmin⟩ := Finset.exists_min_image H f hH
  simp only [L, H, Finset.mem_filter, Finset.mem_univ, true_and] at hTm hTp hmax hmin
  refine ⟨Tm, hTm.1, Tp, hTp.1, hTm.2, hTp.2, fun T hT => ?_⟩
  rcases le_total (f T) p with h | h
  · exact Or.inl (hmax T ⟨hT, h⟩)
  · exact Or.inr (hmin T ⟨hT, h⟩)

/-- **Discrete exact value: the bracketing subset masses (equal radii).**  Let
`t₁ = min tLift U` and `t₂ = max tLower 0` be the clamped optima.  If `Tm, Tp` are unfetched
token sets whose imputed masses `t⁻ ≤ t₁ ≤ t⁺` bracket `t₁` (no subset mass strictly
between them), and `Rm, Rp` likewise bracket `t₂` with masses `s⁻ ≤ t₂ ≤ s⁺`, then
`certErr(imputed) = max (max (gLift t⁻) (gLift t⁺)) (max (gLower s⁻) (gLower s⁺))`.
Brackets exist by `exists_bracket`.  Proof: concavity (unimodality) of `gLift`, `gLower`
in the lifted mass. -/
theorem imputation_certErr_bracket (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d)
    {τ : ℝ} (hτ : 0 < τ) {r : ℝ} (hru : ∀ j ∉ S, ρ j = r) (ha : 0 < ‖q‖ * r / τ)
    {Tm Tp Rm Rp : Finset (Fin n)} (hTm : Tm ⊆ (tok b S)ᶜ) (hTp : Tp ⊆ (tok b S)ᶜ)
    (hRm : Rm ⊆ (tok b S)ᶜ) (hRp : Rp ⊆ (tok b S)ᶜ)
    (hT1 : ∑ i ∈ Tm, impW q τ b c K S i ≤
      min (tLift (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S))
        (imputedU q τ b c S))
    (hT2 : min (tLift (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S))
        (imputedU q τ b c S) ≤ ∑ i ∈ Tp, impW q τ b c K S i)
    (hTgap : ∀ T ⊆ (tok b S)ᶜ, ∑ i ∈ T, impW q τ b c K S i ≤ ∑ i ∈ Tm, impW q τ b c K S i ∨
      ∑ i ∈ Tp, impW q τ b c K S i ≤ ∑ i ∈ T, impW q τ b c K S i)
    (hR1 : ∑ i ∈ Rm, impW q τ b c K S i ≤
      max (tLower (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)) 0)
    (hR2 : max (tLower (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S))
        0 ≤ ∑ i ∈ Rp, impW q τ b c K S i)
    (hRgap : ∀ T ⊆ (tok b S)ᶜ, ∑ i ∈ T, impW q τ b c K S i ≤ ∑ i ∈ Rm, impW q τ b c K S i ∨
      ∑ i ∈ Rp, impW q τ b c K S i ≤ ∑ i ∈ T, impW q τ b c K S i) :
    certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) =
      max (max (gLift (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
            (∑ i ∈ Tm, impW q τ b c K S i))
          (gLift (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
            (∑ i ∈ Tp, impW q τ b c K S i)))
        (max (gLower (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
            (∑ i ∈ Rm, impW q τ b c K S i))
          (gLower (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
            (∑ i ∈ Rp, impW q τ b c K S i))) := by
  obtain ⟨hlow, T, hT, hE⟩ := imputation_certErr_uniform_exact hn hρ hK hS q hτ hru
  obtain ⟨hZ, hU, hsum⟩ := basic_facts (c := c) (K := K) hS q τ
  have hx := one_lt_exp_of_pos ha
  set x := Real.exp (‖q‖ * r / τ)
  set Z := fetchedZ q τ b K S
  set U := imputedU q τ b c S
  set w := impW q τ b c K S
  apply le_antisymm
  · rw [hE]
    obtain ⟨ht0, htU⟩ := hsum T hT
    refine max_le_max ?_ ?_
    · rcases hTgap T hT with h | h
      · exact (gLift_mono hx hZ hU ht0 h (hT1.trans (min_le_left _ _))).trans
          (le_max_left _ _)
      · exact (gLift_anti_clamp hx hZ hU hT2 h htU).trans (le_max_right _ _)
    · rcases hRgap T hT with h | h
      · exact (gLower_mono_clamp hx hZ hU ht0 h hR1).trans (le_max_left _ _)
      · exact (gLower_anti hx hZ hU ((le_max_right _ _).trans hR2)
          ((le_max_left _ _).trans hR2) h).trans (le_max_right _ _)
  · exact max_le (max_le (hlow Tm hTm).1 (hlow Tp hTp).1)
      (max_le (hlow Rm hRm).2 (hlow Rp hRp).2)

end Uniform

/-! ## (2) The dominance constant `1 - e^{-a}` is sharp -/

section Sharp

variable {n k d : ℕ}

/-- **Two-sided ratio bound (equal radii).**  With `a = ‖q‖ r/τ`, `μ = U/(Z + U)`:
`(1 - e^{-a}) (1 - μ) E_sp ≤ E_imp ≤ (1 - e^{-a}) E_sp`.  So `E_imp / E_sp` is within
`(1 - e^{-a}) μ ≤ μ` of `1 - e^{-a}`. -/
theorem imputation_sparse_ratio_bounds (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d)
    {τ : ℝ} (hτ : 0 < τ) {r : ℝ} (hr0 : 0 ≤ r) (hru : ∀ j ∉ S, ρ j = r) :
    (1 - Real.exp (-(‖q‖ * r / τ))) *
          (1 - imputedU q τ b c S / (fetchedZ q τ b K S + imputedU q τ b c S)) *
          certErr (attn q τ) (ballTwins b c ρ K S) (sparseOut q τ b K S) ≤
        certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ∧
      certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
        (1 - Real.exp (-(‖q‖ * r / τ))) *
          certErr (attn q τ) (ballTwins b c ρ K S) (sparseOut q τ b K S) := by
  refine ⟨?_, imputation_certErr_le_sparse hn hρ hK hS q hτ hr0 fun j hj => (hru j hj).le⟩
  obtain ⟨hsp, hlo, -, -⟩ := imputation_vs_sparse_uniform hn hρ hK hS q hτ hr0 hru
  obtain ⟨hZ, hU, -⟩ := basic_facts (c := c) (K := K) hS q τ
  rw [hsp]
  refine le_trans (le_of_eq ?_) hlo
  set x := Real.exp (‖q‖ * r / τ)
  have hx : 0 < x := Real.exp_pos _
  rw [Real.exp_neg]
  have h1 : 0 < fetchedZ q τ b K S + x * imputedU q τ b c S := by positivity
  have h2 : 0 < fetchedZ q τ b K S + imputedU q τ b c S := by positivity
  field_simp
  ring

/-- **Sharpness of `1 - e^{-a}`.**  For every `q ≠ 0`, `τ > 0`, `a ≥ 0` and `ε > 0` there
is a two-token instance (block `0` fetched with key `0`, block `1` unfetched with
representative and key `-lam • q`, `lam = τ/(ε ‖q‖²)`, both radii `a τ/‖q‖`, so `‖q‖ r/τ = a`) on which
`E_sp > 0` and `(1 - e^{-a} - ε) E_sp ≤ E_imp ≤ (1 - e^{-a}) E_sp`.  So no constant
smaller than `1 - e^{-a}` can replace it in `imputation_certErr_le_sparse`. -/
theorem imputation_sparse_constant_sharp {q : Vec d} (hq : q ≠ 0) {τ : ℝ} (hτ : 0 < τ)
    {a : ℝ} (ha : 0 ≤ a) {ε : ℝ} (hε : 0 < ε) :
    ∃ lam : ℝ, 0 < lam ∧
      let c : Fin 2 → Vec d := fun j => if j = 0 then 0 else (-lam) • q
      0 < certErr (attn q τ) (ballTwins id c (fun _ => a * τ / ‖q‖) c {0})
          (sparseOut q τ id c {0}) ∧
      (1 - Real.exp (-a) - ε) *
          certErr (attn q τ) (ballTwins id c (fun _ => a * τ / ‖q‖) c {0})
            (sparseOut q τ id c {0}) ≤
        certErr (attn q τ) (ballTwins id c (fun _ => a * τ / ‖q‖) c {0})
          (imputed q τ id c c {0}) ∧
      certErr (attn q τ) (ballTwins id c (fun _ => a * τ / ‖q‖) c {0})
          (imputed q τ id c c {0}) ≤
        (1 - Real.exp (-a)) *
          certErr (attn q τ) (ballTwins id c (fun _ => a * τ / ‖q‖) c {0})
            (sparseOut q τ id c {0}) := by
  have hqn : 0 < ‖q‖ := norm_pos_iff.mpr hq
  refine ⟨τ / (ε * ‖q‖ ^ 2), by positivity, ?_⟩
  intro c
  set r := a * τ / ‖q‖ with hrdef
  have hr0 : 0 ≤ r := by positivity
  have har : ‖q‖ * r / τ = a := by rw [hrdef]; field_simp
  have hK : BallClass (id : Fin 2 → Fin 2) c (fun _ => r) c := by
    intro i; simp only [id, sub_self, norm_zero]; exact hr0
  have hρ : ∀ j : Fin 2, 0 ≤ (fun _ => r) j := fun _ => hr0
  have htok : tok (id : Fin 2 → Fin 2) {0} = {0} := by decide
  have hS : (tok (id : Fin 2 → Fin 2) {0}).Nonempty := by rw [htok]; simp
  have hcompl : ({0} : Finset (Fin 2))ᶜ = {1} := by decide
  have hcount : blockCount (id : Fin 2 → Fin 2) 1 = 1 := by decide
  have hZ : fetchedZ q τ (id : Fin 2 → Fin 2) c {0} = 1 := by
    simp [fetchedZ, htok, score, c]
  have hc1 : inner ℝ q (c 1) / τ = -(1 / ε) := by
    simp only [c, show (1 : Fin 2) ≠ 0 by decide, if_false, real_inner_smul_right,
      real_inner_self_eq_norm_sq]
    field_simp
  have hU : imputedU q τ (id : Fin 2 → Fin 2) c {0} = Real.exp (-(1 / ε)) := by
    simp only [imputedU, hcompl, Finset.sum_singleton, hcount, Nat.cast_one, one_mul, hc1]
  have hUpos : 0 < Real.exp (-(1 / ε)) := Real.exp_pos _
  have hUε : Real.exp (-(1 / ε)) ≤ ε := by
    have h1 := Real.add_one_le_exp (1 / ε)
    rw [Real.exp_neg, inv_le_comm₀ (Real.exp_pos _) hε]
    have : 1 / ε = ε⁻¹ := one_div ε
    linarith
  obtain ⟨hlow, hup⟩ := imputation_sparse_ratio_bounds (by norm_num) hρ hK hS q hτ hr0
    (fun _ _ => rfl)
  have hsp := sparse_certErr_uniform hρ hK hS q hτ (r := r) (fun _ _ => rfl)
  rw [har] at hlow hup hsp
  rw [hZ, hU] at hlow hsp
  set Es := certErr (attn q τ) (ballTwins id c (fun _ => r) c {0}) (sparseOut q τ id c {0})
  have hEs : 0 < Es := by rw [hsp]; positivity
  have hea : 0 ≤ 1 - Real.exp (-a) := by
    have : Real.exp (-a) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    linarith
  have hea1 : 1 - Real.exp (-a) ≤ 1 := by linarith [Real.exp_pos (-a)]
  have hμ0 : 0 ≤ Real.exp (-(1 / ε)) / (1 + Real.exp (-(1 / ε))) := by positivity
  have hμ : Real.exp (-(1 / ε)) / (1 + Real.exp (-(1 / ε))) ≤ ε := by
    refine le_trans ?_ hUε
    rw [div_le_iff₀ (by positivity)]
    nlinarith
  refine ⟨hEs, le_trans ?_ hlow, hup⟩
  have : 1 - Real.exp (-a) - ε ≤
      (1 - Real.exp (-a)) * (1 - Real.exp (-(1 / ε)) / (1 + Real.exp (-(1 / ε)))) := by
    nlinarith
  exact mul_le_mul_of_nonneg_right this hEs.le

end Sharp

/-! ## (3) Unequal radii: sandwich between equal-radius problems -/

section Hetero

variable {n k d : ℕ}

theorem certErr_mono_twins {q : Vec d} {τ : ℝ} {T₁ T₂ : Set (Fin n → Vec d)}
    (hT₁ : T₁.Nonempty) (h : T₁ ⊆ T₂) (Q : Fin n → ℝ) :
    certErr (attn q τ) T₁ Q ≤ certErr (attn q τ) T₂ Q :=
  certErr_le_of hT₁ fun _ hK' =>
    tv_le_certErr (hT₁.mono h) (B := 1) (fun K₁ _ K₂ _ => tvDist_attn_le_one q τ K₁ K₂) Q
      (h hK')

/-- **Unequal radii: lower bound from the smallest radius.**  Ball summaries with
nonnegative radii, `τ > 0`, some fetched token, and every unfetched radius `≥ rmin ≥ 0`.
With `x = e^{‖q‖ rmin/τ}`, every unfetched token set `T` gives
`gLift x Z U t_T ≤ certErr(imputed)` and `gLower x Z U t_T ≤ certErr(imputed)`.  (The
certified error dominates the equal-radius certified error at `rmin`, computed on the
imputed key array, which is a twin.) -/
theorem imputation_certErr_hetero_lower (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d)
    {τ : ℝ} (hτ : 0 < τ) {rmin : ℝ} (hmin0 : 0 ≤ rmin) (hmin : ∀ j ∉ S, rmin ≤ ρ j) :
    ∀ T ⊆ (tok b S)ᶜ,
      gLift (Real.exp (‖q‖ * rmin / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
          (∑ i ∈ T, impW q τ b c K S i) ≤
        certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ∧
      gLower (Real.exp (‖q‖ * rmin / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
          (∑ i ∈ T, impW q τ b c K S i) ≤
        certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) := by
  set ρl : Fin k → ℝ := fun j => if j ∈ S then ρ j else rmin with hρl
  set K₀ := imputeKeys b c K S with hK₀def
  have hρl0 : ∀ j, 0 ≤ ρl j := fun j => by
    simp only [hρl]; split_ifs
    · exact hρ j
    · exact hmin0
  have hρlle : ∀ j, ρl j ≤ ρ j := fun j => by
    simp only [hρl]; split_ifs with h
    · exact le_rfl
    · exact hmin j h
  have hK₀ : BallClass b c ρl K₀ := fun i => by
    simp only [hK₀def, imputeKeys, hρl]
    by_cases h : b i ∈ S
    · simp only [h, if_true]; exact hK i
    · simp only [h, if_false, sub_self, norm_zero]; exact hmin0
  have hidem : imputeKeys b c K₀ S = K₀ := by
    funext i
    simp only [hK₀def, imputeKeys]
    by_cases h : b i ∈ S <;> simp [h]
  have himp : imputed q τ b c K₀ S = imputed q τ b c K S := by
    unfold imputed; rw [hidem]
  have hW : impW q τ b c K₀ S = impW q τ b c K S := by
    unfold impW; rw [hidem]
  have hZ : fetchedZ q τ b K₀ S = fetchedZ q τ b K S := by
    unfold fetchedZ
    refine Finset.sum_congr rfl fun i hi => ?_
    simp [score, hK₀def, imputeKeys, mem_tok.mp hi]
  have hsub : ballTwins b c ρl K₀ S ⊆ ballTwins b c ρ K S := by
    rintro K' ⟨h1, h2⟩
    refine ⟨fun i => (h1 i).trans (hρlle _), fun i hi => ?_⟩
    rw [← h2 i hi]
    simp [hK₀def, imputeKeys, hi]
  have hT : (ballTwins b c ρl K₀ S).Nonempty := ⟨K₀, self_mem_ballTwins hK₀ S⟩
  have hmono := certErr_mono_twins (q := q) (τ := τ) hT hsub (imputed q τ b c K S)
  obtain ⟨hlow, -⟩ := imputation_certErr_uniform_exact hn hρl0 hK₀ hS q hτ (r := rmin)
    (fun j hj => by simp [hρl, hj])
  intro T hT'
  obtain ⟨h1, h2⟩ := hlow T hT'
  rw [hZ, hW, himp] at h1 h2
  exact ⟨h1.trans hmono, h2.trans hmono⟩

/-- **Unequal radii: upper bound from the largest radius.**  Ball summaries with
nonnegative radii, `τ > 0`, some fetched token, every unfetched radius `≤ rmax`, and
`‖q‖ rmax/τ > 0`.  With `x = e^{‖q‖ rmax/τ}`:
`certErr(imputed) ≤ closedForm x Z U`, and for some unfetched token set `T`,
`certErr(imputed) ≤ max (gLift x Z U t_T) (gLower x Z U t_T)`. -/
theorem imputation_certErr_hetero_upper (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d)
    {τ : ℝ} (hτ : 0 < τ) {rmax : ℝ} (hmax : ∀ j ∉ S, ρ j ≤ rmax)
    (ha : 0 < ‖q‖ * rmax / τ) :
    certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
        closedForm (Real.exp (‖q‖ * rmax / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S) ∧
      ∃ T ⊆ (tok b S)ᶜ,
        certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
          max (gLift (Real.exp (‖q‖ * rmax / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
              (∑ i ∈ T, impW q τ b c K S i))
            (gLower (Real.exp (‖q‖ * rmax / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
              (∑ i ∈ T, impW q τ b c K S i)) := by
  have hrmax : 0 < rmax := by
    by_contra h
    push_neg at h
    have : ‖q‖ * rmax / τ ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (norm_nonneg _) h)
        hτ.le
    linarith
  set ρh : Fin k → ℝ := fun j => if j ∈ S then ρ j else rmax with hρh
  have hρh0 : ∀ j, 0 ≤ ρh j := fun j => by
    simp only [hρh]; split_ifs
    · exact hρ j
    · exact hrmax.le
  have hle : ∀ j, ρ j ≤ ρh j := fun j => by
    simp only [hρh]; split_ifs with h
    · exact le_rfl
    · exact hmax j h
  have hKh : BallClass b c ρh K := fun i => (hK i).trans (hle _)
  have hsub : ballTwins b c ρ K S ⊆ ballTwins b c ρh K S :=
    fun K' ⟨h1, h2⟩ => ⟨fun i => (h1 i).trans (hle _), h2⟩
  have hmono := certErr_mono_twins (q := q) (τ := τ) ⟨K, self_mem_ballTwins hK S⟩ hsub
    (imputed q τ b c K S)
  have hru : ∀ j ∉ S, ρh j = rmax := fun j hj => by simp [hρh, hj]
  refine ⟨hmono.trans (imputation_certErr_le_closedForm hn hρh0 hKh hS q hτ hru ha), ?_⟩
  obtain ⟨-, T, hT, hE⟩ := imputation_certErr_uniform_exact hn hρh0 hKh hS q hτ hru
  exact ⟨T, hT, hmono.trans hE.le⟩

end Hetero

/-! ## (4) The twin radius: imputation is within `1 + tanh a` of optimal -/

section Radius

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- **Mirror inequality.**  Positive weights `u, w, w'` with `w_i w'_i = u_i²` and
`w_i / u_i ∈ [e^{-a}, e^{a}]` (`a ≥ 0`): the normalized `w` and its log-mirror `w'` about
`u` are at TV distance at least `(1 + e^{-2a})` times the distance from `w` to `u`:
`(1 + e^{-2a}) TV(P_w, P_u) ≤ TV(P_w, P_{w'})`.
Proof: on `A = {P_u ≤ P_w}`, Cauchy–Schwarz gives `W W' ≥ V²`, hence pointwise
`P_u(i) - P_{w'}(i) ≥ (P_w(i) - P_u(i)) P_u(i)/P_w(i) ≥ e^{-2a} (P_w(i) - P_u(i))`. -/
theorem mirror_tvDist_ge [Nonempty ι] {u w w' : ι → ℝ} (hu : ∀ i, 0 < u i)
    (hw : ∀ i, 0 < w i) (hw' : ∀ i, 0 < w' i) (hprod : ∀ i, w i * w' i = u i ^ 2)
    {a : ℝ} (hlo : ∀ i, Real.exp (-a) * u i ≤ w i) (hhi : ∀ i, w i ≤ Real.exp a * u i) :
    (1 + Real.exp (-(2 * a))) * tvDist (softmaxDist w) (softmaxDist u) ≤
      tvDist (softmaxDist w) (softmaxDist w') := by
  set W := ∑ i, w i
  set W' := ∑ i, w' i
  set V := ∑ i, u i
  have hW : 0 < W := Finset.sum_pos (fun i _ => hw i) Finset.univ_nonempty
  have hW' : 0 < W' := Finset.sum_pos (fun i _ => hw' i) Finset.univ_nonempty
  have hV : 0 < V := Finset.sum_pos (fun i _ => hu i) Finset.univ_nonempty
  set e := Real.exp (-a)
  have he : 0 < e := Real.exp_pos _
  have he2 : Real.exp (-(2 * a)) = e ^ 2 := by
    rw [sq, ← Real.exp_add]; ring_nf
  have hCS : V ^ 2 ≤ W * W' := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => Real.sqrt (w i))
      (fun i => Real.sqrt (w' i))
    have e1 : ∀ i, Real.sqrt (w i) * Real.sqrt (w' i) = u i := fun i => by
      rw [← Real.sqrt_mul (hw i).le, hprod, Real.sqrt_sq (hu i).le]
    simp only [e1, Real.sq_sqrt (hw _).le, Real.sq_sqrt (hw' _).le] at h
    exact h
  have heV : e * V ≤ W := by
    rw [Finset.mul_sum]; exact Finset.sum_le_sum fun i _ => hlo i
  have hew : ∀ i, e * w i ≤ u i := fun i => by
    have := mul_le_mul_of_nonneg_left (hhi i) he.le
    rwa [← mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, one_mul] at this
  have hpt : ∀ i, u i / V ≤ w i / W →
      e ^ 2 * (w i / W - u i / V) ≤ u i / V - w' i / W' := by
    intro i hi
    have hwi := hw i
    have hui := hu i
    have hA : u i * W ≤ w i * V := by
      rw [div_le_div_iff₀ hV hW] at hi; linarith
    have hw'eq : w' i = u i ^ 2 / w i := by
      rw [eq_div_iff hwi.ne', mul_comm]; exact hprod i
    have hb1 : w' i / W' ≤ u i ^ 2 * W / (w i * V ^ 2) := by
      have hVW : V ^ 2 / W ≤ W' := by rw [div_le_iff₀ hW]; linarith
      calc w' i / W' ≤ w' i / (V ^ 2 / W) :=
            div_le_div_of_nonneg_left (hw' i).le (by positivity) hVW
        _ = u i ^ 2 * W / (w i * V ^ 2) := by
            rw [hw'eq]; field_simp
    have hkey : u i / V - u i ^ 2 * W / (w i * V ^ 2) - e ^ 2 * (w i / W - u i / V) =
        (w i * V - u i * W) * (u i * W - e ^ 2 * (w i * V)) / (w i * W * V ^ 2) := by
      field_simp
    have hnn : 0 ≤ (w i * V - u i * W) * (u i * W - e ^ 2 * (w i * V)) /
        (w i * W * V ^ 2) := by
      refine div_nonneg (mul_nonneg (by linarith) ?_) (by positivity)
      have : e ^ 2 * (w i * V) = (e * w i) * (e * V) := by ring
      rw [this, sub_nonneg]
      exact mul_le_mul (hew i) heV (by positivity) hui.le
    linarith
  have hP : ∑ i, softmaxDist w i = 1 := softmaxDist_sum hw
  have hQ : ∑ i, softmaxDist u i = 1 := softmaxDist_sum hu
  have hP' : ∑ i, softmaxDist w' i = 1 := softmaxDist_sum hw'
  set A := univ.filter fun i => softmaxDist u i ≤ softmaxDist w i
  rw [tvDist_eq_pos_part hP hQ, he2]
  have h1 := sub_le_tvDist (p := softmaxDist w) (q := softmaxDist w') (by rw [hP, hP']) A
  have h2 : ∑ i ∈ A, e ^ 2 * (softmaxDist w i - softmaxDist u i) ≤
      ∑ i ∈ A, (softmaxDist u i - softmaxDist w' i) :=
    Finset.sum_le_sum fun i hi => hpt i (Finset.mem_filter.mp hi).2
  rw [← Finset.mul_sum] at h2
  have h3 : ∑ i ∈ A, (softmaxDist u i - softmaxDist w' i) =
      ∑ i ∈ A, softmaxDist u i - ∑ i ∈ A, softmaxDist w' i := Finset.sum_sub_distrib _ _
  have h4 : ∑ i ∈ A, (softmaxDist w i - softmaxDist u i) =
      ∑ i ∈ A, softmaxDist w i - ∑ i ∈ A, softmaxDist u i := Finset.sum_sub_distrib _ _
  rw [h4] at h2 ⊢
  linarith

end Radius

section RadiusBall

variable {n k d : ℕ}

theorem lowW_mul_highW (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (K : Fin n → Vec d) (S : Finset (Fin k)) (i : Fin n) :
    lowW q τ b c ρ K S i * highW q τ b c ρ K S i = impW q τ b c K S i ^ 2 := by
  unfold lowW highW
  rw [mul_mul_mul_comm, ← Real.exp_add, neg_add_cancel, Real.exp_zero, one_mul, sq]

/-- **Imputation against the twin radius.**  Ball summaries with nonnegative radii,
`τ > 0`, every unfetched radius `≤ r` (`r ≥ 0`), `a = ‖q‖ r/τ`.  Then
* `(1 + e^{-2a}) · certErr(imputed) ≤ twinDiam`;
* `(1 + e^{-2a}) · certErr(imputed) ≤ 2 · twinRadius`;
* `twinRadius ≤ certErr(imputed)`.
So `certErr(imputed) ≤ (2/(1 + e^{-2a})) · twinRadius = (1 + tanh a) · twinRadius`
(`imputation_certErr_le_one_add_tanh_mul_radius`), sharpening the interpolatory factor
`2` of `Imputation.imputation_two_optimal`.  Proof: the extreme twin attaining the
certified error and its mirror twin (lifted and lowered sets swapped) are far apart by
`mirror_tvDist_ge`. -/
theorem imputation_vs_twinRadius (hn : 0 < n) {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d} (hK : BallClass b c ρ K)
    (S : Finset (Fin k)) (q : Vec d) {τ : ℝ} (hτ : 0 < τ) {r : ℝ} (hr0 : 0 ≤ r)
    (hr : ∀ j ∉ S, ρ j ≤ r) :
    (1 + Real.exp (-(2 * (‖q‖ * r / τ)))) *
          certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
        twinDiam (attn q τ) (ballTwins b c ρ K S) ∧
      (1 + Real.exp (-(2 * (‖q‖ * r / τ)))) *
          certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
        2 * twinRadius (attn q τ) (ballTwins b c ρ K S) ∧
      twinRadius (attn q τ) (ballTwins b c ρ K S) ≤
        certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) := by
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hB : ∀ K₁ ∈ ballTwins b c ρ K S, ∀ K₂ ∈ ballTwins b c ρ K S,
      tvDist (attn q τ K₁) (attn q τ K₂) ≤ 1 := fun K₁ _ K₂ _ => tvDist_attn_le_one q τ K₁ K₂
  have hT : (ballTwins b c ρ K S).Nonempty := ⟨K, self_mem_ballTwins hK S⟩
  obtain ⟨-, A, hmem, hA⟩ := imputation_certErr_eq_boxMax hn hρ hK S q hτ
  have hmem' := vertexKeys_mem_ballTwins hρ hK q S Aᶜ
  set a := ‖q‖ * r / τ
  have hhw : ∀ i, halfWidth q τ b ρ S i ≤ a := fun i => by
    unfold halfWidth
    split_ifs with hi
    · exact div_nonneg (mul_nonneg (norm_nonneg _) hr0) hτ.le
    · exact div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_left (hr _ hi) (norm_nonneg _)) hτ.le
  set L := lowW q τ b c ρ K S
  set H := highW q τ b c ρ K S
  set u := impW q τ b c K S
  have hLH := lowW_le_highW (q := q) (b := b) hτ c hρ K S
  have hu : ∀ i, 0 < u i := fun _ => Real.exp_pos _
  have hLlo : ∀ i, Real.exp (-a) * u i ≤ L i := fun i =>
    mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (by linarith [hhw i])) (hu i).le
  have hHhi : ∀ i, H i ≤ Real.exp a * u i := fun i =>
    mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (hhw i)) (hu i).le
  have hvpos : ∀ B : Finset (Fin n), ∀ i, 0 < vertex L H B i := fun B i =>
    (lowW_pos q τ b c ρ K S i).trans_le (vertex_mem_box hLH B i).1
  have hmir := mirror_tvDist_ge (u := u) (w := vertex L H A) (w' := vertex L H Aᶜ) hu
    (hvpos A) (hvpos Aᶜ)
    (fun i => by
      unfold vertex
      by_cases h : i ∈ A
      · simp only [h, if_true, Finset.mem_compl, not_true_eq_false, if_false]
        rw [mul_comm]; exact lowW_mul_highW q τ b c ρ K S i
      · simp only [h, if_false, Finset.mem_compl, not_false_eq_true, if_true]
        exact lowW_mul_highW q τ b c ρ K S i)
    (fun i => (hLlo i).trans (vertex_mem_box hLH A i).1)
    (fun i => (vertex_mem_box hLH A i).2.trans (hHhi i))
  rw [← attn_vertexKeys, ← attn_vertexKeys, ← imputed_eq_softmaxDist, hA] at hmir
  have hdiam : tvDist (attn q τ (vertexKeys q b c ρ K S A))
      (attn q τ (vertexKeys q b c ρ K S Aᶜ)) ≤ twinDiam (attn q τ) (ballTwins b c ρ K S) :=
    le_csSup (twinDiam_bddAbove hB) ⟨(_, _), ⟨hmem, hmem'⟩, rfl⟩
  have h1 := hmir.trans hdiam
  exact ⟨h1, h1.trans (twinDiam_le_two_mul_twinRadius hT hB), twinRadius_le_certErr hT hB _⟩

/-- **Imputation is `(1 + tanh a)`-optimal.**  Under the hypotheses of
`imputation_vs_twinRadius`: `certErr(imputed) ≤ (1 + tanh a) · twinRadius`,
`a = ‖q‖ r/τ`.  The factor tends to `1` as `a → 0` and is `< 2` for every finite `a`. -/
theorem imputation_certErr_le_one_add_tanh_mul_radius (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) (S : Finset (Fin k)) (q : Vec d) {τ : ℝ} (hτ : 0 < τ)
    {r : ℝ} (hr0 : 0 ≤ r) (hr : ∀ j ∉ S, ρ j ≤ r) :
    certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
      (1 + Real.tanh (‖q‖ * r / τ)) * twinRadius (attn q τ) (ballTwins b c ρ K S) := by
  obtain ⟨-, h, -⟩ := imputation_vs_twinRadius hn hρ hK S q hτ hr0 hr
  rw [← two_div_one_add_exp_eq]
  have hp : 0 < 1 + Real.exp (-(2 * (‖q‖ * r / τ))) := by positivity
  rw [div_mul_eq_mul_div, le_div_iff₀ hp]
  linarith

end RadiusBall

end TauGap.ImputationClosed
