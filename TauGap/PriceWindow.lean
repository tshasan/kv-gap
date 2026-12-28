import TauGap.MassPriceOfCertainty
import Mathlib.Data.Real.GoldenRatio

/-!
# TauGap.PriceWindow

Two complements to `TauGap.MassPriceOfCertainty`.

## (A) The phase boundary of the price-of-certainty window

Write `x = exp (-2 ‖q‖ ρ / τ)`.  The headline `mass_price_of_certainty_headline` needs
`oracleValue ≤ ε < twinThreshold`, i.e.

  `(k-1) x / (1 + (k-1) x) ≤ ε < 1 / (2 + (k-2) x)`.

* `price_window_nonempty_iff_poly`: for `k ≥ 2` and `x ≥ 0` the window is nonempty iff
  `(k-1)(k-2) x² + (k-1) x - 1 < 0`.
* `price_window_nonempty_iff`, `price_window_nonempty_iff_log`: on the instance, the window
  is nonempty iff `x < windowRoot k`, iff `2 ‖q‖ ρ / τ > log (1 / windowRoot k)`, where
  `windowRoot k = 2 / ((k-1) + √((k-1)(5k-9)))` is the nonnegative root of the quadratic.
  For `k ≥ 3` this is `(√((k-1)(5k-9)) - (k-1)) / (2 (k-1)(k-2))` (`windowRoot_eq_closed`),
  and `windowRoot 2 = 1` (`windowRoot_two`: for `k = 2` the window is nonempty iff `x < 1`).
* `tendsto_mul_windowRoot`: `(k-1) · windowRoot k → (√5 - 1)/2 = 1/φ`.
* `tendsto_window_pinch`: at `x = windowRoot k` both ends of the window coincide
  (`oracleX_windowRoot_eq_twinX`), and the common value tends to `(3 - √5)/2 = 1/φ²`.
* `tendsto_log_windowRoot`: `log (1 / windowRoot k) - log (k-1) → log φ`.  So the window is
  nonempty iff `2‖q‖ρ/τ > log (k-1) + c_k` with `c_k → log φ`.
* `window_low_temperature`: as `τ → 0⁺` (with `‖q‖ ρ > 0`) the window tends to `[0, 1/2)`.

## (B) Exact-mean summaries: the attained exponential-sum bound

For a block of `m` scores `s_i` with exact mean `c` and `|s_i - c| ≤ ρ`,

  `∑ exp (a s_i) ≤ exp (a c) · ((m mod 2) + 2 ⌊m/2⌋ cosh (a ρ))`

(`sum_exp_le_exact_mean`): `m · exp (a c) · cosh (a ρ)` for even `m`
(`sum_exp_le_exact_mean_even`) and `exp (a c) · ((m-1) cosh (a ρ) + 1)` for odd `m`
(`sum_exp_le_exact_mean_odd`).  The bound is attained by `±ρ` pairs (plus one score at the
mean when `m` is odd): `exact_mean_attained_even`, `exact_mean_attained_odd`.  The proof is the
chord (convexity) step of Hoeffding's lemma and of the Edmundson–Madansky inequality, applied
separately to the scores above and below the mean, plus the count bound
`min (#above, #below) ≤ ⌊m/2⌋`.  The vector version (`sum_exp_inner_le_exact_mean`) follows by
Cauchy–Schwarz, `|⟨q, k_i - c⟩| ≤ ‖q‖ ρ`, and is attained by keys `c ± (ρ/‖q‖) q`
(`exact_mean_vector_attained_even`).
-/

namespace TauGap.PriceWindow

open Finset Filter Topology
open scoped BigOperators
open TauGap.MassPrice (Vec oracleValue twinThreshold)

/-! ## (A) The window as a function of `x` -/

/-- Oracle value `(k-1) x / (1 + (k-1) x)` as a function of `x`. -/
noncomputable def oracleX (k : ℕ) (x : ℝ) : ℝ := ((k : ℝ) - 1) * x / (1 + ((k : ℝ) - 1) * x)

/-- Twin threshold `1 / (2 + (k-2) x)` as a function of `x`. -/
noncomputable def twinX (k : ℕ) (x : ℝ) : ℝ := 1 / (2 + ((k : ℝ) - 2) * x)

/-- The boundary quadratic `(k-1)(k-2) x² + (k-1) x - 1`. -/
def windowPoly (k : ℕ) (x : ℝ) : ℝ :=
  ((k : ℝ) - 1) * ((k : ℝ) - 2) * x ^ 2 + ((k : ℝ) - 1) * x - 1

/-- The nonnegative root of `windowPoly k`, in rationalized form
`2 / ((k-1) + √((k-1)(5k-9)))`. -/
noncomputable def windowRoot (k : ℕ) : ℝ :=
  2 / (((k : ℝ) - 1) + √(((k : ℝ) - 1) * (5 * (k : ℝ) - 9)))

theorem oracleValue_eq_oracleX {d : ℕ} (k : ℕ) (q : Vec d) (ρ τ : ℝ) :
    oracleValue k q ρ τ = oracleX k (Real.exp (-2 * (‖q‖ * ρ) / τ)) := rfl

theorem twinThreshold_eq_twinX {d : ℕ} (k : ℕ) (q : Vec d) (ρ τ : ℝ) :
    twinThreshold k q ρ τ = twinX k (Real.exp (-2 * (‖q‖ * ρ) / τ)) := rfl

variable {k : ℕ}

private theorem k_ge (hk : 2 ≤ k) : (2 : ℝ) ≤ k := by exact_mod_cast hk

/-- For `k ≥ 2`, `x ≥ 0`: `oracleX < twinX` iff the boundary quadratic is negative. -/
theorem oracleX_lt_twinX_iff (hk : 2 ≤ k) {x : ℝ} (hx : 0 ≤ x) :
    oracleX k x < twinX k x ↔ windowPoly k x < 0 := by
  have hk2 := k_ge hk
  have h1 : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  have h2 : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  unfold oracleX twinX
  rw [div_lt_div_iff₀ h1 h2]
  have key : ((k : ℝ) - 1) * x * (2 + ((k : ℝ) - 2) * x) - 1 * (1 + ((k : ℝ) - 1) * x)
      = windowPoly k x := by unfold windowPoly; ring
  constructor <;> intro h <;> linarith

/-- At a root of the quadratic the two ends of the window coincide. -/
theorem oracleX_eq_twinX_of_poly_eq_zero (hk : 2 ≤ k) {x : ℝ} (hx : 0 ≤ x)
    (hp : windowPoly k x = 0) : oracleX k x = twinX k x := by
  have hk2 := k_ge hk
  have h1 : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  have h2 : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  unfold oracleX twinX
  rw [div_eq_div_iff h1.ne' h2.ne']
  unfold windowPoly at hp
  linear_combination hp

private theorem sqrtD_facts (hk : 2 ≤ k) :
    0 ≤ ((k : ℝ) - 1) * (5 * (k : ℝ) - 9) ∧
    √(((k : ℝ) - 1) * (5 * (k : ℝ) - 9)) ^ 2 = ((k : ℝ) - 1) * (5 * (k : ℝ) - 9) ∧
    0 ≤ √(((k : ℝ) - 1) * (5 * (k : ℝ) - 9)) := by
  have hk2 := k_ge hk
  have hD : 0 ≤ ((k : ℝ) - 1) * (5 * (k : ℝ) - 9) := by nlinarith
  exact ⟨hD, Real.sq_sqrt hD, Real.sqrt_nonneg _⟩

private theorem windowRoot_den_pos (hk : 2 ≤ k) :
    0 < ((k : ℝ) - 1) + √(((k : ℝ) - 1) * (5 * (k : ℝ) - 9)) := by
  have hk2 := k_ge hk
  have := (sqrtD_facts hk).2.2
  linarith

theorem windowRoot_pos (hk : 2 ≤ k) : 0 < windowRoot k :=
  div_pos two_pos (windowRoot_den_pos hk)

/-- `windowRoot k` is a root of the boundary quadratic. -/
theorem windowPoly_windowRoot (hk : 2 ≤ k) : windowPoly k (windowRoot k) = 0 := by
  obtain ⟨-, hs, -⟩ := sqrtD_facts hk
  have hden := windowRoot_den_pos hk
  set s := √(((k : ℝ) - 1) * (5 * (k : ℝ) - 9))
  set r := windowRoot k with hr_def
  have hr : r * (((k : ℝ) - 1) + s) = 2 := by
    rw [hr_def, windowRoot]; exact div_mul_cancel₀ _ hden.ne'
  have hmul : windowPoly k r * (((k : ℝ) - 1) + s) ^ 2 = 0 := by
    unfold windowPoly
    linear_combination
      (((k : ℝ) - 1) * ((k : ℝ) - 2) * (r * (((k : ℝ) - 1) + s) + 2) +
        ((k : ℝ) - 1) * (((k : ℝ) - 1) + s)) * hr - hs
  rcases mul_eq_zero.1 hmul with h | h
  · exact h
  · exact absurd (pow_eq_zero_iff (n := 2) (by norm_num) |>.1 h) hden.ne'

/-- For `x ≥ 0`, the boundary quadratic is negative iff `x < windowRoot k`. -/
theorem windowPoly_neg_iff (hk : 2 ≤ k) {x : ℝ} (hx : 0 ≤ x) :
    windowPoly k x < 0 ↔ x < windowRoot k := by
  have hk2 := k_ge hk
  have hr0 := windowRoot_pos hk
  have hpr := windowPoly_windowRoot hk
  set r := windowRoot k
  have hF : 0 < ((k : ℝ) - 1) * ((k : ℝ) - 2) * (x + r) + ((k : ℝ) - 1) := by
    have : 0 ≤ ((k : ℝ) - 1) * ((k : ℝ) - 2) * (x + r) := by
      apply mul_nonneg (mul_nonneg (by linarith) (by linarith)) (by linarith)
    linarith
  have hf : windowPoly k x =
      (x - r) * (((k : ℝ) - 1) * ((k : ℝ) - 2) * (x + r) + ((k : ℝ) - 1)) := by
    unfold windowPoly at hpr ⊢
    linear_combination hpr
  rw [hf]
  constructor
  · intro h
    by_contra hc
    push_neg at hc
    nlinarith [mul_nonneg (sub_nonneg.2 hc) hF.le]
  · intro h
    exact mul_neg_of_neg_of_pos (by linarith) hF

/-- **Window, polynomial form.**  For `k ≥ 2` and `x ≥ 0`: some `ε` satisfies
`oracleX k x ≤ ε < twinX k x` iff `(k-1)(k-2) x² + (k-1) x - 1 < 0`, iff `x < windowRoot k`. -/
theorem window_nonempty_iff_x (hk : 2 ≤ k) {x : ℝ} (hx : 0 ≤ x) :
    ((∃ ε : ℝ, oracleX k x ≤ ε ∧ ε < twinX k x) ↔ windowPoly k x < 0) ∧
    ((∃ ε : ℝ, oracleX k x ≤ ε ∧ ε < twinX k x) ↔ x < windowRoot k) := by
  have h0 : (∃ ε : ℝ, oracleX k x ≤ ε ∧ ε < twinX k x) ↔ oracleX k x < twinX k x :=
    ⟨fun ⟨_, h1, h2⟩ => h1.trans_lt h2, fun h => ⟨_, le_rfl, h⟩⟩
  rw [h0, oracleX_lt_twinX_iff hk hx]
  exact ⟨Iff.rfl, windowPoly_neg_iff hk hx⟩

/-- **Window of the price-of-certainty headline, polynomial form.**  For `k ≥ 2`, the
hypotheses `oracleValue ≤ ε < twinThreshold` of `mass_price_of_certainty_headline` can be met
by some `ε` iff `(k-1)(k-2) x² + (k-1) x - 1 < 0`, `x = exp (-2 ‖q‖ ρ / τ)`. -/
theorem price_window_nonempty_iff_poly {d : ℕ} (hk : 2 ≤ k) (q : Vec d) (ρ τ : ℝ) :
    (∃ ε : ℝ, oracleValue k q ρ τ ≤ ε ∧ ε < twinThreshold k q ρ τ) ↔
      windowPoly k (Real.exp (-2 * (‖q‖ * ρ) / τ)) < 0 :=
  (window_nonempty_iff_x hk (Real.exp_pos _).le).1

/-- **Window of the price-of-certainty headline, root form.**  For `k ≥ 2`, the window is
nonempty iff `exp (-2 ‖q‖ ρ / τ) < windowRoot k`. -/
theorem price_window_nonempty_iff {d : ℕ} (hk : 2 ≤ k) (q : Vec d) (ρ τ : ℝ) :
    (∃ ε : ℝ, oracleValue k q ρ τ ≤ ε ∧ ε < twinThreshold k q ρ τ) ↔
      Real.exp (-2 * (‖q‖ * ρ) / τ) < windowRoot k :=
  (window_nonempty_iff_x hk (Real.exp_pos _).le).2

/-- **Window, logarithmic form.**  For `k ≥ 2`, the window is nonempty iff
`2 ‖q‖ ρ / τ > log (1 / windowRoot k)`. -/
theorem price_window_nonempty_iff_log {d : ℕ} (hk : 2 ≤ k) (q : Vec d) (ρ τ : ℝ) :
    (∃ ε : ℝ, oracleValue k q ρ τ ≤ ε ∧ ε < twinThreshold k q ρ τ) ↔
      Real.log (1 / windowRoot k) < 2 * (‖q‖ * ρ) / τ := by
  rw [price_window_nonempty_iff hk, ← Real.lt_log_iff_exp_lt (windowRoot_pos hk),
    one_div, Real.log_inv]
  have : -2 * (‖q‖ * ρ) / τ = -(2 * (‖q‖ * ρ) / τ) := by ring
  rw [this]
  constructor <;> intro h <;> linarith

/-- For `k = 2` the root is `1`: the window is nonempty iff `x < 1`. -/
theorem windowRoot_two : windowRoot 2 = 1 := by
  unfold windowRoot
  norm_num

/-- For `k ≥ 3`, the root in the quadratic-formula form
`(√((k-1)(5k-9)) - (k-1)) / (2 (k-1)(k-2))`. -/
theorem windowRoot_eq_closed (hk : 3 ≤ k) :
    windowRoot k = (√(((k : ℝ) - 1) * (5 * (k : ℝ) - 9)) - ((k : ℝ) - 1)) /
      (2 * ((k : ℝ) - 1) * ((k : ℝ) - 2)) := by
  have hk3 : (3 : ℝ) ≤ k := by exact_mod_cast hk
  obtain ⟨-, hs, -⟩ := sqrtD_facts (by omega : 2 ≤ k)
  have hden := windowRoot_den_pos (by omega : 2 ≤ k)
  have hden2 : (2 * ((k : ℝ) - 1) * ((k : ℝ) - 2)) ≠ 0 := by
    have : 0 < 2 * ((k : ℝ) - 1) * ((k : ℝ) - 2) := by
      apply mul_pos (mul_pos two_pos (by linarith)) (by linarith)
    exact this.ne'
  unfold windowRoot
  rw [div_eq_div_iff hden.ne' hden2]
  linear_combination (-1 : ℝ) * hs

/-- For `k ≥ 3` the root lies in `(0, 1)`. -/
theorem windowRoot_lt_one (hk : 3 ≤ k) : windowRoot k < 1 := by
  have hk3 : (3 : ℝ) ≤ k := by exact_mod_cast hk
  have hden := windowRoot_den_pos (by omega : 2 ≤ k)
  have hs : 0 < √(((k : ℝ) - 1) * (5 * (k : ℝ) - 9)) :=
    Real.sqrt_pos.2 (by nlinarith)
  unfold windowRoot
  rw [div_lt_one hden]
  linarith

/-- Eventual rewriting `(k-1) · windowRoot k = 2 / (1 + √(5 - 4/(k-1)))` for `k ≥ 2`. -/
private theorem mul_windowRoot_eq (hk : 2 ≤ k) :
    ((k : ℝ) - 1) * windowRoot k = 2 / (1 + √(5 - 4 / ((k : ℝ) - 1))) := by
  have hk2 := k_ge hk
  have hn : 0 < (k : ℝ) - 1 := by linarith
  have hD : ((k : ℝ) - 1) * (5 * (k : ℝ) - 9) = ((k : ℝ) - 1) ^ 2 * (5 - 4 / ((k : ℝ) - 1)) := by
    field_simp; ring
  have hsq : 0 ≤ √(5 - 4 / ((k : ℝ) - 1)) := Real.sqrt_nonneg _
  unfold windowRoot
  rw [hD, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hn.le]
  have h1 : 0 < 1 + √(5 - 4 / ((k : ℝ) - 1)) := by linarith
  field_simp

private theorem sqrt5_sq : √(5 : ℝ) ^ 2 = 5 := Real.sq_sqrt (by norm_num)

private theorem sqrt5_gt_one : 1 < √(5 : ℝ) := by
  rw [show (1 : ℝ) = √1 by simp]
  exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)

/-- `(√5 - 1)/2 = 1/φ`. -/
theorem inv_goldenRatio_eq : Real.goldenRatio⁻¹ = (√5 - 1) / 2 := by
  rw [Real.inv_goldenRatio, Real.goldenConj]; ring

/-- **Asymptotics of the root.**  `(k-1) · windowRoot k → (√5 - 1)/2 = 1/φ`. -/
theorem tendsto_mul_windowRoot :
    Tendsto (fun k : ℕ => ((k : ℝ) - 1) * windowRoot k) atTop (𝓝 ((√5 - 1) / 2)) := by
  have h1 : Tendsto (fun k : ℕ => (k : ℝ) - 1) atTop atTop := by
    simpa [sub_eq_add_neg] using
      tendsto_atTop_add_const_right atTop (-1 : ℝ) tendsto_natCast_atTop_atTop
  have h2 : Tendsto (fun k : ℕ => (4 : ℝ) / ((k : ℝ) - 1)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop h1
  have h3 := ((tendsto_const_nhds (x := (5 : ℝ))).sub h2).sqrt
  have h4 := (tendsto_const_nhds (x := (1 : ℝ))).add h3
  have hne : (1 : ℝ) + √(5 - 0) ≠ 0 := by
    have := Real.sqrt_nonneg (5 - 0 : ℝ); linarith
  have h5 := (tendsto_const_nhds (x := (2 : ℝ))).div h4 hne
  have hval : (2 : ℝ) / (1 + √(5 - 0)) = (√5 - 1) / 2 := by
    rw [sub_zero, div_eq_div_iff (by linarith [sqrt5_gt_one]) two_ne_zero]
    linear_combination (-1 : ℝ) * sqrt5_sq
  rw [hval] at h5
  refine h5.congr' ?_
  filter_upwards [eventually_ge_atTop 2] with k hk
  exact (mul_windowRoot_eq hk).symm

/-- `(k-1) · windowRoot k → 1/φ`, stated with Mathlib's `Real.goldenRatio`. -/
theorem tendsto_mul_windowRoot_goldenRatio :
    Tendsto (fun k : ℕ => ((k : ℝ) - 1) * windowRoot k) atTop (𝓝 Real.goldenRatio⁻¹) := by
  rw [inv_goldenRatio_eq]; exact tendsto_mul_windowRoot

/-- At the boundary point `x = windowRoot k` the window pinches: both ends coincide. -/
theorem oracleX_windowRoot_eq_twinX (hk : 2 ≤ k) :
    oracleX k (windowRoot k) = twinX k (windowRoot k) :=
  oracleX_eq_twinX_of_poly_eq_zero hk (windowRoot_pos hk).le (windowPoly_windowRoot hk)

/-- **Pinch value.**  The common value of both window ends at `x = windowRoot k` tends to
`(3 - √5)/2 = 1/φ²`. -/
theorem tendsto_window_pinch :
    Tendsto (fun k : ℕ => oracleX k (windowRoot k)) atTop (𝓝 ((3 - √5) / 2)) ∧
    Tendsto (fun k : ℕ => twinX k (windowRoot k)) atTop (𝓝 ((3 - √5) / 2)) := by
  have hy := tendsto_mul_windowRoot
  have hne : (1 : ℝ) + (√5 - 1) / 2 ≠ 0 := by linarith [sqrt5_gt_one]
  have h := hy.div ((tendsto_const_nhds (x := (1 : ℝ))).add hy) hne
  have hval : (√5 - 1) / 2 / (1 + (√5 - 1) / 2) = (3 - √5) / 2 := by
    rw [div_eq_div_iff hne two_ne_zero]
    linear_combination (1 / 2 : ℝ) * sqrt5_sq
  rw [hval] at h
  refine ⟨h, h.congr' ?_⟩
  filter_upwards [eventually_ge_atTop 2] with k hk
  exact oracleX_windowRoot_eq_twinX hk

/-- `(3 - √5)/2 = 1/φ²`. -/
theorem inv_goldenRatio_sq_eq : (Real.goldenRatio⁻¹) ^ 2 = (3 - √5) / 2 := by
  rw [inv_goldenRatio_eq]
  linear_combination (1 / 4 : ℝ) * sqrt5_sq

/-- **Logarithmic boundary.**  `log (1 / windowRoot k) - log (k-1) → log φ`: the window is
nonempty iff `2 ‖q‖ ρ / τ > log (k-1) + c_k` with `c_k → log φ`. -/
theorem tendsto_log_windowRoot :
    Tendsto (fun k : ℕ => Real.log (1 / windowRoot k) - Real.log ((k : ℝ) - 1)) atTop
      (𝓝 (Real.log Real.goldenRatio)) := by
  have hy := tendsto_mul_windowRoot_goldenRatio
  have hφ : Real.goldenRatio⁻¹ ≠ 0 := inv_ne_zero Real.goldenRatio_pos.ne'
  have h := (hy.log hφ).neg
  rw [Real.log_inv, neg_neg] at h
  refine h.congr' ?_
  filter_upwards [eventually_ge_atTop 2] with k hk
  have hk2 := k_ge hk
  have hn : (k : ℝ) - 1 ≠ 0 := by linarith
  rw [Real.log_mul hn (windowRoot_pos hk).ne', one_div, Real.log_inv]
  ring

/-- **The `τ → 0⁺` limit.**  If `‖q‖ ρ > 0`, the window `[oracleValue, twinThreshold)` tends
to `[0, 1/2)`. -/
theorem window_low_temperature {d : ℕ} (k : ℕ) {q : Vec d} {ρ : ℝ} (hqρ : 0 < ‖q‖ * ρ) :
    Tendsto (fun τ => oracleValue k q ρ τ) (𝓝[>] 0) (𝓝 0) ∧
    Tendsto (fun τ => twinThreshold k q ρ τ) (𝓝[>] 0) (𝓝 (1 / 2)) := by
  have hlim : Tendsto (fun τ : ℝ => Real.exp (-2 * (‖q‖ * ρ) / τ)) (𝓝[>] 0) (𝓝 0) := by
    have h1 : Tendsto (fun τ : ℝ => τ⁻¹) (𝓝[>] 0) atTop := tendsto_inv_nhdsGT_zero
    have h2 : Tendsto (fun τ : ℝ => -2 * (‖q‖ * ρ) / τ) (𝓝[>] 0) atBot := by
      have := h1.const_mul_atTop_of_neg (r := -2 * (‖q‖ * ρ)) (by linarith)
      simpa [div_eq_mul_inv] using this
    exact Real.tendsto_exp_atBot.comp h2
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
  exact ⟨hO.comp hlim, hT.comp hlim⟩

/-! ## (B) Exact-mean summaries -/

/-- Chord bound for `exp` on a segment from `0`: `exp (t b) ≤ (1 - t) + t exp b`,
`t ∈ [0, 1]` (convexity of `exp`). -/
private theorem exp_mul_le_chord (b : ℝ) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    Real.exp (t * b) ≤ (1 - t) + t * Real.exp b := by
  have h := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ b) (sub_nonneg.2 ht1) ht0
    (by ring)
  simpa [smul_eq_mul] using h

/-- **Centered exact-mean bound.**  If `∑_{i ∈ s} u_i = 0` and `|u_i| ≤ r`, then
`∑ exp u_i ≤ (|s| mod 2) + 2 ⌊|s|/2⌋ cosh r`. -/
theorem sum_exp_le_of_sum_eq_zero {ι : Type*} (s : Finset ι) (u : ι → ℝ) {r : ℝ}
    (hr : 0 ≤ r) (hsum : ∑ i ∈ s, u i = 0) (hu : ∀ i ∈ s, |u i| ≤ r) :
    ∑ i ∈ s, Real.exp (u i) ≤
      ((s.card % 2 : ℕ) : ℝ) + 2 * ((s.card / 2 : ℕ) : ℝ) * Real.cosh r := by
  have hcard : ((s.card % 2 : ℕ) : ℝ) + 2 * ((s.card / 2 : ℕ) : ℝ) = (s.card : ℝ) := by
    exact_mod_cast Nat.mod_add_div s.card 2
  rcases hr.eq_or_lt with h0 | hpos
  · -- `r = 0`: every `u_i = 0`.
    subst h0
    have hz : ∀ i ∈ s, u i = 0 := fun i hi => abs_nonpos_iff.1 (hu i hi)
    rw [Finset.sum_congr rfl (fun i hi => by rw [hz i hi, Real.exp_zero]), Real.cosh_zero]
    simp [hcard]
  · classical
    set P := s.filter (fun i => 0 ≤ u i)
    set N := s.filter (fun i => ¬ 0 ≤ u i)
    set T := ∑ i ∈ P, u i with hTdef
    have hsplit := Finset.sum_filter_add_sum_filter_not s (fun i => 0 ≤ u i) u
    have hsplitE := Finset.sum_filter_add_sum_filter_not s (fun i => 0 ≤ u i)
      (fun i => Real.exp (u i))
    have hcardPN := Finset.filter_card_add_filter_neg_card_eq_card (s := s) (fun i => 0 ≤ u i)
    change P.card + N.card = s.card at hcardPN
    change ∑ i ∈ P, u i + ∑ i ∈ N, u i = ∑ i ∈ s, u i at hsplit
    change ∑ i ∈ P, Real.exp (u i) + ∑ i ∈ N, Real.exp (u i) = ∑ i ∈ s, Real.exp (u i)
      at hsplitE
    have hTN : ∑ i ∈ N, u i = -T := by linarith
    -- chord bounds on each side
    have hP : r * ∑ i ∈ P, Real.exp (u i) ≤ r * P.card + T * (Real.exp r - 1) := by
      have h := Finset.sum_le_sum (s := P) (f := fun i => r * Real.exp (u i))
        (g := fun i => r + u i * (Real.exp r - 1)) ?_
      · rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, ← Finset.sum_mul,
          ← Finset.mul_sum, ← hTdef] at h
        linarith
      intro i hi
      obtain ⟨his, hi0⟩ := Finset.mem_filter.1 hi
      have hir : u i ≤ r := (le_abs_self _).trans (hu i his)
      have h := exp_mul_le_chord r (div_nonneg hi0 hpos.le) ((div_le_one hpos).2 hir)
      rw [div_mul_cancel₀ _ hpos.ne'] at h
      calc r * Real.exp (u i) ≤ r * ((1 - u i / r) + u i / r * Real.exp r) :=
            mul_le_mul_of_nonneg_left h hpos.le
        _ = r + u i * (Real.exp r - 1) := by field_simp; ring
    have hN : r * ∑ i ∈ N, Real.exp (u i) ≤ r * N.card + T * (Real.exp (-r) - 1) := by
      have hT' : T = ∑ i ∈ N, (-u i) := by rw [Finset.sum_neg_distrib, hTN, neg_neg]
      have h := Finset.sum_le_sum (s := N) (f := fun i => r * Real.exp (u i))
        (g := fun i => r + -u i * (Real.exp (-r) - 1)) ?_
      · rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, ← Finset.sum_mul,
          ← Finset.mul_sum, ← hT'] at h
        linarith
      intro i hi
      obtain ⟨his, hi0⟩ := Finset.mem_filter.1 hi
      push_neg at hi0
      have hir : -u i ≤ r := (neg_le_abs _).trans (hu i his)
      have h := exp_mul_le_chord (-r) (div_nonneg (by linarith) hpos.le)
        ((div_le_one hpos).2 hir)
      have he : -u i / r * -r = u i := by field_simp
      rw [he] at h
      calc r * Real.exp (u i) ≤ r * ((1 - -u i / r) + -u i / r * Real.exp (-r)) :=
            mul_le_mul_of_nonneg_left h hpos.le
        _ = r + -u i * (Real.exp (-r) - 1) := by field_simp; ring
    -- `T ≤ r · ⌊|s|/2⌋`
    have hTP : T ≤ r * P.card := by
      have : T ≤ ∑ i ∈ P, r :=
        Finset.sum_le_sum fun i hi => (le_abs_self _).trans (hu i (Finset.mem_filter.1 hi).1)
      simpa [mul_comm] using this
    have hTNc : T ≤ r * N.card := by
      have : ∑ i ∈ N, (-u i) ≤ ∑ i ∈ N, r :=
        Finset.sum_le_sum fun i hi => (neg_le_abs _).trans (hu i (Finset.mem_filter.1 hi).1)
      rw [Finset.sum_neg_distrib, hTN, neg_neg] at this
      simpa [mul_comm] using this
    have hmin : P.card ≤ s.card / 2 ∨ N.card ≤ s.card / 2 := by omega
    have hT : T ≤ r * ((s.card / 2 : ℕ) : ℝ) := by
      rcases hmin with h | h
      · exact hTP.trans (mul_le_mul_of_nonneg_left (by exact_mod_cast h) hpos.le)
      · exact hTNc.trans (mul_le_mul_of_nonneg_left (by exact_mod_cast h) hpos.le)
    have hE : 0 ≤ Real.exp r + Real.exp (-r) - 2 := by
      have := Real.one_le_cosh r
      rw [Real.cosh_eq] at this
      linarith
    have hTE := mul_le_mul_of_nonneg_right hT hE
    have hPNc : (P.card : ℝ) + N.card = s.card := by exact_mod_cast hcardPN
    have key : r * ∑ i ∈ s, Real.exp (u i) ≤
        r * (((s.card % 2 : ℕ) : ℝ) + 2 * ((s.card / 2 : ℕ) : ℝ) * Real.cosh r) := by
      rw [← hsplitE, Real.cosh_eq]
      nlinarith
    exact le_of_mul_le_mul_left key hpos

/-- **Exact-mean bound (scalar).**  If `m = |s|` scores `k_i` have exact mean `c`
(`∑ k_i = m c`) and `|k_i - c| ≤ ρ`, then for every `a`,
`∑ exp (a k_i) ≤ exp (a c) · ((m mod 2) + 2 ⌊m/2⌋ cosh (a ρ))`. -/
theorem sum_exp_le_exact_mean {ι : Type*} (s : Finset ι) (k : ι → ℝ) {c ρ : ℝ} (a : ℝ)
    (hρ : 0 ≤ ρ) (hmean : ∑ i ∈ s, k i = s.card * c) (hdev : ∀ i ∈ s, |k i - c| ≤ ρ) :
    ∑ i ∈ s, Real.exp (a * k i) ≤
      Real.exp (a * c) * (((s.card % 2 : ℕ) : ℝ) + 2 * ((s.card / 2 : ℕ) : ℝ) *
        Real.cosh (a * ρ)) := by
  have hsum : ∑ i ∈ s, a * (k i - c) = 0 := by
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, hmean, Finset.sum_const, nsmul_eq_mul]; ring
  have hu : ∀ i ∈ s, |a * (k i - c)| ≤ |a| * ρ := fun i hi => by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hdev i hi) (abs_nonneg a)
  have h := sum_exp_le_of_sum_eq_zero s (fun i => a * (k i - c)) (mul_nonneg (abs_nonneg a) hρ)
    hsum hu
  have hcosh : Real.cosh (|a| * ρ) = Real.cosh (a * ρ) := by
    rw [← Real.cosh_abs (a * ρ), abs_mul, abs_of_nonneg hρ]
  rw [hcosh] at h
  have hexp : ∑ i ∈ s, Real.exp (a * k i) = Real.exp (a * c) * ∑ i ∈ s, Real.exp (a * (k i - c)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Real.exp_add]; congr 1; ring
  rw [hexp]
  exact mul_le_mul_of_nonneg_left h (Real.exp_pos _).le

/-- Even block size `m = 2n`: `∑ exp (a k_i) ≤ m · exp (a c) · cosh (a ρ)`. -/
theorem sum_exp_le_exact_mean_even {ι : Type*} (s : Finset ι) (k : ι → ℝ) {c ρ : ℝ} (a : ℝ)
    {n : ℕ} (hn : s.card = 2 * n)
    (hρ : 0 ≤ ρ) (hmean : ∑ i ∈ s, k i = s.card * c) (hdev : ∀ i ∈ s, |k i - c| ≤ ρ) :
    ∑ i ∈ s, Real.exp (a * k i) ≤ (s.card : ℝ) * Real.exp (a * c) * Real.cosh (a * ρ) := by
  have h := sum_exp_le_exact_mean s k a hρ hmean hdev
  have h1 : s.card % 2 = 0 := by omega
  have h2 : s.card / 2 = n := by omega
  rw [h1, h2] at h
  rw [hn]
  push_cast at h ⊢
  linarith

/-- Odd block size `m = 2n + 1`: `∑ exp (a k_i) ≤ exp (a c) · ((m - 1) cosh (a ρ) + 1)`. -/
theorem sum_exp_le_exact_mean_odd {ι : Type*} (s : Finset ι) (k : ι → ℝ) {c ρ : ℝ} (a : ℝ)
    {n : ℕ} (hn : s.card = 2 * n + 1)
    (hρ : 0 ≤ ρ) (hmean : ∑ i ∈ s, k i = s.card * c) (hdev : ∀ i ∈ s, |k i - c| ≤ ρ) :
    ∑ i ∈ s, Real.exp (a * k i) ≤
      Real.exp (a * c) * (((s.card : ℝ) - 1) * Real.cosh (a * ρ) + 1) := by
  have h := sum_exp_le_exact_mean s k a hρ hmean hdev
  have h1 : s.card % 2 = 1 := by omega
  have h2 : s.card / 2 = n := by omega
  rw [h1, h2] at h
  rw [hn]
  push_cast at h ⊢
  linarith

/-- **Hoeffding-type corollary (every `m`).**  `∑ exp (a k_i) ≤ m · exp (a c) · cosh (a ρ)`;
for odd `m` this is weaker than `sum_exp_le_exact_mean_odd`. -/
theorem sum_exp_le_card_mul_cosh {ι : Type*} (s : Finset ι) (k : ι → ℝ) {c ρ : ℝ} (a : ℝ)
    (hρ : 0 ≤ ρ) (hmean : ∑ i ∈ s, k i = s.card * c) (hdev : ∀ i ∈ s, |k i - c| ≤ ρ) :
    ∑ i ∈ s, Real.exp (a * k i) ≤ (s.card : ℝ) * Real.exp (a * c) * Real.cosh (a * ρ) := by
  have h := sum_exp_le_exact_mean s k a hρ hmean hdev
  have hcard : ((s.card % 2 : ℕ) : ℝ) + 2 * ((s.card / 2 : ℕ) : ℝ) = (s.card : ℝ) := by
    exact_mod_cast Nat.mod_add_div s.card 2
  have hc := Real.one_le_cosh (a * ρ)
  have hm : (0 : ℝ) ≤ ((s.card % 2 : ℕ) : ℝ) := Nat.cast_nonneg _
  have he := (Real.exp_pos (a * c)).le
  have : ((s.card % 2 : ℕ) : ℝ) ≤ ((s.card % 2 : ℕ) : ℝ) * Real.cosh (a * ρ) := by nlinarith
  calc ∑ i ∈ s, Real.exp (a * k i)
      ≤ Real.exp (a * c) * (((s.card % 2 : ℕ) : ℝ) + 2 * ((s.card / 2 : ℕ) : ℝ) *
        Real.cosh (a * ρ)) := h
    _ ≤ Real.exp (a * c) * (((s.card % 2 : ℕ) : ℝ) * Real.cosh (a * ρ) +
        2 * ((s.card / 2 : ℕ) : ℝ) * Real.cosh (a * ρ)) := by
          apply mul_le_mul_of_nonneg_left _ he; linarith
    _ = (s.card : ℝ) * Real.exp (a * c) * Real.cosh (a * ρ) := by rw [← hcard]; ring

/-- The `±ρ` pair configuration on `n` pairs. -/
def pairScores (c ρ : ℝ) (n : ℕ) : Fin n × Bool → ℝ := fun p => if p.2 then c + ρ else c - ρ

/-- **Attainment, even `m = 2n`.**  The `n` pairs `c ± ρ` have exact mean `c`, deviation
exactly `ρ`, and `∑ exp (a k_i) = 2n · exp (a c) · cosh (a ρ)`: the bound of
`sum_exp_le_exact_mean_even` is an equality. -/
theorem exact_mean_attained_even (c ρ a : ℝ) (hρ : 0 ≤ ρ) (n : ℕ) :
    Fintype.card (Fin n × Bool) = 2 * n ∧
    ∑ p, pairScores c ρ n p = (2 * n : ℝ) * c ∧
    (∀ p, |pairScores c ρ n p - c| = ρ) ∧
    ∑ p, Real.exp (a * pairScores c ρ n p) = (2 * n : ℝ) * Real.exp (a * c) * Real.cosh (a * ρ) := by
  refine ⟨by simp [mul_comm], ?_, ?_, ?_⟩
  · rw [Fintype.sum_prod_type]
    simp only [Fintype.sum_bool, pairScores, if_true, Bool.false_eq_true, if_false]
    simp; ring
  · intro p
    unfold pairScores
    split_ifs
    · simp [abs_of_nonneg hρ]
    · simp [abs_of_nonneg hρ]
  · rw [Fintype.sum_prod_type]
    simp only [Fintype.sum_bool, pairScores, if_true, Bool.false_eq_true, if_false]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have e1 : Real.exp (a * (c + ρ)) = Real.exp (a * c) * Real.exp (a * ρ) := by
      rw [mul_add, Real.exp_add]
    have e2 : Real.exp (a * (c - ρ)) = Real.exp (a * c) * Real.exp (-(a * ρ)) := by
      rw [mul_sub, sub_eq_add_neg, Real.exp_add]
    rw [e1, e2, Real.cosh_eq]
    ring

/-- The odd configuration: `n` pairs `c ± ρ` plus one score at `c`. -/
def pairScoresOdd (c ρ : ℝ) (n : ℕ) : Option (Fin n × Bool) → ℝ
  | none => c
  | some p => pairScores c ρ n p

/-- **Attainment, odd `m = 2n + 1`.**  `n` pairs `c ± ρ` and one score at `c` have exact mean
`c`, deviation `≤ ρ`, and `∑ exp (a k_i) = exp (a c) · (2n cosh (a ρ) + 1)`: the odd bound is
an equality. -/
theorem exact_mean_attained_odd (c ρ a : ℝ) (hρ : 0 ≤ ρ) (n : ℕ) :
    Fintype.card (Option (Fin n × Bool)) = 2 * n + 1 ∧
    ∑ p, pairScoresOdd c ρ n p = (2 * n + 1 : ℝ) * c ∧
    (∀ p, |pairScoresOdd c ρ n p - c| ≤ ρ) ∧
    ∑ p, Real.exp (a * pairScoresOdd c ρ n p) =
      Real.exp (a * c) * ((2 * n : ℝ) * Real.cosh (a * ρ) + 1) := by
  obtain ⟨hc, hs, hd, he⟩ := exact_mean_attained_even c ρ a hρ n
  refine ⟨by simp [hc], ?_, ?_, ?_⟩
  · rw [Fintype.sum_option]; simp only [pairScoresOdd]; rw [hs]; ring
  · intro p
    cases p with
    | none => simp [pairScoresOdd, hρ]
    | some p => simp only [pairScoresOdd]; exact (hd p).le
  · rw [Fintype.sum_option]; simp only [pairScoresOdd]; rw [he]; ring

/-- **Exact-mean bound (vectors).**  For keys `K_i` (`i ∈ s`, `m = |s|`) with exact mean `c`
(`∑ K_i = m • c`) and `‖K_i - c‖ ≤ ρ`, and any query `q` and temperature `τ`,
`∑ exp (⟨q, K_i⟩ / τ) ≤ exp (⟨q, c⟩ / τ) · ((m mod 2) + 2 ⌊m/2⌋ cosh (‖q‖ ρ / τ))`.
(Cauchy–Schwarz: `|⟨q, K_i - c⟩| ≤ ‖q‖ ρ`, then `sum_exp_le_exact_mean`.) -/
theorem sum_exp_inner_le_exact_mean {d : ℕ} {ι : Type*} (s : Finset ι) (K : ι → Vec d)
    (q c : Vec d) {ρ : ℝ} (τ : ℝ) (hρ : 0 ≤ ρ) (hmean : ∑ i ∈ s, K i = (s.card : ℝ) • c)
    (hdev : ∀ i ∈ s, ‖K i - c‖ ≤ ρ) :
    ∑ i ∈ s, Real.exp (inner ℝ q (K i) / τ) ≤
      Real.exp (inner ℝ q c / τ) * (((s.card % 2 : ℕ) : ℝ) + 2 * ((s.card / 2 : ℕ) : ℝ) *
        Real.cosh (‖q‖ * ρ / τ)) := by
  have hmean' : ∑ i ∈ s, inner ℝ q (K i) = s.card * inner ℝ q c := by
    rw [← inner_sum, hmean, inner_smul_right]
  have hdev' : ∀ i ∈ s, |inner ℝ q (K i) - inner ℝ q c| ≤ ‖q‖ * ρ := fun i hi => by
    rw [← inner_sub_right]
    exact (abs_real_inner_le_norm _ _).trans
      (mul_le_mul_of_nonneg_left (hdev i hi) (norm_nonneg _))
  have h := sum_exp_le_exact_mean s (fun i => inner ℝ q (K i)) τ⁻¹
    (mul_nonneg (norm_nonneg q) hρ) hmean' hdev'
  simp only [← div_eq_inv_mul] at h
  convert h using 4

/-- **Attainment, vectors, even `m = 2n`.**  For `q ≠ 0`, the keys `c ± (ρ/‖q‖) q`
(`n` of each) have exact mean `c`, lie at distance exactly `ρ` from `c`, and attain the
bound of `sum_exp_inner_le_exact_mean`:
`∑ exp (⟨q, K_i⟩ / τ) = 2n · exp (⟨q, c⟩ / τ) · cosh (‖q‖ ρ / τ)`. -/
theorem exact_mean_vector_attained_even {d : ℕ} {q : Vec d} (hq : q ≠ 0) (c : Vec d)
    {ρ : ℝ} (hρ : 0 ≤ ρ) (τ : ℝ) (n : ℕ) :
    let K : Fin n × Bool → Vec d := fun p =>
      if p.2 then c + (ρ / ‖q‖) • q else c - (ρ / ‖q‖) • q
    ∑ p, K p = ((2 * n : ℕ) : ℝ) • c ∧
    (∀ p, ‖K p - c‖ = ρ) ∧
    ∑ p, Real.exp (inner ℝ q (K p) / τ) =
      (2 * n : ℝ) * Real.exp (inner ℝ q c / τ) * Real.cosh (‖q‖ * ρ / τ) := by
  intro K
  have hqn : 0 < ‖q‖ := norm_pos_iff.2 hq
  have hv : ‖(ρ / ‖q‖) • q‖ = ρ := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hρ hqn.le),
      div_mul_cancel₀ _ hqn.ne']
  have hin : inner ℝ q ((ρ / ‖q‖) • q) = ‖q‖ * ρ := by
    rw [inner_smul_right, real_inner_self_eq_norm_sq]; field_simp
  have hscore : ∀ p, inner ℝ q (K p) = pairScores (inner ℝ q c) (‖q‖ * ρ) n p := by
    intro p
    simp only [K, pairScores]
    split_ifs
    · rw [inner_add_right, hin]
    · rw [inner_sub_right, hin]
  refine ⟨?_, ?_, ?_⟩
  · rw [Fintype.sum_prod_type]
    simp only [K, Fintype.sum_bool, if_true, Bool.false_eq_true, if_false]
    have : ∀ x : Fin n, c + (ρ / ‖q‖) • q + (c - (ρ / ‖q‖) • q) = (2 : ℝ) • c := by
      intro x; rw [two_smul]; abel
    rw [Finset.sum_congr rfl (fun x _ => this x), Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
    push_cast; ring_nf
  · intro p
    simp only [K]
    split_ifs
    · rw [add_sub_cancel_left, hv]
    · rw [sub_sub_cancel_left, norm_neg, hv]
  · have h := (exact_mean_attained_even (inner ℝ q c) (‖q‖ * ρ) τ⁻¹
      (mul_nonneg (norm_nonneg q) hρ) n).2.2.2
    simp only [hscore]
    simp only [div_eq_inv_mul]
    rw [h]

end TauGap.PriceWindow
