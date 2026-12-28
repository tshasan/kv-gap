import TauGap.MergingBound
import TauGap.EvictionTrap

/-!
# TauGap.Birkhoff

The Hilbert-oscillation bound for softmax: for logits `x y` and temperature `τ > 0`,

  `TV(softmax(x/τ), softmax(y/τ)) ≤ tanh(osc(x - y) / (4τ))`,

where `osc f = max_i f i - min_i f i` and `TV = (1/2) Σ |p i - q i|`.

`osc(x - y)` is the Hilbert projective distance between the weight vectors `exp(x/τ)` and
`exp(y/τ)` (times `τ`), and `tanh(d/4)` is the Birkhoff contraction coefficient for
Hilbert distance `d`; this is a form of the classical contraction estimates of
G. Birkhoff (1957) and P. J. Bushell (1973) for positive maps in the Hilbert metric.
Here it is derived from the `tanh (δ / 2)` lemma `softmax_tvDist_le_tanh` by
shift-invariance of softmax: centering the log-ratio interval `[lo, hi]` turns it into a
symmetric interval `[-δ, δ]` with `δ = (hi - lo)/2`.

Corollaries restate existing taugap results through this lemma:
* a uniform logit perturbation `|x i - y i| ≤ δ` gives `tanh (δ / (2τ))`, and the
  log-biased merging bound `kv_log_biased_merging_tv_bound` (`tanh (R ρ / 2)`) follows;
* the zero-radius unbiased merging gap has log-ratio oscillation `log m`, giving
  `tanh (log m / 4) = (√m - 1)/(√m + 1)`, attained by `naive_merging_zero_radius_gap_sqrt`.
Sharpness: for every `a ≥ 0` and `τ > 0` a two-point instance with `osc = a` attains
equality.
-/

namespace TauGap

open Finset
open scoped BigOperators

private lemma tanh_half_eq' (x : ℝ) :
    Real.tanh (x / 2) = (Real.exp x - 1) / (Real.exp x + 1) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have h : Real.exp x = Real.exp (x / 2) * Real.exp (x / 2) := by
    rw [← Real.exp_add]
    ring_nf
  rw [h]
  have hneg : Real.exp (-(x / 2)) = (Real.exp (x / 2))⁻¹ := Real.exp_neg (x / 2)
  rw [hneg]
  have hpos : Real.exp (x / 2) ≠ 0 := (Real.exp_pos (x / 2)).ne'
  field_simp [hpos]

section General

variable {ι : Type*} [Fintype ι]

/-- Softmax of logits `x` at temperature `τ`. -/
noncomputable def softmaxT (τ : ℝ) (x : ι → ℝ) : ι → ℝ :=
  softmaxDist (fun i => Real.exp (x i / τ))

/-- Oscillation `max_i f i - min_i f i` of a function on a finite nonempty type. -/
noncomputable def osc [Nonempty ι] (f : ι → ℝ) : ℝ :=
  univ.sup' univ_nonempty f - univ.inf' univ_nonempty f

/-- Softmax weights are invariant under scaling all weights by a positive constant. -/
theorem softmaxDist_const_mul (w : ι → ℝ) {c : ℝ} (hc : 0 < c) :
    softmaxDist (fun i => c * w i) = softmaxDist w := by
  funext i
  unfold softmaxDist
  rw [← Finset.mul_sum, mul_div_mul_left _ _ hc.ne']

variable [Nonempty ι]

/-- **Birkhoff–Hilbert bound, weight form.** If positive weights satisfy
`exp lo * wHat i ≤ w i ≤ exp hi * wHat i` for all `i` (so the log-ratios lie in an
interval of length `hi - lo`), then `TV(softmax w, softmax wHat) ≤ tanh ((hi - lo)/4)`. -/
theorem softmax_tvDist_le_tanh_of_ratio {w wHat : ι → ℝ} (hw : ∀ i, 0 < w i)
    (hwHat : ∀ i, 0 < wHat i) {lo hi : ℝ} (hlh : lo ≤ hi)
    (hlo : ∀ i, Real.exp lo * wHat i ≤ w i)
    (hhi : ∀ i, w i ≤ Real.exp hi * wHat i) :
    tvDist (softmaxDist w) (softmaxDist wHat) ≤ Real.tanh ((hi - lo) / 4) := by
  obtain ⟨c, hc_def⟩ : ∃ c : ℝ, c = (lo + hi) / 2 := ⟨_, rfl⟩
  obtain ⟨δ, hδ_def⟩ : ∃ δ : ℝ, δ = (hi - lo) / 2 := ⟨_, rfl⟩
  have hδ : 0 ≤ δ := by rw [hδ_def]; linarith
  have hc : 0 < Real.exp c := Real.exp_pos c
  have hscale : softmaxDist (fun i => Real.exp c * wHat i) = softmaxDist wHat :=
    softmaxDist_const_mul wHat hc
  have h1 : Real.exp (-δ) * Real.exp c = Real.exp lo := by
    rw [← Real.exp_add]; congr 1; rw [hc_def, hδ_def]; ring
  have h2 : Real.exp δ * Real.exp c = Real.exp hi := by
    rw [← Real.exp_add]; congr 1; rw [hc_def, hδ_def]; ring
  have key := softmax_tvDist_le_tanh (w := w) (wHat := fun i => Real.exp c * wHat i) hw
    (fun i => mul_pos hc (hwHat i)) hδ
    (fun i => by
      have := hlo i
      calc Real.exp (-δ) * (Real.exp c * wHat i)
          = (Real.exp (-δ) * Real.exp c) * wHat i := by ring
        _ = Real.exp lo * wHat i := by rw [h1]
        _ ≤ w i := this)
    (fun i => by
      have := hhi i
      calc w i ≤ Real.exp hi * wHat i := this
        _ = (Real.exp δ * Real.exp c) * wHat i := by rw [h2]
        _ = Real.exp δ * (Real.exp c * wHat i) := by ring)
  rw [hscale] at key
  have : δ / 2 = (hi - lo) / 4 := by rw [hδ_def]; ring
  rwa [this] at key

/-- **Birkhoff–Hilbert bound, interval form for logits.** If every logit difference
`x i - y i` lies in `[lo, hi]` and `τ > 0`, then
`TV(softmax(x/τ), softmax(y/τ)) ≤ tanh ((hi - lo) / (4τ))`. -/
theorem softmaxT_tvDist_le_tanh_of_interval {x y : ι → ℝ} {τ : ℝ} (hτ : 0 < τ)
    {lo hi : ℝ} (hlo : ∀ i, lo ≤ x i - y i) (hhi : ∀ i, x i - y i ≤ hi) :
    tvDist (softmaxT τ x) (softmaxT τ y) ≤ Real.tanh ((hi - lo) / (4 * τ)) := by
  obtain ⟨i0⟩ := (inferInstance : Nonempty ι)
  have hlh : lo ≤ hi := le_trans (hlo i0) (hhi i0)
  have hratio : ∀ i, Real.exp (x i / τ) =
      Real.exp ((x i - y i) / τ) * Real.exp (y i / τ) := by
    intro i
    rw [← Real.exp_add]; congr 1; ring
  have h := softmax_tvDist_le_tanh_of_ratio (w := fun i => Real.exp (x i / τ))
    (wHat := fun i => Real.exp (y i / τ)) (fun i => Real.exp_pos _)
    (fun i => Real.exp_pos _) (lo := lo / τ) (hi := hi / τ)
    (div_le_div_of_nonneg_right hlh hτ.le)
    (fun i => by
      dsimp only
      rw [hratio i]
      exact mul_le_mul_of_nonneg_right
        (Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (hlo i) hτ.le))
        (Real.exp_pos _).le)
    (fun i => by
      dsimp only
      rw [hratio i]
      exact mul_le_mul_of_nonneg_right
        (Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (hhi i) hτ.le))
        (Real.exp_pos _).le)
  have he : (hi / τ - lo / τ) / 4 = (hi - lo) / (4 * τ) := by ring
  rw [he] at h
  exact h

/-- **Birkhoff–Hilbert oscillation bound for softmax** (Birkhoff 1957; Bushell 1973).
For logits `x y` on a finite nonempty index type and temperature `τ > 0`,
`TV(softmax(x/τ), softmax(y/τ)) ≤ tanh (osc (x - y) / (4τ))`. -/
theorem softmaxT_tvDist_le_tanh_osc (x y : ι → ℝ) {τ : ℝ} (hτ : 0 < τ) :
    tvDist (softmaxT τ x) (softmaxT τ y) ≤
      Real.tanh (osc (fun i => x i - y i) / (4 * τ)) :=
  softmaxT_tvDist_le_tanh_of_interval hτ
    (fun i => Finset.inf'_le (fun i => x i - y i) (Finset.mem_univ i))
    (fun i => Finset.le_sup' (fun i => x i - y i) (Finset.mem_univ i))

/-- Oscillation bound with a slack: if `osc (x - y) ≤ L` then
`TV(softmax(x/τ), softmax(y/τ)) ≤ tanh (L / (4τ))`. -/
theorem softmaxT_tvDist_le_tanh_of_osc_le {x y : ι → ℝ} {τ L : ℝ} (hτ : 0 < τ)
    (hL : osc (fun i => x i - y i) ≤ L) :
    tvDist (softmaxT τ x) (softmaxT τ y) ≤ Real.tanh (L / (4 * τ)) := by
  have hL' : univ.sup' univ_nonempty (fun i => x i - y i) -
      univ.inf' univ_nonempty (fun i => x i - y i) ≤ L := hL
  have h := softmaxT_tvDist_le_tanh_of_interval (x := x) (y := y) hτ
    (lo := univ.inf' univ_nonempty (fun i => x i - y i))
    (hi := univ.inf' univ_nonempty (fun i => x i - y i) + L)
    (fun i => Finset.inf'_le (fun i => x i - y i) (Finset.mem_univ i))
    (fun i => by
      have h1 : x i - y i ≤ univ.sup' univ_nonempty (fun i => x i - y i) :=
        Finset.le_sup' (fun i => x i - y i) (Finset.mem_univ i)
      linarith)
  rwa [add_sub_cancel_left] at h

/-- **Corollary (uniform perturbation).** If every logit moves by at most `δ`, i.e.
`|x i - y i| ≤ δ`, then `TV(softmax(x/τ), softmax(y/τ)) ≤ tanh (δ / (2τ))`. At `τ = 1`,
`δ = R ρ` this is the `tanh (R ρ / 2)` form of taugap's merging bound. -/
theorem softmaxT_tvDist_le_tanh_of_abs_le {x y : ι → ℝ} {τ δ : ℝ} (hτ : 0 < τ)
    (hδ : ∀ i, |x i - y i| ≤ δ) :
    tvDist (softmaxT τ x) (softmaxT τ y) ≤ Real.tanh (δ / (2 * τ)) := by
  have h := softmaxT_tvDist_le_tanh_of_interval (x := x) (y := y) hτ (lo := -δ) (hi := δ)
    (fun i => (abs_le.mp (hδ i)).1) (fun i => (abs_le.mp (hδ i)).2)
  have he : (δ - -δ) / (4 * τ) = δ / (2 * τ) := by ring
  rwa [he] at h

/-- `tanh (log m / 4) = (√m - 1)/(√m + 1)` for `m > 0`. -/
theorem tanh_log_div_four (m : ℝ) (hm : 0 < m) :
    Real.tanh (Real.log m / 4) = (Real.sqrt m - 1) / (Real.sqrt m + 1) := by
  have hsq : Real.exp (Real.log m / 2) ^ 2 = m := by
    rw [sq, ← Real.exp_add,
      show Real.log m / 2 + Real.log m / 2 = Real.log m by ring, Real.exp_log hm]
  have hs : Real.sqrt m = Real.exp (Real.log m / 2) := by
    rw [← Real.sqrt_sq (Real.exp_pos (Real.log m / 2)).le, hsq]
  rw [show Real.log m / 4 = Real.log m / 2 / 2 by ring, tanh_half_eq', hs]

/-- **Corollary (zero-radius worst case, weight form).** If positive weights satisfy
`wHat i ≤ w i ≤ m * wHat i` for a real `m ≥ 1` (log-ratio oscillation at most `log m`,
as when an unbiased merge drops a multiplicity of at most `m`), then
`TV(softmax w, softmax wHat) ≤ tanh (log m / 4) = (√m - 1)/(√m + 1)`. -/
theorem softmax_tvDist_le_sqrt_of_ratio {w wHat : ι → ℝ} (hw : ∀ i, 0 < w i)
    (hwHat : ∀ i, 0 < wHat i) {m : ℝ} (hm : 1 ≤ m)
    (hlo : ∀ i, wHat i ≤ w i) (hhi : ∀ i, w i ≤ m * wHat i) :
    tvDist (softmaxDist w) (softmaxDist wHat) ≤ (Real.sqrt m - 1) / (Real.sqrt m + 1) := by
  have hm0 : 0 < m := lt_of_lt_of_le one_pos hm
  have h := softmax_tvDist_le_tanh_of_ratio hw hwHat (lo := 0) (hi := Real.log m)
    (Real.log_nonneg hm) (fun i => by simpa using hlo i)
    (fun i => by rw [Real.exp_log hm0]; exact hhi i)
  rw [sub_zero, tanh_log_div_four m hm0] at h
  exact h

/-- **Corollary (zero-radius worst case, logit form).** If `osc (x - y) ≤ log m` with
`m ≥ 1`, then `TV(softmax x, softmax y) ≤ tanh (log m / 4) = (√m - 1)/(√m + 1)` (at
temperature `1`). -/
theorem softmaxT_tvDist_le_sqrt_of_osc_le {x y : ι → ℝ} {m : ℝ} (hm : 1 ≤ m)
    (hL : osc (fun i => x i - y i) ≤ Real.log m) :
    tvDist (softmaxT 1 x) (softmaxT 1 y) ≤ (Real.sqrt m - 1) / (Real.sqrt m + 1) := by
  have h := softmaxT_tvDist_le_tanh_of_osc_le (τ := 1) one_pos hL
  rwa [mul_one, tanh_log_div_four m (lt_of_lt_of_le one_pos hm)] at h

end General

/-! ### Connections to existing taugap theorems -/

section Merging

variable {T B d : ℕ} [NeZero B]

/-- `kv_log_biased_merging_tv_bound` rederived through the Birkhoff–Hilbert lemma:
the per-cluster log-ratios `log (wFull / wMerged)` lie in `[-Rρ, Rρ]`, an interval of
length `2Rρ`, so `TV ≤ tanh (2Rρ / 4) = tanh (Rρ / 2)`. Same hypotheses as the original:
`R, ρ ≥ 0`, every key within `ρ` of its representative, `assign` surjective, `‖q‖ ≤ R`. -/
theorem kv_log_biased_merging_tv_bound_via_birkhoff
    {k : Fin T → EuclideanSpace ℝ (Fin d)}
    {assign : Fin T → Fin B} {kBar : Fin B → EuclideanSpace ℝ (Fin d)}
    {R ρ : ℝ} (hR : 0 ≤ R) (hρ : 0 ≤ ρ)
    (hkey : ∀ i, ‖k i - kBar (assign i)‖ ≤ ρ)
    (hsurj : Function.Surjective assign) :
    ∀ q : EuclideanSpace ℝ (Fin d), ‖q‖ ≤ R →
      tvDist (softmaxDist (wFull k assign q)) (softmaxDist (wMerged kBar assign q)) ≤
        Real.tanh (R * ρ / 2) := by
  intro q hq
  have hδ : 0 ≤ R * ρ := mul_nonneg hR hρ
  have h := softmax_tvDist_le_tanh_of_ratio
    (w := wFull k assign q) (wHat := wMerged kBar assign q)
    (fun c => wFull_pos hsurj q c) (fun c => wMerged_pos q c)
    (lo := -(R * ρ)) (hi := R * ρ) (by linarith)
    (fun c => exp_neg_mul_wMerged_le_wFull hR hρ hq hkey hsurj c)
    (fun c => wFull_le_exp_mul_wMerged hR hρ hq hkey hsurj c)
  have he : (R * ρ - -(R * ρ)) / 4 = R * ρ / 2 := by ring
  rwa [he] at h

end Merging

/-- The zero-radius unbiased-merging instance of `naive_merging_zero_radius_gap_sqrt`
(weights `(m, √m)` versus `(1, √m)`, log-ratio oscillation `log m`) satisfies the
Birkhoff–Hilbert bound `tanh (log m / 4)` with equality. -/
theorem naive_merging_birkhoff_tight (m : ℕ) (hm : 1 ≤ m) :
    tvDist (softmaxDist (![(m : ℝ), Real.sqrt m] : Fin 2 → ℝ))
      (softmaxDist (![(1 : ℝ), Real.sqrt m] : Fin 2 → ℝ)) =
      Real.tanh (Real.log m / 4) := by
  have hm0 : (0 : ℝ) < m := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
  rw [naive_merging_zero_radius_gap_sqrt m hm, tanh_log_div_four _ hm0]

/-- **Sharpness.** For every `a ≥ 0` and `τ > 0` there are two-point logits with
`osc (x - y) = a` and `TV(softmax(x/τ), softmax(y/τ)) = tanh (a / (4τ))`. The witness is
`x = (0, a/2)`, `y = (a/2, 0)`. -/
theorem softmaxT_tvDist_tanh_osc_sharp (a : ℝ) (ha : 0 ≤ a) {τ : ℝ} (hτ : 0 < τ) :
    ∃ x y : Fin 2 → ℝ, osc (fun i => x i - y i) = a ∧
      tvDist (softmaxT τ x) (softmaxT τ y) = Real.tanh (a / (4 * τ)) := by
  refine ⟨![0, a / 2], ![a / 2, 0], ?_, ?_⟩
  · unfold osc
    have hsup : univ.sup' univ_nonempty
        (fun i => (![0, a / 2] : Fin 2 → ℝ) i - (![a / 2, 0] : Fin 2 → ℝ) i) = a / 2 := by
      apply le_antisymm
      · apply Finset.sup'_le
        intro i _
        fin_cases i <;> simp <;> linarith
      · have := Finset.le_sup' (s := univ)
          (f := fun i => (![0, a / 2] : Fin 2 → ℝ) i - (![a / 2, 0] : Fin 2 → ℝ) i)
          (Finset.mem_univ (1 : Fin 2))
        simpa using this
    have hinf : univ.inf' univ_nonempty
        (fun i => (![0, a / 2] : Fin 2 → ℝ) i - (![a / 2, 0] : Fin 2 → ℝ) i) = -(a / 2) := by
      apply le_antisymm
      · have := Finset.inf'_le (s := univ)
          (f := fun i => (![0, a / 2] : Fin 2 → ℝ) i - (![a / 2, 0] : Fin 2 → ℝ) i)
          (Finset.mem_univ (0 : Fin 2))
        simpa using this
      · apply Finset.le_inf'
        intro i _
        fin_cases i <;> simp <;> linarith
    rw [hsup, hinf]
    ring
  · obtain ⟨E, hE_def⟩ : ∃ E : ℝ, E = Real.exp (a / (2 * τ)) := ⟨_, rfl⟩
    have hE : 0 < E := hE_def ▸ Real.exp_pos _
    have hE1 : 1 ≤ E := hE_def ▸ Real.one_le_exp (by positivity)
    have hne : 0 < 1 + E := by linarith
    have hx : (fun i => Real.exp ((![0, a / 2] : Fin 2 → ℝ) i / τ)) = ![1, E] := by
      funext i
      fin_cases i
      · simp
      · simp [hE_def, div_div]
    have hy : (fun i => Real.exp ((![a / 2, 0] : Fin 2 → ℝ) i / τ)) = ![E, 1] := by
      funext i
      fin_cases i
      · simp [hE_def, div_div]
      · simp
    unfold softmaxT
    rw [hx, hy]
    unfold tvDist
    rw [Fin.sum_univ_two]
    simp only [softmaxDist, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_fin_one]
    have hdiff : 1 / (1 + E) - E / (E + 1) = (1 - E) / (1 + E) := by ring
    have hdiff2 : E / (1 + E) - 1 / (E + 1) = (E - 1) / (1 + E) := by ring
    have htanh : Real.tanh (a / (4 * τ)) = (E - 1) / (E + 1) := by
      rw [show a / (4 * τ) = a / (2 * τ) / 2 by ring, tanh_half_eq', hE_def]
    rw [hdiff, hdiff2, htanh, abs_of_nonpos, abs_of_nonneg]
    · field_simp
      ring
    · exact div_nonneg (by linarith) hne.le
    · exact div_nonpos_of_nonpos_of_nonneg (by linarith) hne.le

end TauGap
