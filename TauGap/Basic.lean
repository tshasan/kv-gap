import Mathlib

/-!
# TauGap.Basic

Softmax attention distributions over a finite key set and total-variation distance.
-/

namespace TauGap

open Finset
open scoped BigOperators

variable {ι : Type*} [Fintype ι]

/-- Softmax weights associated with positive scores `w`. -/
noncomputable def softmaxDist (w : ι → ℝ) (i : ι) : ℝ :=
  w i / ∑ j, w j

/-- Total-variation distance between two finite real-valued functions. -/
noncomputable def tvDist (p q : ι → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i, |p i - q i|

theorem tvDist_nonneg (p q : ι → ℝ) : 0 ≤ tvDist p q := by
  unfold tvDist
  positivity

section Nonempty

variable [Nonempty ι] [DecidableEq ι]

omit [DecidableEq ι] in
theorem softmaxDist_sum {w : ι → ℝ} (hw : ∀ i, 0 < w i) :
    ∑ i, softmaxDist w i = 1 := by
  have hsum : 0 < ∑ i, w i := Finset.sum_pos (fun i _ => hw i) Finset.univ_nonempty
  unfold softmaxDist
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt hsum)

omit [DecidableEq ι] in
theorem softmaxDist_pos {w : ι → ℝ} (hw : ∀ i, 0 < w i) (i : ι) :
    0 < softmaxDist w i := by
  have hsum : 0 < ∑ j, w j := Finset.sum_pos (fun j _ => hw j) Finset.univ_nonempty
  unfold softmaxDist
  exact div_pos (hw i) hsum

omit [DecidableEq ι] in
theorem softmaxDist_nonneg {w : ι → ℝ} (hw : ∀ i, 0 < w i) (i : ι) :
    0 ≤ softmaxDist w i :=
  le_of_lt (softmaxDist_pos hw i)

omit [Nonempty ι] in
/-- For a finite real function of total sum zero, half the `ℓ¹` norm is the sum of its
nonnegative part. -/
private theorem half_sum_abs_eq_sum_nonneg (f : ι → ℝ) (hf : ∑ i, f i = 0) :
    (1 / 2 : ℝ) * ∑ i, |f i| = ∑ i ∈ (univ.filter (fun i => 0 ≤ f i)), f i := by
  let s := univ.filter (fun i => 0 ≤ f i)
  let t := univ.filter (fun i => ¬ 0 ≤ f i)
  have hst : s ∪ t = univ := by
    ext i
    simp [s, t, le_or_gt]
  have hdisj : Disjoint s t := by
    rw [Finset.disjoint_left]
    intro i hi hj
    simp [s] at hi
    simp [t] at hj
    linarith
  have hsplit : ∑ i ∈ s, f i + ∑ i ∈ t, f i = 0 := by
    rw [← Finset.sum_union hdisj, hst, hf]
  have hneg : ∑ i ∈ t, -f i = ∑ i ∈ s, f i := by
    rw [Finset.sum_neg_distrib]
    linarith
  have habs : ∑ i, |f i| = ∑ i ∈ s, f i + ∑ i ∈ t, -f i := by
    rw [← hst, Finset.sum_union hdisj]
    congr 1
    · refine Finset.sum_congr rfl ?_
      intro i hi
      have h : 0 ≤ f i := by simpa [s] using hi
      rw [abs_of_nonneg h]
    · refine Finset.sum_congr rfl ?_
      intro i hi
      have h : ¬ 0 ≤ f i := by simpa [t] using hi
      rw [abs_of_neg (lt_of_not_ge h)]
  rw [habs, hneg]
  ring

omit [Nonempty ι] in
theorem tvDist_eq_pos_part {p q : ι → ℝ} (hp : ∑ i, p i = 1)
    (hq : ∑ i, q i = 1) :
    tvDist p q = ∑ i ∈ (univ.filter (fun i => q i ≤ p i)), (p i - q i) := by
  have hf : ∑ i, (p i - q i) = 0 := by
    rw [Finset.sum_sub_distrib, hp, hq]
    ring
  have h := half_sum_abs_eq_sum_nonneg (fun i => p i - q i) hf
  unfold tvDist
  simpa [sub_nonneg] using h

end Nonempty

end TauGap
