import TauGap.Basic

/-!
# TauGap.OrthogonalFloor

Worst-case eviction and covering-radius floors for orthonormal keys.
-/

namespace TauGap

open Finset
open scoped BigOperators

private theorem norm_sub_sqrt_two {B d : ℕ} {k : Fin (B + 1) → EuclideanSpace ℝ (Fin d)}
    (hk : Orthonormal ℝ k) {i j : Fin (B + 1)} (hij : i ≠ j) :
    ‖k i - k j‖ = Real.sqrt 2 := by
  have hinner : inner ℝ (k i) (k j) = 0 := hk.inner_eq_zero hij
  have hsq : ‖k i - k j‖ ^ 2 = 2 := by
    rw [norm_sub_sq_real, hinner, hk.norm_eq_one i, hk.norm_eq_one j]
    ring
  rw [← hsq, Real.sqrt_sq_eq_abs, abs_of_nonneg (norm_nonneg _)]

private theorem half_sqrt_two_eq : (1 / 2 : ℝ) * Real.sqrt 2 = 1 / Real.sqrt 2 := by
  have hpos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  field_simp [hpos.ne']
  nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 2 by norm_num)]

private theorem orthonormal_sum_exp {B d : ℕ}
    {k : Fin (B + 1) → EuclideanSpace ℝ (Fin d)} (hk : Orthonormal ℝ k)
    (iStar : Fin (B + 1)) (R : ℝ) :
    (∑ j, Real.exp (inner ℝ (R • k iStar) (k j))) = Real.exp R + (B : ℝ) := by
  rw [Finset.sum_eq_add_sum_diff_singleton (Finset.mem_univ iStar)]
  have hstar : inner ℝ (R • k iStar) (k iStar) = R := by
    rw [inner_smul_left, inner_self_eq_norm_sq_to_K, hk.norm_eq_one iStar]
    norm_num
  have hrest : (∑ j ∈ (Finset.univ \ {iStar}),
      Real.exp (inner ℝ (R • k iStar) (k j))) = (B : ℝ) := by
    have hconst : ∀ j ∈ (Finset.univ \ {iStar}),
        Real.exp (inner ℝ (R • k iStar) (k j)) = 1 := by
      intro j hj
      have hne : j ≠ iStar := by simpa using hj
      have hinner : inner ℝ (R • k iStar) (k j) = 0 := by
        rw [inner_smul_left, hk.inner_eq_zero (Ne.symm hne)]
        simp
      rw [hinner, Real.exp_zero]
    calc
      (∑ j ∈ (Finset.univ \ {iStar}),
          Real.exp (inner ℝ (R • k iStar) (k j)))
          = ∑ _j ∈ (Finset.univ \ {iStar}), (1 : ℝ) := by
        apply Finset.sum_congr rfl
        exact hconst
      _ = (B : ℝ) := by
        rw [Finset.sum_const, nsmul_eq_mul]
        simp [Finset.card_sdiff]
  rw [hstar, hrest]

theorem orthogonal_eviction_floor (B d : ℕ) (_hd : B + 1 ≤ d)
    (k : Fin (B + 1) → EuclideanSpace ℝ (Fin d)) (hk : Orthonormal ℝ k)
    (S : Finset (Fin (B + 1))) (hScard : S.card ≤ B)
    {R : ℝ} (hR : 0 < R) :
    ∃ (iStar : Fin (B + 1)) (q : EuclideanSpace ℝ (Fin d)),
      iStar ∉ S ∧ ‖q‖ = R ∧
      softmaxDist (fun j => Real.exp (inner ℝ q (k j))) iStar =
        Real.exp R / (Real.exp R + (B : ℝ)) ∧
      ∀ r : Fin (B + 1) → ℝ,
        (∀ j, 0 ≤ r j) →
        (∑ j, r j = 1) →
        (∀ j, j ∉ S → r j = 0) →
        softmaxDist (fun j => Real.exp (inner ℝ q (k j))) iStar ≤
          tvDist (softmaxDist (fun j => Real.exp (inner ℝ q (k j)))) r := by
  have hcard : S.card < (Finset.univ : Finset (Fin (B + 1))).card := by
    simp
    omega
  obtain ⟨iStar, -, hiStar⟩ :=
    Finset.exists_mem_notMem_of_card_lt_card (s := S) (t := Finset.univ) hcard
  let q : EuclideanSpace ℝ (Fin d) := R • k iStar
  let D : ℝ := Real.exp R + (B : ℝ)
  have hsum : (∑ j, Real.exp (inner ℝ q (k j))) = D := by
    simpa [q, D] using orthonormal_sum_exp hk iStar R
  have hstar : softmaxDist (fun j => Real.exp (inner ℝ q (k j))) iStar =
      Real.exp R / D := by
    unfold softmaxDist
    rw [hsum]
    congr 1
    have : inner ℝ q (k iStar) = R := by
      simp [q, inner_smul_left, inner_self_eq_norm_sq_to_K, hk.norm_eq_one iStar]
    simp [this]
  have hp_pos : ∀ j, 0 < softmaxDist (fun j => Real.exp (inner ℝ q (k j))) j :=
    fun j => softmaxDist_pos (fun j => Real.exp_pos _) j
  have hp_sum : (∑ j, softmaxDist (fun j => Real.exp (inner ℝ q (k j))) j) = 1 :=
    softmaxDist_sum (fun j => Real.exp_pos _)
  refine ⟨iStar, q, hiStar, ?_, hstar, ?_⟩
  · simp [q, norm_smul, hk.norm_eq_one iStar, Real.norm_eq_abs, abs_of_pos hR]
  · intro r hr_nonneg hr_sum hr_supp
    rw [tvDist_eq_pos_part hp_sum hr_sum]
    have hterm : (fun i => softmaxDist (fun j => Real.exp (inner ℝ q (k j))) i - r i) iStar ≤
        ∑ i ∈ (univ.filter (fun i =>
          r i ≤ softmaxDist (fun j => Real.exp (inner ℝ q (k j))) i)),
          (fun i => softmaxDist (fun j => Real.exp (inner ℝ q (k j))) i - r i) i := by
      refine Finset.single_le_sum (s := univ.filter (fun i =>
          r i ≤ softmaxDist (fun j => Real.exp (inner ℝ q (k j))) i))
        (f := fun i => softmaxDist (fun j => Real.exp (inner ℝ q (k j))) i - r i)
        (a := iStar) ?_ ?_
      · intro j hj
        exact sub_nonneg.mpr (Finset.mem_filter.mp hj).2
      · apply Finset.mem_filter.mpr
        refine ⟨Finset.mem_univ _, ?_⟩
        rw [hr_supp iStar hiStar]
        exact le_of_lt (hp_pos iStar)
    simpa [hr_supp iStar hiStar] using hterm

theorem orthogonal_covering_radius_floor (B d : ℕ)
    (k : Fin (B + 1) → EuclideanSpace ℝ (Fin d)) (hk : Orthonormal ℝ k)
    (assign : Fin (B + 1) → Fin B) (kBar : Fin B → EuclideanSpace ℝ (Fin d)) :
    ∃ i j, i ≠ j ∧ assign i = assign j ∧
      max ‖k i - kBar (assign i)‖ ‖k j - kBar (assign j)‖ ≥ 1 / Real.sqrt 2 := by
  obtain ⟨i, j, hij, hassign⟩ :=
    Fintype.exists_ne_map_eq_of_card_lt assign (by simp)
  refine ⟨i, j, hij, hassign, ?_⟩
  by_contra hlt
  have hlt' : max ‖k i - kBar (assign i)‖ ‖k j - kBar (assign j)‖ < 1 / Real.sqrt 2 :=
    lt_of_not_ge hlt
  have hi : ‖k i - kBar (assign i)‖ < 1 / Real.sqrt 2 := lt_of_le_of_lt (le_max_left _ _) hlt'
  have hj : ‖k j - kBar (assign j)‖ < 1 / Real.sqrt 2 := lt_of_le_of_lt (le_max_right _ _) hlt'
  have htri : ‖k i - k j‖ ≤ ‖k i - kBar (assign i)‖ + ‖k j - kBar (assign j)‖ := by
    calc
      ‖k i - k j‖ = ‖(k i - kBar (assign i)) + (kBar (assign j) - k j)‖ := by
        rw [← hassign]
        abel
      _ ≤ ‖k i - kBar (assign i)‖ + ‖kBar (assign j) - k j‖ := norm_add_le _ _
      _ = ‖k i - kBar (assign i)‖ + ‖k j - kBar (assign j)‖ := by
        rw [norm_sub_rev (kBar (assign j)) (k j)]
  have hsumlt : ‖k i - kBar (assign i)‖ + ‖k j - kBar (assign j)‖ <
      Real.sqrt 2 := by
    have htwo : (2 : ℝ) * (1 / Real.sqrt 2) = Real.sqrt 2 := by
      have hpos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
      field_simp [hpos.ne']
      nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 2 by norm_num)]
    linarith
  have hdist := norm_sub_sqrt_two hk hij
  linarith

theorem orthogonal_covering_radius_sharp (B d : ℕ)
    (k : Fin (B + 1) → EuclideanSpace ℝ (Fin d)) (hk : Orthonormal ℝ k)
    {i j : Fin (B + 1)} (hij : i ≠ j) :
    let kBar : EuclideanSpace ℝ (Fin d) := (1 / 2 : ℝ) • (k i + k j)
    ‖k i - kBar‖ = 1 / Real.sqrt 2 ∧ ‖k j - kBar‖ = 1 / Real.sqrt 2 := by
  intro kBar
  have hdist := norm_sub_sqrt_two hk hij
  constructor
  · have h : k i - kBar = (1 / 2 : ℝ) • (k i - k j) := by
      unfold kBar
      module
    rw [h, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2),
      hdist, half_sqrt_two_eq]
  · have h : k j - kBar = (1 / 2 : ℝ) • (k j - k i) := by
      unfold kBar
      module
    rw [h, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2),
      norm_sub_rev, hdist, half_sqrt_two_eq]

end TauGap
