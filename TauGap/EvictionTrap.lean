import TauGap.Basic

/-!
# TauGap.EvictionTrap

Worst-case counterexamples for cumulative-attention eviction and for merging
duplicate keys without the `log |C_c|` count bias.
-/

namespace TauGap

open Finset
open scoped BigOperators

private noncomputable def axis0 (d : ℕ) (hd : 1 ≤ d) : EuclideanSpace ℝ (Fin d) :=
  EuclideanSpace.single (⟨0, by omega⟩ : Fin d) (1 : ℝ)

private noncomputable def axis1 (d : ℕ) (hd : 2 ≤ d) : EuclideanSpace ℝ (Fin d) :=
  EuclideanSpace.single (⟨1, by omega⟩ : Fin d) (1 : ℝ)

private noncomputable def axisKey (B d : ℕ) (hd : 2 ≤ d) :
    Fin (B + 1) → EuclideanSpace ℝ (Fin d) :=
  fun i => if i = 0 then axis0 d (by omega) else axis1 d hd

private theorem axis0_norm (d : ℕ) (hd : 1 ≤ d) : ‖axis0 d hd‖ = 1 := by
  unfold axis0
  simp [EuclideanSpace.norm_single]

private theorem axis1_norm (d : ℕ) (hd : 2 ≤ d) : ‖axis1 d hd‖ = 1 := by
  unfold axis1
  simp [EuclideanSpace.norm_single]

private theorem inner_axis0_axis0 (d : ℕ) (hd : 1 ≤ d) (a : ℝ) :
    inner ℝ (a • axis0 d hd) (axis0 d hd) = a := by
  unfold axis0
  rw [inner_smul_left]
  simp [EuclideanSpace.inner_single_left, EuclideanSpace.single_apply]

private theorem inner_axis0_axis1 (d : ℕ) (hd : 2 ≤ d) (a : ℝ) :
    inner ℝ (a • axis0 d (by omega)) (axis1 d hd) = 0 := by
  unfold axis0 axis1
  rw [inner_smul_left]
  simp [EuclideanSpace.inner_single_left, EuclideanSpace.single_apply]

private theorem axis_sum (B d : ℕ) (hd : 2 ≤ d) (a : ℝ) :
    (∑ i : Fin (B + 1),
      Real.exp (inner ℝ (a • axis0 d (by omega)) (axisKey B d hd i))) =
      Real.exp a + (B : ℝ) := by
  rw [Finset.sum_eq_add_sum_diff_singleton (Finset.mem_univ (0 : Fin (B + 1)))]
  have h0 : inner ℝ (a • axis0 d (by omega))
      (axisKey B d hd (0 : Fin (B + 1))) = a := by
    unfold axisKey
    simp [inner_axis0_axis0]
  have hrest : (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}),
      Real.exp (inner ℝ (a • axis0 d (by omega)) (axisKey B d hd i))) = (B : ℝ) := by
    have hconst : ∀ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}),
        Real.exp (inner ℝ (a • axis0 d (by omega)) (axisKey B d hd i)) = 1 := by
      intro i hi
      have hne : i ≠ 0 := by simpa using hi
      unfold axisKey
      rw [if_neg hne, inner_axis0_axis1, Real.exp_zero]
    calc
      (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}),
          Real.exp (inner ℝ (a • axis0 d (by omega)) (axisKey B d hd i)))
          = ∑ _i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), (1 : ℝ) := by
        apply Finset.sum_congr rfl
        exact hconst
      _ = (B : ℝ) := by
        rw [Finset.sum_const, nsmul_eq_mul]
        simp [Finset.card_sdiff]
  rw [h0, hrest]

private theorem tvDist_softmax_fin2 (a b c d : ℝ) :
    tvDist (softmaxDist (![a, b] : Fin 2 → ℝ))
      (softmaxDist (![c, d] : Fin 2 → ℝ)) =
      (1 / 2 : ℝ) * (|a / (a + b) - c / (c + d)| +
        |b / (a + b) - d / (c + d)|) := by
  unfold tvDist softmaxDist
  rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
  simp [Matrix.cons_val_zero, Matrix.cons_val_one]

theorem naive_merging_zero_radius_gap (m : ℕ) (hm : 1 ≤ m) (Δ : ℝ) :
    tvDist (softmaxDist (![(m : ℝ), Real.exp Δ] : Fin 2 → ℝ))
      (softmaxDist (![(1 : ℝ), Real.exp Δ] : Fin 2 → ℝ)) =
      (((m : ℝ) - 1) * Real.exp Δ) /
        (((m : ℝ) + Real.exp Δ) * (1 + Real.exp Δ)) := by
  have hm0 : (0 : ℝ) < m := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
  have hE : 0 < Real.exp Δ := Real.exp_pos Δ
  have hD1 : 0 < (m : ℝ) + Real.exp Δ := by positivity
  have hD2 : 0 < 1 + Real.exp Δ := by positivity
  rw [tvDist_softmax_fin2]
  have h1 : (m : ℝ) / ((m : ℝ) + Real.exp Δ) - 1 / (1 + Real.exp Δ) =
      (Real.exp Δ * ((m : ℝ) - 1)) / (((m : ℝ) + Real.exp Δ) * (1 + Real.exp Δ)) := by
    field_simp [hD1.ne', hD2.ne']
    ring
  have h2 : Real.exp Δ / ((m : ℝ) + Real.exp Δ) -
      Real.exp Δ / (1 + Real.exp Δ) =
      - (Real.exp Δ * ((m : ℝ) - 1)) /
        (((m : ℝ) + Real.exp Δ) * (1 + Real.exp Δ)) := by
    field_simp [hD1.ne', hD2.ne']
    ring
  have hnonneg : 0 ≤ Real.exp Δ * ((m : ℝ) - 1) /
      (((m : ℝ) + Real.exp Δ) * (1 + Real.exp Δ)) := by
    apply div_nonneg
    · exact mul_nonneg (le_of_lt hE) (sub_nonneg.mpr (by exact_mod_cast hm))
    · positivity
  have hnonpos : -(Real.exp Δ * ((m : ℝ) - 1)) /
      (((m : ℝ) + Real.exp Δ) * (1 + Real.exp Δ)) ≤ 0 := by
    rw [show -(Real.exp Δ * ((m : ℝ) - 1)) /
        (((m : ℝ) + Real.exp Δ) * (1 + Real.exp Δ)) =
        -(Real.exp Δ * ((m : ℝ) - 1) /
          (((m : ℝ) + Real.exp Δ) * (1 + Real.exp Δ))) by ring]
    exact neg_nonpos.mpr hnonneg
  rw [h1, h2, abs_of_nonneg hnonneg, abs_of_nonpos hnonpos]
  ring

theorem naive_merging_zero_radius_gap_sqrt (m : ℕ) (hm : 1 ≤ m) :
    tvDist (softmaxDist (![(m : ℝ), Real.sqrt m] : Fin 2 → ℝ))
      (softmaxDist (![(1 : ℝ), Real.sqrt m] : Fin 2 → ℝ)) =
      (Real.sqrt m - 1) / (Real.sqrt m + 1) := by
  have hm0 : (0 : ℝ) < m := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
  have hs : 0 < Real.sqrt m := Real.sqrt_pos.mpr hm0
  have hs2 : Real.sqrt m * Real.sqrt m = (m : ℝ) := Real.mul_self_sqrt (le_of_lt hm0)
  have hExp : Real.exp (Real.log (Real.sqrt m)) = Real.sqrt m := Real.exp_log hs
  rw [← hExp, naive_merging_zero_radius_gap m hm (Real.log (Real.sqrt m))]
  rw [hExp]
  field_simp [hs.ne']
  nlinarith [hs2]

theorem naive_merging_bias_fixes_gap (m : ℕ) (hm : 1 ≤ m) (Δ : ℝ) :
    tvDist (softmaxDist (![(m : ℝ), Real.exp Δ] : Fin 2 → ℝ))
      (softmaxDist
        (![Real.exp (0 + Real.log (m : ℝ)), Real.exp Δ] : Fin 2 → ℝ)) = 0 := by
  have hm0 : (0 : ℝ) < m := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
  have hbias : Real.exp (0 + Real.log (m : ℝ)) = (m : ℝ) := by
    rw [zero_add, Real.exp_log hm0]
  rw [hbias]
  unfold tvDist
  simp


theorem heavy_hitter_eviction_trap (B d : ℕ) (hB : 2 ≤ B) (hd : 2 ≤ d)
    (ε : ℝ) (hε0 : 0 < ε) (hε1 : ε < 1) :
    ∃ (k : Fin (B + 1) → EuclideanSpace ℝ (Fin d))
      (qPrefix qFinal : EuclideanSpace ℝ (Fin d))
      (v : Fin (B + 1) → EuclideanSpace ℝ (Fin d)),
      (∀ i, ‖k i‖ = 1) ∧ (∀ i, ‖v i‖ = 1) ∧
      (∀ j, j ≠ 0 →
        softmaxDist (fun i => Real.exp (inner ℝ qPrefix (k i))) 0 <
          softmaxDist (fun i => Real.exp (inner ℝ qPrefix (k i))) j) ∧
      (1 - ε < softmaxDist (fun i => Real.exp (inner ℝ qFinal (k i))) 0) ∧
      (1 - ε < tvDist (softmaxDist (fun i => Real.exp (inner ℝ qFinal (k i))))
        (fun i => if i = 0 then 0 else 1 / (B : ℝ))) ∧
      (2 * (1 - ε) <
        ‖(∑ i, softmaxDist (fun i => Real.exp (inner ℝ qFinal (k i))) i • v i) -
          (∑ i, (if i = 0 then 0 else 1 / (B : ℝ)) • v i)‖) := by
  let e0 : EuclideanSpace ℝ (Fin d) := axis0 d (by omega)
  let k : Fin (B + 1) → EuclideanSpace ℝ (Fin d) := axisKey B d hd
  let qPrefix : EuclideanSpace ℝ (Fin d) := (-1 : ℝ) • e0
  let A : ℝ := (1 - ε) * (B : ℝ) / ε
  let c : ℝ := Real.log (A + 1)
  let qFinal : EuclideanSpace ℝ (Fin d) := c • e0
  let v : Fin (B + 1) → EuclideanSpace ℝ (Fin d) :=
    fun i => if i = 0 then e0 else -e0
  let p : Fin (B + 1) → ℝ := softmaxDist (fun i => Real.exp (inner ℝ qFinal (k i)))
  -- Masked softmax on the retained set `{1, ..., B}`: zero on key `0`, `1 / B` elsewhere.
  let qev : Fin (B + 1) → ℝ := fun i => if i = 0 then 0 else 1 / (B : ℝ)
  have hBpos : (0 : ℝ) < B := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hB)
  have hA : ε * A = (1 - ε) * (B : ℝ) := by
    unfold A
    field_simp [hε0.ne']
  have hApos : 0 < A + 1 := by
    have hA_nonneg : 0 ≤ A := by
      unfold A
      exact div_nonneg
        (mul_nonneg (le_of_lt (sub_pos.mpr hε1)) (by positivity))
        (le_of_lt hε0)
    linarith
  have hc : Real.exp c = A + 1 := by
    unfold c
    exact Real.exp_log hApos
  have hsumFinal : (∑ i, Real.exp (inner ℝ qFinal (k i))) = Real.exp c + (B : ℝ) := by
    simpa [qFinal, k, e0] using axis_sum B d hd c
  have hscoreFinal0 : inner ℝ qFinal (k 0) = c := by
    simpa [qFinal, k, axisKey, e0] using inner_axis0_axis0 d (by omega) c
  have hscoreFinalj : ∀ j, j ≠ 0 → inner ℝ qFinal (k j) = 0 := by
    intro j hj
    simpa [qFinal, k, axisKey, e0, hj] using inner_axis0_axis1 d hd c
  have hp0 : p 0 = Real.exp c / (Real.exp c + (B : ℝ)) := by
    unfold p softmaxDist
    rw [hsumFinal]
    simp [hscoreFinal0]
  have hp0gt : 1 - ε < p 0 := by
    rw [hp0, hc]
    have hD : 0 < A + 1 + (B : ℝ) := by linarith
    rw [lt_div_iff₀ hD]
    nlinarith [hA, hε0]
  have hp_nonneg : ∀ i, 0 ≤ p i := fun i =>
    softmaxDist_nonneg (fun i => Real.exp_pos _) i
  have hp_pos : ∀ i, 0 < p i := fun i =>
    softmaxDist_pos (fun i => Real.exp_pos _) i
  have hpsum : ∑ i, p i = 1 := softmaxDist_sum (fun i => Real.exp_pos _)
  have hqsum : ∑ i, qev i = 1 := by
    rw [Finset.sum_eq_add_sum_diff_singleton (Finset.mem_univ (0 : Fin (B + 1)))]
    have h0 : qev 0 = 0 := by simp [qev]
    have hrest : (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), qev i) = 1 := by
      have hconst : ∀ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), qev i = 1 / (B : ℝ) := by
        intro i hi
        have hne : i ≠ 0 := by simpa using hi
        simp [qev, hne]
      calc
        (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), qev i)
            = ∑ _i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), (1 / (B : ℝ)) := by
          apply Finset.sum_congr rfl
          exact hconst
        _ = (univ \ {(0 : Fin (B + 1))}).card • (1 / (B : ℝ)) :=
          Finset.sum_const _
        _ = B • (1 / (B : ℝ)) := by
          simp [Finset.card_sdiff]
        _ = 1 := by
          rw [nsmul_eq_mul]
          field_simp [hBpos.ne']
    rw [h0, hrest]
    ring
  have htv_eq : tvDist p qev = p 0 := by
    rw [tvDist_eq_pos_part hpsum hqsum]
    have hfilt : (Finset.univ.filter (fun i => qev i ≤ p i)) = {0} := by
      ext j
      constructor
      · intro hj
        by_contra hne
        have hne' : j ≠ 0 := by simpa using hne
        have hqj : qev j = 1 / (B : ℝ) := by
          unfold qev
          rw [if_neg hne']
        have hpj : p j = 1 / (Real.exp c + (B : ℝ)) := by
          unfold p softmaxDist
          rw [hsumFinal]
          simp [hscoreFinalj j hne']
        have hnot : ¬ qev j ≤ p j := by
          rw [hqj, hpj, not_le]
          apply one_div_lt_one_div_of_lt hBpos
          linarith [Real.exp_pos c]
        exact hnot (by simpa using hj)
      · intro hj
        have hj0 : j = 0 := by simpa using hj
        subst j
        simp [qev]
        exact hp_nonneg 0
    rw [hfilt]
    simp [qev]
  have htvgt : 1 - ε < tvDist p qev := by
    rw [htv_eq]
    exact hp0gt
  have hsum_rest : (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), p i) = 1 - p 0 := by
    have h := Finset.sum_eq_add_sum_diff_singleton (s := univ)
      (i := (0 : Fin (B + 1))) (Finset.mem_univ _) p
    linarith
  have hExact : (∑ i, p i • v i) = (2 * p 0 - 1) • e0 := by
    rw [Finset.sum_eq_add_sum_diff_singleton (Finset.mem_univ (0 : Fin (B + 1)))]
    have h0 : p 0 • v 0 = p 0 • e0 := by simp [v]
    have hconst : ∀ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), p i • v i =
        p i • (-e0) := by
      intro i hi
      have hne : i ≠ 0 := by simpa using hi
      simp [v, hne]
    have hrest : (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), p i • v i) =
        (1 - p 0) • (-e0) := by
      calc
        (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), p i • v i)
            = ∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), p i • (-e0) := by
          apply Finset.sum_congr rfl
          exact hconst
        _ = (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), p i) • (-e0) := by
          rw [Finset.sum_smul]
        _ = (1 - p 0) • (-e0) := by rw [hsum_rest]
    rw [h0, hrest]
    module
  have hrest_qev : (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), qev i) = 1 := by
    have hconst : ∀ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), qev i = 1 / (B : ℝ) := by
      intro i hi
      have hne : i ≠ 0 := by simpa using hi
      simp [qev, hne]
    calc
      (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), qev i)
          = ∑ _i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), (1 / (B : ℝ)) := by
        apply Finset.sum_congr rfl
        exact hconst
      _ = (univ \ {(0 : Fin (B + 1))}).card • (1 / (B : ℝ)) :=
        Finset.sum_const _
      _ = B • (1 / (B : ℝ)) := by simp [Finset.card_sdiff]
      _ = 1 := by
        rw [nsmul_eq_mul]
        field_simp [hBpos.ne']
  have hEvict : (∑ i, qev i • v i) = -e0 := by
    rw [Finset.sum_eq_add_sum_diff_singleton (Finset.mem_univ (0 : Fin (B + 1)))]
    have h0 : qev 0 • v 0 = 0 := by simp [qev]
    have hconst : ∀ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), qev i • v i =
        qev i • (-e0) := by
      intro i hi
      have hne : i ≠ 0 := by simpa using hi
      simp [v, hne]
    have hrest : (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), qev i • v i) = -e0 := by
      calc
        (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), qev i • v i)
            = ∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), qev i • (-e0) := by
          apply Finset.sum_congr rfl
          exact hconst
        _ = (∑ i ∈ (Finset.univ \ {(0 : Fin (B + 1))}), qev i) • (-e0) := by
          rw [Finset.sum_smul]
        _ = (1 : ℝ) • (-e0) := by rw [hrest_qev]
        _ = -e0 := by simp
    rw [h0, hrest]
    simp
  have hnormdiff : ‖(∑ i, p i • v i) - (∑ i, qev i • v i)‖ = 2 * p 0 := by
    rw [hExact, hEvict]
    have he0norm : ‖e0‖ = 1 := by
      unfold e0
      exact axis0_norm d (by omega)
    rw [show (2 * p 0 - 1) • e0 - (-e0) = (2 * p 0) • e0 by module]
    rw [norm_smul, he0norm, mul_one, Real.norm_eq_abs,
      abs_of_nonneg (mul_nonneg (by norm_num) (hp_nonneg 0))]
  have houtgt : 2 * (1 - ε) <
      ‖(∑ i, p i • v i) - (∑ i, qev i • v i)‖ := by
    rw [hnormdiff]
    linarith [hp0gt]
  refine ⟨k, qPrefix, qFinal, v, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i
    unfold k axisKey
    split <;> simp [axis0_norm, axis1_norm]
  · intro i
    by_cases hi : i = 0
    · simp [v, hi]
      simpa [e0] using axis0_norm d (by omega)
    · simp [v, hi]
      simpa [e0] using axis0_norm d (by omega)
  · intro j hj
    let f : Fin (B + 1) → ℝ := fun i => Real.exp (inner ℝ qPrefix (k i))
    have hfpos : 0 < ∑ i, f i := Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty
    have h0 : inner ℝ qPrefix (k 0) = -1 := by
      simpa [qPrefix, e0] using inner_axis0_axis0 d (by omega) (-1)
    have hj0 : inner ℝ qPrefix (k j) = 0 := by
      simpa [qPrefix, k, axisKey, e0, hj] using inner_axis0_axis1 d hd (-1)
    change softmaxDist f 0 < softmaxDist f j
    unfold f softmaxDist
    simp only [h0, hj0]
    apply div_lt_div_of_pos_right _ hfpos
    rw [Real.exp_zero]
    exact Real.exp_lt_one_iff.mpr (by norm_num)
  · change 1 - ε < p 0
    exact hp0gt
  · change 1 - ε < tvDist p qev
    exact htvgt
  · change 2 * (1 - ε) < ‖(∑ i, p i • v i) - (∑ i, qev i • v i)‖
    exact houtgt

end TauGap
