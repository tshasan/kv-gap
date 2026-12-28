import TauGap.Basic

/-!
# TauGap.MergingBound

The `tanh (R * ρ / 2)` total-variation bound for log-biased key merging, its
sharpness, and the induced bound on attention outputs.
-/

namespace TauGap

open Finset
open scoped BigOperators

private lemma tanh_half_eq (x : ℝ) :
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

private lemma min_mul_le_div_of_add {a b L : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (_hL : 0 ≤ L) (_hL1 : L ≤ 1) (hab : 0 < a + b) :
    min (a * L) (b * (1 - L)) ≤ a * b / (a + b) := by
  rcases le_total (a * L) (b * (1 - L)) with h | h
  · rw [min_eq_left h]
    rw [le_div_iff₀ hab]
    nlinarith
  · rw [min_eq_right h]
    rw [le_div_iff₀ hab]
    nlinarith

private lemma ratio_algebra {m M a : ℝ} (hm : 0 < m) (hM : 0 < M) (hmM : m * M = 1)
    (hmM_lt : m < M) (halo : m ≤ a) (_hahi : a ≤ M) :
    (a - m) * (M - a) / (M - m) ≤ a * ((M - 1) / (M + 1)) := by
  have hden : 0 < M - m := sub_pos.mpr hmM_lt
  rw [div_le_iff₀ hden]
  have hM1 : 0 < M + 1 := by linarith
  field_simp [hM.ne', hM1.ne']
  nlinarith [sq_nonneg (a - 1), hmM, mul_pos hM hM, sq_nonneg (M - 1)]

section SoftmaxBound

variable {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]

omit [DecidableEq ι] in
theorem softmax_tvDist_le_tanh {w wHat : ι → ℝ} (hw : ∀ i, 0 < w i)
    (hwHat : ∀ i, 0 < wHat i) {δ : ℝ} (hδ : 0 ≤ δ)
    (hlo : ∀ i, Real.exp (-δ) * wHat i ≤ w i)
    (hhi : ∀ i, w i ≤ Real.exp δ * wHat i) :
    tvDist (softmaxDist w) (softmaxDist wHat) ≤ Real.tanh (δ / 2) := by
  rcases eq_or_lt_of_le hδ with rfl | hδpos
  · have hweq : w = wHat := by
      funext i
      exact le_antisymm (by simpa using hhi i) (by simpa using hlo i)
    subst hweq
    simp [tvDist, Real.tanh_zero]
  let V : ℝ := ∑ i, wHat i
  let W : ℝ := ∑ i, w i
  let p : ι → ℝ := fun i => wHat i / V
  let r : ι → ℝ := fun i => w i / wHat i
  let a : ℝ := W / V
  let m : ℝ := Real.exp (-δ)
  let M : ℝ := Real.exp δ
  have hV : 0 < V := Finset.sum_pos (fun i _ => hwHat i) Finset.univ_nonempty
  have hW : 0 < W := Finset.sum_pos (fun i _ => hw i) Finset.univ_nonempty
  have hp_pos : ∀ i, 0 < p i := fun i => div_pos (hwHat i) hV
  have hp_nonneg : ∀ i, 0 ≤ p i := fun i => le_of_lt (hp_pos i)
  have hp_sum : ∑ i, p i = 1 := by
    simpa [p, V, softmaxDist] using softmaxDist_sum (w := wHat) hwHat
  have ha_pos : 0 < a := div_pos hW hV
  have ha_nonneg : 0 ≤ a := le_of_lt ha_pos
  have hm_pos : 0 < m := Real.exp_pos _
  have hM_pos : 0 < M := Real.exp_pos _
  have hmM : m * M = 1 := by
    unfold m M
    rw [← Real.exp_add]
    simp
  have hmM_lt : m < M := by
    unfold m M
    rw [Real.exp_lt_exp]
    linarith
  have hden : 0 < M - m := sub_pos.mpr hmM_lt
  have hr_lo : ∀ i, m ≤ r i := by
    intro i
    unfold m r
    rw [le_div_iff₀ (hwHat i)]
    exact hlo i
  have hr_hi : ∀ i, r i ≤ M := by
    intro i
    unfold M r
    rw [div_le_iff₀ (hwHat i)]
    exact hhi i
  have hmean : ∑ i, p i * r i = a := by
    unfold p r a W V
    calc
      ∑ i, (wHat i / (∑ j, wHat j)) * (w i / wHat i) = ∑ i, w i / (∑ j, wHat j) := by
        apply Finset.sum_congr rfl
        intro i _
        field_simp [hV.ne', (hwHat i).ne']
      _ = (∑ i, w i) / (∑ j, wHat j) := by
        simpa using (Finset.sum_div (s := univ) (f := fun i => w i)
          (a := ∑ j, wHat j)).symm
  have ha_lo : m ≤ a := by
    rw [← hmean]
    calc
      m = m * ∑ i, p i := by rw [hp_sum, mul_one]
      _ = ∑ i, m * p i := by rw [Finset.mul_sum]
      _ ≤ ∑ i, p i * r i :=
        Finset.sum_le_sum fun i _ =>
          by simpa [mul_comm] using
            (mul_le_mul_of_nonneg_right (hr_lo i) (hp_nonneg i))
  have ha_hi : a ≤ M := by
    rw [← hmean]
    calc
      ∑ i, p i * r i ≤ ∑ i, p i * M :=
        Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left (hr_hi i) (hp_nonneg i)
      _ = (∑ i, p i) * M := by rw [Finset.sum_mul]
      _ = M := by rw [hp_sum, one_mul]
  have hdiff : ∀ i, softmaxDist w i - softmaxDist wHat i =
      (p i / a) * (r i - a) := by
    intro i
    have hW' : (∑ j, w j) ≠ 0 := by simpa [W] using hW.ne'
    have hV' : (∑ j, wHat j) ≠ 0 := by simpa [V] using hV.ne'
    unfold softmaxDist p r a
    field_simp [hW', hV', (hwHat i).ne']
    ring
  have hsum_abs : ∑ i, |softmaxDist w i - softmaxDist wHat i| =
      (1 / a) * ∑ i, p i * |r i - a| := by
    calc
      ∑ i, |softmaxDist w i - softmaxDist wHat i|
          = ∑ i, (p i / a) * |r i - a| := by
        apply Finset.sum_congr rfl
        intro i _
        rw [hdiff i, abs_mul,
          abs_of_nonneg (div_nonneg (hp_nonneg i) ha_nonneg)]
      _ = ∑ i, (1 / a) * (p i * |r i - a|) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = (1 / a) * ∑ i, p i * |r i - a| :=
        (Finset.mul_sum univ (fun i => p i * |r i - a|) (1 / a)).symm
  have htv : tvDist (softmaxDist w) (softmaxDist wHat) =
      (1 / (2 * a)) * ∑ i, p i * |r i - a| := by
    unfold tvDist
    rw [hsum_abs]
    ring
  let L : Finset ι := univ.filter (fun i => r i < a)
  let H : Finset ι := univ.filter (fun i => ¬ r i < a)
  let S : ℝ := ∑ i ∈ L, p i * (a - r i)
  have hdev : ∑ i, p i * (r i - a) = 0 := by
    calc
      ∑ i, p i * (r i - a) = ∑ i, p i * r i - ∑ i, p i * a := by
        rw [← Finset.sum_sub_distrib]
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = a - (∑ i, p i) * a := by rw [hmean, Finset.sum_mul]
      _ = 0 := by rw [hp_sum, one_mul, sub_self]
  have hpartition : (∑ i ∈ L, p i * (r i - a)) +
      (∑ i ∈ H, p i * (r i - a)) = 0 := by
    have h := Finset.sum_filter_add_sum_filter_not (s := univ)
      (p := fun i => r i < a) (f := fun i => p i * (r i - a))
    rw [hdev] at h
    simpa [L, H] using h
  have hlow_neg : ∑ i ∈ L, p i * (r i - a) = -S := by
    change ∑ i ∈ L, p i * (r i - a) = -(∑ i ∈ L, p i * (a - r i))
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hhigh_eq : ∑ i ∈ H, p i * (r i - a) = S := by
    linarith
  have habs_split : ∑ i, p i * |r i - a| =
      (∑ i ∈ L, p i * (a - r i)) + (∑ i ∈ H, p i * (r i - a)) := by
    have h := Finset.sum_filter_add_sum_filter_not (s := univ)
      (p := fun i => r i < a) (f := fun i => p i * |r i - a|)
    have h' : (∑ i ∈ L, p i * |r i - a|) + (∑ i ∈ H, p i * |r i - a|) =
        ∑ i, p i * |r i - a| := by
      simpa [L, H] using h
    rw [← h']
    congr 1
    · apply Finset.sum_congr rfl
      intro i hi
      have h : r i < a := by simpa [L] using hi
      rw [abs_of_neg (sub_neg.mpr h)]
      ring
    · apply Finset.sum_congr rfl
      intro i hi
      have h : ¬ r i < a := by simpa [H] using hi
      rw [abs_of_nonneg (sub_nonneg.mpr (le_of_not_gt h))]
  have hS_abs : ∑ i, p i * |r i - a| = 2 * S := by
    rw [habs_split, hhigh_eq]
    change S + S = 2 * S
    ring
  have hS_bound : S ≤ (a - m) * (M - a) / (M - m) := by
    let Lmass : ℝ := ∑ i ∈ L, p i
    have hLmass_nonneg : 0 ≤ Lmass := Finset.sum_nonneg fun i _ => hp_nonneg i
    have hLmass_le_one : Lmass ≤ 1 := by
      have hsub : L ⊆ univ := Finset.subset_univ _
      calc
        Lmass = ∑ i ∈ L, p i := rfl
        _ ≤ ∑ i ∈ univ, p i := Finset.sum_le_sum_of_subset_of_nonneg hsub
          (fun i _ _ => hp_nonneg i)
        _ = 1 := hp_sum
    have hS_le_low : S ≤ (a - m) * Lmass := by
      change (∑ i ∈ L, p i * (a - r i)) ≤ (a - m) * (∑ i ∈ L, p i)
      rw [Finset.mul_sum L p (a - m)]
      apply Finset.sum_le_sum
      intro i hi
      have hle : a - r i ≤ a - m := by linarith [hr_lo i]
      calc
        p i * (a - r i) ≤ p i * (a - m) :=
          mul_le_mul_of_nonneg_left hle (hp_nonneg i)
        _ = (a - m) * p i := by ring
    have hHmass : ∑ i ∈ H, p i = 1 - Lmass := by
      have h := Finset.sum_filter_add_sum_filter_not (s := univ) (p := fun i => r i < a) p
      have h' : (∑ i ∈ L, p i) + (∑ i ∈ H, p i) = 1 := by
        simpa [L, H, hp_sum] using h
      linarith
    have hS_le_high : S ≤ (M - a) * (1 - Lmass) := by
      rw [← hhigh_eq]
      rw [← hHmass]
      rw [Finset.mul_sum H p (M - a)]
      apply Finset.sum_le_sum
      intro i hi
      have hle : r i - a ≤ M - a := by linarith [hr_hi i]
      calc
        p i * (r i - a) ≤ p i * (M - a) :=
          mul_le_mul_of_nonneg_left hle (hp_nonneg i)
        _ = (M - a) * p i := by ring
    calc
      S ≤ min ((a - m) * Lmass) ((M - a) * (1 - Lmass)) :=
        le_min hS_le_low hS_le_high
      _ ≤ (a - m) * (M - a) / ((a - m) + (M - a)) :=
        min_mul_le_div_of_add (by linarith) (by linarith) hLmass_nonneg hLmass_le_one
          (by linarith)
      _ = (a - m) * (M - a) / (M - m) := by ring_nf
  have hprod_le : (a - m) * (M - a) / (M - m) ≤ a * Real.tanh (δ / 2) := by
    rw [tanh_half_eq]
    exact ratio_algebra hm_pos hM_pos hmM hmM_lt ha_lo ha_hi
  calc
    tvDist (softmaxDist w) (softmaxDist wHat)
        = (1 / (2 * a)) * ∑ i, p i * |r i - a| := htv
    _ = (1 / (2 * a)) * (2 * S) := by rw [hS_abs]
    _ = S / a := by field_simp [ha_pos.ne']
    _ ≤ ((a - m) * (M - a) / (M - m)) / a :=
      div_le_div_of_nonneg_right hS_bound ha_nonneg
    _ ≤ (a * Real.tanh (δ / 2)) / a :=
      div_le_div_of_nonneg_right hprod_le ha_nonneg
    _ = Real.tanh (δ / 2) := by field_simp [ha_pos.ne']

end SoftmaxBound

theorem softmax_tvDist_tanh_sharp (δ : ℝ) (hδ : 0 ≤ δ) :
    ∃ w wHat : Fin 2 → ℝ, (∀ i, 0 < w i) ∧ (∀ i, 0 < wHat i) ∧
      (∀ i, Real.exp (-δ) * wHat i ≤ w i) ∧
      (∀ i, w i ≤ Real.exp δ * wHat i) ∧
      tvDist (softmaxDist w) (softmaxDist wHat) = Real.tanh (δ / 2) := by
  let w : Fin 2 → ℝ := ![1, Real.exp δ]
  let wHat : Fin 2 → ℝ := ![Real.exp δ, 1]
  refine ⟨w, wHat, ?_, ?_, ?_, ?_, ?_⟩
  · intro i
    fin_cases i <;> simp [w, Real.exp_pos]
  · intro i
    fin_cases i <;> simp [wHat, Real.exp_pos]
  · intro i
    fin_cases i
    · simp [w, wHat, Real.exp_neg, (Real.exp_pos δ).ne']
    · have hle : Real.exp (-δ) ≤ Real.exp δ := Real.exp_le_exp.mpr (by linarith)
      simpa [w, wHat] using hle
  · intro i
    fin_cases i
    · simp [w, wHat]
      nlinarith [Real.one_le_exp hδ, Real.exp_pos δ]
    · simp [w, wHat]
  · have hE : 0 < Real.exp δ := Real.exp_pos δ
    have hne : 0 < 1 + Real.exp δ := by linarith
    unfold tvDist
    rw [Fin.sum_univ_two]
    simp only [softmaxDist, w, wHat, Fin.sum_univ_two, Matrix.cons_val_zero,
      Matrix.cons_val_one]
    have hdiff : 1 / (1 + Real.exp δ) - Real.exp δ / (Real.exp δ + 1) =
        (1 - Real.exp δ) / (1 + Real.exp δ) := by ring
    have hdiff2 : Real.exp δ / (1 + Real.exp δ) - 1 / (Real.exp δ + 1) =
        (Real.exp δ - 1) / (1 + Real.exp δ) := by ring
    rw [hdiff, hdiff2, abs_of_nonpos, abs_of_nonneg, tanh_half_eq]
    · field_simp [hne.ne']
      ring
    · apply div_nonneg
      · linarith [Real.one_le_exp hδ]
      · exact le_of_lt hne
    · apply div_nonpos_of_nonpos_of_nonneg
      · linarith [Real.one_le_exp hδ]
      · exact le_of_lt hne

section Merging

variable {T B d : ℕ}

/-- Number of source keys assigned to a merged slot. -/
noncomputable def clusterSize (assign : Fin T → Fin B) (c : Fin B) : ℕ :=
  (Finset.univ.filter (fun i => assign i = c)).card

/-- Exact unmerged attention mass for one cluster. -/
noncomputable def wFull (k : Fin T → EuclideanSpace ℝ (Fin d)) (assign : Fin T → Fin B)
    (q : EuclideanSpace ℝ (Fin d)) (c : Fin B) : ℝ :=
  ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)), Real.exp (inner ℝ q (k i))

/-- Merged attention mass with the `log |C_c|` count bias. -/
noncomputable def wMerged (kBar : Fin B → EuclideanSpace ℝ (Fin d))
    (assign : Fin T → Fin B) (q : EuclideanSpace ℝ (Fin d)) (c : Fin B) : ℝ :=
  Real.exp (inner ℝ q (kBar c) + Real.log (clusterSize assign c : ℝ))

variable [NeZero T] [NeZero B]

omit [NeZero T] [NeZero B] in
theorem clusterSize_pos {assign : Fin T → Fin B} (hsurj : Function.Surjective assign)
    (c : Fin B) : 0 < clusterSize assign c := by
  rcases hsurj c with ⟨i, hi⟩
  unfold clusterSize
  exact Finset.card_pos.mpr ⟨i, by simp [hi]⟩

omit [NeZero T] [NeZero B] in
theorem wFull_pos {k : Fin T → EuclideanSpace ℝ (Fin d)} {assign : Fin T → Fin B}
    (hsurj : Function.Surjective assign) (q : EuclideanSpace ℝ (Fin d)) (c : Fin B) :
    0 < wFull k assign q c := by
  rcases hsurj c with ⟨i, hi⟩
  unfold wFull
  exact Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨i, by simp [hi]⟩

omit [NeZero T] [NeZero B] in
theorem wMerged_pos {kBar : Fin B → EuclideanSpace ℝ (Fin d)} {assign : Fin T → Fin B}
    (q : EuclideanSpace ℝ (Fin d)) (c : Fin B) :
    0 < wMerged kBar assign q c := by
  unfold wMerged
  exact Real.exp_pos _

omit [NeZero T] [NeZero B] in
private lemma inner_cluster_bound {k : Fin T → EuclideanSpace ℝ (Fin d)}
    {assign : Fin T → Fin B} {kBar : Fin B → EuclideanSpace ℝ (Fin d)}
    {q : EuclideanSpace ℝ (Fin d)} {R ρ : ℝ} (hR : 0 ≤ R) (_hρ : 0 ≤ ρ)
    (hq : ‖q‖ ≤ R) (hkey : ∀ i, ‖k i - kBar (assign i)‖ ≤ ρ) (i : Fin T) :
    |inner ℝ q (k i) - inner ℝ q (kBar (assign i))| ≤ R * ρ := by
  rw [← inner_sub_right]
  calc
    |inner ℝ q (k i - kBar (assign i))| ≤ ‖q‖ * ‖k i - kBar (assign i)‖ :=
      abs_real_inner_le_norm _ _
    _ ≤ R * ρ :=
      mul_le_mul hq (hkey i) (norm_nonneg _) hR

omit [NeZero T] [NeZero B] in
theorem exp_neg_mul_wMerged_le_wFull {k : Fin T → EuclideanSpace ℝ (Fin d)}
    {assign : Fin T → Fin B} {kBar : Fin B → EuclideanSpace ℝ (Fin d)}
    {q : EuclideanSpace ℝ (Fin d)} {R ρ : ℝ} (hR : 0 ≤ R) (hρ : 0 ≤ ρ)
    (hq : ‖q‖ ≤ R) (hkey : ∀ i, ‖k i - kBar (assign i)‖ ≤ ρ)
    (hsurj : Function.Surjective assign) (c : Fin B) :
    Real.exp (-(R * ρ)) * wMerged kBar assign q c ≤ wFull k assign q c := by
  have hm : 0 < clusterSize assign c := clusterSize_pos hsurj c
  have hpoint : ∀ i ∈ (Finset.univ.filter (fun i => assign i = c)),
      Real.exp (-(R * ρ)) * Real.exp (inner ℝ q (kBar c)) ≤
        Real.exp (inner ℝ q (k i)) := by
    intro i hi
    have hassign : assign i = c := by simpa using hi
    have hb := inner_cluster_bound (k := k) (assign := assign) (kBar := kBar)
      (q := q) (R := R) (ρ := ρ) hR hρ hq hkey i
    have hle : inner ℝ q (kBar c) - R * ρ ≤ inner ℝ q (k i) := by
      have := (abs_le.mp hb).1
      rw [hassign] at this
      linarith
    calc
      Real.exp (-(R * ρ)) * Real.exp (inner ℝ q (kBar c))
          = Real.exp (inner ℝ q (kBar c) - R * ρ) := by
        rw [← Real.exp_add]
        ring_nf
      _ ≤ Real.exp (inner ℝ q (k i)) := Real.exp_le_exp.mpr hle
  unfold wFull
  calc
    Real.exp (-(R * ρ)) * wMerged kBar assign q c
        = (clusterSize assign c : ℝ) *
            (Real.exp (-(R * ρ)) * Real.exp (inner ℝ q (kBar c))) := by
      unfold wMerged
      rw [Real.exp_add, Real.exp_log (by exact_mod_cast hm)]
      ring
    _ = ∑ _i ∈ (Finset.univ.filter (fun i => assign i = c)),
            (Real.exp (-(R * ρ)) * Real.exp (inner ℝ q (kBar c))) := by
      rw [Finset.sum_const, nsmul_eq_mul]
      simp [clusterSize]
    _ ≤ ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
            Real.exp (inner ℝ q (k i)) :=
      Finset.sum_le_sum hpoint

omit [NeZero T] [NeZero B] in
theorem wFull_le_exp_mul_wMerged {k : Fin T → EuclideanSpace ℝ (Fin d)}
    {assign : Fin T → Fin B} {kBar : Fin B → EuclideanSpace ℝ (Fin d)}
    {q : EuclideanSpace ℝ (Fin d)} {R ρ : ℝ} (hR : 0 ≤ R) (hρ : 0 ≤ ρ)
    (hq : ‖q‖ ≤ R) (hkey : ∀ i, ‖k i - kBar (assign i)‖ ≤ ρ)
    (hsurj : Function.Surjective assign) (c : Fin B) :
    wFull k assign q c ≤ Real.exp (R * ρ) * wMerged kBar assign q c := by
  have hm : 0 < clusterSize assign c := clusterSize_pos hsurj c
  have hpoint : ∀ i ∈ (Finset.univ.filter (fun i => assign i = c)),
      Real.exp (inner ℝ q (k i)) ≤
        Real.exp (R * ρ) * Real.exp (inner ℝ q (kBar c)) := by
    intro i hi
    have hassign : assign i = c := by simpa using hi
    have hb := inner_cluster_bound (k := k) (assign := assign) (kBar := kBar)
      (q := q) (R := R) (ρ := ρ) hR hρ hq hkey i
    have hle : inner ℝ q (k i) ≤ inner ℝ q (kBar c) + R * ρ := by
      have := (abs_le.mp hb).2
      rw [hassign] at this
      linarith
    calc
      Real.exp (inner ℝ q (k i)) ≤ Real.exp (inner ℝ q (kBar c) + R * ρ) :=
        Real.exp_le_exp.mpr hle
      _ = Real.exp (R * ρ) * Real.exp (inner ℝ q (kBar c)) := by
        rw [Real.exp_add]
        ring
  unfold wFull
  calc
    ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
        Real.exp (inner ℝ q (k i))
        ≤ ∑ _i ∈ (Finset.univ.filter (fun i => assign i = c)),
            (Real.exp (R * ρ) * Real.exp (inner ℝ q (kBar c))) :=
      Finset.sum_le_sum hpoint
    _ = (clusterSize assign c : ℝ) *
          (Real.exp (R * ρ) * Real.exp (inner ℝ q (kBar c))) := by
      rw [Finset.sum_const, nsmul_eq_mul]
      simp [clusterSize]
    _ = Real.exp (R * ρ) * wMerged kBar assign q c := by
      unfold wMerged
      rw [Real.exp_add, Real.exp_log (by exact_mod_cast hm)]
      ring

omit [NeZero T] in
theorem kv_log_biased_merging_tv_bound {k : Fin T → EuclideanSpace ℝ (Fin d)}
    {assign : Fin T → Fin B} {kBar : Fin B → EuclideanSpace ℝ (Fin d)}
    {R ρ : ℝ} (hR : 0 ≤ R) (hρ : 0 ≤ ρ)
    (hkey : ∀ i, ‖k i - kBar (assign i)‖ ≤ ρ)
    (hsurj : Function.Surjective assign) :
    ∀ q : EuclideanSpace ℝ (Fin d), ‖q‖ ≤ R →
      tvDist (softmaxDist (wFull k assign q)) (softmaxDist (wMerged kBar assign q)) ≤
        Real.tanh (R * ρ / 2) := by
  intro q hq
  have hδ : 0 ≤ R * ρ := mul_nonneg hR hρ
  exact softmax_tvDist_le_tanh
    (w := wFull k assign q) (wHat := wMerged kBar assign q)
    (fun c => wFull_pos hsurj q c) (fun c => wMerged_pos q c) hδ
    (fun c => exp_neg_mul_wMerged_le_wFull hR hρ hq hkey hsurj c)
    (fun c => wFull_le_exp_mul_wMerged hR hρ hq hkey hsurj c)


omit [NeZero T] [NeZero B] in
private lemma wFull_sum {k : Fin T → EuclideanSpace ℝ (Fin d)} {assign : Fin T → Fin B}
    (q : EuclideanSpace ℝ (Fin d)) :
    (∑ c, wFull k assign q c) = ∑ i, Real.exp (inner ℝ q (k i)) := by
  unfold wFull
  simpa using Finset.sum_fiberwise (s := univ) assign
    (fun i => Real.exp (inner ℝ q (k i)))

omit [NeZero B] in
private lemma softmax_cluster_mass {k : Fin T → EuclideanSpace ℝ (Fin d)}
    {assign : Fin T → Fin B} (q : EuclideanSpace ℝ (Fin d)) (c : Fin B) :
    softmaxDist (wFull k assign q) c =
      ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
        softmaxDist (fun i => Real.exp (inner ℝ q (k i))) i := by
  let f : Fin T → ℝ := fun i => Real.exp (inner ℝ q (k i))
  let Z : ℝ := ∑ i, f i
  have hZpos : 0 < Z := Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty
  have hZ : (∑ c, wFull k assign q c) = Z := wFull_sum q
  calc
    softmaxDist (wFull k assign q) c
        = (∑ i ∈ (Finset.univ.filter (fun i => assign i = c)), f i) / Z := by
      unfold softmaxDist
      rw [hZ]
      rfl
    _ = ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)), f i / Z := by
      rw [Finset.sum_div]
    _ = ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
          softmaxDist f i := by
      apply Finset.sum_congr rfl
      intro i _
      rfl

theorem kv_log_biased_merging_output_bound {k : Fin T → EuclideanSpace ℝ (Fin d)}
    {assign : Fin T → Fin B} {kBar : Fin B → EuclideanSpace ℝ (Fin d)}
    {v : Fin T → EuclideanSpace ℝ (Fin d)} {vBar : Fin B → EuclideanSpace ℝ (Fin d)}
    {R ρ ρv M : ℝ} (hR : 0 ≤ R) (hρ : 0 ≤ ρ) (hM : 0 ≤ M)
    (hkey : ∀ i, ‖k i - kBar (assign i)‖ ≤ ρ)
    (hsurj : Function.Surjective assign)
    (hvBar : ∀ c, ‖vBar c‖ ≤ M)
    (hvclose : ∀ i, ‖v i - vBar (assign i)‖ ≤ ρv)
    (q : EuclideanSpace ℝ (Fin d)) (hq : ‖q‖ ≤ R) :
    ‖(∑ i, softmaxDist (fun i => Real.exp (inner ℝ q (k i))) i • v i) -
      (∑ c, softmaxDist (wMerged kBar assign q) c • vBar c)‖ ≤
      2 * M * Real.tanh (R * ρ / 2) + ρv := by
  let f : Fin T → ℝ := fun i => Real.exp (inner ℝ q (k i))
  let p : Fin T → ℝ := softmaxDist f
  let pc : Fin B → ℝ := softmaxDist (wFull k assign q)
  let qc : Fin B → ℝ := softmaxDist (wMerged kBar assign q)
  have hp_pos : ∀ i, 0 < p i := softmaxDist_pos (fun i => Real.exp_pos _)
  have hp_nonneg : ∀ i, 0 ≤ p i := fun i => le_of_lt (hp_pos i)
  have hpc_pos : ∀ c, 0 < pc c := fun c =>
    softmaxDist_pos (fun c => wFull_pos hsurj q c) c
  have hpc_nonneg : ∀ c, 0 ≤ pc c := fun c => le_of_lt (hpc_pos c)
  have hpc_sum : ∑ c, pc c = 1 :=
    softmaxDist_sum (fun c => wFull_pos hsurj q c)
  have hpc_eq : ∀ c, pc c =
      ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)), p i := by
    intro c
    simpa [pc, p, f] using softmax_cluster_mass (k := k) (assign := assign) q c
  have hexact : (∑ i, p i • v i) =
      ∑ c, ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)), p i • v i := by
    symm
    simpa using Finset.sum_fiberwise (s := univ) assign (fun i => p i • v i)
  have hdecomp : ∀ c, (∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
        p i • v i) =
      pc c • vBar c +
        ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
          p i • (v i - vBar (assign i)) := by
    intro c
    calc
      (∑ i ∈ (Finset.univ.filter (fun i => assign i = c)), p i • v i)
          = ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
              (p i • vBar (assign i) + p i • (v i - vBar (assign i))) := by
        apply Finset.sum_congr rfl
        intro i hi
        rw [← smul_add, add_sub_cancel]
      _ = (∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
              p i • vBar (assign i)) +
            ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
              p i • (v i - vBar (assign i)) := by
        rw [Finset.sum_add_distrib]
      _ = pc c • vBar c +
            ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
              p i • (v i - vBar (assign i)) := by
        congr 1
        calc
          (∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
              p i • vBar (assign i))
              = ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
                  p i • vBar c := by
            apply Finset.sum_congr rfl
            intro i hi
            rw [show assign i = c by simpa using hi]
          _ = (∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
                  p i) • vBar c := by
            rw [Finset.sum_smul]
          _ = pc c • vBar c := by rw [← hpc_eq]
  let err : Fin B → EuclideanSpace ℝ (Fin d) := fun c =>
    ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
      p i • (v i - vBar (assign i))
  have herr : ∀ c, ‖err c‖ ≤ pc c * ρv := by
    intro c
    unfold err
    calc
      ‖∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
          p i • (v i - vBar (assign i))‖
          ≤ ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
              ‖p i • (v i - vBar (assign i))‖ :=
        norm_sum_le _ _
      _ = ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
            p i * ‖v i - vBar (assign i)‖ := by
        apply Finset.sum_congr rfl
        intro i _
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (hp_pos i)]
      _ ≤ ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
            p i * ρv := by
        apply Finset.sum_le_sum
        intro i _
        exact mul_le_mul_of_nonneg_left (hvclose i) (hp_nonneg i)
      _ = (∑ i ∈ (Finset.univ.filter (fun i => assign i = c)), p i) * ρv := by
        rw [Finset.sum_mul]
      _ = pc c * ρv := by rw [← hpc_eq]
  have hdiff : (∑ i, p i • v i) - (∑ c, qc c • vBar c) =
      ∑ c, ((pc c - qc c) • vBar c + err c) := by
    have hreindex : (∑ c, ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
        p i • v i) =
        ∑ c, (pc c • vBar c + err c) := by
      apply Finset.sum_congr rfl
      intro c _
      rw [hdecomp]
    calc
      (∑ i, p i • v i) - (∑ c, qc c • vBar c)
          = (∑ c, ∑ i ∈ (Finset.univ.filter (fun i => assign i = c)),
              p i • v i) - ∑ c, qc c • vBar c := by rw [hexact]
      _ = (∑ c, (pc c • vBar c + err c)) - ∑ c, qc c • vBar c := by
        rw [hreindex]
      _ = (∑ c, pc c • vBar c + ∑ c, err c) - ∑ c, qc c • vBar c := by
        rw [Finset.sum_add_distrib]
      _ = (∑ c, pc c • vBar c - ∑ c, qc c • vBar c) + ∑ c, err c := by
        abel
      _ = (∑ c, (pc c • vBar c - qc c • vBar c)) + ∑ c, err c := by
        rw [(Finset.sum_sub_distrib (s := univ)
          (f := fun c => pc c • vBar c) (g := fun c => qc c • vBar c)).symm]
      _ = ∑ c, ((pc c - qc c) • vBar c + err c) := by
        rw [← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro c _
        rw [sub_smul]
  have htv : tvDist pc qc ≤ Real.tanh (R * ρ / 2) :=
    kv_log_biased_merging_tv_bound hR hρ hkey hsurj q hq
  have htv_sum : (∑ c, |pc c - qc c|) = 2 * tvDist pc qc := by
    unfold tvDist
    ring
  calc
    ‖(∑ i, p i • v i) - (∑ c, qc c • vBar c)‖
        = ‖∑ c, ((pc c - qc c) • vBar c + err c)‖ := by rw [hdiff]
    _ ≤ ∑ c, ‖((pc c - qc c) • vBar c + err c)‖ := norm_sum_le _ _
    _ ≤ ∑ c, (|pc c - qc c| * M + pc c * ρv) := by
      apply Finset.sum_le_sum
      intro c _
      calc
        ‖((pc c - qc c) • vBar c + err c)‖
            ≤ ‖(pc c - qc c) • vBar c‖ + ‖err c‖ := norm_add_le _ _
        _ = |pc c - qc c| * ‖vBar c‖ + ‖err c‖ := by
          rw [norm_smul, Real.norm_eq_abs]
        _ ≤ |pc c - qc c| * M + pc c * ρv :=
          add_le_add
            (mul_le_mul_of_nonneg_left (hvBar c) (abs_nonneg _))
            (herr c)
    _ = M * (∑ c, |pc c - qc c|) + ρv * (∑ c, pc c) := by
      rw [Finset.sum_add_distrib,
        ← Finset.sum_mul univ (fun c => |pc c - qc c|) M,
        ← Finset.sum_mul univ (fun c => pc c) ρv]
      ring
    _ = M * (2 * tvDist pc qc) + ρv := by rw [htv_sum, hpc_sum]; ring
    _ ≤ M * (2 * Real.tanh (R * ρ / 2)) + ρv := by
      gcongr
    _ = 2 * M * Real.tanh (R * ρ / 2) + ρv := by ring

/-- The output bound is invariant to a common shift of values: both attention
weight vectors sum to one, so centering values around any `v0` only changes the
quantity `M` that bounds the representatives. -/
theorem kv_log_biased_merging_output_bound_centered
    {k : Fin T → EuclideanSpace ℝ (Fin d)}
    {assign : Fin T → Fin B} {kBar : Fin B → EuclideanSpace ℝ (Fin d)}
    {v : Fin T → EuclideanSpace ℝ (Fin d)} {vBar : Fin B → EuclideanSpace ℝ (Fin d)}
    {R ρ ρv M : ℝ} (hR : 0 ≤ R) (hρ : 0 ≤ ρ) (hM : 0 ≤ M)
    (hkey : ∀ i, ‖k i - kBar (assign i)‖ ≤ ρ)
    (hsurj : Function.Surjective assign)
    (v0 : EuclideanSpace ℝ (Fin d))
    (hvBar : ∀ c, ‖vBar c - v0‖ ≤ M)
    (hvclose : ∀ i, ‖v i - vBar (assign i)‖ ≤ ρv)
    (q : EuclideanSpace ℝ (Fin d)) (hq : ‖q‖ ≤ R) :
    ‖(∑ i, softmaxDist (fun i => Real.exp (inner ℝ q (k i))) i • v i) -
      (∑ c, softmaxDist (wMerged kBar assign q) c • vBar c)‖ ≤
      2 * M * Real.tanh (R * ρ / 2) + ρv := by
  let v' : Fin T → EuclideanSpace ℝ (Fin d) := fun i => v i - v0
  let vBar' : Fin B → EuclideanSpace ℝ (Fin d) := fun c => vBar c - v0
  have hshift :
      (∑ i, softmaxDist (fun i => Real.exp (inner ℝ q (k i))) i • v' i) -
        (∑ c, softmaxDist (wMerged kBar assign q) c • vBar' c) =
      (∑ i, softmaxDist (fun i => Real.exp (inner ℝ q (k i))) i • v i) -
        (∑ c, softmaxDist (wMerged kBar assign q) c • vBar c) := by
    have hp : (∑ i, softmaxDist (fun i => Real.exp (inner ℝ q (k i))) i) = 1 :=
      softmaxDist_sum (fun i => Real.exp_pos _)
    have hqsum : (∑ c, softmaxDist (wMerged kBar assign q) c) = 1 :=
      softmaxDist_sum (fun c => wMerged_pos q c)
    have hpv :
        (∑ i, softmaxDist (fun i => Real.exp (inner ℝ q (k i))) i • v0) = v0 := by
      rw [← Finset.sum_smul, hp, one_smul]
    have hqv :
        (∑ c, softmaxDist (wMerged kBar assign q) c • v0) = v0 := by
      rw [← Finset.sum_smul, hqsum, one_smul]
    simp [v', vBar', smul_sub, Finset.sum_sub_distrib, hpv, hqv]
  have h := kv_log_biased_merging_output_bound
    (k := k) (assign := assign) (kBar := kBar) (v := v') (vBar := vBar')
    (R := R) (ρ := ρ) (ρv := ρv) (M := M)
    hR hρ hM hkey hsurj (fun c => hvBar c)
    (fun i => by simpa [v', vBar'] using hvclose i) q hq
  rwa [hshift] at h

end Merging

end TauGap
