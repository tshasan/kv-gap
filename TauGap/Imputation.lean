import TauGap.Birkhoff
import TauGap.Adversary

/-!
# TauGap.Imputation

Which *output* should a summary-only certifier return, and how far is it from the best
possible one?

**Abstract setting (any summary class).**  `T` is the twin set: all instances that are
consistent with the summaries and agree with the true instance on everything fetched.
`full K` is the exact output distribution of instance `K`.  For a candidate output `Q`,
the *certified error* `certErr full T Q` is the worst total-variation error of `Q` over
the twins; the twin set's TV *diameter* is `twinDiam full T`, and its TV *radius*
(the least error any output can certify) is `twinRadius full T = inf_Q certErr Q`.

* `twin_output_tv_le_two_mul` (explicit form): if some output `Q` is within `r` of
  every twin, then any twin's own output `full K₀` is within `2 r` of every twin.
* `twin_output_two_optimal`: for a twin `K₀ ∈ T` and bounded TV on `T`,
  `twinRadius ≤ certErr (full K₀) ≤ twinDiam ≤ 2 * twinRadius`, and
  `certErr (full K₀) ≤ 2 * certErr Q` for every output `Q`.

This is the classical fact of information-based complexity that an *interpolatory*
algorithm (one that returns the exact answer of some instance consistent with the
information) has error at most the diameter of information, hence at most twice the
radius (Traub, Wasilkowski and Woźniakowski, *Information-Based Complexity*, 1988).
It is stated here for softmax attention.

**Ball summaries, centroid imputation.**  Keys `K : Fin n → Vec d` are grouped into
blocks by `b`, each block summarized by a representative `c j`, a radius `ρ j` and its
count (`BallClass`).  After fetching the blocks `S`:
* `imputeKeys` keeps the fetched keys and replaces each unfetched key by its block's
  representative; `imputed` is the softmax at temperature `τ` of those keys.  By
  `imputed_apply_fetched`, `imputed_apply_unfetched`, `imputed_normalizer` this is the
  output in which each unfetched block `j` contributes total weight
  `count_j * exp (⟨q, c_j⟩ / τ)` (the estimation zone of RetroInfer, arXiv 2505.02922).
* `imputeKeys_mem_ballTwins`: with `ρ ≥ 0`, the imputed key array is itself a twin, so
  `imputation_two_optimal`: at **every** temperature `τ` the imputed output's certified
  error is at most twice the twin radius.
* Certificates: `imputed_tv_le_tanh` (Birkhoff form): if every unfetched radius is at
  most `r`, each twin is within `tanh (‖q‖ r / (2τ))` of the imputed output.
  `imputed_tv_le_mass` (mass-aware form): with `a = ‖q‖ r / τ`, `Z_S` the fetched mass
  and `U_c = ∑_{j ∉ S} count_j exp (⟨q,c_j⟩/τ)` the imputed unfetched mass, each twin is
  within `(e^a - 1) U_c / (Z_S + e^{-a} U_c)`.  Both are computable from the fetched
  keys and the summaries alone; `imputation_certErr_le_tanh` and
  `imputation_certErr_le_mass` bound the certified error.
* Separation: `sparseOut_ne_attn`: the renormalized sparse output puts mass `0` on
  every unfetched token, so as soon as some unfetched block is nonempty it is not the
  softmax output of *any* key array, in particular not a twin's output.
  `sparse_over_imputation_unbounded`: on a two-token instance, for every `M > 0` there
  is a radius `ρ > 0` at which the sparse output's certified error is at least `1/2`
  while `M` times the imputed output's certified error is at most `1/2`.  Only
  `‖q‖ ρ / τ` enters, so this is the same as letting `τ → ∞` at fixed `ρ`.
-/

noncomputable section

namespace TauGap.Imputation

open Finset
open scoped BigOperators
open TauGap.MassStop

/-! ## Total variation: symmetry, triangle inequality, bounds -/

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

theorem tvDist_softmaxDist_le_one [Nonempty ι] {w w' : ι → ℝ} (hw : ∀ i, 0 < w i)
    (hw' : ∀ i, 0 < w' i) : tvDist (softmaxDist w) (softmaxDist w') ≤ 1 := by
  unfold tvDist
  have h : ∑ i, |softmaxDist w i - softmaxDist w' i| ≤
      ∑ i, (softmaxDist w i + softmaxDist w' i) := by
    refine Finset.sum_le_sum fun i _ => ?_
    have h1 := softmaxDist_pos hw i
    have h2 := softmaxDist_pos hw' i
    rw [abs_le]
    constructor <;> linarith
  rw [Finset.sum_add_distrib, softmaxDist_sum hw, softmaxDist_sum hw'] at h
  linarith

/-- **TV of normalized weights by the `ℓ¹` weight change.**  For positive weights,
`TV(softmax w, softmax w') ≤ (∑ |w i - w' i|) / ∑ w`. -/
theorem tvDist_softmaxDist_le_sum_abs_div [Nonempty ι] {w w' : ι → ℝ}
    (hw : ∀ i, 0 < w i) (hw' : ∀ i, 0 < w' i) :
    tvDist (softmaxDist w) (softmaxDist w') ≤ (∑ i, |w i - w' i|) / ∑ i, w i := by
  have hW : 0 < ∑ i, w i := Finset.sum_pos (fun i _ => hw i) Finset.univ_nonempty
  have hW' : 0 < ∑ i, w' i := Finset.sum_pos (fun i _ => hw' i) Finset.univ_nonempty
  set W := ∑ i, w i with hWdef
  set W' := ∑ i, w' i with hW'def
  have hpt : ∀ i, |softmaxDist w i - softmaxDist w' i| ≤
      |w i - w' i| / W + w' i * |W' - W| / (W * W') := by
    intro i
    have hid : softmaxDist w i - softmaxDist w' i =
        (w i - w' i) / W + w' i * (W' - W) / (W * W') := by
      unfold softmaxDist
      rw [← hWdef, ← hW'def]
      field_simp
      ring
    rw [hid]
    refine (abs_add_le _ _).trans (le_of_eq ?_)
    rw [abs_div, abs_of_pos hW, abs_div, abs_mul, abs_of_pos (hw' i),
      abs_of_pos (mul_pos hW hW')]
  have hsum : ∑ i, |softmaxDist w i - softmaxDist w' i| ≤
      (∑ i, |w i - w' i|) / W + |W' - W| / W := by
    calc ∑ i, |softmaxDist w i - softmaxDist w' i|
        ≤ ∑ i, (|w i - w' i| / W + w' i * |W' - W| / (W * W')) :=
          Finset.sum_le_sum fun i _ => hpt i
      _ = (∑ i, |w i - w' i|) / W + (∑ i, w' i) * |W' - W| / (W * W') := by
          simp only [Finset.sum_add_distrib, Finset.sum_div, Finset.sum_mul]
      _ = (∑ i, |w i - w' i|) / W + |W' - W| / W := by
          rw [← hW'def]
          congr 1
          field_simp
  have hdiff : |W' - W| ≤ ∑ i, |w i - w' i| := by
    have : W' - W = ∑ i, (w' i - w i) := by
      rw [Finset.sum_sub_distrib]
    rw [this]
    exact (Finset.abs_sum_le_sum_abs _ _).trans
      (le_of_eq (Finset.sum_congr rfl fun i _ => abs_sub_comm _ _))
  have h2 : |W' - W| / W ≤ (∑ i, |w i - w' i|) / W :=
    div_le_div_of_nonneg_right hdiff hW.le
  unfold tvDist
  linarith

/-- **Mass-aware ratio bound.**  Positive weights `w, w'` that agree on a set `F` and
whose ratio lies in `[e^{-a}, e^{a}]` off `F` (`a ≥ 0`) satisfy
`TV(softmax w, softmax w') ≤ (e^a - 1) U / (Z + e^{-a} U)`, where `Z = ∑_{F} w'` and
`U = ∑_{Fᶜ} w'`. -/
theorem tvDist_le_mass_of_ratio [Nonempty ι] [DecidableEq ι] {w w' : ι → ℝ}
    (hw : ∀ i, 0 < w i) (hw' : ∀ i, 0 < w' i) {F : Finset ι} {a : ℝ} (ha : 0 ≤ a)
    (hF : ∀ i ∈ F, w i = w' i) (hlo : ∀ i ∉ F, Real.exp (-a) * w' i ≤ w i)
    (hhi : ∀ i ∉ F, w i ≤ Real.exp a * w' i) :
    tvDist (softmaxDist w) (softmaxDist w') ≤
      (Real.exp a - 1) * (∑ i ∈ Fᶜ, w' i) /
        (∑ i ∈ F, w' i + Real.exp (-a) * ∑ i ∈ Fᶜ, w' i) := by
  have hcosh : 2 ≤ Real.exp a + Real.exp (-a) := by
    have h1 := Real.one_le_cosh a
    rw [Real.cosh_eq] at h1
    linarith
  have hea : 1 ≤ Real.exp a := Real.one_le_exp ha
  have hena : Real.exp (-a) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hena0 : 0 < Real.exp (-a) := Real.exp_pos _
  -- numerator
  have hnum : ∑ i, |w i - w' i| ≤ (Real.exp a - 1) * ∑ i ∈ Fᶜ, w' i := by
    rw [← Finset.sum_add_sum_compl F (fun i => |w i - w' i|)]
    have h0 : ∑ i ∈ F, |w i - w' i| = 0 :=
      Finset.sum_eq_zero fun i hi => by rw [hF i hi, sub_self, abs_zero]
    rw [h0, zero_add, Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    have hi' : i ∉ F := by simpa using hi
    have hl := hlo i hi'
    have hh := hhi i hi'
    have hwi := hw' i
    rw [abs_le]
    constructor
    · nlinarith
    · nlinarith
  -- denominator
  have hden : ∑ i ∈ F, w' i + Real.exp (-a) * ∑ i ∈ Fᶜ, w' i ≤ ∑ i, w i := by
    rw [← Finset.sum_add_sum_compl F w]
    have hFeq : ∑ i ∈ F, w i = ∑ i ∈ F, w' i := Finset.sum_congr rfl hF
    rw [hFeq, Finset.mul_sum]
    have : ∑ i ∈ Fᶜ, Real.exp (-a) * w' i ≤ ∑ i ∈ Fᶜ, w i :=
      Finset.sum_le_sum fun i hi => hlo i (by simpa using hi)
    linarith
  have hZ : 0 ≤ ∑ i ∈ F, w' i := Finset.sum_nonneg fun i _ => (hw' i).le
  have hU : 0 ≤ ∑ i ∈ Fᶜ, w' i := Finset.sum_nonneg fun i _ => (hw' i).le
  have hpos : 0 < ∑ i ∈ F, w' i + Real.exp (-a) * ∑ i ∈ Fᶜ, w' i := by
    have htot : 0 < ∑ i ∈ F, w' i + ∑ i ∈ Fᶜ, w' i := by
      rw [Finset.sum_add_sum_compl]
      exact Finset.sum_pos (fun i _ => hw' i) Finset.univ_nonempty
    have : Real.exp (-a) * (∑ i ∈ F, w' i + ∑ i ∈ Fᶜ, w' i) ≤
        ∑ i ∈ F, w' i + Real.exp (-a) * ∑ i ∈ Fᶜ, w' i := by nlinarith
    have : 0 < Real.exp (-a) * (∑ i ∈ F, w' i + ∑ i ∈ Fᶜ, w' i) := mul_pos hena0 htot
    linarith
  have hW : 0 < ∑ i, w i := Finset.sum_pos (fun i _ => hw i) Finset.univ_nonempty
  calc tvDist (softmaxDist w) (softmaxDist w')
      ≤ (∑ i, |w i - w' i|) / ∑ i, w i := tvDist_softmaxDist_le_sum_abs_div hw hw'
    _ ≤ (Real.exp a - 1) * (∑ i ∈ Fᶜ, w' i) / ∑ i, w i :=
        div_le_div_of_nonneg_right hnum hW.le
    _ ≤ (Real.exp a - 1) * (∑ i ∈ Fᶜ, w' i) /
          (∑ i ∈ F, w' i + Real.exp (-a) * ∑ i ∈ Fᶜ, w' i) :=
        div_le_div_of_nonneg_left (mul_nonneg (by linarith) hU) hpos hden

end TV

/-! ## Abstract setting: certified error, twin diameter, twin radius -/

section Abstract

variable {ι X : Type*} [Fintype ι]

/-- **Certified error** of the output `Q` on the twin set `T`: the worst total-variation
distance from `Q` to the exact output of a twin. -/
def certErr (full : X → ι → ℝ) (T : Set X) (Q : ι → ℝ) : ℝ :=
  sSup ((fun K => tvDist (full K) Q) '' T)

/-- TV **diameter** of the twin set: the largest distance between two twins' outputs. -/
def twinDiam (full : X → ι → ℝ) (T : Set X) : ℝ :=
  sSup ((fun KK : X × X => tvDist (full KK.1) (full KK.2)) '' (T ×ˢ T))

/-- TV **radius** of the twin set: the least certified error over all outputs. -/
def twinRadius (full : X → ι → ℝ) (T : Set X) : ℝ :=
  sInf (Set.range (certErr full T))

variable {full : X → ι → ℝ} {T : Set X} {B : ℝ}

theorem certErr_bddAbove (hT : T.Nonempty)
    (hB : ∀ K₁ ∈ T, ∀ K₂ ∈ T, tvDist (full K₁) (full K₂) ≤ B) (Q : ι → ℝ) :
    BddAbove ((fun K' => tvDist (full K') Q) '' T) := by
  obtain ⟨K, hK⟩ := hT
  refine ⟨B + tvDist (full K) Q, ?_⟩
  rintro _ ⟨K', hK', rfl⟩
  exact (tvDist_triangle (full K') (full K) Q).trans (add_le_add_right (hB K' hK' K hK) _)

theorem tv_le_certErr (hT : T.Nonempty)
    (hB : ∀ K₁ ∈ T, ∀ K₂ ∈ T, tvDist (full K₁) (full K₂) ≤ B) (Q : ι → ℝ) {K' : X}
    (hK' : K' ∈ T) : tvDist (full K') Q ≤ certErr full T Q :=
  le_csSup (certErr_bddAbove hT hB Q) ⟨K', hK', rfl⟩

theorem certErr_le_of (hT : T.Nonempty) {Q : ι → ℝ} {r : ℝ}
    (h : ∀ K' ∈ T, tvDist (full K') Q ≤ r) : certErr full T Q ≤ r := by
  obtain ⟨K, hK⟩ := hT
  refine csSup_le ⟨_, K, hK, rfl⟩ ?_
  rintro _ ⟨K', hK', rfl⟩
  exact h K' hK'

theorem certErr_nonneg (hT : T.Nonempty)
    (hB : ∀ K₁ ∈ T, ∀ K₂ ∈ T, tvDist (full K₁) (full K₂) ≤ B) (Q : ι → ℝ) :
    0 ≤ certErr full T Q := by
  obtain ⟨K, hK⟩ := hT
  exact (tvDist_nonneg _ _).trans (tv_le_certErr ⟨K, hK⟩ hB Q hK)

/-- **Interpolatory outputs, explicit form.**  If an output `Q` is within `r` of every
twin, then the exact output of any twin `K₀` is within `2 r` of every twin. -/
theorem twin_output_tv_le_two_mul {K₀ : X} (hK₀ : K₀ ∈ T) {Q : ι → ℝ} {r : ℝ}
    (h : ∀ K' ∈ T, tvDist (full K') Q ≤ r) :
    ∀ K' ∈ T, tvDist (full K') (full K₀) ≤ 2 * r := by
  intro K' hK'
  calc tvDist (full K') (full K₀) ≤ tvDist (full K') Q + tvDist Q (full K₀) :=
        tvDist_triangle _ _ _
    _ = tvDist (full K') Q + tvDist (full K₀) Q := by rw [tvDist_comm Q]
    _ ≤ r + r := add_le_add (h K' hK') (h K₀ hK₀)
    _ = 2 * r := by ring

theorem twinDiam_bddAbove (hB : ∀ K₁ ∈ T, ∀ K₂ ∈ T, tvDist (full K₁) (full K₂) ≤ B) :
    BddAbove ((fun KK : X × X => tvDist (full KK.1) (full KK.2)) '' (T ×ˢ T)) := by
  refine ⟨B, ?_⟩
  rintro _ ⟨⟨K₁, K₂⟩, ⟨h₁, h₂⟩, rfl⟩
  exact hB K₁ h₁ K₂ h₂

/-- A twin's own output certifies at most the diameter. -/
theorem certErr_twin_le_twinDiam
    (hB : ∀ K₁ ∈ T, ∀ K₂ ∈ T, tvDist (full K₁) (full K₂) ≤ B) {K₀ : X} (hK₀ : K₀ ∈ T) :
    certErr full T (full K₀) ≤ twinDiam full T :=
  certErr_le_of ⟨K₀, hK₀⟩ fun K' hK' =>
    le_csSup (twinDiam_bddAbove hB) ⟨(K', K₀), ⟨hK', hK₀⟩, rfl⟩

/-- The diameter is at most twice the certified error of *any* output. -/
theorem twinDiam_le_two_mul_certErr (hT : T.Nonempty)
    (hB : ∀ K₁ ∈ T, ∀ K₂ ∈ T, tvDist (full K₁) (full K₂) ≤ B) (Q : ι → ℝ) :
    twinDiam full T ≤ 2 * certErr full T Q := by
  obtain ⟨K, hK⟩ := hT
  refine csSup_le ⟨_, (K, K), ⟨hK, hK⟩, rfl⟩ ?_
  rintro _ ⟨⟨K₁, K₂⟩, ⟨h₁, h₂⟩, rfl⟩
  exact twin_output_tv_le_two_mul h₂ (fun K' hK' => tv_le_certErr ⟨K, hK⟩ hB Q hK') K₁ h₁

theorem twinRadius_le_certErr (hT : T.Nonempty)
    (hB : ∀ K₁ ∈ T, ∀ K₂ ∈ T, tvDist (full K₁) (full K₂) ≤ B) (Q : ι → ℝ) :
    twinRadius full T ≤ certErr full T Q :=
  csInf_le ⟨0, by rintro _ ⟨Q', rfl⟩; exact certErr_nonneg hT hB Q'⟩ ⟨Q, rfl⟩

theorem twinDiam_le_two_mul_twinRadius (hT : T.Nonempty)
    (hB : ∀ K₁ ∈ T, ∀ K₂ ∈ T, tvDist (full K₁) (full K₂) ≤ B) :
    twinDiam full T ≤ 2 * twinRadius full T := by
  have : twinDiam full T / 2 ≤ twinRadius full T := by
    refine le_csInf (Set.range_nonempty _) ?_
    rintro _ ⟨Q, rfl⟩
    have := twinDiam_le_two_mul_certErr hT hB Q
    linarith
  linarith

/-- **A twin's own output is 2-optimal** (interpolatory algorithms, IBC).  For any twin
set with TV bounded by `B` and any twin `K₀`:
`twinRadius ≤ certErr (full K₀) ≤ twinDiam ≤ 2 * twinRadius`, and the certified error
of `full K₀` is at most twice that of every output `Q`. -/
theorem twin_output_two_optimal
    (hB : ∀ K₁ ∈ T, ∀ K₂ ∈ T, tvDist (full K₁) (full K₂) ≤ B) {K₀ : X} (hK₀ : K₀ ∈ T) :
    twinRadius full T ≤ certErr full T (full K₀) ∧
      certErr full T (full K₀) ≤ twinDiam full T ∧
      twinDiam full T ≤ 2 * twinRadius full T ∧
      ∀ Q : ι → ℝ, certErr full T (full K₀) ≤ 2 * certErr full T Q :=
  ⟨twinRadius_le_certErr ⟨K₀, hK₀⟩ hB _, certErr_twin_le_twinDiam hB hK₀,
    twinDiam_le_two_mul_twinRadius ⟨K₀, hK₀⟩ hB,
    fun Q => (certErr_twin_le_twinDiam hB hK₀).trans
      (twinDiam_le_two_mul_certErr ⟨K₀, hK₀⟩ hB Q)⟩

end Abstract

/-! ## Ball summaries and centroid imputation -/

section Ball

variable {n k d : ℕ}

/-- Full softmax attention at temperature `τ`: weights `exp (⟨q, K i⟩ / τ)`. -/
def attn (q : Vec d) (τ : ℝ) (K : Fin n → Vec d) : Fin n → ℝ :=
  softmaxDist fun i => Real.exp (score q K i / τ)

theorem attn_eq_softmaxT (q : Vec d) (τ : ℝ) (K : Fin n → Vec d) :
    attn q τ K = softmaxT τ (score q K) := rfl

/-- The twins of `K` at fetched blocks `S` for ball summaries: key arrays of the ball
class that agree with `K` on the fetched blocks. -/
def ballTwins (b : Fin n → Fin k) (c : Fin k → Vec d) (ρ : Fin k → ℝ) (K : Fin n → Vec d)
    (S : Finset (Fin k)) : Set (Fin n → Vec d) :=
  {K' | BallClass b c ρ K' ∧ AgreeOnFetched b K K' S}

theorem ballTwins_eq_twins (b : Fin n → Fin k) (c : Fin k → Vec d) (ρ : Fin k → ℝ)
    (K : Fin n → Vec d) (S : Finset (Fin k)) :
    ballTwins b c ρ K S =
      Adversary.twins (BallClass b c ρ) (fun K K' S => AgreeOnFetched b K K' S) K S := rfl

theorem self_mem_ballTwins {b : Fin n → Fin k} {c : Fin k → Vec d} {ρ : Fin k → ℝ}
    {K : Fin n → Vec d} (hK : BallClass b c ρ K) (S : Finset (Fin k)) :
    K ∈ ballTwins b c ρ K S :=
  ⟨hK, fun _ _ => rfl⟩

/-- Centroid-imputed keys: fetched keys kept, each unfetched key replaced by its block
representative. -/
def imputeKeys (b : Fin n → Fin k) (c : Fin k → Vec d) (K : Fin n → Vec d)
    (S : Finset (Fin k)) : Fin n → Vec d :=
  fun i => if b i ∈ S then K i else c (b i)

/-- The centroid-imputed output: softmax at temperature `τ` of the imputed keys. -/
def imputed (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (K : Fin n → Vec d) (S : Finset (Fin k)) : Fin n → ℝ :=
  attn q τ (imputeKeys b c K S)

/-- The renormalized sparse output over the fetched tokens, at temperature `τ`. -/
def sparseOut (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (K : Fin n → Vec d)
    (S : Finset (Fin k)) : Fin n → ℝ :=
  sparseSoftmax (fun i => score q K i / τ) (tok b S)

/-- Exact fetched mass `Z_S = ∑_{b i ∈ S} exp (⟨q, K i⟩ / τ)`. -/
def fetchedZ (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (K : Fin n → Vec d)
    (S : Finset (Fin k)) : ℝ :=
  ∑ i ∈ tok b S, Real.exp (score q K i / τ)

/-- Imputed unfetched mass `U_c = ∑_{j ∉ S} count_j * exp (⟨q, c_j⟩ / τ)`. -/
def imputedU (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (S : Finset (Fin k)) : ℝ :=
  ∑ j ∈ Sᶜ, (blockCount b j : ℝ) * Real.exp (inner ℝ q (c j) / τ)

/-- **The imputed key array is a twin** (ball class with `ρ ≥ 0`). -/
theorem imputeKeys_mem_ballTwins {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d} (hK : BallClass b c ρ K)
    (S : Finset (Fin k)) : imputeKeys b c K S ∈ ballTwins b c ρ K S := by
  constructor
  · intro i
    by_cases hi : b i ∈ S
    · simpa [imputeKeys, hi] using hK i
    · simpa [imputeKeys, hi] using hρ (b i)
  · intro i hi
    simp [imputeKeys, hi]

/-- Sum over the unfetched tokens, grouped by unfetched block. -/
private theorem sum_compl_tok_fiberwise' (b : Fin n → Fin k) (S : Finset (Fin k))
    (f : Fin n → ℝ) :
    ∑ i ∈ (tok b S)ᶜ, f i = ∑ j ∈ Sᶜ, ∑ i ∈ univ.filter (fun i => b i = j), f i := by
  rw [← Finset.sum_fiberwise_of_maps_to (s := (tok b S)ᶜ) (t := Sᶜ) (g := b)
    (fun i hi => by simpa [mem_tok] using hi)]
  refine Finset.sum_congr rfl fun j hj => ?_
  refine Finset.sum_congr ?_ fun _ _ => rfl
  ext i
  simp only [Finset.mem_filter, Finset.mem_compl, mem_tok, Finset.mem_univ, true_and]
  constructor
  · exact fun h => h.2
  · intro h
    exact ⟨by rw [h]; simpa using hj, h⟩

theorem imputed_fetched_sum (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (K : Fin n → Vec d) (S : Finset (Fin k)) :
    ∑ i ∈ tok b S, Real.exp (score q (imputeKeys b c K S) i / τ) = fetchedZ q τ b K S := by
  refine Finset.sum_congr rfl fun i hi => ?_
  simp [score, imputeKeys, mem_tok.mp hi]

theorem imputed_unfetched_sum (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (K : Fin n → Vec d) (S : Finset (Fin k)) :
    ∑ i ∈ (tok b S)ᶜ, Real.exp (score q (imputeKeys b c K S) i / τ) =
      imputedU q τ b c S := by
  rw [sum_compl_tok_fiberwise', imputedU]
  refine Finset.sum_congr rfl fun j hj => ?_
  have hjS : j ∉ S := by simpa using hj
  have hterm : ∀ i ∈ univ.filter (fun i => b i = j),
      Real.exp (score q (imputeKeys b c K S) i / τ) = Real.exp (inner ℝ q (c j) / τ) := by
    intro i hi
    have hbi : b i = j := (Finset.mem_filter.mp hi).2
    simp [score, imputeKeys, hbi, hjS]
  rw [Finset.sum_congr rfl hterm, Finset.sum_const, nsmul_eq_mul, blockCount]

/-- The imputed normalizer is `Z_S + ∑_{j ∉ S} count_j exp (⟨q,c_j⟩/τ)`. -/
theorem imputed_normalizer (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (K : Fin n → Vec d) (S : Finset (Fin k)) :
    ∑ i, Real.exp (score q (imputeKeys b c K S) i / τ) =
      fetchedZ q τ b K S + imputedU q τ b c S := by
  rw [← Finset.sum_add_sum_compl (tok b S), imputed_fetched_sum, imputed_unfetched_sum]

theorem imputed_apply_fetched (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (K : Fin n → Vec d) (S : Finset (Fin k)) {i : Fin n} (hi : b i ∈ S) :
    imputed q τ b c K S i =
      Real.exp (score q K i / τ) / (fetchedZ q τ b K S + imputedU q τ b c S) := by
  unfold imputed attn softmaxDist
  rw [imputed_normalizer]
  simp [score, imputeKeys, hi]

theorem imputed_apply_unfetched (q : Vec d) (τ : ℝ) (b : Fin n → Fin k)
    (c : Fin k → Vec d) (K : Fin n → Vec d) (S : Finset (Fin k)) {i : Fin n}
    (hi : b i ∉ S) :
    imputed q τ b c K S i =
      Real.exp (inner ℝ q (c (b i)) / τ) / (fetchedZ q τ b K S + imputedU q τ b c S) := by
  unfold imputed attn softmaxDist
  rw [imputed_normalizer]
  simp [score, imputeKeys, hi]

theorem tvDist_attn_le_one (q : Vec d) (τ : ℝ) (K K' : Fin n → Vec d) :
    tvDist (attn q τ K) (attn q τ K') ≤ 1 := by
  rcases isEmpty_or_nonempty (Fin n) with h | h
  · simp [tvDist]
  · exact tvDist_softmaxDist_le_one (fun _ => Real.exp_pos _) (fun _ => Real.exp_pos _)

/-- **Centroid imputation is 2-optimal at every temperature.**  For ball summaries with
`ρ ≥ 0` and any key array `K` of the class, the imputed output's certified error over
the twins of `K` at `S` satisfies
`radius ≤ certErr imputed ≤ diameter ≤ 2 * radius`, and it is at most twice the
certified error of every output `Q`.  No hypothesis on `τ`. -/
theorem imputation_two_optimal {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d} (hK : BallClass b c ρ K)
    (q : Vec d) (τ : ℝ) (S : Finset (Fin k)) :
    twinRadius (attn q τ) (ballTwins b c ρ K S) ≤
        certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ∧
      certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
        twinDiam (attn q τ) (ballTwins b c ρ K S) ∧
      twinDiam (attn q τ) (ballTwins b c ρ K S) ≤
        2 * twinRadius (attn q τ) (ballTwins b c ρ K S) ∧
      ∀ Q : Fin n → ℝ, certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
        2 * certErr (attn q τ) (ballTwins b c ρ K S) Q :=
  twin_output_two_optimal (B := 1) (fun K₁ _ K₂ _ => tvDist_attn_le_one q τ K₁ K₂)
    (imputeKeys_mem_ballTwins hρ hK S)

/-! ### Certificates for the imputed output -/

/-- On a twin, each logit differs from its imputed logit by at most `‖q‖ r`, where `r`
bounds the unfetched radii (fetched logits are equal). -/
theorem score_sub_imputed_le {b : Fin n → Fin k} {c : Fin k → Vec d} {ρ : Fin k → ℝ}
    {K K' : Fin n → Vec d} {S : Finset (Fin k)} (hK' : K' ∈ ballTwins b c ρ K S)
    (q : Vec d) {r : ℝ} (hr0 : 0 ≤ r) (hr : ∀ j ∉ S, ρ j ≤ r) (i : Fin n) :
    |score q K' i - score q (imputeKeys b c K S) i| ≤ ‖q‖ * r := by
  by_cases hi : b i ∈ S
  · simp only [score, imputeKeys, hi, if_true]
    rw [hK'.2 i hi, sub_self, abs_zero]
    positivity
  · simp only [score, imputeKeys, hi, if_false]
    rw [← inner_sub_right]
    calc |inner ℝ q (K' i - c (b i))| ≤ ‖q‖ * ‖K' i - c (b i)‖ := abs_real_inner_le_norm _ _
      _ ≤ ‖q‖ * r :=
          mul_le_mul_of_nonneg_left ((hK'.1 i).trans (hr _ hi)) (norm_nonneg _)

/-- **Birkhoff certificate for imputation.**  If every unfetched block has radius at most
`r` (`r ≥ 0`) and `τ > 0`, every twin's attention is within
`tanh (‖q‖ r / (2τ))` of the imputed output. -/
theorem imputed_tv_le_tanh (hn : 0 < n) {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} {K K' : Fin n → Vec d} {S : Finset (Fin k)}
    (hK' : K' ∈ ballTwins b c ρ K S) (q : Vec d) {τ : ℝ} (hτ : 0 < τ) {r : ℝ}
    (hr0 : 0 ≤ r) (hr : ∀ j ∉ S, ρ j ≤ r) :
    tvDist (attn q τ K') (imputed q τ b c K S) ≤ Real.tanh (‖q‖ * r / (2 * τ)) := by
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  show tvDist (softmaxT τ (score q K')) (softmaxT τ (score q (imputeKeys b c K S))) ≤ _
  exact softmaxT_tvDist_le_tanh_of_abs_le hτ (score_sub_imputed_le hK' q hr0 hr)

private theorem exp_div_bounds {x y δ τ : ℝ} (hτ : 0 < τ) (h : |x - y| ≤ δ) :
    Real.exp (-(δ / τ)) * Real.exp (y / τ) ≤ Real.exp (x / τ) ∧
      Real.exp (x / τ) ≤ Real.exp (δ / τ) * Real.exp (y / τ) := by
  obtain ⟨h1, h2⟩ := abs_le.mp h
  constructor
  · rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    rw [show -(δ / τ) + y / τ = (y - δ) / τ by ring]
    exact div_le_div_of_nonneg_right (by linarith) hτ.le
  · rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    rw [show δ / τ + y / τ = (y + δ) / τ by ring]
    exact div_le_div_of_nonneg_right (by linarith) hτ.le

/-- **Mass-aware certificate for imputation.**  With `a = ‖q‖ r / τ`, where `r ≥ 0`
bounds every unfetched radius and `τ > 0`, every twin's attention is within
`(e^a - 1) U_c / (Z_S + e^{-a} U_c)` of the imputed output, where `Z_S` is the exact
fetched mass and `U_c = ∑_{j ∉ S} count_j exp (⟨q,c_j⟩/τ)`.  This is small when the
imputed unfetched mass is small relative to the fetched mass *or* when `a` is small. -/
theorem imputed_tv_le_mass (hn : 0 < n) {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} {K K' : Fin n → Vec d} {S : Finset (Fin k)}
    (hK' : K' ∈ ballTwins b c ρ K S) (q : Vec d) {τ : ℝ} (hτ : 0 < τ) {r : ℝ}
    (hr0 : 0 ≤ r) (hr : ∀ j ∉ S, ρ j ≤ r) :
    tvDist (attn q τ K') (imputed q τ b c K S) ≤
      (Real.exp (‖q‖ * r / τ) - 1) * imputedU q τ b c S /
        (fetchedZ q τ b K S + Real.exp (-(‖q‖ * r / τ)) * imputedU q τ b c S) := by
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hb := fun i => exp_div_bounds hτ (score_sub_imputed_le hK' q hr0 hr i)
  have h := tvDist_le_mass_of_ratio (w := fun i => Real.exp (score q K' i / τ))
    (w' := fun i => Real.exp (score q (imputeKeys b c K S) i / τ))
    (fun _ => Real.exp_pos _) (fun _ => Real.exp_pos _) (F := tok b S)
    (a := ‖q‖ * r / τ) (div_nonneg (mul_nonneg (norm_nonneg _) hr0) hτ.le)
    (fun i hi => by
      have hbi := mem_tok.mp hi
      simp [score, imputeKeys, hbi, hK'.2 i hbi])
    (fun i _ => (hb i).1) (fun i _ => (hb i).2)
  rw [imputed_fetched_sum, imputed_unfetched_sum] at h
  exact h

/-- Certified error of the imputed output, Birkhoff form. -/
theorem imputation_certErr_le_tanh (hn : 0 < n) {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} {K : Fin n → Vec d} (hK : BallClass b c ρ K) {S : Finset (Fin k)}
    (q : Vec d) {τ : ℝ} (hτ : 0 < τ) {r : ℝ} (hr0 : 0 ≤ r) (hr : ∀ j ∉ S, ρ j ≤ r) :
    certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
      Real.tanh (‖q‖ * r / (2 * τ)) :=
  certErr_le_of ⟨K, self_mem_ballTwins hK S⟩ fun _ hK' =>
    imputed_tv_le_tanh hn hK' q hτ hr0 hr

/-- Certified error of the imputed output, mass-aware form. -/
theorem imputation_certErr_le_mass (hn : 0 < n) {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} {K : Fin n → Vec d} (hK : BallClass b c ρ K) {S : Finset (Fin k)}
    (q : Vec d) {τ : ℝ} (hτ : 0 < τ) {r : ℝ} (hr0 : 0 ≤ r) (hr : ∀ j ∉ S, ρ j ≤ r) :
    certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
      (Real.exp (‖q‖ * r / τ) - 1) * imputedU q τ b c S /
        (fetchedZ q τ b K S + Real.exp (-(‖q‖ * r / τ)) * imputedU q τ b c S) :=
  certErr_le_of ⟨K, self_mem_ballTwins hK S⟩ fun _ hK' =>
    imputed_tv_le_mass hn hK' q hτ hr0 hr

/-! ### Separation: the sparse output is not a twin's output -/

/-- The sparse output depends only on the fetched keys. -/
theorem sparseOut_congr {b : Fin n → Fin k} {K K' : Fin n → Vec d} {S : Finset (Fin k)}
    (h : AgreeOnFetched b K K' S) (q : Vec d) (τ : ℝ) :
    sparseOut q τ b K S = sparseOut q τ b K' S := by
  have hZ : fetchedMass (fun i => score q K i / τ) (tok b S) =
      fetchedMass (fun i => score q K' i / τ) (tok b S) :=
    Finset.sum_congr rfl fun i hi => by simp [score, h i (mem_tok.mp hi)]
  funext i
  unfold sparseOut sparseSoftmax
  rw [hZ]
  by_cases hi : i ∈ tok b S
  · simp [hi, score, h i (mem_tok.mp hi)]
  · simp [hi]

/-- **The sparse output is not interpolatory.**  If token `i` lies in an unfetched block,
the renormalized sparse output differs from the softmax attention of *every* key array
(it gives `i` mass `0`, softmax gives positive mass); in particular it is no twin's
output. -/
theorem sparseOut_ne_attn {b : Fin n → Fin k} {S : Finset (Fin k)} {i : Fin n}
    (hi : b i ∉ S) (q : Vec d) (τ : ℝ) (K K' : Fin n → Vec d) :
    sparseOut q τ b K S ≠ attn q τ K' := by
  intro h
  haveI : Nonempty (Fin n) := ⟨i⟩
  have h1 : sparseOut q τ b K S i = 0 :=
    sparseSoftmax_of_not_mem (by simpa [mem_tok] using hi)
  have h2 : 0 < attn q τ K' i := softmaxDist_pos (fun _ => Real.exp_pos _) i
  rw [h] at h1
  linarith

/-- The sparse output's error on a twin is that twin's unfetched mass fraction. -/
theorem sparseOut_tv_twin_eq {b : Fin n → Fin k} {c : Fin k → Vec d} {ρ : Fin k → ℝ}
    {K K' : Fin n → Vec d} {S : Finset (Fin k)} (hK' : K' ∈ ballTwins b c ρ K S)
    (hS : (tok b S).Nonempty) (q : Vec d) (τ : ℝ) :
    tvDist (attn q τ K') (sparseOut q τ b K S) =
      unfetchedMass (fun i => score q K' i / τ) (tok b S) /
        (fetchedMass (fun i => score q K' i / τ) (tok b S) +
          unfetchedMass (fun i => score q K' i / τ) (tok b S)) := by
  rw [sparseOut_congr hK'.2 q τ]
  exact sparse_fetch_tv_eq_unfetched_mass hS

/-- **Unbounded separation.**  Two tokens in two blocks, representatives `0`, both keys
`0`, block `0` fetched.  For every `q ≠ 0`, `τ > 0` and `M > 0` there is a radius
`ρ > 0` such that the sparse output's certified error is at least `1/2` while `M` times
the imputed output's certified error is at most `1/2`.  So
`certErr sparse / certErr imputed ≥ M` whenever the latter is positive. -/
theorem sparse_over_imputation_unbounded {q : Vec d} (hq : q ≠ 0) {τ : ℝ} (hτ : 0 < τ)
    {M : ℝ} (hM : 0 < M) :
    ∃ ρ : ℝ, 0 < ρ ∧
      M * certErr (attn q τ)
          (ballTwins (id : Fin 2 → Fin 2) (fun _ => (0 : Vec d)) (fun _ => ρ)
            (fun _ => 0) {0})
          (imputed q τ id (fun _ => 0) (fun _ => 0) {0}) ≤ 1 / 2 ∧
      1 / 2 ≤ certErr (attn q τ)
          (ballTwins (id : Fin 2 → Fin 2) (fun _ => (0 : Vec d)) (fun _ => ρ)
            (fun _ => 0) {0})
          (sparseOut q τ id (fun _ => 0) {0}) := by
  set η : ℝ := 1 / (2 * M) with hη
  have hη0 : 0 < η := by positivity
  have hqn : 0 < ‖q‖ := norm_pos_iff.mpr hq
  have hlog : 0 < Real.log (1 + η) := Real.log_pos (by linarith)
  refine ⟨τ * Real.log (1 + η) / ‖q‖, by positivity, ?_, ?_⟩
  · have hK : BallClass (id : Fin 2 → Fin 2) (fun _ => (0 : Vec d))
        (fun _ => τ * Real.log (1 + η) / ‖q‖) (fun _ => 0) := by
      intro i
      simp only [sub_self, norm_zero]
      positivity
    have h := imputation_certErr_le_mass (by norm_num) hK (S := {0}) q hτ
      (r := τ * Real.log (1 + η) / ‖q‖) (by positivity) (fun _ _ => le_rfl)
    have ha : ‖q‖ * (τ * Real.log (1 + η) / ‖q‖) / τ = Real.log (1 + η) := by
      field_simp
    rw [ha, Real.exp_log (by linarith)] at h
    have htok : tok (id : Fin 2 → Fin 2) {0} = {0} := by decide
    have hcompl : ({0} : Finset (Fin 2))ᶜ = {1} := by decide
    have hcount : blockCount (id : Fin 2 → Fin 2) 1 = 1 := by decide
    have hZ : fetchedZ q τ (id : Fin 2 → Fin 2) (fun _ => (0 : Vec d)) {0} = 1 := by
      simp [fetchedZ, htok, score]
    have hU : imputedU q τ (id : Fin 2 → Fin 2) (fun _ => (0 : Vec d)) {0} = 1 := by
      simp [imputedU, hcompl, hcount]
    rw [hZ, hU] at h
    have hden : 1 ≤ 1 + Real.exp (-Real.log (1 + η)) * 1 := by
      have := Real.exp_pos (-Real.log (1 + η))
      linarith
    have h2 : (1 + η - 1) * 1 / (1 + Real.exp (-Real.log (1 + η)) * 1) ≤ η := by
      rw [div_le_iff₀ (by linarith)]
      nlinarith
    have h3 := h.trans h2
    calc M * certErr _ _ _ ≤ M * η := mul_le_mul_of_nonneg_left h3 hM.le
      _ = 1 / 2 := by rw [hη]; field_simp
  · have hK : BallClass (id : Fin 2 → Fin 2) (fun _ => (0 : Vec d))
        (fun _ => τ * Real.log (1 + η) / ‖q‖) (fun _ => 0) := by
      intro i
      simp only [sub_self, norm_zero]
      positivity
    have hmem := self_mem_ballTwins hK ({0} : Finset (Fin 2))
    have htok : tok (id : Fin 2 → Fin 2) {0} = {0} := by decide
    have hS : (tok (id : Fin 2 → Fin 2) {0}).Nonempty := by rw [htok]; simp
    have hle := tv_le_certErr ⟨_, hmem⟩ (B := 1)
      (fun K₁ _ K₂ _ => tvDist_attn_le_one q τ K₁ K₂)
      (sparseOut q τ id (fun _ => 0) {0}) hmem
    have heq := sparseOut_tv_twin_eq hmem hS q τ
    have hcompl : ({0} : Finset (Fin 2))ᶜ = {1} := by decide
    have hval : unfetchedMass (fun i => score q (fun _ => (0 : Vec d)) i / τ)
        (tok (id : Fin 2 → Fin 2) {0}) /
        (fetchedMass (fun i => score q (fun _ => (0 : Vec d)) i / τ)
          (tok (id : Fin 2 → Fin 2) {0}) +
          unfetchedMass (fun i => score q (fun _ => (0 : Vec d)) i / τ)
            (tok (id : Fin 2 → Fin 2) {0})) = 1 / 2 := by
      rw [htok]
      simp [unfetchedMass, fetchedMass, hcompl, score]
      norm_num
    rw [heq, hval] at hle
    exact hle

end Ball

end TauGap.Imputation
