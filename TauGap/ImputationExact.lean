import TauGap.Imputation

/-!
# TauGap.ImputationExact

The exact certified error of centroid imputation, and its comparison with the sparse
output.  Builds on `TauGap.Imputation` (definitions `certErr`, `ballTwins`, `imputed`,
`sparseOut`, `fetchedZ`, `imputedU`).

**Vertex reduction (any box of weights).**  `box_tv_vertex_reduction`: for a box
`0 < L ≤ U` of positive weights and any `Q` of total `1`, `TV(normalize w, Q)` over the
box is maximized at a vertex, and the maximum is
`boxMax L U Q = max_A [U(A) / (U(A) + L(Aᶜ)) - Q(A)]`.  The proof uses
`TV = max_A (P(A) - Q(A))` and the fact that for fixed `A` the map
`w ↦ w(A) / (w(A) + w(Aᶜ))` is increasing on `A` and decreasing off `A`.

**Ball summaries.**  Each twin's weight `exp(⟨q,K' i⟩/τ)` lies in the box
`[e^{-a_i} u_i, e^{a_i} u_i]`, where `u_i` is the imputed weight and
`a_i = ‖q‖ ρ_{b i}/τ` (`0` on fetched tokens).  Every vertex is the weight vector of a twin
(`vertexKeys`: unfetched keys at `c_j ± (ρ_j/‖q‖) q`).  So
`imputation_certErr_eq_boxMax`: the certified error of the imputed output **equals**
`boxMax`, and it is attained by an extreme twin.

**Equal unfetched radii `r`** (`x = e^{‖q‖ r/τ}`, `Z = Z_S`, `U = U_c`).
* `imputation_certErr_uniform_exact`: the certified error is
  `max_T max (gLift x Z U t_T, gLower x Z U t_T)` over sets `T` of unfetched tokens with
  imputed mass `t_T`, where the extreme twin lifts `T` by `x` and lowers the rest by `1/x`:
  `gLift t = x t / D(t) - t/(Z+U)` (excess on `T`),
  `gLower t = (U-t)/(Z+U) - (U-t)/(x D(t))` (deficit on the rest),
  `D(t) = Z + x t + (U - t)/x`.
* `imputation_certErr_uniform_le_star`: closed form over real `t` (AM–GM in `D`):
  `certErr ≤ max ((xN - √(N(xZ+U)))², (√(N(xZ+x²U)) - N)²) / ((x²-1) N²)`, `N = Z + U`.
  This is exact when the optimal lifted mass is realized by a token set.  With no
  fetched mass (`Z = 0`) both values equal `tanh (a/2)`.

**Imputation against sparse.**
* `imputation_certErr_le_sparse` (heterogeneous radii `≤ r`):
  `certErr(imputed) ≤ (1 - e^{-a}) · certErr(sparse)`, `a = ‖q‖ r / τ`.  There is no
  crossover: imputation is never worse, and strictly better whenever `a < ∞` and the
  sparse error is positive.  The key lemma `tvDist_le_one_sub_exp_mul_max`: if two weight
  vectors agree on `F` and have ratio in `[e^{-a}, e^a]` off `F`, then their normalized TV
  is at most `(1 - e^{-a}) · max (P(Fᶜ), P'(Fᶜ))`.
* `sparse_sub_le_imputation_certErr`: `certErr(sparse) - U_c/(Z_S+U_c) ≤ certErr(imputed)`.
* `sparse_certErr_uniform`, `imputation_vs_sparse_uniform` (equal radii): the sparse error
  is `x U/(Z + x U)`, and with `μ = U/(Z+U)`:
  `(x-1) μ (1-μ)/(1+(x-1)μ) ≤ certErr(imputed) ≤ min ((x-1) μ/(1+(x-1)μ), tanh(a/2))`.
  As `μ → 0` the ratio `certErr(imputed)/certErr(sparse)` tends to `1 - e^{-a}`, so the
  factor in `imputation_certErr_le_sparse` cannot be improved.
-/

noncomputable section

namespace TauGap.ImputationExact

open Finset
open scoped BigOperators
open TauGap.MassStop TauGap.Imputation

/-! ## Vertex reduction for TV over a box of weights -/

section Box

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The vertex of the box `∏ [L i, U i]` that is high on `A` and low off `A`. -/
def vertex (L U : ι → ℝ) (A : Finset ι) : ι → ℝ := fun i => if i ∈ A then U i else L i

/-- The value at `A` of the linear-fractional bound: the largest `P(A) - Q(A)` over all
weight vectors of the box. -/
def boxVal (L U Q : ι → ℝ) (A : Finset ι) : ℝ :=
  (∑ i ∈ A, U i) / (∑ i ∈ A, U i + ∑ i ∈ Aᶜ, L i) - ∑ i ∈ A, Q i

/-- The exact supremum of `TV(normalize w, Q)` over the box: the largest `boxVal`. -/
def boxMax (L U Q : ι → ℝ) : ℝ :=
  (univ : Finset (Finset ι)).sup' ⟨∅, Finset.mem_univ _⟩ (boxVal L U Q)

/-- For vectors of equal total, `p(A) - q(A) ≤ TV(p, q)` for every `A`. -/
theorem sub_le_tvDist {p q : ι → ℝ} (h : ∑ i, p i = ∑ i, q i) (A : Finset ι) :
    ∑ i ∈ A, p i - ∑ i ∈ A, q i ≤ tvDist p q := by
  have hsplit : ∀ f : ι → ℝ, ∑ i, f i = ∑ i ∈ A, f i + ∑ i ∈ Aᶜ, f i :=
    fun f => (Finset.sum_add_sum_compl A f).symm
  have h1 : ∑ i ∈ A, (p i - q i) ≤ ∑ i ∈ A, |p i - q i| :=
    Finset.sum_le_sum fun i _ => le_abs_self _
  have h2 : ∑ i ∈ Aᶜ, (q i - p i) ≤ ∑ i ∈ Aᶜ, |p i - q i| :=
    Finset.sum_le_sum fun i _ => by rw [abs_sub_comm]; exact le_abs_self _
  have h3 := hsplit (fun i => |p i - q i|)
  have hp := hsplit p
  have hq := hsplit q
  simp only [Finset.sum_sub_distrib] at h1 h2
  unfold tvDist
  linarith

theorem frac_le_frac {x y x' y' : ℝ} (hx : 0 ≤ x) (hy' : 0 ≤ y') (hxx : x ≤ x')
    (hyy : y' ≤ y) (h1 : 0 < x + y) (h2 : 0 < x' + y') :
    x / (x + y) ≤ x' / (x' + y') := by
  rw [div_le_div_iff₀ h1 h2]
  nlinarith

theorem sum_softmaxDist_eq {w : ι → ℝ} (A : Finset ι) :
    ∑ i ∈ A, softmaxDist w i = (∑ i ∈ A, w i) / (∑ i ∈ A, w i + ∑ i ∈ Aᶜ, w i) := by
  unfold softmaxDist
  rw [← Finset.sum_div, Finset.sum_add_sum_compl]

/-- Every weight vector of the box is dominated by the linear-fractional bound at the
set where it exceeds `Q`. -/
theorem tvDist_le_boxVal [Nonempty ι] {L U w Q : ι → ℝ} (hL : ∀ i, 0 < L i)
    (hw : ∀ i, L i ≤ w i ∧ w i ≤ U i) (hQ : ∑ i, Q i = 1) :
    tvDist (softmaxDist w) Q ≤
      boxVal L U Q (univ.filter fun i => Q i ≤ softmaxDist w i) := by
  set A := univ.filter fun i => Q i ≤ softmaxDist w i
  have hwpos : ∀ i, 0 < w i := fun i => (hL i).trans_le (hw i).1
  rw [tvDist_eq_pos_part (softmaxDist_sum hwpos) hQ, Finset.sum_sub_distrib]
  unfold boxVal
  have hA : ∑ i ∈ A, w i ≤ ∑ i ∈ A, U i := Finset.sum_le_sum fun i _ => (hw i).2
  have hAc : ∑ i ∈ Aᶜ, L i ≤ ∑ i ∈ Aᶜ, w i := Finset.sum_le_sum fun i _ => (hw i).1
  have hA0 : 0 ≤ ∑ i ∈ A, w i := Finset.sum_nonneg fun i _ => (hwpos i).le
  have hL0 : 0 ≤ ∑ i ∈ Aᶜ, L i := Finset.sum_nonneg fun i _ => (hL i).le
  have htot : 0 < ∑ i ∈ A, w i + ∑ i ∈ Aᶜ, w i := by
    rw [Finset.sum_add_sum_compl]
    exact Finset.sum_pos (fun i _ => hwpos i) Finset.univ_nonempty
  have htot' : 0 < ∑ i ∈ A, U i + ∑ i ∈ Aᶜ, L i := by
    have : ∑ i ∈ A, L i + ∑ i ∈ Aᶜ, L i ≤ ∑ i ∈ A, U i + ∑ i ∈ Aᶜ, L i := by
      have : ∑ i ∈ A, L i ≤ ∑ i ∈ A, U i :=
        Finset.sum_le_sum fun i _ => (hw i).1.trans (hw i).2
      linarith
    rw [Finset.sum_add_sum_compl] at this
    exact (Finset.sum_pos (fun i _ => hL i) Finset.univ_nonempty).trans_le this
  rw [sum_softmaxDist_eq]
  have := frac_le_frac hA0 hL0 hA hAc htot htot'
  linarith

/-- The bound at `A` is attained by the vertex high on `A`. -/
theorem boxVal_le_tvDist_vertex [Nonempty ι] {L U Q : ι → ℝ} (hL : ∀ i, 0 < L i)
    (hLU : ∀ i, L i ≤ U i) (hQ : ∑ i, Q i = 1) (A : Finset ι) :
    boxVal L U Q A ≤ tvDist (softmaxDist (vertex L U A)) Q := by
  have hvpos : ∀ i, 0 < vertex L U A i := fun i => by
    unfold vertex; split_ifs
    · exact (hL i).trans_le (hLU i)
    · exact hL i
  have h := sub_le_tvDist (p := softmaxDist (vertex L U A)) (q := Q)
    (by rw [softmaxDist_sum hvpos, hQ]) A
  have hAv : ∑ i ∈ A, vertex L U A i = ∑ i ∈ A, U i :=
    Finset.sum_congr rfl fun i hi => by simp [vertex, hi]
  have hAcv : ∑ i ∈ Aᶜ, vertex L U A i = ∑ i ∈ Aᶜ, L i :=
    Finset.sum_congr rfl fun i hi => by
      have : i ∉ A := by simpa using hi
      simp [vertex, this]
  rw [sum_softmaxDist_eq, hAv, hAcv] at h
  exact h

omit [Fintype ι] in
theorem vertex_mem_box {L U : ι → ℝ} (hLU : ∀ i, L i ≤ U i) (A : Finset ι) (i : ι) :
    L i ≤ vertex L U A i ∧ vertex L U A i ≤ U i := by
  unfold vertex; split_ifs
  · exact ⟨hLU i, le_rfl⟩
  · exact ⟨le_rfl, hLU i⟩

/-- **Vertex reduction.**  Let `0 < L ≤ U` be a box of positive weights and `Q` any vector
of total `1`.  Then `TV(normalize w, Q) ≤ boxMax L U Q` for every `w` in the box, and
some vertex of the box (each coordinate at `L i` or `U i`) attains `boxMax`.  So the
supremum of `TV(normalize w, Q)` over the box is attained at a vertex and equals
`max_A [U(A) / (U(A) + L(Aᶜ)) - Q(A)]`.

Proof: `TV = max_A (P(A) - Q(A))`, and for fixed `A` the map `w ↦ P(A) = w(A)/(w(A) +
w(Aᶜ))` is increasing in each coordinate of `A` and decreasing in each coordinate off
`A` (a linear-fractional function of each coordinate). -/
theorem box_tv_vertex_reduction [Nonempty ι] {L U Q : ι → ℝ} (hL : ∀ i, 0 < L i)
    (hLU : ∀ i, L i ≤ U i) (hQ : ∑ i, Q i = 1) :
    (∀ w : ι → ℝ, (∀ i, L i ≤ w i ∧ w i ≤ U i) →
        tvDist (softmaxDist w) Q ≤ boxMax L U Q) ∧
      ∃ A : Finset ι, tvDist (softmaxDist (vertex L U A)) Q = boxMax L U Q := by
  have hup : ∀ w : ι → ℝ, (∀ i, L i ≤ w i ∧ w i ≤ U i) →
      tvDist (softmaxDist w) Q ≤ boxMax L U Q := fun w hw =>
    (tvDist_le_boxVal hL hw hQ).trans (Finset.le_sup' (boxVal L U Q) (Finset.mem_univ _))
  refine ⟨hup, ?_⟩
  obtain ⟨A, -, hA⟩ := Finset.exists_mem_eq_sup' (⟨∅, Finset.mem_univ _⟩ :
    (univ : Finset (Finset ι)).Nonempty) (boxVal L U Q)
  refine ⟨A, le_antisymm (hup _ (vertex_mem_box hLU A)) ?_⟩
  unfold boxMax
  rw [hA]
  exact boxVal_le_tvDist_vertex hL hLU hQ A

/-- A pointwise excess bound off `F`, with `p ≤ q` on `F`, bounds the TV distance. -/
theorem tvDist_le_sum_compl_of {p q : ι → ℝ} (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1)
    {F : Finset ι} {g : ι → ℝ} (hF : ∀ i ∈ F, p i ≤ q i) (hg : ∀ i ∉ F, p i - q i ≤ g i)
    (hg0 : ∀ i, 0 ≤ g i) : tvDist p q ≤ ∑ i ∈ Fᶜ, g i := by
  rw [tvDist_eq_pos_part hp hq]
  set B := univ.filter fun i => q i ≤ p i
  rw [← Finset.sum_filter_add_sum_filter_not B (fun i => i ∈ F)]
  have h1 : ∑ i ∈ B.filter (fun i => i ∈ F), (p i - q i) ≤ 0 :=
    Finset.sum_nonpos fun i hi => by
      have := hF i (Finset.mem_filter.mp hi).2
      linarith
  have h2 : ∑ i ∈ B.filter (fun i => i ∉ F), (p i - q i) ≤
      ∑ i ∈ B.filter (fun i => i ∉ F), g i :=
    Finset.sum_le_sum fun i hi => hg i (Finset.mem_filter.mp hi).2
  have h3 : ∑ i ∈ B.filter (fun i => i ∉ F), g i ≤ ∑ i ∈ Fᶜ, g i :=
    Finset.sum_le_sum_of_subset_of_nonneg
      (fun i hi => by simpa using (Finset.mem_filter.mp hi).2) fun i _ _ => hg0 i
  linarith

private theorem exp_neg_mul_le {a x y : ℝ} (h : x ≤ Real.exp a * y) :
    Real.exp (-a) * x ≤ y := by
  have := mul_le_mul_of_nonneg_left h (Real.exp_pos (-a)).le
  rwa [← mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, one_mul] at this

/-- **Proportional on `F`, bounded ratio off `F` ⇒ TV ≤ (1 - e^{-a}) · max unfetched
fraction.**  Positive weights `w, w'` equal on `F`, with `w/w' ∈ [e^{-a}, e^{a}]` off `F`
(`a ≥ 0`), satisfy
`TV(normalize w, normalize w') ≤ (1 - e^{-a}) · max (P(Fᶜ), P'(Fᶜ))`.
On `F` the two normalized vectors are proportional, so only one of them can exceed the
other there; off `F` each exceeds the other by at most a factor `1 - e^{-a}` of itself. -/
theorem tvDist_le_one_sub_exp_mul_max [Nonempty ι] {w w' : ι → ℝ} (hw : ∀ i, 0 < w i)
    (hw' : ∀ i, 0 < w' i) {F : Finset ι} {a : ℝ} (ha : 0 ≤ a)
    (hF : ∀ i ∈ F, w i = w' i) (hlo : ∀ i ∉ F, Real.exp (-a) * w' i ≤ w i)
    (hhi : ∀ i ∉ F, w i ≤ Real.exp a * w' i) :
    tvDist (softmaxDist w) (softmaxDist w') ≤
      (1 - Real.exp (-a)) *
        max (∑ i ∈ Fᶜ, softmaxDist w i) (∑ i ∈ Fᶜ, softmaxDist w' i) := by
  have hW : 0 < ∑ i, w i := Finset.sum_pos (fun i _ => hw i) Finset.univ_nonempty
  have hW' : 0 < ∑ i, w' i := Finset.sum_pos (fun i _ => hw' i) Finset.univ_nonempty
  have hc : 0 ≤ 1 - Real.exp (-a) := by
    have : Real.exp (-a) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    linarith
  have hp := softmaxDist_sum hw
  have hq := softmaxDist_sum hw'
  rcases le_total (∑ i, w' i) (∑ i, w i) with hle | hle
  · have h := tvDist_le_sum_compl_of hp hq (F := F)
      (g := fun i => (1 - Real.exp (-a)) * softmaxDist w i)
      (fun i hi => by
        unfold softmaxDist
        rw [hF i hi]
        exact div_le_div_of_nonneg_left (hw' i).le hW' hle)
      (fun i hi => by
        have h1 : Real.exp (-a) * w i ≤ w' i := exp_neg_mul_le (hhi i hi)
        have h2 : Real.exp (-a) * softmaxDist w i ≤ softmaxDist w' i := by
          unfold softmaxDist
          rw [← mul_div_assoc]
          exact (div_le_div_of_nonneg_left (mul_nonneg (Real.exp_pos _).le (hw i).le)
            hW' hle).trans (div_le_div_of_nonneg_right h1 hW'.le)
        nlinarith)
      (fun i => mul_nonneg hc (softmaxDist_nonneg hw i))
    rw [← Finset.mul_sum] at h
    exact h.trans (mul_le_mul_of_nonneg_left (le_max_left _ _) hc)
  · rw [tvDist_comm]
    have h := tvDist_le_sum_compl_of hq hp (F := F)
      (g := fun i => (1 - Real.exp (-a)) * softmaxDist w' i)
      (fun i hi => by
        unfold softmaxDist
        rw [← hF i hi]
        exact div_le_div_of_nonneg_left (hw i).le hW hle)
      (fun i hi => by
        have h1 : Real.exp (-a) * w' i ≤ w i := hlo i hi
        have h2 : Real.exp (-a) * softmaxDist w' i ≤ softmaxDist w i := by
          unfold softmaxDist
          rw [← mul_div_assoc]
          exact (div_le_div_of_nonneg_left (mul_nonneg (Real.exp_pos _).le (hw' i).le)
            hW hle).trans (div_le_div_of_nonneg_right h1 hW.le)
        nlinarith)
      (fun i => mul_nonneg hc (softmaxDist_nonneg hw' i))
    rw [← Finset.mul_sum] at h
    exact h.trans (mul_le_mul_of_nonneg_left (le_max_right _ _) hc)

end Box


/-! ## Ball summaries: the exact certified error of centroid imputation -/

section Ball

variable {n k d : ℕ}

/-- Raw weights of the imputed output: `exp (⟨q, K i⟩/τ)` on fetched tokens and
`exp (⟨q, c_{b i}⟩/τ)` on unfetched ones. -/
def impW (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d) (K : Fin n → Vec d)
    (S : Finset (Fin k)) : Fin n → ℝ :=
  fun i => Real.exp (score q (imputeKeys b c K S) i / τ)

/-- Per-token log-weight half-width: `0` on fetched tokens, `‖q‖ ρ_{b i} / τ` on unfetched
ones. -/
def halfWidth (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (ρ : Fin k → ℝ) (S : Finset (Fin k)) :
    Fin n → ℝ :=
  fun i => if b i ∈ S then 0 else ‖q‖ * ρ (b i) / τ

/-- Lower corner of the twin weight box. -/
def lowW (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d) (ρ : Fin k → ℝ)
    (K : Fin n → Vec d) (S : Finset (Fin k)) : Fin n → ℝ :=
  fun i => Real.exp (-halfWidth q τ b ρ S i) * impW q τ b c K S i

/-- Upper corner of the twin weight box. -/
def highW (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d) (ρ : Fin k → ℝ)
    (K : Fin n → Vec d) (S : Finset (Fin k)) : Fin n → ℝ :=
  fun i => Real.exp (halfWidth q τ b ρ S i) * impW q τ b c K S i

theorem imputed_eq_softmaxDist (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (K : Fin n → Vec d) (S : Finset (Fin k)) :
    imputed q τ b c K S = softmaxDist (impW q τ b c K S) := rfl

theorem halfWidth_nonneg {q : Vec d} {τ : ℝ} (hτ : 0 < τ) {b : Fin n → Fin k}
    {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) (S : Finset (Fin k)) (i : Fin n) :
    0 ≤ halfWidth q τ b ρ S i := by
  unfold halfWidth; split_ifs
  · exact le_rfl
  · exact div_nonneg (mul_nonneg (norm_nonneg _) (hρ _)) hτ.le

theorem lowW_pos (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (K : Fin n → Vec d) (S : Finset (Fin k)) (i : Fin n) :
    0 < lowW q τ b c ρ K S i :=
  mul_pos (Real.exp_pos _) (Real.exp_pos _)

theorem lowW_le_highW {q : Vec d} {τ : ℝ} (hτ : 0 < τ) {b : Fin n → Fin k}
    (c : Fin k → Vec d) {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) (K : Fin n → Vec d)
    (S : Finset (Fin k)) (i : Fin n) : lowW q τ b c ρ K S i ≤ highW q τ b c ρ K S i := by
  unfold lowW highW
  have h := halfWidth_nonneg (q := q) hτ (b := b) hρ S i
  exact mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (by linarith))
    (Real.exp_pos _).le

/-- **Every twin's weights lie in the box.** -/
theorem twin_weight_mem_box {b : Fin n → Fin k} {c : Fin k → Vec d} {ρ : Fin k → ℝ}
    {K K' : Fin n → Vec d} {S : Finset (Fin k)} (hK' : K' ∈ ballTwins b c ρ K S)
    (q : Vec d) {τ : ℝ} (hτ : 0 < τ) (i : Fin n) :
    lowW q τ b c ρ K S i ≤ Real.exp (score q K' i / τ) ∧
      Real.exp (score q K' i / τ) ≤ highW q τ b c ρ K S i := by
  unfold lowW highW halfWidth impW
  by_cases hi : b i ∈ S
  · simp [score, imputeKeys, hi, hK'.2 i hi]
  · simp only [hi, if_false, score, imputeKeys]
    have hd : |inner ℝ q (K' i) - inner ℝ q (c (b i))| ≤ ‖q‖ * ρ (b i) := by
      rw [← inner_sub_right]
      exact (abs_real_inner_le_norm _ _).trans
        (mul_le_mul_of_nonneg_left (hK'.1 i) (norm_nonneg _))
    obtain ⟨h1, h2⟩ := abs_le.mp hd
    constructor
    · rw [← Real.exp_add]
      apply Real.exp_le_exp.mpr
      rw [show -(‖q‖ * ρ (b i) / τ) + inner ℝ q (c (b i)) / τ =
        (inner ℝ q (c (b i)) - ‖q‖ * ρ (b i)) / τ by ring]
      exact div_le_div_of_nonneg_right (by linarith) hτ.le
    · rw [← Real.exp_add]
      apply Real.exp_le_exp.mpr
      rw [show ‖q‖ * ρ (b i) / τ + inner ℝ q (c (b i)) / τ =
        (inner ℝ q (c (b i)) + ‖q‖ * ρ (b i)) / τ by ring]
      exact div_le_div_of_nonneg_right (by linarith) hτ.le

/-- The extreme twins: fetched keys kept; each unfetched key moved to `c ± (ρ/‖q‖) q`,
with `+` on the tokens of `A` and `-` elsewhere. -/
def vertexKeys (q : Vec d) (b : Fin n → Fin k) (c : Fin k → Vec d) (ρ : Fin k → ℝ)
    (K : Fin n → Vec d) (S : Finset (Fin k)) (A : Finset (Fin n)) : Fin n → Vec d :=
  fun i => if b i ∈ S then K i else
    if i ∈ A then ballMaximizer q (c (b i)) (ρ (b i))
    else ballMaximizer q (c (b i)) (-ρ (b i))

theorem ballMaximizer_neg_mem (q c : Vec d) {r : ℝ} (hr : 0 ≤ r) :
    ‖ballMaximizer q c (-r) - c‖ ≤ r := by
  unfold ballMaximizer
  rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_div, abs_norm, abs_neg,
    abs_of_nonneg hr]
  by_cases hq : ‖q‖ = 0
  · simp [hq, hr]
  · rw [div_mul_cancel₀ _ hq]

theorem vertexKeys_mem_ballTwins {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d} (hK : BallClass b c ρ K)
    (q : Vec d) (S : Finset (Fin k)) (A : Finset (Fin n)) :
    vertexKeys q b c ρ K S A ∈ ballTwins b c ρ K S := by
  constructor
  · intro i
    unfold vertexKeys
    by_cases hi : b i ∈ S
    · simpa [hi] using hK i
    · by_cases hA : i ∈ A
      · simpa [hi, hA] using ballMaximizer_mem q (c (b i)) (hρ (b i))
      · simpa [hi, hA] using ballMaximizer_neg_mem q (c (b i)) (hρ (b i))
  · intro i hi
    simp [vertexKeys, hi]

theorem vertexKeys_weight (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (K : Fin n → Vec d) (S : Finset (Fin k)) (A : Finset (Fin n))
    (i : Fin n) :
    Real.exp (score q (vertexKeys q b c ρ K S A) i / τ) =
      vertex (lowW q τ b c ρ K S) (highW q τ b c ρ K S) A i := by
  unfold vertex lowW highW halfWidth impW
  by_cases hi : b i ∈ S
  · by_cases hA : i ∈ A <;> simp [score, vertexKeys, imputeKeys, hi, hA]
  · by_cases hA : i ∈ A
    · simp only [score, vertexKeys, imputeKeys, hi, hA, if_false, if_true,
        inner_ballMaximizer]
      rw [← Real.exp_add]
      congr 1
      ring
    · simp only [score, vertexKeys, imputeKeys, hi, hA, if_false, inner_ballMaximizer]
      rw [← Real.exp_add]
      congr 1
      ring

theorem attn_vertexKeys (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (K : Fin n → Vec d) (S : Finset (Fin k)) (A : Finset (Fin n)) :
    attn q τ (vertexKeys q b c ρ K S A) =
      softmaxDist (vertex (lowW q τ b c ρ K S) (highW q τ b c ρ K S) A) := by
  unfold attn
  congr 1
  funext i
  exact vertexKeys_weight q τ b c ρ K S A i

/-- **Exact certified error of centroid imputation (ball summaries).**  For nonnegative
radii, `τ > 0` and a key array `K` of the ball class, the certified error of the imputed
output over the twins of `K` at `S` equals `boxMax lowW highW imputed`: the largest
`U(A)/(U(A) + L(Aᶜ)) - imputed(A)` over token sets `A`, where `L, U` are the imputed
weights scaled by `e^{∓‖q‖ρ_{b i}/τ}` on unfetched tokens and unchanged on fetched ones.
The supremum is attained by an extreme twin `vertexKeys`, whose unfetched keys sit at
`c_j ± (ρ_j/‖q‖) q`. -/
theorem imputation_certErr_eq_boxMax (hn : 0 < n) {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d} (hK : BallClass b c ρ K)
    (S : Finset (Fin k)) (q : Vec d) {τ : ℝ} (hτ : 0 < τ) :
    certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) =
        boxMax (lowW q τ b c ρ K S) (highW q τ b c ρ K S) (imputed q τ b c K S) ∧
      ∃ A : Finset (Fin n), vertexKeys q b c ρ K S A ∈ ballTwins b c ρ K S ∧
        tvDist (attn q τ (vertexKeys q b c ρ K S A)) (imputed q τ b c K S) =
          certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) := by
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hQ : ∑ i, imputed q τ b c K S i = 1 :=
    softmaxDist_sum (fun _ => Real.exp_pos _)
  obtain ⟨hup, A, hA⟩ := box_tv_vertex_reduction (lowW_pos q τ b c ρ K S)
    (lowW_le_highW hτ c hρ K S) hQ
  have hle : certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
      boxMax (lowW q τ b c ρ K S) (highW q τ b c ρ K S) (imputed q τ b c K S) :=
    certErr_le_of ⟨K, self_mem_ballTwins hK S⟩ fun K' hK' =>
      hup (fun i => Real.exp (score q K' i / τ)) (twin_weight_mem_box hK' q hτ)
  have hmem := vertexKeys_mem_ballTwins hρ hK q S A
  have hge : tvDist (attn q τ (vertexKeys q b c ρ K S A)) (imputed q τ b c K S) ≤
      certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) :=
    tv_le_certErr ⟨_, hmem⟩ (B := 1) (fun K₁ _ K₂ _ => tvDist_attn_le_one q τ K₁ K₂) _ hmem
  rw [attn_vertexKeys, hA] at hge
  refine ⟨le_antisymm hle hge, A, hmem, ?_⟩
  rw [attn_vertexKeys, hA]
  exact (le_antisymm hle hge).symm

end Ball

/-! ## Equal radii: closed forms -/

section RealAlgebra

/-- Normalizer of the extreme twin that lifts unfetched imputed mass `t` by `x` and
lowers the remaining `U - t` by `1/x` (fetched mass `Z`). -/
def vD (x Z U t : ℝ) : ℝ := Z + x * t + (U - t) / x

/-- Excess of the lifted tokens: `P(T) - Q(T)` for the lifted set `T` of imputed mass
`t`. -/
def gLift (x Z U t : ℝ) : ℝ := x * t / vD x Z U t - t / (Z + U)

/-- Deficit of the lowered tokens: `Q(L) - P(L)` for the lowered set `L` of imputed mass
`U - t`. -/
def gLower (x Z U t : ℝ) : ℝ := (U - t) / (Z + U) - (U - t) / (x * vD x Z U t)

/-- Closed-form maximum of `gLift` over all real `t`. -/
def gLiftStar (x Z U : ℝ) : ℝ :=
  (x * (Z + U) - Real.sqrt ((Z + U) * (x * Z + U))) ^ 2 / ((x ^ 2 - 1) * (Z + U) ^ 2)

/-- Closed-form maximum of `gLower` over all real `t`. -/
def gLowerStar (x Z U : ℝ) : ℝ :=
  (Real.sqrt ((Z + U) * (x * Z + x ^ 2 * U)) - (Z + U)) ^ 2 / ((x ^ 2 - 1) * (Z + U) ^ 2)

theorem vD_pos {x Z U t : ℝ} (hx : 0 < x) (hZ : 0 < Z) (ht : 0 ≤ t) (htU : t ≤ U) :
    0 < vD x Z U t := by
  unfold vD
  have : 0 ≤ (U - t) / x := div_nonneg (by linarith) hx.le
  have : 0 ≤ x * t := mul_nonneg hx.le ht
  linarith

theorem x_mul_vD {x Z U t : ℝ} (hx : 0 < x) :
    x * vD x Z U t = x * Z + x ^ 2 * t + U - t := by
  unfold vD
  field_simp
  ring

/-- **`gLift ≤ gLiftStar`** (AM–GM in the normalizer). -/
theorem gLift_le_star {x Z U t : ℝ} (hx : 1 < x) (hZ : 0 < Z) (ht : 0 ≤ t) (htU : t ≤ U) :
    gLift x Z U t ≤ gLiftStar x Z U := by
  have hx0 : 0 < x := by linarith
  have hD := vD_pos hx0 hZ ht htU
  have hN : 0 < Z + U := by linarith
  have hx2 : 0 < x ^ 2 - 1 := by nlinarith
  set D := vD x Z U t with hDdef
  set N := Z + U with hNdef
  set E := x * Z + U with hEdef
  have hE : 0 ≤ N * E := by
    have hU : 0 ≤ U := ht.trans htU
    exact mul_nonneg hN.le (by rw [hEdef]; positivity)
  set σ := Real.sqrt (N * E) with hσdef
  have hσ : σ ^ 2 = N * E := Real.sq_sqrt hE
  have hh : x * D - E - (x ^ 2 - 1) * t = 0 := by
    rw [hDdef, x_mul_vD hx0, hEdef]; ring
  unfold gLift gLiftStar
  rw [← hDdef, ← hNdef, ← hEdef, ← hσdef, div_sub_div _ _ hD.ne' hN.ne',
    div_le_div_iff₀ (mul_pos hD hN) (mul_pos hx2 (pow_pos hN 2))]
  have key : (x * N - σ) ^ 2 * (D * N) - (x * t * N - D * t) * ((x ^ 2 - 1) * N ^ 2) =
      x * N ^ 2 * (D - σ) ^ 2 := by
    linear_combination (D * N - x * N ^ 2) * hσ + N ^ 2 * (x * N - D) * hh
  have : 0 ≤ x * N ^ 2 * (D - σ) ^ 2 := by positivity
  linarith

/-- **`gLower ≤ gLowerStar`** (AM–GM in the normalizer). -/
theorem gLower_le_star {x Z U t : ℝ} (hx : 1 < x) (hZ : 0 < Z) (ht : 0 ≤ t)
    (htU : t ≤ U) : gLower x Z U t ≤ gLowerStar x Z U := by
  have hx0 : 0 < x := by linarith
  have hD := vD_pos hx0 hZ ht htU
  have hN : 0 < Z + U := by linarith
  have hx2 : 0 < x ^ 2 - 1 := by nlinarith
  have hY : 0 < x * vD x Z U t := mul_pos hx0 hD
  set Y := x * vD x Z U t with hYdef
  set N := Z + U with hNdef
  set G := x * Z + x ^ 2 * U with hGdef
  have hG : 0 ≤ N * G := by
    have hU : 0 ≤ U := ht.trans htU
    exact mul_nonneg hN.le (by rw [hGdef]; positivity)
  set σ := Real.sqrt (N * G) with hσdef
  have hσ : σ ^ 2 = N * G := Real.sq_sqrt hG
  have hh : (x ^ 2 - 1) * (U - t) - (G - Y) = 0 := by
    rw [hYdef, x_mul_vD hx0, hGdef]; ring
  unfold gLower gLowerStar
  rw [← hYdef, ← hNdef, ← hGdef, ← hσdef, div_sub_div _ _ hN.ne' hY.ne',
    div_le_div_iff₀ (mul_pos hN hY) (mul_pos hx2 (pow_pos hN 2))]
  have key : (σ - N) ^ 2 * (N * Y) - ((U - t) * Y - N * (U - t)) * ((x ^ 2 - 1) * N ^ 2) =
      N ^ 2 * (Y - σ) ^ 2 := by
    linear_combination (N * Y - N ^ 2) * hσ - (Y - N) * N ^ 2 * hh
  have : 0 ≤ N ^ 2 * (Y - σ) ^ 2 := by positivity
  linarith

/-- Lifting with the whole fetched set included gives the lowered-token deficit. -/
theorem lift_full_eq_gLower {x Z U t : ℝ} (hx : 0 < x) (hD : 0 < vD x Z U t)
    (hN : 0 < Z + U) :
    (Z + x * t) / vD x Z U t - (Z + t) / (Z + U) = gLower x Z U t := by
  unfold gLower
  set D := vD x Z U t with hDdef
  have h1 : Z + x * t = D - (U - t) / x := by rw [hDdef]; unfold vD; ring
  rw [h1]
  have hD0 : D ≠ 0 := hD.ne'
  have hN0 : Z + U ≠ 0 := hN.ne'
  have hx0 : x ≠ 0 := hx.ne'
  field_simp
  ring

/-- A linear function of `z` on `[0, Z]` is at most the larger endpoint value. -/
theorem affine_le_max {x Z U t z : ℝ} (hx : 0 < x) (hz : 0 ≤ z) (hzZ : z ≤ Z)
    (hD : 0 < vD x Z U t) (hN : 0 < Z + U) :
    (z + x * t) / vD x Z U t - (z + t) / (Z + U) ≤ max (gLift x Z U t) (gLower x Z U t) := by
  set D := vD x Z U t with hDdef
  have hlin : ∀ z' : ℝ, (z' + x * t) / D - (z' + t) / (Z + U) =
      gLift x Z U t + z' * (1 / D - 1 / (Z + U)) := by
    intro z'
    unfold gLift
    rw [← hDdef]
    field_simp
    ring
  have hlow : (Z + x * t) / D - (Z + t) / (Z + U) = gLower x Z U t :=
    lift_full_eq_gLower hx hD hN
  rw [hlin]
  rcases le_total (1 / D - 1 / (Z + U)) 0 with hs | hs
  · have : z * (1 / D - 1 / (Z + U)) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hz hs
    exact (by linarith : gLift x Z U t + z * (1 / D - 1 / (Z + U)) ≤ gLift x Z U t).trans
      (le_max_left _ _)
  · have : z * (1 / D - 1 / (Z + U)) ≤ Z * (1 / D - 1 / (Z + U)) :=
      mul_le_mul_of_nonneg_right hzZ hs
    have h2 := hlin Z
    rw [hlow] at h2
    exact (by linarith : gLift x Z U t + z * (1 / D - 1 / (Z + U)) ≤ gLower x Z U t).trans
      (le_max_right _ _)

end RealAlgebra

/-! ## Imputation against the sparse output -/

section Sparse

variable {n k d : ℕ}

/-- A twin's unfetched attention mass is the sparse output's error on that twin. -/
theorem sum_compl_attn_eq_tv_sparse {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} {K K' : Fin n → Vec d} {S : Finset (Fin k)}
    (hK' : K' ∈ ballTwins b c ρ K S) (hS : (tok b S).Nonempty) (q : Vec d) (τ : ℝ) :
    ∑ i ∈ (tok b S)ᶜ, attn q τ K' i = tvDist (attn q τ K') (sparseOut q τ b K S) := by
  rw [sparseOut_tv_twin_eq hK' hS q τ]
  unfold attn
  rw [sum_softmaxDist_eq, compl_compl, add_comm]
  rfl

/-- The imputed output's unfetched mass is `U_c / (Z_S + U_c)`. -/
theorem sum_compl_imputed (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (K : Fin n → Vec d) (S : Finset (Fin k)) :
    ∑ i ∈ (tok b S)ᶜ, imputed q τ b c K S i =
      imputedU q τ b c S / (fetchedZ q τ b K S + imputedU q τ b c S) := by
  rw [imputed_eq_softmaxDist, sum_softmaxDist_eq, compl_compl]
  unfold impW
  rw [imputed_fetched_sum, imputed_unfetched_sum, add_comm]

/-- **Imputation never certifies worse than sparse, and wins by a factor `1 - e^{-a}`.**
Ball summaries with nonnegative radii, `τ > 0`, some fetched token, and every unfetched
radius at most `r ≥ 0`; `a = ‖q‖ r / τ`.  Then
`certErr(imputed) ≤ (1 - e^{-a}) · certErr(sparse)`.
No hypothesis on the unfetched fraction: there is no crossover. -/
theorem imputation_certErr_le_sparse (hn : 0 < n) {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d} (hK : BallClass b c ρ K)
    {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d) {τ : ℝ} (hτ : 0 < τ)
    {r : ℝ} (hr0 : 0 ≤ r) (hr : ∀ j ∉ S, ρ j ≤ r) :
    certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
      (1 - Real.exp (-(‖q‖ * r / τ))) *
        certErr (attn q τ) (ballTwins b c ρ K S) (sparseOut q τ b K S) := by
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hB : ∀ K₁ ∈ ballTwins b c ρ K S, ∀ K₂ ∈ ballTwins b c ρ K S,
      tvDist (attn q τ K₁) (attn q τ K₂) ≤ 1 := fun K₁ _ K₂ _ => tvDist_attn_le_one q τ K₁ K₂
  have hT : (ballTwins b c ρ K S).Nonempty := ⟨K, self_mem_ballTwins hK S⟩
  have himp := imputeKeys_mem_ballTwins hρ hK S
  refine certErr_le_of hT fun K' hK' => ?_
  have ha : 0 ≤ ‖q‖ * r / τ := div_nonneg (mul_nonneg (norm_nonneg _) hr0) hτ.le
  have hhw : ∀ i, b i ∉ S → halfWidth q τ b ρ S i ≤ ‖q‖ * r / τ := fun i hi => by
    simp only [halfWidth, hi, if_false]
    exact div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_left (hr _ hi) (norm_nonneg _)) hτ.le
  have h := tvDist_le_one_sub_exp_mul_max (w := fun i => Real.exp (score q K' i / τ))
    (w' := impW q τ b c K S) (fun _ => Real.exp_pos _) (fun _ => Real.exp_pos _)
    (F := tok b S) ha
    (fun i hi => by
      have hbi := mem_tok.mp hi
      simp [impW, score, imputeKeys, hbi, hK'.2 i hbi])
    (fun i hi => by
      have hbi : b i ∉ S := by simpa [mem_tok] using hi
      refine le_trans ?_ (twin_weight_mem_box hK' q hτ i).1
      unfold lowW
      exact mul_le_mul_of_nonneg_right
        (Real.exp_le_exp.mpr (by linarith [hhw i hbi])) (Real.exp_pos _).le)
    (fun i hi => by
      have hbi : b i ∉ S := by simpa [mem_tok] using hi
      refine (twin_weight_mem_box hK' q hτ i).2.trans ?_
      unfold highW
      exact mul_le_mul_of_nonneg_right
        (Real.exp_le_exp.mpr (hhw i hbi)) (Real.exp_pos _).le)
  have e1 : ∑ i ∈ (tok b S)ᶜ, softmaxDist (fun i => Real.exp (score q K' i / τ)) i =
      tvDist (attn q τ K') (sparseOut q τ b K S) := sum_compl_attn_eq_tv_sparse hK' hS q τ
  have e2 : ∑ i ∈ (tok b S)ᶜ, softmaxDist (impW q τ b c K S) i =
      tvDist (attn q τ (imputeKeys b c K S)) (sparseOut q τ b K S) :=
    sum_compl_attn_eq_tv_sparse himp hS q τ
  rw [e1, e2] at h
  have hc : 0 ≤ 1 - Real.exp (-(‖q‖ * r / τ)) := by
    have : Real.exp (-(‖q‖ * r / τ)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    linarith
  refine h.trans (mul_le_mul_of_nonneg_left (max_le ?_ ?_) hc)
  · exact tv_le_certErr hT hB _ hK'
  · exact tv_le_certErr hT hB _ himp

/-- **Lower bound by the sparse error.**  Ball summaries, `τ` arbitrary, some fetched
token: `certErr(sparse) - U_c/(Z_S + U_c) ≤ certErr(imputed)`. -/
theorem sparse_sub_le_imputation_certErr (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d)
    (τ : ℝ) :
    certErr (attn q τ) (ballTwins b c ρ K S) (sparseOut q τ b K S) -
        imputedU q τ b c S / (fetchedZ q τ b K S + imputedU q τ b c S) ≤
      certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) := by
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hB : ∀ K₁ ∈ ballTwins b c ρ K S, ∀ K₂ ∈ ballTwins b c ρ K S,
      tvDist (attn q τ K₁) (attn q τ K₂) ≤ 1 := fun K₁ _ K₂ _ => tvDist_attn_le_one q τ K₁ K₂
  have hT : (ballTwins b c ρ K S).Nonempty := ⟨K, self_mem_ballTwins hK S⟩
  have hle : certErr (attn q τ) (ballTwins b c ρ K S) (sparseOut q τ b K S) ≤
      certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) +
        imputedU q τ b c S / (fetchedZ q τ b K S + imputedU q τ b c S) := by
    refine certErr_le_of hT fun K' hK' => ?_
    rw [← sum_compl_attn_eq_tv_sparse hK' hS q τ, ← sum_compl_imputed]
    have h1 := sub_le_tvDist (p := attn q τ K') (q := imputed q τ b c K S)
      (by
        rw [attn, softmaxDist_sum (fun _ => Real.exp_pos _), imputed_eq_softmaxDist]
        exact (softmaxDist_sum (w := impW q τ b c K S) fun _ => Real.exp_pos _).symm)
      (tok b S)ᶜ
    have h2 := tv_le_certErr hT hB (imputed q τ b c K S) hK'
    linarith
  linarith

end Sparse

/-! ## Equal unfetched radii: exact value, closed form, sparse comparison -/

section Uniform

variable {n k d : ℕ}

theorem halfWidth_of_mem {q : Vec d} {τ : ℝ} {b : Fin n → Fin k} {ρ : Fin k → ℝ}
    {S : Finset (Fin k)} {i : Fin n} (hi : b i ∈ S) : halfWidth q τ b ρ S i = 0 := by
  simp [halfWidth, hi]

theorem halfWidth_of_not_mem {q : Vec d} {τ : ℝ} {b : Fin n → Fin k} {ρ : Fin k → ℝ}
    {S : Finset (Fin k)} {r : ℝ} (hru : ∀ j ∉ S, ρ j = r) {i : Fin n} (hi : b i ∉ S) :
    halfWidth q τ b ρ S i = ‖q‖ * r / τ := by
  simp [halfWidth, hi, hru _ hi]

theorem sum_filter_mem_add (f : Fin n → ℝ) (A F : Finset (Fin n)) :
    ∑ i ∈ A.filter (· ∈ F), f i + ∑ i ∈ Aᶜ.filter (· ∈ F), f i = ∑ i ∈ F, f i := by
  rw [Finset.sum_filter, Finset.sum_filter, Finset.sum_add_sum_compl, ← Finset.sum_filter]
  congr 1
  ext i
  simp

theorem sum_filter_not_mem_add (f : Fin n → ℝ) (A F : Finset (Fin n)) :
    ∑ i ∈ A.filter (· ∉ F), f i + ∑ i ∈ Aᶜ.filter (· ∉ F), f i = ∑ i ∈ Fᶜ, f i := by
  rw [Finset.sum_filter, Finset.sum_filter, Finset.sum_add_sum_compl, ← Finset.sum_filter]
  congr 1
  ext i
  simp

theorem sum_tok_impW (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (K : Fin n → Vec d) (S : Finset (Fin k)) :
    ∑ i ∈ tok b S, impW q τ b c K S i = fetchedZ q τ b K S :=
  imputed_fetched_sum q τ b c K S

theorem sum_compl_tok_impW (q : Vec d) (τ : ℝ) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (K : Fin n → Vec d) (S : Finset (Fin k)) :
    ∑ i ∈ (tok b S)ᶜ, impW q τ b c K S i = imputedU q τ b c S :=
  imputed_unfetched_sum q τ b c K S

/-- On a set of tokens, the upper corner sums to `z + e^a t` (fetched part `z`,
unfetched imputed part `t`). -/
theorem sum_highW_eq {q : Vec d} {τ : ℝ} {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} {K : Fin n → Vec d} {S : Finset (Fin k)} {r : ℝ}
    (hru : ∀ j ∉ S, ρ j = r) (A : Finset (Fin n)) :
    ∑ i ∈ A, highW q τ b c ρ K S i =
      ∑ i ∈ A.filter (· ∈ tok b S), impW q τ b c K S i +
        Real.exp (‖q‖ * r / τ) * ∑ i ∈ A.filter (· ∉ tok b S), impW q τ b c K S i := by
  rw [← Finset.sum_filter_add_sum_filter_not A (· ∈ tok b S), Finset.mul_sum]
  congr 1
  · refine Finset.sum_congr rfl fun i hi => ?_
    have := mem_tok.mp (Finset.mem_filter.mp hi).2
    simp [highW, halfWidth_of_mem this]
  · refine Finset.sum_congr rfl fun i hi => ?_
    have : b i ∉ S := by simpa [mem_tok] using (Finset.mem_filter.mp hi).2
    simp [highW, halfWidth_of_not_mem hru this]

theorem sum_lowW_eq {q : Vec d} {τ : ℝ} {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} {K : Fin n → Vec d} {S : Finset (Fin k)} {r : ℝ}
    (hru : ∀ j ∉ S, ρ j = r) (A : Finset (Fin n)) :
    ∑ i ∈ A, lowW q τ b c ρ K S i =
      ∑ i ∈ A.filter (· ∈ tok b S), impW q τ b c K S i +
        Real.exp (-(‖q‖ * r / τ)) * ∑ i ∈ A.filter (· ∉ tok b S), impW q τ b c K S i := by
  rw [← Finset.sum_filter_add_sum_filter_not A (· ∈ tok b S), Finset.mul_sum]
  congr 1
  · refine Finset.sum_congr rfl fun i hi => ?_
    have := mem_tok.mp (Finset.mem_filter.mp hi).2
    simp [lowW, halfWidth_of_mem this]
  · refine Finset.sum_congr rfl fun i hi => ?_
    have : b i ∉ S := by simpa [mem_tok] using (Finset.mem_filter.mp hi).2
    simp [lowW, halfWidth_of_not_mem hru this]

/-- **The linear-fractional bound in two numbers.**  With equal unfetched radii `r`,
`x = e^{‖q‖ r/τ}`, `Z = Z_S`, `U = U_c`: for any token set `A` with fetched imputed mass
`z_A` and unfetched imputed mass `t_A`,
`boxVal A = (z_A + x t_A) / (Z + x t_A + (U - t_A)/x) - (z_A + t_A) / (Z + U)`. -/
theorem boxVal_uniform {q : Vec d} {τ : ℝ} {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} {K : Fin n → Vec d} {S : Finset (Fin k)} {r : ℝ}
    (hru : ∀ j ∉ S, ρ j = r) (A : Finset (Fin n)) :
    boxVal (lowW q τ b c ρ K S) (highW q τ b c ρ K S) (imputed q τ b c K S) A =
      (∑ i ∈ A.filter (· ∈ tok b S), impW q τ b c K S i +
          Real.exp (‖q‖ * r / τ) * ∑ i ∈ A.filter (· ∉ tok b S), impW q τ b c K S i) /
          vD (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
            (∑ i ∈ A.filter (· ∉ tok b S), impW q τ b c K S i) -
        (∑ i ∈ A.filter (· ∈ tok b S), impW q τ b c K S i +
            ∑ i ∈ A.filter (· ∉ tok b S), impW q τ b c K S i) /
          (fetchedZ q τ b K S + imputedU q τ b c S) := by
  set z := ∑ i ∈ A.filter (· ∈ tok b S), impW q τ b c K S i
  set t := ∑ i ∈ A.filter (· ∉ tok b S), impW q τ b c K S i
  have hz := sum_filter_mem_add (impW q τ b c K S) A (tok b S)
  have ht := sum_filter_not_mem_add (impW q τ b c K S) A (tok b S)
  rw [sum_tok_impW] at hz
  rw [sum_compl_tok_impW] at ht
  have hlow := sum_lowW_eq (q := q) (τ := τ) (b := b) (c := c) (K := K) hru Aᶜ
  have hQ : ∑ i ∈ A, imputed q τ b c K S i =
      (z + t) / (fetchedZ q τ b K S + imputedU q τ b c S) := by
    rw [imputed_eq_softmaxDist]
    unfold softmaxDist
    rw [← Finset.sum_div, ← Finset.sum_filter_add_sum_filter_not A (· ∈ tok b S)]
    congr 1
    unfold impW
    rw [imputed_normalizer]
  unfold boxVal
  rw [sum_highW_eq hru, hlow, hQ]
  congr 2
  unfold vD
  rw [Real.exp_neg]
  linear_combination hz + (Real.exp (‖q‖ * r / τ))⁻¹ * ht

private theorem boxVal_le_certErr (hn : 0 < n) {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d} (hK : BallClass b c ρ K)
    (S : Finset (Fin k)) (q : Vec d) {τ : ℝ} (hτ : 0 < τ) (A : Finset (Fin n)) :
    boxVal (lowW q τ b c ρ K S) (highW q τ b c ρ K S) (imputed q τ b c K S) A ≤
      certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) := by
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hQ : ∑ i, imputed q τ b c K S i = 1 := softmaxDist_sum (fun _ => Real.exp_pos _)
  have h := boxVal_le_tvDist_vertex (lowW_pos q τ b c ρ K S) (lowW_le_highW hτ c hρ K S)
    hQ A
  rw [← attn_vertexKeys] at h
  have hmem := vertexKeys_mem_ballTwins hρ hK q S A
  exact h.trans (tv_le_certErr ⟨_, hmem⟩ (B := 1)
    (fun K₁ _ K₂ _ => tvDist_attn_le_one q τ K₁ K₂) _ hmem)

/-- **Exact certified error of imputation, equal radii.**  Ball summaries, every
unfetched radius equal to `r ≥ 0`, `τ > 0`, some fetched token.  Write `x = e^a` with
`a = ‖q‖ r / τ`, `Z = Z_S`, `U = U_c`, and for a set `T` of unfetched tokens let
`t_T = ∑_{i ∈ T} e^{⟨q,c_{b i}⟩/τ}` be its imputed mass.  The extreme twin lifting `T` by
`x` and lowering the other unfetched tokens by `1/x` has error at least
`gLift x Z U t_T` (excess on `T`) and `gLower x Z U t_T` (deficit on the rest), and the
certified error is the largest of these:
* every `T` gives `gLift t_T ≤ certErr` and `gLower t_T ≤ certErr`;
* some `T` gives `certErr = max (gLift t_T) (gLower t_T)`.
So the certified error is `max_T max (gLift t_T, gLower t_T)`, a function of the lifted
imputed mass only. -/
theorem imputation_certErr_uniform_exact (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d)
    {τ : ℝ} (hτ : 0 < τ) {r : ℝ} (hru : ∀ j ∉ S, ρ j = r) :
    (∀ T ⊆ (tok b S)ᶜ,
        gLift (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
            (∑ i ∈ T, impW q τ b c K S i) ≤
          certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ∧
        gLower (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
            (∑ i ∈ T, impW q τ b c K S i) ≤
          certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S)) ∧
      ∃ T ⊆ (tok b S)ᶜ,
        certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) =
          max (gLift (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
              (∑ i ∈ T, impW q τ b c K S i))
            (gLower (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)
              (∑ i ∈ T, impW q τ b c K S i)) := by
  set x := Real.exp (‖q‖ * r / τ) with hxdef
  set Z := fetchedZ q τ b K S with hZdef
  set U := imputedU q τ b c S with hUdef
  set E := certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) with hEdef
  set w := impW q τ b c K S with hwdef
  have hx : 0 < x := Real.exp_pos _
  have hw : ∀ i, 0 < w i := fun _ => Real.exp_pos _
  have hZ : 0 < Z := by
    rw [hZdef, ← sum_tok_impW q τ b c K S]
    exact Finset.sum_pos (fun i _ => hw i) hS
  have hU0 : ∀ T ⊆ (tok b S)ᶜ, 0 ≤ ∑ i ∈ T, w i ∧ ∑ i ∈ T, w i ≤ U := fun T hT =>
    ⟨Finset.sum_nonneg fun i _ => (hw i).le, by
      rw [hUdef, ← sum_compl_tok_impW q τ b c K S]
      exact Finset.sum_le_sum_of_subset_of_nonneg hT fun i _ _ => (hw i).le⟩
  have hN : 0 < Z + U := by
    have := (hU0 ∅ (Finset.empty_subset _)).2
    simp at this
    linarith
  have hfilt1 : ∀ T ⊆ (tok b S)ᶜ, T.filter (· ∈ tok b S) = ∅ := fun T hT => by
    ext i
    simp only [Finset.mem_filter, Finset.notMem_empty, iff_false, not_and]
    intro hi
    simpa using hT hi
  have hfilt2 : ∀ T ⊆ (tok b S)ᶜ, T.filter (· ∉ tok b S) = T := fun T hT =>
    Finset.filter_true_of_mem fun i hi => by simpa using hT hi
  have hfilt3 : ∀ T ⊆ (tok b S)ᶜ, (tok b S ∪ T).filter (· ∈ tok b S) = tok b S :=
    fun T hT => by
      ext i
      simp only [Finset.mem_filter, Finset.mem_union]
      constructor
      · exact fun h => h.2
      · exact fun h => ⟨Or.inl h, h⟩
  have hfilt4 : ∀ T ⊆ (tok b S)ᶜ, (tok b S ∪ T).filter (· ∉ tok b S) = T :=
    fun T hT => by
      ext i
      simp only [Finset.mem_filter, Finset.mem_union]
      constructor
      · rintro ⟨h1 | h1, h2⟩
        · exact absurd h1 h2
        · exact h1
      · intro h
        exact ⟨Or.inr h, by simpa using hT h⟩
  have hlower : ∀ T ⊆ (tok b S)ᶜ, gLift x Z U (∑ i ∈ T, w i) ≤ E ∧
      gLower x Z U (∑ i ∈ T, w i) ≤ E := by
    intro T hT
    obtain ⟨ht0, htU⟩ := hU0 T hT
    have hD := vD_pos hx hZ ht0 htU
    constructor
    · have h := boxVal_le_certErr hn hρ hK S q hτ T
      rw [boxVal_uniform hru T, hfilt1 T hT, hfilt2 T hT, Finset.sum_empty, zero_add,
        zero_add] at h
      exact h
    · have h := boxVal_le_certErr hn hρ hK S q hτ (tok b S ∪ T)
      rw [boxVal_uniform hru, hfilt3 T hT, hfilt4 T hT, sum_tok_impW,
        lift_full_eq_gLower hx hD hN] at h
      exact h
  refine ⟨hlower, ?_⟩
  obtain ⟨hEq, -⟩ := imputation_certErr_eq_boxMax hn hρ hK S q hτ
  obtain ⟨A, -, hA⟩ := Finset.exists_mem_eq_sup' (⟨∅, Finset.mem_univ _⟩ :
    (univ : Finset (Finset (Fin n))).Nonempty)
    (boxVal (lowW q τ b c ρ K S) (highW q τ b c ρ K S) (imputed q τ b c K S))
  set T := A.filter (· ∉ tok b S) with hTdef
  have hT : T ⊆ (tok b S)ᶜ := fun i hi => by simpa using (Finset.mem_filter.mp hi).2
  refine ⟨T, hT, le_antisymm ?_ (max_le (hlower T hT).1 (hlower T hT).2)⟩
  rw [hEdef, hEq]
  unfold boxMax
  rw [hA, boxVal_uniform hru A]
  obtain ⟨ht0, htU⟩ := hU0 T hT
  have hzA := sum_filter_mem_add w A (tok b S)
  rw [hwdef, sum_tok_impW] at hzA
  have hz0 : 0 ≤ ∑ i ∈ A.filter (· ∈ tok b S), w i :=
    Finset.sum_nonneg fun i _ => (hw i).le
  have hz0' : 0 ≤ ∑ i ∈ Aᶜ.filter (· ∈ tok b S), w i :=
    Finset.sum_nonneg fun i _ => (hw i).le
  exact affine_le_max hx hz0 (by rw [hwdef] at hz0'; linarith) (vD_pos hx hZ ht0 htU) hN

/-- **Closed-form upper bound, equal radii.**  Under the hypotheses of
`imputation_certErr_uniform_exact` and `a = ‖q‖ r / τ > 0`, `x = e^a`, `N = Z + U`:
`certErr(imputed) ≤ max (gLiftStar x Z U) (gLowerStar x Z U)`, where
`gLiftStar = (x N - √(N (x Z + U)))² / ((x² - 1) N²)` and
`gLowerStar = (√(N (x Z + x² U)) - N)² / ((x² - 1) N²)` are the maxima of `gLift`,
`gLower` over all real lifted masses `t`.  The bound is exact whenever the maximizing `t`
is the imputed mass of some set of unfetched tokens. -/
theorem imputation_certErr_uniform_le_star (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d)
    {τ : ℝ} (hτ : 0 < τ) {r : ℝ} (hru : ∀ j ∉ S, ρ j = r) (ha : 0 < ‖q‖ * r / τ) :
    certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
      max (gLiftStar (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S))
        (gLowerStar (Real.exp (‖q‖ * r / τ)) (fetchedZ q τ b K S) (imputedU q τ b c S)) := by
  obtain ⟨-, T, hT, hE⟩ := imputation_certErr_uniform_exact hn hρ hK hS q hτ hru
  have hx : 1 < Real.exp (‖q‖ * r / τ) := by
    have := Real.add_one_le_exp (‖q‖ * r / τ)
    linarith
  have hw : ∀ i, 0 < impW q τ b c K S i := fun _ => Real.exp_pos _
  have hZ : 0 < fetchedZ q τ b K S := by
    rw [← sum_tok_impW q τ b c K S]
    exact Finset.sum_pos (fun i _ => hw i) hS
  have ht0 : 0 ≤ ∑ i ∈ T, impW q τ b c K S i := Finset.sum_nonneg fun i _ => (hw i).le
  have htU : ∑ i ∈ T, impW q τ b c K S i ≤ imputedU q τ b c S := by
    rw [← sum_compl_tok_impW q τ b c K S]
    exact Finset.sum_le_sum_of_subset_of_nonneg hT fun i _ _ => (hw i).le
  rw [hE]
  exact max_le_max (gLift_le_star hx hZ ht0 htU) (gLower_le_star hx hZ ht0 htU)

/-- **Exact certified error of the sparse output, equal radii.**  With
`x = e^{‖q‖ r/τ}`: `certErr(sparse) = x U_c / (Z_S + x U_c)`, attained by the twin that
lifts every unfetched key to `c_j + (r/‖q‖) q`. -/
theorem sparse_certErr_uniform {b : Fin n → Fin k} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d} (hK : BallClass b c ρ K)
    {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d) {τ : ℝ} (hτ : 0 < τ)
    {r : ℝ} (hru : ∀ j ∉ S, ρ j = r) :
    certErr (attn q τ) (ballTwins b c ρ K S) (sparseOut q τ b K S) =
      Real.exp (‖q‖ * r / τ) * imputedU q τ b c S /
        (fetchedZ q τ b K S + Real.exp (‖q‖ * r / τ) * imputedU q τ b c S) := by
  set x := Real.exp (‖q‖ * r / τ)
  have hB : ∀ K₁ ∈ ballTwins b c ρ K S, ∀ K₂ ∈ ballTwins b c ρ K S,
      tvDist (attn q τ K₁) (attn q τ K₂) ≤ 1 := fun K₁ _ K₂ _ => tvDist_attn_le_one q τ K₁ K₂
  have hT : (ballTwins b c ρ K S).Nonempty := ⟨K, self_mem_ballTwins hK S⟩
  have hw : ∀ i, 0 < impW q τ b c K S i := fun _ => Real.exp_pos _
  have hZ : 0 < fetchedZ q τ b K S := by
    rw [← sum_tok_impW q τ b c K S]
    exact Finset.sum_pos (fun i _ => hw i) hS
  have hU : 0 ≤ imputedU q τ b c S := by
    rw [← sum_compl_tok_impW q τ b c K S]
    exact Finset.sum_nonneg fun i _ => (hw i).le
  have hhigh_c : ∑ i ∈ (tok b S)ᶜ, highW q τ b c ρ K S i = x * imputedU q τ b c S := by
    rw [sum_highW_eq hru, Finset.filter_false_of_mem (fun i hi => by simpa using hi),
      Finset.filter_true_of_mem (fun i hi => by simpa using hi), sum_compl_tok_impW,
      Finset.sum_empty, zero_add]
  have hhigh_f : ∑ i ∈ tok b S, highW q τ b c ρ K S i = fetchedZ q τ b K S := by
    rw [sum_highW_eq hru, Finset.filter_true_of_mem (fun i hi => hi),
      Finset.filter_false_of_mem (fun i hi => by simpa using hi), sum_tok_impW,
      Finset.sum_empty, mul_zero, add_zero]
  apply le_antisymm
  · refine certErr_le_of hT fun K' hK' => ?_
    rw [← sum_compl_attn_eq_tv_sparse hK' hS q τ]
    unfold attn
    rw [sum_softmaxDist_eq, compl_compl]
    have hf : ∑ i ∈ tok b S, Real.exp (score q K' i / τ) = fetchedZ q τ b K S :=
      Finset.sum_congr rfl fun i hi => by simp [score, hK'.2 i (mem_tok.mp hi)]
    have hu : ∑ i ∈ (tok b S)ᶜ, Real.exp (score q K' i / τ) ≤ x * imputedU q τ b c S := by
      rw [← hhigh_c]
      exact Finset.sum_le_sum fun i _ => (twin_weight_mem_box hK' q hτ i).2
    rw [hf, add_comm (fetchedZ q τ b K S)]
    exact frac_le_frac (Finset.sum_nonneg fun i _ => (Real.exp_pos _).le) hZ.le hu le_rfl
      (by positivity) (by positivity)
  · have hmem := vertexKeys_mem_ballTwins hρ hK q S univ
    have h := tv_le_certErr hT hB (sparseOut q τ b K S) hmem
    rw [← sum_compl_attn_eq_tv_sparse hmem hS q τ, attn_vertexKeys, sum_softmaxDist_eq,
      compl_compl] at h
    have hv : vertex (lowW q τ b c ρ K S) (highW q τ b c ρ K S) univ =
        highW q τ b c ρ K S := by
      funext i; simp [vertex]
    rw [hv, hhigh_c, hhigh_f, add_comm (x * _)] at h
    exact h

/-- **Imputation against sparse, equal radii, explicit.**  With `x = e^a`,
`a = ‖q‖ r / τ`, `Z = Z_S`, `U = U_c`:
* `certErr(sparse) = x U / (Z + x U)`;
* `x U / (Z + x U) - U / (Z + U) ≤ certErr(imputed) ≤ (x - 1) U / (Z + x U)`;
* `certErr(imputed) ≤ tanh (a / 2)`.
In terms of the imputed unfetched fraction `μ = U/(Z + U)`, the two-sided bound reads
`(x-1) μ (1-μ) / (1 + (x-1) μ) ≤ certErr(imputed) ≤ (x-1) μ / (1 + (x-1) μ)`, and
`certErr(imputed) / certErr(sparse) ≤ 1 - e^{-a} < 1`. -/
theorem imputation_vs_sparse_uniform (hn : 0 < n) {b : Fin n → Fin k}
    {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {S : Finset (Fin k)} (hS : (tok b S).Nonempty) (q : Vec d)
    {τ : ℝ} (hτ : 0 < τ) {r : ℝ} (hr0 : 0 ≤ r) (hru : ∀ j ∉ S, ρ j = r) :
    certErr (attn q τ) (ballTwins b c ρ K S) (sparseOut q τ b K S) =
        Real.exp (‖q‖ * r / τ) * imputedU q τ b c S /
          (fetchedZ q τ b K S + Real.exp (‖q‖ * r / τ) * imputedU q τ b c S) ∧
      Real.exp (‖q‖ * r / τ) * imputedU q τ b c S /
          (fetchedZ q τ b K S + Real.exp (‖q‖ * r / τ) * imputedU q τ b c S) -
          imputedU q τ b c S / (fetchedZ q τ b K S + imputedU q τ b c S) ≤
        certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ∧
      certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
        (Real.exp (‖q‖ * r / τ) - 1) * imputedU q τ b c S /
          (fetchedZ q τ b K S + Real.exp (‖q‖ * r / τ) * imputedU q τ b c S) ∧
      certErr (attn q τ) (ballTwins b c ρ K S) (imputed q τ b c K S) ≤
        Real.tanh (‖q‖ * r / (2 * τ)) := by
  have hsp := sparse_certErr_uniform hρ hK hS q hτ hru
  have hr : ∀ j ∉ S, ρ j ≤ r := fun j hj => (hru j hj).le
  refine ⟨hsp, ?_, ?_, imputation_certErr_le_tanh hn hK q hτ hr0 hr⟩
  · rw [← hsp]
    exact sparse_sub_le_imputation_certErr hn hK hS q τ
  · have h := imputation_certErr_le_sparse hn hρ hK hS q hτ hr0 hr
    rw [hsp] at h
    refine h.trans (le_of_eq ?_)
    rw [Real.exp_neg]
    have hx : Real.exp (‖q‖ * r / τ) ≠ 0 := (Real.exp_pos _).ne'
    rw [mul_div_assoc', ← mul_assoc]
    congr 1
    field_simp

end Uniform

end TauGap.ImputationExact
