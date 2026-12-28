import TauGap.Basic

/-!
# TauGap.AdaptiveFetch

Two quantitative facts behind cluster routing and sparse-fetch stopping.

* **Temperature-τ sandwich.**  If every key of a finite cluster `C` lies within `ρ`
  of a representative `c` and the query has norm at most `R`, the cluster score mass
  is squeezed between `|C| * exp (⟨q,c⟩ - R * ρ)` and `|C| * exp (⟨q,c⟩ + R * ρ)`.
  Consequently the tempered log-sum-exp is within `R * ρ` of
  `⟨q,c⟩ + τ * log |C|`: as `τ → 0` this is IVF max routing through `c`, and at
  `τ = 1` it is the count-biased attention score `⟨q,c⟩ + log |C|`.  Taking logs gives
  the ball certificate `log (∑_C exp ⟨q,k⟩) ≤ ⟨q,c⟩ + log |C| + R * ρ`; bounding every
  score by an axis-aligned box instead gives the Quest box certificate
  `∑_C exp ⟨q,k⟩ ≤ |C| * exp (∑_j max (q_j kmin_j) (q_j kmax_j))`.

* **Sparse-fetch certificate.**  When only a fetched set `S` of tokens is
  materialized, the renormalized sparse softmax differs from full attention in
  total variation by *exactly* the unfetched mass fraction `Z_U / (Z_S + Z_U)`.
  Any upper bound `Z_U ≤ Z_U_ub` therefore yields a checkable certificate
  `Z_U_ub / (Z_S + Z_U_ub)`, and the attention output moves by at most that
  fraction times the worst unfetched value deviation; with per-token bounds `u i` on
  `exp (s i)` and `d_u i` on `‖v i - o_S‖` it moves by at most
  `(∑_{i ∉ S} u i * d_u i) / Z_S`.  Both output certificates are valid, so the `min`
  that `experiments/stop_attention.py` stops on is formally certified sound.  This is
  the soundness statement behind a `mass_safe` adaptive-stopping rule.
-/

namespace TauGap

open Finset
open scoped BigOperators

/-! ## Temperature-τ sandwich -/

section TemperatureSandwich

variable {ι : Type*} {d : ℕ}

/-- Deviations of a key from the cluster representative bound the deviation of its
score from the representative score. -/
private theorem abs_inner_sub_inner_le {q c y : EuclideanSpace ℝ (Fin d)} {R ρ : ℝ}
    (hR : 0 ≤ R) (hq : ‖q‖ ≤ R) (hy : ‖y - c‖ ≤ ρ) :
    |inner ℝ q y - inner ℝ q c| ≤ R * ρ := by
  rw [← inner_sub_right]
  calc
    |inner ℝ q (y - c)| ≤ ‖q‖ * ‖y - c‖ := abs_real_inner_le_norm _ _
    _ ≤ R * ρ := mul_le_mul hq hy (norm_nonneg _) hR

/-- Mass of a cluster of scores all bounded above by `a`. -/
private theorem sum_exp_le_card_mul_exp {C : Finset ι} {f : ι → ℝ} {a : ℝ}
    (h : ∀ i ∈ C, f i ≤ a) :
    ∑ i ∈ C, Real.exp (f i) ≤ (C.card : ℝ) * Real.exp a := by
  calc
    ∑ i ∈ C, Real.exp (f i) ≤ ∑ _i ∈ C, Real.exp a :=
      Finset.sum_le_sum fun i hi => Real.exp_le_exp.mpr (h i hi)
    _ = (C.card : ℝ) * Real.exp a := by
      rw [Finset.sum_const, nsmul_eq_mul]

/-- Mass of a cluster of scores all bounded below by `a`. -/
private theorem card_mul_exp_le_sum_exp {C : Finset ι} {f : ι → ℝ} {a : ℝ}
    (h : ∀ i ∈ C, a ≤ f i) :
    (C.card : ℝ) * Real.exp a ≤ ∑ i ∈ C, Real.exp (f i) := by
  calc
    (C.card : ℝ) * Real.exp a = ∑ _i ∈ C, Real.exp a := by
      rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ ∑ i ∈ C, Real.exp (f i) :=
      Finset.sum_le_sum fun i hi => Real.exp_le_exp.mpr (h i hi)

/-- **Cluster mass upper bound.**  Every key of `C` within `ρ` of `c` makes the
cluster mass at most `|C| * exp (⟨q,c⟩ + R * ρ)`, i.e. the cluster's log mass is at
most `⟨q,c⟩ + log |C| + R * ρ`.  The nonemptiness and `0 ≤ ρ` hypotheses take part in
no step of the proof — an empty cluster makes both sides zero, and `ρ < 0` makes the
radius hypothesis unsatisfiable.  They are kept for interface uniformity with the
log-space corollary `cluster_log_mass_upper_bound` below, which needs `C` nonempty:
its `log |C|` and the logarithm of the mass require positivity. -/
theorem cluster_mass_upper_bound {C : Finset ι} (_hC : C.Nonempty)
    {k : ι → EuclideanSpace ℝ (Fin d)} {c q : EuclideanSpace ℝ (Fin d)} {R ρ : ℝ}
    (hR : 0 ≤ R) (_hρ : 0 ≤ ρ) (hq : ‖q‖ ≤ R) (hkey : ∀ i ∈ C, ‖k i - c‖ ≤ ρ) :
    ∑ i ∈ C, Real.exp (inner ℝ q (k i)) ≤
      (C.card : ℝ) * Real.exp (inner ℝ q c + R * ρ) := by
  have hpoint : ∀ i ∈ C, inner ℝ q (k i) ≤ inner ℝ q c + R * ρ := by
    intro i hi
    have h := abs_inner_sub_inner_le (d := d) hR hq (hkey i hi)
    linarith [(abs_le.mp h).2]
  exact sum_exp_le_card_mul_exp hpoint

/-- **Cluster log-mass upper bound.**  The log-space form of `cluster_mass_upper_bound`:
if every key of a nonempty cluster `C` lies within `ρ` of `c` and `‖q‖ ≤ R`, then
`log (∑_{i ∈ C} exp ⟨q,k i⟩) ≤ ⟨q,c⟩ + log |C| + R * ρ`.  This is exactly the ball
certificate that `log_mass_upper_bounds` computes as its `ball` branch
(`⟨q,c⟩ + log m + ‖q‖ * ρ`), on which `mass_safe_ball` / `rel_safe_ball` stop. -/
theorem cluster_log_mass_upper_bound {C : Finset ι} (hC : C.Nonempty)
    {k : ι → EuclideanSpace ℝ (Fin d)} {c q : EuclideanSpace ℝ (Fin d)} {R ρ : ℝ}
    (hR : 0 ≤ R) (hρ : 0 ≤ ρ) (hq : ‖q‖ ≤ R) (hkey : ∀ i ∈ C, ‖k i - c‖ ≤ ρ) :
    Real.log (∑ i ∈ C, Real.exp (inner ℝ q (k i))) ≤
      inner ℝ q c + Real.log (C.card : ℝ) + R * ρ := by
  have hmass := cluster_mass_upper_bound hC hR hρ hq hkey
  have hmass_pos : 0 < ∑ i ∈ C, Real.exp (inner ℝ q (k i)) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) hC
  have hcard_pos : 0 < (C.card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr hC
  calc
    Real.log (∑ i ∈ C, Real.exp (inner ℝ q (k i)))
        ≤ Real.log ((C.card : ℝ) * Real.exp (inner ℝ q c + R * ρ)) :=
      Real.log_le_log hmass_pos hmass
    _ = Real.log (C.card : ℝ) + (inner ℝ q c + R * ρ) := by
      rw [Real.log_mul hcard_pos.ne' (Real.exp_pos _).ne', Real.log_exp]
    _ = inner ℝ q c + Real.log (C.card : ℝ) + R * ρ := by ring

/-- **Cluster mass lower bound.**  Every key of `C` within `ρ` of `c` makes the
cluster mass at least `|C| * exp (⟨q,c⟩ - R * ρ)`, i.e. the cluster's log mass is at
least `⟨q,c⟩ + log |C| - R * ρ`.  As for the upper bound, `_hC` and `_hρ` are carried
for interface uniformity only; the inequality itself holds for the empty cluster. -/
theorem cluster_mass_lower_bound {C : Finset ι} (_hC : C.Nonempty)
    {k : ι → EuclideanSpace ℝ (Fin d)} {c q : EuclideanSpace ℝ (Fin d)} {R ρ : ℝ}
    (hR : 0 ≤ R) (_hρ : 0 ≤ ρ) (hq : ‖q‖ ≤ R) (hkey : ∀ i ∈ C, ‖k i - c‖ ≤ ρ) :
    (C.card : ℝ) * Real.exp (inner ℝ q c - R * ρ) ≤
      ∑ i ∈ C, Real.exp (inner ℝ q (k i)) := by
  have hpoint : ∀ i ∈ C, inner ℝ q c - R * ρ ≤ inner ℝ q (k i) := by
    intro i hi
    have h := abs_inner_sub_inner_le (d := d) hR hq (hkey i hi)
    linarith [(abs_le.mp h).1]
  exact card_mul_exp_le_sum_exp hpoint

/-- Coordinate expansion of the real inner product on `EuclideanSpace ℝ (Fin d)`. -/
private theorem inner_eq_sum_coord {d : ℕ} (q y : EuclideanSpace ℝ (Fin d)) :
    inner ℝ q y = ∑ j : Fin d, q j * y j := by
  simp [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, mul_comm]

/-- **Box inner-product bound.**  A key inside the axis-aligned box `[kmin, kmax]`
scores at most the sum of the coordinate-wise worst cases. -/
private theorem inner_le_box_sum {d : ℕ} {q y : EuclideanSpace ℝ (Fin d)}
    {kmin kmax : Fin d → ℝ} (hbox : ∀ j : Fin d, kmin j ≤ y j ∧ y j ≤ kmax j) :
    inner ℝ q y ≤ ∑ j : Fin d, max (q j * kmin j) (q j * kmax j) := by
  rw [inner_eq_sum_coord]
  refine Finset.sum_le_sum fun j _ => ?_
  obtain ⟨hlo, hhi⟩ := hbox j
  rcases le_or_gt 0 (q j) with hq | hq
  · calc
      q j * y j ≤ q j * kmax j := mul_le_mul_of_nonneg_left hhi hq
      _ ≤ max (q j * kmin j) (q j * kmax j) := le_max_right _ _
  · have hneg : q j * y j ≤ q j * kmin j := by
      simpa [mul_comm] using mul_le_mul_of_nonpos_left hlo hq.le
    calc
      q j * y j ≤ q j * kmin j := hneg
      _ ≤ max (q j * kmin j) (q j * kmax j) := le_max_left _ _

/-- **Axis-aligned box mass certificate.**  If every key of `C` lies in the coordinate
box `[kmin, kmax]`, the cluster mass is at most
`|C| * exp (∑_j max (q_j kmin_j) (q_j kmax_j))`.  This is the Quest certificate behind
the `box` branch of `log_mass_upper_bounds` (`∑_j max (q_j kmin_j, q_j kmax_j)
+ log |C|` in log space) and the `mass_safe_box` / `rel_safe_box` stopping rules. -/
theorem cluster_box_mass_upper_bound {C : Finset ι}
    {k : ι → EuclideanSpace ℝ (Fin d)} {q : EuclideanSpace ℝ (Fin d)}
    {kmin kmax : Fin d → ℝ}
    (hbox : ∀ i ∈ C, ∀ j : Fin d, kmin j ≤ k i j ∧ k i j ≤ kmax j) :
    ∑ i ∈ C, Real.exp (inner ℝ q (k i)) ≤
      (C.card : ℝ) * Real.exp (∑ j : Fin d, max (q j * kmin j) (q j * kmax j)) :=
  sum_exp_le_card_mul_exp fun i hi => inner_le_box_sum (hbox i hi)

/-- **Temperature-τ sandwich.**  The tempered log-sum-exp of a cluster with radius
`ρ` lies within `R * ρ` of `⟨q,c⟩ + τ * log |C|`.  The `τ → 0` limit is IVF max
routing through the representative, `⟨q,c⟩`, and `τ = 1` is the count-biased
attention score `⟨q,c⟩ + log |C|`.

Consequently, comparing two clusters by the proxy score `⟨q,c⟩ + τ * log |C|` inherits
up to `R * ρ₁ + R * ρ₂` of ranking slack (at most `2 * R * ρ` when both radii are at
most `ρ`): a proxy gap smaller than that does not decide which cluster carries more
tempered mass. -/
theorem temperature_lse_sandwich {C : Finset ι} (hC : C.Nonempty) {τ : ℝ} (hτ : 0 < τ)
    {k : ι → EuclideanSpace ℝ (Fin d)} {c q : EuclideanSpace ℝ (Fin d)} {R ρ : ℝ}
    (hR : 0 ≤ R) (_hρ : 0 ≤ ρ) (hq : ‖q‖ ≤ R) (hkey : ∀ i ∈ C, ‖k i - c‖ ≤ ρ) :
    |τ * Real.log (∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ)) -
        (inner ℝ q c + τ * Real.log (C.card : ℝ))| ≤ R * ρ := by
  have hcard_pos : 0 < (C.card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr hC
  have hcard_ne : (C.card : ℝ) ≠ 0 := hcard_pos.ne'
  have hSpos : 0 < ∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) hC
  have hpoint_hi : ∀ i ∈ C, inner ℝ q (k i) / τ ≤ inner ℝ q c / τ + R * ρ / τ := by
    intro i hi
    have h := abs_inner_sub_inner_le (d := d) hR hq (hkey i hi)
    have hle : inner ℝ q (k i) ≤ inner ℝ q c + R * ρ := by linarith [(abs_le.mp h).2]
    calc
      inner ℝ q (k i) / τ ≤ (inner ℝ q c + R * ρ) / τ :=
        div_le_div_of_nonneg_right hle hτ.le
      _ = inner ℝ q c / τ + R * ρ / τ := by rw [add_div]
  have hpoint_lo : ∀ i ∈ C, inner ℝ q c / τ - R * ρ / τ ≤ inner ℝ q (k i) / τ := by
    intro i hi
    have h := abs_inner_sub_inner_le (d := d) hR hq (hkey i hi)
    have hle : inner ℝ q c - R * ρ ≤ inner ℝ q (k i) := by linarith [(abs_le.mp h).1]
    calc
      inner ℝ q c / τ - R * ρ / τ = (inner ℝ q c - R * ρ) / τ := by rw [sub_div]
      _ ≤ inner ℝ q (k i) / τ := div_le_div_of_nonneg_right hle hτ.le
  have hupper : ∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ) ≤
      (C.card : ℝ) * Real.exp (inner ℝ q c / τ + R * ρ / τ) :=
    sum_exp_le_card_mul_exp hpoint_hi
  have hlower : (C.card : ℝ) * Real.exp (inner ℝ q c / τ - R * ρ / τ) ≤
      ∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ) :=
    card_mul_exp_le_sum_exp hpoint_lo
  have hlog_upper : Real.log (∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ)) ≤
      inner ℝ q c / τ + R * ρ / τ + Real.log (C.card : ℝ) := by
    calc
      Real.log (∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ))
          ≤ Real.log ((C.card : ℝ) * Real.exp (inner ℝ q c / τ + R * ρ / τ)) :=
        Real.log_le_log hSpos hupper
      _ = Real.log (C.card : ℝ) + (inner ℝ q c / τ + R * ρ / τ) := by
        rw [Real.log_mul hcard_ne (Real.exp_pos _).ne', Real.log_exp]
      _ = inner ℝ q c / τ + R * ρ / τ + Real.log (C.card : ℝ) := by ring
  have hlog_lower : Real.log (C.card : ℝ) + (inner ℝ q c / τ - R * ρ / τ) ≤
      Real.log (∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ)) := by
    calc
      Real.log (C.card : ℝ) + (inner ℝ q c / τ - R * ρ / τ)
          = Real.log ((C.card : ℝ) * Real.exp (inner ℝ q c / τ - R * ρ / τ)) := by
        rw [Real.log_mul hcard_ne (Real.exp_pos _).ne', Real.log_exp]
      _ ≤ Real.log (∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ)) :=
        Real.log_le_log (by positivity) hlower
  have hupper' : τ * Real.log (∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ)) ≤
      inner ℝ q c + τ * Real.log (C.card : ℝ) + R * ρ := by
    have h := mul_le_mul_of_nonneg_left hlog_upper hτ.le
    calc
      τ * Real.log (∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ))
          ≤ τ * (inner ℝ q c / τ + R * ρ / τ + Real.log (C.card : ℝ)) := h
      _ = inner ℝ q c + τ * Real.log (C.card : ℝ) + R * ρ := by
        field_simp
        ring
  have hlower' : inner ℝ q c + τ * Real.log (C.card : ℝ) - R * ρ ≤
      τ * Real.log (∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ)) := by
    have h := mul_le_mul_of_nonneg_left hlog_lower hτ.le
    calc
      inner ℝ q c + τ * Real.log (C.card : ℝ) - R * ρ
          = τ * (Real.log (C.card : ℝ) + (inner ℝ q c / τ - R * ρ / τ)) := by
            field_simp
            ring
      _ ≤ τ * Real.log (∑ i ∈ C, Real.exp (inner ℝ q (k i) / τ)) := h
  rw [abs_le]
  constructor <;> linarith

end TemperatureSandwich

/-! ## Sparse-fetch adaptive stopping certificate -/

section SparseFetch

variable {n dv : ℕ}

/-- Fetched score mass `Z_S = ∑_{i ∈ S} exp (s i)`. -/
noncomputable def fetchedMass (s : Fin n → ℝ) (S : Finset (Fin n)) : ℝ :=
  ∑ i ∈ S, Real.exp (s i)

/-- Unfetched score mass `Z_U = ∑_{i ∉ S} exp (s i)`. -/
noncomputable def unfetchedMass (s : Fin n → ℝ) (S : Finset (Fin n)) : ℝ :=
  ∑ i ∈ Sᶜ, Real.exp (s i)

/-- Sparse-fetch attention weights: the full softmax renormalized over `S` only. -/
noncomputable def sparseSoftmax (s : Fin n → ℝ) (S : Finset (Fin n)) (i : Fin n) : ℝ :=
  if i ∈ S then Real.exp (s i) / fetchedMass s S else 0

theorem fetchedMass_pos {s : Fin n → ℝ} {S : Finset (Fin n)} (hS : S.Nonempty) :
    0 < fetchedMass s S :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) hS

theorem unfetchedMass_nonneg (s : Fin n → ℝ) (S : Finset (Fin n)) :
    0 ≤ unfetchedMass s S :=
  Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le

theorem fetchedMass_add_unfetchedMass (s : Fin n → ℝ) (S : Finset (Fin n)) :
    fetchedMass s S + unfetchedMass s S = ∑ i, Real.exp (s i) := by
  simpa [fetchedMass, unfetchedMass, add_comm] using
    Finset.sum_compl_add_sum S (fun i => Real.exp (s i))

theorem sparseSoftmax_of_mem {s : Fin n → ℝ} {S : Finset (Fin n)} {i : Fin n}
    (hi : i ∈ S) : sparseSoftmax s S i = Real.exp (s i) / fetchedMass s S := by
  simp only [sparseSoftmax, hi, if_true]

theorem sparseSoftmax_of_not_mem {s : Fin n → ℝ} {S : Finset (Fin n)} {i : Fin n}
    (hi : i ∉ S) : sparseSoftmax s S i = 0 := by
  simp only [sparseSoftmax, hi, if_false]

/-- The sparse-fetch weights sum to one. -/
theorem sparseSoftmax_sum {s : Fin n → ℝ} {S : Finset (Fin n)} (hS : S.Nonempty) :
    ∑ i, sparseSoftmax s S i = 1 := by
  have hne : fetchedMass s S ≠ 0 := (fetchedMass_pos hS).ne'
  have hzero : ∀ x ∈ (Finset.univ : Finset (Fin n)), x ∉ S → sparseSoftmax s S x = 0 :=
    fun x _ hx => sparseSoftmax_of_not_mem hx
  calc
    ∑ i, sparseSoftmax s S i = ∑ i ∈ S, sparseSoftmax s S i :=
      (Finset.sum_subset (Finset.subset_univ S) hzero).symm
    _ = ∑ i ∈ S, Real.exp (s i) / fetchedMass s S := by
      apply Finset.sum_congr rfl
      intro i hi
      exact sparseSoftmax_of_mem hi
    _ = (∑ i ∈ S, Real.exp (s i)) / fetchedMass s S := (Finset.sum_div _ _ _).symm
    _ = 1 := by
      unfold fetchedMass
      exact div_self (ne_of_gt (Finset.sum_pos (fun i _ => Real.exp_pos _) hS))

/-- **Exact sparse-fetch total-variation identity.**  Dropping the unfetched tokens
and renormalizing moves the attention distribution by exactly the unfetched mass
fraction `Z_U / (Z_S + Z_U)`. -/
theorem sparse_fetch_tv_eq_unfetched_mass {s : Fin n → ℝ} {S : Finset (Fin n)}
    (hS : S.Nonempty) :
    tvDist (softmaxDist fun i => Real.exp (s i)) (sparseSoftmax s S) =
      unfetchedMass s S / (fetchedMass s S + unfetchedMass s S) := by
  haveI : Nonempty (Fin n) := by
    obtain ⟨i0, _hi0⟩ := hS
    exact ⟨i0⟩
  set e : Fin n → ℝ := fun i => Real.exp (s i) with he
  have hepos : ∀ i, 0 < e i := fun i => Real.exp_pos _
  have hZeq : (∑ i, e i) = unfetchedMass s S + fetchedMass s S := by
    rw [add_comm, ← fetchedMass_add_unfetchedMass]
  have hZSpos : 0 < fetchedMass s S := fetchedMass_pos hS
  have hZpos : 0 < ∑ i, e i := by
    rw [hZeq]
    linarith [unfetchedMass_nonneg s S]
  have hp : ∀ i, softmaxDist e i = e i / ∑ j, e j := fun _ => rfl
  have hq : ∀ i, sparseSoftmax s S i = if i ∈ S then e i / fetchedMass s S else 0 := by
    intro i
    simp only [sparseSoftmax, he]
  have hpsum : ∑ i, softmaxDist e i = 1 := softmaxDist_sum hepos
  have hqsum : ∑ i, sparseSoftmax s S i = 1 := sparseSoftmax_sum hS
  have result : tvDist (softmaxDist e) (sparseSoftmax s S) =
      unfetchedMass s S / (fetchedMass s S + unfetchedMass s S) := by
    rw [tvDist_eq_pos_part hpsum hqsum]
    set F := Finset.univ.filter (fun i => sparseSoftmax s S i ≤ softmaxDist e i) with hF
    have hsub : Sᶜ ⊆ F := by
      intro i hi
      have hin : i ∉ S := by simpa using hi
      rw [hF]
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      rw [hq i, hp i, if_neg hin]
      positivity
    have hZle : fetchedMass s S ≤ ∑ i, e i := by
      rw [hZeq]
      linarith [unfetchedMass_nonneg s S]
    have hzero : ∀ i ∈ F, i ∉ Sᶜ → softmaxDist e i - sparseSoftmax s S i = 0 := by
      intro i hi hinc
      have hiS : i ∈ S := by simpa using hinc
      have hle : sparseSoftmax s S i ≤ softmaxDist e i := by
        rw [hF] at hi
        exact (Finset.mem_filter.mp hi).2
      have hnonpos : softmaxDist e i - sparseSoftmax s S i ≤ 0 := by
        rw [hp i, hq i, if_pos hiS, sub_nonpos]
        rw [div_le_div_iff₀ hZpos hZSpos]
        exact mul_le_mul_of_nonneg_left hZle (le_of_lt (hepos i))
      linarith
    have hsum_eq : (∑ i ∈ F, (softmaxDist e i - sparseSoftmax s S i)) =
        ∑ i ∈ Sᶜ, (softmaxDist e i - sparseSoftmax s S i) :=
      (Finset.sum_subset hsub hzero).symm
    have hval : ∑ i ∈ Sᶜ, (softmaxDist e i - sparseSoftmax s S i) =
        unfetchedMass s S / (fetchedMass s S + unfetchedMass s S) := by
      have hzero_out : ∀ i ∈ Sᶜ, sparseSoftmax s S i = 0 := by
        intro i hi
        exact sparseSoftmax_of_not_mem (by simpa using hi)
      have h1 : ∑ i ∈ Sᶜ, (softmaxDist e i - sparseSoftmax s S i) =
          ∑ i ∈ Sᶜ, softmaxDist e i := by
        apply Finset.sum_congr rfl
        intro i hi
        rw [hzero_out i hi, sub_zero]
      calc
        ∑ i ∈ Sᶜ, (softmaxDist e i - sparseSoftmax s S i)
            = ∑ i ∈ Sᶜ, softmaxDist e i := h1
        _ = ∑ i ∈ Sᶜ, e i / (∑ j, e j) := by
          apply Finset.sum_congr rfl
          intro i _
          exact hp i
        _ = (∑ i ∈ Sᶜ, e i) / (∑ j, e j) := (Finset.sum_div _ _ _).symm
        _ = unfetchedMass s S / (fetchedMass s S + unfetchedMass s S) := by
          rw [hZeq, add_comm]
          simp only [unfetchedMass, he]
    rw [hsum_eq]
    exact hval
  rw [he] at result
  exact result

/-- **Sparse-fetch total-variation certificate.**  A certified unfetched-mass bound
`Z_U ≤ Z_U_ub` gives the checkable certificate `Z_U_ub / (Z_S + Z_U_ub)` on the
total-variation error of sparse fetch.  Here `hZU_ub : 0 ≤ ZU_ub` is what makes the
certified denominator `Z_S + Z_U_ub` positive, so the certificate is a number in
`[0, 1]` rather than a possibly negative ratio. -/
theorem sparse_fetch_tv_le_mass_bound {s : Fin n → ℝ} {S : Finset (Fin n)}
    (hS : S.Nonempty) {ZU_ub : ℝ} (hZU_ub : 0 ≤ ZU_ub)
    (hZU_le : unfetchedMass s S ≤ ZU_ub) :
    tvDist (softmaxDist fun i => Real.exp (s i)) (sparseSoftmax s S) ≤
      ZU_ub / (fetchedMass s S + ZU_ub) := by
  rw [sparse_fetch_tv_eq_unfetched_mass hS]
  have hA : 0 < fetchedMass s S := fetchedMass_pos hS
  have hB : 0 ≤ unfetchedMass s S := unfetchedMass_nonneg s S
  have hden1 : 0 < fetchedMass s S + unfetchedMass s S := by linarith
  have hden2 : 0 < fetchedMass s S + ZU_ub := add_pos_of_pos_of_nonneg hA hZU_ub
  rw [div_le_div_iff₀ hden1 hden2]
  nlinarith [mul_le_mul_of_nonneg_right hZU_le (le_of_lt hA)]

/-- **Output-gap decomposition.**  The full attention output minus the sparse output is
exactly the unfetched mass, re-weighted at the sparse output: for `i ∈ S` the full
weight `e_i / Z` equals `(A / Z) * (e_i / A)`, so the fetched part contributes
`(A / Z) • o_S`, the remaining `(1 - A / Z) • o_S = -(B / Z) • o_S` cancels against
the unfetched weights, and only `(e_i / Z) • (v_i - o_S)` survives for `i ∉ S`. -/
private theorem full_sub_sparse_eq_sum_compl {s : Fin n → ℝ} {S : Finset (Fin n)}
    {v : Fin n → EuclideanSpace ℝ (Fin dv)} (hS : S.Nonempty) :
    (∑ i, softmaxDist (fun i => Real.exp (s i)) i • v i) -
        (∑ i, sparseSoftmax s S i • v i) =
      ∑ i ∈ Sᶜ, (Real.exp (s i) / (∑ j, Real.exp (s j))) •
        (v i - ∑ j, sparseSoftmax s S j • v j) := by
  haveI : Nonempty (Fin n) := by
    obtain ⟨i0, _hi0⟩ := hS
    exact ⟨i0⟩
  set e : Fin n → ℝ := fun i => Real.exp (s i) with he
  set A := fetchedMass s S with hAdef
  set B := unfetchedMass s S with hBdef
  set oS := ∑ i, sparseSoftmax s S i • v i with hOS
  set Z := ∑ i, e i with hZ
  have hApos : 0 < A := by rw [hAdef]; exact fetchedMass_pos hS
  have hBnonneg : 0 ≤ B := by rw [hBdef]; exact unfetchedMass_nonneg s S
  have hZeq : Z = B + A := by
    rw [hZ, hBdef, hAdef, add_comm, ← fetchedMass_add_unfetchedMass]
  have hZpos : 0 < Z := by rw [hZeq]; linarith
  have hZne : Z ≠ 0 := hZpos.ne'
  have hAne : A ≠ 0 := hApos.ne'
  have hq : ∀ i, sparseSoftmax s S i = if i ∈ S then e i / A else 0 := by
    intro i
    rw [hAdef]
    simp only [sparseSoftmax, he]
  have hp : ∀ i, softmaxDist e i = e i / Z := by
    intro i
    simp only [softmaxDist, hZ]
  have hSsum : ∑ i ∈ S, (e i / A) • v i = oS := by
    have h1 : ∑ i ∈ S, (e i / A) • v i = ∑ i ∈ S, sparseSoftmax s S i • v i := by
      apply Finset.sum_congr rfl
      intro i hi
      rw [hq i, if_pos hi]
    have h2 : ∑ i ∈ S, sparseSoftmax s S i • v i = ∑ i, sparseSoftmax s S i • v i :=
      Finset.sum_subset (Finset.subset_univ S)
        (fun x _ hx => by rw [hq x, if_neg hx]; exact zero_smul ℝ (v x))
    rw [h1, h2, ← hOS]
  have hSpart : ∑ i ∈ S, softmaxDist e i • v i = (A / Z) • oS := by
    have hcoef : ∀ i, (A / Z) * (e i / A) = e i / Z := by
      intro i
      field_simp
    calc
      ∑ i ∈ S, softmaxDist e i • v i = ∑ i ∈ S, (e i / Z) • v i := by
        apply Finset.sum_congr rfl
        intro i _
        rw [hp i]
      _ = ∑ i ∈ S, (A / Z) • ((e i / A) • v i) := by
        apply Finset.sum_congr rfl
        intro i _
        rw [smul_smul, hcoef i]
      _ = (A / Z) • ∑ i ∈ S, (e i / A) • v i := (Finset.smul_sum).symm
      _ = (A / Z) • oS := by rw [hSsum]
  have hBv : ∑ i ∈ Sᶜ, (e i / Z) • v i = (1 / Z) • ∑ i ∈ Sᶜ, e i • v i := by
    calc
      ∑ i ∈ Sᶜ, (e i / Z) • v i = ∑ i ∈ Sᶜ, (1 / Z) • (e i • v i) := by
        apply Finset.sum_congr rfl
        intro i _
        rw [smul_smul]
        congr 1
        field_simp
      _ = (1 / Z) • ∑ i ∈ Sᶜ, e i • v i := (Finset.smul_sum).symm
  have hnotS : ∑ i ∈ Sᶜ, softmaxDist e i • v i = (1 / Z) • ∑ i ∈ Sᶜ, e i • v i := by
    calc
      ∑ i ∈ Sᶜ, softmaxDist e i • v i = ∑ i ∈ Sᶜ, (e i / Z) • v i := by
        apply Finset.sum_congr rfl
        intro i _
        rw [hp i]
      _ = (1 / Z) • ∑ i ∈ Sᶜ, e i • v i := hBv
  have hsplit : ∑ i, softmaxDist e i • v i =
      ∑ i ∈ S, softmaxDist e i • v i + ∑ i ∈ Sᶜ, softmaxDist e i • v i := by
    rw [add_comm, ← Finset.sum_compl_add_sum]
  have hfull : ∑ i, softmaxDist e i • v i =
      (A / Z) • oS + (1 / Z) • ∑ i ∈ Sᶜ, e i • v i := by
    rw [hsplit, hSpart, hnotS]
  have hsumZ : ∑ i ∈ Sᶜ, e i / Z = B / Z := by
    rw [← Finset.sum_div, hBdef]
    simp only [unfetchedMass, he]
  have hAZ : A / Z - 1 = -(B / Z) := by
    rw [eq_neg_iff_add_eq_zero]
    field_simp
    rw [hZeq]
    ring
  have hstep : (A / Z) • oS - oS = -(∑ i ∈ Sᶜ, (e i / Z) • oS) := by
    have h1 : (A / Z) • oS - oS = ((A / Z) - 1) • oS := by
      rw [sub_smul, one_smul]
    rw [h1, hAZ, ← hsumZ, ← Finset.sum_smul, neg_smul]
  have hid : (∑ i, softmaxDist e i • v i) - oS = ∑ i ∈ Sᶜ, (e i / Z) • (v i - oS) := by
    have hnear : (A / Z) • oS + (1 / Z) • ∑ i ∈ Sᶜ, e i • v i - oS =
        ∑ i ∈ Sᶜ, (e i / Z) • v i - ∑ i ∈ Sᶜ, (e i / Z) • oS := by
      have lhs_eq : (A / Z) • oS + (1 / Z) • ∑ i ∈ Sᶜ, e i • v i - oS =
          ((A / Z) • oS - oS) + ∑ i ∈ Sᶜ, (e i / Z) • v i := by
        rw [← hBv]
        abel
      rw [lhs_eq, hstep]
      abel
    rw [hfull, hnear, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [smul_sub]
  exact hid

/-- **Norm of the output gap.**  Triangle inequality on the decomposition above: only
the unfetched tokens contribute, each weighted by its full-softmax weight. -/
private theorem norm_full_sub_sparse_le {s : Fin n → ℝ} {S : Finset (Fin n)}
    {v : Fin n → EuclideanSpace ℝ (Fin dv)} (hS : S.Nonempty) :
    ‖(∑ i, softmaxDist (fun i => Real.exp (s i)) i • v i) -
        (∑ i, sparseSoftmax s S i • v i)‖ ≤
      ∑ i ∈ Sᶜ, (Real.exp (s i) / (∑ j, Real.exp (s j))) *
        ‖v i - (∑ j, sparseSoftmax s S j • v j)‖ := by
  have hZpos : 0 < ∑ j, Real.exp (s j) := by
    rw [← fetchedMass_add_unfetchedMass s S]
    linarith [fetchedMass_pos (s := s) hS, unfetchedMass_nonneg s S]
  rw [full_sub_sparse_eq_sum_compl hS]
  calc
    ‖∑ i ∈ Sᶜ, (Real.exp (s i) / (∑ j, Real.exp (s j))) •
        (v i - ∑ j, sparseSoftmax s S j • v j)‖
        ≤ ∑ i ∈ Sᶜ, ‖(Real.exp (s i) / (∑ j, Real.exp (s j))) •
            (v i - ∑ j, sparseSoftmax s S j • v j)‖ := norm_sum_le _ _
    _ = ∑ i ∈ Sᶜ, (Real.exp (s i) / (∑ j, Real.exp (s j))) *
          ‖v i - ∑ j, sparseSoftmax s S j • v j‖ := by
      apply Finset.sum_congr rfl
      intro i _
      rw [norm_smul, Real.norm_eq_abs,
        abs_of_nonneg (div_nonneg (Real.exp_pos _).le hZpos.le)]

/-- **Sparse-fetch output certificate.**  If every unfetched value is within `D_U` of
the sparse output, then the full attention output differs from the sparse one by at
most `Z_U_ub / (Z_S + Z_U_ub) * D_U`.  Centering the values at the sparse output is
enough: no bound on the fetched values is required. -/
theorem sparse_fetch_output_bound {s : Fin n → ℝ} {S : Finset (Fin n)}
    {v : Fin n → EuclideanSpace ℝ (Fin dv)} (hS : S.Nonempty)
    {D_U ZU_ub : ℝ} (hD_U : 0 ≤ D_U) (hZU_ub : 0 ≤ ZU_ub)
    (hv : ∀ i, i ∉ S → ‖v i - (∑ j, sparseSoftmax s S j • v j)‖ ≤ D_U)
    (hZU_le : unfetchedMass s S ≤ ZU_ub) :
    ‖(∑ i, softmaxDist (fun i => Real.exp (s i)) i • v i) -
        (∑ i, sparseSoftmax s S i • v i)‖ ≤
      (ZU_ub / (fetchedMass s S + ZU_ub)) * D_U := by
  haveI : Nonempty (Fin n) := by
    obtain ⟨i0, _hi0⟩ := hS
    exact ⟨i0⟩
  set e : Fin n → ℝ := fun i => Real.exp (s i) with he
  set A := fetchedMass s S with hAdef
  set B := unfetchedMass s S with hBdef
  set oS := ∑ i, sparseSoftmax s S i • v i with hOS
  set Z := ∑ i, e i with hZ
  have hApos : 0 < A := by rw [hAdef]; exact fetchedMass_pos hS
  have hBnonneg : 0 ≤ B := by rw [hBdef]; exact unfetchedMass_nonneg s S
  have hZeq : Z = B + A := by
    rw [hZ, hBdef, hAdef, add_comm, ← fetchedMass_add_unfetchedMass]
  have hZpos : 0 < Z := by rw [hZeq]; linarith
  have hsumZ : ∑ i ∈ Sᶜ, e i / Z = B / Z := by
    rw [← Finset.sum_div, hBdef]
    simp only [unfetchedMass, he]
  have hid : (∑ i, softmaxDist e i • v i) - oS = ∑ i ∈ Sᶜ, (e i / Z) • (v i - oS) :=
    full_sub_sparse_eq_sum_compl hS
  have hnorm : ‖∑ i ∈ Sᶜ, (e i / Z) • (v i - oS)‖ ≤ (B / Z) * D_U := by
    have hnonneg : ∀ i ∈ Sᶜ, 0 ≤ e i / Z := fun i _ => by positivity
    calc
      ‖∑ i ∈ Sᶜ, (e i / Z) • (v i - oS)‖ ≤ ∑ i ∈ Sᶜ, ‖(e i / Z) • (v i - oS)‖ :=
        norm_sum_le _ _
      _ = ∑ i ∈ Sᶜ, e i / Z * ‖v i - oS‖ := by
        apply Finset.sum_congr rfl
        intro i hi
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hnonneg i hi)]
      _ ≤ ∑ i ∈ Sᶜ, e i / Z * D_U := by
        apply Finset.sum_le_sum
        intro i hi
        have hi' : i ∉ S := by simpa using hi
        have hvle : ‖v i - oS‖ ≤ D_U := by
          rw [hOS]
          exact hv i hi'
        exact mul_le_mul_of_nonneg_left hvle (hnonneg i hi)
      _ = (∑ i ∈ Sᶜ, e i / Z) * D_U := (Finset.sum_mul _ _ _).symm
      _ = (B / Z) * D_U := by rw [hsumZ]
  have hb_le : B ≤ ZU_ub := by rw [hBdef]; exact hZU_le
  have hratio : B / Z ≤ ZU_ub / (A + ZU_ub) := by
    rw [hZeq]
    rw [div_le_div_iff₀ (by linarith) (add_pos_of_pos_of_nonneg hApos hZU_ub)]
    nlinarith [mul_le_mul_of_nonneg_right hb_le (le_of_lt hApos)]
  have hmain : ‖(∑ i, softmaxDist e i • v i) - oS‖ ≤
      (ZU_ub / (A + ZU_ub)) * D_U := by
    calc
      ‖(∑ i, softmaxDist e i • v i) - oS‖ =
          ‖∑ i ∈ Sᶜ, (e i / Z) • (v i - oS)‖ := by rw [hid]
      _ ≤ (B / Z) * D_U := hnorm
      _ ≤ (ZU_ub / (A + ZU_ub)) * D_U := mul_le_mul_of_nonneg_right hratio hD_U
  rw [he, hOS, hAdef] at hmain
  exact hmain

/-- **Per-token sparse-fetch output certificate.**  If every unfetched token comes with
its own value-distance bound `d_u i` and score-weight bound `u i ≥ exp (s i)`, then
`‖o_full - o_S‖ ≤ (∑_{i ∉ S} u i * d_u i) / Z_S`.  Grouping the unfetched tokens by a
common mass bound and a common distance bound recovers the mass-ratio form above; the
two bounds are independent, so the `min` that `stop_attention.py` takes of its
`alt_ball` / `alt_box` numerator bound and its mass-ratio bound is a valid
certificate. -/
theorem sparse_fetch_output_bound_per_token {s : Fin n → ℝ} {S : Finset (Fin n)}
    {v : Fin n → EuclideanSpace ℝ (Fin dv)} (hS : S.Nonempty)
    {d_u u : Fin n → ℝ}
    (hd_u : ∀ i, i ∉ S → 0 ≤ d_u i ∧ ‖v i - (∑ j, sparseSoftmax s S j • v j)‖ ≤ d_u i)
    (hu : ∀ i, i ∉ S → Real.exp (s i) ≤ u i) :
    ‖(∑ i, softmaxDist (fun i => Real.exp (s i)) i • v i) -
        (∑ i, sparseSoftmax s S i • v i)‖ ≤
      (∑ i ∈ Sᶜ, u i * d_u i) / fetchedMass s S := by
  have hApos : 0 < fetchedMass s S := fetchedMass_pos hS
  have hAleZ : fetchedMass s S ≤ ∑ j, Real.exp (s j) := by
    rw [← fetchedMass_add_unfetchedMass s S]
    linarith [unfetchedMass_nonneg s S]
  have hterm : ∑ i ∈ Sᶜ, (Real.exp (s i) / (∑ j, Real.exp (s j))) *
        ‖v i - (∑ j, sparseSoftmax s S j • v j)‖ ≤
      ∑ i ∈ Sᶜ, (u i / fetchedMass s S) * d_u i := by
    refine Finset.sum_le_sum fun i hi => ?_
    have hi' : i ∉ S := by simpa using hi
    obtain ⟨hd0, hdv⟩ := hd_u i hi'
    have hweight : Real.exp (s i) / (∑ j, Real.exp (s j)) ≤ u i / fetchedMass s S :=
      le_trans (div_le_div_of_nonneg_left (Real.exp_pos _).le hApos hAleZ)
        (div_le_div_of_nonneg_right (hu i hi') hApos.le)
    calc
      (Real.exp (s i) / (∑ j, Real.exp (s j))) *
          ‖v i - (∑ j, sparseSoftmax s S j • v j)‖
          ≤ (Real.exp (s i) / (∑ j, Real.exp (s j))) * d_u i :=
        mul_le_mul_of_nonneg_left hdv
          (div_nonneg (Real.exp_pos _).le
            (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le))
      _ ≤ (u i / fetchedMass s S) * d_u i := mul_le_mul_of_nonneg_right hweight hd0
  calc
    ‖(∑ i, softmaxDist (fun i => Real.exp (s i)) i • v i) -
        (∑ i, sparseSoftmax s S i • v i)‖
        ≤ ∑ i ∈ Sᶜ, (Real.exp (s i) / (∑ j, Real.exp (s j))) *
            ‖v i - (∑ j, sparseSoftmax s S j • v j)‖ := norm_full_sub_sparse_le hS
    _ ≤ ∑ i ∈ Sᶜ, (u i / fetchedMass s S) * d_u i := hterm
    _ = (∑ i ∈ Sᶜ, u i * d_u i) / fetchedMass s S := by
      simp only [div_mul_eq_mul_div]
      rw [← Finset.sum_div]

end SparseFetch

end TauGap
