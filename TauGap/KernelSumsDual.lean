import TauGap.KernelSumsGeneral

/-!
# TauGap.KernelSumsDual

Exact dual-tree (query-node) criteria, a strictness instance, and queries inside a ball
with exact (attained) radius, for the price of certainty of kernel sums
(`TauGap.KernelSums`, `TauGap.KernelSumsGeneral`).

## Pattern ranges

`TauGap.KernelSumsGeneral.NodeRange` bounds each *point* of a node and fills a node with a
single point.  With exact-radius summaries and a query inside a ball, the extremal node is
not constant (all points but one at the query, one on the sphere), so here the extremes are
whole node *patterns* `Hi Lo : HInst Y n` (`PatRange`): every consistent node has mass
between that of `Lo j` and `Hi j`, and overwriting any set of nodes with their `Hi` (or
`Lo`) pattern keeps consistency.  `patRange_of_nodeRange` shows this generalises
`NodeRange`.  For pattern ranges:

* `pat_frac_cert_iff`: a sound fraction certificate declares at `(D, S)` iff
  `∑_U N / (∑_S M + ∑_U N) ≤ ε` (`N j` the mass of `Hi j`, `M` the exact masses);
* `pat_must_expand_iff`: every sound fraction certificate expands `j` iff
  `ε < fracPrice j = N j / (N j + ∑_{i ≠ j} M i)`;
* `pat_rel_cert_iff`, `pat_must_expand_rel_iff`: the relative-error analogues
  (`F j` the mass of `Lo j`): node `j` is forced iff
  `ε (2 ∑_{i ≠ j} M i + N j + F j) < N j - F j`.

## Dual tree, exact

A dual certificate makes one declaration for a whole query set `Q` and must be sound for
every `q ∈ Q` (`DualFracCertificate`, `DualRelCertificate` of `KernelSumsGeneral`).

* `dual_pat_frac_cert_iff`, `dual_rel_cert_iff`: the dual can declare at `(D, S)` iff
  every `q ∈ Q` can;
* `dual_must_expand_iff`: every sound dual fraction certificate expands `j` iff
  `∃ q ∈ Q, ε < fracPrice_q j`; `dual_must_expand_iff_sSup`: iff
  `ε < sup_{q ∈ Q} fracPrice_q j` (the dual per-node price is the supremum of the
  single-query prices);
* `dual_must_expand_rel_iff`, `dual_must_expand_rel_iff_sSup`: the relative-error
  analogues;
* `dual_must_expand_all_iff`: the dual must expand every node iff every node is forced at
  some query (the forced set of the dual is the union of the single-query forced sets).

## Strictness

`dual_price_strict`: two reference points `μ 0 ≠ μ 1` (zero-radius summaries), query node
`Q = {μ 0, μ 1}`, bandwidth `h ≠ 0`, `g = exp(-‖μ 0 - μ 1‖²/h²)`, any
`g/(1+g) ≤ ε < 1/(1+g)` (e.g. `ε = 1/2`, `half_mem_strict_window`).  Every sound dual
certificate reads both nodes, while for each query of the node some sound single-query
certificate reads exactly one node and none reads zero: the dual price (2 nodes) is strictly
larger than every single-query price (1 node).

## Gaussian KDE with exact-radius summaries, mixed inside/outside nodes

`BallCons μ ρ` (centre, attained radius, count).  For a query `xq` with `δ j = ‖xq - μ j‖ > 0`
and `g j = exp(-(δ j - ρ j)²/h²)`, `gauss_exact_patRange` gives the exact per-node range:
`topMass j = (n j - 1) + g j` if `δ j ≤ ρ j` (query inside the ball: `n j - 1` points at the
query, one on the sphere at distance `ρ j - δ j`), `topMass j = n j g j` otherwise, and
`farMass j = n j exp(-(δ j + ρ j)²/h²)`.  Headlines for mixed nodes at different distances:
`kde_exact_frac_iff`, `kde_exact_must_expand_iff`, `kde_exact_must_expand_rel_iff`, and the
comparison `kde_exact_forced_imp_contain` with containment-only summaries.

`kde_exact_inside_window`: `k ≥ 2` nodes of `m ≥ 1` points, all at distance `0 < δ ≤ ρ`,
`x' = exactRatio m δ ρ h = m e^{-(δ+ρ)²/h²} / ((m-1) + e^{-(ρ-δ)²/h²})`: on the instance with
node `j0` at its top pattern and the others at their far poles, node `j0` alone leaves
fraction `(k-1)x'/(1+(k-1)x')`, all sound fraction certificates expand all nodes iff
`ε < 1/(2+(k-2)x')`, all sound relative-error estimators iff `ε < (1-x')/(3+(2k-3)x')`.
`insideRatio_le_exactRatio`, `exactRatio_le_kdeRatio`, `exactRatio_one`:
`e^{-(δ+ρ)²/h²} ≤ x' ≤ e^{-4δρ/h²}`, with equality on the right for `m = 1`; so
(`exact_window_nested`) the exact-radius window lies inside the containment-only window.

## Dual tree over a query ball

`kde_dual_must_expand_iff` (+ `_sSup`, `_rel_iff`): for any query set avoiding the centres,
the exact dual criterion in terms of the explicit supremum of the KDE single-query prices.
`kde_dual_ball_bounds`: for the query ball `(cq, r)` with `ρ i + r ≤ ‖cq - μ i‖` and
`r < ‖cq - μ i‖`, closed-form instance bounds `L j ≤ sup_q price_q j ≤ U j`, with
`L j`, `U j` reducing, by inspection of the definitions (not a theorem here), to the
single-query price at `cq` when `r = 0`.

The twin argument is the adversary argument of Fagin, Lotem and Naor; the dual-tree
setting is that of Gray and Moore.
-/

namespace TauGap.KernelSumsDual

open Finset
open scoped BigOperators
open TauGap.KernelSumsGeneral

/-! ## Pattern ranges -/

section Abstract

variable {Y : Type*} {k : ℕ} {n : Fin k → ℕ}

/-- Overwrite the nodes in `U` with the node patterns of `P`. -/
def fillPat (D P : HInst Y n) (U : Finset (Fin k)) : HInst Y n :=
  fun j => if j ∈ U then P j else D j

/-- Mass range of every node, with both extremes attained by overwriting whole nodes with
the patterns `Hi`, `Lo`. -/
structure PatRange (w : Y → ℝ) (Cons : HInst Y n → Prop) (Hi Lo : HInst Y n) : Prop where
  nonneg : ∀ D, Cons D → ∀ j t, 0 ≤ w (D j t)
  lo_nonneg : ∀ j, 0 ≤ nodeMass w Lo j
  lo_le : ∀ D, Cons D → ∀ j, nodeMass w Lo j ≤ nodeMass w D j
  le_hi : ∀ D, Cons D → ∀ j, nodeMass w D j ≤ nodeMass w Hi j
  fill_hi : ∀ D, Cons D → ∀ U, Cons (fillPat D Hi U)
  fill_lo : ∀ D, Cons D → ∀ U, Cons (fillPat D Lo U)

variable {w : Y → ℝ} {Cons : HInst Y n → Prop} {Hi Lo : HInst Y n}

/-- The constant pattern of a point family. -/
def constPat (p : Fin k → Y) : HInst Y n := fun j _ => p j

theorem nodeMass_constPat (w : Y → ℝ) (p : Fin k → Y) (j : Fin k) :
    nodeMass w (constPat (n := n) p) j = poleMass n w p j := by
  simp [nodeMass, constPat, poleMass]

/-- A per-point `NodeRange` is a pattern range with constant patterns. -/
theorem patRange_of_nodeRange {hi lo : Fin k → Y} (hR : NodeRange w Cons hi lo) :
    PatRange w Cons (constPat hi) (constPat lo) where
  nonneg D hD j t := weight_nonneg hR hD j t
  lo_nonneg j := by rw [nodeMass_constPat]; exact poleMass_lo_nonneg hR j
  lo_le D hD j := by rw [nodeMass_constPat]; exact poleMass_lo_le_nodeMass hR hD j
  le_hi D hD j := by rw [nodeMass_constPat]; exact poleMass_le_nodeMass_hi hR hD j
  fill_hi D hD U := hR.fill_hi D hD U
  fill_lo D hD U := hR.fill_lo D hD U

theorem nodeMass_fillPat (w : Y → ℝ) (D P : HInst Y n) (U : Finset (Fin k)) (j : Fin k) :
    nodeMass w (fillPat D P U) j = if j ∈ U then nodeMass w P j else nodeMass w D j := by
  by_cases hj : j ∈ U <;> simp [nodeMass, fillPat, hj]

theorem agree_fillPat {D : HInst Y n} {U S : Finset (Fin k)} (P : HInst Y n)
    (h : ∀ j ∈ S, j ∉ U) : AgreeOn D (fillPat D P U) S := by
  intro j hj
  simp [fillPat, h j hj]

/-- Total of the twin that overwrites the unexpanded nodes with the pattern `P`. -/
noncomputable def patTotal (w : Y → ℝ) (P D : HInst Y n) (S : Finset (Fin k)) : ℝ :=
  expMass w D S + ∑ j ∈ Sᶜ, nodeMass w P j

/-- The twin supremum `∑_U N / (∑_S M + ∑_U N)` for pattern ranges. -/
noncomputable def patSup (w : Y → ℝ) (Hi D : HInst Y n) (S : Finset (Fin k)) : ℝ :=
  (∑ j ∈ Sᶜ, nodeMass w Hi j) / patTotal w Hi D S

/-- The single-query per-node price `N j / (N j + ∑_{i ≠ j} M i)`. -/
noncomputable def fracPrice (w : Y → ℝ) (Hi D : HInst Y n) (j : Fin k) : ℝ :=
  nodeMass w Hi j / (nodeMass w Hi j + ∑ i ∈ univ.erase j, nodeMass w D i)

/-- The single-query relative-error forcing condition
`ε (2 ∑_{i ≠ j} M i + N j + F j) < N j - F j`. -/
def relForced (w : Y → ℝ) (Hi Lo D : HInst Y n) (j : Fin k) (ε : ℝ) : Prop :=
  ε * (2 * ∑ i ∈ univ.erase j, nodeMass w D i + nodeMass w Hi j + nodeMass w Lo j) <
    nodeMass w Hi j - nodeMass w Lo j

theorem patTotal_congr {P D D' : HInst Y n} {S : Finset (Fin k)} (h : AgreeOn D D' S) :
    patTotal w P D S = patTotal w P D' S := by
  unfold patTotal; rw [expMass_congr h]

theorem patSup_congr {D D' : HInst Y n} {S : Finset (Fin k)} (h : AgreeOn D D' S) :
    patSup w Hi D S = patSup w Hi D' S := by
  unfold patSup; rw [patTotal_congr h]

theorem total_fillPat_compl (D P : HInst Y n) (S : Finset (Fin k)) :
    total w (fillPat D P Sᶜ) = patTotal w P D S := by
  rw [total_split (w := w) _ S, patTotal,
    ← expMass_congr (agree_fillPat P fun j hj => by simpa using hj)]
  congr 1
  exact Finset.sum_congr rfl fun j hj => by rw [nodeMass_fillPat, if_pos hj]

theorem PatRange.nodeMass_nonneg (hR : PatRange w Cons Hi Lo) {D : HInst Y n} (hD : Cons D)
    (j : Fin k) : 0 ≤ nodeMass w D j :=
  Finset.sum_nonneg fun t _ => hR.nonneg D hD j t

theorem PatRange.hi_nonneg (hR : PatRange w Cons Hi Lo) {D : HInst Y n} (hD : Cons D)
    (j : Fin k) : 0 ≤ nodeMass w Hi j :=
  (hR.nodeMass_nonneg hD j).trans (hR.le_hi D hD j)

private theorem frac_mono' {E u U : ℝ} (hE : 0 ≤ E) (hu : 0 ≤ u) (huU : u ≤ U) :
    u / (E + u) ≤ U / (E + U) := by
  rcases eq_or_lt_of_le (add_nonneg hE hu) with h0 | hpos
  · rw [← h0, div_zero]; exact div_nonneg (hu.trans huU) (by linarith)
  · rw [div_le_div_iff₀ hpos (by linarith)]; nlinarith

/-- `a / (a + b) ≤ A / (A + b')` for `0 ≤ a ≤ A`, `0 ≤ b' ≤ b`. -/
theorem frac_le_frac {a A b b' : ℝ} (ha : 0 ≤ a) (haA : a ≤ A) (hb' : 0 ≤ b') (hbb : b' ≤ b) :
    a / (a + b) ≤ A / (A + b') := by
  have hA : 0 ≤ A := ha.trans haA
  rcases eq_or_lt_of_le (add_nonneg ha (hb'.trans hbb)) with h0 | hpos
  · rw [← h0, div_zero]; exact div_nonneg hA (add_nonneg hA hb')
  · rcases eq_or_lt_of_le (add_nonneg hA hb') with h1 | hpos'
    · have hA0 : A = 0 := by linarith
      have ha0 : a = 0 := by linarith
      rw [ha0, zero_div]; exact div_nonneg hA (add_nonneg hA hb')
    · rw [div_le_div_iff₀ hpos hpos']; nlinarith

theorem frac_le_one {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) : a / (a + b) ≤ 1 :=
  div_le_one_of_le₀ (by linarith) (by linarith)

/-- Every consistent instance with the same view has unexpanded fraction at most
`patSup`. -/
theorem unexpandedFrac_le_patSup (hR : PatRange w Cons Hi Lo) {D D' : HInst Y n}
    {S : Finset (Fin k)} (hD' : Cons D') (hag : AgreeOn D D' S) :
    unexpandedFrac w D' S ≤ patSup w Hi D S := by
  rw [patSup_congr hag]
  unfold unexpandedFrac patSup patTotal
  rw [total_split (w := w) D' S]
  exact frac_mono' (Finset.sum_nonneg fun j _ => hR.nodeMass_nonneg hD' j)
    (Finset.sum_nonneg fun j _ => hR.nodeMass_nonneg hD' j)
    (Finset.sum_le_sum fun j _ => hR.le_hi D' hD' j)

/-- The supremum is attained by the twin that overwrites the unexpanded nodes with `Hi`. -/
theorem patSup_attained (hR : PatRange w Cons Hi Lo) {D : HInst Y n} (hD : Cons D)
    (S : Finset (Fin k)) :
    Cons (fillPat D Hi Sᶜ) ∧ AgreeOn D (fillPat D Hi Sᶜ) S ∧
      unexpandedFrac w (fillPat D Hi Sᶜ) S = patSup w Hi D S := by
  refine ⟨hR.fill_hi D hD _, agree_fillPat Hi fun j hj => by simpa using hj, ?_⟩
  unfold unexpandedFrac patSup
  rw [total_fillPat_compl]
  congr 1
  exact Finset.sum_congr rfl fun j hj => by rw [nodeMass_fillPat, if_pos hj]

theorem pat_frac_needs (hR : PatRange w Cons Hi Lo) {ε : ℝ} (C : FracCertificate w Cons ε)
    {D : HInst Y n} (hD : Cons D) {S : Finset (Fin k)} (hS : C.declare D S) :
    patSup w Hi D S ≤ ε := by
  obtain ⟨hc, hag, heq⟩ := patSup_attained hR hD S
  rw [← heq]
  exact C.sound _ S hc (C.agree _ _ S hD hc hag hS)

/-- The optimal fraction certificate for a pattern range: declare iff `patSup ≤ ε`. -/
def optimalPatFrac (hR : PatRange w Cons Hi Lo) (ε : ℝ) : FracCertificate w Cons ε where
  declare D S := patSup w Hi D S ≤ ε
  agree D D' S _ _ hag h := by rw [← patSup_congr hag]; exact h
  sound D S hD h := (unexpandedFrac_le_patSup hR hD fun _ _ => rfl).trans h

/-- **Exact characterisation (pattern ranges).** -/
theorem pat_frac_cert_iff (hR : PatRange w Cons Hi Lo) {ε : ℝ} {D : HInst Y n}
    (hD : Cons D) (S : Finset (Fin k)) :
    (∃ C : FracCertificate w Cons ε, C.declare D S) ↔ patSup w Hi D S ≤ ε :=
  ⟨fun ⟨C, hC⟩ => pat_frac_needs hR C hD hC, fun h => ⟨optimalPatFrac hR ε, h⟩⟩

theorem patSup_erase (D : HInst Y n) (j : Fin k) :
    patSup w Hi D (univ.erase j) = fracPrice w Hi D j := by
  unfold patSup patTotal expMass fracPrice
  rw [compl_erase_univ, Finset.sum_singleton, add_comm (∑ i ∈ univ.erase j, _)]

theorem total_fillPat_single (D P : HInst Y n) (j : Fin k) :
    total w (fillPat D P {j}) = nodeMass w P j + ∑ i ∈ univ.erase j, nodeMass w D i := by
  rw [total_erase _ j, nodeMass_fillPat, if_pos (Finset.mem_singleton_self j)]
  congr 1
  exact Finset.sum_congr rfl fun i hi => by
    rw [nodeMass_fillPat, if_neg (by rw [Finset.mem_singleton]; exact Finset.ne_of_mem_erase hi)]

theorem agree_fillPat_single {D : HInst Y n} {S : Finset (Fin k)} {j : Fin k} (hj : j ∉ S)
    (P : HInst Y n) : AgreeOn D (fillPat D P {j}) S :=
  agree_fillPat P fun i hi h => by rw [Finset.mem_singleton] at h; exact hj (h ▸ hi)

/-- **Per-node criterion (pattern ranges, exact).** -/
theorem pat_must_expand_iff (hR : PatRange w Cons Hi Lo) {ε : ℝ} {D : HInst Y n}
    (hD : Cons D) (j : Fin k) :
    (∀ C : FracCertificate w Cons ε, ∀ S, C.declare D S → j ∈ S) ↔ ε < fracPrice w Hi D j := by
  constructor
  · intro h
    by_contra hne
    push_neg at hne
    have hd : (optimalPatFrac hR ε).declare D (univ.erase j) := by
      show patSup w Hi D (univ.erase j) ≤ ε
      rw [patSup_erase]; exact hne
    exact Finset.notMem_erase j univ (h _ _ hd)
  · intro hε C S hS
    by_contra hj
    have hfill := hR.fill_hi D hD {j}
    have hs := C.sound _ S hfill (C.agree _ _ S hD hfill (agree_fillPat_single hj Hi) hS)
    have hnn' : ∀ i, 0 ≤ nodeMass w (fillPat D Hi {j}) i := hR.nodeMass_nonneg hfill
    have hu : nodeMass w Hi j ≤ ∑ i ∈ Sᶜ, nodeMass w (fillPat D Hi {j}) i := by
      have := Finset.single_le_sum (fun i _ => hnn' i) (Finset.mem_compl.mpr hj)
      rwa [nodeMass_fillPat, if_pos (Finset.mem_singleton_self j)] at this
    have hT0 : 0 ≤ total w (fillPat D Hi {j}) := Finset.sum_nonneg fun i _ => hnn' i
    have : nodeMass w Hi j / total w (fillPat D Hi {j}) ≤ unexpandedFrac w (fillPat D Hi {j}) S :=
      div_le_div_of_nonneg_right hu hT0
    rw [total_fillPat_single] at this
    unfold fracPrice at hε
    linarith

/-! ### Relative error for pattern ranges -/

private theorem rel_interval' {a b E : ℝ} {ε : ℝ} (hb : |E - b| ≤ ε * b)
    (ha : |E - a| ≤ ε * a) : b - a ≤ ε * (a + b) := by
  have h1 := le_abs_self (b - E)
  have h2 := le_abs_self (E - a)
  rw [abs_sub_comm] at h1
  linarith

private theorem hmEst_sound' {a b Z ε : ℝ} (ha : 0 ≤ a) (haZ : a ≤ Z) (hZb : Z ≤ b)
    (h : b - a ≤ ε * (a + b)) : |hmEst a b - Z| ≤ ε * Z := by
  unfold hmEst
  rcases eq_or_lt_of_le (add_nonneg ha (ha.trans (haZ.trans hZb))) with h0 | hpos
  · have hb : b = 0 := by linarith
    have hZ : Z = 0 := by linarith
    rw [← h0, div_zero, hZ]; simp
  · have hε : 0 ≤ ε := by
      by_contra hn; push_neg at hn; nlinarith
    have u1 : a * (b - a) / (a + b) ≤ ε * a := by
      rw [div_le_iff₀ hpos]; nlinarith
    have u2 : b * (b - a) / (a + b) ≤ ε * b := by
      rw [div_le_iff₀ hpos]; nlinarith
    have e1 : 2 * a * b / (a + b) - a = a * (b - a) / (a + b) := by field_simp; ring
    have e2 : b - 2 * a * b / (a + b) = b * (b - a) / (a + b) := by field_simp; ring
    have hE0 : 0 ≤ 2 * a * b / (a + b) := by
      apply div_nonneg _ hpos.le; nlinarith
    rw [abs_le]
    constructor
    · rcases le_or_gt ε 1 with h1 | h1
      · nlinarith
      · nlinarith
    · nlinarith

theorem patTotal_lo_le (hR : PatRange w Cons Hi Lo) {D : HInst Y n} (hD : Cons D)
    (S : Finset (Fin k)) : patTotal w Lo D S ≤ total w D := by
  rw [total_split (w := w) D S, patTotal]
  have := Finset.sum_le_sum fun j (_ : j ∈ Sᶜ) => hR.lo_le D hD j
  linarith

theorem total_le_patTotal_hi (hR : PatRange w Cons Hi Lo) {D : HInst Y n} (hD : Cons D)
    (S : Finset (Fin k)) : total w D ≤ patTotal w Hi D S := by
  rw [total_split (w := w) D S, patTotal]
  have := Finset.sum_le_sum fun j (_ : j ∈ Sᶜ) => hR.le_hi D hD j
  linarith

theorem patTotal_lo_nonneg (hR : PatRange w Cons Hi Lo) {D : HInst Y n} (hD : Cons D)
    (S : Finset (Fin k)) : 0 ≤ patTotal w Lo D S :=
  add_nonneg (Finset.sum_nonneg fun j _ => hR.nodeMass_nonneg hD j)
    (Finset.sum_nonneg fun j _ => hR.lo_nonneg j)

theorem pat_rel_needs (hR : PatRange w Cons Hi Lo) {ε : ℝ} (C : RelCertificate w Cons ε)
    {D : HInst Y n} (hD : Cons D) {S : Finset (Fin k)} (hS : C.declare D S) :
    patTotal w Hi D S - patTotal w Lo D S ≤ ε * (patTotal w Lo D S + patTotal w Hi D S) := by
  have agH : AgreeOn D (fillPat D Hi Sᶜ) S := agree_fillPat Hi fun j hj => by simpa using hj
  have agL : AgreeOn D (fillPat D Lo Sᶜ) S := agree_fillPat Lo fun j hj => by simpa using hj
  have cH := hR.fill_hi D hD Sᶜ
  have cL := hR.fill_lo D hD Sᶜ
  obtain ⟨dH, eH⟩ := C.agree _ _ S hD cH agH hS
  obtain ⟨dL, eL⟩ := C.agree _ _ S hD cL agL hS
  have sH := C.sound _ S cH dH
  have sL := C.sound _ S cL dL
  rw [eH, total_fillPat_compl] at sH
  rw [eL, total_fillPat_compl] at sL
  exact rel_interval' sH sL

/-- The optimal relative-error estimator for a pattern range. -/
noncomputable def optimalPatRel (hR : PatRange w Cons Hi Lo) (ε : ℝ) :
    RelCertificate w Cons ε where
  declare D S := patTotal w Hi D S - patTotal w Lo D S ≤
      ε * (patTotal w Lo D S + patTotal w Hi D S)
  est D S := hmEst (patTotal w Lo D S) (patTotal w Hi D S)
  agree D D' S _ _ hag h := by
    rw [← patTotal_congr hag, ← patTotal_congr hag]; exact ⟨h, rfl⟩
  sound D S hD h :=
    hmEst_sound' (patTotal_lo_nonneg hR hD S) (patTotal_lo_le hR hD S)
      (total_le_patTotal_hi hR hD S) h

/-- **Exact characterisation, relative error (pattern ranges).** -/
theorem pat_rel_cert_iff (hR : PatRange w Cons Hi Lo) {ε : ℝ} {D : HInst Y n}
    (hD : Cons D) (S : Finset (Fin k)) :
    (∃ C : RelCertificate w Cons ε, C.declare D S) ↔
      patTotal w Hi D S - patTotal w Lo D S ≤ ε * (patTotal w Lo D S + patTotal w Hi D S) :=
  ⟨fun ⟨C, hC⟩ => pat_rel_needs hR C hD hC, fun h => ⟨optimalPatRel hR ε, h⟩⟩

theorem patTotal_erase (P D : HInst Y n) (j : Fin k) :
    patTotal w P D (univ.erase j) = ∑ i ∈ univ.erase j, nodeMass w D i + nodeMass w P j := by
  unfold patTotal expMass; rw [compl_erase_univ, Finset.sum_singleton]

/-- **Per-node criterion, relative error (pattern ranges, exact).** -/
theorem pat_must_expand_rel_iff (hR : PatRange w Cons Hi Lo) {ε : ℝ} {D : HInst Y n}
    (hD : Cons D) (j : Fin k) :
    (∀ C : RelCertificate w Cons ε, ∀ S, C.declare D S → j ∈ S) ↔ relForced w Hi Lo D j ε := by
  unfold relForced
  constructor
  · intro h
    by_contra hne
    push_neg at hne
    have hd : (optimalPatRel hR ε).declare D (univ.erase j) := by
      show patTotal w Hi D (univ.erase j) - patTotal w Lo D (univ.erase j) ≤
        ε * (patTotal w Lo D (univ.erase j) + patTotal w Hi D (univ.erase j))
      rw [patTotal_erase, patTotal_erase]
      linarith
    exact Finset.notMem_erase j univ (h _ _ hd)
  · intro hε C S hS
    by_contra hj
    have cH := hR.fill_hi D hD {j}
    have cL := hR.fill_lo D hD {j}
    obtain ⟨dH, eH⟩ := C.agree _ _ S hD cH (agree_fillPat_single hj Hi) hS
    obtain ⟨dL, eL⟩ := C.agree _ _ S hD cL (agree_fillPat_single hj Lo) hS
    have sH := C.sound _ S cH dH
    have sL := C.sound _ S cL dL
    rw [eH, total_fillPat_single] at sH
    rw [eL, total_fillPat_single] at sL
    have := rel_interval' sH sL
    linarith

end Abstract

/-! ## Dual tree: exact criteria -/

section Dual

variable {X Y : Type*} {k : ℕ} {n : Fin k → ℕ}
variable {w : X → Y → ℝ} {Q : Set X} {Cons : HInst Y n → Prop} {Hi Lo : X → HInst Y n}

/-- A real `ε` is below the supremum of `f` over a nonempty bounded set iff it is below
some value. -/
theorem exists_lt_iff_lt_sSup {f : X → ℝ} (hne : Q.Nonempty) {B : ℝ}
    (hb : ∀ q ∈ Q, f q ≤ B) (ε : ℝ) : (∃ q ∈ Q, ε < f q) ↔ ε < sSup (f '' Q) := by
  rw [lt_csSup_iff ⟨B, by rintro _ ⟨q, hq, rfl⟩; exact hb q hq⟩ (hne.image f)]
  constructor
  · rintro ⟨q, hq, h⟩; exact ⟨f q, ⟨q, hq, rfl⟩, h⟩
  · rintro ⟨_, ⟨q, hq, rfl⟩, h⟩; exact ⟨q, hq, h⟩

/-- The optimal dual fraction certificate: declare iff `patSup_q ≤ ε` for every `q ∈ Q`. -/
def optimalDualFrac (hR : ∀ q ∈ Q, PatRange (w q) Cons (Hi q) (Lo q)) (ε : ℝ) :
    DualFracCertificate w Q Cons ε where
  declare D S := ∀ q ∈ Q, patSup (w q) (Hi q) D S ≤ ε
  agree D D' S _ _ hag h q hq := by rw [← patSup_congr hag]; exact h q hq
  sound q hq D S hD h := (unexpandedFrac_le_patSup (hR q hq) hD fun _ _ => rfl).trans (h q hq)

/-- **Exact dual declaration condition (pattern ranges).** -/
theorem dual_pat_frac_cert_iff (hR : ∀ q ∈ Q, PatRange (w q) Cons (Hi q) (Lo q)) {ε : ℝ}
    {D : HInst Y n} (hD : Cons D) (S : Finset (Fin k)) :
    (∃ C : DualFracCertificate w Q Cons ε, C.declare D S) ↔
      ∀ q ∈ Q, patSup (w q) (Hi q) D S ≤ ε :=
  ⟨fun ⟨C, hC⟩ q hq => pat_frac_needs (hR q hq) (C.toSingle hq) hD hC,
    fun h => ⟨optimalDualFrac hR ε, h⟩⟩

/-- **Dual per-node criterion (exact).**  Every sound dual fraction certificate expands
node `j` on `D` iff some query `q ∈ Q` has `ε < fracPrice_q j`. -/
theorem dual_must_expand_iff (hR : ∀ q ∈ Q, PatRange (w q) Cons (Hi q) (Lo q)) {ε : ℝ}
    {D : HInst Y n} (hD : Cons D) (j : Fin k) :
    (∀ C : DualFracCertificate w Q Cons ε, ∀ S, C.declare D S → j ∈ S) ↔
      ∃ q ∈ Q, ε < fracPrice (w q) (Hi q) D j := by
  constructor
  · intro h
    by_contra hne
    push_neg at hne
    have hd : (optimalDualFrac hR ε).declare D (univ.erase j) := fun q hq => by
      rw [patSup_erase]; exact hne q hq
    exact Finset.notMem_erase j univ (h _ _ hd)
  · rintro ⟨q, hq, h⟩ C S hS
    exact (pat_must_expand_iff (hR q hq) hD j).mpr h (C.toSingle hq) S hS

/-- **Dual per-node price = supremum of the single-query prices.**  For nonempty `Q`,
every sound dual fraction certificate expands `j` iff `ε < sup_{q ∈ Q} fracPrice_q j`. -/
theorem dual_must_expand_iff_sSup (hR : ∀ q ∈ Q, PatRange (w q) Cons (Hi q) (Lo q))
    (hne : Q.Nonempty) {ε : ℝ} {D : HInst Y n} (hD : Cons D) (j : Fin k) :
    (∀ C : DualFracCertificate w Q Cons ε, ∀ S, C.declare D S → j ∈ S) ↔
      ε < sSup ((fun q => fracPrice (w q) (Hi q) D j) '' Q) := by
  rw [dual_must_expand_iff hR hD j]
  exact exists_lt_iff_lt_sSup hne (B := 1) (fun q hq => frac_le_one ((hR q hq).hi_nonneg hD j)
    (Finset.sum_nonneg fun i _ => (hR q hq).nodeMass_nonneg hD i)) ε

/-- **The dual forced set is the union of the single-query forced sets.**  Every sound dual
fraction certificate expands all nodes iff every node is forced at some query. -/
theorem dual_must_expand_all_iff (hR : ∀ q ∈ Q, PatRange (w q) Cons (Hi q) (Lo q)) {ε : ℝ}
    {D : HInst Y n} (hD : Cons D) :
    (∀ C : DualFracCertificate w Q Cons ε, ∀ S, C.declare D S → S = univ) ↔
      ∀ j, ∃ q ∈ Q, ε < fracPrice (w q) (Hi q) D j := by
  constructor
  · intro h j
    exact (dual_must_expand_iff hR hD j).mp fun C S hS => (h C S hS) ▸ mem_univ j
  · intro h C S hS
    exact Finset.eq_univ_iff_forall.mpr fun j => (dual_must_expand_iff hR hD j).mpr (h j) C S hS

/-- The optimal dual relative-error estimator: declare iff every query's twin interval
satisfies `b_q - a_q ≤ ε (a_q + b_q)`; estimate `2 a_q b_q / (a_q + b_q)` for query `q`. -/
noncomputable def optimalDualRel (hR : ∀ q ∈ Q, PatRange (w q) Cons (Hi q) (Lo q)) (ε : ℝ) :
    DualRelCertificate w Q Cons ε where
  declare D S := ∀ q ∈ Q, patTotal (w q) (Hi q) D S - patTotal (w q) (Lo q) D S ≤
      ε * (patTotal (w q) (Lo q) D S + patTotal (w q) (Hi q) D S)
  est q D S := hmEst (patTotal (w q) (Lo q) D S) (patTotal (w q) (Hi q) D S)
  agree D D' S _ _ hag h := by
    refine ⟨fun q hq => ?_, fun q => ?_⟩
    · rw [← patTotal_congr hag, ← patTotal_congr hag]; exact h q hq
    · rw [← patTotal_congr hag, ← patTotal_congr hag]
  sound q hq D S hD h := ((optimalPatRel (hR q hq) ε).sound D S hD (h q hq))

/-- **Exact dual relative-error declaration condition.** -/
theorem dual_rel_cert_iff (hR : ∀ q ∈ Q, PatRange (w q) Cons (Hi q) (Lo q)) {ε : ℝ}
    {D : HInst Y n} (hD : Cons D) (S : Finset (Fin k)) :
    (∃ C : DualRelCertificate w Q Cons ε, C.declare D S) ↔
      ∀ q ∈ Q, patTotal (w q) (Hi q) D S - patTotal (w q) (Lo q) D S ≤
        ε * (patTotal (w q) (Lo q) D S + patTotal (w q) (Hi q) D S) :=
  ⟨fun ⟨C, hC⟩ q hq => pat_rel_needs (hR q hq) (C.toSingle hq) hD hC,
    fun h => ⟨optimalDualRel hR ε, h⟩⟩

/-- **Dual per-node criterion, relative error (exact).**  Every sound dual relative-error
estimator expands `j` iff some `q ∈ Q` has
`ε (2 ∑_{i ≠ j} M_q i + N_q j + F_q j) < N_q j - F_q j`. -/
theorem dual_must_expand_rel_iff (hR : ∀ q ∈ Q, PatRange (w q) Cons (Hi q) (Lo q)) {ε : ℝ}
    {D : HInst Y n} (hD : Cons D) (j : Fin k) :
    (∀ C : DualRelCertificate w Q Cons ε, ∀ S, C.declare D S → j ∈ S) ↔
      ∃ q ∈ Q, relForced (w q) (Hi q) (Lo q) D j ε := by
  constructor
  · intro h
    by_contra hne
    push_neg at hne
    have hd : (optimalDualRel hR ε).declare D (univ.erase j) := fun q hq => by
      have := hne q hq
      unfold relForced at this
      push_neg at this
      rw [patTotal_erase, patTotal_erase]
      linarith
    exact Finset.notMem_erase j univ (h _ _ hd)
  · rintro ⟨q, hq, h⟩ C S hS
    exact (pat_must_expand_rel_iff (hR q hq) hD j).mpr h (C.toSingle hq) S hS

/-- The single-query relative-error price `(N j - F j) / (2 ∑_{i ≠ j} M i + N j + F j)`. -/
noncomputable def relPrice (w : Y → ℝ) (Hi Lo D : HInst Y n) (j : Fin k) : ℝ :=
  (nodeMass w Hi j - nodeMass w Lo j) /
    (2 * ∑ i ∈ univ.erase j, nodeMass w D i + nodeMass w Hi j + nodeMass w Lo j)

/-- **Dual relative-error price = supremum of the single-query prices.**  If every
denominator is positive (e.g. `N_q j > 0`), every sound dual relative-error estimator
expands `j` iff `ε < sup_{q ∈ Q} relPrice_q j`. -/
theorem dual_must_expand_rel_iff_sSup (hR : ∀ q ∈ Q, PatRange (w q) Cons (Hi q) (Lo q))
    (hne : Q.Nonempty) {ε : ℝ} {D : HInst Y n} (hD : Cons D) (j : Fin k)
    (hpos : ∀ q ∈ Q, 0 < nodeMass (w q) (Hi q) j) :
    (∀ C : DualRelCertificate w Q Cons ε, ∀ S, C.declare D S → j ∈ S) ↔
      ε < sSup ((fun q => relPrice (w q) (Hi q) (Lo q) D j) '' Q) := by
  rw [dual_must_expand_rel_iff hR hD j]
  have hden : ∀ q ∈ Q, 0 < 2 * ∑ i ∈ univ.erase j, nodeMass (w q) D i +
      nodeMass (w q) (Hi q) j + nodeMass (w q) (Lo q) j := fun q hq => by
    have := Finset.sum_nonneg fun i (_ : i ∈ univ.erase j) => (hR q hq).nodeMass_nonneg hD i
    have := (hR q hq).lo_nonneg j
    have := hpos q hq
    linarith
  have hiff : ∀ q ∈ Q, relForced (w q) (Hi q) (Lo q) D j ε ↔
      ε < relPrice (w q) (Hi q) (Lo q) D j := fun q hq => by
    unfold relForced relPrice
    rw [lt_div_iff₀ (hden q hq)]
  rw [← exists_lt_iff_lt_sSup hne (B := 1) (fun q hq => by
    unfold relPrice
    rw [div_le_one (hden q hq)]
    have := Finset.sum_nonneg fun i (_ : i ∈ univ.erase j) => (hR q hq).nodeMass_nonneg hD i
    have := (hR q hq).lo_nonneg j
    linarith) ε]
  exact ⟨fun ⟨q, hq, h⟩ => ⟨q, hq, (hiff q hq).mp h⟩, fun ⟨q, hq, h⟩ => ⟨q, hq, (hiff q hq).mpr h⟩⟩

end Dual

/-! ## Gaussian kernel: exact-radius summaries, query anywhere off the centres -/

section Gauss

variable {d k : ℕ} {n : Fin k → ℕ}

open KernelSums (gauss)

theorem gauss_le_of_dist_ge {xq y : Vec d} {a : ℝ} (h : ℝ) (ha : 0 ≤ a)
    (hy : a ≤ ‖xq - y‖) : gauss h xq y ≤ Real.exp (-(a ^ 2) / h ^ 2) := by
  unfold gauss
  apply Real.exp_le_exp.mpr
  rw [neg_div, neg_div, neg_le_neg_iff]
  exact div_le_div_of_nonneg_right (by nlinarith) (sq_nonneg h)

theorem gauss_ge_of_dist_le {xq y : Vec d} {b : ℝ} (h : ℝ) (hy : ‖xq - y‖ ≤ b) :
    Real.exp (-(b ^ 2) / h ^ 2) ≤ gauss h xq y := by
  unfold gauss
  apply Real.exp_le_exp.mpr
  rw [neg_div, neg_div, neg_le_neg_iff]
  have := norm_nonneg (xq - y)
  exact div_le_div_of_nonneg_right (by nlinarith) (sq_nonneg h)

/-- Top pattern of node `j`: if the query is in the ball (`δ j ≤ ρ j`), point `0` sits on
the sphere at `nearPt` and every other point at the query; otherwise all points at
`nearPt`. -/
noncomputable def topPat (xq : Vec d) (μ : Fin k → Vec d) (ρ : Fin k → ℝ) :
    HInst (Vec d) n :=
  fun j t => if ‖xq - μ j‖ ≤ ρ j ∧ t.val ≠ 0 then xq else nearPt xq μ ρ j

/-- Far pattern: every point at the far pole. -/
noncomputable def farPat (xq : Vec d) (μ : Fin k → Vec d) (ρ : Fin k → ℝ) :
    HInst (Vec d) n :=
  fun j _ => farPt xq μ ρ j

/-- Exact supremum of the mass of node `j` under exact-radius summaries:
`(n j - 1) + e^{-(δ j - ρ j)²/h²}` if `δ j ≤ ρ j`, else `n j e^{-(δ j - ρ j)²/h²}`. -/
noncomputable def topMass (n : Fin k → ℕ) (h : ℝ) (xq : Vec d) (μ : Fin k → Vec d)
    (ρ : Fin k → ℝ) (j : Fin k) : ℝ :=
  if ‖xq - μ j‖ ≤ ρ j then ((n j : ℝ) - 1) + Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2)
  else (n j : ℝ) * Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2)

/-- Exact infimum of the mass of node `j`: `n j e^{-(δ j + ρ j)²/h²}`. -/
noncomputable def farMass (n : Fin k → ℕ) (h : ℝ) (xq : Vec d) (μ : Fin k → Vec d)
    (ρ : Fin k → ℝ) (j : Fin k) : ℝ :=
  (n j : ℝ) * Real.exp (-((‖xq - μ j‖ + ρ j) ^ 2) / h ^ 2)

theorem ballCons_count_pos {μ : Fin k → Vec d} {ρ : Fin k → ℝ} {D : HInst (Vec d) n}
    (hD : BallCons μ ρ D) (j : Fin k) : 0 < n j := by
  obtain ⟨t, _⟩ := hD.2 j
  exact t.pos

theorem nodeMass_topPat {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ) {j : Fin k}
    (hn : 0 < n j) (hδ : 0 < ‖xq - μ j‖) (hρ : 0 ≤ ρ j) :
    nodeMass (gauss h xq) (topPat (n := n) xq μ ρ) j = topMass n h xq μ ρ j := by
  unfold nodeMass topMass
  simp only [topPat]
  by_cases hin : ‖xq - μ j‖ ≤ ρ j
  · rw [if_pos hin]
    set t0 : Fin (n j) := ⟨0, hn⟩
    rw [← Finset.add_sum_erase _ _ (mem_univ t0)]
    have h0 : ¬ (‖xq - μ j‖ ≤ ρ j ∧ t0.val ≠ 0) := by simp [t0]
    rw [if_neg h0, gauss_nearPt h hδ hρ]
    have hrest : ∀ t ∈ univ.erase t0, gauss h xq
        (if ‖xq - μ j‖ ≤ ρ j ∧ t.val ≠ 0 then xq else nearPt xq μ ρ j) = 1 := by
      intro t ht
      have : t.val ≠ 0 := fun h' => (Finset.ne_of_mem_erase ht) (Fin.ext h')
      rw [if_pos ⟨hin, this⟩, gauss_self]
    rw [Finset.sum_congr rfl hrest, Finset.sum_const, Finset.card_erase_of_mem (mem_univ _),
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
      Nat.cast_sub (by omega : 1 ≤ n j)]
    push_cast; ring
  · rw [if_neg hin]
    simp only [hin, false_and, if_false, gauss_nearPt h hδ hρ]
    simp

theorem nodeMass_farPat {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ) {j : Fin k}
    (hδ : 0 < ‖xq - μ j‖) (hρ : 0 ≤ ρ j) :
    nodeMass (gauss h xq) (farPat (n := n) xq μ ρ) j = farMass n h xq μ ρ j := by
  simp [nodeMass, farPat, farMass, gauss_farPt h hδ hρ]

/-- **Exact node range for exact-radius summaries, query anywhere off the centres.**
For `δ j = ‖xq - μ j‖ > 0` and `ρ j ≥ 0` (query inside or outside each ball), every node
consistent with `BallCons μ ρ` has mass between those of `farPat` and `topPat`, and
overwriting nodes with either pattern keeps the summaries. -/
theorem gauss_exact_patRange {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ)
    (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j) :
    PatRange (n := n) (gauss h xq) (BallCons μ ρ) (topPat xq μ ρ) (farPat xq μ ρ) where
  nonneg _ _ _ _ := (Real.exp_pos _).le
  lo_nonneg j := Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
  lo_le D hD j := by
    rw [nodeMass_farPat h (hδ j) (hρ j), farMass]
    unfold nodeMass
    calc (n j : ℝ) * Real.exp (-((‖xq - μ j‖ + ρ j) ^ 2) / h ^ 2)
        = ∑ _t : Fin (n j), Real.exp (-((‖xq - μ j‖ + ρ j) ^ 2) / h ^ 2) := by simp
      _ ≤ _ := Finset.sum_le_sum fun t _ => gauss_far_le h (hD.1 j t)
  le_hi D hD j := by
    rw [nodeMass_topPat h (ballCons_count_pos hD j) (hδ j) (hρ j), topMass]
    unfold nodeMass
    split_ifs with hin
    · obtain ⟨t0, ht0⟩ := hD.2 j
      rw [← Finset.add_sum_erase _ _ (mem_univ t0)]
      have hw0 : gauss h xq (D j t0) ≤ Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) := by
        have tri := norm_sub_le_norm_sub_add_norm_sub (D j t0) xq (μ j)
        rw [norm_sub_rev (D j t0) xq] at tri
        have := gauss_le_of_dist_ge (xq := xq) (y := D j t0) h (sub_nonneg.mpr hin)
          (by linarith)
        rwa [show (ρ j - ‖xq - μ j‖) ^ 2 = (‖xq - μ j‖ - ρ j) ^ 2 by ring] at this
      have hrest : ∑ t ∈ univ.erase t0, gauss h xq (D j t) ≤ (n j : ℝ) - 1 := by
        calc ∑ t ∈ univ.erase t0, gauss h xq (D j t) ≤ ∑ _t ∈ univ.erase t0, (1 : ℝ) :=
              Finset.sum_le_sum fun t _ => gauss_le_one h xq _
          _ = (n j : ℝ) - 1 := by
              rw [Finset.sum_const, Finset.card_erase_of_mem (mem_univ _), Finset.card_univ,
                Fintype.card_fin, nsmul_eq_mul, mul_one,
                Nat.cast_sub (by have := t0.pos; omega : 1 ≤ n j)]
              push_cast; ring
      linarith
    · calc ∑ t, gauss h xq (D j t) ≤
          ∑ _t : Fin (n j), Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) :=
            Finset.sum_le_sum fun t _ =>
              (KernelSums.gauss_ball_bounds h rfl (le_of_not_ge hin) (hD.1 j t)).2
        _ = _ := by simp
  fill_hi D hD U := by
    refine ⟨fun j t => ?_, fun j => ?_⟩
    · by_cases hj : j ∈ U
      · simp only [fillPat, hj, if_true, topPat]
        split_ifs with hc
        · exact hc.1
        · exact (norm_nearPt (hδ j) (hρ j)).le
      · simp only [fillPat, hj, if_false]; exact hD.1 j t
    · by_cases hj : j ∈ U
      · refine ⟨⟨0, ballCons_count_pos hD j⟩, ?_⟩
        simp only [fillPat, hj, if_true, topPat, ne_eq, not_true_eq_false, and_false,
          if_false]
        exact norm_nearPt (hδ j) (hρ j)
      · obtain ⟨t, ht⟩ := hD.2 j
        exact ⟨t, by simp only [fillPat, hj, if_false]; exact ht⟩
  fill_lo D hD U := ballCons_fill hD fun j _ => norm_farPt (hδ j) (hρ j)

/-- The single-query KDE price of node `j` under exact-radius summaries:
`topMass j / (topMass j + ∑_{i ≠ j} M i)`. -/
noncomputable def kdePrice (n : Fin k → ℕ) (h : ℝ) (xq : Vec d) (μ : Fin k → Vec d)
    (ρ : Fin k → ℝ) (D : HInst (Vec d) n) (j : Fin k) : ℝ :=
  topMass n h xq μ ρ j / (topMass n h xq μ ρ j + ∑ i ∈ univ.erase j, nodeMass (gauss h xq) D i)

theorem fracPrice_topPat {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ)
    (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j) {D : HInst (Vec d) n}
    (hD : BallCons μ ρ D) (j : Fin k) :
    fracPrice (gauss h xq) (topPat xq μ ρ) D j = kdePrice n h xq μ ρ D j := by
  rw [fracPrice, kdePrice, nodeMass_topPat h (ballCons_count_pos hD j) (hδ j) (hρ j)]

theorem relForced_topPat {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ)
    (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j) {D : HInst (Vec d) n}
    (hD : BallCons μ ρ D) (j : Fin k) (ε : ℝ) :
    relForced (gauss h xq) (topPat xq μ ρ) (farPat xq μ ρ) D j ε ↔
      ε * (2 * ∑ i ∈ univ.erase j, nodeMass (gauss h xq) D i + topMass n h xq μ ρ j +
          farMass n h xq μ ρ j) < topMass n h xq μ ρ j - farMass n h xq μ ρ j := by
  rw [relForced, nodeMass_topPat h (ballCons_count_pos hD j) (hδ j) (hρ j),
    nodeMass_farPat h (hδ j) (hρ j)]

/-- **KDE, exact radius, mixed nodes: exact certificate condition.**  Ball nodes with
centre `μ j`, exact radius `ρ j ≥ 0`, count `n j`, each at its own distance
`δ j = ‖xq - μ j‖ > 0` (query inside or outside each ball).  Some sound fraction
certificate declares after expanding `S` iff `∑_U topMass / (∑_S M + ∑_U topMass) ≤ ε`. -/
theorem kde_exact_frac_iff {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} {h ε : ℝ}
    (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j) {D : HInst (Vec d) n}
    (hD : BallCons μ ρ D) (S : Finset (Fin k)) :
    (∃ C : FracCertificate (gauss h xq) (BallCons μ ρ) ε, C.declare D S) ↔
      (∑ j ∈ Sᶜ, topMass n h xq μ ρ j) /
        (expMass (gauss h xq) D S + ∑ j ∈ Sᶜ, topMass n h xq μ ρ j) ≤ ε := by
  have e : ∀ j, nodeMass (gauss h xq) (topPat (n := n) xq μ ρ) j = topMass n h xq μ ρ j :=
    fun j => nodeMass_topPat h (ballCons_count_pos hD j) (hδ j) (hρ j)
  rw [pat_frac_cert_iff (gauss_exact_patRange h hδ hρ) hD S, patSup, patTotal]
  simp only [e]

/-- **KDE, exact radius, mixed nodes: per-node criterion.**  Every sound fraction
certificate expands `j` iff `ε < topMass j / (topMass j + ∑_{i ≠ j} M i)`. -/
theorem kde_exact_must_expand_iff {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} {h ε : ℝ}
    (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j) {D : HInst (Vec d) n}
    (hD : BallCons μ ρ D) (j : Fin k) :
    (∀ C : FracCertificate (gauss h xq) (BallCons μ ρ) ε, ∀ S, C.declare D S → j ∈ S) ↔
      ε < kdePrice n h xq μ ρ D j := by
  rw [pat_must_expand_iff (gauss_exact_patRange h hδ hρ) hD j, fracPrice_topPat h hδ hρ hD]

/-- **KDE, exact radius, mixed nodes: per-node criterion, relative error.** -/
theorem kde_exact_must_expand_rel_iff {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ}
    {h ε : ℝ} (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j) {D : HInst (Vec d) n}
    (hD : BallCons μ ρ D) (j : Fin k) :
    (∀ C : RelCertificate (gauss h xq) (BallCons μ ρ) ε, ∀ S, C.declare D S → j ∈ S) ↔
      ε * (2 * ∑ i ∈ univ.erase j, nodeMass (gauss h xq) D i + topMass n h xq μ ρ j +
          farMass n h xq μ ρ j) < topMass n h xq μ ρ j - farMass n h xq μ ρ j := by
  rw [pat_must_expand_rel_iff (gauss_exact_patRange h hδ hρ) hD j,
    relForced_topPat h hδ hρ hD j ε]

/-- Containment-only supremum of the mass of node `j`: `n j` if `δ j ≤ ρ j`, else
`n j e^{-(δ j - ρ j)²/h²}` (`TauGap.KernelSumsGeneral.gauss_inside_nodeRange`). -/
theorem poleMass_topPt {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ) {j : Fin k}
    (hδ : 0 < ‖xq - μ j‖) (hρ : 0 ≤ ρ j) :
    poleMass n (gauss h xq) (topPt xq μ ρ) j =
      if ‖xq - μ j‖ ≤ ρ j then (n j : ℝ)
      else (n j : ℝ) * Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) := by
  unfold poleMass topPt
  split_ifs
  · rw [gauss_self, mul_one]
  · rw [gauss_nearPt h hδ hρ]

theorem topMass_le_contain {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ)
    {j : Fin k} (hδ : 0 < ‖xq - μ j‖) (hρ : 0 ≤ ρ j) :
    topMass n h xq μ ρ j ≤ poleMass n (gauss h xq) (topPt xq μ ρ) j := by
  rw [poleMass_topPt h hδ hρ, topMass]
  split_ifs
  · have : Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) ≤ 1 := by
      apply Real.exp_le_one_iff.mpr
      rw [neg_div]; exact neg_nonpos.mpr (div_nonneg (sq_nonneg _) (sq_nonneg _))
    linarith
  · exact le_rfl

/-- **Exact radius forces no more than containment.**  On an exact-radius instance `D`,
if every certificate sound for exact-radius summaries must expand `j`, then every
certificate sound for containment-only summaries (same centres and radii) must expand `j`:
the exact-radius price `topMass j / (topMass j + ∑ M)` is at most the containment one. -/
theorem kde_exact_forced_imp_contain {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ}
    {h ε : ℝ} (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j) {D : HInst (Vec d) n}
    (hD : BallCons μ ρ D) (j : Fin k)
    (hex : ∀ C : FracCertificate (gauss h xq) (BallCons μ ρ) ε, ∀ S, C.declare D S → j ∈ S) :
    ∀ C : FracCertificate (gauss h xq) (BallContain μ ρ) ε, ∀ S, C.declare D S → j ∈ S := by
  have hR := gauss_inside_nodeRange (n := n) h hδ hρ
  rw [must_expand_iff hR hD.1 j]
  rw [kde_exact_must_expand_iff hδ hρ hD j, kdePrice] at hex
  refine lt_of_lt_of_le hex (frac_le_frac ?_ (topMass_le_contain h (hδ j) (hρ j))
    (Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le) le_rfl)
  rw [← nodeMass_topPat h (ballCons_count_pos hD j) (hδ j) (hρ j)]
  exact Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le

end Gauss

/-! ## Two-level pattern instance and homogeneous windows -/

section Window

variable {Y : Type*} {k : ℕ} {n : Fin k → ℕ}
variable {w : Y → ℝ} {Cons : HInst Y n → Prop} {Hi Lo : HInst Y n}

/-- Nodes in `H` at their `Hi` pattern, the others at their `Lo` pattern. -/
def patInst (Hi Lo : HInst Y n) (H : Finset (Fin k)) : HInst Y n :=
  fun j => if j ∈ H then Hi j else Lo j

theorem patInst_cons (hR : PatRange w Cons Hi Lo) {D0 : HInst Y n} (hD0 : Cons D0)
    (H : Finset (Fin k)) : Cons (patInst Hi Lo H) := by
  have : patInst Hi Lo H = fillPat (fillPat D0 Lo univ) Hi H := by
    funext j
    by_cases hj : j ∈ H <;> simp [fillPat, patInst, hj]
  rw [this]
  exact hR.fill_hi _ (hR.fill_lo D0 hD0 univ) H

theorem nodeMass_patInst (H : Finset (Fin k)) (j : Fin k) :
    nodeMass w (patInst Hi Lo H) j = if j ∈ H then nodeMass w Hi j else nodeMass w Lo j := by
  by_cases hj : j ∈ H <;> simp [nodeMass, patInst, hj]

private theorem patInst_sum_ne {N0 x : ℝ} (hN : ∀ i, nodeMass w Hi i = N0)
    (hF : ∀ i, nodeMass w Lo i = N0 * x) {j0 j : Fin k} (hj : j ≠ j0) :
    ∑ i ∈ univ.erase j, nodeMass w (patInst Hi Lo {j0}) i = N0 + ((k : ℝ) - 2) * (N0 * x) := by
  have hk1 : 1 ≤ k := Nat.one_le_iff_ne_zero.mpr fun h => (Fin.elim0 (h ▸ j))
  have e : ∀ i, nodeMass w (patInst Hi Lo {j0}) i =
      N0 * x + (if i = j0 then N0 - N0 * x else 0) := fun i => by
    rw [nodeMass_patInst]
    by_cases hi : i = j0
    · rw [if_pos (by rw [hi]; exact Finset.mem_singleton_self _), if_pos hi, hN]; ring
    · rw [if_neg (by rw [Finset.mem_singleton]; exact hi), if_neg hi, hF]; ring
  rw [Finset.sum_congr rfl fun i _ => e i, Finset.sum_add_distrib, Finset.sum_const,
    Finset.sum_ite_eq', if_pos (Finset.mem_erase.mpr ⟨hj.symm, mem_univ _⟩),
    Finset.card_erase_of_mem (mem_univ _), Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_sub hk1]
  push_cast; ring

private theorem patInst_sum_eq {N0 x : ℝ} (hF : ∀ i, nodeMass w Lo i = N0 * x) (j0 : Fin k) :
    ∑ i ∈ univ.erase j0, nodeMass w (patInst Hi Lo {j0}) i = ((k : ℝ) - 1) * (N0 * x) := by
  have hk1 : 1 ≤ k := Nat.one_le_iff_ne_zero.mpr fun h => (Fin.elim0 (h ▸ j0))
  rw [Finset.sum_congr rfl fun i hi' => by
    rw [nodeMass_patInst, if_neg (by
      rw [Finset.mem_singleton]; exact Finset.ne_of_mem_erase hi'), hF]]
  rw [Finset.sum_const, Finset.card_erase_of_mem (mem_univ _), Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, Nat.cast_sub hk1]
  push_cast; ring

/-- Expanding `j0` alone on the two-level pattern instance leaves fraction
`(k-1) x / (1 + (k-1) x)` when `N i = N0 > 0` and `F i = N0 x`. -/
theorem patInst_oracle {N0 x : ℝ} (hN0 : 0 < N0) (hx : 0 ≤ x)
    (hN : ∀ i, nodeMass w Hi i = N0) (hF : ∀ i, nodeMass w Lo i = N0 * x) (hk : 1 ≤ k)
    (j0 : Fin k) :
    unexpandedFrac w (patInst Hi Lo {j0}) {j0} = KernelSums.oracleFrac k x := by
  unfold unexpandedFrac total
  rw [Finset.compl_singleton, ← Finset.add_sum_erase _ _ (mem_univ j0), patInst_sum_eq hF,
    nodeMass_patInst, if_pos (Finset.mem_singleton_self _), hN, KernelSums.oracleFrac]
  have hkR : (1 : ℝ) ≤ k := by exact_mod_cast hk
  have d : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  rw [div_eq_div_iff (by nlinarith) d.ne']
  ring

/-- **Sharp fraction window, pattern ranges.**  `N i = N0 > 0`, `F i = N0 x`,
`0 < x ≤ 1`, `k ≥ 2`: every sound fraction certificate expands all nodes on the two-level
pattern instance iff `ε < 1 / (2 + (k-2) x)`. -/
theorem pat_homog_must_expand_all_iff (hR : PatRange w Cons Hi Lo) {D0 : HInst Y n}
    (hD0 : Cons D0) {N0 x ε : ℝ} (hN0 : 0 < N0) (hx : 0 < x) (hx1 : x ≤ 1)
    (hN : ∀ i, nodeMass w Hi i = N0) (hF : ∀ i, nodeMass w Lo i = N0 * x)
    (hk : 2 ≤ k) (j0 : Fin k) :
    (∀ C : FracCertificate w Cons ε, ∀ S, C.declare (patInst Hi Lo {j0}) S → S = univ) ↔
      ε < KernelSums.fracThreshold k x := by
  have hc := patInst_cons hR hD0 {j0}
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have d1 : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  have d2 : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  have c1 : ∀ j, j ≠ j0 → fracPrice w Hi (patInst Hi Lo {j0}) j =
      KernelSums.fracThreshold k x := fun j hj => by
    rw [fracPrice, patInst_sum_ne hN hF hj, hN, KernelSums.fracThreshold]
    rw [div_eq_div_iff (by nlinarith) d1.ne']; ring
  have c0 : fracPrice w Hi (patInst Hi Lo {j0}) j0 = 1 / (1 + ((k : ℝ) - 1) * x) := by
    rw [fracPrice, patInst_sum_eq hF, hN]
    rw [div_eq_div_iff (by nlinarith) d2.ne']; ring
  have hle : KernelSums.fracThreshold k x ≤ 1 / (1 + ((k : ℝ) - 1) * x) := by
    unfold KernelSums.fracThreshold
    exact one_div_le_one_div_of_le d2 (by nlinarith)
  obtain ⟨j1, hj1⟩ := Fintype.exists_ne_of_one_lt_card (by simpa using hk) j0
  constructor
  · intro h
    have := (pat_must_expand_iff hR hc j1).mp fun C S hS => (h C S hS) ▸ mem_univ j1
    rwa [c1 j1 hj1] at this
  · intro h C S hS
    refine Finset.eq_univ_iff_forall.mpr fun j => (pat_must_expand_iff hR hc j).mpr ?_ C S hS
    by_cases hj : j = j0
    · subst hj; rw [c0]; exact lt_of_lt_of_le h hle
    · rw [c1 j hj]; exact h

/-- **Sharp relative-error window, pattern ranges.**  Same hypotheses: every sound
relative-error estimator expands all nodes iff `ε < (1 - x) / (3 + (2k-3) x)`. -/
theorem pat_homog_must_expand_all_rel_iff (hR : PatRange w Cons Hi Lo) {D0 : HInst Y n}
    (hD0 : Cons D0) {N0 x ε : ℝ} (hN0 : 0 < N0) (hx : 0 < x) (hx1 : x ≤ 1)
    (hN : ∀ i, nodeMass w Hi i = N0) (hF : ∀ i, nodeMass w Lo i = N0 * x)
    (hk : 2 ≤ k) (j0 : Fin k) :
    (∀ C : RelCertificate w Cons ε, ∀ S, C.declare (patInst Hi Lo {j0}) S → S = univ) ↔
      ε < KernelSums.relThreshold k x := by
  have hc := patInst_cons hR hD0 {j0}
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have d1 : 0 < 3 + (2 * (k : ℝ) - 3) * x := by nlinarith
  have c1 : ∀ j, j ≠ j0 → (relForced w Hi Lo (patInst Hi Lo {j0}) j ε ↔
      ε < KernelSums.relThreshold k x) := fun j hj => by
    rw [relForced, patInst_sum_ne hN hF hj, hN, hF, KernelSums.relThreshold, lt_div_iff₀ d1]
    constructor
    · intro h; nlinarith
    · intro h; nlinarith
  obtain ⟨j1, hj1⟩ := Fintype.exists_ne_of_one_lt_card (by simpa using hk) j0
  constructor
  · intro h
    exact (c1 j1 hj1).mp ((pat_must_expand_rel_iff hR hc j1).mp
      fun C S hS => (h C S hS) ▸ mem_univ j1)
  · intro h C S hS
    refine Finset.eq_univ_iff_forall.mpr fun j => (pat_must_expand_rel_iff hR hc j).mpr ?_ C S hS
    by_cases hj : j = j0
    · subst hj
      rw [relForced, patInst_sum_eq hF, hN, hF]
      have h' := (c1 j1 hj1).mpr h
      rw [relForced, patInst_sum_ne hN hF hj1, hN, hF] at h'
      have hNx : 0 < N0 * x := mul_pos hN0 hx
      have hk1x : 0 ≤ ((k : ℝ) - 1) * (N0 * x) := mul_nonneg (by linarith) hNx.le
      rcases le_or_gt 0 ε with he | he
      · have := mul_nonneg he (mul_nonneg hN0.le (sub_nonneg.mpr hx1))
        nlinarith
      · have hp : 0 < 2 * (((k : ℝ) - 1) * (N0 * x)) + N0 + N0 * x := by linarith
        have := mul_neg_of_neg_of_pos he hp
        nlinarith
    · exact (c1 j hj).mpr h

end Window

/-! ### Threshold monotonicity -/

theorem fracThreshold_anti {k : ℕ} (hk : 2 ≤ k) {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) :
    KernelSums.fracThreshold k y ≤ KernelSums.fracThreshold k x := by
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  unfold KernelSums.fracThreshold
  exact one_div_le_one_div_of_le (by nlinarith) (by nlinarith)

theorem relThreshold_anti {k : ℕ} (hk : 2 ≤ k) {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) :
    KernelSums.relThreshold k y ≤ KernelSums.relThreshold k x := by
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  unfold KernelSums.relThreshold
  rw [div_le_div_iff₀ (by nlinarith) (by nlinarith)]
  nlinarith

theorem oracleFrac_mono {k : ℕ} (hk : 1 ≤ k) {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) :
    KernelSums.oracleFrac k x ≤ KernelSums.oracleFrac k y := by
  have hkR : (1 : ℝ) ≤ k := by exact_mod_cast hk
  unfold KernelSums.oracleFrac
  exact frac_mono' zero_le_one (by nlinarith) (by nlinarith)

/-! ## Query inside the balls with exact radius: the window -/

section InsideExact

variable {d k : ℕ}

open KernelSums (gauss)

/-- Effective ratio for exact-radius nodes of `m` points with the query inside, at distance
`δ ≤ ρ`: `m e^{-(δ+ρ)²/h²} / ((m-1) + e^{-(δ-ρ)²/h²})`. -/
noncomputable def exactRatio (m : ℕ) (δ ρ h : ℝ) : ℝ :=
  (m : ℝ) * insideRatio δ ρ h / (((m : ℝ) - 1) + Real.exp (-((δ - ρ) ^ 2) / h ^ 2))

theorem insideRatio_eq (δ ρ h : ℝ) :
    insideRatio δ ρ h = KernelSums.kdeRatio δ ρ h * Real.exp (-((δ - ρ) ^ 2) / h ^ 2) := by
  unfold insideRatio KernelSums.kdeRatio
  rw [← Real.exp_add]; congr 1; ring

private theorem nearW_le_one (δ ρ h : ℝ) : Real.exp (-((δ - ρ) ^ 2) / h ^ 2) ≤ 1 := by
  apply Real.exp_le_one_iff.mpr
  rw [neg_div]; exact neg_nonpos.mpr (div_nonneg (sq_nonneg _) (sq_nonneg _))

private theorem kdeRatio_le_one {δ ρ h : ℝ} (hδ : 0 ≤ δ) (hρ : 0 ≤ ρ) :
    KernelSums.kdeRatio δ ρ h ≤ 1 := by
  unfold KernelSums.kdeRatio
  apply Real.exp_le_one_iff.mpr
  rw [neg_div]; exact neg_nonpos.mpr (div_nonneg (by positivity) (sq_nonneg _))

private theorem exact_den_pos {m : ℕ} (hm : 0 < m) (δ ρ h : ℝ) :
    0 < ((m : ℝ) - 1) + Real.exp (-((δ - ρ) ^ 2) / h ^ 2) := by
  have : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have := Real.exp_pos (-((δ - ρ) ^ 2) / h ^ 2)
  linarith

theorem exactRatio_pos {m : ℕ} (hm : 0 < m) (δ ρ h : ℝ) : 0 < exactRatio m δ ρ h := by
  unfold exactRatio insideRatio
  have : (0 : ℝ) < m := by exact_mod_cast hm
  exact div_pos (mul_pos this (Real.exp_pos _)) (exact_den_pos hm δ ρ h)

/-- `e^{-(δ+ρ)²/h²} ≤ exactRatio`: the exact-radius ratio is at least the
containment-only ratio. -/
theorem insideRatio_le_exactRatio {m : ℕ} (hm : 0 < m) (δ ρ h : ℝ) :
    insideRatio δ ρ h ≤ exactRatio m δ ρ h := by
  unfold exactRatio
  rw [le_div_iff₀ (exact_den_pos hm δ ρ h)]
  have := nearW_le_one δ ρ h
  have : 0 < insideRatio δ ρ h := Real.exp_pos _
  nlinarith

/-- `exactRatio ≤ e^{-4δρ/h²}` (the pole ratio of `TauGap.KernelSums`). -/
theorem exactRatio_le_kdeRatio {m : ℕ} (hm : 0 < m) (δ ρ h : ℝ) :
    exactRatio m δ ρ h ≤ KernelSums.kdeRatio δ ρ h := by
  unfold exactRatio
  rw [div_le_iff₀ (exact_den_pos hm δ ρ h), insideRatio_eq]
  have := nearW_le_one δ ρ h
  have hK : 0 < KernelSums.kdeRatio δ ρ h := Real.exp_pos _
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hg : 0 < Real.exp (-((δ - ρ) ^ 2) / h ^ 2) := Real.exp_pos _
  nlinarith [mul_nonneg hK.le (mul_nonneg (sub_nonneg.mpr hm1) (sub_nonneg.mpr this))]

/-- For single-point nodes the exact-radius ratio is the pole ratio `e^{-4δρ/h²}`. -/
theorem exactRatio_one (δ ρ h : ℝ) : exactRatio 1 δ ρ h = KernelSums.kdeRatio δ ρ h := by
  unfold exactRatio
  rw [insideRatio_eq]
  have hg : 0 < Real.exp (-((δ - ρ) ^ 2) / h ^ 2) := Real.exp_pos _
  push_cast
  field_simp
  ring

theorem exactRatio_le_one {m : ℕ} (hm : 0 < m) {δ ρ h : ℝ} (hδ : 0 ≤ δ) (hρ : 0 ≤ ρ) :
    exactRatio m δ ρ h ≤ 1 :=
  (exactRatio_le_kdeRatio hm δ ρ h).trans (kdeRatio_le_one hδ hρ)

/-- **Nested windows.**  For `k ≥ 2`, `m ≥ 1`, `δ, ρ ≥ 0`, with `x = e^{-(δ+ρ)²/h²}`
(containment-only), `x' = exactRatio` (exact radius) and `K = e^{-4δρ/h²}` (pole ratio):
`x ≤ x' ≤ K`, so the exact-radius window `[oracleFrac k x', fracThreshold k x')` lies inside
the containment-only window `[oracleFrac k x, fracThreshold k x)`, and the relative-error
thresholds are ordered the same way. -/
theorem exact_window_nested (hk : 2 ≤ k) {m : ℕ} (hm : 0 < m) (δ ρ h : ℝ) :
    KernelSums.oracleFrac k (insideRatio δ ρ h) ≤ KernelSums.oracleFrac k (exactRatio m δ ρ h) ∧
    KernelSums.fracThreshold k (exactRatio m δ ρ h) ≤
      KernelSums.fracThreshold k (insideRatio δ ρ h) ∧
    KernelSums.relThreshold k (exactRatio m δ ρ h) ≤
      KernelSums.relThreshold k (insideRatio δ ρ h) ∧
    KernelSums.fracThreshold k (KernelSums.kdeRatio δ ρ h) ≤
      KernelSums.fracThreshold k (exactRatio m δ ρ h) := by
  have hx : 0 ≤ insideRatio δ ρ h := (Real.exp_pos _).le
  have h1 := insideRatio_le_exactRatio hm δ ρ h
  exact ⟨oracleFrac_mono (by omega) hx h1, fracThreshold_anti hk hx h1,
    relThreshold_anti hk hx h1,
    fracThreshold_anti hk (exactRatio_pos hm δ ρ h).le (exactRatio_le_kdeRatio hm δ ρ h)⟩

/-- **Query inside the balls, exact radius: tight windows.**  `k ≥ 2` nodes of `m ≥ 1`
points, every centre at distance `δ` from the query with `0 < δ ≤ ρ`, exact-radius ball
summaries of radius `ρ`, `x' = exactRatio m δ ρ h`.  On the instance with node `j0` at its
top pattern (`m - 1` points at the query, one on the sphere nearest the query; mass
`(m-1) + e^{-(ρ-δ)²/h²}`, the per-node supremum) and the others at their far poles: it is
consistent; expanding `j0` alone leaves fraction `(k-1)x'/(1+(k-1)x')`; every sound fraction
certificate expands all nodes iff `ε < 1/(2+(k-2)x')`; every sound relative-error estimator
expands all nodes iff `ε < (1-x')/(3+(2k-3)x')`. -/
theorem kde_exact_inside_window {xq : Vec d} {μ : Fin k → Vec d} {δ ρ h ε : ℝ} {m : ℕ}
    (hδ0 : 0 < δ) (hμ : ∀ j, ‖xq - μ j‖ = δ) (hδρ : δ ≤ ρ) (hk : 2 ≤ k) (hm : 0 < m)
    (j0 : Fin k) :
    BallCons μ (fun _ => ρ)
        (patInst (n := fun _ => m) (topPat xq μ fun _ => ρ) (farPat xq μ fun _ => ρ) {j0}) ∧
    unexpandedFrac (gauss h xq)
        (patInst (n := fun _ => m) (topPat xq μ fun _ => ρ) (farPat xq μ fun _ => ρ) {j0}) {j0} =
      KernelSums.oracleFrac k (exactRatio m δ ρ h) ∧
    ((∀ C : FracCertificate (n := fun _ => m) (gauss h xq) (BallCons μ fun _ => ρ) ε,
        ∀ S, C.declare (patInst (topPat xq μ fun _ => ρ) (farPat xq μ fun _ => ρ) {j0}) S →
          S = univ) ↔ ε < KernelSums.fracThreshold k (exactRatio m δ ρ h)) ∧
    ((∀ C : RelCertificate (n := fun _ => m) (gauss h xq) (BallCons μ fun _ => ρ) ε,
        ∀ S, C.declare (patInst (topPat xq μ fun _ => ρ) (farPat xq μ fun _ => ρ) {j0}) S →
          S = univ) ↔ ε < KernelSums.relThreshold k (exactRatio m δ ρ h)) := by
  have hρ0 : 0 ≤ ρ := hδ0.le.trans hδρ
  have hδ : ∀ j, 0 < ‖xq - μ j‖ := fun j => by rw [hμ]; exact hδ0
  have hR := gauss_exact_patRange (n := fun _ => m) (ρ := fun _ => ρ) h hδ fun _ => hρ0
  set N0 : ℝ := ((m : ℝ) - 1) + Real.exp (-((δ - ρ) ^ 2) / h ^ 2) with hN0def
  have hN0 : 0 < N0 := exact_den_pos hm δ ρ h
  have hN : ∀ i, nodeMass (gauss h xq) (topPat (n := fun _ => m) xq μ fun _ => ρ) i = N0 := by
    intro i
    rw [nodeMass_topPat h hm (hδ i) hρ0, topMass, if_pos (by rw [hμ]; exact hδρ), hμ]
  have hF : ∀ i, nodeMass (gauss h xq) (farPat (n := fun _ => m) xq μ fun _ => ρ) i =
      N0 * exactRatio m δ ρ h := by
    intro i
    rw [nodeMass_farPat h (hδ i) hρ0, farMass, hμ, exactRatio, ← hN0def,
      mul_div_cancel₀ _ hN0.ne', insideRatio]
  have hx := exactRatio_pos hm δ ρ h
  have hx1 := exactRatio_le_one hm hδ0.le hρ0 (h := h)
  have hD0 : BallCons μ (fun _ => ρ) (farPat (n := fun _ => m) xq μ fun _ => ρ) :=
    ⟨fun j _ => (norm_farPt (hδ j) hρ0).le, fun j => ⟨⟨0, hm⟩, norm_farPt (hδ j) hρ0⟩⟩
  exact ⟨patInst_cons hR hD0 {j0}, patInst_oracle hN0 hx.le hN hF (by omega) j0,
    pat_homog_must_expand_all_iff hR hD0 hN0 hx hx1 hN hF hk j0,
    pat_homog_must_expand_all_rel_iff hR hD0 hN0 hx hx1 hN hF hk j0⟩

end InsideExact

/-! ## Strictness: the dual price can exceed every single-query price -/

section Strict

variable {d : ℕ}

open KernelSums (gauss)

/-- Zero-radius summaries pin every point at its centre. -/
theorem zeroRadius_nodeRange {k : ℕ} {n : Fin k → ℕ} (w : Vec d → ℝ) (hw : ∀ y, 0 ≤ w y)
    (μ : Fin k → Vec d) : NodeRange (n := n) w (BallCons μ fun _ => 0) μ μ := by
  have key : ∀ D : HInst (Vec d) n, BallCons μ (fun _ => 0) D → ∀ j t, D j t = μ j :=
    fun D hD j t => sub_eq_zero.mp (norm_le_zero_iff.mp (hD.1 j t))
  exact
    { lo_nonneg := fun j => hw _
      lo_le := fun D hD j t => by rw [key D hD j t]
      le_hi := fun D hD j t => by rw [key D hD j t]
      fill_hi := fun D hD U => ballCons_fill hD fun j _ => by simp
      fill_lo := fun D hD U => ballCons_fill hD fun j _ => by simp }

/-- Two reference nodes of one point each, at `μ 0` and `μ 1`. -/
def twoPt (μ : Fin 2 → Vec d) : HInst (Vec d) (fun _ : Fin 2 => 1) := fun j _ => μ j

theorem twoPt_cons (μ : Fin 2 → Vec d) : BallCons μ (fun _ => 0) (twoPt μ) :=
  ⟨fun j _ => by simp [twoPt], fun j => ⟨0, by simp [twoPt]⟩⟩

private theorem erase_zero : (univ.erase (0 : Fin 2)) = {1} := by decide
private theorem erase_one : (univ.erase (1 : Fin 2)) = {0} := by decide

theorem fracPrice_twoPt_zero (μ : Fin 2 → Vec d) (w : Vec d → ℝ) :
    fracPrice w (constPat (n := fun _ : Fin 2 => 1) μ) (twoPt μ) 0 =
      w (μ 0) / (w (μ 0) + w (μ 1)) := by
  rw [fracPrice, nodeMass_constPat, erase_zero, Finset.sum_singleton]
  simp [nodeMass, poleMass, twoPt]

theorem fracPrice_twoPt_one (μ : Fin 2 → Vec d) (w : Vec d → ℝ) :
    fracPrice w (constPat (n := fun _ : Fin 2 => 1) μ) (twoPt μ) 1 =
      w (μ 1) / (w (μ 1) + w (μ 0)) := by
  rw [fracPrice, nodeMass_constPat, erase_one, Finset.sum_singleton]
  simp [nodeMass, poleMass, twoPt]

/-- **Strictness of the dual price.**  Two reference points `μ 0 ≠ μ 1`, zero-radius
summaries, bandwidth `h ≠ 0`, `g = exp(-‖μ 0 - μ 1‖²/h²)` and the query node
`Q = {μ 0, μ 1}`.  For every `ε` with `g/(1+g) ≤ ε < 1/(1+g)`:
every sound dual fraction certificate for `Q` reads both nodes, while for each query
`q ∈ Q` some sound single-query certificate declares after reading exactly one node, and
no sound single-query certificate declares after reading none.  So the dual price (2 nodes)
is strictly larger than every single-query price in the node (1 node). -/
theorem dual_price_strict {μ : Fin 2 → Vec d} {h ε : ℝ}
    (hε1 : gauss h (μ 0) (μ 1) / (1 + gauss h (μ 0) (μ 1)) ≤ ε)
    (hε2 : ε < 1 / (1 + gauss h (μ 0) (μ 1))) :
    BallCons μ (fun _ => 0) (twoPt μ) ∧
    (∀ C : DualFracCertificate (n := fun _ : Fin 2 => 1) (fun q => gauss h q)
        ({μ 0, μ 1} : Set (Vec d)) (BallCons μ fun _ => 0) ε,
        ∀ S, C.declare (twoPt μ) S → S = univ) ∧
    (∀ q ∈ ({μ 0, μ 1} : Set (Vec d)),
        ∃ C : FracCertificate (n := fun _ : Fin 2 => 1) (gauss h q) (BallCons μ fun _ => 0) ε,
          ∃ S, C.declare (twoPt μ) S ∧ S.card = 1) ∧
    (∀ q ∈ ({μ 0, μ 1} : Set (Vec d)),
        ∀ C : FracCertificate (n := fun _ : Fin 2 => 1) (gauss h q) (BallCons μ fun _ => 0) ε,
          ∀ S, C.declare (twoPt μ) S → S.Nonempty) := by
  set g := gauss h (μ 0) (μ 1) with hg
  have hsym : gauss h (μ 1) (μ 0) = g := by rw [hg]; unfold gauss; rw [norm_sub_rev]
  have hg0 : 0 < g := Real.exp_pos _
  have hR : ∀ q : Vec d, NodeRange (n := fun _ : Fin 2 => 1) (gauss h q)
      (BallCons μ fun _ => 0) μ μ := fun q =>
    zeroRadius_nodeRange (gauss h q) (fun _ => (Real.exp_pos _).le) μ
  have hP : ∀ q : Vec d, PatRange (n := fun _ : Fin 2 => 1) (gauss h q)
      (BallCons μ fun _ => 0) (constPat μ) (constPat μ) := fun q =>
    patRange_of_nodeRange (hR q)
  have hD := twoPt_cons μ
  -- prices at the two queries
  have p00 : fracPrice (gauss h (μ 0)) (constPat (n := fun _ : Fin 2 => 1) μ) (twoPt μ) 0 =
      1 / (1 + g) := by rw [fracPrice_twoPt_zero, gauss_self]
  have p01 : fracPrice (gauss h (μ 0)) (constPat (n := fun _ : Fin 2 => 1) μ) (twoPt μ) 1 =
      g / (g + 1) := by rw [fracPrice_twoPt_one, gauss_self]
  have p11 : fracPrice (gauss h (μ 1)) (constPat (n := fun _ : Fin 2 => 1) μ) (twoPt μ) 1 =
      1 / (1 + g) := by rw [fracPrice_twoPt_one, gauss_self, hsym]
  have p10 : fracPrice (gauss h (μ 1)) (constPat (n := fun _ : Fin 2 => 1) μ) (twoPt μ) 0 =
      g / (g + 1) := by rw [fracPrice_twoPt_zero, gauss_self, hsym]
  have hε1' : g / (g + 1) ≤ ε := by rw [add_comm]; exact hε1
  refine ⟨hD, ?_, ?_, ?_⟩
  · rw [dual_must_expand_all_iff (fun q _ => hP q) hD]
    intro j
    fin_cases j
    · exact ⟨μ 0, Set.mem_insert _ _, by simp only [Fin.zero_eta]; rw [p00]; exact hε2⟩
    · exact ⟨μ 1, Set.mem_insert_of_mem _ rfl, by simp only [Fin.mk_one]; rw [p11]; exact hε2⟩
  · intro q hq
    rcases hq with rfl | hq
    · refine ⟨optimalPatFrac (hP (μ 0)) ε, {0}, ?_, rfl⟩
      show patSup _ _ _ _ ≤ ε
      rw [← erase_one, patSup_erase, p01]; exact hε1'
    · rw [Set.mem_singleton_iff] at hq; subst hq
      refine ⟨optimalPatFrac (hP (μ 1)) ε, {1}, ?_, rfl⟩
      show patSup _ _ _ _ ≤ ε
      rw [← erase_zero, patSup_erase, p10]; exact hε1'
  · intro q hq C S hS
    rcases hq with rfl | hq
    · exact ⟨0, (pat_must_expand_iff (hP (μ 0)) hD 0).mpr (by rw [p00]; exact hε2) C S hS⟩
    · rw [Set.mem_singleton_iff] at hq; subst hq
      exact ⟨1, (pat_must_expand_iff (hP (μ 1)) hD 1).mpr (by rw [p11]; exact hε2) C S hS⟩

/-- The strict window is nonempty, and contains `ε = 1/2`, whenever `μ 0 ≠ μ 1`, `h ≠ 0`. -/
theorem half_mem_strict_window {μ : Fin 2 → Vec d} (hμ : μ 0 ≠ μ 1) {h : ℝ} (hh : h ≠ 0) :
    gauss h (μ 0) (μ 1) / (1 + gauss h (μ 0) (μ 1)) ≤ 1 / 2 ∧
      (1 : ℝ) / 2 < 1 / (1 + gauss h (μ 0) (μ 1)) := by
  have hg0 : 0 < gauss h (μ 0) (μ 1) := Real.exp_pos _
  have hg1 : gauss h (μ 0) (μ 1) < 1 := by
    unfold gauss
    apply Real.exp_lt_one_iff.mpr
    rw [neg_div, neg_lt_zero]
    have hL : 0 < ‖μ 0 - μ 1‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hμ)
    have hh2 : 0 < h ^ 2 := lt_of_le_of_ne (sq_nonneg h) (Ne.symm (pow_ne_zero 2 hh))
    positivity
  constructor
  · rw [div_le_div_iff₀ (by linarith) (by norm_num)]; linarith
  · rw [div_lt_div_iff₀ (by norm_num) (by linarith)]; linarith

end Strict

/-! ## Dual tree over a query set: Gaussian KDE with exact-radius summaries -/

section DualKDE

variable {d k : ℕ} {n : Fin k → ℕ}

open KernelSums (gauss)

theorem topMass_nonneg {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ) {j : Fin k}
    (hn : 0 < n j) (hδ : 0 < ‖xq - μ j‖) (hρ : 0 ≤ ρ j) : 0 ≤ topMass n h xq μ ρ j := by
  rw [← nodeMass_topPat h hn hδ hρ]
  exact Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le

theorem topMass_of_out {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ) {j : Fin k}
    (hout : ρ j ≤ ‖xq - μ j‖) :
    topMass n h xq μ ρ j = (n j : ℝ) * Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) := by
  unfold topMass
  split_ifs with hin
  · have : ‖xq - μ j‖ = ρ j := le_antisymm hin hout
    rw [this, sub_self]; simp
  · rfl

/-- **Dual-tree per-node criterion (KDE, exact).**  Any query set `Q` whose points avoid
the reference centres (`0 < ‖q - μ i‖`); reference balls with exact radius `ρ i ≥ 0` (each
query may lie inside or outside each ball).  Every sound dual fraction certificate expands
reference node `j` on `D` iff some `q ∈ Q` has `ε < kdePrice_q j`. -/
theorem kde_dual_must_expand_iff {Q : Set (Vec d)} {μ : Fin k → Vec d} {ρ : Fin k → ℝ}
    {h ε : ℝ} (hQ : ∀ q ∈ Q, ∀ i, 0 < ‖q - μ i‖) (hρ : ∀ i, 0 ≤ ρ i)
    {D : HInst (Vec d) n} (hD : BallCons μ ρ D) (j : Fin k) :
    (∀ C : DualFracCertificate (fun q => gauss h q) Q (BallCons μ ρ) ε,
        ∀ S, C.declare D S → j ∈ S) ↔ ∃ q ∈ Q, ε < kdePrice n h q μ ρ D j := by
  rw [dual_must_expand_iff (fun q hq => gauss_exact_patRange (n := n) h (hQ q hq) hρ) hD j]
  constructor
  · rintro ⟨q, hq, hlt⟩; exact ⟨q, hq, by rwa [fracPrice_topPat h (hQ q hq) hρ hD] at hlt⟩
  · rintro ⟨q, hq, hlt⟩; exact ⟨q, hq, by rwa [fracPrice_topPat h (hQ q hq) hρ hD]⟩

/-- **Dual-tree per-node price (KDE) = explicit supremum.**  For nonempty `Q`: every sound
dual fraction certificate expands `j` iff `ε < sup_{q ∈ Q} kdePrice_q j`. -/
theorem kde_dual_must_expand_iff_sSup {Q : Set (Vec d)} {μ : Fin k → Vec d} {ρ : Fin k → ℝ}
    {h ε : ℝ} (hQ : ∀ q ∈ Q, ∀ i, 0 < ‖q - μ i‖) (hρ : ∀ i, 0 ≤ ρ i) (hne : Q.Nonempty)
    {D : HInst (Vec d) n} (hD : BallCons μ ρ D) (j : Fin k) :
    (∀ C : DualFracCertificate (fun q => gauss h q) Q (BallCons μ ρ) ε,
        ∀ S, C.declare D S → j ∈ S) ↔
      ε < sSup ((fun q => kdePrice n h q μ ρ D j) '' Q) := by
  rw [kde_dual_must_expand_iff hQ hρ hD j]
  exact exists_lt_iff_lt_sSup hne (B := 1) (fun q hq =>
    frac_le_one (topMass_nonneg h (ballCons_count_pos hD j) (hQ q hq j) (hρ j))
      (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)) ε

/-- **Dual-tree per-node criterion, relative error (KDE, exact).**  Every sound dual
relative-error estimator (estimates may depend on the query) expands `j` iff some `q ∈ Q`
has `ε (2 ∑_{i ≠ j} M_q i + topMass_q j + farMass_q j) < topMass_q j - farMass_q j`. -/
theorem kde_dual_must_expand_rel_iff {Q : Set (Vec d)} {μ : Fin k → Vec d} {ρ : Fin k → ℝ}
    {h ε : ℝ} (hQ : ∀ q ∈ Q, ∀ i, 0 < ‖q - μ i‖) (hρ : ∀ i, 0 ≤ ρ i)
    {D : HInst (Vec d) n} (hD : BallCons μ ρ D) (j : Fin k) :
    (∀ C : DualRelCertificate (fun q => gauss h q) Q (BallCons μ ρ) ε,
        ∀ S, C.declare D S → j ∈ S) ↔
      ∃ q ∈ Q, ε * (2 * ∑ i ∈ univ.erase j, nodeMass (gauss h q) D i + topMass n h q μ ρ j +
          farMass n h q μ ρ j) < topMass n h q μ ρ j - farMass n h q μ ρ j := by
  rw [dual_must_expand_rel_iff (fun q hq => gauss_exact_patRange (n := n) h (hQ q hq) hρ) hD j]
  constructor
  · rintro ⟨q, hq, hlt⟩; exact ⟨q, hq, (relForced_topPat h (hQ q hq) hρ hD j ε).mp hlt⟩
  · rintro ⟨q, hq, hlt⟩; exact ⟨q, hq, (relForced_topPat h (hQ q hq) hρ hD j ε).mpr hlt⟩

private theorem qNear_facts' {cq μ : Vec d} {r : ℝ} (hδ : 0 < ‖cq - μ‖) (hr : 0 ≤ r)
    (hrδ : r ≤ ‖cq - μ‖) :
    ‖qNear cq μ r - cq‖ = r ∧ ‖qNear cq μ r - μ‖ = ‖cq - μ‖ - r := by
  set δ := ‖cq - μ‖ with hδdef
  have hc : |r / δ| = r / δ := abs_of_nonneg (div_nonneg hr hδ.le)
  have e1 : qNear cq μ r - μ = (1 - r / δ) • (cq - μ) := by
    unfold qNear; rw [← hδdef, sub_smul, one_smul]; abel
  have h1 : 0 ≤ 1 - r / δ := by rw [sub_nonneg, div_le_one hδ]; exact hrδ
  refine ⟨?_, ?_⟩
  · unfold qNear; rw [← hδdef, sub_sub_cancel_left, norm_neg, norm_smul, Real.norm_eq_abs, hc,
      ← hδdef]
    field_simp
  · rw [e1, norm_smul, Real.norm_eq_abs, abs_of_nonneg h1, ← hδdef]; field_simp

/-- `∑_t e^{-(‖cq - y_t‖ + r)²/h²}`: lower bound on node `i`'s mass at any query of the
ball `(cq, r)`. -/
noncomputable def ballLowSum (h : ℝ) (cq : Vec d) (r : ℝ) (D : HInst (Vec d) n) (i : Fin k) : ℝ :=
  ∑ t, Real.exp (-((‖cq - D i t‖ + r) ^ 2) / h ^ 2)

/-- `∑_t e^{-(‖cq - y_t‖ - r)²/h²}`: upper bound on node `i`'s mass at any query of the
ball `(cq, r)` (when `‖cq - y_t‖ ≥ r`). -/
noncomputable def ballUpSum (h : ℝ) (cq : Vec d) (r : ℝ) (D : HInst (Vec d) n) (i : Fin k) : ℝ :=
  ∑ t, Real.exp (-((‖cq - D i t‖ - r) ^ 2) / h ^ 2)

/-- Closed-form lower bound on the dual price of node `j` over the query ball `(cq, r)`. -/
noncomputable def ballLower (n : Fin k → ℕ) (h : ℝ) (cq : Vec d) (μ : Fin k → Vec d)
    (ρ : Fin k → ℝ) (r : ℝ) (D : HInst (Vec d) n) (j : Fin k) : ℝ :=
  dualNear n h cq μ ρ r j / (dualNear n h cq μ ρ r j + ∑ i ∈ univ.erase j, ballUpSum h cq r D i)

/-- Closed-form upper bound on the dual price of node `j` over the query ball `(cq, r)`. -/
noncomputable def ballUpper (n : Fin k → ℕ) (h : ℝ) (cq : Vec d) (μ : Fin k → Vec d)
    (ρ : Fin k → ℝ) (r : ℝ) (D : HInst (Vec d) n) (j : Fin k) : ℝ :=
  dualNear n h cq μ ρ r j / (dualNear n h cq μ ρ r j + ∑ i ∈ univ.erase j, ballLowSum h cq r D i)

/-- **Dual tree over a query ball: closed-form bounds on the exact dual price.**
Query ball `(cq, r)`, `r ≥ 0`; reference balls with exact radius `ρ i ≥ 0`, separated
(`ρ i + r ≤ ‖cq - μ i‖`, `r < ‖cq - μ i‖`).  With `Nd j = n j e^{-(δ j - ρ j - r)²/h²}`:
* every query `q` of the ball has `kdePrice_q j ≤ U j = Nd j / (Nd j + ∑_{i≠j} ∑_t
  e^{-(‖cq - y_{i,t}‖ + r)²/h²})`;
* the query `qNear cq (μ j) r` of the ball has `L j ≤ kdePrice_q j`, with
  `L j = Nd j / (Nd j + ∑_{i≠j} ∑_t e^{-(‖cq - y_{i,t}‖ - r)²/h²})`;
* hence `ε < L j` forces node `j` on every sound dual certificate, and if node `j` is
  forced then `ε < U j`.
By inspection of the definitions (not stated as a theorem), at `r = 0` both bounds reduce
to the single-query price at `cq`. -/
theorem kde_dual_ball_bounds {cq : Vec d} {r h ε : ℝ} {μ : Fin k → Vec d} {ρ : Fin k → ℝ}
    (hr : 0 ≤ r) (hρ : ∀ i, 0 ≤ ρ i) (hsep : ∀ i, ρ i + r ≤ ‖cq - μ i‖)
    (hfar : ∀ i, r < ‖cq - μ i‖) {D : HInst (Vec d) n} (hD : BallCons μ ρ D) (j : Fin k) :
    (∀ q ∈ Metric.closedBall cq r, kdePrice n h q μ ρ D j ≤ ballUpper n h cq μ ρ r D j) ∧
    (qNear cq (μ j) r ∈ Metric.closedBall cq r ∧
      ballLower n h cq μ ρ r D j ≤ kdePrice n h (qNear cq (μ j) r) μ ρ D j) ∧
    (ε < ballLower n h cq μ ρ r D j →
      ∀ C : DualFracCertificate (fun q => gauss h q) (Metric.closedBall cq r) (BallCons μ ρ) ε,
        ∀ S, C.declare D S → j ∈ S) ∧
    ((∀ C : DualFracCertificate (fun q => gauss h q) (Metric.closedBall cq r) (BallCons μ ρ) ε,
        ∀ S, C.declare D S → j ∈ S) → ε < ballUpper n h cq μ ρ r D j) := by
  -- distances from queries of the ball
  have hdist : ∀ q ∈ Metric.closedBall cq r, ∀ i, ‖cq - μ i‖ - r ≤ ‖q - μ i‖ := by
    intro q hq i
    rw [Metric.mem_closedBall, dist_eq_norm] at hq
    have := norm_sub_le_norm_sub_add_norm_sub cq q (μ i)
    rw [norm_sub_rev cq q] at this
    linarith
  have hQ : ∀ q ∈ Metric.closedBall cq r, ∀ i, 0 < ‖q - μ i‖ := fun q hq i => by
    have := hdist q hq i; have := hfar i; linarith
  have hout : ∀ q ∈ Metric.closedBall cq r, ∀ i, ρ i ≤ ‖q - μ i‖ := fun q hq i => by
    have := hdist q hq i; have := hsep i; linarith
  have hlow0 : 0 ≤ ∑ i ∈ univ.erase j, ballLowSum (n := n) h cq r D i :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
  have hNd0 : 0 ≤ dualNear n h cq μ ρ r j := by unfold dualNear; positivity
  have hupper : ∀ q ∈ Metric.closedBall cq r,
      kdePrice n h q μ ρ D j ≤ ballUpper n h cq μ ρ r D j := by
    intro q hq
    have hqr : ‖q - cq‖ ≤ r := by rw [Metric.mem_closedBall, dist_eq_norm] at hq; exact hq
    unfold kdePrice ballUpper
    refine frac_le_frac (topMass_nonneg h (ballCons_count_pos hD j) (hQ q hq j) (hρ j)) ?_
      hlow0 ?_
    · rw [topMass_of_out h (hout q hq j), dualNear]
      apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
      apply Real.exp_le_exp.mpr
      rw [neg_div, neg_div, neg_le_neg_iff]
      apply div_le_div_of_nonneg_right _ (sq_nonneg h)
      have := hdist q hq j; have := hsep j
      nlinarith
    · apply Finset.sum_le_sum fun i _ => ?_
      unfold nodeMass ballLowSum
      apply Finset.sum_le_sum fun t _ => ?_
      apply gauss_ge_of_dist_le h
      have := norm_sub_le_norm_sub_add_norm_sub q cq (D i t)
      linarith
  have hδj : 0 < ‖cq - μ j‖ := lt_of_le_of_lt hr (hfar j)
  obtain ⟨hq1, hq2⟩ := qNear_facts' hδj hr (hfar j).le
  have hqmem : qNear cq (μ j) r ∈ Metric.closedBall cq r := by
    rw [Metric.mem_closedBall, dist_eq_norm]; exact hq1.le
  have hlower : ballLower n h cq μ ρ r D j ≤ kdePrice n h (qNear cq (μ j) r) μ ρ D j := by
    set qj := qNear cq (μ j) r
    unfold kdePrice ballLower
    have htop : topMass n h qj μ ρ j = dualNear n h cq μ ρ r j := by
      rw [topMass_of_out h (hout qj hqmem j), dualNear, hq2]
      congr 4; ring
    rw [htop]
    refine frac_le_frac hNd0 le_rfl
      (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le) ?_
    apply Finset.sum_le_sum fun i _ => ?_
    unfold nodeMass ballUpSum
    apply Finset.sum_le_sum fun t _ => ?_
    have hyc : ‖cq - μ i‖ ≤ ‖cq - D i t‖ + ρ i := by
      have := norm_sub_le_norm_sub_add_norm_sub cq (D i t) (μ i)
      have := hD.1 i t
      linarith
    have hsi := hsep i
    have tri := norm_sub_le_norm_sub_add_norm_sub cq qj (D i t)
    rw [norm_sub_rev cq qj] at tri
    exact gauss_le_of_dist_ge h (by linarith) (by linarith)
  refine ⟨hupper, ⟨hqmem, hlower⟩, ?_, ?_⟩
  · intro hε
    exact (kde_dual_must_expand_iff hQ hρ hD j).mpr ⟨_, hqmem, lt_of_lt_of_le hε hlower⟩
  · intro hforced
    obtain ⟨q, hq, hlt⟩ := (kde_dual_must_expand_iff hQ hρ hD j).mp hforced
    exact lt_of_lt_of_le hlt (hupper q hq)

end DualKDE

end TauGap.KernelSumsDual
