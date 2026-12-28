import TauGap.KernelSums

/-!
# TauGap.KernelSumsGeneral

Heterogeneous nodes, dual-tree (query-node) certificates and queries inside a ball, for
the price of certainty of kernel sums (`TauGap.KernelSums`).

## Heterogeneous nodes: the exact twin supremum

Node `j` holds `n j` points (`HInst`).  `NodeRange w Cons hi lo` says that on every
consistent instance each point of node `j` weighs between `w (lo j)` and `w (hi j)`, and
that overwriting any set of nodes entirely with their `hi` (or `lo`) point keeps the
instance consistent.  Write `N j = n j * w (hi j)`, `F j = n j * w (lo j)` (`poleMass`) and
`M j` for the exact mass of node `j`.  For a rule that has expanded `S` (`U = Sᶜ`):

* `supFrac_attained`, `unexpandedFrac_le_supFrac`: the supremum of the unexpanded fraction
  over consistent instances with the same view is exactly
  `(∑_{U} N j) / (∑_{S} M j + ∑_{U} N j)` (`supFrac`), attained by the twin that puts the
  unexpanded nodes at their `hi` points;
* `exists_frac_cert_iff`: a sound fraction certificate can declare at `(D, S)` iff
  `supFrac ≤ ε` (the rule "declare iff `supFrac ≤ ε`", `optimalFrac`, is sound);
* `must_expand_iff`: every sound fraction certificate expands node `j` on `D` iff
  `ε < N j / (N j + ∑_{i ≠ j} M i)`; `must_expand_all` for all nodes;
* relative error (any estimator from the view): `exists_rel_cert_iff` (declarable iff
  `b - a ≤ ε (a + b)` with `a = ∑_S M + ∑_U F`, `b = ∑_S M + ∑_U N`; the estimator
  `2ab/(a+b)` attains it), and `must_expand_rel_iff`: node `j` must be expanded iff
  `ε (2 ∑_{i ≠ j} M i + N j + F j) < N j - F j`;
* `base_must_expand_all_iff`, `base_must_expand_all_rel_iff`: the two-level instance
  (node `j0` at `hi`, the others at `lo`) in terms of `N`, `F` only;
  `homog_base_must_expand_all_iff`, `homog_base_must_expand_all_rel_iff`: for equal nodes
  (`F = N x`) these are exactly `ε < 1/(2+(k-2)x)` and `ε < (1-x)/(3+(2k-3)x)`, so the
  windows of `TauGap.KernelSums` are sharp at their upper end.

Gaussian KDE (`gauss h xq y = exp (-‖xq-y‖²/h²)`): `gauss_nodeRange` (balls with centre
`μ j`, exact radius `ρ j`, count `n j`, query outside every ball:
`0 ≤ ρ j ≤ δ j` with `δ j = ‖xq - μ j‖ > 0`) gives `N j = n j exp(-(δ j-ρ j)²/h²)`,
`F j = n j exp(-(δ j+ρ j)²/h²)` (`kde_poleMass_near`, `kde_poleMass_far`); headlines
`kde_het_frac_exact`, `kde_het_must_expand_iff`, `kde_het_must_expand_rel_iff`.

## Dual tree

`DualFracCertificate` / `DualRelCertificate`: one declaration for a whole set `Q` of
queries, sound for every `q ∈ Q`.  `toSingle` turns one into a single-query certificate
for each `q ∈ Q`, so every single-query lower bound transfers (`dual_must_expand_of_single`,
`dual_must_expand_rel_of_single`), and `dual_frac_exact` characterises the dual
declarations as `∀ q ∈ Q, supFrac_q ≤ ε`.  For a query ball `(cq, r)` and a reference
ball `(μ, ρ)` with `δ = ‖cq - μ‖ ≥ ρ + r`, the node-node kernel range is
`[exp(-(δ+(ρ+r))²/h²), exp(-(δ-(ρ+r))²/h²)]` (`gauss_dual_bounds`), both ends attained
(`gauss_dual_attained`).  `kde_dual_must_expand`: a sound dual certificate must expand
reference node `j` whenever `ε < Nd j / (∑_i Nd i)`, `Nd i = n i exp(-(δ i-ρ i-r)²/h²)`.

## Query inside a ball

`gauss_inside_nodeRange`: with containment-only summaries (`‖y - μ j‖ ≤ ρ j`), and any
`δ j > 0`, the near weight is `1` when `δ j ≤ ρ j` (attained at `y = xq`) and the far
weight is `exp(-(δ j+ρ j)²/h²)`.  `kde_inside_window`: all centres at distance
`0 < δ ≤ ρ`, `x = exp(-(δ+ρ)²/h²)`: node `0` alone leaves fraction
`(k-1)x/(1+(k-1)x)`, and every sound certificate expands all nodes iff
`ε < 1/(2+(k-2)x)` (fraction form), resp. iff `ε < (1-x)/(3+(2k-3)x)` (relative form).
`insideRatio_le_kdeRatio`: this `x` is at most the pole ratio `exp(-4δρ/h²)`.

The twin argument is the adversary argument of Fagin, Lotem and Naor; the dual-tree
setting is that of Gray and Moore.
-/

namespace TauGap.KernelSumsGeneral

open Finset
open scoped BigOperators

/-! ## Heterogeneous instances -/

/-- A heterogeneous instance: node `j` holds `n j` points. -/
abbrev HInst (Y : Type*) {k : ℕ} (n : Fin k → ℕ) := (j : Fin k) → Fin (n j) → Y

variable {Y : Type*} {k : ℕ} {n : Fin k → ℕ}

/-- Mass of node `j`. -/
noncomputable def nodeMass (w : Y → ℝ) (D : HInst Y n) (j : Fin k) : ℝ := ∑ t, w (D j t)

/-- The kernel (Gibbs) sum. -/
noncomputable def total (w : Y → ℝ) (D : HInst Y n) : ℝ := ∑ j, nodeMass w D j

/-- Fraction of the sum carried by the unexpanded nodes `Sᶜ`. -/
noncomputable def unexpandedFrac (w : Y → ℝ) (D : HInst Y n) (S : Finset (Fin k)) : ℝ :=
  (∑ j ∈ Sᶜ, nodeMass w D j) / total w D

/-- Same points on the expanded nodes `S`. -/
def AgreeOn (D D' : HInst Y n) (S : Finset (Fin k)) : Prop := ∀ j ∈ S, D j = D' j

/-- A sound summary-based certificate for the unexpanded fraction. -/
structure FracCertificate (w : Y → ℝ) (Cons : HInst Y n → Prop) (ε : ℝ) where
  declare : HInst Y n → Finset (Fin k) → Prop
  agree : ∀ D D' S, Cons D → Cons D' → AgreeOn D D' S → declare D S → declare D' S
  sound : ∀ D S, Cons D → declare D S → unexpandedFrac w D S ≤ ε

/-- A sound summary-based relative-error estimator. -/
structure RelCertificate (w : Y → ℝ) (Cons : HInst Y n → Prop) (ε : ℝ) where
  declare : HInst Y n → Finset (Fin k) → Prop
  est : HInst Y n → Finset (Fin k) → ℝ
  agree : ∀ D D' S, Cons D → Cons D' → AgreeOn D D' S → declare D S →
    declare D' S ∧ est D' S = est D S
  sound : ∀ D S, Cons D → declare D S → |est D S - total w D| ≤ ε * total w D

/-- Overwrite the nodes in `U` entirely with their point `p j`. -/
def fill (D : HInst Y n) (U : Finset (Fin k)) (p : Fin k → Y) : HInst Y n :=
  fun j => if j ∈ U then fun _ => p j else D j

/-- `n j * w (p j)`: the mass of node `j` placed entirely at `p j`. -/
noncomputable def poleMass (n : Fin k → ℕ) (w : Y → ℝ) (p : Fin k → Y) (j : Fin k) : ℝ :=
  (n j : ℝ) * w (p j)

/-- Exact mass of the expanded nodes. -/
noncomputable def expMass (w : Y → ℝ) (D : HInst Y n) (S : Finset (Fin k)) : ℝ :=
  ∑ j ∈ S, nodeMass w D j

/-- Total of the twin that puts every unexpanded node at `p`. -/
noncomputable def poleTotal (w : Y → ℝ) (p : Fin k → Y) (D : HInst Y n)
    (S : Finset (Fin k)) : ℝ :=
  expMass w D S + ∑ j ∈ Sᶜ, poleMass n w p j

/-- The heterogeneous twin supremum `∑_U N / (∑_S M + ∑_U N)`. -/
noncomputable def supFrac (w : Y → ℝ) (hi : Fin k → Y) (D : HInst Y n)
    (S : Finset (Fin k)) : ℝ :=
  (∑ j ∈ Sᶜ, poleMass n w hi j) / poleTotal w hi D S

/-- Per-point weight range of every node, with both ends attainable by overwriting. -/
structure NodeRange (w : Y → ℝ) (Cons : HInst Y n → Prop) (hi lo : Fin k → Y) : Prop where
  lo_nonneg : ∀ j, 0 ≤ w (lo j)
  lo_le : ∀ D, Cons D → ∀ j t, w (lo j) ≤ w (D j t)
  le_hi : ∀ D, Cons D → ∀ j t, w (D j t) ≤ w (hi j)
  fill_hi : ∀ D, Cons D → ∀ U, Cons (fill D U hi)
  fill_lo : ∀ D, Cons D → ∀ U, Cons (fill D U lo)

section Abstract

variable {w : Y → ℝ} {Cons : HInst Y n → Prop} {hi lo : Fin k → Y}

theorem nodeMass_fill (w : Y → ℝ) (D : HInst Y n) (U : Finset (Fin k)) (p : Fin k → Y)
    (j : Fin k) :
    nodeMass w (fill D U p) j = if j ∈ U then poleMass n w p j else nodeMass w D j := by
  by_cases hj : j ∈ U <;> simp [nodeMass, fill, hj, poleMass]

theorem agree_fill {D : HInst Y n} {U S : Finset (Fin k)} (p : Fin k → Y)
    (h : ∀ j ∈ S, j ∉ U) : AgreeOn D (fill D U p) S := by
  intro j hj
  simp [fill, h j hj]

theorem expMass_congr {D D' : HInst Y n} {S : Finset (Fin k)} (h : AgreeOn D D' S) :
    expMass w D S = expMass w D' S :=
  Finset.sum_congr rfl fun j hj => by unfold nodeMass; rw [h j hj]

theorem total_split (D : HInst Y n) (S : Finset (Fin k)) :
    total w D = expMass w D S + ∑ j ∈ Sᶜ, nodeMass w D j := by
  rw [add_comm]; exact (Finset.sum_compl_add_sum S _).symm

theorem total_erase (D : HInst Y n) (j : Fin k) :
    total w D = nodeMass w D j + ∑ i ∈ univ.erase j, nodeMass w D i :=
  (Finset.add_sum_erase _ _ (mem_univ j)).symm

theorem compl_erase_univ (j : Fin k) : (univ.erase j)ᶜ = {j} := by
  ext i; simp

theorem poleMass_le_nodeMass_hi (hR : NodeRange w Cons hi lo) {D : HInst Y n} (hD : Cons D)
    (j : Fin k) : nodeMass w D j ≤ poleMass n w hi j := by
  unfold nodeMass poleMass
  calc ∑ t, w (D j t) ≤ ∑ _t : Fin (n j), w (hi j) :=
        Finset.sum_le_sum fun t _ => hR.le_hi D hD j t
    _ = _ := by simp

theorem poleMass_lo_le_nodeMass (hR : NodeRange w Cons hi lo) {D : HInst Y n} (hD : Cons D)
    (j : Fin k) : poleMass n w lo j ≤ nodeMass w D j := by
  unfold nodeMass poleMass
  calc (n j : ℝ) * w (lo j) = ∑ _t : Fin (n j), w (lo j) := by simp
    _ ≤ ∑ t, w (D j t) := Finset.sum_le_sum fun t _ => hR.lo_le D hD j t

theorem poleMass_lo_nonneg (hR : NodeRange w Cons hi lo) (j : Fin k) :
    0 ≤ poleMass n w lo j :=
  mul_nonneg (Nat.cast_nonneg _) (hR.lo_nonneg j)

theorem nodeMass_nonneg (hR : NodeRange w Cons hi lo) {D : HInst Y n} (hD : Cons D)
    (j : Fin k) : 0 ≤ nodeMass w D j :=
  (poleMass_lo_nonneg hR j).trans (poleMass_lo_le_nodeMass hR hD j)

theorem weight_nonneg (hR : NodeRange w Cons hi lo) {D : HInst Y n} (hD : Cons D)
    (j : Fin k) (t : Fin (n j)) : 0 ≤ w (D j t) :=
  (hR.lo_nonneg j).trans (hR.lo_le D hD j t)

private theorem frac_mono {E u U : ℝ} (hE : 0 ≤ E) (hu : 0 ≤ u) (huU : u ≤ U) :
    u / (E + u) ≤ U / (E + U) := by
  rcases eq_or_lt_of_le (add_nonneg hE hu) with h0 | hpos
  · rw [← h0, div_zero]; exact div_nonneg (hu.trans huU) (by linarith)
  · rw [div_le_div_iff₀ hpos (by linarith)]; nlinarith

theorem supFrac_congr {D D' : HInst Y n} {S : Finset (Fin k)} (h : AgreeOn D D' S) :
    supFrac w hi D S = supFrac w hi D' S := by
  unfold supFrac poleTotal; rw [expMass_congr h]

/-- Every consistent instance with the same view has unexpanded fraction at most
`supFrac`. -/
theorem unexpandedFrac_le_supFrac (hR : NodeRange w Cons hi lo) {D D' : HInst Y n}
    {S : Finset (Fin k)} (hD' : Cons D') (hag : AgreeOn D D' S) :
    unexpandedFrac w D' S ≤ supFrac w hi D S := by
  rw [supFrac_congr hag]
  unfold unexpandedFrac supFrac poleTotal
  rw [total_split (w := w) D' S]
  exact frac_mono (Finset.sum_nonneg fun j _ => nodeMass_nonneg hR hD' j)
    (Finset.sum_nonneg fun j _ => nodeMass_nonneg hR hD' j)
    (Finset.sum_le_sum fun j _ => poleMass_le_nodeMass_hi hR hD' j)

theorem total_fill_compl (D : HInst Y n) (S : Finset (Fin k)) (p : Fin k → Y) :
    total w (fill D Sᶜ p) = poleTotal w p D S := by
  rw [total_split (w := w) _ S, poleTotal,
    ← expMass_congr (agree_fill p fun j hj => by simpa using hj)]
  congr 1
  exact Finset.sum_congr rfl fun j hj => by rw [nodeMass_fill, if_pos hj]

/-- **The supremum is attained** by the twin that fills the unexpanded nodes with `hi`. -/
theorem supFrac_attained (hR : NodeRange w Cons hi lo) {D : HInst Y n} (hD : Cons D)
    (S : Finset (Fin k)) :
    Cons (fill D Sᶜ hi) ∧ AgreeOn D (fill D Sᶜ hi) S ∧
      unexpandedFrac w (fill D Sᶜ hi) S = supFrac w hi D S := by
  refine ⟨hR.fill_hi D hD _, agree_fill hi fun j hj => by simpa using hj, ?_⟩
  unfold unexpandedFrac supFrac
  rw [total_fill_compl]
  congr 1
  exact Finset.sum_congr rfl fun j hj => by rw [nodeMass_fill, if_pos hj]

/-- **Necessity.**  A sound fraction certificate declaring at `(D, S)` forces
`supFrac ≤ ε`. -/
theorem frac_cert_needs (hR : NodeRange w Cons hi lo) {ε : ℝ} (C : FracCertificate w Cons ε)
    {D : HInst Y n} (hD : Cons D) {S : Finset (Fin k)} (hS : C.declare D S) :
    supFrac w hi D S ≤ ε := by
  obtain ⟨hc, hag, heq⟩ := supFrac_attained hR hD S
  rw [← heq]
  exact C.sound _ S hc (C.agree _ _ S hD hc hag hS)

/-- The optimal fraction certificate: declare iff `supFrac ≤ ε`. -/
def optimalFrac (hR : NodeRange w Cons hi lo) (ε : ℝ) : FracCertificate w Cons ε where
  declare D S := supFrac w hi D S ≤ ε
  agree D D' S _ _ hag h := by rw [← supFrac_congr hag]; exact h
  sound D S hD h := (unexpandedFrac_le_supFrac hR hD fun _ _ => rfl).trans h

/-- **Exact characterisation.**  A sound fraction certificate can declare at `(D, S)` iff
`∑_U N / (∑_S M + ∑_U N) ≤ ε`. -/
theorem exists_frac_cert_iff (hR : NodeRange w Cons hi lo) {ε : ℝ} {D : HInst Y n}
    (hD : Cons D) (S : Finset (Fin k)) :
    (∃ C : FracCertificate w Cons ε, C.declare D S) ↔ supFrac w hi D S ≤ ε :=
  ⟨fun ⟨C, hC⟩ => frac_cert_needs hR C hD hC, fun h => ⟨optimalFrac hR ε, h⟩⟩

/-- `supFrac` after expanding every node except `j`. -/
theorem supFrac_erase (D : HInst Y n) (j : Fin k) :
    supFrac w hi D (univ.erase j) =
      poleMass n w hi j / (poleMass n w hi j + ∑ i ∈ univ.erase j, nodeMass w D i) := by
  unfold supFrac poleTotal expMass
  rw [compl_erase_univ, Finset.sum_singleton, add_comm (∑ i ∈ univ.erase j, _)]

/-- Core of the per-node criterion: overwrite only node `j` with a point `P j` of weight
`a`; needs only nonnegative weights and consistency of this one twin. -/
theorem must_expand_node_core (hnn : ∀ D, Cons D → ∀ j t, 0 ≤ w (D j t))
    {D : HInst Y n} (hD : Cons D) {j : Fin k} {P : Fin k → Y} (hfill : Cons (fill D {j} P))
    {ε : ℝ} (hε : ε < poleMass n w P j / (poleMass n w P j + ∑ i ∈ univ.erase j, nodeMass w D i))
    (C : FracCertificate w Cons ε) {S : Finset (Fin k)} (hS : C.declare D S) : j ∈ S := by
  by_contra hj
  have hag : AgreeOn D (fill D {j} P) S := agree_fill P fun i hi h => by
    rw [Finset.mem_singleton] at h; exact hj (h ▸ hi)
  have hs := C.sound _ S hfill (C.agree _ _ S hD hfill hag hS)
  have hnn' : ∀ i, 0 ≤ nodeMass w (fill D {j} P) i := fun i =>
    Finset.sum_nonneg fun t _ => hnn _ hfill i t
  have hT : total w (fill D {j} P) =
      poleMass n w P j + ∑ i ∈ univ.erase j, nodeMass w D i := by
    rw [total_erase _ j, nodeMass_fill, if_pos (Finset.mem_singleton_self j)]
    congr 1
    exact Finset.sum_congr rfl fun i hi => by
      rw [nodeMass_fill, if_neg (by rw [Finset.mem_singleton]; exact Finset.ne_of_mem_erase hi)]
  have hu : poleMass n w P j ≤ ∑ i ∈ Sᶜ, nodeMass w (fill D {j} P) i := by
    have := Finset.single_le_sum (fun i _ => hnn' i) (Finset.mem_compl.mpr hj)
    rwa [nodeMass_fill, if_pos (Finset.mem_singleton_self j)] at this
  have hT0 : 0 ≤ total w (fill D {j} P) := Finset.sum_nonneg fun i _ => hnn' i
  have : poleMass n w P j / total w (fill D {j} P) ≤ unexpandedFrac w (fill D {j} P) S :=
    div_le_div_of_nonneg_right hu hT0
  rw [hT] at this
  linarith

/-- **Per-node criterion (exact).**  On a consistent instance `D`, every sound fraction
certificate expands node `j` iff `ε < N j / (N j + ∑_{i ≠ j} M i)`. -/
theorem must_expand_iff (hR : NodeRange w Cons hi lo) {ε : ℝ} {D : HInst Y n} (hD : Cons D)
    (j : Fin k) :
    (∀ C : FracCertificate w Cons ε, ∀ S, C.declare D S → j ∈ S) ↔
      ε < poleMass n w hi j / (poleMass n w hi j + ∑ i ∈ univ.erase j, nodeMass w D i) := by
  constructor
  · intro h
    by_contra hne
    push_neg at hne
    have hd : (optimalFrac hR ε).declare D (univ.erase j) := by
      show supFrac w hi D (univ.erase j) ≤ ε
      rw [supFrac_erase]; exact hne
    exact Finset.notMem_erase j univ (h _ _ hd)
  · intro hε C S hS
    exact must_expand_node_core (fun D hD j t => weight_nonneg hR hD j t) hD
      (hR.fill_hi D hD {j}) hε C hS

/-- **Must expand all.** -/
theorem must_expand_all (hR : NodeRange w Cons hi lo) {ε : ℝ} {D : HInst Y n} (hD : Cons D)
    (h : ∀ j, ε < poleMass n w hi j / (poleMass n w hi j + ∑ i ∈ univ.erase j, nodeMass w D i))
    (C : FracCertificate w Cons ε) {S : Finset (Fin k)} (hS : C.declare D S) : S = univ :=
  Finset.eq_univ_iff_forall.mpr fun j => (must_expand_iff hR hD j).mpr (h j) C S hS

/-- Instance-free sufficient condition: `ε < N j / ∑_i N i` forces node `j` on every
consistent instance. -/
theorem must_expand_of_nearShare (hR : NodeRange w Cons hi lo) {ε : ℝ} {D : HInst Y n}
    (hD : Cons D) {j : Fin k}
    (hε : ε < poleMass n w hi j / (poleMass n w hi j + ∑ i ∈ univ.erase j, poleMass n w hi i))
    (C : FracCertificate w Cons ε) {S : Finset (Fin k)} (hS : C.declare D S) : j ∈ S := by
  refine (must_expand_iff hR hD j).mpr (lt_of_lt_of_le hε ?_) C S hS
  have hN : 0 ≤ poleMass n w hi j :=
    (nodeMass_nonneg hR hD j).trans (poleMass_le_nodeMass_hi hR hD j)
  have hM : 0 ≤ ∑ i ∈ univ.erase j, nodeMass w D i :=
    Finset.sum_nonneg fun i _ => nodeMass_nonneg hR hD i
  have hle : ∑ i ∈ univ.erase j, nodeMass w D i ≤ ∑ i ∈ univ.erase j, poleMass n w hi i :=
    Finset.sum_le_sum fun i _ => poleMass_le_nodeMass_hi hR hD i
  rcases eq_or_lt_of_le hN with h0 | hpos
  · rw [← h0, zero_div, zero_div]
  · exact div_le_div_of_nonneg_left hN (by linarith) (by linarith)

/-! ### Relative error -/

private theorem rel_interval {a b E : ℝ} {ε : ℝ} (hb : |E - b| ≤ ε * b) (ha : |E - a| ≤ ε * a) :
    b - a ≤ ε * (a + b) := by
  have h1 := le_abs_self (b - E)
  have h2 := le_abs_self (E - a)
  rw [abs_sub_comm] at h1
  linarith

theorem total_twin_lo_le (hR : NodeRange w Cons hi lo) {D : HInst Y n} (hD : Cons D)
    (S : Finset (Fin k)) : poleTotal w lo D S ≤ total w D := by
  rw [total_split (w := w) D S, poleTotal]
  have := Finset.sum_le_sum fun j (_ : j ∈ Sᶜ) => poleMass_lo_le_nodeMass hR hD j
  linarith

theorem total_le_twin_hi (hR : NodeRange w Cons hi lo) {D : HInst Y n} (hD : Cons D)
    (S : Finset (Fin k)) : total w D ≤ poleTotal w hi D S := by
  rw [total_split (w := w) D S, poleTotal]
  have := Finset.sum_le_sum fun j (_ : j ∈ Sᶜ) => poleMass_le_nodeMass_hi hR hD j
  linarith

theorem poleTotal_congr {p : Fin k → Y} {D D' : HInst Y n} {S : Finset (Fin k)}
    (h : AgreeOn D D' S) : poleTotal w p D S = poleTotal w p D' S := by
  unfold poleTotal; rw [expMass_congr h]

/-- **Relative-error necessity.**  With `a`, `b` the low and high twin totals,
a sound relative-error estimator declaring at `(D, S)` forces `b - a ≤ ε (a + b)`. -/
theorem rel_cert_needs (hR : NodeRange w Cons hi lo) {ε : ℝ} (C : RelCertificate w Cons ε)
    {D : HInst Y n} (hD : Cons D) {S : Finset (Fin k)} (hS : C.declare D S) :
    poleTotal w hi D S - poleTotal w lo D S ≤
      ε * (poleTotal w lo D S + poleTotal w hi D S) := by
  have agH : AgreeOn D (fill D Sᶜ hi) S := agree_fill hi fun j hj => by simpa using hj
  have agL : AgreeOn D (fill D Sᶜ lo) S := agree_fill lo fun j hj => by simpa using hj
  have cH := hR.fill_hi D hD Sᶜ
  have cL := hR.fill_lo D hD Sᶜ
  obtain ⟨dH, eH⟩ := C.agree _ _ S hD cH agH hS
  obtain ⟨dL, eL⟩ := C.agree _ _ S hD cL agL hS
  have sH := C.sound _ S cH dH
  have sL := C.sound _ S cL dL
  rw [eH, total_fill_compl] at sH
  rw [eL, total_fill_compl] at sL
  exact rel_interval sH sL

/-- The harmonic-mean estimate `2ab/(a+b)`. -/
noncomputable def hmEst (a b : ℝ) : ℝ := 2 * a * b / (a + b)

private theorem hmEst_sound {a b Z ε : ℝ} (ha : 0 ≤ a) (haZ : a ≤ Z) (hZb : Z ≤ b)
    (h : b - a ≤ ε * (a + b)) : |hmEst a b - Z| ≤ ε * Z := by
  unfold hmEst
  rcases eq_or_lt_of_le (add_nonneg ha (ha.trans (haZ.trans hZb))) with h0 | hpos
  · have hb : b = 0 := by linarith
    have hZ : Z = 0 := by linarith
    rw [← h0, div_zero, hZ]; simp
  · have hε : 0 ≤ ε := by
      by_contra hn; push_neg at hn; nlinarith
    have e1 : 2 * a * b / (a + b) - a = a * (b - a) / (a + b) := by field_simp; ring
    have e2 : b - 2 * a * b / (a + b) = b * (b - a) / (a + b) := by field_simp; ring
    have u1 : a * (b - a) / (a + b) ≤ ε * a := by
      rw [div_le_iff₀ hpos]; nlinarith
    have u2 : b * (b - a) / (a + b) ≤ ε * b := by
      rw [div_le_iff₀ hpos]; nlinarith
    have hE0 : 0 ≤ 2 * a * b / (a + b) := by
      apply div_nonneg _ hpos.le; nlinarith
    rw [abs_le]
    constructor
    · rcases le_or_gt ε 1 with h1 | h1
      · nlinarith
      · nlinarith
    · nlinarith

/-- The optimal relative-error estimator: declare iff `b - a ≤ ε (a + b)`, estimate
`2ab/(a+b)`. -/
noncomputable def optimalRel (hR : NodeRange w Cons hi lo) (ε : ℝ) : RelCertificate w Cons ε where
  declare D S := poleTotal w hi D S - poleTotal w lo D S ≤
      ε * (poleTotal w lo D S + poleTotal w hi D S)
  est D S := hmEst (poleTotal w lo D S) (poleTotal w hi D S)
  agree D D' S _ _ hag h := by
    rw [← poleTotal_congr hag, ← poleTotal_congr hag]; exact ⟨h, rfl⟩
  sound D S hD h := by
    have ha : 0 ≤ poleTotal w lo D S :=
      add_nonneg (Finset.sum_nonneg fun j _ => nodeMass_nonneg hR hD j)
        (Finset.sum_nonneg fun j _ => poleMass_lo_nonneg hR j)
    exact hmEst_sound ha (total_twin_lo_le hR hD S) (total_le_twin_hi hR hD S) h

/-- **Exact characterisation, relative error.** -/
theorem exists_rel_cert_iff (hR : NodeRange w Cons hi lo) {ε : ℝ} {D : HInst Y n}
    (hD : Cons D) (S : Finset (Fin k)) :
    (∃ C : RelCertificate w Cons ε, C.declare D S) ↔
      poleTotal w hi D S - poleTotal w lo D S ≤
        ε * (poleTotal w lo D S + poleTotal w hi D S) :=
  ⟨fun ⟨C, hC⟩ => rel_cert_needs hR C hD hC, fun h => ⟨optimalRel hR ε, h⟩⟩

theorem poleTotal_erase (p : Fin k → Y) (D : HInst Y n) (j : Fin k) :
    poleTotal w p D (univ.erase j) = ∑ i ∈ univ.erase j, nodeMass w D i + poleMass n w p j := by
  unfold poleTotal expMass; rw [compl_erase_univ, Finset.sum_singleton]

/-- **Per-node criterion, relative error (exact).**  Every sound relative-error estimator
expands node `j` on `D` iff `ε (2 ∑_{i ≠ j} M i + N j + F j) < N j - F j`. -/
theorem must_expand_rel_iff (hR : NodeRange w Cons hi lo) {ε : ℝ} {D : HInst Y n}
    (hD : Cons D) (j : Fin k) :
    (∀ C : RelCertificate w Cons ε, ∀ S, C.declare D S → j ∈ S) ↔
      ε * (2 * ∑ i ∈ univ.erase j, nodeMass w D i + poleMass n w hi j + poleMass n w lo j) <
        poleMass n w hi j - poleMass n w lo j := by
  constructor
  · intro h
    by_contra hne
    push_neg at hne
    have hd : (optimalRel hR ε).declare D (univ.erase j) := by
      show poleTotal w hi D (univ.erase j) - poleTotal w lo D (univ.erase j) ≤
        ε * (poleTotal w lo D (univ.erase j) + poleTotal w hi D (univ.erase j))
      rw [poleTotal_erase, poleTotal_erase]
      linarith
    exact Finset.notMem_erase j univ (h _ _ hd)
  · intro hε C S hS
    by_contra hj
    have hj' : j ∈ (S : Finset (Fin k))ᶜ := Finset.mem_compl.mpr hj
    -- restrict both twins to node `j` only
    have ag : ∀ p : Fin k → Y, AgreeOn D (fill D {j} p) S := fun p => agree_fill p fun i hi h => by
      rw [Finset.mem_singleton] at h; exact hj (h ▸ hi)
    have cH := hR.fill_hi D hD {j}
    have cL := hR.fill_lo D hD {j}
    obtain ⟨dH, eH⟩ := C.agree _ _ S hD cH (ag hi) hS
    obtain ⟨dL, eL⟩ := C.agree _ _ S hD cL (ag lo) hS
    have sH := C.sound _ S cH dH
    have sL := C.sound _ S cL dL
    have hT : ∀ p : Fin k → Y, total w (fill D {j} p) =
        poleMass n w p j + ∑ i ∈ univ.erase j, nodeMass w D i := fun p => by
      rw [total_erase _ j, nodeMass_fill, if_pos (Finset.mem_singleton_self j)]
      congr 1
      exact Finset.sum_congr rfl fun i hi => by
        rw [nodeMass_fill, if_neg (by rw [Finset.mem_singleton]; exact Finset.ne_of_mem_erase hi)]
    rw [eH, hT] at sH
    rw [eL, hT] at sL
    have := rel_interval sH sL
    linarith

/-! ### The two-level instance -/

/-- Nodes in `H` sit entirely at `hi`, the others at `lo`. -/
def signInst (hi lo : Fin k → Y) (H : Finset (Fin k)) : HInst Y n :=
  fun j _ => if j ∈ H then hi j else lo j

theorem signInst_cons (hR : NodeRange w Cons hi lo) {D0 : HInst Y n} (hD0 : Cons D0)
    (H : Finset (Fin k)) : Cons (signInst (n := n) hi lo H) := by
  have : signInst (n := n) hi lo H = fill (fill D0 univ lo) H hi := by
    funext j t
    by_cases hj : j ∈ H <;> simp [fill, signInst, hj]
  rw [this]
  exact hR.fill_hi _ (hR.fill_lo D0 hD0 univ) H

theorem nodeMass_signInst (hi lo : Fin k → Y) (H : Finset (Fin k)) (j : Fin k) :
    nodeMass w (signInst (n := n) hi lo H) j =
      if j ∈ H then poleMass n w hi j else poleMass n w lo j := by
  by_cases hj : j ∈ H <;> simp [nodeMass, signInst, hj, poleMass]

/-- Node masses of the two-level instance with node `j0` high. -/
noncomputable def baseMass (n : Fin k → ℕ) (w : Y → ℝ) (hi lo : Fin k → Y) (j0 i : Fin k) : ℝ :=
  if i = j0 then poleMass n w hi i else poleMass n w lo i

theorem nodeMass_base (hi lo : Fin k → Y) (j0 i : Fin k) :
    nodeMass w (signInst (n := n) hi lo {j0}) i = baseMass n w hi lo j0 i := by
  rw [nodeMass_signInst, baseMass]; simp only [Finset.mem_singleton]

/-- Expanding `j0` alone leaves fraction `∑_{i ≠ j0} F i / (N j0 + ∑_{i ≠ j0} F i)`. -/
theorem base_oracle (j0 : Fin k) :
    unexpandedFrac w (signInst (n := n) hi lo {j0}) {j0} =
      (∑ i ∈ univ.erase j0, poleMass n w lo i) /
        (poleMass n w hi j0 + ∑ i ∈ univ.erase j0, poleMass n w lo i) := by
  have hs : ∀ i ∈ univ.erase j0, nodeMass w (signInst (n := n) hi lo {j0}) i =
      poleMass n w lo i := fun i hi' => by
    rw [nodeMass_signInst, if_neg (by rw [Finset.mem_singleton]; exact Finset.ne_of_mem_erase hi')]
  unfold unexpandedFrac
  rw [Finset.compl_singleton, total_erase _ j0, Finset.sum_congr rfl hs, nodeMass_signInst,
    if_pos (Finset.mem_singleton_self j0)]

/-- **Two-level instance, fraction form (exact).**  Every sound fraction certificate
expands all nodes on the instance with node `j0` at `hi` and the others at `lo` iff, for
every `j`, `ε < N j / (N j + ∑_{i ≠ j} baseMass i)`, where `baseMass j0 = N j0` and
`baseMass i = F i` otherwise. -/
theorem base_must_expand_all_iff (hR : NodeRange w Cons hi lo) {D0 : HInst Y n}
    (hD0 : Cons D0) {ε : ℝ} (j0 : Fin k) :
    (∀ C : FracCertificate w Cons ε, ∀ S, C.declare (signInst hi lo {j0}) S → S = univ) ↔
      ∀ j, ε < poleMass n w hi j /
        (poleMass n w hi j + ∑ i ∈ univ.erase j, baseMass n w hi lo j0 i) := by
  have hc := signInst_cons hR hD0 (n := n) {j0}
  have hsum : ∀ j, ∑ i ∈ univ.erase j, nodeMass w (signInst (n := n) hi lo {j0}) i =
      ∑ i ∈ univ.erase j, baseMass n w hi lo j0 i := fun j =>
    Finset.sum_congr rfl fun i _ => nodeMass_base hi lo j0 i
  constructor
  · intro h j
    rw [← hsum]
    exact (must_expand_iff hR hc j).mp fun C S hS => (h C S hS) ▸ mem_univ j
  · intro h C S hS
    exact must_expand_all hR hc (fun j => by rw [hsum]; exact h j) C hS

/-- **Two-level instance, relative form (exact).** -/
theorem base_must_expand_all_rel_iff (hR : NodeRange w Cons hi lo) {D0 : HInst Y n}
    (hD0 : Cons D0) {ε : ℝ} (j0 : Fin k) :
    (∀ C : RelCertificate w Cons ε, ∀ S, C.declare (signInst hi lo {j0}) S → S = univ) ↔
      ∀ j, ε * (2 * ∑ i ∈ univ.erase j, baseMass n w hi lo j0 i + poleMass n w hi j +
        poleMass n w lo j) < poleMass n w hi j - poleMass n w lo j := by
  have hc := signInst_cons hR hD0 (n := n) {j0}
  have hsum : ∀ j, ∑ i ∈ univ.erase j, nodeMass w (signInst (n := n) hi lo {j0}) i =
      ∑ i ∈ univ.erase j, baseMass n w hi lo j0 i := fun j =>
    Finset.sum_congr rfl fun i _ => nodeMass_base hi lo j0 i
  constructor
  · intro h j
    rw [← hsum]
    exact (must_expand_rel_iff hR hc j).mp fun C S hS => (h C S hS) ▸ mem_univ j
  · intro h C S hS
    exact Finset.eq_univ_iff_forall.mpr fun j =>
      (must_expand_rel_iff hR hc j).mpr (by rw [hsum]; exact h j) C S hS

/-! ### Equal nodes: the windows of `TauGap.KernelSums` are sharp -/

private theorem base_sum_ne {N0 F0 : ℝ} (hN : ∀ i, poleMass n w hi i = N0)
    (hF : ∀ i, poleMass n w lo i = F0) {j0 j : Fin k} (hj : j ≠ j0) :
    ∑ i ∈ univ.erase j, baseMass n w hi lo j0 i = N0 + ((k : ℝ) - 2) * F0 := by
  have hk1 : 1 ≤ k := Nat.one_le_iff_ne_zero.mpr fun h => (Fin.elim0 (h ▸ j))
  have e : ∀ i, baseMass n w hi lo j0 i = F0 + (if i = j0 then N0 - F0 else 0) := fun i => by
    unfold baseMass; split_ifs <;> simp [hN, hF]
  rw [Finset.sum_congr rfl fun i _ => e i, Finset.sum_add_distrib, Finset.sum_const,
    Finset.sum_ite_eq', if_pos (Finset.mem_erase.mpr ⟨hj.symm, mem_univ _⟩),
    Finset.card_erase_of_mem (mem_univ _), Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_sub hk1]
  push_cast; ring

private theorem base_sum_eq {F0 : ℝ} (hF : ∀ i, poleMass n w lo i = F0) (j0 : Fin k) :
    ∑ i ∈ univ.erase j0, baseMass n w hi lo j0 i = ((k : ℝ) - 1) * F0 := by
  have hk1 : 1 ≤ k := Nat.one_le_iff_ne_zero.mpr fun h => (Fin.elim0 (h ▸ j0))
  rw [Finset.sum_congr rfl fun i hi' => by
    rw [baseMass, if_neg (Finset.ne_of_mem_erase hi'), hF]]
  rw [Finset.sum_const, Finset.card_erase_of_mem (mem_univ _), Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, Nat.cast_sub hk1]
  push_cast; ring

/-- **Sharp fraction window for equal nodes.**  If every node has `N i = N0 > 0` and
`F i = N0 x` with `0 < x ≤ 1`, and `k ≥ 2`, then every sound fraction certificate
expands all nodes on the two-level instance iff `ε < 1 / (2 + (k-2) x)`. -/
theorem homog_base_must_expand_all_iff (hR : NodeRange w Cons hi lo) {D0 : HInst Y n}
    (hD0 : Cons D0) {N0 x ε : ℝ} (hN0 : 0 < N0) (hx : 0 < x) (hx1 : x ≤ 1)
    (hN : ∀ i, poleMass n w hi i = N0) (hF : ∀ i, poleMass n w lo i = N0 * x)
    (hk : 2 ≤ k) (j0 : Fin k) :
    (∀ C : FracCertificate w Cons ε, ∀ S, C.declare (signInst hi lo {j0}) S → S = univ) ↔
      ε < KernelSums.fracThreshold k x := by
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have d1 : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  have d2 : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  have c1 : ∀ j, j ≠ j0 → poleMass n w hi j /
      (poleMass n w hi j + ∑ i ∈ univ.erase j, baseMass n w hi lo j0 i) =
        KernelSums.fracThreshold k x := fun j hj => by
    rw [base_sum_ne hN hF hj, hN, KernelSums.fracThreshold]
    rw [div_eq_div_iff (by nlinarith) d1.ne']; ring
  have c0 : poleMass n w hi j0 /
      (poleMass n w hi j0 + ∑ i ∈ univ.erase j0, baseMass n w hi lo j0 i) =
        1 / (1 + ((k : ℝ) - 1) * x) := by
    rw [base_sum_eq hF, hN]
    rw [div_eq_div_iff (by nlinarith) d2.ne']; ring
  have hle : KernelSums.fracThreshold k x ≤ 1 / (1 + ((k : ℝ) - 1) * x) := by
    unfold KernelSums.fracThreshold
    exact one_div_le_one_div_of_le d2 (by nlinarith)
  rw [base_must_expand_all_iff hR hD0 j0]
  obtain ⟨j1, hj1⟩ := Fintype.exists_ne_of_one_lt_card (by simpa using hk) j0
  constructor
  · intro h; have := h j1; rwa [c1 j1 hj1] at this
  · intro h j
    by_cases hj : j = j0
    · subst hj; rw [c0]; exact lt_of_lt_of_le h hle
    · rw [c1 j hj]; exact h

/-- **Sharp relative-error window for equal nodes.**  Same hypotheses: every sound
relative-error estimator expands all nodes on the two-level instance iff
`ε < (1 - x) / (3 + (2k-3) x)`. -/
theorem homog_base_must_expand_all_rel_iff (hR : NodeRange w Cons hi lo) {D0 : HInst Y n}
    (hD0 : Cons D0) {N0 x ε : ℝ} (hN0 : 0 < N0) (hx : 0 < x) (hx1 : x ≤ 1)
    (hN : ∀ i, poleMass n w hi i = N0) (hF : ∀ i, poleMass n w lo i = N0 * x)
    (hk : 2 ≤ k) (j0 : Fin k) :
    (∀ C : RelCertificate w Cons ε, ∀ S, C.declare (signInst hi lo {j0}) S → S = univ) ↔
      ε < KernelSums.relThreshold k x := by
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have d1 : 0 < 3 + (2 * (k : ℝ) - 3) * x := by nlinarith
  have c1 : ∀ j, j ≠ j0 → (ε * (2 * ∑ i ∈ univ.erase j, baseMass n w hi lo j0 i +
      poleMass n w hi j + poleMass n w lo j) < poleMass n w hi j - poleMass n w lo j ↔
        ε < KernelSums.relThreshold k x) := fun j hj => by
    rw [base_sum_ne hN hF hj, hN, hF, KernelSums.relThreshold, lt_div_iff₀ d1]
    constructor
    · intro h; nlinarith
    · intro h; nlinarith
  rw [base_must_expand_all_rel_iff hR hD0 j0]
  obtain ⟨j1, hj1⟩ := Fintype.exists_ne_of_one_lt_card (by simpa using hk) j0
  constructor
  · intro h; exact (c1 j1 hj1).mp (h j1)
  · intro h j
    by_cases hj : j = j0
    · subst hj
      rw [base_sum_eq hF, hN, hF]
      have h' := (c1 j1 hj1).mpr h
      rw [base_sum_ne hN hF hj1, hN, hF] at h'
      have hNx : 0 < N0 * x := mul_pos hN0 hx
      have hk1x : 0 ≤ ((k : ℝ) - 1) * (N0 * x) := mul_nonneg (by linarith) hNx.le
      rcases le_or_gt 0 ε with he | he
      · have := mul_nonneg he (mul_nonneg hN0.le (sub_nonneg.mpr hx1))
        nlinarith
      · have hp : 0 < 2 * (((k : ℝ) - 1) * (N0 * x)) + N0 + N0 * x := by linarith
        have := mul_neg_of_neg_of_pos he hp
        nlinarith
    · exact (c1 j hj).mpr h

end Abstract

/-! ## Dual tree: one certificate for a set of queries -/

section Dual

variable {X : Type*}

/-- A sound dual-tree fraction certificate: one declaration for every query in `Q`. -/
structure DualFracCertificate (w : X → Y → ℝ) (Q : Set X) (Cons : HInst Y n → Prop)
    (ε : ℝ) where
  declare : HInst Y n → Finset (Fin k) → Prop
  agree : ∀ D D' S, Cons D → Cons D' → AgreeOn D D' S → declare D S → declare D' S
  sound : ∀ q ∈ Q, ∀ D S, Cons D → declare D S → unexpandedFrac (w q) D S ≤ ε

/-- A sound dual-tree relative-error estimator (estimates may depend on the query). -/
structure DualRelCertificate (w : X → Y → ℝ) (Q : Set X) (Cons : HInst Y n → Prop)
    (ε : ℝ) where
  declare : HInst Y n → Finset (Fin k) → Prop
  est : X → HInst Y n → Finset (Fin k) → ℝ
  agree : ∀ D D' S, Cons D → Cons D' → AgreeOn D D' S → declare D S →
    declare D' S ∧ ∀ q, est q D' S = est q D S
  sound : ∀ q ∈ Q, ∀ D S, Cons D → declare D S →
    |est q D S - total (w q) D| ≤ ε * total (w q) D

variable {w : X → Y → ℝ} {Q : Set X} {Cons : HInst Y n → Prop} {ε : ℝ}

/-- A dual certificate is a single-query certificate for each query of the node. -/
def DualFracCertificate.toSingle (C : DualFracCertificate w Q Cons ε) {q : X} (hq : q ∈ Q) :
    FracCertificate (w q) Cons ε :=
  ⟨C.declare, C.agree, fun D S hD h => C.sound q hq D S hD h⟩

/-- A dual relative-error estimator is a single-query one for each query of the node. -/
def DualRelCertificate.toSingle (C : DualRelCertificate w Q Cons ε) {q : X} (hq : q ∈ Q) :
    RelCertificate (w q) Cons ε where
  declare := C.declare
  est := C.est q
  agree D D' S hD hD' hag h := by
    obtain ⟨h1, h2⟩ := C.agree D D' S hD hD' hag h
    exact ⟨h1, h2 q⟩
  sound D S hD h := C.sound q hq D S hD h

/-- **Monotonicity (fraction).**  If at some query of the node every sound single-query
certificate must expand node `j` on `D`, so must every sound dual certificate. -/
theorem dual_must_expand_of_single {q : X} (hq : q ∈ Q) {D : HInst Y n} {j : Fin k}
    (h : ∀ C : FracCertificate (w q) Cons ε, ∀ S, C.declare D S → j ∈ S)
    (C : DualFracCertificate w Q Cons ε) {S : Finset (Fin k)} (hS : C.declare D S) : j ∈ S :=
  h (C.toSingle hq) S hS

/-- **Monotonicity (relative error).** -/
theorem dual_must_expand_rel_of_single {q : X} (hq : q ∈ Q) {D : HInst Y n} {j : Fin k}
    (h : ∀ C : RelCertificate (w q) Cons ε, ∀ S, C.declare D S → j ∈ S)
    (C : DualRelCertificate w Q Cons ε) {S : Finset (Fin k)} (hS : C.declare D S) : j ∈ S :=
  h (C.toSingle hq) S hS

/-- **Exact dual characterisation.**  If each query `q ∈ Q` has a `NodeRange` with high
points `hi q`, a sound dual certificate can declare at `(D, S)` iff
`supFrac_q (D, S) ≤ ε` for every `q ∈ Q`. -/
theorem dual_frac_exact {hi lo : X → Fin k → Y}
    (hR : ∀ q ∈ Q, NodeRange (w q) Cons (hi q) (lo q)) {D : HInst Y n} (hD : Cons D)
    (S : Finset (Fin k)) :
    (∃ C : DualFracCertificate w Q Cons ε, C.declare D S) ↔
      ∀ q ∈ Q, supFrac (w q) (hi q) D S ≤ ε := by
  constructor
  · rintro ⟨C, hC⟩ q hq
    exact frac_cert_needs (hR q hq) (C.toSingle hq) hD hC
  · intro h
    refine ⟨⟨fun D S => ∀ q ∈ Q, supFrac (w q) (hi q) D S ≤ ε, ?_, ?_⟩, h⟩
    · intro D D' S _ _ hag h q hq
      rw [← supFrac_congr hag]; exact h q hq
    · intro q hq D S hD h
      exact (unexpandedFrac_le_supFrac (hR q hq) hD fun _ _ => rfl).trans (h q hq)

end Dual

/-! ## Gaussian kernel instances -/

abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)

variable {d : ℕ}

open KernelSums (gauss)

/-- Ball summaries with exact (attained) radius: centre `μ j`, radius `ρ j`. -/
def BallCons (μ : Fin k → Vec d) (ρ : Fin k → ℝ) (D : HInst (Vec d) n) : Prop :=
  (∀ j t, ‖D j t - μ j‖ ≤ ρ j) ∧ ∀ j, ∃ t, ‖D j t - μ j‖ = ρ j

/-- Containment-only ball summaries: radius `ρ j` is an upper bound. -/
def BallContain (μ : Fin k → Vec d) (ρ : Fin k → ℝ) (D : HInst (Vec d) n) : Prop :=
  ∀ j t, ‖D j t - μ j‖ ≤ ρ j

/-- Point of ball `j` nearest to `xq` (when `xq` is outside): `μ j + ρ j (xq - μ j)/δ j`. -/
noncomputable def nearPt (xq : Vec d) (μ : Fin k → Vec d) (ρ : Fin k → ℝ) (j : Fin k) : Vec d :=
  μ j + (ρ j / ‖xq - μ j‖) • (xq - μ j)

/-- Point of ball `j` farthest from `xq`: `μ j - ρ j (xq - μ j)/δ j`. -/
noncomputable def farPt (xq : Vec d) (μ : Fin k → Vec d) (ρ : Fin k → ℝ) (j : Fin k) : Vec d :=
  μ j - (ρ j / ‖xq - μ j‖) • (xq - μ j)

private theorem pole_norms' {xq μ : Vec d} {δ ρ : ℝ} (hδ0 : 0 < δ) (hδ : ‖xq - μ‖ = δ)
    (hρ : 0 ≤ ρ) :
    ‖xq - (μ + (ρ / ‖xq - μ‖) • (xq - μ))‖ ^ 2 = (δ - ρ) ^ 2 ∧
    ‖xq - (μ - (ρ / ‖xq - μ‖) • (xq - μ))‖ ^ 2 = (δ + ρ) ^ 2 ∧
    ‖(μ + (ρ / ‖xq - μ‖) • (xq - μ)) - μ‖ = ρ ∧
    ‖(μ - (ρ / ‖xq - μ‖) • (xq - μ)) - μ‖ = ρ := by
  rw [hδ]
  have e1 : xq - (μ + (ρ / δ) • (xq - μ)) = (1 - ρ / δ) • (xq - μ) := by
    rw [sub_smul, one_smul]; abel
  have e2 : xq - (μ - (ρ / δ) • (xq - μ)) = (1 + ρ / δ) • (xq - μ) := by
    rw [add_smul, one_smul]; abel
  have hc : |ρ / δ| = ρ / δ := abs_of_nonneg (div_nonneg hρ hδ0.le)
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [e1, norm_smul, Real.norm_eq_abs, hδ, mul_pow, sq_abs, ← mul_pow]
    congr 1; field_simp
  · rw [e2, norm_smul, Real.norm_eq_abs, hδ, mul_pow, sq_abs, ← mul_pow]
    congr 1; field_simp
  · rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, hc, hδ]; field_simp
  · rw [sub_sub_cancel_left, norm_neg, norm_smul, Real.norm_eq_abs, hc, hδ]; field_simp

theorem gauss_nearPt {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ) {j : Fin k}
    (hδ : 0 < ‖xq - μ j‖) (hρ : 0 ≤ ρ j) :
    gauss h xq (nearPt xq μ ρ j) = Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) := by
  unfold gauss nearPt; rw [(pole_norms' hδ rfl hρ).1]

theorem gauss_farPt {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ) {j : Fin k}
    (hδ : 0 < ‖xq - μ j‖) (hρ : 0 ≤ ρ j) :
    gauss h xq (farPt xq μ ρ j) = Real.exp (-((‖xq - μ j‖ + ρ j) ^ 2) / h ^ 2) := by
  unfold gauss farPt; rw [(pole_norms' hδ rfl hρ).2.1]

theorem norm_nearPt {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} {j : Fin k}
    (hδ : 0 < ‖xq - μ j‖) (hρ : 0 ≤ ρ j) : ‖nearPt xq μ ρ j - μ j‖ = ρ j :=
  (pole_norms' hδ rfl hρ).2.2.1

theorem norm_farPt {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} {j : Fin k}
    (hδ : 0 < ‖xq - μ j‖) (hρ : 0 ≤ ρ j) : ‖farPt xq μ ρ j - μ j‖ = ρ j :=
  (pole_norms' hδ rfl hρ).2.2.2

/-- Overwriting nodes with points on their sphere keeps exact-radius summaries. -/
theorem ballCons_fill {μ : Fin k → Vec d} {ρ : Fin k → ℝ} {D : HInst (Vec d) n}
    (hD : BallCons μ ρ D) {U : Finset (Fin k)} {P : Fin k → Vec d}
    (hP : ∀ j ∈ U, ‖P j - μ j‖ = ρ j) : BallCons μ ρ (fill D U P) := by
  refine ⟨fun j t => ?_, fun j => ?_⟩
  · by_cases hj : j ∈ U
    · simp only [fill, hj, if_true]; exact (hP j hj).le
    · simp only [fill, hj, if_false]; exact hD.1 j t
  · obtain ⟨t, ht⟩ := hD.2 j
    refine ⟨t, ?_⟩
    by_cases hj : j ∈ U
    · simp only [fill, hj, if_true]; exact hP j hj
    · simp only [fill, hj, if_false]; exact ht

/-- Kernel lower bound on a ball, valid for any query position. -/
theorem gauss_far_le {xq c y : Vec d} {ρ : ℝ} (h : ℝ) (hy : ‖y - c‖ ≤ ρ) :
    Real.exp (-((‖xq - c‖ + ρ) ^ 2) / h ^ 2) ≤ gauss h xq y := by
  have hup : ‖xq - y‖ ≤ ‖xq - c‖ + ρ := by
    have := norm_sub_le_norm_sub_add_norm_sub xq c y
    rw [norm_sub_rev c y] at this
    linarith
  unfold gauss
  apply Real.exp_le_exp.mpr
  apply div_le_div_of_nonneg_right _ (sq_nonneg h)
  have := norm_nonneg (xq - y)
  nlinarith

/-- **KDE heterogeneous node range.**  Query outside every ball (`ρ j ≤ δ j`, `δ j > 0`),
exact-radius summaries. -/
theorem gauss_nodeRange {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ)
    (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j) (hout : ∀ j, ρ j ≤ ‖xq - μ j‖) :
    NodeRange (n := n) (gauss h xq) (BallCons μ ρ) (nearPt xq μ ρ) (farPt xq μ ρ) where
  lo_nonneg j := (Real.exp_pos _).le
  lo_le D hD j t := by
    rw [gauss_farPt h (hδ j) (hρ j)]; exact gauss_far_le h (hD.1 j t)
  le_hi D hD j t := by
    rw [gauss_nearPt h (hδ j) (hρ j)]
    exact (KernelSums.gauss_ball_bounds h rfl (hout j) (hD.1 j t)).2
  fill_hi D hD U := ballCons_fill hD fun j _ => norm_nearPt (hδ j) (hρ j)
  fill_lo D hD U := ballCons_fill hD fun j _ => norm_farPt (hδ j) (hρ j)

theorem kde_poleMass_near {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ) {j : Fin k}
    (hδ : 0 < ‖xq - μ j‖) (hρ : 0 ≤ ρ j) :
    poleMass n (gauss h xq) (nearPt xq μ ρ) j =
      (n j : ℝ) * Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) := by
  rw [poleMass, gauss_nearPt h hδ hρ]

theorem kde_poleMass_far {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ) {j : Fin k}
    (hδ : 0 < ‖xq - μ j‖) (hρ : 0 ≤ ρ j) :
    poleMass n (gauss h xq) (farPt xq μ ρ) j =
      (n j : ℝ) * Real.exp (-((‖xq - μ j‖ + ρ j) ^ 2) / h ^ 2) := by
  rw [poleMass, gauss_farPt h hδ hρ]

/-- **KDE heterogeneous exact certificate condition.**  Ball nodes with their own centre
`μ j`, exact radius `ρ j` and count `n j`, query outside every ball.  For a consistent
instance `D`, some sound fraction certificate declares after expanding `S` iff
`∑_{U} N j / (∑_{S} M j + ∑_{U} N j) ≤ ε`, `N j = n j exp(-(δ j - ρ j)²/h²)`. -/
theorem kde_het_frac_exact {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} {h ε : ℝ}
    (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j) (hout : ∀ j, ρ j ≤ ‖xq - μ j‖)
    {D : HInst (Vec d) n} (hD : BallCons μ ρ D) (S : Finset (Fin k)) :
    (∃ C : FracCertificate (gauss h xq) (BallCons μ ρ) ε, C.declare D S) ↔
      (∑ j ∈ Sᶜ, (n j : ℝ) * Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2)) /
        (expMass (gauss h xq) D S +
          ∑ j ∈ Sᶜ, (n j : ℝ) * Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2)) ≤ ε := by
  have e : ∀ j, poleMass n (gauss h xq) (nearPt xq μ ρ) j =
      (n j : ℝ) * Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) := fun j =>
    kde_poleMass_near h (hδ j) (hρ j)
  rw [exists_frac_cert_iff (gauss_nodeRange h hδ hρ hout) hD S, supFrac, poleTotal]
  simp only [e]

/-- **KDE heterogeneous per-node criterion.**  Every sound fraction certificate expands
node `j` on `D` iff `ε < N j / (N j + ∑_{i ≠ j} M i)`. -/
theorem kde_het_must_expand_iff {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} {h ε : ℝ}
    (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j) (hout : ∀ j, ρ j ≤ ‖xq - μ j‖)
    {D : HInst (Vec d) n} (hD : BallCons μ ρ D) (j : Fin k) :
    (∀ C : FracCertificate (gauss h xq) (BallCons μ ρ) ε, ∀ S, C.declare D S → j ∈ S) ↔
      ε < (n j : ℝ) * Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) /
        ((n j : ℝ) * Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) +
          ∑ i ∈ univ.erase j, nodeMass (gauss h xq) D i) := by
  rw [must_expand_iff (gauss_nodeRange h hδ hρ hout) hD j, kde_poleMass_near h (hδ j) (hρ j)]

/-- **KDE heterogeneous per-node criterion, relative error.**  Every sound relative-error
estimator expands node `j` on `D` iff `ε (2 ∑_{i≠j} M i + N j + F j) < N j - F j`. -/
theorem kde_het_must_expand_rel_iff {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ}
    {h ε : ℝ} (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j)
    (hout : ∀ j, ρ j ≤ ‖xq - μ j‖) {D : HInst (Vec d) n} (hD : BallCons μ ρ D) (j : Fin k) :
    (∀ C : RelCertificate (gauss h xq) (BallCons μ ρ) ε, ∀ S, C.declare D S → j ∈ S) ↔
      ε * (2 * ∑ i ∈ univ.erase j, nodeMass (gauss h xq) D i +
          (n j : ℝ) * Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) +
          (n j : ℝ) * Real.exp (-((‖xq - μ j‖ + ρ j) ^ 2) / h ^ 2)) <
        (n j : ℝ) * Real.exp (-((‖xq - μ j‖ - ρ j) ^ 2) / h ^ 2) -
          (n j : ℝ) * Real.exp (-((‖xq - μ j‖ + ρ j) ^ 2) / h ^ 2) := by
  rw [must_expand_rel_iff (gauss_nodeRange h hδ hρ hout) hD j,
    kde_poleMass_near h (hδ j) (hρ j), kde_poleMass_far h (hδ j) (hρ j)]

/-! ### Dual-tree pole bounds for the Gaussian kernel -/

/-- **Dual-tree kernel range.**  Query ball `(cq, r)`, reference ball `(μ, ρ)`,
`δ = ‖cq - μ‖ ≥ ρ + r`: for `‖q - cq‖ ≤ r` and `‖y - μ‖ ≤ ρ`,
`exp(-(δ+(ρ+r))²/h²) ≤ gauss h q y ≤ exp(-(δ-(ρ+r))²/h²)`. -/
theorem gauss_dual_bounds {cq μ q y : Vec d} {r ρ : ℝ} (h : ℝ) (hsep : ρ + r ≤ ‖cq - μ‖)
    (hq : ‖q - cq‖ ≤ r) (hy : ‖y - μ‖ ≤ ρ) :
    Real.exp (-((‖cq - μ‖ + (ρ + r)) ^ 2) / h ^ 2) ≤ gauss h q y ∧
      gauss h q y ≤ Real.exp (-((‖cq - μ‖ - (ρ + r)) ^ 2) / h ^ 2) := by
  have e : q - y = (cq - μ) + (q - cq) - (y - μ) := by abel
  have hup : ‖q - y‖ ≤ ‖cq - μ‖ + (ρ + r) := by
    rw [e]
    have := norm_sub_le ((cq - μ) + (q - cq)) (y - μ)
    have := norm_add_le (cq - μ) (q - cq)
    linarith
  have hlow : ‖cq - μ‖ - (ρ + r) ≤ ‖q - y‖ := by
    have e2 : cq - μ = (q - y) - (q - cq) + (y - μ) := by abel
    have h1 := norm_add_le ((q - y) - (q - cq)) (y - μ)
    have h2 := norm_sub_le (q - y) (q - cq)
    rw [← e2] at h1
    linarith
  have hr0 : 0 ≤ ‖q - y‖ := norm_nonneg _
  unfold gauss
  constructor
  · apply Real.exp_le_exp.mpr
    apply div_le_div_of_nonneg_right _ (sq_nonneg h)
    nlinarith
  · apply Real.exp_le_exp.mpr
    apply div_le_div_of_nonneg_right _ (sq_nonneg h)
    nlinarith

/-- Query-side near point of the query ball towards `μ`: `cq - r (cq - μ)/δ`. -/
noncomputable def qNear (cq μ : Vec d) (r : ℝ) : Vec d := cq - (r / ‖cq - μ‖) • (cq - μ)

/-- Query-side far point of the query ball away from `μ`: `cq + r (cq - μ)/δ`. -/
noncomputable def qFar (cq μ : Vec d) (r : ℝ) : Vec d := cq + (r / ‖cq - μ‖) • (cq - μ)

private theorem qNear_facts {cq μ : Vec d} {r : ℝ} (hδ : 0 < ‖cq - μ‖) (hr : 0 ≤ r)
    (hrδ : r ≤ ‖cq - μ‖) :
    ‖qNear cq μ r - cq‖ = r ∧ ‖qNear cq μ r - μ‖ = ‖cq - μ‖ - r ∧
      ‖qFar cq μ r - cq‖ = r ∧ ‖qFar cq μ r - μ‖ = ‖cq - μ‖ + r := by
  set δ := ‖cq - μ‖ with hδdef
  have hc : |r / δ| = r / δ := abs_of_nonneg (div_nonneg hr hδ.le)
  have e1 : qNear cq μ r - μ = (1 - r / δ) • (cq - μ) := by
    unfold qNear; rw [← hδdef, sub_smul, one_smul]; abel
  have e2 : qFar cq μ r - μ = (1 + r / δ) • (cq - μ) := by
    unfold qFar; rw [← hδdef, add_smul, one_smul]; abel
  have h1 : 0 ≤ 1 - r / δ := by rw [sub_nonneg, div_le_one hδ]; exact hrδ
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold qNear; rw [← hδdef, sub_sub_cancel_left, norm_neg, norm_smul, Real.norm_eq_abs, hc,
      ← hδdef]
    field_simp
  · rw [e1, norm_smul, Real.norm_eq_abs, abs_of_nonneg h1, ← hδdef]; field_simp
  · unfold qFar; rw [← hδdef, add_sub_cancel_left, norm_smul, Real.norm_eq_abs, hc, ← hδdef]
    field_simp
  · rw [e2, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity), ← hδdef]; field_simp

/-- **Dual-tree bounds are attained.**  With `δ = ‖cq - μ‖ > 0`, `0 ≤ r`, `0 ≤ ρ`,
`ρ + r ≤ δ`: the query-ball point `qNear` and the reference pole towards it are at
distance `δ - (ρ + r)`; `qFar` and the opposite pole are at distance `δ + (ρ + r)`. -/
theorem gauss_dual_attained {cq μ : Vec d} {r ρ : ℝ} (h : ℝ) (hδ : 0 < ‖cq - μ‖)
    (hr : 0 ≤ r) (hρ : 0 ≤ ρ) (hsep : ρ + r ≤ ‖cq - μ‖) :
    ‖qNear cq μ r - cq‖ = r ∧ ‖(μ + (ρ / ‖cq - μ‖) • (cq - μ)) - μ‖ = ρ ∧
      gauss h (qNear cq μ r) (μ + (ρ / ‖cq - μ‖) • (cq - μ)) =
        Real.exp (-((‖cq - μ‖ - (ρ + r)) ^ 2) / h ^ 2) ∧
    ‖qFar cq μ r - cq‖ = r ∧ ‖(μ - (ρ / ‖cq - μ‖) • (cq - μ)) - μ‖ = ρ ∧
      gauss h (qFar cq μ r) (μ - (ρ / ‖cq - μ‖) • (cq - μ)) =
        Real.exp (-((‖cq - μ‖ + (ρ + r)) ^ 2) / h ^ 2) := by
  set δ := ‖cq - μ‖ with hδdef
  have hc : |ρ / δ| = ρ / δ := abs_of_nonneg (div_nonneg hρ hδ.le)
  have hrδ : r ≤ δ := by linarith
  obtain ⟨n1, -, n3, -⟩ := qNear_facts hδ hr hrδ
  have e1 : qNear cq μ r - (μ + (ρ / δ) • (cq - μ)) = (1 - (ρ + r) / δ) • (cq - μ) := by
    unfold qNear; rw [← hδdef, sub_smul, one_smul, add_div, add_smul]; abel
  have e2 : qFar cq μ r - (μ - (ρ / δ) • (cq - μ)) = (1 + (ρ + r) / δ) • (cq - μ) := by
    unfold qFar; rw [← hδdef, add_smul, one_smul, add_div, add_smul]; abel
  have h1 : 0 ≤ 1 - (ρ + r) / δ := by rw [sub_nonneg, div_le_one hδ]; exact hsep
  refine ⟨n1, ?_, ?_, n3, ?_, ?_⟩
  · rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, hc, ← hδdef]; field_simp
  · unfold gauss
    rw [e1, norm_smul, Real.norm_eq_abs, abs_of_nonneg h1, ← hδdef]
    congr 3; field_simp
  · rw [sub_sub_cancel_left, norm_neg, norm_smul, Real.norm_eq_abs, hc, ← hδdef]; field_simp
  · unfold gauss
    rw [e2, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity), ← hδdef]
    congr 3; field_simp

/-- Dual near mass of reference node `i` for the query ball `(cq, r)`:
`n i exp(-(δ i - ρ i - r)²/h²)`. -/
noncomputable def dualNear (n : Fin k → ℕ) (h : ℝ) (cq : Vec d) (μ : Fin k → Vec d)
    (ρ : Fin k → ℝ) (r : ℝ) (i : Fin k) : ℝ :=
  (n i : ℝ) * Real.exp (-((‖cq - μ i‖ - (ρ i + r)) ^ 2) / h ^ 2)

/-- **Dual-tree per-node necessity (KDE).**  Query ball `(cq, r)`; reference balls with
exact radius `ρ i ≥ 0`, count `n i`, separated (`ρ i + r ≤ ‖cq - μ i‖`), and
`r < ‖cq - μ j‖`.  If `ε < Nd j / (Nd j + ∑_{i ≠ j} Nd i)` with `Nd = dualNear`, every
sound dual-tree fraction certificate (sound for all queries of the ball) expands node `j`
on every consistent instance.  The witness query is `qNear cq (μ j) r`. -/
theorem kde_dual_must_expand {cq : Vec d} {r h ε : ℝ} {μ : Fin k → Vec d} {ρ : Fin k → ℝ}
    (hr : 0 ≤ r) (hρ : ∀ i, 0 ≤ ρ i) (hsep : ∀ i, ρ i + r ≤ ‖cq - μ i‖) {j : Fin k}
    (hj : r < ‖cq - μ j‖) {D : HInst (Vec d) n} (hD : BallCons μ ρ D)
    (hε : ε < dualNear n h cq μ ρ r j /
      (dualNear n h cq μ ρ r j + ∑ i ∈ univ.erase j, dualNear n h cq μ ρ r i))
    (C : DualFracCertificate (fun q => gauss h q) (Metric.closedBall cq r) (BallCons μ ρ) ε)
    {S : Finset (Fin k)} (hS : C.declare D S) : j ∈ S := by
  have hδj : 0 < ‖cq - μ j‖ := lt_of_le_of_lt hr hj
  obtain ⟨hq1, hq2, -, -⟩ := qNear_facts hδj hr hj.le
  set qj := qNear cq (μ j) r
  have hqmem : qj ∈ Metric.closedBall cq r := by
    rw [Metric.mem_closedBall, dist_eq_norm]; exact hq1.le
  have hδq : 0 < ‖qj - μ j‖ := by rw [hq2]; linarith
  have hfill : BallCons μ ρ (fill D {j} (nearPt qj μ ρ)) :=
    ballCons_fill hD fun i hi => by
      rw [Finset.mem_singleton] at hi; subst hi; exact norm_nearPt hδq (hρ i)
  have hnn : ∀ D' : HInst (Vec d) n, BallCons μ ρ D' → ∀ i t, 0 ≤ gauss h qj (D' i t) :=
    fun _ _ _ _ => (Real.exp_pos _).le
  have hNj : poleMass n (gauss h qj) (nearPt qj μ ρ) j = dualNear n h cq μ ρ r j := by
    rw [poleMass, gauss_nearPt h hδq (hρ j), dualNear, hq2]
    congr 4; ring
  have hMi : ∀ i, nodeMass (gauss h qj) D i ≤ dualNear n h cq μ ρ r i := fun i => by
    unfold nodeMass dualNear
    calc ∑ t, gauss h qj (D i t) ≤
          ∑ _t : Fin (n i), Real.exp (-((‖cq - μ i‖ - (ρ i + r)) ^ 2) / h ^ 2) :=
          Finset.sum_le_sum fun t _ => (gauss_dual_bounds h (hsep i) hq1.le (hD.1 i t)).2
      _ = _ := by simp
  have hN0 : 0 ≤ dualNear n h cq μ ρ r j := by unfold dualNear; positivity
  have hM0 : 0 ≤ ∑ i ∈ univ.erase j, nodeMass (gauss h qj) D i :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun t _ => hnn D hD i t
  have hle : ∑ i ∈ univ.erase j, nodeMass (gauss h qj) D i ≤
      ∑ i ∈ univ.erase j, dualNear n h cq μ ρ r i := Finset.sum_le_sum fun i _ => hMi i
  have hcrit : ε < poleMass n (gauss h qj) (nearPt qj μ ρ) j /
      (poleMass n (gauss h qj) (nearPt qj μ ρ) j +
        ∑ i ∈ univ.erase j, nodeMass (gauss h qj) D i) := by
    rw [hNj]
    refine lt_of_lt_of_le hε ?_
    rcases eq_or_lt_of_le hN0 with h0 | hpos
    · rw [← h0, zero_div, zero_div]
    · exact div_le_div_of_nonneg_left hN0 (by linarith) (by linarith)
  exact must_expand_node_core hnn hD hfill hcrit (C.toSingle hqmem) hS

/-! ### Query inside a ball -/

/-- Point of ball `j` of largest kernel weight: `xq` itself if `xq` is in the ball,
otherwise the near pole. -/
noncomputable def topPt (xq : Vec d) (μ : Fin k → Vec d) (ρ : Fin k → ℝ) (j : Fin k) : Vec d :=
  if ‖xq - μ j‖ ≤ ρ j then xq else nearPt xq μ ρ j

theorem gauss_le_one (h : ℝ) (xq y : Vec d) : gauss h xq y ≤ 1 := by
  unfold gauss
  apply Real.exp_le_one_iff.mpr
  rw [neg_div]
  exact neg_nonpos.mpr (div_nonneg (sq_nonneg _) (sq_nonneg _))

theorem gauss_self (h : ℝ) (xq : Vec d) : gauss h xq xq = 1 := by simp [gauss]

/-- **Node range with the query possibly inside balls** (containment-only summaries).
For `δ j > 0`, `ρ j ≥ 0`, each point weighs between `exp(-(δ j+ρ j)²/h²)` (far pole) and
the weight of `topPt` (`1` if `δ j ≤ ρ j`, else `exp(-(δ j-ρ j)²/h²)`). -/
theorem gauss_inside_nodeRange {xq : Vec d} {μ : Fin k → Vec d} {ρ : Fin k → ℝ} (h : ℝ)
    (hδ : ∀ j, 0 < ‖xq - μ j‖) (hρ : ∀ j, 0 ≤ ρ j) :
    NodeRange (n := n) (gauss h xq) (BallContain μ ρ) (topPt xq μ ρ) (farPt xq μ ρ) where
  lo_nonneg j := (Real.exp_pos _).le
  lo_le D hD j t := by
    rw [gauss_farPt h (hδ j) (hρ j)]; exact gauss_far_le h (hD j t)
  le_hi D hD j t := by
    unfold topPt
    split_ifs with hin
    · rw [gauss_self]; exact gauss_le_one h xq _
    · rw [gauss_nearPt h (hδ j) (hρ j)]
      exact (KernelSums.gauss_ball_bounds h rfl (le_of_not_ge hin) (hD j t)).2
  fill_hi D hD U j t := by
    by_cases hj : j ∈ U
    · simp only [fill, hj, if_true, topPt]
      split_ifs with hin
      · exact hin
      · exact (norm_nearPt (hδ j) (hρ j)).le
    · simp only [fill, hj, if_false]; exact hD j t
  fill_lo D hD U j t := by
    by_cases hj : j ∈ U
    · simp only [fill, hj, if_true]; exact (norm_farPt (hδ j) (hρ j)).le
    · simp only [fill, hj, if_false]; exact hD j t

/-- The inside-ball ratio `exp(-(δ+ρ)²/h²)`. -/
noncomputable def insideRatio (δ ρ h : ℝ) : ℝ := Real.exp (-((δ + ρ) ^ 2) / h ^ 2)

/-- The inside-ball ratio is at most the pole ratio `exp(-4δρ/h²)` of `TauGap.KernelSums`. -/
theorem insideRatio_le_kdeRatio (δ ρ h : ℝ) : insideRatio δ ρ h ≤ KernelSums.kdeRatio δ ρ h := by
  unfold insideRatio KernelSums.kdeRatio
  apply Real.exp_le_exp.mpr
  rw [neg_div, neg_div, neg_le_neg_iff]
  exact div_le_div_of_nonneg_right (by nlinarith [sq_nonneg (δ - ρ)]) (sq_nonneg h)

/-- **Query inside the balls: tight windows.**  `k ≥ 2` nodes of `m ≥ 1` points, every
centre at distance `δ` from the query with `0 < δ ≤ ρ` (the query lies in every ball),
containment-only ball summaries of radius `ρ`, `x = exp(-(δ+ρ)²/h²)`.  On the instance
with node `j0` entirely at the query point (weight `1`) and the others at their far poles:
it is consistent; expanding `j0` alone leaves fraction `(k-1)x/(1+(k-1)x)`; every sound
fraction certificate expands all nodes iff `ε < 1/(2+(k-2)x)`; every sound relative-error
estimator expands all nodes iff `ε < (1-x)/(3+(2k-3)x)`. -/
theorem kde_inside_window {xq : Vec d} {μ : Fin k → Vec d} {δ ρ h ε : ℝ} {m : ℕ}
    (hδ0 : 0 < δ) (hμ : ∀ j, ‖xq - μ j‖ = δ) (hδρ : δ ≤ ρ) (hk : 2 ≤ k) (hm : 0 < m)
    (j0 : Fin k) :
    BallContain μ (fun _ => ρ)
        (signInst (n := fun _ => m) (topPt xq μ fun _ => ρ) (farPt xq μ fun _ => ρ) {j0}) ∧
    unexpandedFrac (gauss h xq)
        (signInst (n := fun _ => m) (topPt xq μ fun _ => ρ) (farPt xq μ fun _ => ρ) {j0}) {j0} =
      KernelSums.oracleFrac k (insideRatio δ ρ h) ∧
    ((∀ C : FracCertificate (n := fun _ => m) (gauss h xq) (BallContain μ fun _ => ρ) ε,
        ∀ S, C.declare (signInst (topPt xq μ fun _ => ρ) (farPt xq μ fun _ => ρ) {j0}) S →
          S = univ) ↔ ε < KernelSums.fracThreshold k (insideRatio δ ρ h)) ∧
    ((∀ C : RelCertificate (n := fun _ => m) (gauss h xq) (BallContain μ fun _ => ρ) ε,
        ∀ S, C.declare (signInst (topPt xq μ fun _ => ρ) (farPt xq μ fun _ => ρ) {j0}) S →
          S = univ) ↔ ε < KernelSums.relThreshold k (insideRatio δ ρ h)) := by
  have hρ0 : 0 ≤ ρ := hδ0.le.trans hδρ
  have hδ : ∀ j, 0 < ‖xq - μ j‖ := fun j => by rw [hμ]; exact hδ0
  have hR := gauss_inside_nodeRange (n := fun _ => m) (ρ := fun _ => ρ) h hδ fun _ => hρ0
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hN : ∀ i, poleMass (fun _ => m) (gauss h xq) (topPt xq μ fun _ => ρ) i = (m : ℝ) := by
    intro i
    rw [poleMass, topPt, if_pos (by rw [hμ]; exact hδρ), gauss_self, mul_one]
  have hF : ∀ i, poleMass (fun _ => m) (gauss h xq) (farPt xq μ fun _ => ρ) i =
      (m : ℝ) * insideRatio δ ρ h := by
    intro i
    rw [poleMass, gauss_farPt h (hδ i) hρ0, hμ, insideRatio]
  have hx : 0 < insideRatio δ ρ h := Real.exp_pos _
  have hx1 : insideRatio δ ρ h ≤ 1 := by
    unfold insideRatio
    apply Real.exp_le_one_iff.mpr
    rw [neg_div]; exact neg_nonpos.mpr (div_nonneg (sq_nonneg _) (sq_nonneg _))
  -- a consistent instance: every node at its far pole
  have hD0 : BallContain μ (fun _ => ρ)
      (fun j (_ : Fin m) => farPt xq μ (fun _ => ρ) j) :=
    fun j _ => (norm_farPt (hδ j) hρ0).le
  have hk1 : 1 ≤ k := by omega
  refine ⟨signInst_cons hR hD0 {j0}, ?_,
    homog_base_must_expand_all_iff hR hD0 hmR hx hx1 hN hF hk j0,
    homog_base_must_expand_all_rel_iff hR hD0 hmR hx hx1 hN hF hk j0⟩
  rw [base_oracle, hN]
  simp only [hF]
  rw [Finset.sum_const, Finset.card_erase_of_mem (mem_univ _), Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, Nat.cast_sub hk1, KernelSums.oracleFrac]
  have d : 0 < 1 + ((k : ℝ) - 1) * insideRatio δ ρ h := by
    have : (1 : ℝ) ≤ k := by exact_mod_cast hk1
    nlinarith
  push_cast
  rw [div_eq_div_iff (by nlinarith) d.ne']
  ring

end TauGap.KernelSumsGeneral
