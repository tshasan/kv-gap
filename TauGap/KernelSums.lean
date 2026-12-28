import TauGap.MassPriceOfCertainty

/-!
# TauGap.KernelSums

The price of certainty for general Gibbs sums with per-node summaries, and two
instances: Gaussian kernel density estimation over ball-tree nodes, and clustered
vocabulary softmax.

## Abstract setting

An instance is an array `D : Fin k → Fin m → Y` of `k` nodes of `m` points, with a
positive weight `w : Y → ℝ`.  The Gibbs sum is `total w D = ∑_j ∑_t w (D j t)`.  The
class of instances consistent with the node summaries is an arbitrary predicate
`Cons`.  A rule that has *expanded* the nodes `S` sees the exact points of those nodes
and only the summaries of the others (`AgreeOn`).  Two kinds of sound rule are treated:

* `FracCertificate`: declares that the unexpanded mass fraction is at most `ε`
  (for softmax this is the TV between full and fetched-sparse softmax; for kernel sums it
  is the relative error of the estimator that drops the unexpanded nodes);
* `RelCertificate`: outputs any estimate `est` of the total from the view and declares
  that `|est - total| ≤ ε total` (relative-error certification, any estimator, e.g. the
  Gray–Moore midpoint estimate).

The only structural hypothesis is `TwinPoles`: two point families `hi j`, `lo j` with
weights `A` and `A x` (`0 < x ≤ 1`) such that every instance placing each node entirely
at its `hi` or entirely at its `lo` point is consistent.  This is the statement "the
admissible per-point weight range of each node contains both `A x` and `A`, and both are
attained by consistent instances".

With `B = firstNode k = {0}` and `baseInst` (node `0` at `hi`, the others at `lo`):

* `base_frac_first`, `base_drop_relErr`: expanding node `0` alone gives unexpanded
  fraction (= relative error of the drop estimator) `(k-1) x / (1 + (k-1) x)`.
* `frac_price_of_certainty`: if `ε < 1 / (2 + (k-2) x)`, every sound `FracCertificate`
  declares on `baseInst` only at `S = univ`.
* `rel_price_of_certainty`: if `ε < (1 - x) / (3 + (2k-3) x)`, every sound
  `RelCertificate` declares on `baseInst` only at `S = univ`.
* `frac_window_of_small`, `rel_window_of_small`: explicit sufficient conditions on `x`.

## Instances

* **Gaussian KDE** (`gauss h xq y = exp (-‖xq - y‖² / h²)`).  Nodes are balls with
  centre `μ j`, exact radius `ρ` and count `m` (`TauGap.MassPrice.Consistent`, the same
  predicate as for key blocks).  If every centre is at distance `δ > 0` from the query,
  the near and far poles `μ j ± ρ (xq - μ j)/δ` have weights `exp (-(δ-ρ)²/h²)` and
  `exp (-(δ+ρ)²/h²)`, ratio `x = exp (-4 δ ρ / h²)` (`kdeRatio`).  For `δ ≥ ρ` (query
  outside the ball) this is exactly the inf/sup ratio of the kernel on the ball
  (`gauss_ball_bounds`).  For `0 < δ < ρ` the theorems still hold with this `x`, but the
  true inf/sup ratio over the ball is smaller (`sup = 1`, attained at `y = xq`), so the
  window stated is valid but not the tightest available.
  Headlines: `kde_price_of_certainty_frac`, `kde_price_of_certainty_rel`,
  `kde_price_small_bandwidth_rel` (for `δ ρ > 0`, `0 < ε < 1/3`, all small `h`).
  With the convention `exp (-‖·‖² / (2σ²))` replace `h²` by `2σ²`, giving
  `x = exp (-2 δ ρ / σ²)`.
* **Clustered vocabulary softmax** (hidden state `hs`, unembedding clusters with centre,
  radius `R`, size `m`, temperature `T`): `vocab_price_of_certainty` is
  `TauGap.MassPrice.mass_price_of_certainty_headline` with `q = hs`, `τ = T`;
  `vocab_partition_price_rel` is the relative-error statement for the partition function,
  for cluster centres `c j` with equal score `⟨hs, c j⟩ = s`, `x = exp (-2 ‖hs‖ R / T)`.

The twin argument (identical summaries, different unopened contents) is the adversary
argument of Fagin, Lotem and Naor's threshold algorithm; the relative-error rule of
Gray and Moore's dual-tree KDE (and its single-tree specialisation) is one particular
`RelCertificate`.  Not covered: the dual-tree case in which the query side is also a node
(two-sided distance bounds), and non-equal node configurations.
-/

namespace TauGap.KernelSums

open Finset Filter Topology
open scoped BigOperators

/-! ## Abstract Gibbs sums with node summaries -/

/-- An instance: `k` nodes of `m` points each. -/
abbrev Inst (Y : Type*) (k m : ℕ) := Fin k → Fin m → Y

variable {Y : Type*} {k m : ℕ}

/-- Weight of node `j`. -/
noncomputable def nodeMass (w : Y → ℝ) (D : Inst Y k m) (j : Fin k) : ℝ := ∑ t, w (D j t)

/-- The Gibbs sum. -/
noncomputable def total (w : Y → ℝ) (D : Inst Y k m) : ℝ := ∑ j, nodeMass w D j

/-- Fraction of the Gibbs sum carried by the unexpanded nodes `Sᶜ`. -/
noncomputable def unexpandedFrac (w : Y → ℝ) (D : Inst Y k m) (S : Finset (Fin k)) : ℝ :=
  (∑ j ∈ Sᶜ, nodeMass w D j) / total w D

/-- Two instances have the same points on the expanded nodes `S`. -/
def AgreeOn (D D' : Inst Y k m) (S : Finset (Fin k)) : Prop := ∀ j ∈ S, D j = D' j

/-- A sound summary-based certificate for the unexpanded fraction. -/
structure FracCertificate (w : Y → ℝ) (Cons : Inst Y k m → Prop) (ε : ℝ) where
  declare : Inst Y k m → Finset (Fin k) → Prop
  agree : ∀ D D' S, Cons D → Cons D' → AgreeOn D D' S → declare D S → declare D' S
  sound : ∀ D S, Cons D → declare D S → unexpandedFrac w D S ≤ ε

/-- A sound summary-based relative-error estimator: when it declares at `S`, its
estimate (a function of the view) is within a factor `1 ± ε` of the true sum on every
consistent instance with that view. -/
structure RelCertificate (w : Y → ℝ) (Cons : Inst Y k m → Prop) (ε : ℝ) where
  declare : Inst Y k m → Finset (Fin k) → Prop
  est : Inst Y k m → Finset (Fin k) → ℝ
  agree : ∀ D D' S, Cons D → Cons D' → AgreeOn D D' S → declare D S →
    declare D' S ∧ est D' S = est D S
  sound : ∀ D S, Cons D → declare D S → |est D S - total w D| ≤ ε * total w D

/-- Nodes in `H` sit entirely at `hi`, the others at `lo`. -/
def signInst (hi lo : Fin k → Y) (H : Finset (Fin k)) : Inst Y k m :=
  fun j _ => if j ∈ H then hi j else lo j

/-- The singleton `{0}` (empty if `k = 0`). -/
def firstNode (k : ℕ) : Finset (Fin k) := univ.filter fun j => j.val = 0

/-- The instance: node `0` at `hi`, all others at `lo`. -/
def baseInst (hi lo : Fin k → Y) : Inst Y k m := signInst hi lo (firstNode k)

/-- Both ends `A x` and `A` of the per-point weight range are attained, node by node,
by consistent instances. -/
structure TwinPoles (w : Y → ℝ) (Cons : Inst Y k m → Prop) (hi lo : Fin k → Y)
    (A x : ℝ) : Prop where
  A_pos : 0 < A
  x_pos : 0 < x
  x_le_one : x ≤ 1
  w_hi : ∀ j, w (hi j) = A
  w_lo : ∀ j, w (lo j) = A * x
  cons : ∀ H : Finset (Fin k), Cons (signInst hi lo H)

/-- The one-node oracle value `(k-1) x / (1 + (k-1) x)`. -/
noncomputable def oracleFrac (k : ℕ) (x : ℝ) : ℝ :=
  ((k : ℝ) - 1) * x / (1 + ((k : ℝ) - 1) * x)

/-- The fraction threshold `1 / (2 + (k-2) x)`. -/
noncomputable def fracThreshold (k : ℕ) (x : ℝ) : ℝ := 1 / (2 + ((k : ℝ) - 2) * x)

/-- The relative-error threshold `(1 - x) / (3 + (2k-3) x)`. -/
noncomputable def relThreshold (k : ℕ) (x : ℝ) : ℝ := (1 - x) / (3 + (2 * (k : ℝ) - 3) * x)

/-- The softmax threshold of `TauGap.MassPrice` is `fracThreshold` at
`x = exp (-2 ‖q‖ ρ / τ)`. -/
theorem twinThreshold_eq_fracThreshold {d : ℕ} (q : EuclideanSpace ℝ (Fin d)) (ρ τ : ℝ) :
    MassPrice.twinThreshold k q ρ τ = fracThreshold k (Real.exp (-2 * (‖q‖ * ρ) / τ)) := rfl

/-- The softmax oracle value of `TauGap.MassPrice` is `oracleFrac`. -/
theorem oracleValue_eq_oracleFrac {d : ℕ} (q : EuclideanSpace ℝ (Fin d)) (ρ τ : ℝ) :
    MassPrice.oracleValue k q ρ τ = oracleFrac k (Real.exp (-2 * (‖q‖ * ρ) / τ)) := rfl

section Abstract

variable {w : Y → ℝ} {Cons : Inst Y k m → Prop} {hi lo : Fin k → Y} {A x : ℝ}

theorem mem_firstNode {j : Fin k} : j ∈ firstNode k ↔ j.val = 0 := by simp [firstNode]

theorem card_firstNode_le : (firstNode k).card ≤ 1 :=
  Finset.card_le_one.mpr fun _ ha _ hb =>
    Fin.ext ((mem_firstNode.mp ha).trans (mem_firstNode.mp hb).symm)

theorem card_firstNode (hk : 1 ≤ k) : (firstNode k).card = 1 := by
  rw [Finset.card_eq_one]
  refine ⟨⟨0, hk⟩, ?_⟩
  ext j
  simp [mem_firstNode, Fin.ext_iff]

theorem nodeMass_signInst (hP : TwinPoles w Cons hi lo A x) (H : Finset (Fin k)) (j : Fin k) :
    nodeMass w (signInst (m := m) hi lo H) j =
      (m : ℝ) * (A * x) + (m : ℝ) * A * (1 - x) * (if j ∈ H then 1 else 0) := by
  by_cases h : j ∈ H
  · simp [nodeMass, signInst, h, hP.w_hi]
    ring
  · simp [nodeMass, signInst, h, hP.w_lo]

theorem nodeMass_signInst_nonneg (hP : TwinPoles w Cons hi lo A x) (H : Finset (Fin k))
    (j : Fin k) : 0 ≤ nodeMass w (signInst (m := m) hi lo H) j := by
  rw [nodeMass_signInst hP]
  have := hP.A_pos.le; have := hP.x_pos.le; have := sub_nonneg.mpr hP.x_le_one
  have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m
  split_ifs <;> positivity

theorem total_signInst (hP : TwinPoles w Cons hi lo A x) (H : Finset (Fin k)) :
    total w (signInst (m := m) hi lo H) =
      (k : ℝ) * ((m : ℝ) * (A * x)) + (m : ℝ) * A * (1 - x) * (H.card : ℝ) := by
  unfold total
  simp only [nodeMass_signInst hP, Finset.sum_add_distrib, ← Finset.mul_sum]
  simp
  ring

/-- Agreement with the base instance on `S` from agreement of the high sets on `S`. -/
theorem agree_base_of_mem_iff {H : Finset (Fin k)} {S : Finset (Fin k)}
    (h : ∀ i ∈ S, (i ∈ firstNode k ↔ i ∈ H)) :
    AgreeOn (baseInst (m := m) hi lo) (signInst hi lo H) S := by
  intro i hi'
  funext t
  by_cases h1 : i ∈ firstNode k
  · have h2 := (h i hi').mp h1
    simp [baseInst, signInst, h1, h2]
  · have h2 : i ∉ H := fun h2 => h1 ((h i hi').mpr h2)
    simp [baseInst, signInst, h1, h2]

/-- The low twin: node `j` moved to `lo`. -/
def twinLo (k : ℕ) (j : Fin k) : Finset (Fin k) := (firstNode k).erase j

/-- The high twin: node `j` moved to `hi`. -/
def twinHi (k : ℕ) (j : Fin k) : Finset (Fin k) := insert j (twinLo k j)

theorem card_twinHi (j : Fin k) : (twinHi k j).card = (twinLo k j).card + 1 :=
  Finset.card_insert_of_notMem (Finset.notMem_erase j _)

theorem card_twinLo_le (j : Fin k) : (twinLo k j).card ≤ 1 :=
  (Finset.card_erase_le).trans card_firstNode_le

theorem agree_twinLo {S : Finset (Fin k)} {j : Fin k} (hj : j ∉ S) :
    AgreeOn (baseInst (m := m) hi lo) (signInst hi lo (twinLo k j)) S :=
  agree_base_of_mem_iff fun i hi' => by
    have hij : i ≠ j := fun h => hj (h ▸ hi')
    simp [twinLo, hij]

theorem agree_twinHi {S : Finset (Fin k)} {j : Fin k} (hj : j ∉ S) :
    AgreeOn (baseInst (m := m) hi lo) (signInst hi lo (twinHi k j)) S :=
  agree_base_of_mem_iff fun i hi' => by
    have hij : i ≠ j := fun h => hj (h ▸ hi')
    simp [twinHi, twinLo, hij]

private theorem exists_not_mem {S : Finset (Fin k)} (hne : S ≠ univ) : ∃ j, j ∉ S := by
  by_contra h
  push_neg at h
  exact hne (Finset.eq_univ_iff_forall.mpr h)

/-- **Twin bound.**  If node `j` is unexpanded, the high twin has unexpanded fraction at
least `1 / (2 + (k-2) x)`. -/
theorem twin_frac_ge (hP : TwinPoles w Cons hi lo A x) (hk : 2 ≤ k) (hm : 0 < m)
    {S : Finset (Fin k)} {j : Fin k} (hj : j ∉ S) :
    fracThreshold k x ≤ unexpandedFrac w (signInst (m := m) hi lo (twinHi k j)) S := by
  have hA := hP.A_pos
  have hx := hP.x_pos
  have hx1 := sub_nonneg.mpr hP.x_le_one
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have hc : ((twinHi k j).card : ℝ) ≤ 2 := by
    have := card_twinHi j; have := card_twinLo_le j
    exact_mod_cast (show (twinHi k j).card ≤ 2 by omega)
  set D := signInst (m := m) hi lo (twinHi k j)
  have htot : total w D ≤ (m : ℝ) * A * (2 + ((k : ℝ) - 2) * x) := by
    rw [total_signInst hP]
    have : (m : ℝ) * A * (1 - x) * ((twinHi k j).card : ℝ) ≤ (m : ℝ) * A * (1 - x) * 2 :=
      mul_le_mul_of_nonneg_left hc (by positivity)
    nlinarith
  have htotpos : 0 < total w D := by
    rw [total_signInst hP]
    have : 0 < (k : ℝ) * ((m : ℝ) * (A * x)) := by positivity
    have : 0 ≤ (m : ℝ) * A * (1 - x) * ((twinHi k j).card : ℝ) := by positivity
    linarith
  have hjU : (m : ℝ) * A ≤ ∑ i ∈ Sᶜ, nodeMass w D i := by
    have h := Finset.single_le_sum (fun i _ => nodeMass_signInst_nonneg hP (m := m)
      (twinHi k j) i) (Finset.mem_compl.mpr hj)
    have hjm : j ∈ twinHi k j := Finset.mem_insert_self _ _
    rw [nodeMass_signInst hP, if_pos hjm] at h
    linarith
  have hden : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  unfold fracThreshold unexpandedFrac
  rw [div_le_div_iff₀ hden htotpos]
  calc 1 * total w D ≤ (m : ℝ) * A * (2 + ((k : ℝ) - 2) * x) := by rw [one_mul]; exact htot
    _ ≤ (∑ i ∈ Sᶜ, nodeMass w D i) * (2 + ((k : ℝ) - 2) * x) :=
        mul_le_mul_of_nonneg_right hjU hden.le

/-- **Price of certainty, fraction form.**  Under `TwinPoles`, with `k ≥ 2`, `m ≥ 1` and
`ε < 1 / (2 + (k-2) x)`, every sound `FracCertificate` declares on `baseInst` only after
expanding all `k` nodes. -/
theorem frac_price_of_certainty (hP : TwinPoles w Cons hi lo A x) (hk : 2 ≤ k) (hm : 0 < m)
    {ε : ℝ} (hε : ε < fracThreshold k x) (C : FracCertificate w Cons ε)
    {S : Finset (Fin k)} (hS : C.declare (baseInst hi lo) S) : S = univ := by
  by_contra hne
  obtain ⟨j, hj⟩ := exists_not_mem hne
  have hd := C.agree _ _ S (hP.cons _) (hP.cons _) (agree_twinHi hj) hS
  have hs := C.sound _ S (hP.cons _) hd
  have := twin_frac_ge hP hk hm hj
  linarith

/-- **Price of certainty, relative-error form.**  Under `TwinPoles`, with `k ≥ 2`,
`m ≥ 1` and `ε < (1 - x) / (3 + (2k-3) x)`, every sound relative-error estimator
(`RelCertificate`, any estimate computed from the view) declares on `baseInst` only after
expanding all `k` nodes.  Proof: the low and high twins at an unexpanded node `j` share
the view, so the estimate must be within `1 ± ε` of both totals, which differ by
`m A (1 - x)`, while their sum is at most `m A (3 + (2k-3) x)`. -/
theorem rel_price_of_certainty (hP : TwinPoles w Cons hi lo A x) (hk : 2 ≤ k) (hm : 0 < m)
    {ε : ℝ} (hε : ε < relThreshold k x) (C : RelCertificate w Cons ε)
    {S : Finset (Fin k)} (hS : C.declare (baseInst hi lo) S) : S = univ := by
  by_contra hne
  obtain ⟨j, hj⟩ := exists_not_mem hne
  obtain ⟨hdH, heH⟩ := C.agree _ _ S (hP.cons _) (hP.cons _) (agree_twinHi (m := m) hj) hS
  obtain ⟨hdL, heL⟩ := C.agree _ _ S (hP.cons _) (hP.cons _) (agree_twinLo (m := m) hj) hS
  have sH := C.sound _ S (hP.cons _) hdH
  have sL := C.sound _ S (hP.cons _) hdL
  rw [heH] at sH
  rw [heL] at sL
  set E := C.est (signInst (m := m) hi lo (firstNode k)) S
  have hA := hP.A_pos
  have hx := hP.x_pos
  have hx1 := sub_nonneg.mpr hP.x_le_one
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  set n : ℝ := ((twinLo k j).card : ℝ) with hn
  have hn1 : n ≤ 1 := by rw [hn]; exact_mod_cast card_twinLo_le j
  have hn0 : 0 ≤ n := Nat.cast_nonneg _
  have hZH : total w (signInst (m := m) hi lo (twinHi k j)) =
      (k : ℝ) * ((m : ℝ) * (A * x)) + (m : ℝ) * A * (1 - x) * (n + 1) := by
    rw [total_signInst hP, card_twinHi]; push_cast; rfl
  have hZL : total w (signInst (m := m) hi lo (twinLo k j)) =
      (k : ℝ) * ((m : ℝ) * (A * x)) + (m : ℝ) * A * (1 - x) * n := total_signInst hP _
  rw [hZH] at sH
  rw [hZL] at sL
  set c := (k : ℝ) * ((m : ℝ) * (A * x))
  set e := (m : ℝ) * A * (1 - x)
  have hc : 0 < c := by positivity
  have he : 0 ≤ e := by positivity
  -- the two totals differ by `e`
  have hdiff : e ≤ ε * ((c + e * (n + 1)) + (c + e * n)) := by
    have h1 := le_abs_self (c + e * (n + 1) - E)
    have h2 := le_abs_self (E - (c + e * n))
    rw [abs_sub_comm] at h1
    nlinarith
  have hB : 0 < 3 + (2 * (k : ℝ) - 3) * x := by nlinarith
  have hεB : ε * (3 + (2 * (k : ℝ) - 3) * x) < 1 - x := by
    unfold relThreshold at hε; rwa [lt_div_iff₀ hB] at hε
  have hsum : (c + e * (n + 1)) + (c + e * n) ≤ (m : ℝ) * A * (3 + (2 * (k : ℝ) - 3) * x) := by
    have : e * (2 * n + 1) ≤ e * 3 := mul_le_mul_of_nonneg_left (by linarith) he
    simp only [c, e] at this ⊢
    nlinarith
  have hsumpos : 0 < (c + e * (n + 1)) + (c + e * n) := by nlinarith
  rcases le_or_gt 0 ε with h0 | h0
  · have : ε * ((c + e * (n + 1)) + (c + e * n)) ≤
        ε * ((m : ℝ) * A * (3 + (2 * (k : ℝ) - 3) * x)) := mul_le_mul_of_nonneg_left hsum h0
    have hmA : 0 < (m : ℝ) * A := mul_pos hmpos hA
    have : ε * ((m : ℝ) * A * (3 + (2 * (k : ℝ) - 3) * x)) < e := by
      simp only [e]
      have := mul_lt_mul_of_pos_left hεB hmA
      linarith
    linarith
  · have : ε * ((c + e * (n + 1)) + (c + e * n)) < 0 := mul_neg_of_neg_of_pos h0 hsumpos
    linarith

/-! ### The oracle side: one node already suffices -/

/-- Expanding node `0` alone leaves unexpanded fraction `(k-1) x / (1 + (k-1) x)`. -/
theorem base_frac_first (hP : TwinPoles w Cons hi lo A x) (hk : 1 ≤ k) (hm : 0 < m) :
    unexpandedFrac w (baseInst (m := m) hi lo) (firstNode k) = oracleFrac k x := by
  have hA := hP.A_pos
  have hx := hP.x_pos
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hkR : (1 : ℝ) ≤ k := by exact_mod_cast hk
  have hS : ∑ j ∈ firstNode k, nodeMass w (baseInst (m := m) hi lo) j = (m : ℝ) * A := by
    rw [Finset.sum_congr rfl fun j hj => by
      rw [baseInst, nodeMass_signInst hP, if_pos hj]]
    rw [Finset.sum_const, card_firstNode hk]; simp; ring
  have hT := total_signInst (m := m) hP (firstNode k)
  rw [card_firstNode hk] at hT
  have hC := Finset.sum_compl_add_sum (firstNode k) (nodeMass w (baseInst (m := m) hi lo))
  unfold unexpandedFrac oracleFrac
  rw [show (∑ j ∈ (firstNode k)ᶜ, nodeMass w (baseInst (m := m) hi lo) j) =
      total w (baseInst (m := m) hi lo) - (m : ℝ) * A by unfold total; linarith]
  rw [show total w (baseInst (m := m) hi lo) = _ from hT]
  have hden : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  field_simp
  push_cast
  ring

/-- The drop estimator `Z_{0}` (exact sum of node `0`, nothing for the others) has
relative error exactly `(k-1) x / (1 + (k-1) x)` on `baseInst`. -/
theorem base_drop_relErr (hP : TwinPoles w Cons hi lo A x) (hk : 1 ≤ k) (hm : 0 < m) :
    |∑ j ∈ firstNode k, nodeMass w (baseInst (m := m) hi lo) j -
      total w (baseInst (m := m) hi lo)| =
      oracleFrac k x * total w (baseInst (m := m) hi lo) := by
  have hC := Finset.sum_compl_add_sum (firstNode k) (nodeMass w (baseInst (m := m) hi lo))
  have hU : 0 ≤ ∑ j ∈ (firstNode k)ᶜ, nodeMass w (baseInst (m := m) hi lo) j :=
    Finset.sum_nonneg fun j _ => nodeMass_signInst_nonneg hP _ j
  have hTpos : 0 < total w (baseInst (m := m) hi lo) := by
    rw [baseInst, total_signInst hP]
    have hA := hP.A_pos; have hx := hP.x_pos; have := sub_nonneg.mpr hP.x_le_one
    have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
    have hkpos : (0 : ℝ) < k := by exact_mod_cast hk
    have : 0 < (k : ℝ) * ((m : ℝ) * (A * x)) := by positivity
    have : 0 ≤ (m : ℝ) * A * (1 - x) * ((firstNode k).card : ℝ) := by positivity
    linarith
  rw [← base_frac_first hP hk hm, unexpandedFrac, div_mul_cancel₀ _ hTpos.ne']
  unfold total at hTpos ⊢
  rw [abs_of_nonpos (by linarith)]
  linarith

/-- In `baseInst` every point weighs at most any point of node `0`. -/
theorem base_top_in_first (hP : TwinPoles w Cons hi lo A x) (j : Fin k) (t : Fin m)
    {i : Fin k} (hi' : i ∈ firstNode k) (t' : Fin m) :
    w (baseInst (m := m) hi lo j t) ≤ w (baseInst (m := m) hi lo i t') := by
  have hA := hP.A_pos
  have : A * x ≤ A := by nlinarith [hP.x_le_one]
  by_cases hj : j ∈ firstNode k <;> simp [baseInst, signInst, hj, hi', hP.w_hi, hP.w_lo, this]

/-! ### Explicit windows -/

/-- For `0 < ε < 1/2`, `x ≤ ε (1 - 2ε) / (k-1)` puts `ε` inside the fraction window. -/
theorem frac_window_of_small {x ε : ℝ} (hk : 2 ≤ k) (hx0 : 0 < x) (hε0 : 0 < ε)
    (hε : ε < 1 / 2) (hx : x ≤ ε * (1 - 2 * ε) / ((k : ℝ) - 1)) :
    oracleFrac k x ≤ ε ∧ ε < fracThreshold k x := by
  unfold oracleFrac fracThreshold
  have hk1 : (1 : ℝ) ≤ (k : ℝ) - 1 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have hkx : ((k : ℝ) - 1) * x ≤ ε * (1 - 2 * ε) := by
    rw [le_div_iff₀ (by linarith)] at hx; linarith
  have hkx0 : 0 < ((k : ℝ) - 1) * x := by positivity
  constructor
  · rw [div_le_iff₀ (by linarith)]
    nlinarith
  · have hk2x : ((k : ℝ) - 2) * x ≤ ((k : ℝ) - 1) * x := by nlinarith
    have hk20 : 0 ≤ ((k : ℝ) - 2) * x := by
      have : (2 : ℝ) ≤ k := by exact_mod_cast hk
      nlinarith
    rw [lt_div_iff₀ (by linarith)]
    nlinarith

/-- For `0 < ε < 1/3`, `x ≤ ε (1 - 3ε) / (2k)` puts `ε` inside the relative-error
window: `(k-1) x / (1 + (k-1) x) ≤ ε < (1 - x) / (3 + (2k-3) x)`. -/
theorem rel_window_of_small {x ε : ℝ} (hk : 2 ≤ k) (hx0 : 0 < x) (hε0 : 0 < ε)
    (hε : ε < 1 / 3) (hx : x ≤ ε * (1 - 3 * ε) / (2 * (k : ℝ))) :
    oracleFrac k x ≤ ε ∧ ε < relThreshold k x := by
  unfold oracleFrac relThreshold
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have hkx : 2 * (k : ℝ) * x ≤ ε * (1 - 3 * ε) := by
    rw [le_div_iff₀ (by linarith)] at hx; linarith
  have h3 : 0 < 1 - 3 * ε := by linarith
  constructor
  · rw [div_le_iff₀ (by nlinarith)]
    have : ((k : ℝ) - 1) * x ≤ ε := by nlinarith
    nlinarith
  · rw [lt_div_iff₀ (by nlinarith)]
    have a1 : ε * ((2 * (k : ℝ) - 3) * x) ≤ ε * (ε * (1 - 3 * ε)) :=
      mul_le_mul_of_nonneg_left (by nlinarith) hε0.le
    have a2 : 4 * x ≤ ε * (1 - 3 * ε) := by nlinarith
    have a3 : 0 < (1 - 3 * ε) * (1 - ε ^ 2 - ε / 4) := mul_pos h3 (by nlinarith)
    nlinarith

end Abstract

/-! ## Consistency of two-pole instances with ball summaries -/

/-- Points. -/
abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)

variable {d : ℕ}

/-- If every `hi j` and `lo j` lies at distance exactly `ρ` from `c j`, every two-pole
instance is consistent with the ball summaries (centre `c j`, exact radius `ρ`, count
`m`). -/
theorem signInst_consistent {c hi lo : Fin k → Vec d} {ρ : ℝ} (hm : 0 < m)
    (hhi : ∀ j, ‖hi j - c j‖ = ρ) (hlo : ∀ j, ‖lo j - c j‖ = ρ) (H : Finset (Fin k)) :
    MassPrice.Consistent c (fun _ => ρ) (signInst (m := m) hi lo H) := by
  have h : ∀ j (t : Fin m), ‖signInst (m := m) hi lo H j t - c j‖ = ρ := by
    intro j t
    by_cases hj : j ∈ H <;> simp [signInst, hj, hhi, hlo]
  exact ⟨fun j t => (h j t).le, fun j => ⟨⟨0, hm⟩, h j _⟩⟩

/-! ## Instance (a): Gaussian kernel density estimation over ball nodes -/

/-- The Gaussian kernel `exp (-‖xq - y‖² / h²)` at query `xq`, bandwidth `h`. -/
noncomputable def gauss (h : ℝ) (xq y : Vec d) : ℝ := Real.exp (-(‖xq - y‖ ^ 2) / h ^ 2)

/-- Kernel ratio on a ball at query distance `δ`, radius `ρ`: `exp (-4 δ ρ / h²)`. -/
noncomputable def kdeRatio (δ ρ h : ℝ) : ℝ := Real.exp (-(4 * δ * ρ) / h ^ 2)

/-- Near pole of ball `j`, at distance `ρ` from `μ j` towards the query. -/
noncomputable def nearPole (xq : Vec d) (μ : Fin k → Vec d) (ρ : ℝ) (j : Fin k) : Vec d :=
  μ j + (ρ / ‖xq - μ j‖) • (xq - μ j)

/-- Far pole of ball `j`, at distance `ρ` from `μ j` away from the query. -/
noncomputable def farPole (xq : Vec d) (μ : Fin k → Vec d) (ρ : ℝ) (j : Fin k) : Vec d :=
  μ j - (ρ / ‖xq - μ j‖) • (xq - μ j)

theorem far_weight_eq (δ ρ h : ℝ) :
    Real.exp (-((δ + ρ) ^ 2) / h ^ 2) =
      Real.exp (-((δ - ρ) ^ 2) / h ^ 2) * kdeRatio δ ρ h := by
  unfold kdeRatio
  rw [← Real.exp_add, ← add_div]
  congr 1
  ring

/-- **Ball bounds.**  If the query is at distance `δ ≥ ρ` from the centre `c`, every point
`y` of the ball `B(c, ρ)` has kernel weight between `exp (-(δ+ρ)²/h²)` and
`exp (-(δ-ρ)²/h²)`; the ratio of the two ends is `kdeRatio δ ρ h = exp (-4 δ ρ / h²)`
(`far_weight_eq`), and both ends are attained at the poles. -/
theorem gauss_ball_bounds {xq c y : Vec d} {δ ρ : ℝ} (h : ℝ) (hδ : ‖xq - c‖ = δ)
    (hρδ : ρ ≤ δ) (hy : ‖y - c‖ ≤ ρ) :
    Real.exp (-((δ + ρ) ^ 2) / h ^ 2) ≤ gauss h xq y ∧
      gauss h xq y ≤ Real.exp (-((δ - ρ) ^ 2) / h ^ 2) := by
  have hup : ‖xq - y‖ ≤ δ + ρ := by
    have := norm_sub_le_norm_sub_add_norm_sub xq c y
    rw [norm_sub_rev c y] at this
    linarith
  have hlow : δ - ρ ≤ ‖xq - y‖ := by
    have := norm_sub_norm_le (xq - c) (y - c)
    rw [sub_sub_sub_cancel_right] at this
    linarith
  have hy0 : 0 ≤ ‖y - c‖ := norm_nonneg _
  have hr0 : 0 ≤ ‖xq - y‖ := norm_nonneg _
  unfold gauss
  constructor
  · apply Real.exp_le_exp.mpr
    apply div_le_div_of_nonneg_right _ (sq_nonneg h)
    nlinarith
  · apply Real.exp_le_exp.mpr
    apply div_le_div_of_nonneg_right _ (sq_nonneg h)
    nlinarith

private theorem pole_norms {xq μ : Vec d} {δ ρ : ℝ} (hδ0 : 0 < δ) (hδ : ‖xq - μ‖ = δ)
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
  have hδne : δ ≠ 0 := hδ0.ne'
  have hc : |ρ / δ| = ρ / δ := abs_of_nonneg (div_nonneg hρ hδ0.le)
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [e1, norm_smul, Real.norm_eq_abs, hδ, mul_pow, sq_abs, ← mul_pow]
    congr 1; field_simp
  · rw [e2, norm_smul, Real.norm_eq_abs, hδ, mul_pow, sq_abs, ← mul_pow]
    congr 1; field_simp
  · rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, hc, hδ]; field_simp
  · rw [sub_sub_cancel_left, norm_neg, norm_smul, Real.norm_eq_abs, hc, hδ]; field_simp

/-- **KDE twin poles.**  If every ball centre `μ j` is at distance `δ > 0` from the query
and `ρ ≥ 0`, the near and far poles realize `TwinPoles` for the Gaussian kernel with
`A = exp (-(δ-ρ)²/h²)` and `x = exp (-4 δ ρ / h²)`, under the ball summaries
(centre `μ j`, exact radius `ρ`, count `m`). -/
theorem gauss_twinPoles {xq : Vec d} {μ : Fin k → Vec d} {δ ρ : ℝ} (h : ℝ) (hδ0 : 0 < δ)
    (hμ : ∀ j, ‖xq - μ j‖ = δ) (hρ : 0 ≤ ρ) (hm : 0 < m) :
    TwinPoles (m := m) (gauss h xq) (MassPrice.Consistent μ (fun _ => ρ)) (nearPole xq μ ρ)
      (farPole xq μ ρ) (Real.exp (-((δ - ρ) ^ 2) / h ^ 2)) (kdeRatio δ ρ h) where
  A_pos := Real.exp_pos _
  x_pos := Real.exp_pos _
  x_le_one := by
    unfold kdeRatio
    apply Real.exp_le_one_iff.mpr
    rw [neg_div]
    exact neg_nonpos.mpr (div_nonneg (mul_nonneg (mul_nonneg (by norm_num) hδ0.le) hρ)
      (sq_nonneg h))
  w_hi j := by
    unfold gauss nearPole
    rw [(pole_norms hδ0 (hμ j) hρ).1]
  w_lo j := by
    unfold gauss farPole
    rw [(pole_norms hδ0 (hμ j) hρ).2.1, far_weight_eq]
  cons := signInst_consistent hm (fun j => (pole_norms hδ0 (hμ j) hρ).2.2.1)
    (fun j => (pole_norms hδ0 (hμ j) hρ).2.2.2)

/-- **KDE price of certainty (drop / fraction form).**  `k ≥ 2` ball nodes of `m ≥ 1`
points, every centre at distance `δ > 0` from the query, common exact radius `ρ ≥ 0`,
Gaussian kernel `exp (-‖·‖²/h²)`, `x = exp (-4 δ ρ / h²)` and
`(k-1) x / (1 + (k-1) x) ≤ ε < 1 / (2 + (k-2) x)`.  On the instance with node `0` at its
near pole and the others at their far poles: it is consistent with the summaries,
expanding node `0` alone leaves at most a fraction `ε` of the kernel sum unexpanded, yet
every sound fraction certificate expands all `k` nodes. -/
theorem kde_price_of_certainty_frac {xq : Vec d} {μ : Fin k → Vec d} {δ ρ h ε : ℝ}
    (hδ0 : 0 < δ) (hμ : ∀ j, ‖xq - μ j‖ = δ) (hρ : 0 ≤ ρ) (hk : 2 ≤ k) (hm : 0 < m)
    (hlo : oracleFrac k (kdeRatio δ ρ h) ≤ ε) (hhi : ε < fracThreshold k (kdeRatio δ ρ h)) :
    MassPrice.Consistent μ (fun _ => ρ) (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ)) ∧
    unexpandedFrac (gauss h xq) (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ))
      (firstNode k) ≤ ε ∧
    ∀ C : FracCertificate (m := m) (gauss h xq) (MassPrice.Consistent μ (fun _ => ρ)) ε,
      ∀ S, C.declare (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ)) S → S = univ := by
  have hP := gauss_twinPoles (m := m) h hδ0 hμ hρ hm
  exact ⟨hP.cons _, (base_frac_first hP (by omega) hm).le.trans hlo,
    fun C S hS => frac_price_of_certainty hP hk hm hhi C hS⟩

/-- **KDE price of certainty (relative-error form).**  Same configuration, with
`(k-1) x / (1 + (k-1) x) ≤ ε < (1 - x) / (3 + (2k-3) x)`, `x = exp (-4 δ ρ / h²)`.
The exact sum of node `0` alone is already a `(1 ± ε)` estimate of the kernel sum, yet
every sound relative-error estimator using only the summaries of unexpanded nodes
(Gray–Moore style, or any other) expands all `k` nodes before declaring. -/
theorem kde_price_of_certainty_rel {xq : Vec d} {μ : Fin k → Vec d} {δ ρ h ε : ℝ}
    (hδ0 : 0 < δ) (hμ : ∀ j, ‖xq - μ j‖ = δ) (hρ : 0 ≤ ρ) (hk : 2 ≤ k) (hm : 0 < m)
    (hlo : oracleFrac k (kdeRatio δ ρ h) ≤ ε) (hhi : ε < relThreshold k (kdeRatio δ ρ h)) :
    MassPrice.Consistent μ (fun _ => ρ) (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ)) ∧
    |∑ j ∈ firstNode k, nodeMass (gauss h xq)
        (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ)) j -
      total (gauss h xq) (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ))| ≤
      ε * total (gauss h xq) (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ)) ∧
    ∀ C : RelCertificate (m := m) (gauss h xq) (MassPrice.Consistent μ (fun _ => ρ)) ε,
      ∀ S, C.declare (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ)) S → S = univ := by
  have hP := gauss_twinPoles (m := m) h hδ0 hμ hρ hm
  refine ⟨hP.cons _, ?_, fun C S hS => rel_price_of_certainty hP hk hm hhi C hS⟩
  rw [base_drop_relErr hP (by omega) hm]
  have hT : 0 ≤ total (gauss h xq) (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ)) :=
    Finset.sum_nonneg fun j _ => nodeMass_signInst_nonneg hP _ j
  exact mul_le_mul_of_nonneg_right hlo hT

/-- `exp (-4 δ ρ / h²) → 0` as `h → 0⁺` when `δ ρ > 0`. -/
theorem kdeRatio_tendsto_zero {δ ρ : ℝ} (hδρ : 0 < δ * ρ) :
    Tendsto (fun h => kdeRatio δ ρ h) (𝓝[>] 0) (𝓝 0) := by
  have h2 : Tendsto (fun h : ℝ => h ^ 2) (𝓝[>] 0) (𝓝[>] 0) := by
    apply tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within
    · have : Tendsto (fun h : ℝ => h ^ 2) (𝓝 0) (𝓝 ((0 : ℝ) ^ 2)) :=
        (continuous_pow 2).tendsto 0
      rw [show ((0 : ℝ) ^ 2) = 0 by norm_num] at this
      exact this.mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with h hh
      exact Set.mem_Ioi.mpr (pow_pos hh 2)
  have h3 : Tendsto (fun h : ℝ => (h ^ 2)⁻¹) (𝓝[>] 0) atTop :=
    tendsto_inv_nhdsGT_zero.comp h2
  have h4 : Tendsto (fun h : ℝ => -(4 * δ * ρ) / h ^ 2) (𝓝[>] 0) atBot :=
    (h3.const_mul_atTop_of_neg (r := -(4 * δ * ρ)) (by nlinarith)).congr
      fun h => (div_eq_mul_inv _ _).symm
  exact Real.tendsto_exp_atBot.comp h4

/-- **Small bandwidth.**  For `δ > 0`, `ρ > 0`, `k ≥ 2`, `m ≥ 1` and `0 < ε < 1/3`, for
all sufficiently small bandwidths `h > 0` the relative-error window holds: node `0` alone
already gives a `(1 ± ε)` estimate, and every sound summary-based relative-error
estimator expands all `k` nodes. -/
theorem kde_price_small_bandwidth_rel {xq : Vec d} {μ : Fin k → Vec d} {δ ρ ε : ℝ}
    (hδ0 : 0 < δ) (hμ : ∀ j, ‖xq - μ j‖ = δ) (hρ : 0 < ρ) (hk : 2 ≤ k) (hm : 0 < m)
    (hε0 : 0 < ε) (hε : ε < 1 / 3) :
    ∀ᶠ h in 𝓝[>] (0 : ℝ),
      |∑ j ∈ firstNode k, nodeMass (gauss h xq)
          (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ)) j -
        total (gauss h xq) (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ))| ≤
        ε * total (gauss h xq) (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ)) ∧
      ∀ C : RelCertificate (m := m) (gauss h xq) (MassPrice.Consistent μ (fun _ => ρ)) ε,
        ∀ S, C.declare (baseInst (m := m) (nearPole xq μ ρ) (farPole xq μ ρ)) S → S = univ := by
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have hη : 0 < ε * (1 - 3 * ε) / (2 * (k : ℝ)) :=
    div_pos (mul_pos hε0 (by linarith)) (by linarith)
  have hev := (tendsto_order.1 (kdeRatio_tendsto_zero (mul_pos hδ0 hρ))).2 _ hη
  filter_upwards [hev] with h hx
  obtain ⟨hlo, hhi⟩ := rel_window_of_small hk (Real.exp_pos _) hε0 hε hx.le
  obtain ⟨-, h2, h3⟩ := kde_price_of_certainty_rel (m := m) (h := h) hδ0 hμ hρ.le hk hm hlo hhi
  exact ⟨h2, h3⟩

/-! ## Instance (b): clustered vocabulary softmax -/

/-- **Vocabulary price of certainty.**  The next-token softmax over a vocabulary split
into `k ≥ 2` clusters of `m ≥ 1` unembedding rows, hidden state `hs ≠ 0`, temperature
`T > 0`, every cluster summarized by centre `0`, exact radius `R ≥ 0` and size `m`.
With `x = exp (-2 ‖hs‖ R / T)` and `(k-1) x / (1 + (k-1) x) ≤ ε < 1 / (2 + (k-2) x)`:
the instance is consistent, its top token is in cluster `0`, evaluating cluster `0`
alone gives `TV(full, restricted softmax) ≤ ε`, yet every sound summary-based
certificate evaluates all `k` clusters.  This is
`TauGap.MassPrice.mass_price_of_certainty_headline` with `q = hs`, `τ = T`. -/
theorem vocab_price_of_certainty {hs : Vec d} (hh : hs ≠ 0) {R T ε : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hR : 0 ≤ R) (hT : 0 < T) (hlo : MassPrice.oracleValue k hs R T ≤ ε)
    (hhi : ε < MassPrice.twinThreshold k hs R T) :
    MassPrice.Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => R)
      (MassPrice.baseCache (m := m) hs R) ∧
    (∀ (j : Fin k) (t t' : Fin m), inner ℝ hs (MassPrice.baseCache (m := m) hs R j t) ≤
      inner ℝ hs (MassPrice.baseCache (m := m) hs R ⟨0, by omega⟩ t')) ∧
    MassPrice.fetchTV hs T (MassPrice.baseCache (k := k) (m := m) hs R)
      {(⟨0, by omega⟩ : Fin k)} ≤ ε ∧
    ∀ C : MassPrice.Certificate hs T (fun _ : Fin k => (0 : Vec d)) (fun _ => R) ε m,
      ∀ S : Finset (Fin k), C.declare (MassPrice.baseCache hs R) S → S = univ :=
  MassPrice.mass_price_of_certainty_headline hh hk hm hR hT hlo hhi

/-- Softmax weight `exp (⟨hs, y⟩ / T)`. -/
noncomputable def vocabWeight (hs : Vec d) (T : ℝ) (y : Vec d) : ℝ :=
  Real.exp (inner ℝ hs y / T)

/-- The fraction of `TauGap.KernelSums` for the softmax weight is the unfetched fraction
of `TauGap.MassPrice` (which equals the fetch TV for nonempty `S`). -/
theorem unexpandedFrac_vocab (hs : Vec d) (T : ℝ) (D : Inst (Vec d) k m)
    (S : Finset (Fin k)) :
    unexpandedFrac (vocabWeight hs T) D S = MassPrice.unfetchedFrac hs T D S := rfl

/-- Top pole `c j + R hs/‖hs‖` of cluster `j`. -/
noncomputable def vocabHi (hs : Vec d) (c : Fin k → Vec d) (R : ℝ) (j : Fin k) : Vec d :=
  c j + MassPrice.topKey hs R

/-- Bottom pole `c j - R hs/‖hs‖` of cluster `j`. -/
noncomputable def vocabLo (hs : Vec d) (c : Fin k → Vec d) (R : ℝ) (j : Fin k) : Vec d :=
  c j - MassPrice.topKey hs R

private theorem inner_topKey' {hs : Vec d} (hh : hs ≠ 0) (R : ℝ) :
    inner ℝ hs (MassPrice.topKey hs R) = ‖hs‖ * R := by
  have hn : ‖hs‖ ≠ 0 := norm_ne_zero_iff.mpr hh
  simp only [MassPrice.topKey, inner_smul_right, real_inner_self_eq_norm_sq]
  field_simp

private theorem norm_topKey' {hs : Vec d} (hh : hs ≠ 0) {R : ℝ} (hR : 0 ≤ R) :
    ‖MassPrice.topKey hs R‖ = R := by
  have hn : ‖hs‖ ≠ 0 := norm_ne_zero_iff.mpr hh
  simp only [MassPrice.topKey, norm_smul, norm_inv, Real.norm_eq_abs, abs_norm,
    abs_of_nonneg hR]
  field_simp

/-- **Vocabulary twin poles.**  Cluster centres `c j` with equal score `⟨hs, c j⟩ = s`,
exact radius `R ≥ 0`, `hs ≠ 0`, `T > 0`: the poles realize `TwinPoles` for the softmax
weight with `A = exp ((s + ‖hs‖ R) / T)` and `x = exp (-2 ‖hs‖ R / T)`. -/
theorem vocab_twinPoles {hs : Vec d} (hh : hs ≠ 0) {c : Fin k → Vec d} {s R T : ℝ}
    (hc : ∀ j, inner ℝ hs (c j) = s) (hR : 0 ≤ R) (hT : 0 < T) (hm : 0 < m) :
    TwinPoles (m := m) (vocabWeight hs T) (MassPrice.Consistent c (fun _ => R))
      (vocabHi hs c R) (vocabLo hs c R) (Real.exp ((s + ‖hs‖ * R) / T))
      (Real.exp (-2 * (‖hs‖ * R) / T)) where
  A_pos := Real.exp_pos _
  x_pos := Real.exp_pos _
  x_le_one := by
    apply Real.exp_le_one_iff.mpr
    have : 0 ≤ 2 * (‖hs‖ * R) / T := div_nonneg (by positivity) hT.le
    have e : -2 * (‖hs‖ * R) / T = -(2 * (‖hs‖ * R) / T) := by ring
    linarith
  w_hi j := by
    unfold vocabWeight vocabHi
    rw [inner_add_right, hc, inner_topKey' hh]
  w_lo j := by
    unfold vocabWeight vocabLo
    rw [inner_sub_right, hc, inner_topKey' hh, ← Real.exp_add, ← add_div]
    congr 1; ring
  cons := signInst_consistent hm (fun j => by simp [vocabHi, norm_topKey' hh hR])
    (fun j => by simp [vocabLo, norm_topKey' hh hR])

/-- **Vocabulary partition function, relative-error form.**  Clusters with centres of
equal score `⟨hs, c j⟩ = s`, exact radius `R ≥ 0`, size `m ≥ 1`, `k ≥ 2`, `hs ≠ 0`,
`T > 0`, `x = exp (-2 ‖hs‖ R / T)` and
`(k-1) x / (1 + (k-1) x) ≤ ε < (1 - x) / (3 + (2k-3) x)`.  The exact sum over cluster `0`
is already a `(1 ± ε)` estimate of the partition function, yet every sound summary-based
relative-error estimator evaluates all `k` clusters. -/
theorem vocab_partition_price_rel {hs : Vec d} (hh : hs ≠ 0) {c : Fin k → Vec d}
    {s R T ε : ℝ} (hc : ∀ j, inner ℝ hs (c j) = s) (hR : 0 ≤ R) (hT : 0 < T) (hk : 2 ≤ k)
    (hm : 0 < m) (hlo : oracleFrac k (Real.exp (-2 * (‖hs‖ * R) / T)) ≤ ε)
    (hhi : ε < relThreshold k (Real.exp (-2 * (‖hs‖ * R) / T))) :
    MassPrice.Consistent c (fun _ => R) (baseInst (m := m) (vocabHi hs c R) (vocabLo hs c R)) ∧
    |∑ j ∈ firstNode k, nodeMass (vocabWeight hs T)
        (baseInst (m := m) (vocabHi hs c R) (vocabLo hs c R)) j -
      total (vocabWeight hs T) (baseInst (m := m) (vocabHi hs c R) (vocabLo hs c R))| ≤
      ε * total (vocabWeight hs T) (baseInst (m := m) (vocabHi hs c R) (vocabLo hs c R)) ∧
    ∀ C : RelCertificate (m := m) (vocabWeight hs T) (MassPrice.Consistent c (fun _ => R)) ε,
      ∀ S, C.declare (baseInst (m := m) (vocabHi hs c R) (vocabLo hs c R)) S → S = univ := by
  have hP := vocab_twinPoles (m := m) hh hc hR hT hm
  refine ⟨hP.cons _, ?_, fun C S hS => rel_price_of_certainty hP hk hm hhi C hS⟩
  rw [base_drop_relErr hP (by omega) hm]
  have hTt : 0 ≤ total (vocabWeight hs T) (baseInst (m := m) (vocabHi hs c R) (vocabLo hs c R)) :=
    Finset.sum_nonneg fun j _ => nodeMass_signInst_nonneg hP _ j
  exact mul_le_mul_of_nonneg_right hlo hTt

end TauGap.KernelSums
