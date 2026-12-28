import TauGap.MassStopOptimal
import TauGap.MassPriceOfCertainty

/-!
# TauGap.Adversary

The general adversary characterization of sound summary-only stopping, for an
*arbitrary* summary class.

**Abstract setting.**  Instances `K : X` are promised to lie in a class `P` (all
instances consistent with the summaries).  For a fetched set `S : F`, a relation
`A K K' S` says that `K` and `K'` look the same to a rule that has fetched `S` (they
agree on the fetched blocks); it is assumed to be an equivalence for each `S`
(`IsFetchedView`).  `err K S` is the error of stopping at `S` on `K`.  A sound rule
(`SoundRule`) decides from the fetched view only and never stops where the error
exceeds `ε`.

The *twin supremum* `twinSup P A err K S` is the supremum of `err K' S` over all
`K' ∈ P` with the same fetched view as `K` (the adversary's best response).

* `exists_rule_stop_iff` (soundness ⇔): if `P K`, some sound rule stops at `S` on `K`
  iff `twinSup K S ≤ ε`.  The rule "stop iff `twinSup ≤ ε`" (`twinRule`) is itself
  sound and view-invariant, and every sound rule that stops satisfies
  `twinSup ≤ ε` (`twinSup_le_of_stop`).
* `twinSup_eq_sInf_certifiable`: `twinSup K S` is exactly the least `ε` that any sound
  rule can certify at `S` on `K`.
* `twin_stop_instance_optimal`, `twinStopIndex_eq_sInf`, `twin_stop_sound`
  (optimality): for a fixed visiting order `pre : ℕ → F`, the twin rule stops at the
  earliest prefix at which *any* sound rule stops, on every instance; no attainment
  hypothesis is needed.

**Attention instances.**
* `massTwin_exists_rule_stop_iff`, `massTwin_prefix_instance_optimal`: the same for
  block-sparse attention (`TauGap.MassStop`: key arrays, `fetchError` = TV between
  full and fetched sparse softmax, rules `MassRuleOn`), for every class `P`.
* `massTwinSup_eq_safe`: if the summary bound `U` is sound and attained on `P`
  (`BoundSound`, `BoundAttained`), the twin supremum is the closed form
  `U S / (Z_S + U S)`.  Attainment is exactly what makes the closed-form bound equal
  the adversary value.  `safe_prefix_mass_stop_instance_optimal_via_twin` rederives
  `safe_prefix_mass_stop_instance_optimal` from the general theorem.
* `price_twinThreshold_le_twinSup`, `price_twinSup_gt`: on the price-of-certainty
  instance `baseCache` (`TauGap.MassPrice`), the twin supremum is at least
  `1 / (2 + (k-2) x)` at every `S ≠ univ`, so for `ε` below that value the adversary
  value exceeds `ε` at every proper fetched set; `price_of_certainty_iff_twinSup`
  restates `mass_price_of_certainty` as this twin-supremum statement.

The twin argument (identical summaries, different unopened contents) is the
adversary argument behind instance optimality in Fagin, Lotem and Naor, "Optimal
aggregation algorithms for middleware" (PODS 2001 / JCSS 2003).  Here it is phrased as
an exact characterization; the optimality is over rules that share the visiting order
and choose only when to stop.
-/

noncomputable section

namespace TauGap.Adversary

open Finset
open scoped BigOperators

/-! ## Abstract setting -/

section Abstract

variable {X F : Type*}

/-- The fetched-view relation `A · · S` is an equivalence for every fetched set `S`. -/
structure IsFetchedView (A : X → X → F → Prop) : Prop where
  refl : ∀ K S, A K K S
  symm : ∀ {K K' S}, A K K' S → A K' K S
  trans : ∀ {K K' K'' S}, A K K' S → A K' K'' S → A K K'' S

/-- A sound summary-only stopping rule on the class `P`: its decision is invariant
under the fetched-view relation among instances of `P`, and when it stops the error
is at most `ε`. -/
structure SoundRule (P : X → Prop) (A : X → X → F → Prop) (err : X → F → ℝ) (ε : ℝ) where
  stop : X → F → Prop
  agree : ∀ K K' S, P K → P K' → stop K S → A K K' S → stop K' S
  sound : ∀ K S, P K → stop K S → err K S ≤ ε

/-- The twins of `K` at `S`: instances of `P` with the same fetched view. -/
def twins (P : X → Prop) (A : X → X → F → Prop) (K : X) (S : F) : Set X :=
  {K' | P K' ∧ A K K' S}

/-- **Twin supremum**: the worst error at `S` over the twins of `K`. -/
def twinSup (P : X → Prop) (A : X → X → F → Prop) (err : X → F → ℝ) (K : X) (S : F) :
    ℝ :=
  sSup ((fun K' => err K' S) '' twins P A K S)

variable {P : X → Prop} {A : X → X → F → Prop} {err : X → F → ℝ} {B ε : ℝ}

theorem twinSup_bddAbove (hB : ∀ K S, P K → err K S ≤ B) (K : X) (S : F) :
    BddAbove ((fun K' => err K' S) '' twins P A K S) := by
  refine ⟨B, ?_⟩
  rintro _ ⟨K', hK', rfl⟩
  exact hB K' S hK'.1

/-- Every twin's error is at most the twin supremum. -/
theorem err_le_twinSup (hB : ∀ K S, P K → err K S ≤ B) {K K' : X} {S : F} (hK' : P K')
    (hA : A K K' S) : err K' S ≤ twinSup P A err K S :=
  le_csSup (twinSup_bddAbove hB K S) ⟨K', ⟨hK', hA⟩, rfl⟩

/-- The instance's own error is at most its twin supremum. -/
theorem self_err_le_twinSup (hV : IsFetchedView A) (hB : ∀ K S, P K → err K S ≤ B)
    {K : X} {S : F} (hK : P K) : err K S ≤ twinSup P A err K S :=
  err_le_twinSup hB hK (hV.refl K S)

/-- The twin supremum is at most `c` if every twin's error is. -/
theorem twinSup_le_of (hV : IsFetchedView A) {K : X} {S : F} (hK : P K) {c : ℝ}
    (h : ∀ K', P K' → A K K' S → err K' S ≤ c) : twinSup P A err K S ≤ c := by
  refine csSup_le ⟨err K S, K, ⟨hK, hV.refl K S⟩, rfl⟩ ?_
  rintro _ ⟨K', hK', rfl⟩
  exact h K' hK'.1 hK'.2

/-- The twin supremum depends only on the fetched view. -/
theorem twinSup_congr (hV : IsFetchedView A) {K K' : X} {S : F} (hA : A K K' S) :
    twinSup P A err K S = twinSup P A err K' S := by
  have : twins P A K S = twins P A K' S := by
    ext K''
    exact ⟨fun h => ⟨h.1, hV.trans (hV.symm hA) h.2⟩, fun h => ⟨h.1, hV.trans hA h.2⟩⟩
  unfold twinSup
  rw [this]

/-- **The twin-supremum rule**: stop at `S` iff `twinSup K S ≤ ε`.  It is
view-invariant and sound whenever the error is bounded above on `P`. -/
def twinRule (P : X → Prop) (A : X → X → F → Prop) (err : X → F → ℝ) (ε : ℝ)
    (hV : IsFetchedView A) (hB : ∀ K S, P K → err K S ≤ B) : SoundRule P A err ε where
  stop K S := twinSup P A err K S ≤ ε
  agree K K' S _ _ h hA := by rwa [← twinSup_congr hV hA]
  sound K S hK h := (self_err_le_twinSup hV hB hK).trans h

/-- **Every sound rule that stops satisfies `twinSup ≤ ε`.**  No boundedness or
attainment is needed. -/
theorem twinSup_le_of_stop (hV : IsFetchedView A) (R : SoundRule P A err ε) {K : X}
    {S : F} (hK : P K) (hstop : R.stop K S) : twinSup P A err K S ≤ ε :=
  twinSup_le_of hV hK fun K' hK' hA => R.sound K' S hK' (R.agree K K' S hK hK' hstop hA)

/-- **Soundness characterization.**  For `K ∈ P`, some sound summary-only rule stops at
`S` on `K` iff `twinSup K S ≤ ε`. -/
theorem exists_rule_stop_iff (hV : IsFetchedView A) (hB : ∀ K S, P K → err K S ≤ B)
    {K : X} {S : F} (hK : P K) :
    (∃ R : SoundRule P A err ε, R.stop K S) ↔ twinSup P A err K S ≤ ε :=
  ⟨fun ⟨R, h⟩ => twinSup_le_of_stop hV R hK h, fun h => ⟨twinRule P A err ε hV hB, h⟩⟩

/-- **The twin supremum is the exact certifiable error**: the least `ε` for which some
sound rule (at level `ε`) stops at `S` on `K`. -/
theorem twinSup_eq_sInf_certifiable (hV : IsFetchedView A)
    (hB : ∀ K S, P K → err K S ≤ B) {K : X} {S : F} (hK : P K) :
    twinSup P A err K S = sInf {ε : ℝ | ∃ R : SoundRule P A err ε, R.stop K S} := by
  have : {ε : ℝ | ∃ R : SoundRule P A err ε, R.stop K S} = Set.Ici (twinSup P A err K S) := by
    ext ε
    exact exists_rule_stop_iff hV hB hK
  rw [this, csInf_Ici]

/-! ### Fixed visiting order -/

/-- Number of prefix steps after which the twin rule halts on `K` for the visiting
order `pre` (`0` if it never halts). -/
def twinStopIndex (P : X → Prop) (A : X → X → F → Prop) (err : X → F → ℝ) (ε : ℝ)
    (pre : ℕ → F) (K : X) : ℕ :=
  sInf {r : ℕ | twinSup P A err K (pre r) ≤ ε}

/-- **Instance optimality of the twin rule (fixed order).**  Any sound rule that stops
after `r` prefix steps on `K ∈ P` makes at least as many steps as the twin rule.  No
attainment hypothesis. -/
theorem twin_stop_instance_optimal (hV : IsFetchedView A) (R : SoundRule P A err ε)
    (pre : ℕ → F) {K : X} (hK : P K) {r : ℕ} (hstop : R.stop K (pre r)) :
    twinStopIndex P A err ε pre K ≤ r :=
  Nat.sInf_le (twinSup_le_of_stop hV R hK hstop)

/-- **The twin stop index is the earliest stop of any sound rule**:
`twinStopIndex = min {r | some sound rule stops at pre r on K}`. -/
theorem twinStopIndex_eq_sInf (hV : IsFetchedView A) (hB : ∀ K S, P K → err K S ≤ B)
    (pre : ℕ → F) {K : X} (hK : P K) :
    twinStopIndex P A err ε pre K =
      sInf {r : ℕ | ∃ R : SoundRule P A err ε, R.stop K (pre r)} := by
  unfold twinStopIndex
  congr 1
  ext r
  exact (exists_rule_stop_iff hV hB hK).symm

/-- **Soundness of the twin stop (fixed order).**  If some sound rule stops on some
prefix of `K ∈ P`, the twin rule halts, and its prefix has error at most `ε`. -/
theorem twin_stop_sound (hV : IsFetchedView A) (hB : ∀ K S, P K → err K S ≤ B)
    (pre : ℕ → F) {K : X} (hK : P K) (hhalts : ∃ (R : SoundRule P A err ε) (r : ℕ),
      R.stop K (pre r)) :
    twinSup P A err K (pre (twinStopIndex P A err ε pre K)) ≤ ε ∧
      err K (pre (twinStopIndex P A err ε pre K)) ≤ ε := by
  obtain ⟨R, r, hr⟩ := hhalts
  have hmem : twinSup P A err K (pre (twinStopIndex P A err ε pre K)) ≤ ε :=
    Nat.sInf_mem (s := {r : ℕ | twinSup P A err K (pre r) ≤ ε})
      ⟨r, twinSup_le_of_stop hV R hK hr⟩
  exact ⟨hmem, (self_err_le_twinSup hV hB hK).trans hmem⟩

end Abstract

/-! ## Total variation of a fetch is at most one -/

section TVBound

variable {n : ℕ}

private theorem tvDist_le_one_of {p q : Fin n → ℝ} (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hp1 : ∑ i, p i ≤ 1) (hq1 : ∑ i, q i ≤ 1) : tvDist p q ≤ 1 := by
  unfold tvDist
  have h : ∑ i, |p i - q i| ≤ ∑ i, (p i + q i) :=
    Finset.sum_le_sum fun i _ =>
      abs_sub_le_iff.mpr ⟨by linarith [hq i], by linarith [hp i]⟩
  rw [Finset.sum_add_distrib] at h
  linarith

/-- The TV between full softmax and a fetched sparse softmax is at most `1`. -/
theorem fetch_tv_le_one (s : Fin n → ℝ) (T : Finset (Fin n)) :
    tvDist (softmaxDist fun i => Real.exp (s i)) (sparseSoftmax s T) ≤ 1 := by
  have hZ : 0 ≤ ∑ j, Real.exp (s j) := Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
  refine tvDist_le_one_of (fun i => div_nonneg (Real.exp_pos _).le hZ) (fun i => ?_) ?_ ?_
  · unfold sparseSoftmax
    split_ifs
    · exact div_nonneg (Real.exp_pos _).le
        (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
    · exact le_refl 0
  · unfold softmaxDist
    rw [← Finset.sum_div]
    exact div_self_le_one _
  · rcases T.eq_empty_or_nonempty with hT | hT
    · have : ∀ i, sparseSoftmax s T i = 0 := fun i =>
        sparseSoftmax_of_not_mem (by simp [hT])
      simp [this]
    · rw [sparseSoftmax_sum hT]

end TVBound

/-! ## Block-sparse attention, arbitrary summary class -/

section Mass

open TauGap.MassStop

variable {n k d : ℕ} {q : Vec d} {b : Fin n → Fin k} {ε : ℝ} {P : (Fin n → Vec d) → Prop}

theorem agreeOnFetched_isFetchedView (b : Fin n → Fin k) :
    IsFetchedView (AgreeOnFetched (d := d) b) where
  refl _ _ _ _ := rfl
  symm h i hi := (h i hi).symm
  trans h h' i hi := (h i hi).trans (h' i hi)

theorem fetchError_le_one (q : Vec d) (b : Fin n → Fin k) (K : Fin n → Vec d)
    (S : Finset (Fin k)) : fetchError q b K S ≤ 1 :=
  fetch_tv_le_one _ _

/-- Twin supremum for block-sparse attention on the class `P`: the worst TV error at
`S` over key arrays of `P` that agree with `K` on the fetched blocks. -/
def massTwinSup (q : Vec d) (b : Fin n → Fin k) (P : (Fin n → Vec d) → Prop)
    (K : Fin n → Vec d) (S : Finset (Fin k)) : ℝ :=
  twinSup P (AgreeOnFetched b) (fetchError q b) K S

/-- A `MassRuleOn` is a `SoundRule`. -/
def _root_.TauGap.MassStop.MassRuleOn.toSoundRule (R : MassRuleOn q b ε P) :
    SoundRule P (AgreeOnFetched b) (fetchError q b) ε :=
  ⟨R.stop, R.agree, R.sound⟩

/-- A `SoundRule` for attention is a `MassRuleOn`. -/
def _root_.TauGap.Adversary.SoundRule.toMassRuleOn
    (R : SoundRule P (AgreeOnFetched b) (fetchError q b) ε) : MassRuleOn q b ε P :=
  ⟨R.stop, R.agree, R.sound⟩

/-- **The twin-supremum stop for attention** is a sound rule on every class `P`. -/
def massTwinRule (q : Vec d) (b : Fin n → Fin k) (ε : ℝ) (P : (Fin n → Vec d) → Prop) :
    MassRuleOn q b ε P :=
  (twinRule P (AgreeOnFetched b) (fetchError q b) ε (agreeOnFetched_isFetchedView b)
    (B := 1) fun K S _ => fetchError_le_one q b K S).toMassRuleOn

theorem massTwinRule_stop (K : Fin n → Vec d) (S : Finset (Fin k)) :
    (massTwinRule q b ε P).stop K S ↔ massTwinSup q b P K S ≤ ε := Iff.rfl

/-- **Soundness characterization for attention, arbitrary class `P`.**  For a key
array `K ∈ P`, some sound summary-only rule stops at `S` iff the worst TV error over
the fetched-agreeing twins in `P` is at most `ε`. -/
theorem massTwin_exists_rule_stop_iff {K : Fin n → Vec d} {S : Finset (Fin k)} (hK : P K) :
    (∃ R : MassRuleOn q b ε P, R.stop K S) ↔ massTwinSup q b P K S ≤ ε :=
  ⟨fun ⟨R, h⟩ => twinSup_le_of_stop (agreeOnFetched_isFetchedView b) R.toSoundRule hK h,
    fun h => ⟨massTwinRule q b ε P, h⟩⟩

/-- The attention twin supremum is the least certifiable TV error at `S` on `K`. -/
theorem massTwinSup_eq_sInf_certifiable {K : Fin n → Vec d} {S : Finset (Fin k)}
    (hK : P K) :
    massTwinSup q b P K S = sInf {ε : ℝ | ∃ R : MassRuleOn q b ε P, R.stop K S} := by
  have : {ε : ℝ | ∃ R : MassRuleOn q b ε P, R.stop K S} = Set.Ici (massTwinSup q b P K S) := by
    ext ε
    exact massTwin_exists_rule_stop_iff hK
  rw [this, csInf_Ici]

/-- Twin stop index for attention along the routing order `rank`. -/
def massTwinStopIndex (q : Vec d) (b : Fin n → Fin k) (ε : ℝ) (P : (Fin n → Vec d) → Prop)
    (rank : Fin k → ℕ) (K : Fin n → Vec d) : ℕ :=
  twinStopIndex P (AgreeOnFetched b) (fetchError q b) ε (prefixBlocks rank) K

/-- **Instance optimality of the twin stop for attention (fixed order, any class).**
Any rule sound on `P` that stops after `r` prefix steps on `K ∈ P` makes at least as
many steps as the twin-supremum stop.  No attainment hypothesis, and no nonemptiness
of the fetched token set. -/
theorem massTwin_prefix_instance_optimal (R : MassRuleOn q b ε P) (rank : Fin k → ℕ)
    {K : Fin n → Vec d} (hK : P K) {r : ℕ} (hstop : R.stop K (prefixBlocks rank r)) :
    massTwinStopIndex q b ε P rank K ≤ r :=
  twin_stop_instance_optimal (agreeOnFetched_isFetchedView b) R.toSoundRule _ hK hstop

/-- The twin stop index for attention is the earliest prefix at which any sound rule
stops. -/
theorem massTwinStopIndex_eq_sInf (rank : Fin k → ℕ) {K : Fin n → Vec d} (hK : P K) :
    massTwinStopIndex q b ε P rank K =
      sInf {r : ℕ | ∃ R : MassRuleOn q b ε P, R.stop K (prefixBlocks rank r)} := by
  unfold massTwinStopIndex twinStopIndex
  congr 1
  ext r
  exact (massTwin_exists_rule_stop_iff hK).symm

/-- **Closed form under attainment.**  If `U` is a sound and attained summary bound on
`P`, then for `K ∈ P` and a fetched set with some token, the twin supremum is
`U S / (Z_S + U S)`. -/
theorem massTwinSup_eq_safe {U : Finset (Fin k) → ℝ} (hU : BoundSound q b U P)
    (hatt : BoundAttained q b U P) {K : Fin n → Vec d} {S : Finset (Fin k)} (hK : P K)
    (hS : (tok b S).Nonempty) :
    massTwinSup q b P K S =
      U S / (fetchedMass (score q K) (tok b S) + U S) := by
  set Z := fetchedMass (score q K) (tok b S)
  have hZ : 0 < Z := fetchedMass_pos hS
  have herr : ∀ K', AgreeOnFetched b K K' S →
      fetchError q b K' S = unfetchedMass (score q K') (tok b S) /
        (Z + unfetchedMass (score q K') (tok b S)) := by
    intro K' hA
    unfold fetchError
    rw [sparse_fetch_tv_eq_unfetched_mass hS, ← fetchedMass_congr hA]
  obtain ⟨K₀, hK₀, hA₀, hm₀⟩ := hatt K S hK
  apply le_antisymm
  · refine twinSup_le_of (agreeOnFetched_isFetchedView b) hK fun K' hK' hA => ?_
    rw [herr K' hA]
    have hu0 := unfetchedMass_nonneg (score q K') (tok b S)
    have hu := hU K' S hK'
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    nlinarith
  · have h := err_le_twinSup (B := 1) (fun K S _ => fetchError_le_one q b K S) hK₀ hA₀
    rw [herr K₀ hA₀, hm₀] at h
    exact h

/-- Under soundness and attainment of `U`, the safe condition is exactly the twin
condition (for fetched sets with some token). -/
theorem safeAt_iff_massTwinSup_le {U : Finset (Fin k) → ℝ} (hU : BoundSound q b U P)
    (hatt : BoundAttained q b U P) {K : Fin n → Vec d} {S : Finset (Fin k)} (hK : P K)
    (hS : (tok b S).Nonempty) : SafeAt q b ε U K S ↔ massTwinSup q b P K S ≤ ε := by
  rw [massTwinSup_eq_safe hU hatt hK hS]
  rfl

/-- **Rederivation of `safe_prefix_mass_stop_instance_optimal` from the twin
characterization.**  Under attainment alone (no soundness of `U` needed), a sound rule
that stops at a prefix forces `twinSup ≤ ε` there, and the attained twin turns this
into the safe condition. -/
theorem safe_prefix_mass_stop_instance_optimal_via_twin {U : Finset (Fin k) → ℝ}
    (R : MassRuleOn q b ε P) (hatt : BoundAttained q b U P) (rank : Fin k → ℕ)
    {K : Fin n → Vec d} (hK : P K) {r : ℕ} (hS : (tok b (prefixBlocks rank r)).Nonempty)
    (hstop : R.stop K (prefixBlocks rank r)) :
    safeStopIndex q b ε U rank K ≤ r := by
  refine Nat.sInf_le ⟨hS, ?_⟩
  have htw := twinSup_le_of_stop (agreeOnFetched_isFetchedView b) R.toSoundRule hK hstop
  obtain ⟨K₀, hK₀, hA₀, hm₀⟩ := hatt K _ hK
  have h := (err_le_twinSup (B := 1) (fun K S _ => fetchError_le_one q b K S) hK₀ hA₀).trans
    htw
  unfold fetchError at h
  rw [sparse_fetch_tv_eq_unfetched_mass hS, hm₀, ← fetchedMass_congr hA₀] at h
  exact h

end Mass

/-! ## The price-of-certainty instance -/

section Price

open TauGap.MassPrice

variable {d k m : ℕ}

theorem agreeOn_isFetchedView : IsFetchedView (AgreeOn (d := d) (k := k) (m := m)) where
  refl _ _ _ _ := rfl
  symm h j hj := (h j hj).symm
  trans h h' j hj := (h j hj).trans (h' j hj)

theorem fetchTV_le_one (q : Vec d) (τ : ℝ) (D : Cache d k m) (S : Finset (Fin k)) :
    fetchTV q τ D S ≤ 1 :=
  fetch_tv_le_one _ _

/-- Twin supremum on the summary class `Consistent c ρ` (centroids, exact radii, count
`m`): worst fetch TV at `S` over consistent caches agreeing with `D` on `S`. -/
def priceTwinSup (q : Vec d) (τ : ℝ) (c : Fin k → Vec d) (ρ : Fin k → ℝ) (D : Cache d k m)
    (S : Finset (Fin k)) : ℝ :=
  twinSup (Consistent c ρ) AgreeOn (fetchTV q τ) D S

/-- A `Certificate` is a `SoundRule`. -/
def certToSoundRule {q : Vec d} {τ ε : ℝ} {c : Fin k → Vec d} {ρ : Fin k → ℝ}
    (C : Certificate q τ c ρ ε m) :
    SoundRule (Consistent (m := m) c ρ) AgreeOn (fetchTV (m := m) q τ) ε :=
  ⟨C.declare, fun D D' S hD hD' h hA => C.agree D D' S hD hD' hA h, C.sound⟩

/-- The twin-supremum certificate. -/
def priceTwinCertificate (q : Vec d) (τ : ℝ) (c : Fin k → Vec d) (ρ : Fin k → ℝ) (ε : ℝ)
    (m : ℕ) : Certificate q τ c ρ ε m where
  declare D S := priceTwinSup q τ c ρ D S ≤ ε
  agree D D' S hD hD' hA h :=
    (twinRule (Consistent c ρ) AgreeOn (fetchTV q τ) ε agreeOn_isFetchedView (B := 1)
      fun D S _ => fetchTV_le_one q τ D S).agree D D' S hD hD' h hA
  sound D S hD h :=
    (twinRule (Consistent c ρ) AgreeOn (fetchTV q τ) ε agreeOn_isFetchedView (B := 1)
      fun D S _ => fetchTV_le_one q τ D S).sound D S hD h

/-- **Price of certainty as an adversary value.**  For `k ≥ 2`, `m ≥ 1`, `q ≠ 0`,
`ρ ≥ 0`, `τ > 0`, on `baseCache q ρ` (all centroids `0`, all radii `ρ`) the twin
supremum at every proper fetched set `S ≠ univ` is at least
`1 / (2 + (k-2) exp (-2 ‖q‖ ρ / τ))`. -/
theorem price_twinThreshold_le_twinSup {q : Vec d} (hq : q ≠ 0) {ρ τ : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hρ : 0 ≤ ρ) (hτ : 0 < τ) {S : Finset (Fin k)} (hS : S ≠ univ) :
    twinThreshold k q ρ τ ≤
      priceTwinSup q τ (fun _ => 0) (fun _ => ρ) (baseCache (m := m) q ρ) S := by
  refine le_of_forall_lt fun ε hε => ?_
  by_contra h
  push_neg at h
  exact hS (mass_price_of_certainty hq hk hm hρ hτ hε
    (priceTwinCertificate q τ (fun _ => 0) (fun _ => ρ) ε m) h)

/-- **Mass price of certainty, twin form.**  Under the hypotheses of
`mass_price_of_certainty` (in particular `ε < 1 / (2 + (k-2) x)`), the twin supremum on
`baseCache` exceeds `ε` at every `S ≠ univ`. -/
theorem price_twinSup_gt {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) (hm : 0 < m)
    (hρ : 0 ≤ ρ) (hτ : 0 < τ) (hε : ε < twinThreshold k q ρ τ) {S : Finset (Fin k)}
    (hS : S ≠ univ) :
    ε < priceTwinSup q τ (fun _ => 0) (fun _ => ρ) (baseCache (m := m) q ρ) S :=
  hε.trans_le (price_twinThreshold_le_twinSup hq hk hm hρ hτ hS)

/-- **Connection.**  On any consistent cache `D` and fetched set `S`, "every sound
certificate that declares at `S` has `S = univ`" is equivalent to "`S = univ` or the
twin supremum at `S` exceeds `ε`".  Hence `mass_price_of_certainty` is exactly
`price_twinSup_gt`. -/
theorem price_of_certainty_iff_twinSup {q : Vec d} {τ ε : ℝ} {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} {D : Cache d k m} (hD : Consistent c ρ D) (S : Finset (Fin k)) :
    (∀ C : Certificate q τ c ρ ε m, C.declare D S → S = univ) ↔
      (S = univ ∨ ε < priceTwinSup q τ c ρ D S) := by
  constructor
  · intro h
    by_cases hS : S = univ
    · exact Or.inl hS
    · right
      by_contra hle
      push_neg at hle
      exact hS (h (priceTwinCertificate q τ c ρ ε m) hle)
  · rintro (hS | hlt) C hC
    · exact hS
    · exact absurd (twinSup_le_of_stop agreeOn_isFetchedView (certToSoundRule C) hD hC)
        (not_le.mpr hlt)

end Price

end TauGap.Adversary
