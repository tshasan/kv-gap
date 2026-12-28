import TauGap.AnyOutputPrice

/-!
# TauGap.RandomizedPrice

The price of certainty for **randomized** rules: on the twin instance, a rule whose
failure probability is at most `δ` must still read all `k` blocks with probability at
least `1 - (k + 1) δ`.

## Model

* A deterministic adaptive fetch-and-output rule (`AdaptiveRule`) stops on each instance
  `K` with fetched set `reads K` and output `out K`.  Adaptivity is the only constraint:
  if `K'` is in the class (same summaries) and agrees with `K` on the blocks the run on `K`
  fetched, the run on `K'` is the same run, so it fetches the same set and returns the same
  output.  Every adaptive decision procedure that chooses its next block (or stops) from
  the summaries and the keys fetched so far has this property.
* A randomized rule is a finite weighted family of deterministic adaptive rules: a finite
  seed type `Ω`, weights `w ω ≥ 0` with `∑ w = 1`, and a rule `R ω` for every seed.  The
  probability of an event `E` on seeds is `prob w E = ∑_{ω ∈ E} w ω`.
* Failure on a cache `D` is `TV(out D, fullSoftmax D) > ε`.

## Results

* `prob_le_sum_of_cover`, `yao_card_mul`, `yao_uniform` (abstract): if on every seed in
  an event `E` some member of a finite family of instances is failed, then
  `Pr[E] ≤ ∑_i Pr[fail on i] ≤ |s| · max_i Pr[fail on i]`; equivalently `Pr[E]` is at most
  `|s|` times the failure probability averaged over the uniform distribution on the family
  (Yao's minimax principle, in the direction used for lower bounds).
* `exists_fail_of_proper` (deterministic step): on the instance `baseCache`, with
  `ε < r*`, a deterministic adaptive rule that stops at a proper set fails on one of the
  `k + 1` caches of `priceFamily` (the instance, the `k - 1` twins moving one block `j ≠ 0`
  to the top key, and the twin with every block at the bottom key).
* `randomized_price_sum`: `Pr[reads ≠ univ on baseCache] ≤ ∑_{D ∈ priceFamily} Pr[fail on D]`.
* `randomized_price_of_certainty` (headline): if the failure probability is at most `δ`
  on each of the `k + 1` caches of the family, then
  `Pr[reads = univ on baseCache] ≥ 1 - (k + 1) δ`.
* `fails_of_not_read`, `randomized_block_read`: every block is sensitive (block `j ≠ 0`
  against the twin moving `j` up, block `0` against the all-bottom twin), so every block is
  read with probability at least `1 - 2δ` (Nisan's block-sensitivity argument).
* `randomized_expected_reads` (expectation form, non-vacuous for every `δ < 1/2`): the
  expected number of blocks read on `baseCache` is at least `k (1 - 2δ)`.

The hypothesis is only on the `k + 1` caches of the family, which is weaker than a
failure bound on every consistent cache.  The twin construction is the one of
`TauGap.AnyOutput.any_output_price`; the lifting to randomized rules is standard: Nisan's
block-sensitivity argument (Nisan, 1989; Buhrman and de Wolf, 2002) and Yao's principle
(Yao, 1977), as Fagin, Lotem and Naor use it for zero-error rules.
Tightness of the constant is not formalized here.
-/

namespace TauGap.RandomizedPrice

open Finset
open scoped BigOperators
open TauGap.MassPrice TauGap.AnyOutput

/-! ## Abstract model -/

section Abstract

variable {X F ι Ω : Type*}

/-- A deterministic adaptive fetch-and-output rule on the class `P` with fetched-view
relation `A`: `reads K` is the fetched set at which the run on `K` stops, `out K` its
output.  A run on `K'` in `P` that agrees with `K` on `reads K` is the same run. -/
structure AdaptiveRule (P : X → Prop) (A : X → X → F → Prop) (ι : Type*) where
  reads : X → F
  out : X → ι → ℝ
  agree : ∀ K K', P K → P K' → A K K' (reads K) → reads K' = reads K ∧ out K' = out K

/-- Probability of an event on a finite seed space with weights `w`. -/
noncomputable def prob [Fintype Ω] (w : Ω → ℝ) (E : Ω → Prop) : ℝ :=
  ∑ ω, (open Classical in if E ω then w ω else 0)

variable [Fintype Ω] {w : Ω → ℝ}

theorem prob_nonneg (hw : ∀ ω, 0 ≤ w ω) (E : Ω → Prop) : 0 ≤ prob w E := by
  unfold prob
  refine Finset.sum_nonneg fun ω _ => ?_
  split_ifs
  · exact hw ω
  · exact le_rfl

/-- Complement rule, for weights summing to `1`. -/
theorem prob_not (hw1 : ∑ ω, w ω = 1) (E : Ω → Prop) :
    prob w (fun ω => ¬ E ω) = 1 - prob w E := by
  unfold prob
  rw [← hw1, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun ω _ => ?_
  by_cases h : E ω <;> simp [h]

/-- **Union bound over a cover.**  If every seed in `E` lies in some `G i`, `i ∈ s`, then
`Pr[E] ≤ ∑_{i ∈ s} Pr[G i]`. -/
theorem prob_le_sum_of_cover (hw : ∀ ω, 0 ≤ w ω) {κ : Type*} (s : Finset κ)
    {E : Ω → Prop} {G : κ → Ω → Prop} (h : ∀ ω, E ω → ∃ i ∈ s, G i ω) :
    prob w E ≤ ∑ i ∈ s, prob w (G i) := by
  unfold prob
  rw [Finset.sum_comm]
  refine Finset.sum_le_sum fun ω _ => ?_
  have hnn : ∀ i ∈ s, (0 : ℝ) ≤ (open Classical in if G i ω then w ω else 0) := by
    intro i _
    split_ifs
    · exact hw ω
    · exact le_rfl
  by_cases hE : E ω
  · obtain ⟨i, hi, hG⟩ := h ω hE
    calc (open Classical in if E ω then w ω else 0) = w ω := if_pos hE
      _ = (open Classical in if G i ω then w ω else 0) := (if_pos hG).symm
      _ ≤ _ := Finset.single_le_sum hnn hi
  · calc (open Classical in if E ω then w ω else 0) = 0 := if_neg hE
      _ ≤ _ := Finset.sum_nonneg hnn

/-- **Yao-style bound, worst case form.**  If every seed in `E` fails some instance of a
family `s` and the failure probability on each instance is at most `δ`, then
`Pr[E] ≤ |s| δ`. -/
theorem yao_card_mul (hw : ∀ ω, 0 ≤ w ω) {κ : Type*} (s : Finset κ)
    {E : Ω → Prop} {G : κ → Ω → Prop} (h : ∀ ω, E ω → ∃ i ∈ s, G i ω) {δ : ℝ}
    (hδ : ∀ i ∈ s, prob w (G i) ≤ δ) :
    prob w E ≤ s.card * δ := by
  have := (prob_le_sum_of_cover hw s h).trans (Finset.sum_le_card_nsmul s _ δ hδ)
  simpa [nsmul_eq_mul] using this

/-- **Yao's principle, uniform form.**  If every seed in `E` fails some instance of a
nonempty family `s`, then `Pr[E]` is at most `|s|` times the failure probability
averaged over the uniform distribution on `s`. -/
theorem yao_uniform (hw : ∀ ω, 0 ≤ w ω) {κ : Type*} (s : Finset κ) (hs : s.Nonempty)
    {E : Ω → Prop} {G : κ → Ω → Prop} (h : ∀ ω, E ω → ∃ i ∈ s, G i ω) :
    prob w E ≤ s.card * ((∑ i ∈ s, prob w (G i)) / s.card) := by
  have hc : (s.card : ℝ) ≠ 0 := by exact_mod_cast hs.card_pos.ne'
  rw [mul_div_cancel₀ _ hc]
  exact prob_le_sum_of_cover hw s h

end Abstract

/-! ## The price instance -/

section Price

variable {d k m : ℕ}

/-- Deterministic adaptive rules on caches with centroids `0` and exact radii `ρ`, viewing
the keys of the fetched blocks. -/
abbrev InstRule (k m d : ℕ) (ρ : ℝ) :=
  AdaptiveRule (Consistent (m := m) (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ)) AgreeOn
    (Fin (k * m))

/-- The `k + 1` caches of the twin family: `none` is `baseCache` (block `0` at the top key,
the others at the bottom key); `some j` with `j ≠ 0` moves block `j` to the top key;
`some 0` puts every block at the bottom key. -/
noncomputable def priceFamily (q : Vec d) (ρ : ℝ) : Option (Fin k) → Cache d k m
  | none => baseCache q ρ
  | some j => if j.val = 0 then signCache q ρ (fun _ => False)
      else signCache q ρ (fun i => i.val = 0 ∨ i = j)

/-- The family has `k + 1` members. -/
theorem card_family : (univ : Finset (Option (Fin k))).card = k + 1 := by
  simp

/-- Failure of a deterministic rule on a cache: TV error above `ε`. -/
def Fails (q : Vec d) (τ ε : ℝ) {ρ : ℝ} (R : InstRule k m d ρ) (D : Cache d k m) : Prop :=
  ε < tvDist (R.out D) (fullSoftmax q τ D)

/-- Two consistent caches that agree on the blocks the run on `K` read, and whose full
softmaxes are more than `2 ε` apart in TV, cannot both be served within `ε`. -/
theorem fails_or_fails {q : Vec d} {ρ τ ε : ℝ} (R : InstRule k m d ρ) {K K' : Cache d k m}
    (hK : Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) K)
    (hK' : Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) K')
    (hA : AgreeOn K K' (R.reads K))
    (hgap : 2 * ε < tvDist (fullSoftmax q τ K) (fullSoftmax q τ K')) :
    Fails q τ ε R K ∨ Fails q τ ε R K' := by
  by_contra h
  push_neg at h
  obtain ⟨h1, h2⟩ := h
  unfold Fails at h1 h2
  have hout := (R.agree K K' hK hK' hA).2
  rw [hout] at h2
  have := tvDist_triangle (fullSoftmax q τ K) (R.out K) (fullSoftmax q τ K')
  rw [tvDist_comm (fullSoftmax q τ K) (R.out K)] at this
  linarith

/-- **Deterministic step.**  On the instance, with `ε < r*`, a deterministic adaptive rule
whose run on `baseCache` stops at a proper set fails on some cache of `priceFamily`. -/
theorem exists_fail_of_proper {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) (hm : 0 < m)
    (hρ : 0 ≤ ρ) (hε : ε < radiusThreshold k q ρ τ) (R : InstRule k m d ρ)
    (hS : R.reads (baseCache q ρ) ≠ univ) :
    ∃ o : Option (Fin k), Fails q τ ε R (priceFamily q ρ o) := by
  have hbase : Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ)
      (baseCache (m := m) q ρ) :=
    signCache_consistent (m := m) hq hρ hm (fun j : Fin k => j.val = 0)
  set S := R.reads (baseCache q ρ) with hSdef
  set a : Fin k := ⟨0, by omega⟩
  by_cases h0 : a ∈ S
  · obtain ⟨j, hj⟩ : ∃ j, j ∉ S := by
      by_contra h
      push_neg at h
      exact hS (Finset.eq_univ_iff_forall.mpr h)
    have hjv : j.val ≠ 0 := fun h => hj (by
      have : j = a := Fin.ext h
      rw [this]; exact h0)
    have hagree : AgreeOn (baseCache (m := m) q ρ)
        (signCache (m := m) q ρ fun i => i.val = 0 ∨ i = j) S := by
      intro i hi
      have hij : i ≠ j := fun h => hj (h ▸ hi)
      funext t
      simp [baseCache, signCache, hij]
    have hgap := two_radius_le_tv_twin (m := m) hq ρ τ hk hm hjv
    rcases fails_or_fails (q := q) (τ := τ) (ε := ε) R hbase (signCache_consistent hq hρ hm _) hagree
        (by linarith) with h | h
    · exact ⟨none, h⟩
    · refine ⟨some j, ?_⟩
      simpa [priceFamily, hjv] using h
  · have hagree : AgreeOn (baseCache (m := m) q ρ)
        (signCache (m := m) q ρ fun _ : Fin k => False) S := by
      intro i hi
      have hi0 : ¬ i.val = 0 := fun h => h0 (by
        have : i = a := Fin.ext h
        rw [← this]; exact hi)
      funext t
      simp [baseCache, signCache, hi0]
    have hgap := two_radius_le_tv_allBottom (m := m) hq ρ τ hk hm
    rcases fails_or_fails (q := q) (τ := τ) (ε := ε) R hbase (signCache_consistent hq hρ hm _) hagree
        (by linarith) with h | h
    · exact ⟨none, h⟩
    · refine ⟨some a, ?_⟩
      simpa [priceFamily, a] using h

variable {Ω : Type*} [Fintype Ω]

/-- **Sum form.**  For any randomized rule (finite seed space, nonnegative weights, a
deterministic adaptive rule per seed) and `ε < r*`, the probability that the run on
`baseCache` stops at a proper set is at most the sum, over the `k + 1` caches of
`priceFamily`, of the failure probabilities. -/
theorem randomized_price_sum {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) (hm : 0 < m)
    (hρ : 0 ≤ ρ) (hε : ε < radiusThreshold k q ρ τ) {w : Ω → ℝ} (hw : ∀ ω, 0 ≤ w ω)
    (R : Ω → InstRule k m d ρ) :
    prob w (fun ω => (R ω).reads (baseCache q ρ) ≠ univ) ≤
      ∑ o, prob w (fun ω => Fails q τ ε (R ω) (priceFamily q ρ o)) :=
  prob_le_sum_of_cover hw univ fun ω hω => by
    obtain ⟨o, ho⟩ := exists_fail_of_proper hq hk hm hρ hε (R ω) hω
    exact ⟨o, mem_univ _, ho⟩

/-- **Randomized price of certainty.**  Let `k ≥ 2` blocks of `m ≥ 1` keys share the
summary (centroid `0`, exact radius `ρ ≥ 0`), `q ≠ 0`, and `ε < r*` (the any-output
threshold `radiusThreshold`).  Let a randomized rule be a finite family of deterministic
adaptive fetch-and-output rules `R ω` with weights `w ω ≥ 0`, `∑ w = 1`.  If on each of
the `k + 1` caches of `priceFamily` the rule's TV error exceeds `ε` with probability at
most `δ`, then on `baseCache` it reads all `k` blocks with probability at least
`1 - (k + 1) δ`. -/
theorem randomized_price_of_certainty {q : Vec d} (hq : q ≠ 0) {ρ τ ε δ : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hρ : 0 ≤ ρ) (hε : ε < radiusThreshold k q ρ τ) {w : Ω → ℝ}
    (hw : ∀ ω, 0 ≤ w ω) (hw1 : ∑ ω, w ω = 1) (R : Ω → InstRule k m d ρ)
    (hδ : ∀ o, prob w (fun ω => Fails q τ ε (R ω) (priceFamily q ρ o)) ≤ δ) :
    1 - ((k : ℝ) + 1) * δ ≤ prob w (fun ω => (R ω).reads (baseCache q ρ) = univ) := by
  have h := yao_card_mul hw univ
    (E := fun ω => (R ω).reads (baseCache q ρ) ≠ univ)
    (fun ω hω => by
      obtain ⟨o, ho⟩ := exists_fail_of_proper hq hk hm hρ hε (R ω) hω
      exact ⟨o, mem_univ _, ho⟩) (fun o _ => hδ o)
  rw [prob_not hw1, card_family] at h
  push_cast at h
  linarith

/-- **Each block is sensitive.**  A deterministic adaptive rule whose run on `baseCache`
does not read block `j` fails on `baseCache` or on the twin `priceFamily (some j)`, which
differs from `baseCache` only on block `j`. -/
theorem fails_of_not_read {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) (hm : 0 < m)
    (hρ : 0 ≤ ρ) (hε : ε < radiusThreshold k q ρ τ) (R : InstRule k m d ρ) {j : Fin k}
    (hj : j ∉ R.reads (baseCache q ρ)) :
    Fails q τ ε R (priceFamily q ρ none) ∨ Fails q τ ε R (priceFamily q ρ (some j)) := by
  have hbase : Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ)
      (baseCache (m := m) q ρ) :=
    signCache_consistent (m := m) hq hρ hm (fun j : Fin k => j.val = 0)
  by_cases hjv : j.val = 0
  · have hagree : AgreeOn (baseCache (m := m) q ρ)
        (signCache (m := m) q ρ fun _ : Fin k => False) (R.reads (baseCache q ρ)) := by
      intro i hi
      have hi0 : ¬ i.val = 0 := fun h => hj (by
        have : i = j := Fin.ext (h.trans hjv.symm)
        rw [← this]; exact hi)
      funext t
      simp [baseCache, signCache, hi0]
    have hgap := two_radius_le_tv_allBottom (m := m) hq ρ τ hk hm
    have := fails_or_fails (q := q) (τ := τ) (ε := ε) R hbase
      (signCache_consistent hq hρ hm _) hagree (by linarith)
    simpa [priceFamily, hjv] using this
  · have hagree : AgreeOn (baseCache (m := m) q ρ)
        (signCache (m := m) q ρ fun i => i.val = 0 ∨ i = j) (R.reads (baseCache q ρ)) := by
      intro i hi
      have hij : i ≠ j := fun h => hj (h ▸ hi)
      funext t
      simp [baseCache, signCache, hij]
    have hgap := two_radius_le_tv_twin (m := m) hq ρ τ hk hm hjv
    have := fails_or_fails (q := q) (τ := τ) (ε := ε) R hbase
      (signCache_consistent hq hρ hm _) hagree (by linarith)
    simpa [priceFamily, hjv] using this

/-- **Every block is read with probability at least `1 - 2δ`** (Nisan's block-sensitivity
argument).  Under the hypotheses of `randomized_price_of_certainty`, for every block `j`
the run on `baseCache` reads `j` with probability at least `1 - 2δ`. -/
theorem randomized_block_read {q : Vec d} (hq : q ≠ 0) {ρ τ ε δ : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hρ : 0 ≤ ρ) (hε : ε < radiusThreshold k q ρ τ) {w : Ω → ℝ}
    (hw : ∀ ω, 0 ≤ w ω) (hw1 : ∑ ω, w ω = 1) (R : Ω → InstRule k m d ρ)
    (hδ : ∀ o, prob w (fun ω => Fails q τ ε (R ω) (priceFamily q ρ o)) ≤ δ) (j : Fin k) :
    1 - 2 * δ ≤ prob w (fun ω => j ∈ (R ω).reads (baseCache q ρ)) := by
  have h := yao_card_mul hw ({none, some j} : Finset (Option (Fin k)))
    (E := fun ω => j ∉ (R ω).reads (baseCache q ρ))
    (G := fun o ω => Fails q τ ε (R ω) (priceFamily q ρ o))
    (fun ω hω => by
      rcases fails_of_not_read hq hk hm hρ hε (R ω) hω with h | h
      · exact ⟨none, by simp, h⟩
      · exact ⟨some j, by simp, h⟩) (fun o _ => hδ o)
  rw [prob_not hw1] at h
  have hc : (({none, some j} : Finset (Option (Fin k))).card : ℝ) = 2 := by simp
  rw [hc] at h
  linarith

/-- **Expected reads** (headline expectation form).  Under the hypotheses of
`randomized_price_of_certainty`, the expected number of blocks the rule reads on
`baseCache` is at least `k (1 - 2δ)`. -/
theorem randomized_expected_reads {q : Vec d} (hq : q ≠ 0) {ρ τ ε δ : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hρ : 0 ≤ ρ) (hε : ε < radiusThreshold k q ρ τ) {w : Ω → ℝ}
    (hw : ∀ ω, 0 ≤ w ω) (hw1 : ∑ ω, w ω = 1) (R : Ω → InstRule k m d ρ)
    (hδ : ∀ o, prob w (fun ω => Fails q τ ε (R ω) (priceFamily q ρ o)) ≤ δ) :
    (k : ℝ) * (1 - 2 * δ) ≤ ∑ ω, w ω * ((R ω).reads (baseCache q ρ)).card := by
  classical
  have key : ∀ ω, w ω * (((R ω).reads (baseCache q ρ)).card : ℝ) =
      ∑ j : Fin k, (if j ∈ (R ω).reads (baseCache q ρ) then w ω else 0) := by
    intro ω
    rw [Finset.sum_ite_mem, Finset.univ_inter, Finset.sum_const, nsmul_eq_mul, mul_comm]
  simp_rw [key]
  rw [Finset.sum_comm]
  have hb := fun j => randomized_block_read hq hk hm hρ hε hw hw1 R hδ j
  unfold prob at hb
  calc (k : ℝ) * (1 - 2 * δ) = ∑ _j : Fin k, (1 - 2 * δ) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    _ ≤ _ := Finset.sum_le_sum fun j _ => by
      refine (hb j).trans (le_of_eq ?_)
      exact Finset.sum_congr rfl fun ω _ => by
        by_cases h : j ∈ (R ω).reads (baseCache q ρ) <;> simp [h]

end Price

end TauGap.RandomizedPrice
