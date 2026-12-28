import TauGap.AdaptiveFetch

/-!
# TauGap.OnlineSoftmax

The sparse-fetch certificate of `TauGap.AdaptiveFetch` can be checked inside a
FlashAttention-2 style tiled loop, from the running online-softmax state alone.

**Model (real-number semantics, no floating point).**  Keys are processed in tiles
`T_1, …, T_j` (finite sets of key indices, pairwise disjoint, in any order).  The
state is a running max `m`, a running rescaled sum `l` and a running unnormalized
output `o`, updated by the standard online-softmax rule (Milakov and Gimelshein,
2018; FlashAttention, Dao et al. 2022; FlashAttention-2, Dao 2023)

  `m' = max m (max_{i ∈ T} s i)`,
  `l' = exp (m - m') * l + ∑_{i ∈ T} exp (s i - m')`,
  `o' = exp (m - m') • o + ∑_{i ∈ T} exp (s i - m') • v i`.

The loop starts from `l = 0`, `o = 0` and an arbitrary real `m₀` (a kernel uses
`m₀ = -∞`; in real arithmetic any start value is correct, it only fixes the scale).
An empty tile leaves `m` unchanged.

**Results.**

* `online_invariant`: after any list of pairwise-disjoint tiles with union `S`,
  `l = exp (-m) * fetchedMass s S` and `o = exp (-m) • ∑_{i ∈ S} exp (s i) • v i`,
  and every processed score satisfies `s i ≤ m` (all exponents are `≤ 0`).
* `online_output_eq_sparse`: for nonempty `S`, `l⁻¹ • o` is the sparse attention output
  `∑ i, sparseSoftmax s S i • v i`; `online_order_independent` records that the output
  and `l * exp m` depend only on the union of the tiles, not their order or split.
* `online_stop_test_iff`, `online_stop_tv`, `online_stop_output`: for an upper bound
  `U` on the unfetched mass (e.g. a ball or box summary bound from `AdaptiveFetch`)
  and `0 ≤ ε < 1`, the test `U * exp (-m) ≤ ε / (1 - ε) * l`, which reads only `m`,
  `l`, `U` and `ε`, is equivalent to `U / (Z_S + U) ≤ ε` and therefore, through
  `sparse_fetch_tv_le_mass_bound` and `sparse_fetch_output_bound`, implies
  `TV(p, p_S) ≤ ε` and `‖o_full - l⁻¹ • o‖ ≤ ε * D_U`.
* `online_l_pos_iff`, `online_empty`: `0 < l` holds exactly when some key was
  processed; if the union is empty then `l = 0` and `o = 0`, and the output `o / l` is
  undefined (Lean's `0⁻¹ = 0` convention gives `0`, which carries no meaning).  Every
  output and stopping theorem therefore assumes `S.Nonempty` explicitly.  Observation,
  not a claim proved here: real kernels in this fully-masked situation compute with
  `m = -∞`, producing NaN outputs or an infinite log-sum-exp, and such edge-case bugs
  have been reported by formal-verification work on attention kernels (TensorLean).

Related work: TorchLean (arXiv 2602.22631) proves at specification level that tiled
online softmax equals scaled-dot-product attention; the invariant here is the same
classical fact, restated in the vocabulary of `AdaptiveFetch`.  The contribution of
this file is the stopping test on the online state.
-/

namespace TauGap

open Finset
open scoped BigOperators

section OnlineSoftmax

variable {n dv : ℕ}

/-- Online-softmax state: running max `m`, running rescaled sum `l`, running
unnormalized output `o`. -/
structure OnlineState (dv : ℕ) where
  /-- running max -/
  m : ℝ
  /-- running rescaled sum `∑ exp (s i - m)` -/
  l : ℝ
  /-- running unnormalized output `∑ exp (s i - m) • v i` -/
  o : EuclideanSpace ℝ (Fin dv)

/-- New running max after a tile: `max m (max_{i ∈ T} s i)`, or `m` for an empty tile. -/
noncomputable def tileMax (s : Fin n → ℝ) (m : ℝ) (T : Finset (Fin n)) : ℝ :=
  if h : T.Nonempty then max m (T.sup' h s) else m

/-- One FlashAttention-2 style online-softmax update with tile `T`. -/
noncomputable def onlineStep (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (st : OnlineState dv) (T : Finset (Fin n)) : OnlineState dv :=
  { m := tileMax s st.m T
    l := Real.exp (st.m - tileMax s st.m T) * st.l +
      ∑ i ∈ T, Real.exp (s i - tileMax s st.m T)
    o := Real.exp (st.m - tileMax s st.m T) • st.o +
      ∑ i ∈ T, Real.exp (s i - tileMax s st.m T) • v i }

/-- Initial state: no keys processed, arbitrary real start value `m₀` for the max. -/
def onlineInit (m₀ : ℝ) : OnlineState dv := ⟨m₀, 0, 0⟩

/-- State after processing the tiles in list order. -/
noncomputable def onlineRun (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (m₀ : ℝ) (tiles : List (Finset (Fin n))) : OnlineState dv :=
  tiles.foldl (onlineStep s v) (onlineInit m₀)

/-- Union of the processed tiles. -/
def tileUnion (tiles : List (Finset (Fin n))) : Finset (Fin n) :=
  tiles.foldr (· ∪ ·) ∅

/-- The online-softmax invariant for a processed key set `A`. -/
def OnlineInv (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (A : Finset (Fin n)) (st : OnlineState dv) : Prop :=
  st.l = Real.exp (-st.m) * fetchedMass s A ∧
    st.o = Real.exp (-st.m) • ∑ i ∈ A, Real.exp (s i) • v i ∧
    ∀ i ∈ A, s i ≤ st.m

private theorem le_tileMax (s : Fin n → ℝ) (m : ℝ) (T : Finset (Fin n)) :
    m ≤ tileMax s m T := by
  unfold tileMax
  split_ifs with h
  · exact le_max_left _ _
  · exact le_rfl

private theorem score_le_tileMax (s : Fin n → ℝ) (m : ℝ) {T : Finset (Fin n)}
    {i : Fin n} (hi : i ∈ T) : s i ≤ tileMax s m T := by
  unfold tileMax
  rw [dif_pos ⟨i, hi⟩]
  exact le_trans (Finset.le_sup' s hi) (le_max_right _ _)

private theorem onlineInv_init (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (m₀ : ℝ) : OnlineInv s v ∅ (onlineInit m₀ : OnlineState dv) := by
  refine ⟨?_, ?_, ?_⟩
  · simp [onlineInit, fetchedMass]
  · simp [onlineInit]
  · simp

private theorem onlineInv_step {s : Fin n → ℝ} {v : Fin n → EuclideanSpace ℝ (Fin dv)}
    {A T : Finset (Fin n)} {st : OnlineState dv} (hinv : OnlineInv s v A st)
    (hdisj : Disjoint A T) : OnlineInv s v (A ∪ T) (onlineStep s v st T) := by
  obtain ⟨hl, ho, hle⟩ := hinv
  set m' := tileMax s st.m T with hm'
  have hmm' : st.m ≤ m' := le_tileMax s st.m T
  have hscale : Real.exp (st.m - m') * Real.exp (-st.m) = Real.exp (-m') := by
    rw [← Real.exp_add]; ring_nf
  have hsplit : ∀ i, Real.exp (s i - m') = Real.exp (-m') * Real.exp (s i) := by
    intro i; rw [← Real.exp_add]; ring_nf
  refine ⟨?_, ?_, ?_⟩
  · show Real.exp (st.m - m') * st.l + ∑ i ∈ T, Real.exp (s i - m') =
      Real.exp (-m') * fetchedMass s (A ∪ T)
    rw [hl, ← mul_assoc, hscale]
    unfold fetchedMass
    rw [Finset.sum_union hdisj]
    simp only [hsplit, mul_add, Finset.mul_sum]
  · show Real.exp (st.m - m') • st.o + ∑ i ∈ T, Real.exp (s i - m') • v i =
      Real.exp (-m') • ∑ i ∈ A ∪ T, Real.exp (s i) • v i
    rw [ho, smul_smul, hscale, Finset.sum_union hdisj, smul_add, Finset.smul_sum]
    congr 1
    rw [Finset.smul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [hsplit, smul_smul]
  · intro i hi
    show s i ≤ m'
    rcases Finset.mem_union.mp hi with hA | hT
    · exact le_trans (hle i hA) hmm'
    · exact score_le_tileMax s st.m hT

private theorem onlineInv_foldl {s : Fin n → ℝ} {v : Fin n → EuclideanSpace ℝ (Fin dv)} :
    ∀ (tiles : List (Finset (Fin n))) (A : Finset (Fin n)) (st : OnlineState dv),
      OnlineInv s v A st → tiles.Pairwise Disjoint → (∀ T ∈ tiles, Disjoint A T) →
        OnlineInv s v (A ∪ tileUnion tiles) (tiles.foldl (onlineStep s v) st)
  | [], A, st, hinv, _, _ => by simpa [tileUnion] using hinv
  | T :: Ts, A, st, hinv, hpw, hA => by
    rw [List.pairwise_cons] at hpw
    have hAT : Disjoint A T := hA T (List.mem_cons_self ..)
    have hrest : ∀ T' ∈ Ts, Disjoint (A ∪ T) T' := by
      intro T' hT'
      exact Finset.disjoint_union_left.mpr
        ⟨hA T' (List.mem_cons_of_mem _ hT'), hpw.1 T' hT'⟩
    have h := onlineInv_foldl Ts (A ∪ T) (onlineStep s v st T)
      (onlineInv_step hinv hAT) hpw.2 hrest
    have hu : A ∪ tileUnion (T :: Ts) = A ∪ T ∪ tileUnion Ts := by
      simp [tileUnion, Finset.union_assoc]
    rw [hu, List.foldl_cons]
    exact h

/-- **Online-softmax invariant.**  After processing any list of pairwise-disjoint tiles
with union `S`, in any order and from any start value `m₀`:
`l = exp (-m) * fetchedMass s S`, `o = exp (-m) • ∑_{i ∈ S} exp (s i) • v i`, and
`s i ≤ m` for every `i ∈ S`.  This is the classical correctness argument for online
softmax (Milakov and Gimelshein 2018; Dao et al. 2022). -/
theorem online_invariant (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (m₀ : ℝ) {tiles : List (Finset (Fin n))} (hpw : tiles.Pairwise Disjoint) :
    OnlineInv s v (tileUnion tiles) (onlineRun s v m₀ tiles) := by
  have h := onlineInv_foldl (s := s) (v := v) tiles ∅ (onlineInit m₀)
    (onlineInv_init s v m₀) hpw (fun T _ => Finset.disjoint_empty_left T)
  simpa [onlineRun] using h

/-- The running sum recovers the fetched mass: `l * exp m = Z_S`, i.e.
`m + log l` is the log-sum-exp of the processed scores. -/
theorem online_l_mul_exp (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (m₀ : ℝ) {tiles : List (Finset (Fin n))} (hpw : tiles.Pairwise Disjoint) :
    (onlineRun s v m₀ tiles).l * Real.exp (onlineRun s v m₀ tiles).m =
      fetchedMass s (tileUnion tiles) := by
  rw [(online_invariant s v m₀ hpw).1, mul_comm, ← mul_assoc, ← Real.exp_add]
  simp

/-- `0 < l` exactly when some key has been processed. -/
theorem online_l_pos_iff (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (m₀ : ℝ) {tiles : List (Finset (Fin n))} (hpw : tiles.Pairwise Disjoint) :
    0 < (onlineRun s v m₀ tiles).l ↔ (tileUnion tiles).Nonempty := by
  rw [(online_invariant s v m₀ hpw).1]
  constructor
  · intro h
    by_contra hne
    rw [Finset.not_nonempty_iff_eq_empty] at hne
    simp [hne, fetchedMass] at h
  · intro h
    exact mul_pos (Real.exp_pos _) (fetchedMass_pos h)

/-- **Empty / fully-masked case.**  If no key has been processed (the union of the
tiles is empty, e.g. every key is masked), then `l = 0` and `o = 0`, so the output
`o / l` is undefined; the theorems below assume `S.Nonempty` for this reason. -/
theorem online_empty (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (m₀ : ℝ) {tiles : List (Finset (Fin n))} (hpw : tiles.Pairwise Disjoint)
    (hS : tileUnion tiles = ∅) :
    (onlineRun s v m₀ tiles).l = 0 ∧ (onlineRun s v m₀ tiles).o = 0 := by
  obtain ⟨hl, ho, _⟩ := online_invariant s v m₀ hpw
  rw [hS] at hl ho
  exact ⟨by simp [hl, fetchedMass], by simp [ho]⟩

/-- **Online output equals sparse attention.**  For a nonempty processed set `S`, the
normalized online output `l⁻¹ • o` is the sparse-fetch attention output over `S`. -/
theorem online_output_eq_sparse (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (m₀ : ℝ) {tiles : List (Finset (Fin n))} (hpw : tiles.Pairwise Disjoint)
    (hS : (tileUnion tiles).Nonempty) :
    (onlineRun s v m₀ tiles).l⁻¹ • (onlineRun s v m₀ tiles).o =
      ∑ i, sparseSoftmax s (tileUnion tiles) i • v i := by
  obtain ⟨hl, ho, _⟩ := online_invariant s v m₀ hpw
  set S := tileUnion tiles
  set st := onlineRun s v m₀ tiles
  have hZ : 0 < fetchedMass s S := fetchedMass_pos hS
  have hE : 0 < Real.exp (-st.m) := Real.exp_pos _
  rw [hl, ho, smul_smul]
  have hc : (Real.exp (-st.m) * fetchedMass s S)⁻¹ * Real.exp (-st.m) =
      (fetchedMass s S)⁻¹ := by
    field_simp
  rw [hc, Finset.smul_sum]
  have hsp : ∀ i, sparseSoftmax s S i • v i =
      if i ∈ S then (fetchedMass s S)⁻¹ • (Real.exp (s i) • v i) else 0 := by
    intro i
    by_cases hi : i ∈ S
    · rw [if_pos hi, sparseSoftmax_of_mem hi, smul_smul, div_eq_inv_mul]
    · rw [if_neg hi, sparseSoftmax_of_not_mem hi, zero_smul]
  simp only [hsp]
  rw [Finset.sum_ite_mem, Finset.univ_inter]

/-- **Order independence.**  Two tilings (any order, any split into tiles) with the same
union give the same normalized output and the same `l * exp m`. -/
theorem online_order_independent (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (m₀ m₁ : ℝ) {t₀ t₁ : List (Finset (Fin n))} (h₀ : t₀.Pairwise Disjoint)
    (h₁ : t₁.Pairwise Disjoint) (hU : tileUnion t₀ = tileUnion t₁)
    (hS : (tileUnion t₀).Nonempty) :
    (onlineRun s v m₀ t₀).l⁻¹ • (onlineRun s v m₀ t₀).o =
        (onlineRun s v m₁ t₁).l⁻¹ • (onlineRun s v m₁ t₁).o ∧
      (onlineRun s v m₀ t₀).l * Real.exp (onlineRun s v m₀ t₀).m =
        (onlineRun s v m₁ t₁).l * Real.exp (onlineRun s v m₁ t₁).m := by
  refine ⟨?_, ?_⟩
  · rw [online_output_eq_sparse s v m₀ h₀ hS,
      online_output_eq_sparse s v m₁ h₁ (hU ▸ hS), hU]
  · rw [online_l_mul_exp s v m₀ h₀, online_l_mul_exp s v m₁ h₁, hU]

/-- The stopping test on the online state: `U * exp (-m) ≤ ε / (1 - ε) * l`.  It reads
only the running max `m`, the running sum `l`, the unfetched-mass bound `U` and the
target `ε`. -/
def onlineStopTest (st : OnlineState dv) (U ε : ℝ) : Prop :=
  U * Real.exp (-st.m) ≤ ε / (1 - ε) * st.l

/-- **The online stop test is exactly the sparse-fetch certificate.**  For nonempty `S`,
`0 ≤ U` and `0 ≤ ε < 1`, the test on the state holds iff `U / (Z_S + U) ≤ ε`. -/
theorem online_stop_test_iff (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (m₀ : ℝ) {tiles : List (Finset (Fin n))} (hpw : tiles.Pairwise Disjoint)
    (hS : (tileUnion tiles).Nonempty) {U ε : ℝ} (hU : 0 ≤ U) (hε1 : ε < 1) :
    onlineStopTest (onlineRun s v m₀ tiles) U ε ↔
      U / (fetchedMass s (tileUnion tiles) + U) ≤ ε := by
  obtain ⟨hl, _, _⟩ := online_invariant s v m₀ hpw
  unfold onlineStopTest
  set Z := fetchedMass s (tileUnion tiles)
  set E := Real.exp (-(onlineRun s v m₀ tiles).m)
  have hZ : 0 < Z := fetchedMass_pos hS
  have hE : 0 < E := Real.exp_pos _
  have h1e : 0 < 1 - ε := by linarith
  rw [hl, div_le_iff₀ (by linarith), div_mul_eq_mul_div, le_div_iff₀ h1e]
  constructor
  · intro h
    have h' : (U * (1 - ε)) * E ≤ (ε * Z) * E := by nlinarith
    have := le_of_mul_le_mul_right h' hE
    nlinarith
  · intro h
    have h' : U * (1 - ε) ≤ ε * Z := by nlinarith
    nlinarith

/-- **Online stopping certificate (total variation).**  If `U` bounds the unfetched mass
(for example a ball or box summary bound from `AdaptiveFetch`), `0 ≤ ε < 1`, the
processed set is nonempty and the online test `U * exp (-m) ≤ ε / (1 - ε) * l` holds,
then the sparse softmax over the processed set is within total variation `ε` of the
full softmax.  Proved via `sparse_fetch_tv_le_mass_bound`. -/
theorem online_stop_tv (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (m₀ : ℝ) {tiles : List (Finset (Fin n))} (hpw : tiles.Pairwise Disjoint)
    (hS : (tileUnion tiles).Nonempty) {U ε : ℝ} (hU : 0 ≤ U)
    (hU_le : unfetchedMass s (tileUnion tiles) ≤ U) (hε1 : ε < 1)
    (htest : onlineStopTest (onlineRun s v m₀ tiles) U ε) :
    tvDist (softmaxDist fun i => Real.exp (s i)) (sparseSoftmax s (tileUnion tiles)) ≤ ε :=
  le_trans (sparse_fetch_tv_le_mass_bound hS hU hU_le)
    ((online_stop_test_iff s v m₀ hpw hS hU hε1).mp htest)

/-- **Online stopping certificate (output).**  Under the hypotheses of `online_stop_tv`,
if every unprocessed value is within `D_U` of the current normalized online output
`l⁻¹ • o`, then the full attention output is within `ε * D_U` of `l⁻¹ • o`.  Proved
via `online_output_eq_sparse` and `sparse_fetch_output_bound`. -/
theorem online_stop_output (s : Fin n → ℝ) (v : Fin n → EuclideanSpace ℝ (Fin dv))
    (m₀ : ℝ) {tiles : List (Finset (Fin n))} (hpw : tiles.Pairwise Disjoint)
    (hS : (tileUnion tiles).Nonempty) {U ε D_U : ℝ} (hU : 0 ≤ U) (hD_U : 0 ≤ D_U)
    (hU_le : unfetchedMass s (tileUnion tiles) ≤ U) (hε1 : ε < 1)
    (hv : ∀ i, i ∉ tileUnion tiles →
      ‖v i - (onlineRun s v m₀ tiles).l⁻¹ • (onlineRun s v m₀ tiles).o‖ ≤ D_U)
    (htest : onlineStopTest (onlineRun s v m₀ tiles) U ε) :
    ‖(∑ i, softmaxDist (fun i => Real.exp (s i)) i • v i) -
        (onlineRun s v m₀ tiles).l⁻¹ • (onlineRun s v m₀ tiles).o‖ ≤ ε * D_U := by
  rw [online_output_eq_sparse s v m₀ hpw hS] at hv ⊢
  exact le_trans (sparse_fetch_output_bound hS hD_U hU hv hU_le)
    (mul_le_mul_of_nonneg_right
      ((online_stop_test_iff s v m₀ hpw hS hU hε1).mp htest) hD_U)


end OnlineSoftmax

end TauGap
