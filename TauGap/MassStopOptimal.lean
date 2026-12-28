import TauGap.AdaptiveFetch

/-!
# TauGap.MassStopOptimal

Instance optimality of the safe-prefix *mass* stop for block-sparse attention: the
attention analogue of the exact-radius instance optimality of the safe-prefix stop for
nearest-neighbour search over inverted lists.

**Setup.**  `n` keys `K : Fin n → Vec d` are grouped into `k` blocks by a fixed map
`b : Fin n → Fin k`.  After fetching a set `S` of blocks, the tokens `tok b S` are
materialized, the fetched mass `Z_S = ∑_{b i ∈ S} exp ⟨q, K i⟩` is known exactly, and
the unfetched blocks are seen only through their summaries.  The summaries are fixed,
so the database is promised to lie in a class `P` (all key arrays consistent with the
summaries), and the summaries give a bound `U S` on the unfetched mass that does not
depend on the unfetched keys.  The safe-prefix stop halts at `S` when
`U S / (Z_S + U S) ≤ ε`.

* `MassRuleOn q b ε P`: a stopping rule whose decision depends only on the fetched keys
  (among key arrays of `P`), and which is *sound*: whenever it stops, the renormalized
  sparse softmax is within total variation `ε` of full attention.  `MassRuleOn.restrict`:
  a rule sound on `P` is a rule on every subclass.
* `safe_mass_stop_sound` (soundness, prefix form `safe_prefix_mass_stop_sound`): if
  `U S` bounds the unfetched mass on `P`, the safe stop is sound; this is
  `sparse_fetch_tv_le_mass_bound` restated.  `safeMassRule` packages it as a
  `MassRuleOn`.
* `mass_stop_forces_safe` (optimality): if the summary bound is *attained* — every key
  array of `P` has a variant in `P` that agrees on the fetched blocks and whose
  unfetched mass equals `U S` (`BoundAttained`) — then every sound rule that stops at
  `S` already satisfies the safe condition at `S`.
* `safe_prefix_mass_stop_instance_optimal`: for blocks visited in a fixed routing order,
  every sound rule fetches at least as many prefix steps as the safe-prefix stop, on
  every instance.
* `ballBound_sound`, `ballBound_attained`, `ball_safe_prefix_mass_stop_instance_optimal`:
  the ball summary (representative `c j`, radius `ρ j`, block count), with
  `U S = ∑_{j ∉ S} |block j| * exp (⟨q, c_j⟩ + ‖q‖ ρ_j)`, is sound and attained (all
  keys of an unfetched block placed at `c_j + (ρ_j / ‖q‖) q`), so the ball safe-prefix
  stop is instance optimal among fixed-order rules that know the ball summaries.

**Scope.**  Optimality is over rules that visit blocks in the *same fixed order* and may
only choose when to stop.  This is weaker than the instance optimality of Fagin, Lotem
and Naor ("Optimal aggregation algorithms for middleware", PODS 2001 / JCSS 2003), whose
competitors may also choose which items to access.  The ball class here does not
constrain `c j` to be the mean of the block's keys; with exact means the bound is not
attained (all keys at one point would move the mean), so the ball result does not cover
a rule that additionally knows exact block means.
-/

noncomputable section

namespace TauGap.MassStop

open Finset
open scoped BigOperators

/-- Key vectors. -/
abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)

variable {n k d : ℕ}

/-- Scores `s_i = ⟨q, K i⟩`. -/
def score (q : Vec d) (K : Fin n → Vec d) (i : Fin n) : ℝ := inner ℝ q (K i)

/-- The tokens of the fetched blocks `S`. -/
def tok (b : Fin n → Fin k) (S : Finset (Fin k)) : Finset (Fin n) :=
  univ.filter fun i => b i ∈ S

theorem mem_tok {b : Fin n → Fin k} {S : Finset (Fin k)} {i : Fin n} :
    i ∈ tok b S ↔ b i ∈ S := by
  simp [tok]

/-- Two key arrays agree on every fetched block. -/
def AgreeOnFetched (b : Fin n → Fin k) (K K' : Fin n → Vec d) (S : Finset (Fin k)) :
    Prop :=
  ∀ i, b i ∈ S → K i = K' i

/-- The total-variation error of fetching the blocks `S`: full softmax attention versus
the softmax renormalized over the fetched tokens. -/
def fetchError (q : Vec d) (b : Fin n → Fin k) (K : Fin n → Vec d)
    (S : Finset (Fin k)) : ℝ :=
  tvDist (softmaxDist fun i => Real.exp (score q K i)) (sparseSoftmax (score q K) (tok b S))

/-- A stopping rule promised that the key array lies in the class `P` (all arrays
consistent with the block summaries).  Its decision depends only on the fetched keys,
and it is sound: whenever it stops, the sparse attention is within total variation `ε`
of full attention. -/
structure MassRuleOn (q : Vec d) (b : Fin n → Fin k) (ε : ℝ)
    (P : (Fin n → Vec d) → Prop) where
  stop : (Fin n → Vec d) → Finset (Fin k) → Prop
  agree : ∀ K K' S, P K → P K' → stop K S → AgreeOnFetched b K K' S → stop K' S
  sound : ∀ K S, P K → stop K S → fetchError q b K S ≤ ε

/-- A rule sound on a class `P` is a rule on every subclass `P'`: knowing more about
the unfetched blocks only shrinks the class. -/
def MassRuleOn.restrict {q : Vec d} {b : Fin n → Fin k} {ε : ℝ}
    {P P' : (Fin n → Vec d) → Prop} (R : MassRuleOn q b ε P) (h : ∀ K, P' K → P K) :
    MassRuleOn q b ε P' where
  stop := R.stop
  agree K K' S hK hK' := R.agree K K' S (h K hK) (h K' hK')
  sound K S hK := R.sound K S (h K hK)

/-- Exact fetched mass depends only on the fetched keys. -/
theorem fetchedMass_congr {q : Vec d} {b : Fin n → Fin k} {K K' : Fin n → Vec d}
    {S : Finset (Fin k)} (h : AgreeOnFetched b K K' S) :
    fetchedMass (score q K) (tok b S) = fetchedMass (score q K') (tok b S) := by
  unfold fetchedMass
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [score, score, h i (mem_tok.mp hi)]

/-- The safe condition at `S` for a summary bound `U`: `U S / (Z_S + U S) ≤ ε`. -/
def SafeAt (q : Vec d) (b : Fin n → Fin k) (ε : ℝ) (U : Finset (Fin k) → ℝ)
    (K : Fin n → Vec d) (S : Finset (Fin k)) : Prop :=
  U S / (fetchedMass (score q K) (tok b S) + U S) ≤ ε

/-- `U` is a valid summary bound on `P`: it bounds the unfetched mass of every key array
of the class. -/
def BoundSound (q : Vec d) (b : Fin n → Fin k) (U : Finset (Fin k) → ℝ)
    (P : (Fin n → Vec d) → Prop) : Prop :=
  ∀ K S, P K → unfetchedMass (score q K) (tok b S) ≤ U S

/-- **Attainment hypothesis.**  For every key array of `P` and every fetched set `S`,
some key array of `P` agrees with it on the fetched blocks and has unfetched mass
exactly `U S`. -/
def BoundAttained (q : Vec d) (b : Fin n → Fin k) (U : Finset (Fin k) → ℝ)
    (P : (Fin n → Vec d) → Prop) : Prop :=
  ∀ K S, P K → ∃ K', P K' ∧ AgreeOnFetched b K K' S ∧
    unfetchedMass (score q K') (tok b S) = U S

/-! ## Soundness -/

/-- **Soundness of the safe mass stop.**  If `U S ≥ 0` bounds the unfetched mass and
some token is fetched, the safe condition certifies total variation at most `ε`.  This
is `sparse_fetch_tv_le_mass_bound` restated. -/
theorem safe_mass_stop_sound {q : Vec d} {b : Fin n → Fin k} {ε : ℝ}
    {U : Finset (Fin k) → ℝ} {K : Fin n → Vec d} {S : Finset (Fin k)}
    (hS : (tok b S).Nonempty) (hU0 : 0 ≤ U S)
    (hU : unfetchedMass (score q K) (tok b S) ≤ U S) (hsafe : SafeAt q b ε U K S) :
    fetchError q b K S ≤ ε :=
  (sparse_fetch_tv_le_mass_bound hS hU0 hU).trans hsafe

/-- The safe stop as a rule on `P`: stop at `S` when some token is fetched and the safe
condition holds.  It is sound whenever `U` is a nonnegative valid bound on `P`. -/
def safeMassRule (q : Vec d) (b : Fin n → Fin k) (ε : ℝ) (U : Finset (Fin k) → ℝ)
    (P : (Fin n → Vec d) → Prop) (hU0 : ∀ S, 0 ≤ U S) (hU : BoundSound q b U P) :
    MassRuleOn q b ε P where
  stop K S := (tok b S).Nonempty ∧ SafeAt q b ε U K S
  agree K K' S _ _ h hag := ⟨h.1, by
    unfold SafeAt at h ⊢
    rw [← fetchedMass_congr hag]
    exact h.2⟩
  sound K S hK h := safe_mass_stop_sound h.1 (hU0 S) (hU K S hK) h.2

/-! ## Optimality -/

/-- **A sound rule can only stop where the safe condition holds.**  If the summary bound
is attained on `P`, any rule sound on `P` that stops at `S` (with some token fetched) on
a key array of `P` satisfies `U S / (Z_S + U S) ≤ ε` there. -/
theorem mass_stop_forces_safe {q : Vec d} {b : Fin n → Fin k} {ε : ℝ}
    {U : Finset (Fin k) → ℝ} {P : (Fin n → Vec d) → Prop} (R : MassRuleOn q b ε P)
    (hatt : BoundAttained q b U P) {K : Fin n → Vec d} {S : Finset (Fin k)}
    (hK : P K) (hS : (tok b S).Nonempty) (hstop : R.stop K S) : SafeAt q b ε U K S := by
  obtain ⟨K', hK', hag, hmass⟩ := hatt K S hK
  have hsound := R.sound K' S hK' (R.agree K K' S hK hK' hstop hag)
  unfold fetchError at hsound
  rw [sparse_fetch_tv_eq_unfetched_mass hS, hmass, ← fetchedMass_congr hag] at hsound
  exact hsound

/-- The blocks visited in the first `r` steps of a fixed routing order, where block `j`
is visited at step `rank j`. -/
def prefixBlocks (rank : Fin k → ℕ) (r : ℕ) : Finset (Fin k) :=
  univ.filter fun j => rank j < r

/-- Number of prefix steps after which the safe-prefix stop halts on `K`: the first `r`
at which some token is fetched and the safe condition holds (`0` if there is none). -/
def safeStopIndex (q : Vec d) (b : Fin n → Fin k) (ε : ℝ) (U : Finset (Fin k) → ℝ)
    (rank : Fin k → ℕ) (K : Fin n → Vec d) : ℕ :=
  sInf {r : ℕ | (tok b (prefixBlocks rank r)).Nonempty ∧
    SafeAt q b ε U K (prefixBlocks rank r)}

/-- **Soundness, prefix form.**  If the safe-prefix stop halts at all on `K` and `U` is
a nonnegative valid bound on `P`, the prefix it halts at is within total variation
`ε`. -/
theorem safe_prefix_mass_stop_sound {q : Vec d} {b : Fin n → Fin k} {ε : ℝ}
    {U : Finset (Fin k) → ℝ} {P : (Fin n → Vec d) → Prop} {rank : Fin k → ℕ}
    {K : Fin n → Vec d} (hK : P K) (hU0 : ∀ S, 0 ≤ U S) (hU : BoundSound q b U P)
    (hhalts : ∃ r, (tok b (prefixBlocks rank r)).Nonempty ∧
      SafeAt q b ε U K (prefixBlocks rank r)) :
    fetchError q b K (prefixBlocks rank (safeStopIndex q b ε U rank K)) ≤ ε := by
  have hmem := Nat.sInf_mem hhalts
  exact safe_mass_stop_sound hmem.1 (hU0 _) (hU K _ hK) hmem.2

/-- **Instance optimality of the safe-prefix mass stop (fixed order).**  Suppose the
summary bound `U` is attained on the class `P`.  Any rule sound on `P` that visits the
blocks in the same order and stops after `r` steps on a key array of `P` (with some
token fetched) makes at least as many steps as the safe-prefix stop on that array. -/
theorem safe_prefix_mass_stop_instance_optimal {q : Vec d} {b : Fin n → Fin k} {ε : ℝ}
    {U : Finset (Fin k) → ℝ} {P : (Fin n → Vec d) → Prop} (R : MassRuleOn q b ε P)
    (hatt : BoundAttained q b U P) (rank : Fin k → ℕ) {K : Fin n → Vec d} (hK : P K)
    {r : ℕ} (hS : (tok b (prefixBlocks rank r)).Nonempty)
    (hstop : R.stop K (prefixBlocks rank r)) :
    safeStopIndex q b ε U rank K ≤ r :=
  Nat.sInf_le ⟨hS, mass_stop_forces_safe R hatt hK hS hstop⟩

/-! ## The ball summary -/

/-- Number of tokens in block `j`. -/
def blockCount (b : Fin n → Fin k) (j : Fin k) : ℕ :=
  (univ.filter fun i => b i = j).card

/-- Key arrays consistent with ball summaries: every key lies within `ρ_j` of its
block's representative `c_j`.  (`c_j` is not required to be the block mean.) -/
def BallClass (b : Fin n → Fin k) (c : Fin k → Vec d) (ρ : Fin k → ℝ)
    (K : Fin n → Vec d) : Prop :=
  ∀ i, ‖K i - c (b i)‖ ≤ ρ (b i)

/-- The ball bound on the unfetched mass:
`U S = ∑_{j ∉ S} |block j| * exp (⟨q, c_j⟩ + ‖q‖ ρ_j)`. -/
def ballBound (q : Vec d) (b : Fin n → Fin k) (c : Fin k → Vec d) (ρ : Fin k → ℝ)
    (S : Finset (Fin k)) : ℝ :=
  ∑ j ∈ Sᶜ, (blockCount b j : ℝ) * Real.exp (inner ℝ q (c j) + ‖q‖ * ρ j)

/-- Sum over the unfetched tokens, grouped by unfetched block. -/
private theorem sum_compl_tok_fiberwise (b : Fin n → Fin k) (S : Finset (Fin k))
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

/-- **The ball bound is sound.** -/
theorem ballBound_sound (q : Vec d) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) : BoundSound q b (ballBound q b c ρ) (BallClass b c ρ) := by
  intro K S hK
  unfold unfetchedMass ballBound
  rw [sum_compl_tok_fiberwise]
  refine Finset.sum_le_sum fun j _ => ?_
  have hterm : ∀ i ∈ univ.filter (fun i => b i = j),
      Real.exp (score q K i) ≤ Real.exp (inner ℝ q (c j) + ‖q‖ * ρ j) := by
    intro i hi
    have hbi : b i = j := (Finset.mem_filter.mp hi).2
    apply Real.exp_le_exp.mpr
    have h1 : inner ℝ q (K i) = inner ℝ q (c j) + inner ℝ q (K i - c j) := by
      rw [inner_sub_right]; ring
    have h2 : inner ℝ q (K i - c j) ≤ ‖q‖ * ‖K i - c j‖ := real_inner_le_norm _ _
    have h3 : ‖K i - c j‖ ≤ ρ j := by simpa [hbi] using hK i
    have h4 : ‖q‖ * ‖K i - c j‖ ≤ ‖q‖ * ρ j := mul_le_mul_of_nonneg_left h3 (norm_nonneg _)
    unfold score
    linarith
  calc ∑ i ∈ univ.filter (fun i => b i = j), Real.exp (score q K i)
      ≤ ∑ _i ∈ univ.filter (fun i => b i = j),
          Real.exp (inner ℝ q (c j) + ‖q‖ * ρ j) := Finset.sum_le_sum hterm
    _ = (blockCount b j : ℝ) * Real.exp (inner ℝ q (c j) + ‖q‖ * ρ j) := by
      rw [Finset.sum_const, nsmul_eq_mul, blockCount]

/-- The ball bound is nonnegative. -/
theorem ballBound_nonneg (q : Vec d) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (S : Finset (Fin k)) : 0 ≤ ballBound q b c ρ S :=
  Finset.sum_nonneg fun _ _ => mul_nonneg (Nat.cast_nonneg _) (Real.exp_pos _).le

/-- The point of the ball `B(c, ρ)` maximizing `⟨q, ·⟩`. -/
def ballMaximizer (q c : Vec d) (ρ : ℝ) : Vec d := c + (ρ / ‖q‖) • q

theorem inner_ballMaximizer (q c : Vec d) (ρ : ℝ) :
    inner ℝ q (ballMaximizer q c ρ) = inner ℝ q c + ‖q‖ * ρ := by
  unfold ballMaximizer
  rw [inner_add_right, inner_smul_right, real_inner_self_eq_norm_sq]
  by_cases hq : ‖q‖ = 0
  · simp [hq]
  · field_simp

theorem ballMaximizer_mem (q c : Vec d) {ρ : ℝ} (hρ : 0 ≤ ρ) :
    ‖ballMaximizer q c ρ - c‖ ≤ ρ := by
  unfold ballMaximizer
  rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_div, abs_norm, abs_of_nonneg hρ]
  by_cases hq : ‖q‖ = 0
  · simp [hq, hρ]
  · rw [div_mul_cancel₀ _ hq]

/-- **The ball bound is attained.**  With nonnegative radii, replacing every key of an
unfetched block `j` by the maximizer `c_j + (ρ_j / ‖q‖) q` stays in the ball class,
keeps the fetched keys, and makes the unfetched mass equal to the ball bound. -/
theorem ballBound_attained (q : Vec d) (b : Fin n → Fin k) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (hρ : ∀ j, 0 ≤ ρ j) :
    BoundAttained q b (ballBound q b c ρ) (BallClass b c ρ) := by
  classical
  intro K S hK
  refine ⟨fun i => if b i ∈ S then K i else ballMaximizer q (c (b i)) (ρ (b i)),
    ?_, ?_, ?_⟩
  · intro i
    by_cases hi : b i ∈ S
    · simpa [hi] using hK i
    · simpa [hi] using ballMaximizer_mem q (c (b i)) (hρ (b i))
  · intro i hi
    simp [hi]
  · unfold unfetchedMass ballBound
    rw [sum_compl_tok_fiberwise]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hjS : j ∉ S := by simpa using hj
    have hterm : ∀ i ∈ univ.filter (fun i => b i = j),
        Real.exp (score q (fun i => if b i ∈ S then K i else
          ballMaximizer q (c (b i)) (ρ (b i))) i) =
          Real.exp (inner ℝ q (c j) + ‖q‖ * ρ j) := by
      intro i hi
      have hbi : b i = j := (Finset.mem_filter.mp hi).2
      simp only [score, hbi, hjS, if_false, inner_ballMaximizer]
    rw [Finset.sum_congr rfl hterm, Finset.sum_const, nsmul_eq_mul, blockCount]

/-- **Instance optimality of the ball safe-prefix mass stop (fixed order).**  With
ball summaries (representatives `c`, nonnegative radii `ρ`, block counts), any rule
sound on the ball class that visits the blocks in the same order and stops after `r`
steps (with some token fetched) makes at least as many steps as the ball safe-prefix
stop, and that stop is itself sound (`safeMassRule` with `ballBound_sound`). -/
theorem ball_safe_prefix_mass_stop_instance_optimal {q : Vec d} {b : Fin n → Fin k}
    {ε : ℝ} {c : Fin k → Vec d} {ρ : Fin k → ℝ} (hρ : ∀ j, 0 ≤ ρ j)
    (R : MassRuleOn q b ε (BallClass b c ρ)) (rank : Fin k → ℕ) {K : Fin n → Vec d}
    (hK : BallClass b c ρ K) {r : ℕ} (hS : (tok b (prefixBlocks rank r)).Nonempty)
    (hstop : R.stop K (prefixBlocks rank r)) :
    safeStopIndex q b ε (ballBound q b c ρ) rank K ≤ r :=
  safe_prefix_mass_stop_instance_optimal R (ballBound_attained q b c ρ hρ) rank hK hS hstop

end TauGap.MassStop
