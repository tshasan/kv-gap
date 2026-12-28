import TauGap.AdaptiveFetch

/-!
# TauGap.MassPriceOfCertainty

The softmax-mass analogue of the IVF *price of certainty*: a stopping rule that sees
only block summaries (centroid, radius, count) plus the exact keys of the blocks it
has already fetched, and that must be *sound* (it never declares
`TV(p, p_S) ≤ ε` when this is false on a key cache consistent with the summaries),
can be forced to fetch every block even though the attention mass already sits in
the first block.

## Model

* A cache has `k` blocks of `m` keys (`Cache d k m`); tokens are flattened to
  `Fin (k * m)` by `finProdFinEquiv`, and the logits are `⟨q, key⟩ / τ`.
* `fetchTV q τ D S` is the total-variation distance between full softmax attention and
  the sparse softmax renormalized over the tokens of the fetched blocks `S`
  (`TauGap.sparseSoftmax`).  For nonempty `S` it equals the unfetched mass fraction
  (`fetchTV_eq_unfetchedFrac`, from `sparse_fetch_tv_eq_unfetched_mass`).
* `Consistent c ρ D`: every key of block `j` lies within `ρ j` of `c j`, and the
  radius is attained.  (The count is `m` for every block, fixed by the type.)
* `Certificate q τ c ρ ε`: a rule that declares `TV ≤ ε` for a fetched set `S`, whose
  decision depends only on the fetched blocks among consistent caches (`agree`), and
  which is sound on every consistent cache (`sound`).

## Results

Write `x = exp (-2 ‖q‖ ρ / τ)`.  The instance `baseCache q ρ` has all centroids `0`,
all radii `ρ`, block `0` at `+ρ q/‖q‖` and every other block at `-ρ q/‖q‖`.

* `baseCache_fetchTV_first`: fetching block `0` alone gives
  `TV = (k-1) x / (1 + (k-1) x)`.
* `mass_price_of_certainty`: if `ε < 1 / (2 + (k-2) x)`, every sound certificate
  declares only at `S = univ` on `baseCache` (twin argument: for every unfetched block
  `j`, the twin cache moving block `j` to `+ρ q/‖q‖` has the same summaries, agrees on
  `S`, and has `TV > ε`).
* `mass_price_of_certainty_headline`: with also `(k-1) x / (1 + (k-1) x) ≤ ε`, the
  instance is consistent, its top key is in block `0`, fetching block `0` alone already
  meets the target, and still every sound certificate must fetch all `k` blocks.
* `mass_price_threshold_sharp`: the threshold is exact for this instance — if
  `1 / (2 + (k-2) x) ≤ ε`, the sound ball certificate (`ballCertificate`, built on the
  cluster mass bound of `TauGap.AdaptiveFetch`) declares at `univ.erase 1`.
* `mass_price_of_certainty_explicit`: the sufficient condition
  `x ≤ ε (1 - 2ε) / (k-1)` (i.e. `‖q‖ ρ / τ ≥ ½ log ((k-1) / (ε (1-2ε)))`) for
  `0 < ε < 1/2`.
* `mass_price_of_certainty_low_temperature`: for every `ρ > 0` and `0 < ε < 1/2`, the
  conclusion holds for all sufficiently small `τ > 0`.  As `τ → 0` the quantitative
  condition disappears and only `ρ > 0` is needed, which is the IVF top-1
  price-of-certainty condition: the IVF theorem is the `τ → 0` end of this one.

The radius-twin construction follows the adversarial twin argument for exact IVF
stopping (identical summaries, different unopened contents); instance-optimality and
twin arguments of this kind go back to Fagin, Lotem and Naor's threshold algorithm.
-/

namespace TauGap.MassPrice

open Finset Filter Topology
open scoped BigOperators

/-- Key vectors. -/
abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)

/-- A key cache of `k` blocks with `m` keys each. -/
abbrev Cache (d k m : ℕ) := Fin k → Fin m → Vec d

variable {d k m : ℕ}

/-! ## Flattened attention and the fetch TV -/

/-- Logits `⟨q, key⟩ / τ` of the flattened tokens. -/
noncomputable def logits (q : Vec d) (τ : ℝ) (D : Cache d k m) (i : Fin (k * m)) : ℝ :=
  inner ℝ q (D (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2) / τ

/-- The tokens of the blocks in `S`. -/
def tokensOf (S : Finset (Fin k)) : Finset (Fin (k * m)) :=
  univ.filter fun i => (finProdFinEquiv.symm i).1 ∈ S

/-- Total-variation distance between full attention and sparse attention over the
fetched blocks `S`. -/
noncomputable def fetchTV (q : Vec d) (τ : ℝ) (D : Cache d k m) (S : Finset (Fin k)) : ℝ :=
  tvDist (softmaxDist fun i => Real.exp (logits q τ D i))
    (sparseSoftmax (logits q τ D) (tokensOf (m := m) S))

/-- Score mass of block `j`. -/
noncomputable def blockMass (q : Vec d) (τ : ℝ) (D : Cache d k m) (j : Fin k) : ℝ :=
  ∑ t, Real.exp (inner ℝ q (D j t) / τ)

/-- Fraction of the score mass in the unfetched blocks. -/
noncomputable def unfetchedFrac (q : Vec d) (τ : ℝ) (D : Cache d k m)
    (S : Finset (Fin k)) : ℝ :=
  (∑ j ∈ Sᶜ, blockMass q τ D j) / ∑ j, blockMass q τ D j

theorem blockMass_pos (q : Vec d) (τ : ℝ) (D : Cache d k m) (hm : 0 < m) (j : Fin k) :
    0 < blockMass q τ D j := by
  haveI : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  exact Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

private theorem sum_tokens_filter (f : Fin k → Fin m → ℝ) (P : Fin k → Prop)
    [DecidablePred P] :
    ∑ i ∈ univ.filter (fun i : Fin (k * m) => P (finProdFinEquiv.symm i).1),
        f (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2 =
      ∑ j ∈ univ.filter P, ∑ t, f j t := by
  rw [Finset.sum_filter, Finset.sum_filter,
    ← Equiv.sum_comp (finProdFinEquiv : Fin k × Fin m ≃ Fin (k * m))]
  simp only [Equiv.symm_apply_apply]
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs <;> simp

/-- For a nonempty fetched set, the fetch TV is the unfetched mass fraction. -/
theorem fetchTV_eq_unfetchedFrac (q : Vec d) (τ : ℝ) (D : Cache d k m) {S : Finset (Fin k)}
    (hm : 0 < m) (hS : S.Nonempty) : fetchTV q τ D S = unfetchedFrac q τ D S := by
  have hT : (tokensOf (m := m) S).Nonempty := by
    obtain ⟨j, hj⟩ := hS
    refine ⟨finProdFinEquiv (j, ⟨0, hm⟩), ?_⟩
    rw [tokensOf, Finset.mem_filter, Equiv.symm_apply_apply]
    exact ⟨Finset.mem_univ _, hj⟩
  have hF : fetchedMass (logits q τ D) (tokensOf S) = ∑ j ∈ S, blockMass q τ D j := by
    have h := sum_tokens_filter (fun j t => Real.exp (inner ℝ q (D j t) / τ)) (· ∈ S)
    simpa [fetchedMass, tokensOf, logits, blockMass] using h
  have hU : unfetchedMass (logits q τ D) (tokensOf S) = ∑ j ∈ Sᶜ, blockMass q τ D j := by
    have h := sum_tokens_filter (fun j t => Real.exp (inner ℝ q (D j t) / τ)) (· ∉ S)
    have hc : univ.filter (fun j : Fin k => j ∉ S) = Sᶜ := by ext; simp
    rw [hc] at h
    simpa [unfetchedMass, tokensOf, logits, blockMass, Finset.compl_filter] using h
  unfold fetchTV unfetchedFrac
  rw [sparse_fetch_tv_eq_unfetched_mass hT, hF, hU, Finset.sum_add_sum_compl]

/-- With nothing fetched the sparse distribution is zero and the TV is `1/2`. -/
theorem fetchTV_empty (q : Vec d) (τ : ℝ) (D : Cache d k m) (hk : 0 < k) (hm : 0 < m) :
    fetchTV q τ D ∅ = 1 / 2 := by
  haveI : Nonempty (Fin (k * m)) := ⟨⟨0, Nat.mul_pos hk hm⟩⟩
  have hpos : ∀ i, 0 < Real.exp (logits q τ D i) := fun _ => Real.exp_pos _
  have hsum := softmaxDist_sum hpos
  have hzero : ∀ i, sparseSoftmax (logits q τ D) (tokensOf (m := m) (∅ : Finset (Fin k))) i
      = 0 := fun i => sparseSoftmax_of_not_mem (by simp [tokensOf])
  unfold fetchTV tvDist
  simp only [hzero, sub_zero]
  rw [Finset.sum_congr rfl fun i _ => abs_of_nonneg (softmaxDist_nonneg hpos i), hsum]
  norm_num

/-! ## Summaries, agreement and sound certificates -/

/-- The cache is consistent with centroids `c` and exact (attained) radii `ρ`. -/
def Consistent (c : Fin k → Vec d) (ρ : Fin k → ℝ) (D : Cache d k m) : Prop :=
  (∀ j t, ‖D j t - c j‖ ≤ ρ j) ∧ ∀ j, ∃ t, ‖D j t - c j‖ = ρ j

/-- Two caches have the same keys on the fetched blocks `S`. -/
def AgreeOn (D D' : Cache d k m) (S : Finset (Fin k)) : Prop :=
  ∀ j ∈ S, D j = D' j

/-- A summary-based certificate for target `ε`: it declares `TV(p, p_S) ≤ ε` from the
query, the summaries and the exact keys of the fetched blocks (`agree`), and it is
sound on every cache consistent with the summaries (`sound`). -/
structure Certificate (q : Vec d) (τ : ℝ) (c : Fin k → Vec d) (ρ : Fin k → ℝ) (ε : ℝ)
    (m : ℕ) where
  declare : Cache d k m → Finset (Fin k) → Prop
  agree : ∀ D D' S, Consistent c ρ D → Consistent c ρ D' → AgreeOn D D' S →
    declare D S → declare D' S
  sound : ∀ D S, Consistent c ρ D → declare D S → fetchTV q τ D S ≤ ε

/-! ## The instance and its twins -/

/-- The key `ρ q / ‖q‖`, the top-scoring point of the ball `B(0, ρ)`. -/
noncomputable def topKey (q : Vec d) (ρ : ℝ) : Vec d := ρ • (‖q‖⁻¹ • q)

/-- Blocks satisfying `P` sit at `+topKey`, the others at `-topKey`. -/
noncomputable def signCache (q : Vec d) (ρ : ℝ) (P : Fin k → Prop) [DecidablePred P] :
    Cache d k m :=
  fun j _ => if P j then topKey q ρ else -topKey q ρ

/-- The instance: block `0` at `+ρ q/‖q‖`, all other blocks at `-ρ q/‖q‖`. -/
noncomputable def baseCache (q : Vec d) (ρ : ℝ) : Cache d k m :=
  signCache q ρ fun j => j.val = 0

private theorem inner_topKey {q : Vec d} (hq : q ≠ 0) (ρ : ℝ) :
    inner ℝ q (topKey q ρ) = ‖q‖ * ρ := by
  have hn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
  simp only [topKey, inner_smul_right, real_inner_self_eq_norm_sq]
  field_simp

private theorem norm_topKey {q : Vec d} (hq : q ≠ 0) {ρ : ℝ} (hρ : 0 ≤ ρ) :
    ‖topKey q ρ‖ = ρ := by
  have hn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
  simp only [topKey, norm_smul, norm_inv, Real.norm_eq_abs, abs_norm, abs_of_nonneg hρ]
  field_simp

theorem signCache_consistent {q : Vec d} (hq : q ≠ 0) {ρ : ℝ} (hρ : 0 ≤ ρ) (hm : 0 < m)
    (P : Fin k → Prop) [DecidablePred P] :
    Consistent (fun _ => 0) (fun _ => ρ) (signCache (m := m) q ρ P) := by
  have h : ∀ j (t : Fin m), ‖signCache (m := m) q ρ P j t - 0‖ = ρ := by
    intro j t
    by_cases hj : P j <;> simp [signCache, hj, norm_topKey hq hρ]
  exact ⟨fun j t => (h j t).le, fun j => ⟨⟨0, hm⟩, h j _⟩⟩

private theorem blockMass_signCache {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ)
    (P : Fin k → Prop) [DecidablePred P] (j : Fin k) :
    blockMass q τ (signCache (m := m) q ρ P) j =
      if P j then (m : ℝ) * Real.exp (‖q‖ * ρ / τ)
      else (m : ℝ) * Real.exp (-(‖q‖ * ρ) / τ) := by
  by_cases hj : P j <;>
    simp [blockMass, signCache, hj, inner_neg_right, inner_topKey hq]

/-- Sum over `univ.erase a` of a function constant off `a`. -/
private theorem sum_erase_const (f : Fin k → ℝ) (a : Fin k) (b : ℝ)
    (h : ∀ i, i ≠ a → f i = b) :
    ∑ i ∈ univ.erase a, f i = ((k : ℝ) - 1) * b := by
  rw [Finset.sum_congr rfl fun i hi => h i (Finset.ne_of_mem_erase hi), Finset.sum_const,
    Finset.card_erase_of_mem (Finset.mem_univ a), Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  have : 1 ≤ k := Nat.one_le_iff_ne_zero.mpr (by rintro rfl; exact a.elim0)
  rw [Nat.cast_sub this, Nat.cast_one]

/-- Sum of a function equal to `fa` at `a`, `fb` at `b ≠ a`, and `c` elsewhere. -/
private theorem sum_two_point (f : Fin k → ℝ) {a b : Fin k} (hab : b ≠ a) (fa fb c : ℝ)
    (ha : f a = fa) (hb : f b = fb) (h : ∀ i, i ≠ a → i ≠ b → f i = c) :
    ∑ i, f i = fa + fb + ((k : ℝ) - 2) * c := by
  have hb' : b ∈ univ.erase a := Finset.mem_erase.mpr ⟨hab, Finset.mem_univ b⟩
  have hk : 2 ≤ k := by
    have := Finset.card_le_univ ({a, b} : Finset (Fin k))
    rw [Finset.card_pair hab.symm, Fintype.card_fin] at this
    exact this
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a), ← Finset.add_sum_erase _ _ hb',
    Finset.sum_congr rfl fun i hi => h i (Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hi))
      (Finset.ne_of_mem_erase hi),
    Finset.sum_const, Finset.card_erase_of_mem hb',
    Finset.card_erase_of_mem (Finset.mem_univ a), Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, ha, hb]
  rw [Nat.sub_sub, Nat.cast_sub (show 1 + 1 ≤ k by omega)]
  push_cast
  ring

/-! ## The twin argument -/

/-- The unfetched block threshold `1 / (2 + (k-2) x)` with `x = exp (-2 ‖q‖ ρ / τ)`. -/
noncomputable def twinThreshold (k : ℕ) (q : Vec d) (ρ τ : ℝ) : ℝ :=
  1 / (2 + ((k : ℝ) - 2) * Real.exp (-2 * (‖q‖ * ρ) / τ))

/-- The one-block oracle value `(k-1) x / (1 + (k-1) x)`. -/
noncomputable def oracleValue (k : ℕ) (q : Vec d) (ρ τ : ℝ) : ℝ :=
  ((k : ℝ) - 1) * Real.exp (-2 * (‖q‖ * ρ) / τ) /
    (1 + ((k : ℝ) - 1) * Real.exp (-2 * (‖q‖ * ρ) / τ))

private theorem exp_neg_eq (a τ : ℝ) :
    Real.exp (-a / τ) = Real.exp (a / τ) * Real.exp (-2 * a / τ) := by
  rw [← Real.exp_add]; congr 1; ring

/-- **Twin bound.**  If block `j` is unfetched, the twin that moves block `j` to
`+topKey` has unfetched fraction at least `1 / (2 + (k-2) x)`. -/
private theorem twin_frac_ge {q : Vec d} (hq : q ≠ 0) {ρ τ : ℝ} (hρ : 0 ≤ ρ) (hτ : 0 < τ)
    (hk : 2 ≤ k) (hm : 0 < m) {S : Finset (Fin k)} {j : Fin k} (hj : j ∉ S) :
    twinThreshold k q ρ τ ≤
      unfetchedFrac q τ (signCache (m := m) q ρ fun i => i.val = 0 ∨ i = j) S := by
  set A := Real.exp (‖q‖ * ρ / τ) with hA
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ) with hx
  have hApos : 0 < A := Real.exp_pos _
  have hxpos : 0 < x := Real.exp_pos _
  have hx1 : x ≤ 1 := by
    rw [hx, Real.exp_le_one_iff]
    have : 0 ≤ ‖q‖ * ρ := mul_nonneg (norm_nonneg _) hρ
    have : 0 ≤ ‖q‖ * ρ / τ := div_nonneg this hτ.le
    rw [mul_div_assoc]; linarith
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  set D := signCache (m := m) q ρ fun i => i.val = 0 ∨ i = j
  have hBM : ∀ i, blockMass q τ D i =
      if (i.val = 0 ∨ i = j) then (m : ℝ) * A else (m : ℝ) * (A * x) := by
    intro i
    rw [blockMass_signCache hq, exp_neg_eq]
  have hpos : ∀ i, 0 < blockMass q τ D i := blockMass_pos q τ D hm
  set a : Fin k := ⟨0, by omega⟩
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  -- total mass is at most `m A (2 + (k-2) x)`
  have htot : ∑ i, blockMass q τ D i ≤ (m : ℝ) * A * (2 + ((k : ℝ) - 2) * x) := by
    by_cases hja : j = a
    · have h := sum_erase_const (blockMass q τ D) a ((m : ℝ) * (A * x))
        (by
          intro i hi
          rw [hBM]
          have : ¬ (i.val = 0 ∨ i = j) := by
            rintro (h | h)
            · exact hi (Fin.ext h)
            · exact hi (h.trans hja)
          simp [this])
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a), h, hBM]
      simp only [show a.val = 0 from rfl, true_or, if_true]
      nlinarith [mul_nonneg (mul_pos hmpos hApos).le (sub_nonneg.mpr hx1)]
    · have h := sum_two_point (blockMass q τ D) hja ((m : ℝ) * A) ((m : ℝ) * A)
        ((m : ℝ) * (A * x)) (by rw [hBM]; simp [a]) (by rw [hBM]; simp)
        (by
          intro i hia hij
          rw [hBM]
          have : ¬ (i.val = 0 ∨ i = j) := by
            rintro (h | h)
            · exact hia (Fin.ext h)
            · exact hij h
          simp [this])
      rw [h]
      nlinarith
  have hjU : (m : ℝ) * A ≤ ∑ i ∈ Sᶜ, blockMass q τ D i := by
    have := Finset.single_le_sum (fun i _ => (hpos i).le) (Finset.mem_compl.mpr hj)
    rw [hBM] at this
    simpa using this
  have htotpos : 0 < ∑ i, blockMass q τ D i :=
    Finset.sum_pos (fun i _ => hpos i) ⟨a, Finset.mem_univ _⟩
  have hden : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  unfold twinThreshold unfetchedFrac
  rw [← hx, div_le_div_iff₀ hden htotpos]
  have hmA : 0 < (m : ℝ) * A := mul_pos hmpos hApos
  calc 1 * ∑ i, blockMass q τ D i ≤ (m : ℝ) * A * (2 + ((k : ℝ) - 2) * x) := by
        rw [one_mul]; exact htot
    _ ≤ (∑ i ∈ Sᶜ, blockMass q τ D i) * (2 + ((k : ℝ) - 2) * x) :=
        mul_le_mul_of_nonneg_right hjU hden.le

/-- `twinThreshold ≤ 1/2`. -/
private theorem twinThreshold_le_half {q : Vec d} {ρ τ : ℝ} (hk : 2 ≤ k) :
    twinThreshold k q ρ τ ≤ 1 / 2 := by
  unfold twinThreshold
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  apply one_div_le_one_div_of_le (by norm_num)
  nlinarith [Real.exp_pos (-2 * (‖q‖ * ρ) / τ)]

/-- **Mass price of certainty.**  Let `k ≥ 2` blocks of `m ≥ 1` keys share the summary
(centroid `0`, exact radius `ρ ≥ 0`), let `q ≠ 0`, `τ > 0`, and let
`ε < 1 / (2 + (k-2) exp (-2 ‖q‖ ρ / τ))`.  Then every sound summary-based certificate
declares `TV ≤ ε` on `baseCache` only after fetching all `k` blocks. -/
theorem mass_price_of_certainty {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hρ : 0 ≤ ρ) (hτ : 0 < τ) (hε : ε < twinThreshold k q ρ τ)
    (C : Certificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε m) {S : Finset (Fin k)}
    (hS : C.declare (baseCache q ρ) S) : S = univ := by
  by_contra hne
  obtain ⟨j, hj⟩ : ∃ j, j ∉ S := by
    by_contra h
    push_neg at h
    exact hne (Finset.eq_univ_iff_forall.mpr h)
  set D' := signCache (m := m) q ρ fun i => i.val = 0 ∨ i = j
  have hagree : AgreeOn (baseCache (m := m) q ρ) D' S := by
    intro i hi
    have hij : i ≠ j := fun h => hj (h ▸ hi)
    funext t
    simp [baseCache, D', signCache, hij]
  have hD' := C.agree _ _ S (signCache_consistent hq hρ hm _) (signCache_consistent hq hρ hm _)
    hagree hS
  have hsound := C.sound D' S (signCache_consistent hq hρ hm _) hD'
  rcases S.eq_empty_or_nonempty with hSe | hSne
  · rw [hSe, fetchTV_empty q τ D' (by omega) hm] at hsound
    have := twinThreshold_le_half (q := q) (ρ := ρ) (τ := τ) hk
    linarith
  · rw [fetchTV_eq_unfetchedFrac q τ D' hm hSne] at hsound
    have := twin_frac_ge hq hρ hτ hk hm hj (m := m)
    linarith

/-! ## The instance: answer in block `0`, oracle stops after one block -/

/-- Fetching block `0` alone gives `TV = (k-1) x / (1 + (k-1) x)`. -/
theorem baseCache_fetchTV_first {q : Vec d} (hq : q ≠ 0) (ρ : ℝ) {τ : ℝ} (hk : 1 ≤ k)
    (hm : 0 < m) :
    fetchTV q τ (baseCache (m := m) q ρ) {⟨0, hk⟩} = oracleValue k q ρ τ := by
  set a : Fin k := ⟨0, hk⟩
  set A := Real.exp (‖q‖ * ρ / τ)
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ) with hx
  have hApos : 0 < A := Real.exp_pos _
  have hxpos : 0 < x := Real.exp_pos _
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  set D := baseCache (m := m) q ρ
  have hBM : ∀ i, blockMass q τ D i =
      if i.val = 0 then (m : ℝ) * A else (m : ℝ) * (A * x) := by
    intro i
    rw [show D = signCache (m := m) q ρ (fun j : Fin k => j.val = 0) from rfl,
      blockMass_signCache hq, exp_neg_eq]
  have hrest : ∀ i, i ≠ a → blockMass q τ D i = (m : ℝ) * (A * x) := by
    intro i hi
    rw [hBM]
    have : ¬ i.val = 0 := fun h => hi (Fin.ext h)
    simp [this]
  have hU := sum_erase_const (blockMass q τ D) a _ hrest
  have h0 : blockMass q τ D a = (m : ℝ) * A := by rw [hBM]; simp [a]
  rw [fetchTV_eq_unfetchedFrac q τ D hm (Finset.singleton_nonempty a)]
  unfold unfetchedFrac oracleValue
  rw [Finset.compl_singleton, hU, ← Finset.add_sum_erase _ _ (Finset.mem_univ a), hU, h0, ← hx]
  have hk1 : (0 : ℝ) ≤ (k : ℝ) - 1 := by
    have : (1 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have hden : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  field_simp

/-- **Headline.**  For `k ≥ 2`, `m ≥ 1`, `q ≠ 0`, `ρ ≥ 0`, `τ > 0`, write
`x = exp (-2 ‖q‖ ρ / τ)` and assume
`(k-1) x / (1 + (k-1) x) ≤ ε < 1 / (2 + (k-2) x)`.  On `baseCache` (all blocks with the
same summary: centroid `0`, exact radius `ρ`, count `m`):
1. the cache is consistent with the summaries;
2. every key's score is at most the score of every key in block `0` (the answer is in
   block `0`);
3. fetching block `0` alone already gives `TV ≤ ε`;
4. yet every sound summary-based certificate declares only after fetching all `k`
   blocks. -/
theorem mass_price_of_certainty_headline {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hρ : 0 ≤ ρ) (hτ : 0 < τ) (hlo : oracleValue k q ρ τ ≤ ε)
    (hhi : ε < twinThreshold k q ρ τ) :
    Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) (baseCache (m := m) q ρ) ∧
    (∀ (j : Fin k) (t t' : Fin m), inner ℝ q (baseCache (m := m) q ρ j t) ≤
      inner ℝ q (baseCache (m := m) q ρ ⟨0, by omega⟩ t')) ∧
    fetchTV q τ (baseCache (k := k) (m := m) q ρ) {(⟨0, by omega⟩ : Fin k)} ≤ ε ∧
    ∀ C : Certificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε m, ∀ S : Finset (Fin k),
      C.declare (baseCache q ρ) S → S = univ := by
  refine ⟨signCache_consistent hq hρ hm _, ?_, ?_, fun C S hS =>
    mass_price_of_certainty hq hk hm hρ hτ hhi C hS⟩
  · intro j t t'
    have h0 : 0 ≤ ‖q‖ * ρ := mul_nonneg (norm_nonneg _) hρ
    by_cases hj : j.val = 0 <;>
      simp [baseCache, signCache, hj, inner_neg_right, inner_topKey hq] <;> linarith
  · rw [baseCache_fetchTV_first (k := k) (m := m) hq ρ (by omega) hm]; exact hlo

/-! ## Sharpness: the ball certificate -/

/-- Ball upper bound on the mass of block `j`: `m * exp ((⟨q, c j⟩ + ‖q‖ ρ j) / τ)`. -/
noncomputable def ballBound (q : Vec d) (τ : ℝ) (c : Fin k → Vec d) (ρ : Fin k → ℝ)
    (m : ℕ) (j : Fin k) : ℝ :=
  (m : ℝ) * Real.exp ((inner ℝ q (c j) + ‖q‖ * ρ j) / τ)

private theorem blockMass_le_ballBound {q : Vec d} {τ : ℝ} (hτ : 0 < τ) {c : Fin k → Vec d}
    {ρ : Fin k → ℝ} {D : Cache d k m} (hD : Consistent c ρ D) (j : Fin k) :
    blockMass q τ D j ≤ ballBound q τ c ρ m j := by
  unfold blockMass ballBound
  have hpt : ∀ t, Real.exp (inner ℝ q (D j t) / τ) ≤
      Real.exp ((inner ℝ q (c j) + ‖q‖ * ρ j) / τ) := by
    intro t
    apply Real.exp_le_exp.mpr
    apply div_le_div_of_nonneg_right _ hτ.le
    have h1 : inner ℝ q (D j t) - inner ℝ q (c j) ≤ ‖q‖ * ρ j := by
      rw [← inner_sub_right]
      exact (real_inner_le_norm _ _).trans
        (mul_le_mul_of_nonneg_left (hD.1 j t) (norm_nonneg _))
    linarith
  calc ∑ t, Real.exp (inner ℝ q (D j t) / τ)
      ≤ ∑ _t : Fin m, Real.exp ((inner ℝ q (c j) + ‖q‖ * ρ j) / τ) :=
        Finset.sum_le_sum fun t _ => hpt t
    _ = _ := by simp

/-- The ball certificate: declare when `S ≠ ∅` and
`U / (Z_S + U) ≤ ε` with `U = ∑_{j ∉ S} ballBound j`.  It is sound. -/
noncomputable def ballCertificate (q : Vec d) {τ : ℝ} (hτ : 0 < τ) (c : Fin k → Vec d)
    (ρ : Fin k → ℝ) (ε : ℝ) (hm : 0 < m) : Certificate q τ c ρ ε m where
  declare D S := S.Nonempty ∧
    (∑ j ∈ Sᶜ, ballBound q τ c ρ m j) /
      (∑ j ∈ S, blockMass q τ D j + ∑ j ∈ Sᶜ, ballBound q τ c ρ m j) ≤ ε
  agree D D' S _ _ h hd := by
    refine ⟨hd.1, ?_⟩
    have : ∑ j ∈ S, blockMass q τ D' j = ∑ j ∈ S, blockMass q τ D j :=
      Finset.sum_congr rfl fun j hj => by simp [blockMass, h j hj]
    rw [this]; exact hd.2
  sound D S hD hd := by
    rw [fetchTV_eq_unfetchedFrac q τ D hm hd.1]
    unfold unfetchedFrac
    rw [← Finset.sum_add_sum_compl S]
    set Z := ∑ j ∈ S, blockMass q τ D j
    set U := ∑ j ∈ Sᶜ, blockMass q τ D j
    set V := ∑ j ∈ Sᶜ, ballBound q τ c ρ m j
    have hZ : 0 < Z := Finset.sum_pos (fun j _ => blockMass_pos q τ D hm j) hd.1
    have hU : 0 ≤ U := Finset.sum_nonneg fun j _ => (blockMass_pos q τ D hm j).le
    have hUV : U ≤ V := Finset.sum_le_sum fun j _ => blockMass_le_ballBound hτ hD j
    refine le_trans ?_ hd.2
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    nlinarith

/-- **Sharpness.**  If `ε ≥ 1 / (2 + (k-2) x)`, the sound ball certificate declares on
`baseCache` after fetching every block except block `1`: the threshold of
`mass_price_of_certainty` is exact for this instance. -/
theorem mass_price_threshold_sharp {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k)
    (hm : 0 < m) (hτ : 0 < τ) (hε : twinThreshold k q ρ τ ≤ ε) :
    (ballCertificate q hτ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε hm).declare
      (baseCache (m := m) q ρ) (univ.erase ⟨1, by omega⟩) ∧
    univ.erase (⟨1, by omega⟩ : Fin k) ≠ univ := by
  set b : Fin k := ⟨1, by omega⟩
  set a : Fin k := ⟨0, by omega⟩
  have hab : a ≠ b := by simp [a, b, Fin.ext_iff]
  refine ⟨⟨⟨a, Finset.mem_erase.mpr ⟨hab, Finset.mem_univ _⟩⟩, ?_⟩,
    fun h => by
      have hb : b ∈ univ.erase b := by rw [h]; exact Finset.mem_univ b
      simp at hb⟩
  set A := Real.exp (‖q‖ * ρ / τ)
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ) with hx
  have hApos : 0 < A := Real.exp_pos _
  have hxpos : 0 < x := Real.exp_pos _
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hcompl : (univ.erase b)ᶜ = {b} := by
    ext i; simp
  have hball : ballBound q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m b = (m : ℝ) * A := by
    simp [ballBound, A]
  set D := baseCache (m := m) q ρ
  have hBM : ∀ i, blockMass q τ D i =
      if i.val = 0 then (m : ℝ) * A else (m : ℝ) * (A * x) := by
    intro i
    rw [show D = signCache (m := m) q ρ (fun j : Fin k => j.val = 0) from rfl,
      blockMass_signCache hq, exp_neg_eq]
  have htot := sum_two_point (blockMass q τ D) hab.symm ((m : ℝ) * A)
    ((m : ℝ) * (A * x)) ((m : ℝ) * (A * x)) (by rw [hBM]; simp [a])
    (by rw [hBM]; simp [b])
    (by
      intro i hia _
      rw [hBM]
      have : ¬ i.val = 0 := fun h => hia (Fin.ext h)
      simp [this])
  have hS : ∑ i ∈ univ.erase b, blockMass q τ D i =
      (m : ℝ) * A + ((k : ℝ) - 2) * ((m : ℝ) * (A * x)) := by
    have h := Finset.add_sum_erase univ (blockMass q τ D) (Finset.mem_univ b)
    have hbv : blockMass q τ D b = (m : ℝ) * (A * x) := by rw [hBM]; simp [b]
    rw [htot, hbv] at h
    linarith
  rw [hcompl, Finset.sum_singleton, hball, hS]
  unfold twinThreshold at hε
  rw [← hx] at hε
  have hk2 : (0 : ℝ) ≤ (k : ℝ) - 2 := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have hmA : 0 < (m : ℝ) * A := mul_pos hmpos hApos
  have heq : (m : ℝ) * A / ((m : ℝ) * A + ((k : ℝ) - 2) * ((m : ℝ) * (A * x)) + (m : ℝ) * A)
      = 1 / (2 + ((k : ℝ) - 2) * x) := by
    have hden : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
    field_simp
    ring
  rw [heq]; exact hε

/-! ## Explicit condition and the `τ → 0` limit -/

/-- **Explicit form.**  For `0 < ε < 1/2`, the hypotheses of the headline hold as soon as
`exp (-2 ‖q‖ ρ / τ) ≤ ε (1 - 2ε) / (k - 1)`, i.e.
`‖q‖ ρ / τ ≥ ½ log ((k-1) / (ε (1 - 2ε)))`. -/
theorem mass_price_of_certainty_explicit {q : Vec d} {ρ τ ε : ℝ} (hk : 2 ≤ k)
    (hε0 : 0 < ε) (hε : ε < 1 / 2)
    (hx : Real.exp (-2 * (‖q‖ * ρ) / τ) ≤ ε * (1 - 2 * ε) / ((k : ℝ) - 1)) :
    oracleValue k q ρ τ ≤ ε ∧ ε < twinThreshold k q ρ τ := by
  unfold oracleValue twinThreshold
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ)
  have hxpos : 0 < x := Real.exp_pos _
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

/-- **The `τ → 0` end.**  For `k ≥ 2`, `m ≥ 1`, `q ≠ 0`, any radius `ρ > 0` and any
`0 < ε < 1/2`, for all sufficiently small temperatures `τ > 0`: fetching block `0` of
`baseCache` alone gives `TV ≤ ε`, yet every sound summary-based certificate fetches all
`k` blocks.  No quantitative condition on `ρ` survives the limit: this is the IVF top-1
price-of-certainty condition (any positive radius admits a twin), recovered as the
zero-temperature end of the softmax-mass statement. -/
theorem mass_price_of_certainty_low_temperature {q : Vec d} (hq : q ≠ 0) {ρ ε : ℝ}
    (hk : 2 ≤ k) (hm : 0 < m) (hρ : 0 < ρ) (hε0 : 0 < ε) (hε : ε < 1 / 2) :
    ∀ᶠ τ in 𝓝[>] (0 : ℝ),
      fetchTV q τ (baseCache (k := k) (m := m) q ρ) {(⟨0, by omega⟩ : Fin k)} ≤ ε ∧
      ∀ C : Certificate q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) ε m, ∀ S : Finset (Fin k),
        C.declare (baseCache q ρ) S → S = univ := by
  have hqρ : 0 < ‖q‖ * ρ := mul_pos (norm_pos_iff.mpr hq) hρ
  have hlim : Tendsto (fun τ : ℝ => Real.exp (-2 * (‖q‖ * ρ) / τ)) (𝓝[>] 0) (𝓝 0) := by
    have h1 : Tendsto (fun τ : ℝ => τ⁻¹) (𝓝[>] 0) atTop := tendsto_inv_nhdsGT_zero
    have h2 : Tendsto (fun τ : ℝ => -2 * (‖q‖ * ρ) / τ) (𝓝[>] 0) atBot := by
      have := h1.const_mul_atTop_of_neg (r := -2 * (‖q‖ * ρ)) (by linarith)
      simpa [div_eq_mul_inv] using this
    exact Real.tendsto_exp_atBot.comp h2
  have hδ : 0 < ε * (1 - 2 * ε) / ((k : ℝ) - 1) := by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    apply div_pos (mul_pos hε0 (by linarith)) (by linarith)
  have hev := (tendsto_order.1 hlim).2 _ hδ
  have hpos : ∀ᶠ τ in 𝓝[>] (0 : ℝ), 0 < τ := self_mem_nhdsWithin
  filter_upwards [hev, hpos] with τ hτx hτ
  obtain ⟨hlo, hhi⟩ := mass_price_of_certainty_explicit (q := q) (ρ := ρ) (τ := τ) hk hε0 hε
    hτx.le
  obtain ⟨-, -, h3, h4⟩ := mass_price_of_certainty_headline (m := m) hq hk hm hρ.le hτ hlo hhi
  exact ⟨h3, h4⟩


end TauGap.MassPrice
