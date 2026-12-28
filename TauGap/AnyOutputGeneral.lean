import TauGap.AnyOutputAttain

/-!
# TauGap.AnyOutputGeneral

Exact minimax certified TV error of *any* output rule on the price instance, for every
block size `m` and every nonempty fetched set `S` (extending `TauGap.AnyOutputAttain`,
which treats `m = 1` and one unfetched block `j ≠ 0`).

## Model

Fetched tokens `F` (nonempty) keep their logits; each of the `n = |Fᶜ|` unfetched tokens
has a logit anywhere in `[lo, hi]`, independently (`boxTwins`).  On the instance
`baseCache` this is exactly what Cauchy–Schwarz gives for keys in the ball of radius `ρ`
(`twin_logits_mem`), with `[lo, hi] = [-‖q‖ρ/τ, ‖q‖ρ/τ]`, and every vertex of the box is
realized by a consistent cache with keys `±ρ q/‖q‖` (`vertexCache`).  Write `Z` for the
fetched mass, `L = e^lo`, `U = e^hi`, `D_a = Z + aU + (n-a)L` and

  `pairVal a = a U / D_a - a L / D_{n-a}`,

the mass that the twin high on a set `A` of `a` unfetched tokens puts on `A`, minus the mass
that the complementary twin (high exactly off `A`) puts on `A`.

## Results

* `finite_lower_vertex`, `instance_lower`: every certified error is `≥ pairVal a / 2` for
  every `a ≤ n` (two complementary vertex twins, radius ≥ diameter / 2).
* `two_tv_le_vertex`: for the output `blockOut α β` (`α ·` sparse softmax on `F`, the
  constant `β` on each unfetched token), twice the TV error on any twin is at most one of
  two explicit "vertex lines" at some integer `a`.
* `exists_weights`: at a local maximizer `s` of `pairVal` the lines have a common point
  below `pairVal s` (the gradients of the line pairs `(s, n - s)` are opposite, and
  `pairVal` steps are explicit: `pairVal_step`).
* `finite_exact`, `finite_exact_sup`, `instance_exact`, `instance_exact_sup`: the minimax
  certified error is exactly `max_{0 ≤ a ≤ n} pairVal a / 2`, attained by `blockRule α β`.
  Since `pairVal a` is at most the TV distance between two twins (proof of
  `finite_lower_vertex`), the radius here equals half the TV diameter of the twin set; this
  consequence is not stated as a separate theorem.
* Problem (1), `S = univ.erase j`, `j ≠ 0`, `m` keys per block:
  `any_output_exact_iff` — `r*` is the minimax error iff `pairVal (m-1) ≤ pairVal m`;
  `any_output_exact_of_cube` — this holds when `x (2+(k-2)x)³ ≤ (1+(k-1)x)³`;
  `any_output_exact_of_three_le` — so `r*` is exact for every `m` when `k ≥ 3`.
* Problem (2), block `0` unfetched: `block0_exact_m1` — for `m = 1` the exact value is
  `(1/(1+(k-1)x) - 1/k)/2`; `block0_lower` — for `m` keys, at least
  `(1/(1+(km-1)x) - x/((m-1)+(km-m+1)x))/2`; `block0_low_temperature` — for `m ≥ 2` this
  tends to `1/2` as `τ → 0⁺`, so no rule is certified below `1/2` at low temperature.

The radius ≥ diameter / 2 bound and the optimality of a Chebyshev centre are classical in
information-based complexity (Traub, Wasilkowski and Woźniakowski); the two-dimensional
min–max over the vertex lines is elementary linear programming.  What is computed here is
the exact value and an optimal output for this softmax instance.
-/

namespace TauGap.AnyOutputGeneral

open Finset
open scoped BigOperators
open TauGap.MassPrice TauGap.AnyOutput

/-! ## Real algebra of the vertex lines -/

section Algebra

/-- `D_a = Z + a U + (n - a) L`: total mass of a twin whose unfetched tokens are `a` at
weight `U` and `n - a` at weight `L`, the fetched mass being `Z`. -/
noncomputable def bD (Z L U n a : ℝ) : ℝ := Z + a * U + (n - a) * L

/-- `pairVal a = a U / D_a - a L / D_{n-a}`: the mass that the twin with `a` high tokens
puts on them, minus the mass that the complementary twin (those `a` low, the other
`n - a` high) puts on the same tokens. -/
noncomputable def pairVal (Z L U n a : ℝ) : ℝ :=
  a * U / bD Z L U n a - a * L / bD Z L U n (n - a)

/-- Upper line at vertex `a` (case output-fetched-weight `α ≥` true fetched mass). -/
noncomputable def vUp (Z L U n α β a : ℝ) : ℝ :=
  α + n * β - 1 + 2 * (a * U / bD Z L U n a) - 2 * a * β

/-- Lower line at vertex `a` (case `α <` true fetched mass). -/
noncomputable def vLo (Z L U n α β a : ℝ) : ℝ :=
  1 - α + n * β - 2 * ((n - a) * L / bD Z L U n a) - 2 * a * β

variable {Z L U n : ℝ}

theorem bD_mono (hLU : L ≤ U) {a b : ℝ} (h : a ≤ b) : bD Z L U n a ≤ bD Z L U n b := by
  unfold bD; nlinarith

theorem bD_pos (hZ : 0 < Z) (hL : 0 < L) (hLU : L ≤ U) {a : ℝ} (ha : 0 ≤ a) (han : a ≤ n) :
    0 < bD Z L U n a := by
  unfold bD
  have h1 : 0 ≤ a * U := mul_nonneg ha (hL.le.trans hLU)
  have h2 : 0 ≤ (n - a) * L := mul_nonneg (by linarith) hL.le
  linarith

theorem idU {a b : ℝ} (ha : bD Z L U n a ≠ 0) (hb : bD Z L U n b ≠ 0) :
    a * U / bD Z L U n a - b * U / bD Z L U n b =
      (a - b) * (U * bD Z L U n 0) / (bD Z L U n a * bD Z L U n b) := by
  rw [div_sub_div _ _ ha hb]
  congr 1
  unfold bD; ring

theorem idL {a b : ℝ} (ha : bD Z L U n a ≠ 0) (hb : bD Z L U n b ≠ 0) :
    (n - b) * L / bD Z L U n b - (n - a) * L / bD Z L U n a =
      (a - b) * (L * bD Z L U n n) / (bD Z L U n a * bD Z L U n b) := by
  rw [div_sub_div _ _ hb ha, div_eq_div_iff (mul_ne_zero hb ha) (mul_ne_zero ha hb)]
  unfold bD; ring

/-- One step of `pairVal`. -/
theorem pairVal_step {b : ℝ} (h1 : bD Z L U n b ≠ 0) (h2 : bD Z L U n (b + 1) ≠ 0)
    (h3 : bD Z L U n (n - (b + 1)) ≠ 0) (h4 : bD Z L U n (n - b) ≠ 0) :
    pairVal Z L U n (b + 1) - pairVal Z L U n b =
      U * bD Z L U n 0 / (bD Z L U n b * bD Z L U n (b + 1)) -
        L * bD Z L U n n / (bD Z L U n (n - (b + 1)) * bD Z L U n (n - b)) := by
  unfold pairVal
  have e1 := idU (Z := Z) (L := L) (U := U) (n := n) h2 h1
  have e2 := idL (Z := Z) (L := L) (U := U) (n := n) h4 h3
  rw [show n - (n - (b + 1)) = b + 1 by ring, show n - (n - b) = b by ring] at e2
  rw [show (b + 1) * U / bD Z L U n (b + 1) - (b + 1) * L / bD Z L U n (n - (b + 1)) -
      (b * U / bD Z L U n b - b * L / bD Z L U n (n - b)) =
      ((b + 1) * U / bD Z L U n (b + 1) - b * U / bD Z L U n b) -
      ((b + 1) * L / bD Z L U n (n - (b + 1)) - b * L / bD Z L U n (n - b)) by ring,
    e1, e2]
  rw [show b + 1 - b = 1 by ring, show n - b - (n - (b + 1)) = 1 by ring, one_mul, one_mul,
    mul_comm (bD Z L U n (b + 1)), mul_comm (bD Z L U n (n - b))]

theorem vUp_add_vLo (α β s : ℝ) :
    vUp Z L U n α β s + vLo Z L U n α β (n - s) = 2 * pairVal Z L U n s := by
  unfold vUp vLo pairVal
  rw [show n - (n - s) = s by ring]
  ring

/-- **The lines have a common point at the level of a locally optimal pair.**  If the
vertex `s` is a local maximizer of `pairVal` on `{0, …, n}`, there are output weights
`α, β` such that every upper and lower vertex line is at most `pairVal s`. -/
theorem exists_weights {n s : ℕ} (hZ : 0 < Z) (hL : 0 < L) (hLU : L ≤ U) (hs : s ≤ n)
    (hleft : 1 ≤ s → pairVal Z L U n ((s : ℝ) - 1) ≤ pairVal Z L U n s)
    (hright : s + 1 ≤ n → pairVal Z L U n ((s : ℝ) + 1) ≤ pairVal Z L U n s) :
    ∃ α β : ℝ, ∀ a : ℕ, a ≤ n →
      vUp Z L U n α β a ≤ pairVal Z L U n s ∧ vLo Z L U n α β a ≤ pairVal Z L U n s := by
  set N : ℝ := (n : ℝ) with hN
  set S : ℝ := (s : ℝ) with hS
  set D : ℝ → ℝ := bD Z L U N with hD
  have hSN : S ≤ N := by rw [hS, hN]; exact_mod_cast hs
  have hS0 : 0 ≤ S := Nat.cast_nonneg s
  have Dpos : ∀ x, 0 ≤ x → x ≤ N → 0 < D x := fun x h1 h2 => bD_pos hZ hL hLU h1 h2
  have Dmono : ∀ x y, x ≤ y → D x ≤ D y := fun x y h => bD_mono hLU h
  set s' : ℝ := N - S with hs'
  have hs'0 : 0 ≤ s' := by linarith
  have hs'N : s' ≤ N := by linarith
  have hD0 : 0 < D 0 := Dpos 0 le_rfl (by linarith)
  have hDN : 0 < D N := Dpos N (by linarith) le_rfl
  have hDS : 0 < D S := Dpos S hS0 hSN
  have hDS1 : 0 < D (S + 1) := hDS.trans_le (Dmono _ _ (by linarith))
  have hDs' : 0 < D s' := Dpos s' hs'0 hs'N
  have hDs'1 : 0 < D (s' + 1) := hDs'.trans_le (Dmono _ _ (by linarith))
  have hU0 : 0 ≤ U * D 0 := mul_nonneg (hL.le.trans hLU) hD0.le
  have hLN : 0 ≤ L * D N := mul_nonneg hL.le hDN.le
  obtain ⟨Lp, hLp⟩ : ∃ x, x = U * D 0 / (D S * D (S + 1)) := ⟨_, rfl⟩
  obtain ⟨Lm, hLm⟩ : ∃ x, x = L * D N / (D s' * D (s' + 1)) := ⟨_, rfl⟩
  obtain ⟨β, hβ⟩ : ∃ x, x = max Lp Lm := ⟨_, rfl⟩
  obtain ⟨α, hα⟩ : ∃ x, x = pairVal Z L U N S - N * β + 1 - 2 * (S * U / D S) + 2 * S * β :=
    ⟨_, rfl⟩
  have hupS : vUp Z L U N α β S = pairVal Z L U N S := by
    unfold vUp; rw [hα]; ring
  have hlos' : vLo Z L U N α β s' = pairVal Z L U N S := by
    have := vUp_add_vLo (Z := Z) (L := L) (U := U) (n := N) α β S
    rw [hupS] at this
    linarith
  refine ⟨α, β, fun a ha => ?_⟩
  set A : ℝ := (a : ℝ) with hA
  have hA0 : 0 ≤ A := Nat.cast_nonneg a
  have hAN : A ≤ N := by rw [hA, hN]; exact_mod_cast ha
  have hDA : 0 < D A := Dpos A hA0 hAN
  constructor
  · -- upper lines
    have key : vUp Z L U N α β A - vUp Z L U N α β S =
        2 * (A - S) * (U * D 0 / (D A * D S) - β) := by
      have e := idU (Z := Z) (L := L) (U := U) (n := N) hDA.ne' hDS.ne'
      have : vUp Z L U N α β A - vUp Z L U N α β S =
          2 * (A * U / D A - S * U / D S) - 2 * (A - S) * β := by
        unfold vUp; ring
      rw [this, e]; ring
    rcases lt_trichotomy a s with h | h | h
    · -- a < s
      have h1 : A + 1 ≤ S := by rw [hA, hS]; exact_mod_cast h
      have hS1 : 0 ≤ S - 1 := by linarith
      have hDSm : 0 < D (S - 1) := Dpos _ hS1 (by linarith)
      have hstep := pairVal_step (Z := Z) (L := L) (U := U) (n := N) (b := S - 1) hDSm.ne'
        (by rw [sub_add_cancel]; exact hDS.ne')
        (by rw [sub_add_cancel]; exact hDs'.ne')
        (by rw [show N - (S - 1) = s' + 1 by rw [hs']; ring]; exact hDs'1.ne')
      rw [sub_add_cancel, show N - (S - 1) = s' + 1 by rw [hs']; ring, ← hs'] at hstep
      rw [← hD] at hstep
      have hl := hleft (by exact_mod_cast (show 1 ≤ s by omega))
      have hUp1 : Lp ≤ U * D 0 / (D (S - 1) * D S) := by
        rw [hLp]
        apply div_le_div_of_nonneg_left hU0 (mul_pos hDSm hDS)
        rw [mul_comm (D S)]
        exact mul_le_mul_of_nonneg_right (Dmono _ _ (by linarith)) hDS.le
      have hUp2 : Lm ≤ U * D 0 / (D (S - 1) * D S) := by
        rw [hLm]
        linarith
      have hβle : β ≤ U * D 0 / (D A * D S) := by
        rw [hβ]
        refine (max_le hUp1 hUp2).trans ?_
        apply div_le_div_of_nonneg_left hU0 (mul_pos hDA hDS)
        exact mul_le_mul_of_nonneg_right (Dmono _ _ (by linarith)) hDS.le
      have : 2 * (A - S) * (U * D 0 / (D A * D S) - β) ≤ 0 :=
        mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
      linarith
    · subst h
      rw [hupS]
    · -- s < a
      have h1 : S + 1 ≤ A := by rw [hA, hS]; exact_mod_cast h
      have hle : U * D 0 / (D A * D S) ≤ β := by
        rw [hβ]
        refine le_trans ?_ (le_max_left _ _)
        rw [hLp]
        apply div_le_div_of_nonneg_left hU0 (mul_pos hDS hDS1)
        rw [mul_comm (D A)]
        exact mul_le_mul_of_nonneg_left (Dmono _ _ h1) hDS.le
      have : 2 * (A - S) * (U * D 0 / (D A * D S) - β) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
      linarith
  · -- lower lines
    have key : vLo Z L U N α β A - vLo Z L U N α β s' =
        2 * (A - s') * (L * D N / (D A * D s') - β) := by
      have e := idL (Z := Z) (L := L) (U := U) (n := N) hDA.ne' hDs'.ne'
      have : vLo Z L U N α β A - vLo Z L U N α β s' =
          2 * ((N - s') * L / D s' - (N - A) * L / D A) - 2 * (A - s') * β := by
        unfold vLo; ring
      rw [this, e]; ring
    have hcast : ((n - s : ℕ) : ℝ) = s' := by
      rw [Nat.cast_sub hs, hs', hN, hS]
    rcases lt_trichotomy a (n - s) with h | h | h
    · -- a < n - s
      have h1 : A + 1 ≤ s' := by
        rw [← hcast, hA]; exact_mod_cast h
      have hs'1 : 0 ≤ s' - 1 := by linarith
      have hDsm : 0 < D (s' - 1) := Dpos _ hs'1 (by linarith)
      have hsn : s + 1 ≤ n := by omega
      have hstep := pairVal_step (Z := Z) (L := L) (U := U) (n := N) (b := S) hDS.ne'
        hDS1.ne' (by rw [show N - (S + 1) = s' - 1 by rw [hs']; ring]; exact hDsm.ne')
        hDs'.ne'
      rw [show N - (S + 1) = s' - 1 by rw [hs']; ring, ← hs'] at hstep
      rw [← hD] at hstep
      have hr := hright hsn
      have hUm1 : Lm ≤ L * D N / (D (s' - 1) * D s') := by
        rw [hLm]
        apply div_le_div_of_nonneg_left hLN (mul_pos hDsm hDs')
        rw [mul_comm (D s')]
        exact mul_le_mul_of_nonneg_right (Dmono _ _ (by linarith)) hDs'.le
      have hUm2 : Lp ≤ L * D N / (D (s' - 1) * D s') := by
        rw [hLp]
        have : pairVal Z L U N (S + 1) - pairVal Z L U N S ≤ 0 := by
          have := hr; push_cast at this; linarith
        linarith
      have hβle : β ≤ L * D N / (D A * D s') := by
        rw [hβ]
        refine (max_le hUm2 hUm1).trans ?_
        apply div_le_div_of_nonneg_left hLN (mul_pos hDA hDs')
        exact mul_le_mul_of_nonneg_right (Dmono _ _ (by linarith)) hDs'.le
      have : 2 * (A - s') * (L * D N / (D A * D s') - β) ≤ 0 :=
        mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
      linarith
    · have : A = s' := by rw [hA, ← hcast, h]
      rw [this, hlos']
    · have h1 : s' + 1 ≤ A := by
        rw [← hcast, hA]; exact_mod_cast h
      have hle : L * D N / (D A * D s') ≤ β := by
        rw [hβ]
        refine le_trans ?_ (le_max_right _ _)
        rw [hLm]
        apply div_le_div_of_nonneg_left hLN (mul_pos hDs' hDs'1)
        rw [mul_comm (D A)]
        exact mul_le_mul_of_nonneg_left (Dmono _ _ h1) hDs'.le
      have : 2 * (A - s') * (L * D N / (D A * D s') - β) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
      linarith

end Algebra
/-! ## The finite model: a box of unfetched logits -/

section Finite

variable {N : ℕ}

/-- Twins of `s₀` with fetched tokens `F`: the same logits on `F`, any logits in
`[lo, hi]` off `F`. -/
def boxTwins (s₀ : Fin N → ℝ) (F : Finset (Fin N)) (lo hi : ℝ) : Set (Fin N → ℝ) :=
  {s | (∀ i ∈ F, s i = s₀ i) ∧ ∀ i ∉ F, lo ≤ s i ∧ s i ≤ hi}

/-- The output `α · p_F` on the fetched tokens and the constant `β` on every unfetched
token (`p_F` the sparse softmax over `F`).  It need not be a probability vector. -/
noncomputable def blockOut (α β : ℝ) (s : Fin N → ℝ) (F : Finset (Fin N)) : Fin N → ℝ :=
  fun i => if i ∈ F then α * sparseSoftmax s F i else β

private theorem frac_up {Z wA wB x c : ℝ} (hZ : 0 < Z) (hwA : 0 ≤ wA) (hA : wA ≤ x)
    (hc : 0 ≤ c) (hB : c ≤ wB) :
    wA / (Z + wA + wB) ≤ x / (Z + x + c) := by
  have hx : 0 ≤ x := hwA.trans hA
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith [mul_le_mul_of_nonneg_right hA hZ.le, mul_le_mul_of_nonneg_right hA hc,
    mul_le_mul_of_nonneg_left hB hx]

private theorem frac_lo {Z wA wB x c : ℝ} (hZ : 0 < Z) (hwA : 0 ≤ wA) (hA : wA ≤ x)
    (hc : 0 ≤ c) (hB : c ≤ wB) :
    c / (Z + x + c) ≤ wB / (Z + wA + wB) := by
  have hx : 0 ≤ x := hwA.trans hA
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith [mul_le_mul_of_nonneg_right hB hZ.le, mul_le_mul_of_nonneg_left hA hc,
    mul_le_mul_of_nonneg_right hB hx]

/-- **Vertex bound.**  For every twin, twice the TV distance between `blockOut α β` and
the twin's softmax is at most the larger of the two vertex lines at some
`a ∈ {0, …, n}` (`a` = number of unfetched tokens where the twin exceeds `β`). -/
theorem two_tv_le_vertex (s₀ : Fin N → ℝ) {F : Finset (Fin N)} (hF : F.Nonempty) {lo hi : ℝ}
    (α β : ℝ) {s : Fin N → ℝ} (hs : s ∈ boxTwins s₀ F lo hi) :
    ∃ a : ℕ, a ≤ Fᶜ.card ∧
      2 * tvDist (blockOut α β s₀ F) (softmaxDist fun i => Real.exp (s i)) ≤
        max (vUp (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) α β a)
          (vLo (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) α β a) := by
  obtain ⟨hoff, hbox⟩ := hs
  set Z := fetchedMass s₀ F with hZdef
  set L := Real.exp lo with hLdef
  set U := Real.exp hi with hUdef
  have hZ : 0 < Z := fetchedMass_pos hF
  set w : Fin N → ℝ := fun i => Real.exp (s i) with hw
  have hwpos : ∀ i, 0 < w i := fun i => Real.exp_pos _
  have hZF : ∑ i ∈ F, w i = Z := by
    rw [hZdef]; unfold fetchedMass
    exact Finset.sum_congr rfl fun i hi => by simp [w, hoff i hi]
  set Dsum := ∑ i, w i with hDsum
  have hsplit : Dsum = Z + ∑ i ∈ Fᶜ, w i := by rw [← hZF, Finset.sum_add_sum_compl]
  set A := Fᶜ.filter (fun i => β < w i / Dsum) with hAdef
  set B := Fᶜ.filter (fun i => ¬ β < w i / Dsum) with hBdef
  have hcard : A.card + B.card = Fᶜ.card := Finset.filter_card_add_filter_neg_card_eq_card _
  have hwsum : ∑ i ∈ A, w i + ∑ i ∈ B, w i = ∑ i ∈ Fᶜ, w i :=
    Finset.sum_filter_add_sum_filter_not _ _ _
  set wA := ∑ i ∈ A, w i with hwA
  set wB := ∑ i ∈ B, w i with hwB
  have hwA0 : 0 ≤ wA := Finset.sum_nonneg fun i _ => (hwpos i).le
  have hwB0 : 0 ≤ wB := Finset.sum_nonneg fun i _ => (hwpos i).le
  have hDeq : Dsum = Z + wA + wB := by rw [hsplit, ← hwsum]; ring
  have hDpos : 0 < Dsum := by rw [hDeq]; linarith
  have hZne : Z ≠ 0 := hZ.ne'
  have hDne : Dsum ≠ 0 := hDpos.ne'
  refine ⟨A.card, by omega, ?_⟩
  have hsm : ∀ i, softmaxDist w i = w i / Dsum := fun i => rfl
  have h1 : ∑ i ∈ F, |blockOut α β s₀ F i - softmaxDist w i| = |α - Z / Dsum| := by
    have : ∀ i ∈ F, |blockOut α β s₀ F i - softmaxDist w i| = |α - Z / Dsum| * (w i / Z) := by
      intro i hi
      have he : Real.exp (s₀ i) = w i := by simp [w, hoff i hi]
      simp only [blockOut, hi, if_true, sparseSoftmax_of_mem hi, hsm, he]
      rw [show α * (w i / Z) - w i / Dsum = (α - Z / Dsum) * (w i / Z) by field_simp,
        abs_mul, abs_of_pos (div_pos (hwpos i) hZ)]
    rw [Finset.sum_congr rfl this, ← Finset.mul_sum, ← Finset.sum_div, hZF, div_self hZne,
      mul_one]
  have h2 : ∑ i ∈ Fᶜ, |blockOut α β s₀ F i - softmaxDist w i| =
      (wA / Dsum - A.card * β) + (B.card * β - wB / Dsum) := by
    rw [← Finset.sum_filter_add_sum_filter_not Fᶜ (fun i => β < w i / Dsum)]
    have hA' : ∀ i ∈ A, |blockOut α β s₀ F i - softmaxDist w i| = w i / Dsum - β := by
      intro i hi
      obtain ⟨hiF, hlt⟩ := Finset.mem_filter.mp hi
      have hiF' : i ∉ F := by simpa using hiF
      simp only [blockOut, hiF', if_false, hsm]
      rw [abs_sub_comm, abs_of_pos (by linarith)]
    have hB' : ∀ i ∈ B, |blockOut α β s₀ F i - softmaxDist w i| = β - w i / Dsum := by
      intro i hi
      obtain ⟨hiF, hlt⟩ := Finset.mem_filter.mp hi
      have hiF' : i ∉ F := by simpa using hiF
      simp only [blockOut, hiF', if_false, hsm]
      rw [abs_of_nonneg (by push_neg at hlt; linarith)]
    rw [Finset.sum_congr rfl hA', Finset.sum_congr rfl hB', Finset.sum_sub_distrib,
      Finset.sum_sub_distrib, ← Finset.sum_div, ← Finset.sum_div, Finset.sum_const,
      Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul]
  have htv : 2 * tvDist (blockOut α β s₀ F) (softmaxDist w) =
      |α - Z / Dsum| + ((wA / Dsum - A.card * β) + (B.card * β - wB / Dsum)) := by
    unfold tvDist
    rw [← Finset.sum_add_sum_compl F, h1, h2]
    ring
  rw [htv]
  -- vertex comparisons
  have hUb : ∀ i ∈ A, w i ≤ U := fun i hi => by
    have hiF : i ∉ F := by simpa using (Finset.mem_filter.mp hi).1
    exact Real.exp_le_exp.mpr (hbox i hiF).2
  have hLb : ∀ i ∈ B, L ≤ w i := fun i hi => by
    have hiF : i ∉ F := by simpa using (Finset.mem_filter.mp hi).1
    exact Real.exp_le_exp.mpr (hbox i hiF).1
  have hwAle : wA ≤ A.card * U := by
    have := Finset.sum_le_card_nsmul A w U hUb
    rwa [nsmul_eq_mul] at this
  have hwBge : B.card * L ≤ wB := by
    have := Finset.card_nsmul_le_sum B w L hLb
    rwa [nsmul_eq_mul] at this
  have hcR : (B.card : ℝ) = (Fᶜ.card : ℝ) - A.card := by
    rw [← hcard]; push_cast; ring
  have hLpos : 0 < L := Real.exp_pos _
  have hc0 : 0 ≤ (B.card : ℝ) * L := mul_nonneg (Nat.cast_nonneg _) hLpos.le
  have hbD : bD Z L U (Fᶜ.card) (A.card) = Z + A.card * U + B.card * L := by
    unfold bD; rw [hcR]
  have fu := frac_up hZ hwA0 hwAle hc0 hwBge
  have fl := frac_lo hZ hwA0 hwAle hc0 hwBge
  rw [← hDeq, ← hbD] at fu fl
  have hone : Z / Dsum + wA / Dsum + wB / Dsum = 1 := by
    rw [← add_div, ← add_div, ← hDeq, div_self hDne]
  unfold vUp vLo
  rw [← hcR]
  have hβc : (B.card : ℝ) * β = (Fᶜ.card : ℝ) * β - A.card * β := by rw [hcR]; ring
  rcases le_total (Z / Dsum) α with h | h
  · rw [abs_of_nonneg (by linarith)]
    refine le_trans ?_ (le_max_left _ _)
    linarith
  · rw [abs_of_nonpos (by linarith)]
    refine le_trans ?_ (le_max_right _ _)
    linarith

/-- The vertex twin: high (`hi`) on `A`, low (`lo`) on the other unfetched tokens. -/
noncomputable def vertexTwin (s₀ : Fin N → ℝ) (F A : Finset (Fin N)) (lo hi : ℝ) :
    Fin N → ℝ :=
  fun i => if i ∈ F then s₀ i else if i ∈ A then hi else lo

theorem vertexTwin_mem (s₀ : Fin N → ℝ) (F A : Finset (Fin N)) {lo hi : ℝ} (hlh : lo ≤ hi) :
    vertexTwin s₀ F A lo hi ∈ boxTwins s₀ F lo hi := by
  refine ⟨fun i hx => by simp [vertexTwin, hx], fun i hx => ?_⟩
  simp only [vertexTwin, hx, if_false]
  split_ifs
  · exact ⟨hlh, le_rfl⟩
  · exact ⟨le_rfl, hlh⟩

theorem sum_exp_vertexTwin (s₀ : Fin N → ℝ) {F A : Finset (Fin N)} (hA : A ⊆ Fᶜ) (lo hi : ℝ) :
    ∑ i, Real.exp (vertexTwin s₀ F A lo hi i) =
      fetchedMass s₀ F + A.card * Real.exp hi + ((Fᶜ.card : ℝ) - A.card) * Real.exp lo := by
  rw [← Finset.sum_add_sum_compl F, ← Finset.sum_sdiff hA]
  have e1 : ∑ i ∈ F, Real.exp (vertexTwin s₀ F A lo hi i) = fetchedMass s₀ F :=
    Finset.sum_congr rfl fun i hx => by simp [vertexTwin, hx]
  have e2 : ∑ i ∈ A, Real.exp (vertexTwin s₀ F A lo hi i) = A.card * Real.exp hi := by
    rw [Finset.sum_congr rfl fun i hx => (show Real.exp (vertexTwin s₀ F A lo hi i) =
      Real.exp hi by
        have : i ∉ F := by simpa using hA hx
        simp [vertexTwin, this, hx]), Finset.sum_const, nsmul_eq_mul]
  have e3 : ∑ i ∈ Fᶜ \ A, Real.exp (vertexTwin s₀ F A lo hi i) =
      ((Fᶜ.card : ℝ) - A.card) * Real.exp lo := by
    rw [Finset.sum_congr rfl fun i hx => (show Real.exp (vertexTwin s₀ F A lo hi i) =
      Real.exp lo by
        obtain ⟨h1, h2⟩ := Finset.mem_sdiff.mp hx
        have : i ∉ F := by simpa using h1
        simp [vertexTwin, this, h2]), Finset.sum_const, nsmul_eq_mul,
      Finset.card_sdiff_of_subset hA, Nat.cast_sub (Finset.card_le_card hA)]
  rw [e1, e2, e3]; ring

theorem sum_exp_vertexTwin_on (s₀ : Fin N → ℝ) {F A : Finset (Fin N)} (hA : A ⊆ Fᶜ)
    (lo hi : ℝ) : ∑ i ∈ A, Real.exp (vertexTwin s₀ F A lo hi i) = A.card * Real.exp hi := by
  rw [Finset.sum_congr rfl fun i hx => (show Real.exp (vertexTwin s₀ F A lo hi i) =
    Real.exp hi by
      have : i ∉ F := by simpa using hA hx
      simp [vertexTwin, this, hx]), Finset.sum_const, nsmul_eq_mul]

theorem sum_exp_vertexTwin_off (s₀ : Fin N → ℝ) {F A : Finset (Fin N)} (hA : A ⊆ Fᶜ)
    (lo hi : ℝ) :
    ∑ i ∈ A, Real.exp (vertexTwin s₀ F (Fᶜ \ A) lo hi i) = A.card * Real.exp lo := by
  rw [Finset.sum_congr rfl fun i hx => (show Real.exp (vertexTwin s₀ F (Fᶜ \ A) lo hi i) =
    Real.exp lo by
      have : i ∉ F := by simpa using hA hx
      have h2 : i ∉ Fᶜ \ A := fun h => (Finset.mem_sdiff.mp h).2 hx
      simp [vertexTwin, this, h2]), Finset.sum_const, nsmul_eq_mul]

/-- **Lower bound by complementary vertex twins.**  If one output `p` is within `ε` in TV
of the softmax of every vertex twin, then `pairVal a / 2 ≤ ε` for every `a ≤ n`: the twin
high on a set `A` of `a` unfetched tokens and the twin high on the other `n - a` differ in
TV by at least `pairVal a` (their masses on `A`). -/
theorem finite_lower_vertex (s₀ : Fin N → ℝ) {F : Finset (Fin N)} (hF : F.Nonempty)
    (lo hi : ℝ) {p : Fin N → ℝ} {ε : ℝ}
    (hp : ∀ A ⊆ Fᶜ, tvDist p (softmaxDist fun i => Real.exp (vertexTwin s₀ F A lo hi i)) ≤ ε)
    {a : ℕ} (ha : a ≤ Fᶜ.card) :
    pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) a / 2 ≤ ε := by
  obtain ⟨A, hAsub, hAcard⟩ := Finset.exists_subset_card_eq ha
  haveI : Nonempty (Fin N) := ⟨hF.choose⟩
  set t₁ := vertexTwin s₀ F A lo hi
  set t₂ := vertexTwin s₀ F (Fᶜ \ A) lo hi
  have hsub2 : Fᶜ \ A ⊆ Fᶜ := Finset.sdiff_subset
  have hcard2 : ((Fᶜ \ A).card : ℝ) = (Fᶜ.card : ℝ) - a := by
    rw [Finset.card_sdiff_of_subset hAsub, Nat.cast_sub (Finset.card_le_card hAsub), hAcard]
  have hp1 := hp A hAsub
  have hp2 := hp _ hsub2
  have hmax := half_tvDist_le_max p (softmaxDist fun i => Real.exp (t₁ i))
    (softmaxDist fun i => Real.exp (t₂ i))
  have hpos : ∀ (t : Fin N → ℝ) i, 0 < Real.exp (t i) := fun _ _ => Real.exp_pos _
  have hsub := sum_sub_le_tvDist ((softmaxDist_sum (hpos t₁)).trans
    (softmaxDist_sum (hpos t₂)).symm) A
  rw [Finset.sum_sub_distrib] at hsub
  have hs1 : ∑ i ∈ A, softmaxDist (fun i => Real.exp (t₁ i)) i =
      a * Real.exp hi / bD (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) a := by
    unfold softmaxDist
    rw [← Finset.sum_div, sum_exp_vertexTwin_on s₀ hAsub, sum_exp_vertexTwin s₀ hAsub, hAcard]
    unfold bD; ring_nf
  have hs2 : ∑ i ∈ A, softmaxDist (fun i => Real.exp (t₂ i)) i =
      a * Real.exp lo /
        bD (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) ((Fᶜ.card : ℝ) - a) := by
    unfold softmaxDist
    rw [← Finset.sum_div, sum_exp_vertexTwin_off s₀ hAsub, sum_exp_vertexTwin s₀ hsub2,
      hAcard, hcard2]
    unfold bD; ring_nf
  rw [hs1, hs2] at hsub
  unfold pairVal
  have := hmax.trans (max_le hp1 hp2)
  linarith

theorem finite_lower (s₀ : Fin N → ℝ) {F : Finset (Fin N)} (hF : F.Nonempty) {lo hi : ℝ}
    (hlh : lo ≤ hi) {p : Fin N → ℝ} {ε : ℝ}
    (hp : ∀ t ∈ boxTwins s₀ F lo hi, tvDist p (softmaxDist fun i => Real.exp (t i)) ≤ ε)
    {a : ℕ} (ha : a ≤ Fᶜ.card) :
    pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) a / 2 ≤ ε :=
  finite_lower_vertex s₀ hF lo hi (fun A _ => hp _ (vertexTwin_mem s₀ F A hlh)) ha

/-- **Finite model, upper bound.**  If `s ≤ n` is a local maximizer of `pairVal` on
`{0, …, n}`, some `blockOut α β` is within `pairVal s / 2` of the softmax of every twin. -/
theorem finite_upper (s₀ : Fin N → ℝ) {F : Finset (Fin N)} (hF : F.Nonempty) {lo hi : ℝ}
    (hlh : lo ≤ hi) {s : ℕ} (hs : s ≤ Fᶜ.card)
    (hleft : 1 ≤ s → pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card)
      ((s : ℝ) - 1) ≤ pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) s)
    (hright : s + 1 ≤ Fᶜ.card → pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi)
      (Fᶜ.card) ((s : ℝ) + 1) ≤
        pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) s) :
    ∃ α β : ℝ, ∀ t ∈ boxTwins s₀ F lo hi,
      tvDist (blockOut α β s₀ F) (softmaxDist fun i => Real.exp (t i)) ≤
        pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) s / 2 := by
  obtain ⟨α, β, hab⟩ := exists_weights (fetchedMass_pos hF) (Real.exp_pos lo)
    (Real.exp_le_exp.mpr hlh) hs hleft hright
  refine ⟨α, β, fun t ht => ?_⟩
  obtain ⟨a, ha, h⟩ := two_tv_le_vertex s₀ hF α β ht
  have := max_le (hab a ha).1 (hab a ha).2
  linarith

/-- **Finite model, exact radius.**  Let `F` be nonempty, `lo ≤ hi`, `n = |Fᶜ|`,
`Z` the fetched mass, `L = e^lo`, `U = e^hi`.  If `s ≤ n` is a local maximizer of
`a ↦ pairVal a` on `{0, …, n}`, the least `ε` for which one output is within `ε` in TV of
the softmax of every twin is `pairVal s / 2`. -/
theorem finite_exact (s₀ : Fin N → ℝ) {F : Finset (Fin N)} (hF : F.Nonempty) {lo hi : ℝ}
    (hlh : lo ≤ hi) {s : ℕ} (hs : s ≤ Fᶜ.card)
    (hleft : 1 ≤ s → pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card)
      ((s : ℝ) - 1) ≤ pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) s)
    (hright : s + 1 ≤ Fᶜ.card → pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi)
      (Fᶜ.card) ((s : ℝ) + 1) ≤
        pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) s) :
    IsLeast {ε | ∃ p : Fin N → ℝ, ∀ t ∈ boxTwins s₀ F lo hi,
        tvDist p (softmaxDist fun i => Real.exp (t i)) ≤ ε}
      (pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) s / 2) := by
  refine ⟨?_, fun ε ⟨p, hp⟩ => finite_lower s₀ hF hlh hp hs⟩
  obtain ⟨α, β, h⟩ := finite_upper s₀ hF hlh hs hleft hright
  exact ⟨blockOut α β s₀ F, h⟩

/-- **Finite model, exact radius as a maximum.**  The least certifiable `ε` is
`max_{0 ≤ a ≤ n} pairVal a / 2`. -/
theorem finite_exact_sup (s₀ : Fin N → ℝ) {F : Finset (Fin N)} (hF : F.Nonempty) {lo hi : ℝ}
    (hlh : lo ≤ hi) :
    IsLeast {ε | ∃ p : Fin N → ℝ, ∀ t ∈ boxTwins s₀ F lo hi,
        tvDist p (softmaxDist fun i => Real.exp (t i)) ≤ ε}
      ((Finset.range (Fᶜ.card + 1)).sup' ⟨0, by simp⟩
        (fun a : ℕ => pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) a) / 2) := by
  obtain ⟨s, hsmem, hseq⟩ := Finset.exists_mem_eq_sup' (⟨0, by simp⟩ :
    (Finset.range (Fᶜ.card + 1)).Nonempty)
    (fun a : ℕ => pairVal (fetchedMass s₀ F) (Real.exp lo) (Real.exp hi) (Fᶜ.card) a)
  have hs : s ≤ Fᶜ.card := Nat.lt_succ_iff.mp (Finset.mem_range.mp hsmem)
  rw [hseq]
  refine finite_exact s₀ hF hlh hs (fun h1 => ?_) (fun h1 => ?_)
  · have := Finset.le_sup' (fun a : ℕ => pairVal (fetchedMass s₀ F) (Real.exp lo)
      (Real.exp hi) (Fᶜ.card) a) (Finset.mem_range.mpr (show s - 1 < Fᶜ.card + 1 by omega))
    rw [hseq, Nat.cast_sub h1, Nat.cast_one] at this
    exact this
  · have := Finset.le_sup' (fun a : ℕ => pairVal (fetchedMass s₀ F) (Real.exp lo)
      (Real.exp hi) (Fᶜ.card) a) (Finset.mem_range.mpr (show s + 1 < Fᶜ.card + 1 by omega))
    rw [hseq, Nat.cast_add, Nat.cast_one] at this
    exact this

end Finite
/-! ## The price instance: every key free in its ball -/

section Instance

variable {d k m : ℕ}

private theorem g_inner_topKey {q : Vec d} (hq : q ≠ 0) (ρ : ℝ) :
    inner ℝ q (topKey q ρ) = ‖q‖ * ρ := by
  have hn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
  simp only [topKey, inner_smul_right, real_inner_self_eq_norm_sq]
  field_simp

private theorem g_norm_topKey {q : Vec d} (hq : q ≠ 0) {ρ : ℝ} (hρ : 0 ≤ ρ) :
    ‖topKey q ρ‖ = ρ := by
  have hn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
  simp only [topKey, norm_smul, norm_inv, Real.norm_eq_abs, abs_norm, abs_of_nonneg hρ]
  field_simp

private theorem g_sum_tokens_filter (f : Fin k → Fin m → ℝ) (P : Fin k → Prop)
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

/-- The fetched mass of the tokens of `S` is the sum of the block masses over `S`. -/
theorem fetchedMass_tokensOf (q : Vec d) (τ : ℝ) (D : Cache d k m) (S : Finset (Fin k)) :
    fetchedMass (logits q τ D) (tokensOf (m := m) S) = ∑ j ∈ S, blockMass q τ D j := by
  have h := g_sum_tokens_filter (m := m) (fun j t => Real.exp (inner ℝ q (D j t) / τ)) (· ∈ S)
  simpa [fetchedMass, tokensOf, logits, blockMass] using h

theorem card_tokensOf (S : Finset (Fin k)) : (tokensOf (m := m) S).card = S.card * m := by
  have h := g_sum_tokens_filter (m := m) (fun _ _ => (1 : ℝ)) (· ∈ S)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at h
  have hc : univ.filter (· ∈ S) = S := by ext; simp
  rw [hc] at h
  have : ((tokensOf (m := m) S).card : ℝ) = (S.card * m : ℕ) := by
    rw [Nat.cast_mul]; exact h
  exact_mod_cast this

theorem compl_tokensOf (S : Finset (Fin k)) :
    (tokensOf (m := m) S)ᶜ = tokensOf (m := m) Sᶜ := by
  ext i; simp [tokensOf]

theorem tokensOf_nonempty {S : Finset (Fin k)} (hS : S.Nonempty) (hm : 0 < m) :
    (tokensOf (m := m) S).Nonempty := by
  obtain ⟨j, hj⟩ := hS
  refine ⟨finProdFinEquiv (j, ⟨0, hm⟩), ?_⟩
  rw [tokensOf, Finset.mem_filter, Equiv.symm_apply_apply]
  exact ⟨Finset.mem_univ _, hj⟩

/-- A consistent cache agreeing with `baseCache` on `S` has the base logits on the fetched
tokens and logits in `[-‖q‖ρ/τ, ‖q‖ρ/τ]` on the others (Cauchy–Schwarz). -/
theorem twin_logits_mem {q : Vec d} {ρ τ : ℝ} (hτ : 0 < τ) {S : Finset (Fin k)}
    {D' : Cache d k m} (hD' : Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) D')
    (hA : AgreeOn (baseCache q ρ) D' S) :
    logits q τ D' ∈ boxTwins (logits q τ (baseCache (m := m) q ρ)) (tokensOf (m := m) S)
      (-(‖q‖ * ρ) / τ) (‖q‖ * ρ / τ) := by
  refine ⟨fun i hi => ?_, fun i _ => ?_⟩
  · have hj : (finProdFinEquiv.symm i).1 ∈ S := (Finset.mem_filter.mp hi).2
    simp only [logits, hA _ hj]
  · have hnorm : ‖D' (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2‖ ≤ ρ := by
      simpa using hD'.1 (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2
    have hin := (abs_real_inner_le_norm q _).trans
      (mul_le_mul_of_nonneg_left hnorm (norm_nonneg q))
    have h1 := neg_abs_le (inner ℝ q (D' (finProdFinEquiv.symm i).1
      (finProdFinEquiv.symm i).2))
    have h2 := le_abs_self (inner ℝ q (D' (finProdFinEquiv.symm i).1
      (finProdFinEquiv.symm i).2))
    exact ⟨div_le_div_of_nonneg_right (by linarith) hτ.le,
      div_le_div_of_nonneg_right (by linarith) hτ.le⟩

/-- The cache equal to `baseCache` on `S` and, off `S`, at `+ρ q/‖q‖` on the tokens of `A`
and at `-ρ q/‖q‖` on the others. -/
noncomputable def vertexCache (q : Vec d) (ρ : ℝ) (S : Finset (Fin k))
    (A : Finset (Fin (k * m))) : Cache d k m :=
  fun j t => if j ∈ S then baseCache q ρ j t
    else if finProdFinEquiv (j, t) ∈ A then topKey q ρ else -topKey q ρ

theorem vertexCache_consistent {q : Vec d} (hq : q ≠ 0) {ρ : ℝ} (hρ : 0 ≤ ρ) (hm : 0 < m)
    (S : Finset (Fin k)) (A : Finset (Fin (k * m))) :
    Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) (vertexCache (m := m) q ρ S A) := by
  have h : ∀ j t, ‖vertexCache (m := m) q ρ S A j t - 0‖ = ρ := by
    intro j t
    simp only [vertexCache, sub_zero, baseCache, signCache]
    split_ifs <;> simp [g_norm_topKey hq hρ]
  exact ⟨fun j t => (h j t).le, fun j => ⟨⟨0, hm⟩, h j _⟩⟩

theorem vertexCache_agree (q : Vec d) (ρ : ℝ) (S : Finset (Fin k)) (A : Finset (Fin (k * m))) :
    AgreeOn (baseCache q ρ) (vertexCache (m := m) q ρ S A) S := fun j hj => by
  funext t; simp [vertexCache, hj]

theorem logits_vertexCache {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ) (S : Finset (Fin k))
    (A : Finset (Fin (k * m))) :
    logits q τ (vertexCache (m := m) q ρ S A) =
      vertexTwin (logits q τ (baseCache (m := m) q ρ)) (tokensOf (m := m) S) A
        (-(‖q‖ * ρ) / τ) (‖q‖ * ρ / τ) := by
  funext i
  by_cases h : (finProdFinEquiv.symm i).1 ∈ S
  · have hi : i ∈ tokensOf (m := m) S := Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩
    simp only [logits, vertexCache, vertexTwin, h, hi, if_true]
  · have hi : i ∉ tokensOf (m := m) S := fun h' => h (Finset.mem_filter.mp h').2
    have he : finProdFinEquiv ((finProdFinEquiv.symm i).1, (finProdFinEquiv.symm i).2) = i := by
      rw [Prod.mk.eta]; exact Equiv.apply_symm_apply _ _
    simp only [logits, vertexCache, vertexTwin, h, hi, if_false, he]
    split_ifs <;> simp [inner_neg_right, g_inner_topKey hq, neg_div]

/-- The output rule `blockOut α β`: `α` times the sparse softmax on the fetched tokens and
the constant `β` on every unfetched token.  It reads only the fetched keys. -/
noncomputable def blockRule (q : Vec d) (τ : ℝ) (c : Fin k → Vec d) (ρ : Fin k → ℝ)
    (α β : ℝ) : CacheRule c ρ m where
  out D S := blockOut α β (logits q τ D) (tokensOf (m := m) S)
  agree D D' S hD hD' h := by
    have := (sparseRule (m := m) q τ c ρ).agree D D' S hD hD' h
    change sparseSoftmax (logits q τ D) (tokensOf (m := m) S) =
      sparseSoftmax (logits q τ D') (tokensOf (m := m) S) at this
    funext i
    simp only [blockOut, this]

/-- Fetched mass of `baseCache` on `S`. -/
noncomputable def instZ (q : Vec d) (τ ρ : ℝ) (m : ℕ) (S : Finset (Fin k)) : ℝ :=
  fetchedMass (logits q τ (baseCache (m := m) q ρ)) (tokensOf (m := m) S)

/-- Number of unfetched tokens. -/
def instN (k m : ℕ) (S : Finset (Fin k)) : ℕ := (tokensOf (m := m) S)ᶜ.card

/-- `pairVal` on the instance: `L = exp (-‖q‖ρ/τ)`, `U = exp (‖q‖ρ/τ)`. -/
noncomputable def instPair (q : Vec d) (τ ρ : ℝ) (m : ℕ) (S : Finset (Fin k)) (a : ℝ) : ℝ :=
  pairVal (instZ q τ ρ m S) (Real.exp (-(‖q‖ * ρ) / τ)) (Real.exp (‖q‖ * ρ / τ))
    (instN k m S) a

/-- **Instance lower bound.**  For `q ≠ 0`, `ρ ≥ 0`, `m ≥ 1`, nonempty `S` and any `τ`:
if an output rule is certified to `ε` at `(baseCache, S)`, then `instPair a / 2 ≤ ε` for
every `a ≤ n` (`n` the number of unfetched tokens). -/
theorem instance_lower {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hρ : 0 ≤ ρ) (hm : 0 < m)
    (R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m) {S : Finset (Fin k)}
    (hS : S.Nonempty) (hcert : CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) S)
    {a : ℕ} (ha : a ≤ instN k m S) : instPair q τ ρ m S a / 2 ≤ ε := by
  have hbase : Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ)
      (baseCache (m := m) q ρ) :=
    signCache_consistent (m := m) hq hρ hm (fun j : Fin k => j.val = 0)
  refine finite_lower_vertex (logits q τ (baseCache (m := m) q ρ)) (tokensOf_nonempty hS hm)
    (-(‖q‖ * ρ) / τ) (‖q‖ * ρ / τ) (p := R.out (baseCache q ρ) S) (fun A _ => ?_) ha
  have hc := vertexCache_consistent hq hρ hm S A
  have hag := vertexCache_agree (m := m) q ρ S A
  have h := hcert _ hc hag
  rw [← R.agree _ _ S hbase hc hag] at h
  unfold fullSoftmax at h
  rw [logits_vertexCache hq ρ τ S A] at h
  exact h

/-- **Instance upper bound and exact value.**  For `q ≠ 0`, `ρ ≥ 0`, `τ > 0`, `m ≥ 1` and a
nonempty fetched set `S`: if `s ≤ n` is a local maximizer of `instPair` on `{0, …, n}`,
then `instPair s / 2` is the least `ε` for which some output rule is certified to `ε` at
`(baseCache, S)`; the minimizer is `blockRule α β` for suitable `α, β`. -/
theorem instance_exact {q : Vec d} (hq : q ≠ 0) {ρ τ : ℝ} (hρ : 0 ≤ ρ) (hτ : 0 < τ)
    (hm : 0 < m) {S : Finset (Fin k)} (hS : S.Nonempty) {s : ℕ} (hs : s ≤ instN k m S)
    (hleft : 1 ≤ s → instPair q τ ρ m S ((s : ℝ) - 1) ≤ instPair q τ ρ m S s)
    (hright : s + 1 ≤ instN k m S → instPair q τ ρ m S ((s : ℝ) + 1) ≤ instPair q τ ρ m S s) :
    IsLeast {ε | ∃ R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m,
        CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) S}
      (instPair q τ ρ m S s / 2) := by
  refine ⟨?_, fun ε ⟨R, hR⟩ => instance_lower hq hρ hm R hS hR hs⟩
  have hlh : -(‖q‖ * ρ) / τ ≤ ‖q‖ * ρ / τ :=
    div_le_div_of_nonneg_right (by nlinarith [norm_nonneg q]) hτ.le
  obtain ⟨α, β, hab⟩ := finite_upper (logits q τ (baseCache (m := m) q ρ))
    (tokensOf_nonempty hS hm) hlh hs hleft hright
  have hbase : Consistent (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ)
      (baseCache (m := m) q ρ) :=
    signCache_consistent (m := m) hq hρ hm (fun j : Fin k => j.val = 0)
  refine ⟨blockRule q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) α β, fun D' hD' hA => ?_⟩
  rw [← (blockRule (m := m) q τ (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) α β).agree _ _ S
    hbase hD' hA]
  exact hab _ (twin_logits_mem hτ hD' hA)

/-- **Exact minimax certified error on `baseCache`, every nonempty `S`, every `m`.**  For
`q ≠ 0`, `ρ ≥ 0`, `τ > 0`, `m ≥ 1`: the least `ε` for which some output rule is certified
to `ε` at `(baseCache, S)` is `max_{0 ≤ a ≤ n} instPair a / 2`. -/
theorem instance_exact_sup {q : Vec d} (hq : q ≠ 0) {ρ τ : ℝ} (hρ : 0 ≤ ρ) (hτ : 0 < τ)
    (hm : 0 < m) {S : Finset (Fin k)} (hS : S.Nonempty) :
    IsLeast {ε | ∃ R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m,
        CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) S}
      ((Finset.range (instN k m S + 1)).sup' ⟨0, by simp⟩
        (fun a : ℕ => instPair q τ ρ m S a) / 2) := by
  obtain ⟨s, hsmem, hseq⟩ := Finset.exists_mem_eq_sup' (⟨0, by simp⟩ :
    (Finset.range (instN k m S + 1)).Nonempty) (fun a : ℕ => instPair q τ ρ m S a)
  have hs : s ≤ instN k m S := Nat.lt_succ_iff.mp (Finset.mem_range.mp hsmem)
  rw [hseq]
  refine instance_exact hq hρ hτ hm hS hs (fun h1 => ?_) (fun h1 => ?_)
  · have := Finset.le_sup' (fun a : ℕ => instPair q τ ρ m S a)
      (Finset.mem_range.mpr (show s - 1 < instN k m S + 1 by omega))
    rw [hseq, Nat.cast_sub h1, Nat.cast_one] at this
    exact this
  · have := Finset.le_sup' (fun a : ℕ => instPair q τ ρ m S a)
      (Finset.mem_range.mpr (show s + 1 < instN k m S + 1 by omega))
    rw [hseq, Nat.cast_add, Nat.cast_one] at this
    exact this

/-! ### Closed forms on the price instance -/

private theorem g_exp_neg_eq (a τ : ℝ) :
    Real.exp (-a / τ) = Real.exp (a / τ) * Real.exp (-2 * a / τ) := by
  rw [← Real.exp_add]; congr 1; ring

theorem blockMass_base {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ) (i : Fin k) :
    blockMass q τ (baseCache (m := m) q ρ) i =
      if i.val = 0 then (m : ℝ) * Real.exp (‖q‖ * ρ / τ)
      else (m : ℝ) * (Real.exp (‖q‖ * ρ / τ) * Real.exp (-2 * (‖q‖ * ρ) / τ)) := by
  rw [← g_exp_neg_eq]
  by_cases hj : i.val = 0 <;>
    simp [blockMass, baseCache, signCache, hj, inner_neg_right, g_inner_topKey hq]

theorem instN_erase (j : Fin k) : instN k m (univ.erase j) = m := by
  unfold instN
  rw [compl_tokensOf, card_tokensOf]
  have : (univ.erase j)ᶜ = {j} := by ext; simp
  rw [this, Finset.card_singleton, one_mul]

/-- Fetched mass off a block `j ≠ 0`: `m A + (k-2) m A x`. -/
theorem instZ_erase {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ) (hk : 2 ≤ k) {j : Fin k}
    (hj : j.val ≠ 0) :
    instZ q τ ρ m (univ.erase j) =
      (m : ℝ) * Real.exp (‖q‖ * ρ / τ) + ((k : ℝ) - 2) *
        ((m : ℝ) * (Real.exp (‖q‖ * ρ / τ) * Real.exp (-2 * (‖q‖ * ρ) / τ))) := by
  unfold instZ
  rw [fetchedMass_tokensOf]
  set a : Fin k := ⟨0, by omega⟩
  have ha : a ∈ univ.erase j :=
    Finset.mem_erase.mpr ⟨fun h => hj (by rw [← h]), Finset.mem_univ _⟩
  rw [← Finset.add_sum_erase _ _ ha, blockMass_base hq]
  have hrest : ∀ i ∈ (univ.erase j).erase a, blockMass q τ (baseCache (m := m) q ρ) i =
      (m : ℝ) * (Real.exp (‖q‖ * ρ / τ) * Real.exp (-2 * (‖q‖ * ρ) / τ)) := by
    intro i hi
    rw [blockMass_base hq]
    have : ¬ i.val = 0 := fun h => Finset.ne_of_mem_erase hi (Fin.ext h)
    simp [this]
  rw [Finset.sum_congr rfl hrest, Finset.sum_const, Finset.card_erase_of_mem ha,
    Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, show k - 1 - 1 = k - 2 by omega, Nat.cast_sub hk]
  simp [a]

/-- Fetched mass off block `0`: `(k-1) m A x`. -/
theorem instZ_erase_zero {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ) (hk : 1 ≤ k) :
    instZ q τ ρ m (univ.erase (⟨0, by omega⟩ : Fin k)) =
      ((k : ℝ) - 1) *
        ((m : ℝ) * (Real.exp (‖q‖ * ρ / τ) * Real.exp (-2 * (‖q‖ * ρ) / τ))) := by
  unfold instZ
  rw [fetchedMass_tokensOf]
  have hrest : ∀ i ∈ univ.erase (⟨0, by omega⟩ : Fin k),
      blockMass q τ (baseCache (m := m) q ρ) i =
      (m : ℝ) * (Real.exp (‖q‖ * ρ / τ) * Real.exp (-2 * (‖q‖ * ρ) / τ)) := by
    intro i hi
    rw [blockMass_base hq]
    have : ¬ i.val = 0 := fun h => Finset.ne_of_mem_erase hi (Fin.ext h)
    simp [this]
  rw [Finset.sum_congr rfl hrest, Finset.sum_const,
    Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, Nat.cast_sub hk, Nat.cast_one]

/-- If `L (Z + nU)³ ≤ U (Z + nL)³` (and `n ≥ 1`), then `a = n` is a local maximizer:
`pairVal (n-1) ≤ pairVal n`. -/
theorem pairVal_pred_le_of_cube {Z L U n : ℝ} (hZ : 0 < Z) (hL : 0 < L) (hLU : L ≤ U)
    (hn : 1 ≤ n) (hcube : L * (Z + n * U) ^ 3 ≤ U * (Z + n * L) ^ 3) :
    pairVal Z L U n (n - 1) ≤ pairVal Z L U n n := by
  have Dpos : ∀ x, 0 ≤ x → x ≤ n → 0 < bD Z L U n x := fun x h1 h2 => bD_pos hZ hL hLU h1 h2
  have h0 := Dpos 0 le_rfl (by linarith)
  have h1 := Dpos 1 zero_le_one hn
  have hn1 := Dpos (n - 1) (by linarith) (by linarith)
  have hnn := Dpos n (by linarith) le_rfl
  have hstep := pairVal_step (Z := Z) (L := L) (U := U) (n := n) (b := n - 1) hn1.ne'
    (by rw [sub_add_cancel]; exact hnn.ne') (by rw [sub_add_cancel, sub_self]; exact h0.ne')
    (by rw [show n - (n - 1) = 1 by ring]; exact h1.ne')
  rw [sub_add_cancel, sub_self, show n - (n - 1) = 1 by ring] at hstep
  have e0 : bD Z L U n 0 = Z + n * L := by unfold bD; ring
  have en : bD Z L U n n = Z + n * U := by unfold bD; ring
  have m1 : bD Z L U n (n - 1) ≤ bD Z L U n n := bD_mono hLU (by linarith)
  have m2 : bD Z L U n 0 ≤ bD Z L U n 1 := bD_mono hLU zero_le_one
  have key : L * bD Z L U n n / (bD Z L U n 0 * bD Z L U n 1) ≤
      U * bD Z L U n 0 / (bD Z L U n (n - 1) * bD Z L U n n) := by
    rw [div_le_div_iff₀ (mul_pos h0 h1) (mul_pos hn1 hnn)]
    have c1 : L * bD Z L U n n * (bD Z L U n (n - 1) * bD Z L U n n) ≤
        L * bD Z L U n n ^ 3 := by
      have := mul_le_mul_of_nonneg_left m1 (mul_nonneg hL.le (sq_nonneg _) : 0 ≤ L * bD Z L U n n ^ 2)
      nlinarith
    have c2 : U * bD Z L U n 0 ^ 3 ≤ U * bD Z L U n 0 * (bD Z L U n 0 * bD Z L U n 1) := by
      have := mul_le_mul_of_nonneg_left m2
        (mul_nonneg (hL.le.trans hLU) (sq_nonneg _) : 0 ≤ U * bD Z L U n 0 ^ 2)
      nlinarith
    rw [en] at c1; rw [e0] at c2
    rw [en, e0] at *
    linarith
  linarith

/-- For `k ≥ 3` and `0 < x ≤ 1`: `x (2 + (k-2) x)³ ≤ (1 + (k-1) x)³`. -/
theorem cube_of_three_le {k : ℝ} (hk : 3 ≤ k) {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    x * (2 + (k - 2) * x) ^ 3 ≤ (1 + (k - 1) * x) ^ 3 := by
  set e := k - 3 with he
  have he0 : 0 ≤ e := by linarith
  have key : (1 + (k - 1) * x) ^ 3 - x * (2 + (k - 2) * x) ^ 3 =
      (1 - x) ^ 3 * (1 + x) + 3 * e * x * (1 - x ^ 3) + 3 * e ^ 2 * x ^ 2 * (1 - x ^ 2) +
        e ^ 3 * x ^ 3 * (1 - x) := by
    rw [he]; ring
  have t1 : 0 ≤ (1 - x) ^ 3 * (1 + x) := mul_nonneg (pow_nonneg (by linarith) _) (by linarith)
  have hx3 : x ^ 3 ≤ 1 := pow_le_one₀ hx0 hx1
  have hx2 : x ^ 2 ≤ 1 := pow_le_one₀ hx0 hx1
  have t2 : 0 ≤ 3 * e * x * (1 - x ^ 3) :=
    mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) he0) hx0) (by linarith)
  have t3 : 0 ≤ 3 * e ^ 2 * x ^ 2 * (1 - x ^ 2) :=
    mul_nonneg (by positivity) (by linarith)
  have t4 : 0 ≤ e ^ 3 * x ^ 3 * (1 - x) := mul_nonneg (by positivity) (by linarith)
  linarith

/-- On the instance with `S = univ.erase j`, `j ≠ 0`: `instPair m = 2 r*`. -/
theorem instPair_erase_top {q : Vec d} (hq : q ≠ 0) (ρ τ : ℝ) (hk : 2 ≤ k) (hm : 0 < m)
    {j : Fin k} (hj : j.val ≠ 0) :
    instPair q τ ρ m (univ.erase j) (m : ℝ) = 2 * radiusThreshold k q ρ τ := by
  unfold instPair pairVal bD
  rw [instZ_erase hq ρ τ hk hj, instN_erase, sub_self, g_exp_neg_eq]
  unfold radiusThreshold radiusThresholdOf
  set A := Real.exp (‖q‖ * ρ / τ)
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ)
  have hA : 0 < A := Real.exp_pos _
  have hx : 0 < x := Real.exp_pos _
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have hD : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  have hD' : 0 < 2 + ((k : ℝ) - 2) * x := by nlinarith
  have e1 : (m : ℝ) * A / ((m : ℝ) * A + ((k : ℝ) - 2) * ((m : ℝ) * (A * x)) +
      (m : ℝ) * A + 0 * (A * x)) = 1 / (2 + ((k : ℝ) - 2) * x) := by
    rw [div_eq_div_iff (by nlinarith [mul_pos hmR hA, mul_pos (mul_pos hmR hA) hx]) hD'.ne']
    ring
  have e2 : (m : ℝ) * (A * x) / ((m : ℝ) * A + ((k : ℝ) - 2) * ((m : ℝ) * (A * x)) +
      0 * A + (m : ℝ) * (A * x)) = x / (1 + ((k : ℝ) - 1) * x) := by
    rw [div_eq_div_iff (by nlinarith [mul_pos hmR hA, mul_pos (mul_pos hmR hA) hx]) hD.ne']
    ring
  rw [sub_zero, e1, e2]
  rw [div_sub_div _ _ hD'.ne' hD.ne', mul_div_assoc', div_eq_div_iff (mul_ne_zero hD'.ne' hD.ne')
    (mul_ne_zero (mul_ne_zero two_ne_zero hD.ne') hD'.ne')]
  ring

/-- **Problem (1): the any-output price `r*` is exact for every block size `m`.**  On
`baseCache` with `k ≥ 2` blocks of `m ≥ 1` keys, `q ≠ 0`, `ρ ≥ 0`, `τ > 0`, and fetched set
`univ.erase j`, `j ≠ 0`, under the cube condition
`x (2 + (k-2) x)³ ≤ (1 + (k-1) x)³` (`x = exp (-2‖q‖ρ/τ)`): `r*` is the least `ε` for
which some output rule is certified to `ε`.  The unfetched block's keys range freely and
independently over the ball. -/
theorem any_output_exact_of_cube {q : Vec d} (hq : q ≠ 0) {ρ τ : ℝ} (hk : 2 ≤ k)
    (hρ : 0 ≤ ρ) (hτ : 0 < τ) (hm : 0 < m) {j : Fin k} (hj : j.val ≠ 0)
    (hcube : Real.exp (-2 * (‖q‖ * ρ) / τ) *
        (2 + ((k : ℝ) - 2) * Real.exp (-2 * (‖q‖ * ρ) / τ)) ^ 3 ≤
      (1 + ((k : ℝ) - 1) * Real.exp (-2 * (‖q‖ * ρ) / τ)) ^ 3) :
    IsLeast {ε | ∃ R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m,
        CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) (univ.erase j)}
      (radiusThreshold k q ρ τ) := by
  have hval := instPair_erase_top (m := m) hq ρ τ hk hm hj
  have hN := instN_erase (k := k) (m := m) j
  have hs : m ≤ instN k m (univ.erase j) := hN.ge
  have h := instance_exact hq hρ hτ hm (S := univ.erase j)
    ⟨⟨0, by omega⟩, Finset.mem_erase.mpr ⟨fun h => hj (by rw [← h]), Finset.mem_univ _⟩⟩ hs
    (fun h1 => ?_) (fun h1 => by omega)
  · rw [hval, show 2 * radiusThreshold k q ρ τ / 2 = radiusThreshold k q ρ τ by ring] at h
    exact h
  · -- left neighbour from the cube condition
    unfold instPair
    rw [hN]
    have hmR : (1 : ℝ) ≤ m := by exact_mod_cast h1
    set A := Real.exp (‖q‖ * ρ / τ)
    set x := Real.exp (-2 * (‖q‖ * ρ) / τ)
    have hA : 0 < A := Real.exp_pos _
    have hx : 0 < x := Real.exp_pos _
    have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
    have hZ : 0 < instZ q τ ρ m (univ.erase j) := by
      rw [instZ_erase hq ρ τ hk hj]
      have : 0 ≤ ((k : ℝ) - 2) * ((m : ℝ) * (A * x)) := by
        apply mul_nonneg (by linarith); positivity
      nlinarith
    have hLU : Real.exp (-(‖q‖ * ρ) / τ) ≤ A :=
      Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (by nlinarith [norm_nonneg q]) hτ.le)
    apply pairVal_pred_le_of_cube hZ (Real.exp_pos _) hLU hmR
    rw [instZ_erase hq ρ τ hk hj, g_exp_neg_eq]
    have e1 : A * x * ((m : ℝ) * A + ((k : ℝ) - 2) * ((m : ℝ) * (A * x)) + (m : ℝ) * A) ^ 3 =
        ((m : ℝ) ^ 3 * A ^ 4) * (x * (2 + ((k : ℝ) - 2) * x) ^ 3) := by ring
    have e2 : A * ((m : ℝ) * A + ((k : ℝ) - 2) * ((m : ℝ) * (A * x)) + (m : ℝ) * (A * x)) ^ 3 =
        ((m : ℝ) ^ 3 * A ^ 4) * (1 + ((k : ℝ) - 1) * x) ^ 3 := by ring
    rw [e1, e2]
    exact mul_le_mul_of_nonneg_left hcube (by positivity)

/-- **Problem (1), `k ≥ 3`: `r*` is exact for every `m`, `ρ ≥ 0` and `τ > 0`.** -/
theorem any_output_exact_of_three_le {q : Vec d} (hq : q ≠ 0) {ρ τ : ℝ} (hk : 3 ≤ k)
    (hρ : 0 ≤ ρ) (hτ : 0 < τ) (hm : 0 < m) {j : Fin k} (hj : j.val ≠ 0) :
    IsLeast {ε | ∃ R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m,
        CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) (univ.erase j)}
      (radiusThreshold k q ρ τ) := by
  refine any_output_exact_of_cube hq (by omega) hρ hτ hm hj ?_
  have hx1 : Real.exp (-2 * (‖q‖ * ρ) / τ) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    exact div_nonpos_of_nonpos_of_nonneg (by nlinarith [norm_nonneg q]) hτ.le
  exact cube_of_three_le (by exact_mod_cast hk) (Real.exp_pos _).le hx1

/-- **Problem (1), exact criterion.**  With `S = univ.erase j`, `j ≠ 0`, `m ≥ 1`: `r*` is the
minimax certified error iff `a = m` is a local maximizer of `instPair`, i.e.
`instPair (m-1) ≤ instPair m`.  When this fails, every certified rule has error at least
`instPair (m-1) / 2 > r*`. -/
theorem any_output_exact_iff {q : Vec d} (hq : q ≠ 0) {ρ τ : ℝ} (hk : 2 ≤ k)
    (hρ : 0 ≤ ρ) (hτ : 0 < τ) (hm : 0 < m) {j : Fin k} (hj : j.val ≠ 0) :
    IsLeast {ε | ∃ R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m,
        CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) (univ.erase j)}
      (radiusThreshold k q ρ τ) ↔
    instPair q τ ρ m (univ.erase j) ((m : ℝ) - 1) ≤ instPair q τ ρ m (univ.erase j) m := by
  have hval := instPair_erase_top (m := m) hq ρ τ hk hm hj
  have hN := instN_erase (k := k) (m := m) j
  have hS : (univ.erase j).Nonempty :=
    ⟨⟨0, by omega⟩, Finset.mem_erase.mpr ⟨fun h => hj (by rw [← h]), Finset.mem_univ _⟩⟩
  constructor
  · rintro ⟨⟨R, hR⟩, -⟩
    have h := instance_lower hq hρ hm R hS hR (a := m - 1) (by omega)
    rw [Nat.cast_sub hm, Nat.cast_one] at h
    linarith
  · intro h
    have := instance_exact hq hρ hτ hm hS (s := m) hN.ge (fun _ => h) (fun h1 => by omega)
    rw [hval, show 2 * radiusThreshold k q ρ τ / 2 = radiusThreshold k q ρ τ by ring] at this
    exact this

private theorem g_exp_le_one {q : Vec d} {ρ τ : ℝ} (hρ : 0 ≤ ρ) (hτ : 0 < τ) :
    Real.exp (-2 * (‖q‖ * ρ) / τ) ≤ 1 := by
  rw [Real.exp_le_one_iff]
  exact div_nonpos_of_nonpos_of_nonneg (by nlinarith [norm_nonneg q]) hτ.le

/-- **Problem (2), one unfetched block of one key, block `0` unfetched.**  With `m = 1`,
`k ≥ 2`, `q ≠ 0`, `ρ ≥ 0`, `τ > 0` and `S = univ.erase 0`: the minimax certified error is
exactly `(1/(1+(k-1)x) - 1/k) / 2`, which exceeds `r*` by `(k-2)(1-x)²/(2kDD')`
(`TauGap.AnyOutput.two_radius_le_tv_allBottom`). -/
theorem block0_exact_m1 {q : Vec d} (hq : q ≠ 0) {ρ τ : ℝ} (hk : 2 ≤ k) (hρ : 0 ≤ ρ)
    (hτ : 0 < τ) :
    IsLeast {ε | ∃ R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) 1,
        CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) (univ.erase ⟨0, by omega⟩)}
      ((1 / (1 + ((k : ℝ) - 1) * Real.exp (-2 * (‖q‖ * ρ) / τ)) - 1 / (k : ℝ)) / 2) := by
  have hN := instN_erase (k := k) (m := 1) (⟨0, by omega⟩ : Fin k)
  have hS : (univ.erase (⟨0, by omega⟩ : Fin k)).Nonempty :=
    ⟨⟨1, by omega⟩, Finset.mem_erase.mpr ⟨by simp [Fin.ext_iff], Finset.mem_univ _⟩⟩
  set A := Real.exp (‖q‖ * ρ / τ)
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ)
  have hA : 0 < A := Real.exp_pos _
  have hx : 0 < x := Real.exp_pos _
  have hx1 : x ≤ 1 := g_exp_le_one hρ hτ
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have hD : 0 < 1 + ((k : ℝ) - 1) * x := by nlinarith
  have hval : instPair q τ ρ 1 (univ.erase (⟨0, by omega⟩ : Fin k)) 1 =
      1 / (1 + ((k : ℝ) - 1) * x) - 1 / (k : ℝ) := by
    unfold instPair pairVal bD
    rw [instZ_erase_zero hq ρ τ (by omega), hN, g_exp_neg_eq]
    simp only [Nat.cast_one, sub_self, one_mul, zero_mul, add_zero, sub_zero]
    have e1 : A / (((k : ℝ) - 1) * (A * x) + A) = 1 / (1 + ((k : ℝ) - 1) * x) := by
      rw [div_eq_div_iff (by nlinarith [mul_pos hA hx]) hD.ne']; ring
    have e2 : A * x / (((k : ℝ) - 1) * (A * x) + A * x) = 1 / (k : ℝ) := by
      rw [div_eq_div_iff (by nlinarith [mul_pos hA hx]) (by positivity)]; ring
    rw [e1, e2]
  have hs : 1 ≤ instN k 1 (univ.erase (⟨0, by omega⟩ : Fin k)) := hN.ge
  have h := instance_exact hq hρ hτ one_pos hS (s := 1) hs (fun _ => ?_) (fun h1 => by omega)
  · rw [Nat.cast_one, hval] at h; exact h
  · rw [Nat.cast_one, hval, sub_self]
    unfold instPair pairVal
    simp only [zero_mul, zero_div, sub_zero]
    rw [sub_nonneg]
    apply one_div_le_one_div_of_le hD
    nlinarith

/-- **Problem (2), block `0` unfetched, `m` keys per block: lower bound.**  For `k ≥ 2`,
`m ≥ 1`, `q ≠ 0`, `ρ ≥ 0`, any `τ`, every output rule certified to `ε` at
`(baseCache, univ.erase 0)` has
`ε ≥ (1/(1 + (km-1) x) - x/((m-1) + (km-m+1) x)) / 2`
(the complementary twins with one key of block `0` high versus all but one high). -/
theorem block0_lower {q : Vec d} (hq : q ≠ 0) {ρ τ ε : ℝ} (hk : 2 ≤ k) (hρ : 0 ≤ ρ)
    (hm : 0 < m) (R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m)
    (hcert : CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) (univ.erase ⟨0, by omega⟩)) :
    (1 / (1 + ((k : ℝ) * m - 1) * Real.exp (-2 * (‖q‖ * ρ) / τ)) -
        Real.exp (-2 * (‖q‖ * ρ) / τ) /
          (((m : ℝ) - 1) + ((k : ℝ) * m - m + 1) * Real.exp (-2 * (‖q‖ * ρ) / τ))) / 2 ≤ ε := by
  have hN := instN_erase (k := k) (m := m) (⟨0, by omega⟩ : Fin k)
  have hS : (univ.erase (⟨0, by omega⟩ : Fin k)).Nonempty :=
    ⟨⟨1, by omega⟩, Finset.mem_erase.mpr ⟨by simp [Fin.ext_iff], Finset.mem_univ _⟩⟩
  have h := instance_lower hq hρ hm R hS hcert (a := 1) (by omega)
  set A := Real.exp (‖q‖ * ρ / τ)
  set x := Real.exp (-2 * (‖q‖ * ρ) / τ)
  have hA : 0 < A := Real.exp_pos _
  have hx : 0 < x := Real.exp_pos _
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have hmR : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hval : instPair q τ ρ m (univ.erase (⟨0, by omega⟩ : Fin k)) 1 =
      1 / (1 + ((k : ℝ) * m - 1) * x) - x / (((m : ℝ) - 1) + ((k : ℝ) * m - m + 1) * x) := by
    unfold instPair pairVal bD
    rw [instZ_erase_zero hq ρ τ (by omega), hN, g_exp_neg_eq]
    have hkm : 0 ≤ (k : ℝ) * m - m := by nlinarith
    have e1 : 1 * A / (((k : ℝ) - 1) * ((m : ℝ) * (A * x)) + 1 * A + ((m : ℝ) - 1) * (A * x)) =
        1 / (1 + ((k : ℝ) * m - 1) * x) := by
      rw [div_eq_div_iff (by nlinarith [mul_pos hA hx]) (by nlinarith)]; ring
    have e2 : 1 * (A * x) / (((k : ℝ) - 1) * ((m : ℝ) * (A * x)) + ((m : ℝ) - 1) * A +
        ((m : ℝ) - ((m : ℝ) - 1)) * (A * x)) =
        x / (((m : ℝ) - 1) + ((k : ℝ) * m - m + 1) * x) := by
      rw [div_eq_div_iff (by nlinarith [mul_pos hA hx]) (by nlinarith)]; ring
    rw [e1, e2]
  rw [Nat.cast_one, hval] at h
  exact h

/-- **Block `0` unfetched, `m ≥ 2`, low temperature: certification collapses.**  For
`q ≠ 0`, `ρ > 0`, `k ≥ 2`, `m ≥ 2` and any `ε < 1/2`: for all sufficiently small `τ > 0`,
no output rule is certified to `ε` at `(baseCache, univ.erase 0)`.  (With `m = 1` the
minimax error tends to `(1 - 1/k)/2` instead, `block0_exact_m1`.) -/
theorem block0_low_temperature {q : Vec d} (hq : q ≠ 0) {ρ ε : ℝ} (hk : 2 ≤ k) (hρ : 0 < ρ)
    (hm : 2 ≤ m) (hε : ε < 1 / 2) :
    ∀ᶠ τ in nhdsWithin (0 : ℝ) (Set.Ioi 0),
      ∀ R : CacheRule (fun _ : Fin k => (0 : Vec d)) (fun _ => ρ) m,
        ¬ CertifiedAt R (fullSoftmax q τ) ε (baseCache q ρ) (univ.erase ⟨0, by omega⟩) := by
  have hqρ : 0 < ‖q‖ * ρ := mul_pos (norm_pos_iff.mpr hq) hρ
  have hlim : Filter.Tendsto (fun τ : ℝ => Real.exp (-2 * (‖q‖ * ρ) / τ))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
    have h1 : Filter.Tendsto (fun τ : ℝ => τ⁻¹) (nhdsWithin 0 (Set.Ioi 0)) Filter.atTop :=
      tendsto_inv_nhdsGT_zero
    have h2 : Filter.Tendsto (fun τ : ℝ => -2 * (‖q‖ * ρ) / τ) (nhdsWithin 0 (Set.Ioi 0))
        Filter.atBot := by
      have := h1.const_mul_atTop_of_neg (r := -2 * (‖q‖ * ρ)) (by linarith)
      simpa [div_eq_mul_inv] using this
    exact Real.tendsto_exp_atBot.comp h2
  have hm1 : (0 : ℝ) < (m : ℝ) - 1 := by
    have : (2 : ℝ) ≤ m := by exact_mod_cast hm
    linarith
  have hf : Filter.Tendsto (fun τ : ℝ =>
      (1 / (1 + ((k : ℝ) * m - 1) * Real.exp (-2 * (‖q‖ * ρ) / τ)) -
        Real.exp (-2 * (‖q‖ * ρ) / τ) /
          (((m : ℝ) - 1) + ((k : ℝ) * m - m + 1) * Real.exp (-2 * (‖q‖ * ρ) / τ))) / 2)
      (nhdsWithin 0 (Set.Ioi 0))
      (nhds ((1 / (1 + ((k : ℝ) * m - 1) * 0) - 0 / (((m : ℝ) - 1) +
        ((k : ℝ) * m - m + 1) * 0)) / 2)) := by
    refine Filter.Tendsto.div_const ?_ _
    refine Filter.Tendsto.sub ?_ ?_
    · exact tendsto_const_nhds.div (tendsto_const_nhds.add (tendsto_const_nhds.mul hlim))
        (by norm_num)
    · exact hlim.div (tendsto_const_nhds.add (tendsto_const_nhds.mul hlim)) (by
        simp only [mul_zero, add_zero]; exact hm1.ne')
  have hval : (1 / (1 + ((k : ℝ) * m - 1) * 0) - 0 / (((m : ℝ) - 1) +
      ((k : ℝ) * m - m + 1) * 0)) / 2 = 1 / 2 := by norm_num
  rw [hval] at hf
  filter_upwards [(tendsto_order.1 hf).1 ε hε] with τ hτ
  intro R hR
  have := block0_lower hq (by omega) hρ.le (by omega) R hR
  linarith

end Instance

end TauGap.AnyOutputGeneral
