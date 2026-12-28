import TauGap.AdaptiveFetch

/-!
# TauGap.RopeCertificate

Two refinements of the cluster-mass certificate of `TauGap.AdaptiveFetch`.

* **Whitened (gauge) certificates.**  Attention scores are invariant under the
  contragredient action of `GL(d)`: `⟨q,k⟩ = ⟨A q, A⁻ᵀ k⟩`.  The certificate `‖q‖ * ρ` is
  not invariant, so any choice of `A` gives a valid (and possibly tighter) certificate
  `|⟨q, k - c⟩| ≤ ‖A q‖ * ‖A⁻ᵀ (k - c)‖`.  We state this for an abstract pair `(A, B)`
  with `⟨A x, B y⟩ = ⟨x, y⟩` (the defining property of `B = A⁻ᵀ`), prove that every
  invertible continuous linear map supplies such a pair with `B = (A⁻¹)†`, give the
  matrix form `(A q) ⬝ ((A⁻¹)ᵀ k) = q ⬝ k`, and derive the whitened cluster-mass bound.
  With `A = B = id` it is literally `TauGap.cluster_mass_upper_bound`
  (`cluster_mass_upper_bound_of_whitened`).

* **RoPE certificates.**  Rotary position embedding (Su et al., *RoFormer*) on
  `d = 2 * B` coordinates is modelled as a block-diagonal rotation: coordinates are
  indexed by `Fin B × Fin 2` (band `b`, plane coordinate `0/1`) and band `b` is rotated
  by the angle `m * θ b` at position `m`.  We prove the relative-position identity
  `⟨R m q, R m' k⟩ = ⟨q, R (m' - m) k⟩`, that each `R m` is an isometry, the position-drift
  bound `‖R m' k - R m₀ k‖ ≤ |m' - m₀| * sqrt (∑_b θ_b² ‖k_b‖²)`, and the resulting
  RoPE block certificate for a contiguous block of positions `[m₀, m₀ + L]` sharing a
  content centroid `c`: the block mass is at most
  `|C| * exp (⟨q, R (m₀ - m) c⟩ + R_q * (ρ + L * sqrt (∑_b θ_b² ‖c_b‖²)))`.

All statements here hold for real positions `m`; integer positions are a special case.
-/

namespace TauGap

open Finset
open scoped BigOperators

/-! ## Whitened (gauge) certificates -/

section Gauge

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Gauge Cauchy–Schwarz.**  If `B` is contragredient to `A`, i.e.
`⟨A x, B y⟩ = ⟨x, y⟩` for all `x y`, then `|⟨q, y⟩| ≤ ‖A q‖ * ‖B y‖`. -/
theorem abs_inner_le_gauge (A B : E → E)
    (hAB : ∀ x y, inner ℝ (A x) (B y) = inner ℝ x y) (q y : E) :
    |inner ℝ q y| ≤ ‖A q‖ * ‖B y‖ := by
  rw [← hAB]
  exact abs_real_inner_le_norm _ _

/-- **Gauge deviation bound.**  For a contragredient pair `(A, B)` (B linear),
`|⟨q,k⟩ - ⟨q,c⟩| = |⟨q, k - c⟩| ≤ ‖A q‖ * ‖B (k - c)‖`. -/
theorem abs_inner_sub_inner_le_gauge (A : E → E) (B : E →ₗ[ℝ] E)
    (hAB : ∀ x y, inner ℝ (A x) (B y) = inner ℝ x y) (q k c : E) :
    |inner ℝ q k - inner ℝ q c| ≤ ‖A q‖ * ‖B (k - c)‖ := by
  rw [← inner_sub_right]
  exact abs_inner_le_gauge A B hAB q (k - c)

/-- **Every invertible map has a contragredient.**  For a continuous linear
equivalence `A` of a complete real inner product space, `B = (A⁻¹)†` (the adjoint of
the inverse, i.e. `A⁻ᵀ`) satisfies `⟨A x, B y⟩ = ⟨x, y⟩`. -/
theorem inner_apply_adjoint_symm [CompleteSpace E] (A : E ≃L[ℝ] E) (x y : E) :
    inner ℝ (A x) (ContinuousLinearMap.adjoint (A.symm : E →L[ℝ] E) y) = inner ℝ x y := by
  rw [ContinuousLinearMap.adjoint_inner_right]
  simp

/-- **Matrix form of the gauge identity.**  For a square real matrix with
`IsUnit A.det` (equivalently `det A ≠ 0`), `(A q) ⬝ ((A⁻¹)ᵀ k) = q ⬝ k`. -/
theorem gauge_dotProduct {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (hA : IsUnit A.det)
    (q k : Fin d → ℝ) :
    dotProduct (A.mulVec q) ((A⁻¹).transpose.mulVec k) = dotProduct q k := by
  rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose, Matrix.mulVec_mulVec,
    Matrix.nonsing_inv_mul A hA, Matrix.one_mulVec]

/-- **Whitened cluster mass upper bound.**  Let `(A, B)` be a contragredient pair
(`⟨A x, B y⟩ = ⟨x, y⟩`, e.g. `B = A⁻ᵀ`).  If every key of `C` satisfies
`‖B (k i - c)‖ ≤ ρ` (a whitened, i.e. ellipsoidal, radius), then
`∑_{i ∈ C} exp ⟨q, k i⟩ ≤ |C| * exp (⟨q,c⟩ + ‖A q‖ * ρ)`. -/
theorem whitened_cluster_mass_upper_bound {ι : Type*} {C : Finset ι}
    (A : E → E) (B : E →ₗ[ℝ] E) (hAB : ∀ x y, inner ℝ (A x) (B y) = inner ℝ x y)
    {k : ι → E} {c q : E} {ρ : ℝ} (hkey : ∀ i ∈ C, ‖B (k i - c)‖ ≤ ρ) :
    ∑ i ∈ C, Real.exp (inner ℝ q (k i)) ≤
      (C.card : ℝ) * Real.exp (inner ℝ q c + ‖A q‖ * ρ) := by
  have hpoint : ∀ i ∈ C, inner ℝ q (k i) ≤ inner ℝ q c + ‖A q‖ * ρ := by
    intro i hi
    have h := abs_inner_sub_inner_le_gauge A B hAB q (k i) c
    have h2 : ‖A q‖ * ‖B (k i - c)‖ ≤ ‖A q‖ * ρ :=
      mul_le_mul_of_nonneg_left (hkey i hi) (norm_nonneg _)
    linarith [(abs_le.mp h).2]
  calc
    ∑ i ∈ C, Real.exp (inner ℝ q (k i)) ≤ ∑ _i ∈ C, Real.exp (inner ℝ q c + ‖A q‖ * ρ) :=
      Finset.sum_le_sum fun i hi => Real.exp_le_exp.mpr (hpoint i hi)
    _ = (C.card : ℝ) * Real.exp (inner ℝ q c + ‖A q‖ * ρ) := by
      rw [Finset.sum_const, nsmul_eq_mul]

/-- **Whitened cluster mass upper bound, invertible form.**  For any continuous linear
equivalence `A` of a complete real inner product space, if every key of `C` satisfies
`‖A⁻ᵀ (k i - c)‖ ≤ ρ` (with `A⁻ᵀ = (A⁻¹)†`), then the block mass is at most
`|C| * exp (⟨q,c⟩ + ‖A q‖ * ρ)`. -/
theorem whitened_cluster_mass_upper_bound_equiv [CompleteSpace E] {ι : Type*}
    {C : Finset ι} (A : E ≃L[ℝ] E) {k : ι → E} {c q : E} {ρ : ℝ}
    (hkey : ∀ i ∈ C,
      ‖ContinuousLinearMap.adjoint (A.symm : E →L[ℝ] E) (k i - c)‖ ≤ ρ) :
    ∑ i ∈ C, Real.exp (inner ℝ q (k i)) ≤
      (C.card : ℝ) * Real.exp (inner ℝ q c + ‖A q‖ * ρ) :=
  whitened_cluster_mass_upper_bound (fun x => A x)
    (ContinuousLinearMap.adjoint (A.symm : E →L[ℝ] E) : E →L[ℝ] E).toLinearMap
    (fun x y => inner_apply_adjoint_symm A x y) hkey

/-- **Identity gauge recovers the existing certificate.**  The exact statement of
`TauGap.cluster_mass_upper_bound`, re-derived from `whitened_cluster_mass_upper_bound`
with `A = B = id`.  Hence minimizing the whitened certificate over `A` is never worse
than the unwhitened one. -/
theorem cluster_mass_upper_bound_of_whitened {ι : Type*} {d : ℕ} {C : Finset ι}
    (_hC : C.Nonempty) {k : ι → EuclideanSpace ℝ (Fin d)}
    {c q : EuclideanSpace ℝ (Fin d)} {R ρ : ℝ}
    (_hR : 0 ≤ R) (hρ : 0 ≤ ρ) (hq : ‖q‖ ≤ R) (hkey : ∀ i ∈ C, ‖k i - c‖ ≤ ρ) :
    ∑ i ∈ C, Real.exp (inner ℝ q (k i)) ≤
      (C.card : ℝ) * Real.exp (inner ℝ q c + R * ρ) := by
  have h := whitened_cluster_mass_upper_bound (C := C) (fun x => x) LinearMap.id
    (fun _ _ => rfl) (k := k) (c := c) (q := q) (ρ := ρ) (by simpa using hkey)
  refine h.trans ?_
  gcongr

end Gauge

/-! ## RoPE as a block-diagonal rotation -/

section Rope

variable {B : ℕ}

/-- The RoPE coordinate space: `d = 2 * B` real coordinates indexed by
`(band, plane coordinate) : Fin B × Fin 2`. -/
abbrev RopeSpace (B : ℕ) := EuclideanSpace ℝ (Fin B × Fin 2)

/-- **RoPE rotation** at position `m` with band frequencies `θ`: band `b` (coordinates
`(b,0), (b,1)`) is rotated by the angle `m * θ b`. -/
noncomputable def ropeRot (θ : Fin B → ℝ) (m : ℝ) (v : RopeSpace B) : RopeSpace B :=
  WithLp.toLp 2 fun p =>
    if p.2 = 0 then
      Real.cos (m * θ p.1) * v (p.1, 0) - Real.sin (m * θ p.1) * v (p.1, 1)
    else
      Real.sin (m * θ p.1) * v (p.1, 0) + Real.cos (m * θ p.1) * v (p.1, 1)

@[simp] theorem ropeRot_apply_zero (θ : Fin B → ℝ) (m : ℝ) (v : RopeSpace B) (b : Fin B) :
    ropeRot θ m v (b, 0) =
      Real.cos (m * θ b) * v (b, 0) - Real.sin (m * θ b) * v (b, 1) := by
  simp [ropeRot]

@[simp] theorem ropeRot_apply_one (θ : Fin B → ℝ) (m : ℝ) (v : RopeSpace B) (b : Fin B) :
    ropeRot θ m v (b, 1) =
      Real.sin (m * θ b) * v (b, 0) + Real.cos (m * θ b) * v (b, 1) := by
  simp [ropeRot]

/-- Squared norm of band `b` of `v`. -/
def bandSq (v : RopeSpace B) (b : Fin B) : ℝ := v (b, 0) ^ 2 + v (b, 1) ^ 2

/-- Band expansion of the real inner product on `RopeSpace B`. -/
theorem rope_inner_eq_sum (x y : RopeSpace B) :
    inner ℝ x y = ∑ b : Fin B, (x (b, 0) * y (b, 0) + x (b, 1) * y (b, 1)) := by
  rw [PiLp.inner_apply, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [Fin.sum_univ_two]
  simp only [RCLike.inner_apply, conj_trivial]
  ring

theorem rope_norm_sq_eq_sum (v : RopeSpace B) : ‖v‖ ^ 2 = ∑ b : Fin B, bandSq v b := by
  rw [← real_inner_self_eq_norm_sq, rope_inner_eq_sum]
  unfold bandSq
  refine Finset.sum_congr rfl fun b _ => ?_
  ring

/-- **RoPE relative-position property.**  `⟨R m q, R m' k⟩ = ⟨q, R (m' - m) k⟩`: the
rotated score depends on positions only through their offset `m' - m`. -/
theorem rope_inner_relative (θ : Fin B → ℝ) (m m' : ℝ) (q k : RopeSpace B) :
    inner ℝ (ropeRot θ m q) (ropeRot θ m' k) = inner ℝ q (ropeRot θ (m' - m) k) := by
  rw [rope_inner_eq_sum, rope_inner_eq_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp only [ropeRot_apply_zero, ropeRot_apply_one, sub_mul, Real.cos_sub, Real.sin_sub]
  ring

@[simp] theorem ropeRot_zero (θ : Fin B → ℝ) (v : RopeSpace B) : ropeRot θ 0 v = v := by
  ext p
  rcases p with ⟨b, j⟩
  fin_cases j <;> simp

/-- **RoPE is an isometry.**  `⟨R m x, R m y⟩ = ⟨x, y⟩`. -/
theorem rope_inner_same (θ : Fin B → ℝ) (m : ℝ) (x y : RopeSpace B) :
    inner ℝ (ropeRot θ m x) (ropeRot θ m y) = inner ℝ x y := by
  rw [rope_inner_relative, sub_self, ropeRot_zero]

theorem norm_ropeRot (θ : Fin B → ℝ) (m : ℝ) (v : RopeSpace B) :
    ‖ropeRot θ m v‖ = ‖v‖ := by
  have h := rope_inner_same θ m v v
  rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq] at h
  exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp h

theorem ropeRot_sub (θ : Fin B → ℝ) (m : ℝ) (x y : RopeSpace B) :
    ropeRot θ m (x - y) = ropeRot θ m x - ropeRot θ m y := by
  ext p
  rcases p with ⟨b, j⟩
  fin_cases j <;> simp <;> ring

/-- `2 - 2 cos φ ≤ φ²`, i.e. the chord `|e^{iφ} - 1|` is at most the arc `|φ|`. -/
private theorem two_sub_two_cos_le_sq (φ : ℝ) : 2 - 2 * Real.cos φ ≤ φ ^ 2 := by
  have := Real.one_sub_sq_div_two_le_cos (x := φ)
  linarith

/-- **Per-band chord bound.**  Rotating one band by two angles `a, c` moves it by a
squared distance `(2 - 2 cos (a - c)) * ‖v_b‖² ≤ (a - c)² * ‖v_b‖²`. -/
theorem band_drift_sq_le (a c x0 x1 : ℝ) :
    (Real.cos a * x0 - Real.sin a * x1 - (Real.cos c * x0 - Real.sin c * x1)) ^ 2 +
      (Real.sin a * x0 + Real.cos a * x1 - (Real.sin c * x0 + Real.cos c * x1)) ^ 2 ≤
      (a - c) ^ 2 * (x0 ^ 2 + x1 ^ 2) := by
  have hid :
      (Real.cos a * x0 - Real.sin a * x1 - (Real.cos c * x0 - Real.sin c * x1)) ^ 2 +
        (Real.sin a * x0 + Real.cos a * x1 - (Real.sin c * x0 + Real.cos c * x1)) ^ 2 =
        (2 - 2 * Real.cos (a - c)) * (x0 ^ 2 + x1 ^ 2) := by
    rw [Real.cos_sub]
    linear_combination (x0 ^ 2 + x1 ^ 2) * (Real.sin_sq_add_cos_sq a) +
      (x0 ^ 2 + x1 ^ 2) * (Real.sin_sq_add_cos_sq c)
  rw [hid]
  exact mul_le_mul_of_nonneg_right (two_sub_two_cos_le_sq _) (by positivity)

/-- **Position-drift bound (squared).**
`‖R m' k - R m₀ k‖² ≤ (m' - m₀)² * ∑_b θ_b² ‖k_b‖²`. -/
theorem rope_drift_sq_le (θ : Fin B → ℝ) (m' m₀ : ℝ) (k : RopeSpace B) :
    ‖ropeRot θ m' k - ropeRot θ m₀ k‖ ^ 2 ≤
      (m' - m₀) ^ 2 * ∑ b : Fin B, θ b ^ 2 * bandSq k b := by
  rw [← real_inner_self_eq_norm_sq, rope_inner_eq_sum, Finset.mul_sum]
  refine Finset.sum_le_sum fun b _ => ?_
  have h := band_drift_sq_le (m' * θ b) (m₀ * θ b) (k (b, 0)) (k (b, 1))
  have he : (m' * θ b - m₀ * θ b) ^ 2 = (m' - m₀) ^ 2 * θ b ^ 2 := by ring
  rw [he] at h
  simp only [PiLp.sub_apply, ropeRot_apply_zero, ropeRot_apply_one, bandSq]
  nlinarith [h]

/-- **Position-drift bound.**
`‖R m' k - R m₀ k‖ ≤ |m' - m₀| * sqrt (∑_b θ_b² ‖k_b‖²)`. -/
theorem rope_drift_le (θ : Fin B → ℝ) (m' m₀ : ℝ) (k : RopeSpace B) :
    ‖ropeRot θ m' k - ropeRot θ m₀ k‖ ≤
      |m' - m₀| * Real.sqrt (∑ b : Fin B, θ b ^ 2 * bandSq k b) := by
  have h := rope_drift_sq_le θ m' m₀ k
  have hS : 0 ≤ ∑ b : Fin B, θ b ^ 2 * bandSq k b :=
    Finset.sum_nonneg fun b _ => mul_nonneg (sq_nonneg _) (by unfold bandSq; positivity)
  calc
    ‖ropeRot θ m' k - ropeRot θ m₀ k‖ = Real.sqrt (‖ropeRot θ m' k - ropeRot θ m₀ k‖ ^ 2) :=
      (Real.sqrt_sq (norm_nonneg _)).symm
    _ ≤ Real.sqrt ((m' - m₀) ^ 2 * ∑ b : Fin B, θ b ^ 2 * bandSq k b) :=
      Real.sqrt_le_sqrt h
    _ = |m' - m₀| * Real.sqrt (∑ b : Fin B, θ b ^ 2 * bandSq k b) := by
      rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]

/-- **Uniform-frequency drift bound.**  If every `|θ b| ≤ Θ`, then
`‖R m' k - R m₀ k‖ ≤ |m' - m₀| * Θ * ‖k‖`. -/
theorem rope_drift_le_uniform (θ : Fin B → ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ)
    (hθ : ∀ b, |θ b| ≤ Θ) (m' m₀ : ℝ) (k : RopeSpace B) :
    ‖ropeRot θ m' k - ropeRot θ m₀ k‖ ≤ |m' - m₀| * Θ * ‖k‖ := by
  refine (rope_drift_le θ m' m₀ k).trans ?_
  rw [mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  have hsum : ∑ b : Fin B, θ b ^ 2 * bandSq k b ≤ (Θ * ‖k‖) ^ 2 := by
    rw [mul_pow, rope_norm_sq_eq_sum, Finset.mul_sum]
    refine Finset.sum_le_sum fun b _ => ?_
    have hb : 0 ≤ bandSq k b := by unfold bandSq; positivity
    have : θ b ^ 2 ≤ Θ ^ 2 := by
      rw [← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) (hθ b) 2
    exact mul_le_mul_of_nonneg_right this hb
  calc
    Real.sqrt (∑ b : Fin B, θ b ^ 2 * bandSq k b) ≤ Real.sqrt ((Θ * ‖k‖) ^ 2) :=
      Real.sqrt_le_sqrt hsum
    _ = Θ * ‖k‖ := Real.sqrt_sq (mul_nonneg hΘ (norm_nonneg _))

/-- **RoPE block radius.**  A key with content `k` within `ρ` of the content centroid
`c`, placed at a position `p ∈ [m₀, m₀ + L]`, lies within
`ρ + L * sqrt (∑_b θ_b² ‖c_b‖²)` of the rotated centroid `R m₀ c`.  The drift term
depends only on the centroid. -/
theorem rope_block_radius (θ : Fin B → ℝ) {m₀ L p ρ : ℝ} (hp : m₀ ≤ p ∧ p ≤ m₀ + L)
    {k c : RopeSpace B} (hk : ‖k - c‖ ≤ ρ) :
    ‖ropeRot θ p k - ropeRot θ m₀ c‖ ≤
      ρ + L * Real.sqrt (∑ b : Fin B, θ b ^ 2 * bandSq c b) := by
  have hsplit : ropeRot θ p k - ropeRot θ m₀ c =
      ropeRot θ p (k - c) + (ropeRot θ p c - ropeRot θ m₀ c) := by
    rw [ropeRot_sub]; abel
  have habs : |p - m₀| ≤ L := by
    rw [abs_le]; constructor <;> linarith [hp.1, hp.2]
  have hdrift := rope_drift_le θ p m₀ c
  have hdrift' : |p - m₀| * Real.sqrt (∑ b : Fin B, θ b ^ 2 * bandSq c b) ≤
      L * Real.sqrt (∑ b : Fin B, θ b ^ 2 * bandSq c b) :=
    mul_le_mul_of_nonneg_right habs (Real.sqrt_nonneg _)
  rw [hsplit]
  calc
    ‖ropeRot θ p (k - c) + (ropeRot θ p c - ropeRot θ m₀ c)‖
        ≤ ‖ropeRot θ p (k - c)‖ + ‖ropeRot θ p c - ropeRot θ m₀ c‖ := norm_add_le _ _
    _ ≤ ρ + L * Real.sqrt (∑ b : Fin B, θ b ^ 2 * bandSq c b) := by
      rw [norm_ropeRot]
      linarith

/-- **RoPE contiguous-block mass certificate.**  Let a block `C` of tokens have content
keys `k i` within `ρ` of a content centroid `c` and positions `p i ∈ [m₀, m₀ + L]`, and
let the query `q` (at position `m`) satisfy `‖q‖ ≤ R`.  Then the RoPE attention mass of
the block is at most
`|C| * exp (⟨q, R (m₀ - m) c⟩ + R * (ρ + L * sqrt (∑_b θ_b² ‖c_b‖²)))`.
The representative score `⟨q, R (m₀ - m) c⟩` is a single RoPE score of the centroid at
the block's first position, so a contiguous-block (Quest-style) selector can compute the
certificate from `(c, ρ, m₀, L)` per block. -/
theorem rope_block_mass_upper_bound {ι : Type*} {C : Finset ι} (θ : Fin B → ℝ)
    {k : ι → RopeSpace B} {p : ι → ℝ} {c q : RopeSpace B} {m m₀ L R ρ : ℝ}
    (_hR : 0 ≤ R) (hq : ‖q‖ ≤ R)
    (hpos : ∀ i ∈ C, m₀ ≤ p i ∧ p i ≤ m₀ + L) (hkey : ∀ i ∈ C, ‖k i - c‖ ≤ ρ) :
    ∑ i ∈ C, Real.exp (inner ℝ (ropeRot θ m q) (ropeRot θ (p i) (k i))) ≤
      (C.card : ℝ) * Real.exp (inner ℝ q (ropeRot θ (m₀ - m) c) +
        R * (ρ + L * Real.sqrt (∑ b : Fin B, θ b ^ 2 * bandSq c b))) := by
  set ρ' := ρ + L * Real.sqrt (∑ b : Fin B, θ b ^ 2 * bandSq c b)
  have h := whitened_cluster_mass_upper_bound (C := C) (fun x => x) LinearMap.id
    (fun _ _ => rfl) (k := fun i => ropeRot θ (p i) (k i)) (c := ropeRot θ m₀ c)
    (q := ropeRot θ m q) (ρ := ρ')
    (fun i hi => by simpa using rope_block_radius θ (hpos i hi) (hkey i hi))
  rw [rope_inner_relative, norm_ropeRot] at h
  rcases C.eq_empty_or_nonempty with hC | ⟨i, hi⟩
  · subst hC
    simp
  refine h.trans ?_
  gcongr
  have hρ' : 0 ≤ ρ' :=
    (norm_nonneg _).trans (rope_block_radius θ (hpos i hi) (hkey i hi))
  exact hρ'

end Rope

end TauGap
