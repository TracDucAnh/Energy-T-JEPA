import Mathlib

/-!
# Squared error learns the centroid (paper appendix, `app:theory` and the image/text appendix)

A finite law of completions: weights `w i` on a finite index set `s` (summing to one) and target
representations `x i` in a real inner product space `E`.

* `sq_error_decomp`       Proposition `prop:mse` (decomposition of the squared error)
* `spread_pairwise`       the pairwise form of the spread `V`
* `sq_error_min_iff`      Corollary `cor:two-level`(a): the unique minimizer is the centroid
* `centroid_inside`       Corollary `cor:two-level`(a): equal-norm, not all equal ⇒ the centroid lies strictly inside
* `spread_eq_zero_iff`    Corollary `cor:two-level`(b): the minimum `V` vanishes only when all completions coincide
* `residual_decomp`, `residual_eq_zero_iff`   Proposition `prop:residual` for finitely many contexts
* `mean_sub_le`, `norm_mean_ge`               Corollary `cor:diameter` (a concentrated law has a near-valid centroid)
-/

open Finset
open scoped InnerProductSpace

namespace EnergyTJEPA

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} (s : Finset ι) (w : ι → ℝ) (x : ι → E)

/-- The centroid `μ = ∑ᵢ wᵢ xᵢ`. -/
noncomputable def mean : E := ∑ i ∈ s, w i • x i

/-- The spread `V = ∑ᵢ wᵢ ‖xᵢ - μ‖²`. -/
noncomputable def spread : ℝ := ∑ i ∈ s, w i * ‖x i - mean s w x‖ ^ 2

variable {s w x}

/-- **Proposition `prop:mse`.** `E‖y - Z‖² = ‖y - μ‖² + V` for every point prediction `y`. -/
theorem sq_error_decomp (hw : ∑ i ∈ s, w i = 1) (y : E) :
    ∑ i ∈ s, w i * ‖y - x i‖ ^ 2 = ‖y - mean s w x‖ ^ 2 + spread s w x := by
  set μ := mean s w x with hμ
  have hzero : ∑ i ∈ s, w i • (μ - x i) = 0 := by
    rw [sum_congr rfl (fun i _ => smul_sub (w i) μ (x i)), sum_sub_distrib, ← sum_smul, hw,
      one_smul, hμ, mean, sub_self]
  have key : ∀ i ∈ s, w i * ‖y - x i‖ ^ 2
      = w i * ‖y - μ‖ ^ 2 + 2 * ⟪y - μ, w i • (μ - x i)⟫_ℝ + w i * ‖x i - μ‖ ^ 2 := by
    intro i _
    have h1 : y - x i = (y - μ) + (μ - x i) := by abel
    rw [h1, norm_add_sq_real, real_inner_smul_right, norm_sub_rev μ (x i)]
    ring
  rw [sum_congr rfl key, sum_add_distrib, sum_add_distrib, ← sum_mul, hw, ← mul_sum,
    ← inner_sum, hzero, inner_zero_right, spread]
  ring

/-- The pairwise form `V = ½ ∑ₐ ∑_b wₐ w_b ‖xₐ - x_b‖²`. -/
theorem spread_pairwise (hw : ∑ i ∈ s, w i = 1) :
    spread s w x = (1 / 2) * ∑ a ∈ s, ∑ b ∈ s, w a * w b * ‖x a - x b‖ ^ 2 := by
  have h : ∀ a ∈ s, ∑ b ∈ s, w a * w b * ‖x a - x b‖ ^ 2
      = w a * (‖x a - mean s w x‖ ^ 2 + spread s w x) := by
    intro a _
    rw [← sq_error_decomp hw (x a), mul_sum]
    exact sum_congr rfl (fun b _ => by ring)
  rw [sum_congr rfl h, sum_congr rfl (fun a _ => mul_add (w a) _ _), sum_add_distrib, ← sum_mul,
    hw]
  unfold spread
  ring

/-- **Corollary `cor:two-level`(a).** The squared error is at least `V`, with equality exactly at the centroid. -/
theorem sq_error_min_iff (hw : ∑ i ∈ s, w i = 1) (y : E) :
    spread s w x ≤ ∑ i ∈ s, w i * ‖y - x i‖ ^ 2 ∧
      (∑ i ∈ s, w i * ‖y - x i‖ ^ 2 = spread s w x ↔ y = mean s w x) := by
  rw [sq_error_decomp hw y]
  refine ⟨by nlinarith [sq_nonneg ‖y - mean s w x‖], ?_⟩
  constructor
  · intro h
    have h2 : ‖y - mean s w x‖ ^ 2 = 0 := by linarith
    have h3 : ‖y - mean s w x‖ = 0 := (pow_eq_zero_iff two_ne_zero).mp h2
    exact sub_eq_zero.mp (norm_eq_zero.mp h3)
  · intro h
    rw [h, sub_self, norm_zero]
    ring

/-- With positive weights, two distinct completions give a strictly positive spread. -/
theorem spread_pos (hw : ∑ i ∈ s, w i = 1) (hpos : ∀ i ∈ s, 0 < w i)
    {a b : ι} (ha : a ∈ s) (hb : b ∈ s) (hab : x a ≠ x b) : 0 < spread s w x := by
  rw [spread_pairwise hw]
  have hterm : ∀ i ∈ s, ∀ j ∈ s, 0 ≤ w i * w j * ‖x i - x j‖ ^ 2 := fun i hi j hj =>
    mul_nonneg (mul_nonneg (hpos i hi).le (hpos j hj).le) (sq_nonneg _)
  have hab' : 0 < w a * w b * ‖x a - x b‖ ^ 2 :=
    mul_pos (mul_pos (hpos a ha) (hpos b hb)) (pow_pos (norm_pos_iff.mpr (sub_ne_zero.mpr hab)) 2)
  have hin : w a * w b * ‖x a - x b‖ ^ 2 ≤ ∑ j ∈ s, w a * w j * ‖x a - x j‖ ^ 2 :=
    single_le_sum (f := fun j => w a * w j * ‖x a - x j‖ ^ 2) (fun j hj => hterm a ha j hj) hb
  have hout : ∑ j ∈ s, w a * w j * ‖x a - x j‖ ^ 2
      ≤ ∑ i ∈ s, ∑ j ∈ s, w i * w j * ‖x i - x j‖ ^ 2 :=
    single_le_sum (f := fun i => ∑ j ∈ s, w i * w j * ‖x i - x j‖ ^ 2)
      (fun i hi => sum_nonneg (fun j hj => hterm i hi j hj)) ha
  linarith

/-- **Corollary `cor:two-level`(b).** The minimum `V` vanishes only when all completions share one representation. -/
theorem spread_eq_zero_iff (hw : ∑ i ∈ s, w i = 1) (hpos : ∀ i ∈ s, 0 < w i) :
    spread s w x = 0 ↔ ∀ a ∈ s, ∀ b ∈ s, x a = x b := by
  constructor
  · intro h a ha b hb
    by_contra hab
    exact (spread_pos hw hpos ha hb hab).ne' h
  · intro h
    rw [spread_pairwise hw]
    have : ∀ a ∈ s, ∑ b ∈ s, w a * w b * ‖x a - x b‖ ^ 2 = 0 := fun a ha =>
      sum_eq_zero (fun b hb => by rw [h a ha b hb, sub_self, norm_zero]; ring)
    rw [sum_eq_zero this]
    ring

/-- **Corollary `cor:two-level`(a), geometry.** If every completion has norm `r` (layer-normed targets:
`r = √D`) and two of them differ, the centroid lies strictly inside the sphere of radius `r`,
so it equals no completion. -/
theorem centroid_inside (hw : ∑ i ∈ s, w i = 1) (hpos : ∀ i ∈ s, 0 < w i) (r : ℝ)
    (hnorm : ∀ i ∈ s, ‖x i‖ = r) {a b : ι} (ha : a ∈ s) (hb : b ∈ s) (hab : x a ≠ x b) :
    ‖mean s w x‖ < r := by
  have hdec := sq_error_decomp (x := x) hw 0
  have hlhs : ∑ i ∈ s, w i * ‖(0 : E) - x i‖ ^ 2 = r ^ 2 := by
    rw [sum_congr rfl (fun i hi => by rw [zero_sub, norm_neg, hnorm i hi]), ← sum_mul, hw, one_mul]
  rw [hlhs, zero_sub, norm_neg] at hdec
  have hV := spread_pos hw hpos ha hb hab
  have hr : 0 ≤ r := hnorm a ha ▸ norm_nonneg _
  by_contra hlt
  have hge : r ≤ ‖mean s w x‖ := not_lt.mp hlt
  nlinarith [mul_le_mul hge hge hr (norm_nonneg (mean s w x))]

/-- The centroid does not land on any completion when they lie on a sphere and two differ. -/
theorem centroid_ne_completion (hw : ∑ i ∈ s, w i = 1) (hpos : ∀ i ∈ s, 0 < w i) (r : ℝ)
    (hnorm : ∀ i ∈ s, ‖x i‖ = r) {a b : ι} (ha : a ∈ s) (hb : b ∈ s) (hab : x a ≠ x b) :
    ∀ m ∈ s, mean s w x ≠ x m := by
  intro m hm h
  have := centroid_inside hw hpos r hnorm ha hb hab
  rw [h, hnorm m hm] at this
  exact lt_irrefl r this

/-- **Corollary `cor:diameter`.** If every two completions are within `r`, the centroid is within `r` of each. -/
theorem mean_sub_le (hw : ∑ i ∈ s, w i = 1) (hnn : ∀ i ∈ s, 0 ≤ w i) (r : ℝ)
    (hdiam : ∀ a ∈ s, ∀ b ∈ s, ‖x a - x b‖ ≤ r) {b : ι} (hb : b ∈ s) :
    ‖mean s w x - x b‖ ≤ r := by
  have hrepr : mean s w x - x b = ∑ i ∈ s, w i • (x i - x b) := by
    rw [sum_congr rfl (fun i _ => smul_sub (w i) (x i) (x b)), sum_sub_distrib, ← sum_smul, hw,
      one_smul, mean]
  rw [hrepr]
  calc ‖∑ i ∈ s, w i • (x i - x b)‖ ≤ ∑ i ∈ s, ‖w i • (x i - x b)‖ := norm_sum_le _ _
    _ = ∑ i ∈ s, w i * ‖x i - x b‖ :=
        sum_congr rfl (fun i hi => by rw [norm_smul, Real.norm_of_nonneg (hnn i hi)])
    _ ≤ ∑ i ∈ s, w i * r :=
        sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hdiam i hi b hb) (hnn i hi))
    _ = r := by rw [← sum_mul, hw, one_mul]

/-- **Corollary `cor:diameter`**, second claim: with layer-normed targets (`‖x b‖ = R`), `‖μ‖ ≥ R - r`. -/
theorem norm_mean_ge (hw : ∑ i ∈ s, w i = 1) (hnn : ∀ i ∈ s, 0 ≤ w i) (r R : ℝ)
    (hdiam : ∀ a ∈ s, ∀ b ∈ s, ‖x a - x b‖ ≤ r) {b : ι} (hb : b ∈ s) (hR : ‖x b‖ = R) :
    R - r ≤ ‖mean s w x‖ := by
  have h1 := mean_sub_le hw hnn r hdiam hb
  have h2 := norm_sub_norm_le (x b) (mean s w x)
  rw [norm_sub_rev] at h2
  linarith

section Residual

variable {κ : Type*} (t : Finset κ) (q : κ → ℝ) (W : κ → ι → ℝ) (X : κ → ι → E)

/-- **Proposition `prop:residual`** for finitely many contexts `c` (probability `q c`), given which the target
takes the value `X c i` with probability `W c i`: the squared error of a predictor `g` splits into
its distance to the conditional means plus the residual `R = ∑_c q_c V_c`. -/
theorem residual_decomp (hW : ∀ c ∈ t, ∑ i ∈ s, W c i = 1) (g : κ → E) :
    ∑ c ∈ t, q c * ∑ i ∈ s, W c i * ‖g c - X c i‖ ^ 2
      = ∑ c ∈ t, q c * ‖g c - mean s (W c) (X c)‖ ^ 2
        + ∑ c ∈ t, q c * spread s (W c) (X c) := by
  rw [← sum_add_distrib]
  exact sum_congr rfl (fun c hc => by rw [sq_error_decomp (hW c hc) (g c)]; ring)

/-- **Proposition `prop:residual`.** The residual vanishes iff, in every context of positive probability, the
target is a function of the context (all its values coincide). -/
theorem residual_eq_zero_iff (hW : ∀ c ∈ t, ∑ i ∈ s, W c i = 1)
    (hWpos : ∀ c ∈ t, ∀ i ∈ s, 0 < W c i) (hq : ∀ c ∈ t, 0 < q c) :
    ∑ c ∈ t, q c * spread s (W c) (X c) = 0 ↔
      ∀ c ∈ t, ∀ a ∈ s, ∀ b ∈ s, X c a = X c b := by
  have hV : ∀ c ∈ t, 0 ≤ spread s (W c) (X c) := fun c hc =>
    sum_nonneg (fun i hi => mul_nonneg (hWpos c hc i hi).le (sq_nonneg _))
  rw [sum_eq_zero_iff_of_nonneg (fun c hc => mul_nonneg (hq c hc).le (hV c hc))]
  constructor
  · intro h c hc
    have := h c hc
    rcases mul_eq_zero.mp this with h0 | h0
    · exact absurd h0 (hq c hc).ne'
    · exact (spread_eq_zero_iff (hW c hc) (hWpos c hc)).mp h0
  · intro h c hc
    rw [(spread_eq_zero_iff (hW c hc) (hWpos c hc)).mpr (h c hc), mul_zero]

end Residual

end EnergyTJEPA
