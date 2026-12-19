import EnergyTJEPA.Centroid

/-!
# The loss floor grows with the collision entropy (Proposition `prop:collision`)

With completions pairwise at least `Δ` apart, the pair mass `½ ∑ₐ ∑_b wₐ w_b ‖xₐ - x_b‖^β` (the
minimum squared error `V` at `β = 2`, the minimum expected energy score at `β ∈ (0, 2)`) is at least
`½ Δ^β (1 - ∑ wᵢ²) = ½ Δ^β (1 - 2^{-H₂})`.

* `collision_floor`               the bound (it holds for every `β > 0`)
* `collision_entropy_identity`    `2^{-H₂} = ∑ wᵢ²` for `H₂ = -log₂ ∑ wᵢ²`
-/

open Finset

namespace EnergyTJEPA

variable {E : Type*} [NormedAddCommGroup E]
variable {ι : Type*} {s : Finset ι} {w : ι → ℝ} {x : ι → E}

/-- The collision (Rényi order-2) entropy `H₂ = -log₂ ∑ᵢ wᵢ²`. -/
noncomputable def collisionEntropy (s : Finset ι) (w : ι → ℝ) : ℝ :=
  -Real.logb 2 (∑ i ∈ s, w i ^ 2)

theorem collision_entropy_identity (h : 0 < ∑ i ∈ s, w i ^ 2) :
    (2 : ℝ) ^ (-collisionEntropy s w) = ∑ i ∈ s, w i ^ 2 := by
  rw [collisionEntropy, neg_neg, Real.rpow_logb (by norm_num) (by norm_num) h]

/-- **Proposition `prop:collision`.** If distinct completions are at least `Δ ≥ 0` apart, then for
every `β > 0` the pair mass is at least `½ Δ^β (1 - ∑ wᵢ²)`. -/
theorem collision_floor [DecidableEq ι] (hw : ∑ i ∈ s, w i = 1) (hnn : ∀ i ∈ s, 0 ≤ w i)
    {β Δ : ℝ} (hβ : 0 < β) (hΔ : 0 ≤ Δ) (hsep : ∀ a ∈ s, ∀ b ∈ s, a ≠ b → Δ ≤ ‖x a - x b‖) :
    (1 / 2) * Δ ^ β * (1 - ∑ i ∈ s, w i ^ 2)
      ≤ (1 / 2) * ∑ a ∈ s, ∑ b ∈ s, w a * w b * ‖x a - x b‖ ^ β := by
  -- termwise: wₐ w_b ‖xₐ - x_b‖^β + [a = b] wₐ w_b Δ^β ≥ wₐ w_b Δ^β
  have hterm : ∀ a ∈ s, ∀ b ∈ s,
      w a * w b * Δ ^ β ≤ w a * w b * ‖x a - x b‖ ^ β + (if a = b then w a * w b * Δ ^ β else 0) := by
    intro a ha b hb
    have hab : 0 ≤ w a * w b := mul_nonneg (hnn a ha) (hnn b hb)
    by_cases h : a = b
    · subst h
      simp only [↓reduceIte, sub_self, norm_zero, Real.zero_rpow hβ.ne', mul_zero, zero_add, le_refl]
    · simp only [h, ↓reduceIte, add_zero]
      exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hΔ (hsep a ha b hb h) hβ.le) hab
  have hsum := sum_le_sum (fun a ha => sum_le_sum (fun b hb => hterm a ha b hb))
  simp only [sum_add_distrib, sum_ite_eq] at hsum
  have hdiag : ∑ a ∈ s, (if a ∈ s then w a * w a * Δ ^ β else 0) = Δ ^ β * ∑ i ∈ s, w i ^ 2 := by
    rw [mul_sum]
    exact sum_congr rfl (fun a ha => by simp only [ha, ↓reduceIte]; ring)
  have htot : ∑ a ∈ s, ∑ b ∈ s, w a * w b * Δ ^ β = Δ ^ β := by
    simp only [← sum_mul, ← mul_sum, hw, mul_one, one_mul]
  rw [hdiag, htot] at hsum
  nlinarith [hsum]

end EnergyTJEPA
