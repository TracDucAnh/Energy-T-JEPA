import EnergyTJEPA.Centroid

/-!
# The energy score learns the distribution of completions (`app:theory`)

Laws are finitely supported: `F : E →₀ ℝ` with non-negative weights summing to one. This covers the
law `P = ∑ₘ pₘ δ_{zₘ}` of the completions and every predictor with finitely many outcomes.

* `score_decomp`                Proposition `prop:es` (score = ½ energy distance + ½ E‖Z - Z'‖^β)
* `score_min`, `score_eq_min_iff`   Proposition `prop:es`: `P` is the unique minimizer
* `point_strictly_suboptimal`   Corollary `cor:es-centroid`: every point predictor, the centroid included, is worse
* `score_two`                   Remark `rem:beta2`: at `β = 2` the score sees only the mean of `F`

The only result taken from the literature is the characterization of the energy distance
(Székely and Rizzo, 2013): for `β ∈ (0, 2)` it is non-negative and vanishes only when the two laws are
equal. It is not in Mathlib; we state it as the explicit hypothesis `EnergyDistanceCharacterization`
and every theorem that needs it takes it as an argument (no `axiom` is declared).
-/

open Finset
open scoped InnerProductSpace

namespace EnergyTJEPA

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A finitely supported probability law on `E`. -/
def IsLaw (F : E →₀ ℝ) : Prop := (∀ x, 0 ≤ F x) ∧ (F.sum fun _ a => a) = 1

/-- `E‖X - Z‖^β` for independent `X ∼ F`, `Z ∼ P`. -/
noncomputable def cross (β : ℝ) (F P : E →₀ ℝ) : ℝ :=
  F.sum fun x a => P.sum fun z b => a * b * ‖x - z‖ ^ β

/-- The expected energy score `S_β(F) = E‖X - Z‖^β - ½ E‖X - X'‖^β`. -/
noncomputable def score (β : ℝ) (F P : E →₀ ℝ) : ℝ := cross β F P - (1 / 2) * cross β F F

/-- The energy distance `ℰ_β(F, P) = 2E‖X - Z‖^β - E‖X - X'‖^β - E‖Z - Z'‖^β`. -/
noncomputable def energyDist (β : ℝ) (F P : E →₀ ℝ) : ℝ :=
  2 * cross β F P - cross β F F - cross β P P

/-- **Székely and Rizzo (2013)**, for finitely supported laws: the energy distance is non-negative
and vanishes only when the laws coincide. Taken as a hypothesis. -/
def EnergyDistanceCharacterization (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (β : ℝ) : Prop :=
  ∀ F P : E →₀ ℝ, IsLaw F → IsLaw P → 0 ≤ energyDist β F P ∧ (energyDist β F P = 0 → F = P)

omit [InnerProductSpace ℝ E] in
/-- **Proposition `prop:es`**, the identity. -/
theorem score_decomp (β : ℝ) (F P : E →₀ ℝ) :
    score β F P = (1 / 2) * energyDist β F P + (1 / 2) * cross β P P := by
  unfold score energyDist
  ring

/-- **Proposition `prop:es`.** `P` minimizes the expected energy score. -/
theorem score_min {β : ℝ} (hSR : EnergyDistanceCharacterization E β) {F P : E →₀ ℝ}
    (hF : IsLaw F) (hP : IsLaw P) : score β P P ≤ score β F P := by
  rw [score_decomp β F P, score_decomp β P P]
  have h0 : energyDist β P P = 0 := by unfold energyDist; ring
  rw [h0]
  linarith [(hSR F P hF hP).1]

/-- **Proposition `prop:es`.** The minimizer is unique. -/
theorem score_eq_min_iff {β : ℝ} (hSR : EnergyDistanceCharacterization E β) {F P : E →₀ ℝ}
    (hF : IsLaw F) (hP : IsLaw P) : score β F P = score β P P ↔ F = P := by
  constructor
  · intro h
    rw [score_decomp β F P, score_decomp β P P] at h
    have h0 : energyDist β P P = 0 := by unfold energyDist; ring
    rw [h0] at h
    exact (hSR F P hF hP).2 (by linarith)
  · rintro rfl
    rfl

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] in
theorem isLaw_single (y : E) : IsLaw (Finsupp.single y (1 : ℝ)) := by
  classical
  refine ⟨fun x => ?_, ?_⟩
  · rw [Finsupp.single_apply]
    split_ifs <;> norm_num
  · rw [Finsupp.sum_single_index rfl]

/-- **Corollary `cor:es-centroid`.** If the completions are not all one point (two of them have
positive mass), every point predictor `δ_y`, the centroid included, has a strictly larger expected score than `P`. -/
theorem point_strictly_suboptimal {β : ℝ} (hSR : EnergyDistanceCharacterization E β) {P : E →₀ ℝ}
    (hP : IsLaw P) {a b : E} (hab : a ≠ b) (ha : 0 < P a) (hb : 0 < P b) (y : E) :
    score β P P < score β (Finsupp.single y 1) P := by
  classical
  have hle := score_min hSR (isLaw_single y) hP
  refine lt_of_le_of_ne hle (fun h => ?_)
  have hFP := (score_eq_min_iff hSR (isLaw_single y) hP).mp h.symm
  have hya : y = a := by
    by_contra hne
    have : P a = 0 := by rw [← hFP, Finsupp.single_apply]; simp [Ne.symm hne]
    linarith
  have hyb : y = b := by
    by_contra hne
    have : P b = 0 := by rw [← hFP, Finsupp.single_apply]; simp [Ne.symm hne]
    linarith
  exact hab (hya.symm.trans hyb)

/-! ### `β = 2`: the score sees only the mean (Remark `rem:beta2`) -/

/-- Mean and spread of a finitely supported law. -/
noncomputable def lawMean (F : E →₀ ℝ) : E := mean F.support F id
noncomputable def lawSpread (F : E →₀ ℝ) : ℝ := spread F.support F id

omit [InnerProductSpace ℝ E] in
theorem cross_two (F P : E →₀ ℝ) :
    cross 2 F P = ∑ x ∈ F.support, F x * ∑ z ∈ P.support, P z * ‖x - z‖ ^ 2 := by
  unfold cross Finsupp.sum
  refine sum_congr rfl (fun x _ => ?_)
  rw [mul_sum]
  exact sum_congr rfl (fun z _ => by dsimp only; rw [Real.rpow_two]; ring)

/-- **Remark `rem:beta2`.** At `β = 2`, `S_2(F) = ‖m_F - μ_P‖² + V_P`: the score depends on `F` only through
its mean, so every law with mean `μ_P` is optimal and the score cannot tell `P` from its centroid. -/
theorem score_two {F P : E →₀ ℝ} (hF : IsLaw F) (hP : IsLaw P) :
    score 2 F P = ‖lawMean F - lawMean P‖ ^ 2 + lawSpread P := by
  have hF1 : ∑ x ∈ F.support, F x = 1 := hF.2
  have hP1 : ∑ z ∈ P.support, P z = 1 := hP.2
  -- E‖X - Z‖² = E_X (‖X - μ_P‖² + V_P) = ‖μ_P - m_F‖² + V_F + V_P
  have hFP : cross 2 F P = ‖lawMean P - lawMean F‖ ^ 2 + lawSpread F + lawSpread P := by
    rw [cross_two]
    have h1 : ∀ x ∈ F.support, F x * ∑ z ∈ P.support, P z * ‖x - z‖ ^ 2
        = F x * ‖lawMean P - id x‖ ^ 2 + F x * lawSpread P := by
      intro x _
      have := sq_error_decomp (s := P.support) (w := P) (x := id) hP1 x
      simp only [id_eq] at this
      rw [this, norm_sub_rev x (mean P.support P id), id_eq]
      unfold lawMean lawSpread
      ring
    rw [sum_congr rfl h1, sum_add_distrib, ← sum_mul, hF1, one_mul,
      sq_error_decomp (s := F.support) (w := F) (x := id) hF1 (lawMean P)]
    rfl
  -- E‖X - X'‖² = 2 V_F
  have hFF : cross 2 F F = 2 * lawSpread F := by
    rw [cross_two, lawSpread, spread_pairwise (s := F.support) (w := F) (x := id) hF1]
    simp only [id_eq]
    rw [show ∀ c : ℝ, 2 * ((1 / 2) * c) = c from fun c => by ring]
    exact sum_congr rfl (fun x _ => by rw [mul_sum]; exact sum_congr rfl (fun z _ => by ring))
  rw [score, hFP, hFF, norm_sub_rev]
  ring

end EnergyTJEPA
