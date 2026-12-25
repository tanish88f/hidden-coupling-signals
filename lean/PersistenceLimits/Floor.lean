import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-!
# A smooth series passes a persistence limit

`u` is the centred lagged series, `u + e` the centred series one day later, so `e` is the centred vector of daily
changes and `⟪u, u + e⟫ / (‖u‖ ‖u + e‖)` is the lag-one correlation.
-/

open scoped RealInnerProductSpace

namespace PersistenceLimits

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- If `‖e‖ ≤ q ‖u‖` with `q < 1`, the cosine between `u` and `u + e` is at least `√(1 - q²)`. -/
theorem correlation_floor (u e : E) (q : ℝ) (hq0 : 0 ≤ q) (hq1 : q < 1) (he : ‖e‖ ≤ q * ‖u‖) :
    Real.sqrt (1 - q ^ 2) * (‖u‖ * ‖u + e‖) ≤ ⟪u, u + e⟫ := by
  have hip : ⟪u, u + e⟫ = ‖u‖ ^ 2 + ⟪u, e⟫ := by
    rw [inner_add_right, real_inner_self_eq_norm_sq]
  have hsum : ‖u + e‖ ^ 2 = ‖u‖ ^ 2 + 2 * ⟪u, e⟫ + ‖e‖ ^ 2 := norm_add_sq_real u e
  have hcs : |⟪u, e⟫| ≤ ‖u‖ * ‖e‖ := abs_real_inner_le_norm u e
  have hnu : 0 ≤ ‖u‖ := norm_nonneg u
  have hne : 0 ≤ ‖e‖ := norm_nonneg e
  have hprod : ‖u‖ * ‖e‖ ≤ q * ‖u‖ ^ 2 := by
    have := mul_le_mul_of_nonneg_left he hnu
    nlinarith
  have hpos : 0 ≤ ‖u‖ ^ 2 + ⟪u, e⟫ := by
    have h1 := (abs_le.mp hcs).1
    have h2 := mul_le_mul_of_nonneg_right hq1.le (sq_nonneg ‖u‖)
    linarith
  have hq2 : 0 ≤ 1 - q ^ 2 := by nlinarith
  have he2 : ‖e‖ ^ 2 ≤ q ^ 2 * ‖u‖ ^ 2 := by
    have := mul_self_le_mul_self hne he
    nlinarith
  have key : (1 - q ^ 2) * (‖u‖ ^ 2 * ‖u + e‖ ^ 2) ≤ (‖u‖ ^ 2 + ⟪u, e⟫) ^ 2 := by
    rw [hsum]
    have h3 := mul_le_mul_of_nonneg_left he2 (mul_nonneg hq2 (sq_nonneg ‖u‖))
    nlinarith [sq_nonneg (q ^ 2 * ‖u‖ ^ 2 + ⟪u, e⟫)]
  rw [hip]
  have hlhs : 0 ≤ Real.sqrt (1 - q ^ 2) * (‖u‖ * ‖u + e‖) := by positivity
  have hsq : (Real.sqrt (1 - q ^ 2) * (‖u‖ * ‖u + e‖)) ^ 2 ≤ (‖u‖ ^ 2 + ⟪u, e⟫) ^ 2 := by
    rw [mul_pow, mul_pow, Real.sq_sqrt hq2]
    exact key
  exact (sq_le_sq₀ hlhs hpos).mp hsq

/-- The limit `3/4` is passed whenever the daily changes are below `√7/4` times the size of the series. -/
theorem above_three_quarters (u e : E) (q : ℝ) (hq0 : 0 ≤ q) (hq : q ^ 2 < 7 / 16) (hu : u ≠ 0)
    (he : ‖e‖ ≤ q * ‖u‖) : 3 / 4 < ⟪u, u + e⟫ / (‖u‖ * ‖u + e‖) := by
  have hq1 : q < 1 := by nlinarith
  have hnu : 0 < ‖u‖ := norm_pos_iff.mpr hu
  have hsum : 0 < ‖u + e‖ := by
    rw [norm_pos_iff]
    intro h
    have h1 : e = -u := eq_neg_of_add_eq_zero_right h
    rw [h1, norm_neg] at he
    nlinarith
  have hden : 0 < ‖u‖ * ‖u + e‖ := mul_pos hnu hsum
  have hroot : 3 / 4 < Real.sqrt (1 - q ^ 2) := by
    apply Real.lt_sqrt_of_sq_lt
    linarith
  rw [lt_div_iff₀ hden]
  exact lt_of_lt_of_le (mul_lt_mul_of_pos_right hroot hden) (correlation_floor u e q hq0 hq1 he)

end PersistenceLimits
