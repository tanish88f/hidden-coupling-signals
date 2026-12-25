import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Subtracting a trailing mean leaves a persistent series

The deviation of `y` from its trailing `M`-day mean weights the last `M - 1` daily changes by `M-1, …, 1` (over `M`).
For independent changes of equal variance the lag-one autocorrelation is the ratio computed here.
-/

open Finset

namespace PersistenceLimits

private theorem sum_form (y : ℤ → ℝ) (t : ℤ) (n : ℕ) :
    ((n : ℝ) + 1) * y t - ∑ k ∈ range (n + 1), y (t - k)
      = ∑ j ∈ range n, ((n : ℝ) - j) * (y (t - j) - y (t - j - 1)) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have tele : ∑ j ∈ range (n + 1), (y (t - j) - y (t - j - 1)) = y t - y (t - (n + 1 : ℕ)) := by
      have h := sum_range_sub' (fun j : ℕ => y (t - j)) (n + 1)
      simpa [sub_sub] using h
    have split : ∑ j ∈ range (n + 1), (((n + 1 : ℕ) : ℝ) - j) * (y (t - j) - y (t - j - 1))
        = (∑ j ∈ range n, ((n : ℝ) - j) * (y (t - j) - y (t - j - 1)))
          + ∑ j ∈ range (n + 1), (y (t - j) - y (t - j - 1)) := by
      rw [sum_range_succ, sum_range_succ (fun j : ℕ => y (t - j) - y (t - j - 1)), ← add_assoc, ← sum_add_distrib]
      congr 1
      · exact sum_congr rfl fun j _ => by push_cast; ring
      · push_cast; ring
    rw [split, tele, ← ih, sum_range_succ (fun k : ℕ => y (t - k)) (n + 1)]
    push_cast
    ring

/-- The deviation from the trailing `M`-day mean is a weighted sum of the last `M - 1` daily changes. -/
theorem deviation_eq (y : ℤ → ℝ) (t : ℤ) (n : ℕ) :
    y t - (∑ k ∈ range (n + 1), y (t - k)) / (n + 1)
      = ∑ j ∈ range n, ((n : ℝ) - j) / (n + 1) * (y (t - j) - y (t - j - 1)) := by
  have hn : (n : ℝ) + 1 ≠ 0 := by positivity
  have h := sum_form y t n
  have h2 : ∑ j ∈ range n, ((n : ℝ) - j) / (n + 1) * (y (t - j) - y (t - j - 1))
      = (∑ j ∈ range n, ((n : ℝ) - j) * (y (t - j) - y (t - j - 1))) / (n + 1) := by
    rw [sum_div]
    exact sum_congr rfl fun j _ => by ring
  rw [h2, ← h]
  field_simp

/-- Sum of the squared weights `n, n-1, …, 1`. -/
theorem sum_weights_sq (n : ℕ) : 6 * ∑ j ∈ range n, ((n : ℝ) - j) ^ 2 = n * (n + 1) * (2 * n + 1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ']
    have : ∑ j ∈ range n, (((n + 1 : ℕ) : ℝ) - (j + 1 : ℕ)) ^ 2 = ∑ j ∈ range n, ((n : ℝ) - j) ^ 2 :=
      sum_congr rfl fun j _ => by push_cast; ring
    rw [this, mul_add, ih]
    push_cast
    ring

/-- Sum of the products of neighbouring weights. -/
theorem sum_weights_lag (n : ℕ) :
    3 * ∑ j ∈ range n, ((n : ℝ) - j) * ((n : ℝ) - j - 1) = ((n : ℝ) - 1) * n * (n + 1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ']
    have : ∑ j ∈ range n, (((n + 1 : ℕ) : ℝ) - (j + 1 : ℕ)) * (((n + 1 : ℕ) : ℝ) - (j + 1 : ℕ) - 1)
        = ∑ j ∈ range n, ((n : ℝ) - j) * ((n : ℝ) - j - 1) :=
      sum_congr rfl fun j _ => by push_cast; ring
    rw [this, mul_add, ih]
    push_cast
    ring

/-- With `M = n + 1` the lag-one autocorrelation of the deviation is `(2M - 4)/(2M - 1)`. -/
theorem lag_one_of_weights (n : ℕ) (hn : 0 < n) :
    (∑ j ∈ range n, ((n : ℝ) - j) * ((n : ℝ) - j - 1)) / (∑ j ∈ range n, ((n : ℝ) - j) ^ 2)
      = (2 * ((n : ℝ) + 1) - 4) / (2 * ((n : ℝ) + 1) - 1) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h1 := sum_weights_sq n
  have h2 := sum_weights_lag n
  have hden : ∑ j ∈ range n, ((n : ℝ) - j) ^ 2 = n * (n + 1) * (2 * n + 1) / 6 := by linarith
  have hnum : ∑ j ∈ range n, ((n : ℝ) - j) * ((n : ℝ) - j - 1) = ((n : ℝ) - 1) * n * (n + 1) / 3 := by linarith
  have e1 : 2 * ((n : ℝ) + 1) - 4 = 2 * n - 2 := by ring
  have e2 : 2 * ((n : ℝ) + 1) - 1 = 2 * n + 1 := by ring
  have h3 : 2 * (n : ℝ) + 1 ≠ 0 := by positivity
  have h4 : (n : ℝ) + 1 ≠ 0 := by positivity
  have h5 : (n : ℝ) ≠ 0 := hn'.ne'
  rw [hnum, hden, e1, e2]
  field_simp
  ring

/-- That autocorrelation is above `3/4` from `M = 7` on. -/
theorem lag_one_above_three_quarters (M : ℕ) (hM : 7 ≤ M) : (3 : ℝ) / 4 < (2 * M - 4) / (2 * M - 1) := by
  have h : (7 : ℝ) ≤ M := by exact_mod_cast hM
  rw [lt_div_iff₀ (by linarith)]
  linarith

end PersistenceLimits
