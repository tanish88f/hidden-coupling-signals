import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.GroupTheory.GroupAction.Basic
import Mathlib.GroupTheory.Perm.Basic
import Mathlib.Tactic

/-!
# What no rule can do

`V` is the finite set of values a rule can see, `ι` the set of candidate markets, `δ v k` the probability that the
rule names market `k` after seeing `v` (it may name none), `P k` the law of the values when `k` is the source.
-/

open Finset

namespace PersistenceLimits

variable {V ι : Type*} [Fintype V] [Fintype ι]

/-- The sum over sources of the success probability is at most `1` plus the distances to any reference law. -/
theorem total_success_le (P : ι → V → ℝ) (Q : V → ℝ) (δ : V → ι → ℝ)
    (hQ0 : ∀ v, 0 ≤ Q v) (hQ1 : ∑ v, Q v = 1) (hδ0 : ∀ v k, 0 ≤ δ v k) (hδ1 : ∀ v, ∑ k, δ v k ≤ 1) :
    ∑ k, ∑ v, δ v k * P k v ≤ 1 + ∑ k, ∑ v, max (P k v - Q v) 0 := by
  have hpoint : ∀ k v, δ v k * P k v ≤ δ v k * Q v + max (P k v - Q v) 0 := by
    intro k v
    have h1 : δ v k ≤ 1 := le_trans (single_le_sum (fun j _ => hδ0 v j) (mem_univ k)) (hδ1 v)
    have h2 : δ v k * (P k v - Q v) ≤ δ v k * max (P k v - Q v) 0 :=
      mul_le_mul_of_nonneg_left (le_max_left _ _) (hδ0 v k)
    have h3 : δ v k * max (P k v - Q v) 0 ≤ 1 * max (P k v - Q v) 0 :=
      mul_le_mul_of_nonneg_right h1 (le_max_right _ _)
    have h4 : δ v k * P k v = δ v k * Q v + δ v k * (P k v - Q v) := by ring
    linarith
  have hQ : ∑ k, ∑ v, δ v k * Q v ≤ 1 := by
    rw [sum_comm, ← hQ1]
    refine sum_le_sum fun v _ => ?_
    rw [← sum_mul]
    exact mul_le_of_le_one_left (hQ0 v) (hδ1 v)
  calc ∑ k, ∑ v, δ v k * P k v
      ≤ ∑ k, ∑ v, (δ v k * Q v + max (P k v - Q v) 0) :=
        sum_le_sum fun k _ => sum_le_sum fun v _ => hpoint k v
    _ = ∑ k, ∑ v, δ v k * Q v + ∑ k, ∑ v, max (P k v - Q v) 0 := by
        simp only [sum_add_distrib]
    _ ≤ 1 + ∑ k, ∑ v, max (P k v - Q v) 0 := by linarith

/-- For probability vectors the sum of the positive parts is the total variation distance, half the `L¹` distance. -/
theorem positive_part_eq_half (P Q : V → ℝ) (hP : ∑ v, P v = 1) (hQ : ∑ v, Q v = 1) :
    ∑ v, max (P v - Q v) 0 = (∑ v, |P v - Q v|) / 2 := by
  have h : ∀ a : ℝ, max a 0 = (a + |a|) / 2 := by
    intro a
    rcases le_total 0 a with ha | ha
    · rw [max_eq_left ha, abs_of_nonneg ha]; ring
    · rw [max_eq_right ha, abs_of_nonpos ha]; ring
  simp only [h]
  rw [← sum_div, sum_add_distrib, sum_sub_distrib, hP, hQ]
  ring

/-- If the values have the same law whichever market is the source, the success probabilities add up to at most `1`. -/
theorem total_success_le_one (Q : V → ℝ) (δ : V → ι → ℝ)
    (hQ0 : ∀ v, 0 ≤ Q v) (hQ1 : ∑ v, Q v = 1) (hδ0 : ∀ v k, 0 ≤ δ v k) (hδ1 : ∀ v, ∑ k, δ v k ≤ 1) :
    ∑ k, ∑ v, δ v k * Q v ≤ 1 := by
  simpa using total_success_le (fun _ => Q) Q δ hQ0 hQ1 hδ0 hδ1

/-- A rule that treats the markets alike, on exchangeable values, names each market with probability at most
one over the number of markets. -/
theorem impartial_le [DecidableEq ι] [MulAction (Equiv.Perm ι) V] (P : V → ℝ) (δ : V → ι → ℝ)
    (hP0 : ∀ v, 0 ≤ P v) (hP1 : ∑ v, P v = 1) (hP : ∀ (π : Equiv.Perm ι) (v : V), P (π • v) = P v)
    (hδ0 : ∀ v k, 0 ≤ δ v k) (hδ1 : ∀ v, ∑ k, δ v k ≤ 1)
    (hδ : ∀ (π : Equiv.Perm ι) (v : V) (k : ι), δ (π • v) (π k) = δ v k) (k : ι) :
    ∑ v, δ v k * P v ≤ 1 / Fintype.card ι := by
  have same : ∀ j, ∑ v, δ v j * P v = ∑ v, δ v k * P v := by
    intro j
    rw [← Equiv.sum_comp (MulAction.toPerm (Equiv.swap k j) : Equiv.Perm V) (fun v => δ v j * P v)]
    refine sum_congr rfl fun v _ => ?_
    have h := hδ (Equiv.swap k j) v k
    rw [Equiv.swap_apply_left] at h
    simp only [MulAction.toPerm_apply]
    rw [h, hP]
  have total : ∑ j, ∑ v, δ v j * P v ≤ 1 := total_success_le_one P δ hP0 hP1 hδ0 hδ1
  simp only [same, sum_const, card_univ, nsmul_eq_mul] at total
  have hcard : (0 : ℝ) < Fintype.card ι := by
    exact_mod_cast Fintype.card_pos_iff.mpr ⟨k⟩
  rw [le_div_iff₀ hcard]
  linarith

end PersistenceLimits
