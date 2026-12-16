import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-!
Demand for memory, for any number of units and any order of uses.

Time is a number of steps. `need t` is the set of units that must be in memory at step `t` for no use to wait:
a unit is needed from one load before its use begins until its use ends, because a load holds the memory it fills.
`res t` is what a plan keeps in memory at step `t`. The budget is `B`.

`no_wait_iff`: a plan within the budget under which no use waits exists exactly when the demand
`∑ i ∈ need t, size i` never exceeds the budget.
`overload_forces_absence`: at a step where the demand exceeds the budget, every plan within the budget lacks a unit
that is needed, so some use waits, whatever the plan knows about the future.

Checked with Lean 4.33.1 and Mathlib 4.33.1, from a project that has Mathlib:  lake env lean proofs/Demand.lean
-/

open Finset

variable {n : ℕ} (size : Fin n → ℝ) (B : ℝ)

theorem no_wait_iff (hsize : ∀ i, 0 ≤ size i) (need : ℕ → Finset (Fin n)) :
    (∃ res : ℕ → Finset (Fin n), (∀ t, ∑ i ∈ res t, size i ≤ B) ∧ ∀ t, need t ⊆ res t) ↔
      ∀ t, ∑ i ∈ need t, size i ≤ B := by
  constructor
  · rintro ⟨res, hB, hsub⟩ t
    have h : ∑ i ∈ need t, size i ≤ ∑ i ∈ res t, size i :=
      sum_le_sum_of_subset_of_nonneg (hsub t) (fun i _ _ => hsize i)
    linarith [hB t]
  · intro h
    exact ⟨need, h, fun t => Subset.refl _⟩

theorem overload_forces_absence (hsize : ∀ i, 0 ≤ size i) (need res : ℕ → Finset (Fin n)) (t : ℕ)
    (hB : ∑ i ∈ res t, size i ≤ B) (hover : B < ∑ i ∈ need t, size i) :
    ∃ i ∈ need t, i ∉ res t := by
  by_contra hno
  have hsub : need t ⊆ res t := by
    intro i hi
    by_contra hni
    exact hno ⟨i, hi, hni⟩
  have h : ∑ i ∈ need t, size i ≤ ∑ i ∈ res t, size i :=
    sum_le_sum_of_subset_of_nonneg hsub (fun i _ _ => hsize i)
  linarith
