/-
Two units used one after the other that do not fit in memory together.

The request comes at time 0 and uses `a` (computed for `ca`), then `b`. A unit takes memory from the start of its
load, so `b` cannot begin to load before the computation of `a` ends. A schedule is the two starts: `sa` of the load
of `a` (it may be negative: ahead of the request) and `sb` of the load of `b`.

Checked with Lean 4.33.1 and Mathlib 4.33.1, from a project that has Mathlib:  lake env lean proofs/Sequence.lean
-/
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Sequence

/-- The loads `la`, `lb` and the computation `ca` of the first unit. -/
structure Units where
  la : ℝ
  lb : ℝ
  ca : ℝ
  la_pos : 0 < la
  lb_pos : 0 < lb
  ca_nonneg : 0 ≤ ca

variable (u : Units)

/-- When the use of `a` begins: at the request, or when its load ends, whichever is later. -/
noncomputable def useA (sa : ℝ) : ℝ := max 0 (sa + u.la)

/-- When the computation of `a` ends. -/
noncomputable def endA (sa : ℝ) : ℝ := useA u sa + u.ca

/-- The wait of the request: for `a`, and then for `b` after `a` is computed. -/
noncomputable def wait (sa sb : ℝ) : ℝ := useA u sa + (max (endA u sa) (sb + u.lb) - endA u sa)

/-- The two do not fit together: `b` begins to load only after `a` is computed. -/
def Feasible (sa sb : ℝ) : Prop := endA u sa ≤ sb

/-- No schedule waits less than the load of the second unit. -/
theorem wait_ge_lb (sa sb : ℝ) (h : Feasible u sa sb) : u.lb ≤ wait u sa sb := by
  unfold wait
  have h0 : (0 : ℝ) ≤ useA u sa := le_max_left _ _
  have h1 : sb + u.lb ≤ max (endA u sa) (sb + u.lb) := le_max_right _ _
  unfold Feasible at h
  linarith

/-- Swapping at the signal (the load of `a` begun at least `la` ahead, `b` loaded as soon as `a` is computed) waits
exactly the load of the second unit: it is optimal. -/
theorem swap_wait (sa : ℝ) (h : sa + u.la ≤ 0) : wait u sa (endA u sa) = u.lb := by
  have hA : useA u sa = 0 := max_eq_left h
  have hm : max (endA u sa) (endA u sa + u.lb) = endA u sa + u.lb :=
    max_eq_right (by linarith [u.lb_pos])
  unfold wait
  rw [hm, hA]
  ring

/-- Keeping `b` until `a` is asked for (the load of `a` begun at the request) waits both loads. -/
theorem keep_wait : wait u 0 (endA u 0) = u.la + u.lb := by
  have hA : useA u 0 = u.la := by
    unfold useA
    rw [zero_add]
    exact max_eq_right u.la_pos.le
  have hm : max (endA u 0) (endA u 0 + u.lb) = endA u 0 + u.lb :=
    max_eq_right (by linarith [u.lb_pos])
  unfold wait
  rw [hm, hA]
  ring

/-- So the rule "keep the unit whose own loss is larger" loses the whole load of the first unit, however the two
loads compare: the comparison of the units one by one is not the comparison of the schedules. -/
theorem keep_loses_la (sa : ℝ) (h : sa + u.la ≤ 0) :
    wait u 0 (endA u 0) - wait u sa (endA u sa) = u.la := by
  rw [keep_wait, swap_wait u sa h]
  ring

end Sequence
