/-
When does a load ahead of a use pay?

One loader. A unit is used with chance `p`, and a load ahead saves it the wait `T` (its horizon, s).
The load takes the loader for `t` s. With chance `q` a load that is needed arrives while it runs,
at a moment uniform on `[0, t]`, and waits for the rest of it.

  mean wait of that load       = t / 2, by mirror moments   (mean_wait)
  the load ahead pays          ⟺  p > q · t / (2 · T)      (pays_iff)
  loader idle,  q = 0          ⟹  any chance above 0 pays   (idle_loader)
  loader busy,  q = 1, T = t   ⟹  pays ⟺ p > 1/2           (busy_loader)
  a unit that came late, T up  ⟹  its bar is lower          (late_unit_lower_bar)

So the price of a load ahead is not a constant: it is `q / 2` of its time, and `q` is measured.
-/
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace LoadAhead

/-- What a load ahead gains: the wait it saves less the wait it makes for a load that is needed. -/
noncomputable def gain (p T q t : ℝ) : ℝ := p * T - q * (t / 2)

/-- A needed load that arrives at `x` waits `t - x`, and one that arrives at the mirror moment `t - x` waits `x`:
the two wait `t` together, so over arrivals spread evenly on `[0, t]` the mean wait is `t / 2`. -/
theorem mean_wait (t x : ℝ) : ((t - x) + (t - (t - x))) / 2 = t / 2 := by
  ring

theorem pays_iff (p T q t : ℝ) (hT : 0 < T) : 0 < gain p T q t ↔ q * t / (2 * T) < p := by
  unfold gain
  rw [div_lt_iff₀ (by linarith)]
  constructor <;> intro h <;> nlinarith

theorem idle_loader (p T t : ℝ) (hp : 0 < p) (hT : 0 < T) : 0 < gain p T 0 t := by
  unfold gain
  nlinarith [mul_pos hp hT]

theorem busy_loader (p t : ℝ) (ht : 0 < t) : 0 < gain p t 1 t ↔ 1 / 2 < p := by
  unfold gain
  constructor <;> intro h <;> nlinarith

theorem late_unit_lower_bar (q t T T' : ℝ) (hq : 0 ≤ q) (ht : 0 ≤ t) (hT : 0 < T) (h : T ≤ T') :
    q * t / (2 * T') ≤ q * t / (2 * T) :=
  div_le_div_of_nonneg_left (mul_nonneg hq ht) (by linarith) (by linarith)

end LoadAhead
