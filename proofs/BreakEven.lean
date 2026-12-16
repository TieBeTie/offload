/-
Keep or send away, when the next use is not known (ski rental).

A unit is in memory and idle. Keeping it costs `c` a second: the memory it holds is wanted by another unit, and `c` is
the wait that other unit is expected to pay for each second outside. Bringing it back costs its load `l`. The idle
time `t` is not known. The policy "keep until `T`, then send away" pays `c·t` if the use comes before `T` and
`c·T + l` otherwise; knowing `t`, one pays `min (c·t) l`.

Checked with Lean 4.33.1 and Mathlib 4.33.1, from a project that has Mathlib:  lake env lean proofs/BreakEven.lean
-/
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace BreakEven

/-- What "keep until `T`, then send away" pays when the use comes after `t`. -/
noncomputable def cost (c l T t : ℝ) : ℝ := if t < T then c * t else c * T + l

/-- What is paid knowing `t`: keep through, or send away at once. -/
noncomputable def opt (c l t : ℝ) : ℝ := min (c * t) l

/-- Keeping until the rent paid equals the load (`c·T = l`) never pays more than twice the least possible, whatever
the idle time: no forecast is needed for this bound. -/
theorem break_even_two (c l T t : ℝ) (hT : c * T = l) (hc : 0 ≤ c) (ht : 0 ≤ t) :
    cost c l T t ≤ 2 * opt c l t := by
  unfold cost opt
  by_cases h : t < T
  · have h1 : c * t ≤ c * T := mul_le_mul_of_nonneg_left h.le hc
    have h2 : 0 ≤ c * t := mul_nonneg hc ht
    rw [if_pos h, min_eq_left (by linarith)]
    linarith
  · have hTt : T ≤ t := not_lt.mp h
    have h1 : c * T ≤ c * t := mul_le_mul_of_nonneg_left hTt hc
    rw [if_neg h, min_eq_right (by linarith)]
    linarith

/-- With a forecast trusted by `lam ∈ (0, 1]`: if it says the idle time is long, send away early, at `lam·T`.
When the forecast is right (the use does come after the break-even time) this pays at most `1 + lam` times the least. -/
theorem trusted_right (c l T t lam : ℝ) (hl : 0 ≤ l) (hT : c * T = l) (hc : 0 ≤ c)
    (hlam : 0 ≤ lam) (hlong : T ≤ t) :
    cost c l (lam * T) t ≤ (1 + lam) * opt c l t := by
  unfold cost opt
  have h1 : c * T ≤ c * t := mul_le_mul_of_nonneg_left hlong hc
  rw [min_eq_right (by linarith)]
  by_cases h : t < lam * T
  · rw [if_pos h]
    have h2 : c * t ≤ c * (lam * T) := mul_le_mul_of_nonneg_left h.le hc
    have h3 : c * (lam * T) = lam * l := by rw [← hT]; ring
    have h4 : 0 ≤ lam * l := mul_nonneg hlam hl
    nlinarith
  · rw [if_neg h]
    have h3 : c * (lam * T) = lam * l := by rw [← hT]; ring
    rw [h3]
    ring_nf
    linarith

/-- And when the forecast is wrong, whatever the idle time, it pays at most `1 + 1/lam` times the least. -/
theorem trusted_wrong (c l T t lam : ℝ) (hl : 0 ≤ l) (hT : c * T = l) (hc : 0 ≤ c)
    (hlam : 0 < lam) (hlam1 : lam ≤ 1) (ht : 0 ≤ t) :
    cost c l (lam * T) t ≤ (1 + 1 / lam) * opt c l t := by
  unfold cost opt
  have h3 : c * (lam * T) = lam * l := by rw [← hT]; ring
  have hinv : 1 ≤ 1 / lam := by rw [le_div_iff₀ hlam]; linarith
  by_cases h : t < lam * T
  · have h2 : c * t ≤ c * (lam * T) := mul_le_mul_of_nonneg_left h.le hc
    have h4 : c * t ≤ l := by nlinarith
    have h5 : 0 ≤ c * t := mul_nonneg hc ht
    rw [if_pos h, min_eq_left h4]
    nlinarith
  · have hge : lam * T ≤ t := not_lt.mp h
    have h2 : c * (lam * T) ≤ c * t := mul_le_mul_of_nonneg_left hge hc
    rw [if_neg h, h3]
    have key : lam * l + l ≤ (1 + 1 / lam) * (lam * l) := by
      have hone : 1 / lam * lam = 1 := by rw [one_div]; exact inv_mul_cancel₀ hlam.ne'
      have : (1 + 1 / lam) * (lam * l) = lam * l + 1 / lam * lam * l := by ring
      rw [this, hone]
      linarith
    rcases le_total (c * t) l with hle | hle
    · rw [min_eq_left hle]
      have : (1 + 1 / lam) * (lam * l) ≤ (1 + 1 / lam) * (c * t) :=
        mul_le_mul_of_nonneg_left (by linarith) (by linarith)
      linarith
    · rw [min_eq_right hle]
      have : lam * l ≤ l := by nlinarith
      have : l ≤ (1 / lam) * l := by nlinarith
      linarith

end BreakEven
