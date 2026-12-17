import Mathlib

namespace EVALSA19

def line (a s p : ℝ) := a + p * s

/-- Error in a probability forecast controls regret by the range of slopes,
    given a feasible policy optimal at the forecast. -/
theorem posterior_regret (ai aj si sj p q span : ℝ)
    (hopt : line aj sj q ≤ line ai si q)
    (hs : |sj - si| ≤ span) :
    line aj sj p - line ai si p ≤ span * |p - q| := by
  have hprod : (p - q) * (sj - si) ≤ span * |p - q| := by
    calc
      (p - q) * (sj - si) ≤ |(p - q) * (sj - si)| := le_abs_self _
      _ = |p - q| * |sj - si| := abs_mul _ _
      _ ≤ |p - q| * span := mul_le_mul_of_nonneg_left hs (abs_nonneg _)
      _ = span * |p - q| := mul_comm _ _
  unfold line at *
  linarith

/-- Choosing a separate policy after observing a public signal cannot
    increase its expected cost before paying for the signal. -/
theorem signal_value (p a b va vb : ℝ)
    (hp : 0 ≤ p) (hp1 : p ≤ 1)
    (ha : va ≤ a) (hb : vb ≤ b) :
    p * va + (1-p) * vb ≤ p * a + (1-p) * b := by
  have h1 := mul_le_mul_of_nonneg_left ha hp
  have h2 := mul_le_mul_of_nonneg_left hb (sub_nonneg.mpr hp1)
  linarith

/-- An upper bound on an affine regret at both endpoints also bounds
    regret throughout their convex hull. -/
theorem endpoint_bound (x y K t : ℝ)
    (hx : x ≤ K) (hy : y ≤ K) (ht : 0 ≤ t) (ht1 : t ≤ 1) :
    (1-t)*x + t*y ≤ K := by
  have h1 := mul_le_mul_of_nonneg_left hx (sub_nonneg.mpr ht1)
  have h2 := mul_le_mul_of_nonneg_left hy ht
  linarith

end EVALSA19
#print axioms EVALSA19.posterior_regret
#print axioms EVALSA19.signal_value
#print axioms EVALSA19.endpoint_bound
