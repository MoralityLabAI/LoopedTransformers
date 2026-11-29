import Mathlib

namespace EVALSA20

/-- A finite weighted posterior cost of a policy, with a fixed total mass.
    Partitioning observations into disjoint cells permits separate minimization. -/
theorem two_cell_value (p c0 c1 v0 v1 : ℝ)
    (hp : 0 ≤ p) (hp1 : p ≤ 1)
    (h0 : v0 ≤ c0) (h1 : v1 ≤ c1) :
    p * v0 + (1-p) * v1 ≤ p * c0 + (1-p) * c1 := by
  have hA := mul_le_mul_of_nonneg_left h0 hp
  have hB := mul_le_mul_of_nonneg_left h1 (sub_nonneg.mpr hp1)
  linarith

/-- A fee larger than an available upper bound on gross savings
    makes the specified acquisition uneconomic. -/
theorem fee_dominance (blind informed fee bound : ℝ)
    (h : blind - informed ≤ bound) (hf : bound ≤ fee) :
    blind ≤ informed + fee := by linarith

/-- With a common stopping cost, each individually useless probe
    can be uneconomic despite a strictly valuable joint observation. -/
theorem complementary_pair (blind singleA singleB joint feeA feeB : ℝ)
    (ha : singleA = blind) (hb : singleB = blind)
    (hfa : 0 < feeA) (hfb : 0 < feeB)
    (hj : joint + feeA + feeB < blind) :
    blind < singleA + feeA ∧ blind < singleB + feeB ∧
      joint + feeA + feeB < blind := by
  exact ⟨by linarith, by linarith, hj⟩

/-- The feasible continuation menu is fixed; exact per-cell
    minimization cannot do worse than any shared feasible policy. -/
theorem finite_information_value {I A : Type*} [Fintype I]
    (weight : I → ℝ) (cost : I → A → ℝ)
    (chosen : I → A) (blind : A)
    (hw : ∀ i, 0 ≤ weight i)
    (hmin : ∀ i, cost i (chosen i) ≤ cost i blind) :
    ∑ i, weight i * cost i (chosen i) ≤
      ∑ i, weight i * cost i blind := by
  apply Finset.sum_le_sum
  intro i _
  exact mul_le_mul_of_nonneg_left (hmin i) (hw i)

end EVALSA20
#print axioms EVALSA20.two_cell_value
#print axioms EVALSA20.fee_dominance
#print axioms EVALSA20.complementary_pair
#print axioms EVALSA20.finite_information_value
