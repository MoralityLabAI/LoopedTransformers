import TwinGoldFqt.CharacterComparison

/-! Exact deletion of forbidden residue classes in the restricted and
complete averages. No geometric comparison is used for the deleted class. -/
namespace TwinGoldFqt
noncomputable section
attribute [local instance] Classical.propDecidable

theorem godelProbe (M t : ℕ) (x : ℝ) (hx : 0 ≤ x) :
    0 ≤ binomialTail M t x := by
  unfold binomialTail
  positivity
#print axioms godelProbe
