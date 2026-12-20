import Lean
import Mathlib.Topology.Order
import Mathlib.Topology.Constructions.SumProd
import Mathlib.Topology.NhdsSet
import Mathlib.Topology.ContinuousOn
import Mathlib.Order.Filter.Tendsto
import Mathlib.Data.Finset.Card
import Mathlib.Data.Set.Finite.Basic
import Mathlib.Data.Nat.GCD.Basic
import Mathlib.Algebra.Group.Subgroup.Basic
import Mathlib.Algebra.Order.Group.Basic
import Mathlib.Data.Set.Function

/-! Human-readable renderings of six recovered paths. The original target modules
are absent. The full replay uses the exported types with all universe parameters. -/
namespace Recovered
universe u v

section Support
variable {X : Type u} {M : Type v}

theorem support_pointwise_neg [SubtractionMonoid M] (f : X → M) :
    (Function.support fun x => -f x) = Function.support f := by
  apply Function.support_comp_eq
  apply neg_eq_zero

theorem mulSupport_pointwise_inv [DivisionMonoid M] (f : X → M) :
    (Function.mulSupport fun x => (f x)⁻¹) = Function.mulSupport f := by
  apply Function.mulSupport_comp_eq
  apply inv_eq_one

theorem support_smul [AddMonoid M] (f : X → M) (n : ℕ) :
    (Function.support fun x => n • f x) ⊆ Function.support f := by
  apply Function.support_comp_subset
  apply nsmul_zero

theorem support_neg [SubtractionMonoid M] (f : X → M) :
    Function.support (-f) = Function.support f := by
  simp only [Pi.neg_def]
  apply Function.support_comp_eq
  apply neg_eq_zero
end Support

section Neighborhoods
variable {X : Type u} [TopologicalSpace X]

theorem from_left [Preorder X] (a : X) :
    nhdsWithin a (Set.Iio a) ≤ nhdsWithin a {a}ᶜ := by
  apply nhdsWithin_mono
  simp only [Set.subset_compl_singleton_iff]
  apply Set.self_notMem_Iio

theorem from_both_sides [LinearOrder X] (a : X) :
    nhdsWithin a (Set.Ici a) ⊔ nhdsWithin a (Set.Iic a) = nhds a := by
  simp only [← nhdsWithin_union]
  simp only [Set.Ici_union_Iic]
  apply nhdsWithin_univ
end Neighborhoods

#print axioms support_pointwise_neg
#print axioms mulSupport_pointwise_inv
#print axioms support_smul
#print axioms support_neg
#print axioms from_left
#print axioms from_both_sides
end Recovered
