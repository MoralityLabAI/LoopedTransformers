import NativeAudit
open Race.Native
namespace Guards
set_option linter.unusedVariables false

theorem stale {X : Type*} [TopologicalSpace X] (s t u : Set X)
    (h : s ⊆ t) (k : t ⊆ u) : closure s ⊆ closure u := by
  fail_if_success mesh_path (spaces X) 1 "[[[1,[1]],[0,[1]]]]"
  fail_if_success mesh_path (spaces X) 1 "[[[0,[1]]]]"
  fail_if_success mesh_path (spaces X) 1 "[[[2,[1]]]]"
  fail_if_success mesh_path (spaces X) 1 "[[[0,[2]],[1,[1]]]]"
  fail_if_success mesh_path (spaces X) 1 "[[[0,[0]],[1,[1]]]]"
  fail_if_success mesh_path (spaces X) 1 "[[[0,[1]],[1,[1]]],[]]"
  fail_if_success mesh_path (spaces X) 1 "exact h"
  mesh_path (spaces X) 1 "[[[0,[1]],[1,[1]]]]"

theorem wrongWay {X : Type*} [TopologicalSpace X] (s t : Set X) (h : t ⊆ s) : True := by
  fail_if_success
    have : closure s ⊆ closure t := by mesh_path (spaces X) 1 "[[[0,[1]]]]"
  trivial

theorem dualRegression {X : Type*} [PartialOrder X] (x y : X)
    (h : OrderDual.toDual x ≤ OrderDual.toDual y) : True := by
  fail_if_success mesh_query (plain X) 1 => OrderDual.toDual x ≤ OrderDual.toDual y
  fail_if_success
    have : x ≤ y := by mesh_path (plain X) 1 "[[[0,[]]]]"
  trivial

theorem reverseFalse : ¬ (∀ {X : Type} [TopologicalSpace X] (s t : Set X),
    s ⊆ t → closure t ⊆ closure s) := by
  intro h
  simpa using @h Unit ⊤ ∅ Set.univ (Set.empty_subset _)

theorem unrelatedFalse : ¬ (∀ {X : Type} [TopologicalSpace X] (s t : Set X),
    interior s ⊆ closure t) := by
  intro h
  simpa using @h Unit ⊤ Set.univ ∅

theorem strongFalse : ¬ (∀ {X : Type} [TopologicalSpace X] (s t : Set X),
    s ⊆ t → closure s ⊆ interior t) := by
  intro h
  let : TopologicalSpace Bool := ⊤
  have op := subset_interior_iff_isOpen.mp
    (subset_closure.trans (h ({true} : Set Bool) _ (Set.Subset.refl _)))
  rcases (TopologicalSpace.isOpen_top_iff _).mp op with h | h
  · have : true ∈ (∅ : Set Bool) := h ▸ (rfl : true ∈ ({true} : Set Bool))
    exact this
  · have : false ∈ ({true} : Set Bool) := h.symm ▸ Set.mem_univ false
    cases this

theorem boundsFalse : ¬ (∀ {X : Type} [Lattice X] (a b x : X), a ⊔ x ≤ b ⊓ x) := by
  intro h
  have := h (1 : ℕ) 0 0
  exact (by decide : ¬ ((1 : ℕ) ⊔ 0 ≤ 0 ⊓ 0)) this

theorem dependencyPositive {X : Type*} [TopologicalSpace X] {s t : Set X} :
    closure (s ∩ t) ⊆ closure s ∩ closure t := closure_inter_subset

#mesh_check dependencyPositive against closure_inter_subset
#print axioms stale
#print axioms wrongWay
#print axioms dualRegression
#print axioms reverseFalse
#print axioms unrelatedFalse
#print axioms strongFalse
#print axioms boundsFalse
end Guards
