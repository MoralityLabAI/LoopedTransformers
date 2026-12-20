import Mathlib

/- A readable edition of the twelve checked development examples. The archive retains
   the original generated terms, including tactic alternatives and task identifiers. -/
namespace Witnesses

/- Topological and order bounds -/

theorem closedSuperset {X : Type*} [TopologicalSpace X] (s : Set X) :
    ∃ K : Set X, s ⊆ K ∧ IsClosed K := by
  exact ⟨_, (subset_closure), (isClosed_closure)⟩

theorem openSubset {X : Type*} [TopologicalSpace X] (s : Set X) :
    ∃ U : Set X, IsOpen U ∧ U ⊆ s := by
  exact ⟨_, (isOpen_interior), (interior_subset)⟩

theorem commonUpperBound {α : Type*} [SemilatticeSup α] (x y : α) :
    ∃ z : α, x ≤ z ∧ y ≤ z := by
  exact ⟨_, (le_sup_left), (le_sup_right)⟩

theorem commonLowerBound {α : Type*} [SemilatticeInf α] (x y : α) :
    ∃ z : α, z ≤ x ∧ z ≤ y := by
  exact ⟨_, (inf_le_left), (inf_le_right)⟩

theorem commonSuperset {α : Type*} (s t : Set α) :
    ∃ u : Set α, s ⊆ u ∧ t ⊆ u := by
  exact ⟨_, (Set.subset_union_left), (Set.subset_union_right)⟩

theorem commonFiniteSubset {α : Type*} [DecidableEq α] (s t : Finset α) :
    ∃ u : Finset α, u ⊆ s ∧ u ⊆ t := by
  exact ⟨_, (Finset.inter_subset_left), (Finset.inter_subset_right)⟩

/- An inverse supplies the shared function. -/

theorem inverseOnTwoPoints {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    (h : X ≃ₜ Y) (x : X) (y : Y) :
    ∃ g : Y → X, g (h x) = x ∧ h (g y) = y := by
  exact ⟨_, h.symm_apply_apply x, h.apply_symm_apply y⟩

/- Universal properties of generated subobjects -/

theorem leastSubmodule {K M : Type*} [Field K] [AddCommGroup M] [Module K M] (s : Set M) :
    ∃ p : Submodule K M, s ⊆ (p : Set M) ∧ ∀ q : Submodule K M, s ⊆ (q : Set M) → p ≤ q := by
  exact ⟨_, (Submodule.subset_span), (fun _ hx => Submodule.span_le.mpr hx)⟩

theorem leastIdeal {R : Type*} [CommRing R] (s : Set R) :
    ∃ I : Ideal R, s ⊆ (I : Set R) ∧ ∀ J : Ideal R, s ⊆ (J : Set R) → I ≤ J := by
  exact ⟨_, (Ideal.subset_span), (fun _ hx => Ideal.span_le.mpr hx)⟩

theorem leastSubgroup {G : Type*} [Group G] (s : Set G) :
    ∃ H : Subgroup G, s ⊆ (H : Set G) ∧ ∀ K : Subgroup G, s ⊆ (K : Set G) → H ≤ K := by
  refine ⟨sInf {K : Subgroup G | s ⊆ (K : Set G)}, ?_, ?_⟩
  · intro x hx
    exact Set.mem_iInter.mpr (fun K => Set.mem_iInter.mpr (fun hK => hK hx))
  · intro K hK
    exact sInf_le hK

/- Suprema and infima -/

theorem leastUpperBound {α : Type*} [CompleteLattice α] (s : Set α) :
    ∃ a : α, (∀ b ∈ s, b ≤ a) ∧ ∀ x, (∀ b ∈ s, b ≤ x) → a ≤ x := by
  exact ⟨_, (fun _ hx => le_sSup hx), (fun _ hx => sSup_le hx)⟩

theorem greatestLowerBound {α : Type*} [CompleteLattice α] (s : Set α) :
    ∃ a : α, (∀ b ∈ s, a ≤ b) ∧ ∀ x, (∀ b ∈ s, x ≤ b) → x ≤ a := by
  exact ⟨_, (fun _ hx => sInf_le hx), (fun _ hx => le_sInf hx)⟩

#print axioms closedSuperset
#print axioms openSubset
#print axioms commonUpperBound
#print axioms commonLowerBound
#print axioms commonSuperset
#print axioms commonFiniteSubset
#print axioms inverseOnTwoPoints
#print axioms leastSubmodule
#print axioms leastIdeal
#print axioms leastSubgroup
#print axioms leastUpperBound
#print axioms greatestLowerBound

end Witnesses
