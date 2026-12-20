import Mathlib

section
set_option autoImplicit false in
theorem join_40ac245ccc45fb42 {X : Type*} [TopologicalSpace X] (s : Set X) : ∃ K : Set X, s ⊆ K ∧ IsClosed K := by
  exact ⟨_, (_root_.subset_closure), (_root_.isClosed_closure)⟩

#print axioms join_40ac245ccc45fb42
end

section
set_option autoImplicit false in
theorem join_bdf775e0f515602a {X : Type*} [TopologicalSpace X] (s : Set X) : ∃ U : Set X, IsOpen U ∧ U ⊆ s := by
  exact ⟨_, (_root_.isOpen_interior), (_root_.interior_subset)⟩

#print axioms join_bdf775e0f515602a
end

section
set_option autoImplicit false in
theorem join_a1a6ad6d6059a27b {α : Type*} [SemilatticeSup α] (x y : α) : ∃ z : α, x ≤ z ∧ y ≤ z := by
  exact ⟨_, (_root_.le_sup_left), (_root_.le_sup_right)⟩

#print axioms join_a1a6ad6d6059a27b
end

section
set_option autoImplicit false in
theorem join_1a1ca0cb005ead70 {α : Type*} [SemilatticeInf α] (x y : α) : ∃ z : α, z ≤ x ∧ z ≤ y := by
  exact ⟨_, (_root_.inf_le_left), (_root_.inf_le_right)⟩

#print axioms join_1a1ca0cb005ead70
end

section
set_option autoImplicit false in
theorem join_33dc0f5320585776 {α : Type*} (s t : Set α) : ∃ u : Set α, s ⊆ u ∧ t ⊆ u := by
  exact ⟨_, (_root_.Set.subset_union_left), (_root_.Set.subset_union_right)⟩

#print axioms join_33dc0f5320585776
end

section
set_option autoImplicit false in
theorem join_456feb2f6c260713 {α : Type*} [DecidableEq α] (s t : Finset α) : ∃ u : Finset α, u ⊆ s ∧ u ⊆ t := by
  exact ⟨_, (_root_.Finset.inter_subset_left), (_root_.Finset.inter_subset_right)⟩

#print axioms join_456feb2f6c260713
end

section
set_option autoImplicit false in
theorem join_05becce2c7efc80d {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y] (h : X ≃ₜ Y) (x : X) (y : Y) : ∃ g : Y → X, g (h x) = x ∧ h (g y) = y := by
  refine ⟨_, ?_, (_root_.Homeomorph.apply_symm_apply h y)⟩
  first | exact (_root_.Homeomorph.apply_symm_apply h y) | apply _root_.Homeomorph.apply_symm_apply.mpr <;> assumption | solve_by_elim only [_root_.Homeomorph.apply_symm_apply]

#print axioms join_05becce2c7efc80d
end

section
set_option autoImplicit false in
theorem join_d5978b0637e0a909 {K M : Type*} [Field K] [AddCommGroup M] [Module K M] (s : Set M) : ∃ p : Submodule K M, s ⊆ (p : Set M) ∧ ∀ q : Submodule K M, s ⊆ (q : Set M) → p ≤ q := by
  exact ⟨_, (_root_.Submodule.subset_span), (fun _ hx => _root_.Submodule.span_le.mpr hx)⟩

#print axioms join_d5978b0637e0a909
end

section
set_option autoImplicit false in
theorem join_992ab97826a628fe {R : Type*} [CommRing R] (s : Set R) : ∃ I : Ideal R, s ⊆ (I : Set R) ∧ ∀ J : Ideal R, s ⊆ (J : Set R) → I ≤ J := by
  exact ⟨_, (_root_.Ideal.subset_span), (fun _ hx => _root_.Ideal.span_le.mpr hx)⟩

#print axioms join_992ab97826a628fe
end

section
set_option autoImplicit false in
theorem join_893eaa15e5227e6a {G : Type*} [Group G] (s : Set G) : ∃ H : Subgroup G, s ⊆ (H : Set G) ∧ ∀ K : Subgroup G, s ⊆ (K : Set G) → H ≤ K := by
  refine ⟨sInf {K : Subgroup G | s ⊆ (K : Set G)}, ?_, ?_⟩
  · intro x hx
    exact Set.mem_iInter.mpr (fun K => Set.mem_iInter.mpr (fun hK => hK hx))
  · intro K hK
    exact sInf_le hK

#print axioms join_893eaa15e5227e6a
end

section
set_option autoImplicit false in
theorem join_a9242fe03e0e5aa1 {α : Type*} [CompleteLattice α] (s : Set α) : ∃ a : α, (∀ b ∈ s, b ≤ a) ∧ ∀ x, (∀ b ∈ s, b ≤ x) → a ≤ x := by
  exact ⟨_, (fun _ hx => _root_.le_sSup hx), (fun _ hx => _root_.sSup_le hx)⟩

#print axioms join_a9242fe03e0e5aa1
end

section
set_option autoImplicit false in
theorem join_9aea89fc377968b8 {α : Type*} [CompleteLattice α] (s : Set α) : ∃ a : α, (∀ b ∈ s, a ≤ b) ∧ ∀ x, (∀ b ∈ s, x ≤ b) → x ≤ a := by
  exact ⟨_, (fun _ hx => _root_.sInf_le hx), (fun _ hx => _root_.le_sInf hx)⟩

#print axioms join_9aea89fc377968b8
end
