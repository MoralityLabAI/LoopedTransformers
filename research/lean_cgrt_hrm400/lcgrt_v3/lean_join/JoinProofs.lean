import Mathlib

namespace Proof_d6348c4e5e493294
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_462df8937f0af8c0 {R : Type u_1} {M : Type u_2} [inst : Ring R] [inst_1 : AddCommGroup M] [inst_2 : _root_.Module R M] (S : Type u_3) [inst_3 : Ring S] [inst_4 : SMul S R] [inst_5 : _root_.Module S M] [inst_6 : IsScalarTower S R M] (P : Submodule R M) (x : M) : ∃ taskWitness, ((Submodule.Quotient.restrictScalarsEquiv S P) taskWitness = Submodule.Quotient.mk x) ∧ ((Submodule.Quotient.restrictScalarsEquiv S P).symm taskWitness = Submodule.Quotient.mk x) := by
  exact ⟨_, (_root_.Submodule.Quotient.restrictScalarsEquiv_mk S P x), (_root_.Submodule.Quotient.restrictScalarsEquiv_symm_mk S P x)⟩

#print axioms join_462df8937f0af8c0
end
end Proof_d6348c4e5e493294

namespace Proof_a16a6a48ad913629
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_462df8937f0af8c0 {R : Type u_1} {M : Type u_2} [inst : Ring R] [inst_1 : AddCommGroup M] [inst_2 : _root_.Module R M] (S : Type u_3) [inst_3 : Ring S] [inst_4 : SMul S R] [inst_5 : _root_.Module S M] [inst_6 : IsScalarTower S R M] (P : Submodule R M) (x : M) : ∃ taskWitness, ((Submodule.Quotient.restrictScalarsEquiv S P) taskWitness = Submodule.Quotient.mk x) ∧ ((Submodule.Quotient.restrictScalarsEquiv S P).symm taskWitness = Submodule.Quotient.mk x) := by
  exact ⟨_, (_root_.Submodule.Quotient.restrictScalarsEquiv_symm_mk S P x), (_root_.Submodule.Quotient.restrictScalarsEquiv_symm_mk S P x)⟩

#print axioms join_462df8937f0af8c0
end
end Proof_a16a6a48ad913629

namespace Proof_288487b62d855b46
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_462df8937f0af8c0 {R : Type u_1} {M : Type u_2} [inst : Ring R] [inst_1 : AddCommGroup M] [inst_2 : _root_.Module R M] (S : Type u_3) [inst_3 : Ring S] [inst_4 : SMul S R] [inst_5 : _root_.Module S M] [inst_6 : IsScalarTower S R M] (P : Submodule R M) (x : M) : ∃ taskWitness, ((Submodule.Quotient.restrictScalarsEquiv S P) taskWitness = Submodule.Quotient.mk x) ∧ ((Submodule.Quotient.restrictScalarsEquiv S P).symm taskWitness = Submodule.Quotient.mk x) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Submodule.Quotient.restrictScalarsEquiv_mk, _root_.Submodule.Quotient.restrictScalarsEquiv_symm_mk]

#print axioms join_462df8937f0af8c0
end
end Proof_288487b62d855b46

namespace Proof_af55443df24c3e8e
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_462df8937f0af8c0 {R : Type u_1} {M : Type u_2} [inst : Ring R] [inst_1 : AddCommGroup M] [inst_2 : _root_.Module R M] (S : Type u_3) [inst_3 : Ring S] [inst_4 : SMul S R] [inst_5 : _root_.Module S M] [inst_6 : IsScalarTower S R M] (P : Submodule R M) (x : M) : ∃ taskWitness, ((Submodule.Quotient.restrictScalarsEquiv S P) taskWitness = Submodule.Quotient.mk x) ∧ ((Submodule.Quotient.restrictScalarsEquiv S P).symm taskWitness = Submodule.Quotient.mk x) := by
  exact ⟨_, (_root_.Submodule.Quotient.restrictScalarsEquiv_mk _ _ _), (_root_.Submodule.Quotient.restrictScalarsEquiv_symm_mk _ _ _)⟩

#print axioms join_462df8937f0af8c0
end
end Proof_af55443df24c3e8e

namespace Proof_ba342acd6eb3802d
section
universe u
set_option autoImplicit false in
theorem join_07955dcbdd2aabc4 {α : Type u} (s t u : Set α) : ∃ taskWitness, (s ∪ taskWitness = s ∪ t ∪ (s ∪ u)) ∧ (s ∩ t ∪ u = (s ∪ u) ∩ taskWitness) := by
  exact ⟨_, (_root_.Set.union_union_distrib_left s t u), (_root_.Set.inter_union_distrib_right s t u)⟩

#print axioms join_07955dcbdd2aabc4
end
end Proof_ba342acd6eb3802d

namespace Proof_0058d19e6e4957f5
section
universe u
set_option autoImplicit false in
theorem join_07955dcbdd2aabc4 {α : Type u} (s t u : Set α) : ∃ taskWitness, (s ∪ taskWitness = s ∪ t ∪ (s ∪ u)) ∧ (s ∩ t ∪ u = (s ∪ u) ∩ taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Set.union_union_distrib_left, _root_.Set.inter_union_distrib_right]

#print axioms join_07955dcbdd2aabc4
end
end Proof_0058d19e6e4957f5

namespace Proof_348e9f2a2614d484
section
universe u
set_option autoImplicit false in
theorem join_07955dcbdd2aabc4 {α : Type u} (s t u : Set α) : ∃ taskWitness, (s ∪ taskWitness = s ∪ t ∪ (s ∪ u)) ∧ (s ∩ t ∪ u = (s ∪ u) ∩ taskWitness) := by
  exact ⟨_, (_root_.Set.union_union_distrib_left _ _ _), (_root_.Set.inter_union_distrib_right _ _ _)⟩

#print axioms join_07955dcbdd2aabc4
end
end Proof_348e9f2a2614d484

namespace Proof_2f80337b3e4bebaf
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_17e5a1eed5043dfa {α : Type u_1} {β : Type u_2} {γ : Type u_3} (f : α → β) (g : α → γ) (g' : β → γ) : ∃ taskWitness, (taskWitnessᶜ.domRestrict (Function.extend f g g') = g' ∘ Subtype.val) ∧ (Set.range (Function.extend f g g') ⊆ Set.range g ∪ g' '' taskWitnessᶜ) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Set.restrict_extend_compl_range, _root_.Set.range_extend_subset]

#print axioms join_17e5a1eed5043dfa
end
end Proof_2f80337b3e4bebaf

namespace Proof_e8aefda58b38b390
section
universe u_1 u_4 u_5
set_option autoImplicit false in
theorem join_2399dabf06fc7dd0 {R : Type u_1} [inst : CommSemiring R] {m : Type u_4} {n : Type u_5} [inst_1 : DecidableEq n] [inst_2 : Fintype n] (M : Matrix m n R) : ∃ taskWitness, (LinearMap.toMatrix' taskWitness = M) ∧ (taskWitness.range = Submodule.span R (Set.range M.col)) := by
  exact ⟨_, (_root_.LinearMap.toMatrix'_toLin' M), (_root_.Matrix.range_toLin' M)⟩

#print axioms join_2399dabf06fc7dd0
end
end Proof_e8aefda58b38b390

namespace Proof_540e605aa829323d
section
universe u_1 u_4 u_5
set_option autoImplicit false in
theorem join_2399dabf06fc7dd0 {R : Type u_1} [inst : CommSemiring R] {m : Type u_4} {n : Type u_5} [inst_1 : DecidableEq n] [inst_2 : Fintype n] (M : Matrix m n R) : ∃ taskWitness, (LinearMap.toMatrix' taskWitness = M) ∧ (taskWitness.range = Submodule.span R (Set.range M.col)) := by
  exact ⟨_, (_root_.LinearMap.toMatrix'_toLin' M), (_root_.Matrix.range_mulVecLin M)⟩

#print axioms join_2399dabf06fc7dd0
end
end Proof_540e605aa829323d

namespace Proof_f1da7bba465995c9
section
universe u_1 u_4 u_5
set_option autoImplicit false in
theorem join_2399dabf06fc7dd0 {R : Type u_1} [inst : CommSemiring R] {m : Type u_4} {n : Type u_5} [inst_1 : DecidableEq n] [inst_2 : Fintype n] (M : Matrix m n R) : ∃ taskWitness, (LinearMap.toMatrix' taskWitness = M) ∧ (taskWitness.range = Submodule.span R (Set.range M.col)) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.LinearMap.toMatrix'_toLin', _root_.Matrix.range_toLin']

#print axioms join_2399dabf06fc7dd0
end
end Proof_f1da7bba465995c9

namespace Proof_ed11c8c0b9d4533a
section
universe u_1 u_4 u_5
set_option autoImplicit false in
theorem join_2399dabf06fc7dd0 {R : Type u_1} [inst : CommSemiring R] {m : Type u_4} {n : Type u_5} [inst_1 : DecidableEq n] [inst_2 : Fintype n] (M : Matrix m n R) : ∃ taskWitness, (LinearMap.toMatrix' taskWitness = M) ∧ (taskWitness.range = Submodule.span R (Set.range M.col)) := by
  exact ⟨_, (_root_.LinearMap.toMatrix'_toLin' _), (_root_.Matrix.range_toLin' _)⟩

#print axioms join_2399dabf06fc7dd0
end
end Proof_ed11c8c0b9d4533a

namespace Proof_19f093779e6bcee7
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_14241c7eae24524b (A : Type u_1) [inst : CommRing A] [inst_1 : IsDomain A] [inst_2 : UniqueFactorizationMonoid A] {K : Type u_2} [inst_3 : Field K] [inst_4 : Algebra A K] [inst_5 : IsFractionRing A K] (x : K) : ∃ taskWitness, (IsRelPrime taskWitness ↑(IsFractionRing.den A x)) ∧ ((algebraMap A K) taskWitness / (algebraMap A K) ↑(IsFractionRing.den A x) = x) := by
  exact ⟨_, (_root_.IsFractionRing.num_den_reduced _ _), (_root_.IsFractionRing.mk'_num_den' _ _)⟩

#print axioms join_14241c7eae24524b
end
end Proof_19f093779e6bcee7

namespace Proof_719304af0680e3ed
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_14241c7eae24524b (A : Type u_1) [inst : CommRing A] [inst_1 : IsDomain A] [inst_2 : UniqueFactorizationMonoid A] {K : Type u_2} [inst_3 : Field K] [inst_4 : Algebra A K] [inst_5 : IsFractionRing A K] (x : K) : ∃ taskWitness, (IsRelPrime taskWitness ↑(IsFractionRing.den A x)) ∧ ((algebraMap A K) taskWitness / (algebraMap A K) ↑(IsFractionRing.den A x) = x) := by
  exact ⟨_, (_root_.IsFractionRing.num_den_reduced A x), (_root_.IsFractionRing.mk'_num_den' A x)⟩

#print axioms join_14241c7eae24524b
end
end Proof_719304af0680e3ed

namespace Proof_b08b858726621855
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_14241c7eae24524b (A : Type u_1) [inst : CommRing A] [inst_1 : IsDomain A] [inst_2 : UniqueFactorizationMonoid A] {K : Type u_2} [inst_3 : Field K] [inst_4 : Algebra A K] [inst_5 : IsFractionRing A K] (x : K) : ∃ taskWitness, (IsRelPrime taskWitness ↑(IsFractionRing.den A x)) ∧ ((algebraMap A K) taskWitness / (algebraMap A K) ↑(IsFractionRing.den A x) = x) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.IsFractionRing.num_den_reduced, _root_.IsFractionRing.mk'_num_den']

#print axioms join_14241c7eae24524b
end
end Proof_b08b858726621855

namespace Proof_4faf08f76da226ee
section
universe u_1
set_option autoImplicit false in
theorem join_71528a997e85a37c {α : Type u_1} [inst : ConditionallyCompleteLinearOrder α] (s t : Set α) : ∃ taskWitness, (min (sInf s) (sInf t) ≤ sInf taskWitness) ∧ (sSup taskWitness ≤ max (sSup s) (sSup t)) := by
  exact ⟨_, (_root_.le_csInf_union s t), (_root_.csSup_union_le s t)⟩

#print axioms join_71528a997e85a37c
end
end Proof_4faf08f76da226ee

namespace Proof_09f66770a0118ba1
section
universe u_1
set_option autoImplicit false in
theorem join_71528a997e85a37c {α : Type u_1} [inst : ConditionallyCompleteLinearOrder α] (s t : Set α) : ∃ taskWitness, (min (sInf s) (sInf t) ≤ sInf taskWitness) ∧ (sSup taskWitness ≤ max (sSup s) (sSup t)) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.le_csInf_union, _root_.csSup_union_le]

#print axioms join_71528a997e85a37c
end
end Proof_09f66770a0118ba1

namespace Proof_7cdb794ef98af064
section
universe u_1
set_option autoImplicit false in
theorem join_71528a997e85a37c {α : Type u_1} [inst : ConditionallyCompleteLinearOrder α] (s t : Set α) : ∃ taskWitness, (min (sInf s) (sInf t) ≤ sInf taskWitness) ∧ (sSup taskWitness ≤ max (sSup s) (sSup t)) := by
  exact ⟨_, (_root_.le_csInf_union _ _), (_root_.csSup_union_le _ _)⟩

#print axioms join_71528a997e85a37c
end
end Proof_7cdb794ef98af064

namespace Proof_c3d0f8e7a410c23c
section
universe u_1
set_option autoImplicit false in
theorem join_545e8d6456232a2c {α : Type u_1} [inst : LinearOrder α] (s : Set α) (x : ↑s) : ∃ taskWitness, (↑x ∈ s.ordConnectedComponent taskWitness) ∧ (s.ordConnectedComponent taskWitness = s.ordConnectedComponent ↑x) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Set.mem_ordConnectedComponent_ordConnectedProj, _root_.Set.ordConnectedComponent_ordConnectedProj]

#print axioms join_545e8d6456232a2c
end
end Proof_c3d0f8e7a410c23c

namespace Proof_6d15b62be81df744
section
universe u_1
set_option autoImplicit false in
theorem join_545e8d6456232a2c {α : Type u_1} [inst : LinearOrder α] (s : Set α) (x : ↑s) : ∃ taskWitness, (↑x ∈ s.ordConnectedComponent taskWitness) ∧ (s.ordConnectedComponent taskWitness = s.ordConnectedComponent ↑x) := by
  exact ⟨_, (_root_.Set.mem_ordConnectedComponent_ordConnectedProj _ _), (_root_.Set.ordConnectedComponent_ordConnectedProj _ _)⟩

#print axioms join_545e8d6456232a2c
end
end Proof_6d15b62be81df744

namespace Proof_da8243f1ef9d78a8
section
universe u_1
set_option autoImplicit false in
theorem join_545e8d6456232a2c {α : Type u_1} [inst : LinearOrder α] (s : Set α) (x : ↑s) : ∃ taskWitness, (↑x ∈ s.ordConnectedComponent taskWitness) ∧ (s.ordConnectedComponent taskWitness = s.ordConnectedComponent ↑x) := by
  exact ⟨_, (_root_.Set.mem_ordConnectedComponent_ordConnectedProj s x), (_root_.Set.ordConnectedComponent_ordConnectedProj s x)⟩

#print axioms join_545e8d6456232a2c
end
end Proof_da8243f1ef9d78a8

namespace Proof_1e058eeaee62877a
section
universe u_2 u_3
set_option autoImplicit false in
theorem join_2a38e46e666695fd {β : Type u_2} {X : β → Type u_3} [inst : Fintype β] [inst_1 : (b : β) → PseudoMetricSpace (X b)] (f g : (b : β) → X b) (b : β) : ∃ taskWitness, (dist taskWitness (g b) ≤ dist f g) ∧ (nndist taskWitness (g b) ≤ nndist f g) := by
  exact ⟨_, (_root_.dist_le_pi_dist _ _ _), (_root_.nndist_le_pi_nndist _ _ _)⟩

#print axioms join_2a38e46e666695fd
end
end Proof_1e058eeaee62877a

namespace Proof_a7ba6f5b0878781c
section
universe u_2 u_3
set_option autoImplicit false in
theorem join_2a38e46e666695fd {β : Type u_2} {X : β → Type u_3} [inst : Fintype β] [inst_1 : (b : β) → PseudoMetricSpace (X b)] (f g : (b : β) → X b) (b : β) : ∃ taskWitness, (dist taskWitness (g b) ≤ dist f g) ∧ (nndist taskWitness (g b) ≤ nndist f g) := by
  exact ⟨_, (_root_.dist_le_pi_dist f g b), (_root_.nndist_le_pi_nndist f g b)⟩

#print axioms join_2a38e46e666695fd
end
end Proof_a7ba6f5b0878781c

namespace Proof_661409b47a5c8f25
section
universe u_2 u_3
set_option autoImplicit false in
theorem join_2a38e46e666695fd {β : Type u_2} {X : β → Type u_3} [inst : Fintype β] [inst_1 : (b : β) → PseudoMetricSpace (X b)] (f g : (b : β) → X b) (b : β) : ∃ taskWitness, (dist taskWitness (g b) ≤ dist f g) ∧ (nndist taskWitness (g b) ≤ nndist f g) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.dist_le_pi_dist, _root_.nndist_le_pi_nndist]

#print axioms join_2a38e46e666695fd
end
end Proof_661409b47a5c8f25

namespace Proof_1d7f78010d03e547
section
universe u_3 u_4
set_option autoImplicit false in
theorem join_0930f7a9bfd802ec {R : Type u_3} {Γ₀ : Type u_4} [inst : Ring R] [inst_1 : LinearOrderedAddCommMonoidWithTop Γ₀] (v : AddValuation R Γ₀) (x y : R) : ∃ taskWitness, (min taskWitness (v y) ≤ v (x + y)) ∧ (min taskWitness (v y) ≤ v (x - y)) := by
  exact ⟨_, (_root_.AddValuation.map_add v x y), (_root_.AddValuation.map_sub v x y)⟩

#print axioms join_0930f7a9bfd802ec
end
end Proof_1d7f78010d03e547

namespace Proof_6d723dc1b356bbeb
section
universe u_3 u_4
set_option autoImplicit false in
theorem join_0930f7a9bfd802ec {R : Type u_3} {Γ₀ : Type u_4} [inst : Ring R] [inst_1 : LinearOrderedAddCommMonoidWithTop Γ₀] (v : AddValuation R Γ₀) (x y : R) : ∃ taskWitness, (min taskWitness (v y) ≤ v (x + y)) ∧ (min taskWitness (v y) ≤ v (x - y)) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.AddValuation.map_add, _root_.AddValuation.map_sub]

#print axioms join_0930f7a9bfd802ec
end
end Proof_6d723dc1b356bbeb

namespace Proof_f7c5a974db8a2724
section
universe u_3 u_4
set_option autoImplicit false in
theorem join_0930f7a9bfd802ec {R : Type u_3} {Γ₀ : Type u_4} [inst : Ring R] [inst_1 : LinearOrderedAddCommMonoidWithTop Γ₀] (v : AddValuation R Γ₀) (x y : R) : ∃ taskWitness, (min taskWitness (v y) ≤ v (x + y)) ∧ (min taskWitness (v y) ≤ v (x - y)) := by
  exact ⟨_, (_root_.AddValuation.map_add _ _ _), (_root_.AddValuation.map_sub _ _ _)⟩

#print axioms join_0930f7a9bfd802ec
end
end Proof_f7c5a974db8a2724

namespace Proof_109e3b1b5fbfa81e
section
set_option autoImplicit false in
theorem join_154ab17d01c571ac (n : ℕ) : ∃ taskWitness, ((Polynomial.hermite (n + 1)).coeff 0 = -taskWitness.coeff 1) ∧ (Polynomial.hermite (n + 1) = Polynomial.X * Polynomial.hermite n - Polynomial.derivative taskWitness) := by
  exact ⟨_, (_root_.Polynomial.coeff_hermite_succ_zero n), (_root_.Polynomial.hermite_succ n)⟩

#print axioms join_154ab17d01c571ac
end
end Proof_109e3b1b5fbfa81e

namespace Proof_b2ac34041d39583b
section
set_option autoImplicit false in
theorem join_154ab17d01c571ac (n : ℕ) : ∃ taskWitness, ((Polynomial.hermite (n + 1)).coeff 0 = -taskWitness.coeff 1) ∧ (Polynomial.hermite (n + 1) = Polynomial.X * Polynomial.hermite n - Polynomial.derivative taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Polynomial.coeff_hermite_succ_zero, _root_.Polynomial.hermite_succ]

#print axioms join_154ab17d01c571ac
end
end Proof_b2ac34041d39583b

namespace Proof_a9f63ae3c6372c03
section
set_option autoImplicit false in
theorem join_154ab17d01c571ac (n : ℕ) : ∃ taskWitness, ((Polynomial.hermite (n + 1)).coeff 0 = -taskWitness.coeff 1) ∧ (Polynomial.hermite (n + 1) = Polynomial.X * Polynomial.hermite n - Polynomial.derivative taskWitness) := by
  exact ⟨_, (_root_.Polynomial.coeff_hermite_succ_zero _), (_root_.Polynomial.hermite_succ _)⟩

#print axioms join_154ab17d01c571ac
end
end Proof_a9f63ae3c6372c03

namespace Proof_1b88c2e90113d0f8
section
universe u_1
set_option autoImplicit false in
theorem join_0eb69be360bb91ae {α : Type u_1} [inst : LinearOrder α] [inst_1 : PredOrder α] [NoMinOrder α] (a b : α) : ∃ taskWitness, (Set.Ioo taskWitness b = Set.Ico a b) ∧ (Set.Ioc taskWitness (Order.pred b) = Set.Ico a b) := by
  exact ⟨_, (_root_.Set.Ioo_pred_left_eq_Ioc a b), (_root_.Set.Ioc_pred_pred_eq_Ico a b)⟩

#print axioms join_0eb69be360bb91ae
end
end Proof_1b88c2e90113d0f8

namespace Proof_27fbf2c119d546b3
section
universe u_1
set_option autoImplicit false in
theorem join_0eb69be360bb91ae {α : Type u_1} [inst : LinearOrder α] [inst_1 : PredOrder α] [NoMinOrder α] (a b : α) : ∃ taskWitness, (Set.Ioo taskWitness b = Set.Ico a b) ∧ (Set.Ioc taskWitness (Order.pred b) = Set.Ico a b) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Set.Ioo_pred_left_eq_Ioc, _root_.Set.Ioc_pred_pred_eq_Ico]

#print axioms join_0eb69be360bb91ae
end
end Proof_27fbf2c119d546b3

namespace Proof_d6116a86165b666b
section
universe u_1
set_option autoImplicit false in
theorem join_0eb69be360bb91ae {α : Type u_1} [inst : LinearOrder α] [inst_1 : PredOrder α] [NoMinOrder α] (a b : α) : ∃ taskWitness, (Set.Ioo taskWitness b = Set.Ico a b) ∧ (Set.Ioc taskWitness (Order.pred b) = Set.Ico a b) := by
  exact ⟨_, (_root_.Set.Ioo_pred_left_eq_Ioc _ _), (_root_.Set.Ioc_pred_pred_eq_Ico _ _)⟩

#print axioms join_0eb69be360bb91ae
end
end Proof_d6116a86165b666b

namespace Proof_888042bb317bce6e
section
universe u_2 u_3 v
set_option autoImplicit false in
theorem join_33b4a2fe0ef7183a {m : Type u_2} {n : Type u_3} {α : Type v} [inst : Mul α] [inst_1 : StarMul α] (w : m → α) (v : n → α) : ∃ taskWitness, ((Matrix.vecMulVec w v).conjTranspose = Matrix.vecMulVec taskWitness (star w)) ∧ ((Matrix.vecMulVec w v).map star = (Matrix.vecMulVec taskWitness (star w)).transpose) := by
  exact ⟨_, (_root_.Matrix.conjTranspose_vecMulVec w v), (_root_.Matrix.map_vecMulVec_star w v)⟩

#print axioms join_33b4a2fe0ef7183a
end
end Proof_888042bb317bce6e

namespace Proof_e5d1463b8c3423f5
section
universe u_2 u_3 v
set_option autoImplicit false in
theorem join_33b4a2fe0ef7183a {m : Type u_2} {n : Type u_3} {α : Type v} [inst : Mul α] [inst_1 : StarMul α] (w : m → α) (v : n → α) : ∃ taskWitness, ((Matrix.vecMulVec w v).conjTranspose = Matrix.vecMulVec taskWitness (star w)) ∧ ((Matrix.vecMulVec w v).map star = (Matrix.vecMulVec taskWitness (star w)).transpose) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Matrix.conjTranspose_vecMulVec, _root_.Matrix.map_vecMulVec_star]

#print axioms join_33b4a2fe0ef7183a
end
end Proof_e5d1463b8c3423f5

namespace Proof_08dd6224023c75ae
section
universe u_2 u_3 v
set_option autoImplicit false in
theorem join_33b4a2fe0ef7183a {m : Type u_2} {n : Type u_3} {α : Type v} [inst : Mul α] [inst_1 : StarMul α] (w : m → α) (v : n → α) : ∃ taskWitness, ((Matrix.vecMulVec w v).conjTranspose = Matrix.vecMulVec taskWitness (star w)) ∧ ((Matrix.vecMulVec w v).map star = (Matrix.vecMulVec taskWitness (star w)).transpose) := by
  exact ⟨_, (_root_.Matrix.conjTranspose_vecMulVec _ _), (_root_.Matrix.map_vecMulVec_star _ _)⟩

#print axioms join_33b4a2fe0ef7183a
end
end Proof_08dd6224023c75ae

namespace Proof_37836a7578b16384
section
set_option autoImplicit false in
theorem join_3b8903560689c5b3 {X Y : TopCat} (f : X ⟶ Y) : ∃ taskWitness, (CategoryTheory.CompatiblePreserving (Opens.grothendieckTopology ↑X) taskWitness) ∧ (CategoryTheory.CoverPreserving (Opens.grothendieckTopology ↑Y) (Opens.grothendieckTopology ↑X) taskWitness) := by
  exact ⟨_, (_root_.compatiblePreserving_opens_map f), (_root_.coverPreserving_opens_map f)⟩

#print axioms join_3b8903560689c5b3
end
end Proof_37836a7578b16384

namespace Proof_56c16d64fd52dfbf
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_01d21ba32c240140 {X : Type u_1} {Y : Type u_2} [inst : TopologicalSpace X] [inst_1 : TopologicalSpace Y] (h : X ≃ₜ Y) (x : X) : ∃ taskWitness, (Filter.map (⇑h) (nhds x) = nhds taskWitness) ∧ (Filter.map (⇑h.symm) (nhds taskWitness) = nhds x) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Homeomorph.map_nhds_eq, _root_.Homeomorph.symm_map_nhds_eq]

#print axioms join_01d21ba32c240140
end
end Proof_56c16d64fd52dfbf

namespace Proof_929dbd14e154e021
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_01d21ba32c240140 {X : Type u_1} {Y : Type u_2} [inst : TopologicalSpace X] [inst_1 : TopologicalSpace Y] (h : X ≃ₜ Y) (x : X) : ∃ taskWitness, (Filter.map (⇑h) (nhds x) = nhds taskWitness) ∧ (Filter.map (⇑h.symm) (nhds taskWitness) = nhds x) := by
  exact ⟨_, (_root_.Homeomorph.map_nhds_eq _ _), (_root_.Homeomorph.symm_map_nhds_eq _ _)⟩

#print axioms join_01d21ba32c240140
end
end Proof_929dbd14e154e021

namespace Proof_7c133580303201ec
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_01d21ba32c240140 {X : Type u_1} {Y : Type u_2} [inst : TopologicalSpace X] [inst_1 : TopologicalSpace Y] (h : X ≃ₜ Y) (x : X) : ∃ taskWitness, (Filter.map (⇑h) (nhds x) = nhds taskWitness) ∧ (Filter.map (⇑h.symm) (nhds taskWitness) = nhds x) := by
  exact ⟨_, (_root_.Homeomorph.map_nhds_eq h x), (_root_.Homeomorph.symm_map_nhds_eq h x)⟩

#print axioms join_01d21ba32c240140
end
end Proof_7c133580303201ec

namespace Proof_9d7932afc9c4a920
section
universe u_1
set_option autoImplicit false in
theorem join_243cbfa937f2c95a {X : Type u_1} [inst : TopologicalSpace X] (K : CompactExhaustion X) (n : ℕ) : ∃ taskWitness, (K n ⊆ K taskWitness) ∧ (K n ⊆ interior (K taskWitness)) := by
  exact ⟨_, (_root_.CompactExhaustion.subset_succ K n), (_root_.CompactExhaustion.subset_interior_succ K n)⟩

#print axioms join_243cbfa937f2c95a
end
end Proof_9d7932afc9c4a920

namespace Proof_e9ff3e0d9d2ef83f
section
universe u_1
set_option autoImplicit false in
theorem join_243cbfa937f2c95a {X : Type u_1} [inst : TopologicalSpace X] (K : CompactExhaustion X) (n : ℕ) : ∃ taskWitness, (K n ⊆ K taskWitness) ∧ (K n ⊆ interior (K taskWitness)) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.CompactExhaustion.subset_succ, _root_.CompactExhaustion.subset_interior_succ]

#print axioms join_243cbfa937f2c95a
end
end Proof_e9ff3e0d9d2ef83f

namespace Proof_73cec370172bedb1
section
universe u_1
set_option autoImplicit false in
theorem join_243cbfa937f2c95a {X : Type u_1} [inst : TopologicalSpace X] (K : CompactExhaustion X) (n : ℕ) : ∃ taskWitness, (K n ⊆ K taskWitness) ∧ (K n ⊆ interior (K taskWitness)) := by
  exact ⟨_, (_root_.CompactExhaustion.subset_succ _ _), (_root_.CompactExhaustion.subset_interior_succ _ _)⟩

#print axioms join_243cbfa937f2c95a
end
end Proof_73cec370172bedb1

namespace Proof_0e1bbff345482775
section
universe u_1
set_option autoImplicit false in
theorem join_60e89ce4a9479cb5 {E : Type u_1} [inst : NormedAddCommGroup E] [NormedSpace ℝ E] [Nontrivial E] (x : E) (r : ℝ) : ∃ taskWitness, (frontier taskWitness = Metric.sphere x r) ∧ (interior taskWitness = Metric.ball x r) := by
  exact ⟨_, (_root_.frontier_closedBall' x r), (_root_.interior_closedBall' x r)⟩

#print axioms join_60e89ce4a9479cb5
end
end Proof_0e1bbff345482775

namespace Proof_95525bee34cc17ba
section
universe u_1
set_option autoImplicit false in
theorem join_60e89ce4a9479cb5 {E : Type u_1} [inst : NormedAddCommGroup E] [NormedSpace ℝ E] [Nontrivial E] (x : E) (r : ℝ) : ∃ taskWitness, (frontier taskWitness = Metric.sphere x r) ∧ (interior taskWitness = Metric.ball x r) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.frontier_closedBall', _root_.interior_closedBall']

#print axioms join_60e89ce4a9479cb5
end
end Proof_95525bee34cc17ba

namespace Proof_b8f11aa42a355474
section
universe u_1
set_option autoImplicit false in
theorem join_60e89ce4a9479cb5 {E : Type u_1} [inst : NormedAddCommGroup E] [NormedSpace ℝ E] [Nontrivial E] (x : E) (r : ℝ) : ∃ taskWitness, (frontier taskWitness = Metric.sphere x r) ∧ (interior taskWitness = Metric.ball x r) := by
  exact ⟨_, (_root_.frontier_closedBall' _ _), (_root_.interior_closedBall' _ _)⟩

#print axioms join_60e89ce4a9479cb5
end
end Proof_b8f11aa42a355474

namespace Proof_9e3750371863bc32
section
universe u_2 u_3
set_option autoImplicit false in
theorem join_13e423e341bfc48e {n : Type u_2} {R : Type u_3} [inst : Ring R] [inst_1 : PartialOrder R] [inst_2 : StarRing R] [Finite n] [StarOrderedRing R] (a : n → R) : ∃ taskWitness, ((Matrix.vecMulVec a taskWitness).PosSemidef) ∧ ((Matrix.vecMulVec taskWitness a).PosSemidef) := by
  exact ⟨_, (_root_.Matrix.posSemidef_vecMulVec_self_star a), (_root_.Matrix.posSemidef_vecMulVec_star_self a)⟩

#print axioms join_13e423e341bfc48e
end
end Proof_9e3750371863bc32

namespace Proof_42a957207faede63
section
universe u_2 u_3
set_option autoImplicit false in
theorem join_13e423e341bfc48e {n : Type u_2} {R : Type u_3} [inst : Ring R] [inst_1 : PartialOrder R] [inst_2 : StarRing R] [Finite n] [StarOrderedRing R] (a : n → R) : ∃ taskWitness, ((Matrix.vecMulVec a taskWitness).PosSemidef) ∧ ((Matrix.vecMulVec taskWitness a).PosSemidef) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Matrix.posSemidef_vecMulVec_self_star, _root_.Matrix.posSemidef_vecMulVec_star_self]

#print axioms join_13e423e341bfc48e
end
end Proof_42a957207faede63

namespace Proof_a803e06b6d0a5e91
section
universe u_2 u_3
set_option autoImplicit false in
theorem join_13e423e341bfc48e {n : Type u_2} {R : Type u_3} [inst : Ring R] [inst_1 : PartialOrder R] [inst_2 : StarRing R] [Finite n] [StarOrderedRing R] (a : n → R) : ∃ taskWitness, ((Matrix.vecMulVec a taskWitness).PosSemidef) ∧ ((Matrix.vecMulVec taskWitness a).PosSemidef) := by
  exact ⟨_, (_root_.Matrix.posSemidef_vecMulVec_self_star _), (_root_.Matrix.posSemidef_vecMulVec_star_self _)⟩

#print axioms join_13e423e341bfc48e
end
end Proof_a803e06b6d0a5e91

namespace Proof_c9e869fd5d9d2a84
section
universe v
set_option autoImplicit false in
theorem join_0514f6336d03aca5 {G : Type v} [inst : Group G] [inst_1 : PseudoMetricSpace G] [IsIsometricSMul G G] [IsIsometricSMul Gᵐᵒᵖ G] (a b c : G) : ∃ taskWitness, (nndist (a / b) taskWitness = nndist b c) ∧ (dist (a / b) taskWitness = dist b c) := by
  exact ⟨_, (_root_.nndist_div_left a b c), (_root_.dist_div_left a b c)⟩

#print axioms join_0514f6336d03aca5
end
end Proof_c9e869fd5d9d2a84

namespace Proof_775b6b7cff2acb57
section
universe v
set_option autoImplicit false in
theorem join_0514f6336d03aca5 {G : Type v} [inst : Group G] [inst_1 : PseudoMetricSpace G] [IsIsometricSMul G G] [IsIsometricSMul Gᵐᵒᵖ G] (a b c : G) : ∃ taskWitness, (nndist (a / b) taskWitness = nndist b c) ∧ (dist (a / b) taskWitness = dist b c) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.nndist_div_left, _root_.dist_div_left]

#print axioms join_0514f6336d03aca5
end
end Proof_775b6b7cff2acb57

namespace Proof_694684873071bdcf
section
universe v
set_option autoImplicit false in
theorem join_0514f6336d03aca5 {G : Type v} [inst : Group G] [inst_1 : PseudoMetricSpace G] [IsIsometricSMul G G] [IsIsometricSMul Gᵐᵒᵖ G] (a b c : G) : ∃ taskWitness, (nndist (a / b) taskWitness = nndist b c) ∧ (dist (a / b) taskWitness = dist b c) := by
  exact ⟨_, (_root_.nndist_div_left _ _ _), (_root_.dist_div_left _ _ _)⟩

#print axioms join_0514f6336d03aca5
end
end Proof_694684873071bdcf

namespace Proof_770f339d570598ad
section
universe u_1 u_5
set_option autoImplicit false in
theorem join_8d6b42893109801b {R : Type u_1} {A : Type u_5} [inst : CommRing R] [inst_1 : Ring A] [inst_2 : Algebra R A] (x : A) (s : A ≃ₐ[R] A) : ∃ taskWitness, (IsConjRoot R taskWitness x) ∧ (IsConjRoot R x taskWitness) := by
  exact ⟨_, (_root_.isConjRoot_of_algEquiv' x s), (_root_.isConjRoot_of_algEquiv x s)⟩

#print axioms join_8d6b42893109801b
end
end Proof_770f339d570598ad

namespace Proof_462157ca18abe7f0
section
universe u_1 u_5
set_option autoImplicit false in
theorem join_8d6b42893109801b {R : Type u_1} {A : Type u_5} [inst : CommRing R] [inst_1 : Ring A] [inst_2 : Algebra R A] (x : A) (s : A ≃ₐ[R] A) : ∃ taskWitness, (IsConjRoot R taskWitness x) ∧ (IsConjRoot R x taskWitness) := by
  exact ⟨_, (_root_.IsConjRoot.refl), (_root_.IsConjRoot.refl)⟩

#print axioms join_8d6b42893109801b
end
end Proof_462157ca18abe7f0

namespace Proof_5ff89e251a4626f7
section
universe u_1 u_5
set_option autoImplicit false in
theorem join_8d6b42893109801b {R : Type u_1} {A : Type u_5} [inst : CommRing R] [inst_1 : Ring A] [inst_2 : Algebra R A] (x : A) (s : A ≃ₐ[R] A) : ∃ taskWitness, (IsConjRoot R taskWitness x) ∧ (IsConjRoot R x taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.isConjRoot_of_algEquiv', _root_.isConjRoot_of_algEquiv]

#print axioms join_8d6b42893109801b
end
end Proof_5ff89e251a4626f7

namespace Proof_c0e1e37381549ad2
section
set_option autoImplicit false in
theorem join_268463a0eda8be26 (a b : ℝ) : ∃ taskWitness, (Metric.ediam (Set.Ioc a b) = ENNReal.ofReal taskWitness) ∧ (Metric.ediam (Set.Ioo a b) = ENNReal.ofReal taskWitness) := by
  exact ⟨_, (_root_.Real.ediam_Ioc a b), (_root_.Real.ediam_Ioo a b)⟩

#print axioms join_268463a0eda8be26
end
end Proof_c0e1e37381549ad2

namespace Proof_d52053155ce20dcc
section
set_option autoImplicit false in
theorem join_268463a0eda8be26 (a b : ℝ) : ∃ taskWitness, (Metric.ediam (Set.Ioc a b) = ENNReal.ofReal taskWitness) ∧ (Metric.ediam (Set.Ioo a b) = ENNReal.ofReal taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Real.ediam_Ioc, _root_.Real.ediam_Ioo]

#print axioms join_268463a0eda8be26
end
end Proof_d52053155ce20dcc

namespace Proof_13310a4a61bdd331
section
set_option autoImplicit false in
theorem join_268463a0eda8be26 (a b : ℝ) : ∃ taskWitness, (Metric.ediam (Set.Ioc a b) = ENNReal.ofReal taskWitness) ∧ (Metric.ediam (Set.Ioo a b) = ENNReal.ofReal taskWitness) := by
  exact ⟨_, (_root_.Real.ediam_Ioc _ _), (_root_.Real.ediam_Ioo _ _)⟩

#print axioms join_268463a0eda8be26
end
end Proof_13310a4a61bdd331

namespace Proof_1df1ad70c3aac0fc
section
universe u
set_option autoImplicit false in
theorem join_80da10e736caec84 {α : Type u} (s t u : Set α) : ∃ taskWitness, (symmDiff s t ∩ u = symmDiff taskWitness (t ∩ u)) ∧ (s ∩ symmDiff t u = symmDiff (s ∩ t) taskWitness) := by
  exact ⟨_, (_root_.Set.inter_symmDiff_distrib_right s t u), (_root_.Set.inter_symmDiff_distrib_left s t u)⟩

#print axioms join_80da10e736caec84
end
end Proof_1df1ad70c3aac0fc

namespace Proof_da79465e55841b19
section
universe u
set_option autoImplicit false in
theorem join_80da10e736caec84 {α : Type u} (s t u : Set α) : ∃ taskWitness, (symmDiff s t ∩ u = symmDiff taskWitness (t ∩ u)) ∧ (s ∩ symmDiff t u = symmDiff (s ∩ t) taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Set.inter_symmDiff_distrib_right, _root_.Set.inter_symmDiff_distrib_left]

#print axioms join_80da10e736caec84
end
end Proof_da79465e55841b19

namespace Proof_f9dadfe9e409cce8
section
universe u
set_option autoImplicit false in
theorem join_80da10e736caec84 {α : Type u} (s t u : Set α) : ∃ taskWitness, (symmDiff s t ∩ u = symmDiff taskWitness (t ∩ u)) ∧ (s ∩ symmDiff t u = symmDiff (s ∩ t) taskWitness) := by
  exact ⟨_, (_root_.Set.inter_symmDiff_distrib_right _ _ _), (_root_.Set.inter_symmDiff_distrib_left _ _ _)⟩

#print axioms join_80da10e736caec84
end
end Proof_f9dadfe9e409cce8

namespace Proof_3e682779e785bc03
section
universe u_2
set_option autoImplicit false in
theorem join_6c2cc2d15f299ce4 {α : Type u_2} [inst : TopologicalSpace α] {U V : TopologicalSpace.Opens α} : ∃ taskWitness, (U ⇨ V = TopologicalSpace.Opens.interior taskWitness) ∧ (↑(U ⇨ V) = interior taskWitness) := by
  exact ⟨_, (_root_.TopologicalSpace.Opens.himp_def), (_root_.TopologicalSpace.Opens.coe_himp)⟩

#print axioms join_6c2cc2d15f299ce4
end
end Proof_3e682779e785bc03

namespace Proof_96ca3bdfd9462c20
section
universe u_2
set_option autoImplicit false in
theorem join_6c2cc2d15f299ce4 {α : Type u_2} [inst : TopologicalSpace α] {U V : TopologicalSpace.Opens α} : ∃ taskWitness, (U ⇨ V = TopologicalSpace.Opens.interior taskWitness) ∧ (↑(U ⇨ V) = interior taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.TopologicalSpace.Opens.himp_def, _root_.TopologicalSpace.Opens.coe_himp]

#print axioms join_6c2cc2d15f299ce4
end
end Proof_96ca3bdfd9462c20

namespace Proof_d9ea2e309c537ef5
section
universe u_2
set_option autoImplicit false in
theorem join_393c9dc5fce9b042 {α : Type u_2} [inst : PseudoMetricSpace α] {x : α} {ε : ℝ} : ∃ taskWitness, (IsClosed taskWitness) ∧ (closure taskWitness = Metric.sphere x ε) := by
  exact ⟨_, (_root_.Metric.isClosed_sphere), (_root_.Metric.closure_sphere)⟩

#print axioms join_393c9dc5fce9b042
end
end Proof_d9ea2e309c537ef5

namespace Proof_0aa8a1d46f237777
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_85483f47fb4c495d {R : Type u_1} {A : Type u_2} [inst : CommSemiring R] [inst_1 : CommSemiring A] [inst_2 : HopfAlgebra R A] : ∃ taskWitness, (WithConv.toConv taskWitness * WithConv.toConv (AlgHom.id R A) = 1) ∧ ((Bialgebra.counitAlgHom R A).comp taskWitness = Bialgebra.counitAlgHom R A) := by
  exact ⟨_, (_root_.AlgHom.antipode_id_cancel), (_root_.AlgHom.counitAlgHom_comp_antipodeAlgHom)⟩

#print axioms join_85483f47fb4c495d
end
end Proof_0aa8a1d46f237777

namespace Proof_50fcbcd356492f38
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_85483f47fb4c495d {R : Type u_1} {A : Type u_2} [inst : CommSemiring R] [inst_1 : CommSemiring A] [inst_2 : HopfAlgebra R A] : ∃ taskWitness, (WithConv.toConv taskWitness * WithConv.toConv (AlgHom.id R A) = 1) ∧ ((Bialgebra.counitAlgHom R A).comp taskWitness = Bialgebra.counitAlgHom R A) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.AlgHom.antipode_id_cancel, _root_.AlgHom.counitAlgHom_comp_antipodeAlgHom]

#print axioms join_85483f47fb4c495d
end
end Proof_50fcbcd356492f38

namespace Proof_8d2d586706377e33
section
universe u_2
set_option autoImplicit false in
theorem join_2724863a00dfb1af {X : Type u_2} [inst : TopologicalSpace X] (S : DiscreteQuotient X) (x : X) : ∃ taskWitness, (IsClopen (Set.ofPred taskWitness)) ∧ (S.proj ⁻¹' {S.proj x} = Set.ofPred taskWitness) := by
  exact ⟨_, (_root_.DiscreteQuotient.isClopen_setOf_rel _ _), (_root_.DiscreteQuotient.fiber_eq _ _)⟩

#print axioms join_2724863a00dfb1af
end
end Proof_8d2d586706377e33

namespace Proof_cb05681b5e79e97a
section
universe u_2
set_option autoImplicit false in
theorem join_2724863a00dfb1af {X : Type u_2} [inst : TopologicalSpace X] (S : DiscreteQuotient X) (x : X) : ∃ taskWitness, (IsClopen (Set.ofPred taskWitness)) ∧ (S.proj ⁻¹' {S.proj x} = Set.ofPred taskWitness) := by
  exact ⟨_, (_root_.DiscreteQuotient.isClopen_setOf_rel S x), (_root_.DiscreteQuotient.fiber_eq S x)⟩

#print axioms join_2724863a00dfb1af
end
end Proof_cb05681b5e79e97a

namespace Proof_a2573e0efcc3176d
section
universe u_2
set_option autoImplicit false in
theorem join_2724863a00dfb1af {X : Type u_2} [inst : TopologicalSpace X] (S : DiscreteQuotient X) (x : X) : ∃ taskWitness, (IsClopen (Set.ofPred taskWitness)) ∧ (S.proj ⁻¹' {S.proj x} = Set.ofPred taskWitness) := by
  exact ⟨_, (_root_.DiscreteQuotient.isClopen_setOfPred_rel S x), (_root_.DiscreteQuotient.fiber_eq S x)⟩

#print axioms join_2724863a00dfb1af
end
end Proof_a2573e0efcc3176d

namespace Proof_320cc42e8fadc43b
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_e8c35374f57f775d {V : Type u_1} {P : Type u_2} [inst : NormedAddCommGroup V] [inst_1 : InnerProductSpace ℝ V] [inst_2 : MetricSpace P] [inst_3 : NormedAddTorsor V P] {n : ℕ} (s : Affine.Simplex ℝ P (n + 2)) {i₁ i₂ : Fin (n + 3)} : ∃ taskWitness, (inner ℝ (s.mongePoint -ᵥ Finset.centroid ℝ {i₁, i₂}ᶜ s.points) taskWitness = 0) ∧ ((s.mongePlane i₁ i₂).direction = (ℝ ∙ taskWitness)ᗮ ⊓ vectorSpan ℝ (Set.range s.points)) := by
  exact ⟨_, (_root_.Affine.Simplex.inner_mongePoint_vsub_face_centroid_vsub s), (_root_.Affine.Simplex.direction_mongePlane s)⟩

#print axioms join_e8c35374f57f775d
end
end Proof_320cc42e8fadc43b

namespace Proof_d440ba6d23f4a28f
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_e8c35374f57f775d {V : Type u_1} {P : Type u_2} [inst : NormedAddCommGroup V] [inst_1 : InnerProductSpace ℝ V] [inst_2 : MetricSpace P] [inst_3 : NormedAddTorsor V P] {n : ℕ} (s : Affine.Simplex ℝ P (n + 2)) {i₁ i₂ : Fin (n + 3)} : ∃ taskWitness, (inner ℝ (s.mongePoint -ᵥ Finset.centroid ℝ {i₁, i₂}ᶜ s.points) taskWitness = 0) ∧ ((s.mongePlane i₁ i₂).direction = (ℝ ∙ taskWitness)ᗮ ⊓ vectorSpan ℝ (Set.range s.points)) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Affine.Simplex.inner_mongePoint_vsub_face_centroid_vsub, _root_.Affine.Simplex.direction_mongePlane]

#print axioms join_e8c35374f57f775d
end
end Proof_d440ba6d23f4a28f

namespace Proof_0cd06225d0769f4f
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_e8c35374f57f775d {V : Type u_1} {P : Type u_2} [inst : NormedAddCommGroup V] [inst_1 : InnerProductSpace ℝ V] [inst_2 : MetricSpace P] [inst_3 : NormedAddTorsor V P] {n : ℕ} (s : Affine.Simplex ℝ P (n + 2)) {i₁ i₂ : Fin (n + 3)} : ∃ taskWitness, (inner ℝ (s.mongePoint -ᵥ Finset.centroid ℝ {i₁, i₂}ᶜ s.points) taskWitness = 0) ∧ ((s.mongePlane i₁ i₂).direction = (ℝ ∙ taskWitness)ᗮ ⊓ vectorSpan ℝ (Set.range s.points)) := by
  exact ⟨_, (_root_.Affine.Simplex.inner_mongePoint_vsub_face_centroid_vsub _), (_root_.Affine.Simplex.direction_mongePlane _)⟩

#print axioms join_e8c35374f57f775d
end
end Proof_0cd06225d0769f4f

namespace Proof_0d22435cdaf070c7
section
universe u_2
set_option autoImplicit false in
theorem join_03364d45b65e0443 {k : Type u_2} [inst : Field k] (φ : PowerSeries k) : ∃ taskWitness, (φ⁻¹ = PowerSeries.inv.aux taskWitness⁻¹ φ) ∧ (PowerSeries.constantCoeff φ⁻¹ = taskWitness⁻¹) := by
  exact ⟨_, (_root_.PowerSeries.inv_eq_inv_aux φ), (_root_.PowerSeries.constantCoeff_inv φ)⟩

#print axioms join_03364d45b65e0443
end
end Proof_0d22435cdaf070c7

namespace Proof_bf91be4455be106f
section
universe u_2
set_option autoImplicit false in
theorem join_03364d45b65e0443 {k : Type u_2} [inst : Field k] (φ : PowerSeries k) : ∃ taskWitness, (φ⁻¹ = PowerSeries.inv.aux taskWitness⁻¹ φ) ∧ (PowerSeries.constantCoeff φ⁻¹ = taskWitness⁻¹) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.PowerSeries.inv_eq_inv_aux, _root_.PowerSeries.constantCoeff_inv]

#print axioms join_03364d45b65e0443
end
end Proof_bf91be4455be106f

namespace Proof_7fd8aeab530f182f
section
universe u_2
set_option autoImplicit false in
theorem join_03364d45b65e0443 {k : Type u_2} [inst : Field k] (φ : PowerSeries k) : ∃ taskWitness, (φ⁻¹ = PowerSeries.inv.aux taskWitness⁻¹ φ) ∧ (PowerSeries.constantCoeff φ⁻¹ = taskWitness⁻¹) := by
  exact ⟨_, (_root_.PowerSeries.inv_eq_inv_aux _), (_root_.PowerSeries.constantCoeff_inv _)⟩

#print axioms join_03364d45b65e0443
end
end Proof_7fd8aeab530f182f

namespace Proof_45dea5e2f67c82d4
section
universe u_1
set_option autoImplicit false in
theorem join_158bbab4078cf879 {X : Type u_1} [inst : TopologicalSpace X] {s : Set X} : ∃ taskWitness, (Filter.comap SeparationQuotient.mk (nhdsSet taskWitness) = nhdsSet s) ∧ (SeparationQuotient.mk '' closure s = closure taskWitness) := by
  exact ⟨_, (_root_.SeparationQuotient.comap_mk_nhdsSet_image), (_root_.SeparationQuotient.image_mk_closure)⟩

#print axioms join_158bbab4078cf879
end
end Proof_45dea5e2f67c82d4

namespace Proof_b15fa0e502c2871b
section
universe u_1
set_option autoImplicit false in
theorem join_158bbab4078cf879 {X : Type u_1} [inst : TopologicalSpace X] {s : Set X} : ∃ taskWitness, (Filter.comap SeparationQuotient.mk (nhdsSet taskWitness) = nhdsSet s) ∧ (SeparationQuotient.mk '' closure s = closure taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.SeparationQuotient.comap_mk_nhdsSet_image, _root_.SeparationQuotient.image_mk_closure]

#print axioms join_158bbab4078cf879
end
end Proof_b15fa0e502c2871b

namespace Proof_bb876498aa8084a9
section
universe u_1
set_option autoImplicit false in
theorem join_348fe810dfbbd425 {V : Type u_1} [inst : NormedAddCommGroup V] [inst_1 : InnerProductSpace ℝ V] (x y : V) : ∃ taskWitness, (Real.cos taskWitness * (‖x‖ * ‖y‖) = inner ℝ x y) ∧ (Real.cos taskWitness = inner ℝ x y / (‖x‖ * ‖y‖)) := by
  exact ⟨_, (_root_.InnerProductGeometry.cos_angle_mul_norm_mul_norm _ _), (_root_.InnerProductGeometry.cos_angle _ _)⟩

#print axioms join_348fe810dfbbd425
end
end Proof_bb876498aa8084a9

namespace Proof_791315a6571d1c68
section
universe u_1
set_option autoImplicit false in
theorem join_348fe810dfbbd425 {V : Type u_1} [inst : NormedAddCommGroup V] [inst_1 : InnerProductSpace ℝ V] (x y : V) : ∃ taskWitness, (Real.cos taskWitness * (‖x‖ * ‖y‖) = inner ℝ x y) ∧ (Real.cos taskWitness = inner ℝ x y / (‖x‖ * ‖y‖)) := by
  exact ⟨_, (_root_.InnerProductGeometry.cos_angle_mul_norm_mul_norm x y), (_root_.InnerProductGeometry.cos_angle x y)⟩

#print axioms join_348fe810dfbbd425
end
end Proof_791315a6571d1c68

namespace Proof_91bb8297db627023
section
universe u_1
set_option autoImplicit false in
theorem join_348fe810dfbbd425 {V : Type u_1} [inst : NormedAddCommGroup V] [inst_1 : InnerProductSpace ℝ V] (x y : V) : ∃ taskWitness, (Real.cos taskWitness * (‖x‖ * ‖y‖) = inner ℝ x y) ∧ (Real.cos taskWitness = inner ℝ x y / (‖x‖ * ‖y‖)) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.InnerProductGeometry.cos_angle_mul_norm_mul_norm, _root_.InnerProductGeometry.cos_angle]

#print axioms join_348fe810dfbbd425
end
end Proof_91bb8297db627023

namespace Proof_d14627dd2eda2324
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_46679ec5e0cf3619 {α : Type u_1} {β : Type u_2} (f : α → β) : ∃ taskWitness, (Function.Injective taskWitness) ∧ (Function.LeftInverse (Set.rangeFactorization f) taskWitness) := by
  exact ⟨_, (_root_.Set.rangeSplitting_injective f), (_root_.Set.leftInverse_rangeSplitting f)⟩

#print axioms join_46679ec5e0cf3619
end
end Proof_d14627dd2eda2324

namespace Proof_35c8429f3e3fdd09
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_46679ec5e0cf3619 {α : Type u_1} {β : Type u_2} (f : α → β) : ∃ taskWitness, (Function.Injective taskWitness) ∧ (Function.LeftInverse (Set.rangeFactorization f) taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Set.rangeSplitting_injective, _root_.Set.leftInverse_rangeSplitting]

#print axioms join_46679ec5e0cf3619
end
end Proof_35c8429f3e3fdd09

namespace Proof_dfe43dae0be77836
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_46679ec5e0cf3619 {α : Type u_1} {β : Type u_2} (f : α → β) : ∃ taskWitness, (Function.Injective taskWitness) ∧ (Function.LeftInverse (Set.rangeFactorization f) taskWitness) := by
  exact ⟨_, (_root_.Set.rangeSplitting_injective _), (_root_.Set.leftInverse_rangeSplitting _)⟩

#print axioms join_46679ec5e0cf3619
end
end Proof_dfe43dae0be77836

namespace Proof_0a7ba4a5789bb72e
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_5239f8af5862726c {R : Type u_1} [inst : CommRing R] [inst_1 : LinearOrder R] [inst_2 : IsStrictOrderedRing R] {G : Type u_2} [inst_3 : AddCommGroup G] [inst_4 : _root_.Module R G] {H : Type u_3} [inst_5 : AddCommGroup H] [inst_6 : _root_.Module R H] {C₁ : PointedCone R G} {C₂ : PointedCone R H} : ∃ taskWitness, (PointedCone.map (↑taskWitness) (C₁.maxTensorProduct C₂) = C₂.maxTensorProduct C₁) ∧ (PointedCone.map (↑taskWitness) (C₁.minTensorProduct C₂) = C₂.minTensorProduct C₁) := by
  exact ⟨_, (_root_.PointedCone.maxTensorProduct_comm), (_root_.PointedCone.minTensorProduct_comm)⟩

#print axioms join_5239f8af5862726c
end
end Proof_0a7ba4a5789bb72e

namespace Proof_1a6b694071a7c66e
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_5239f8af5862726c {R : Type u_1} [inst : CommRing R] [inst_1 : LinearOrder R] [inst_2 : IsStrictOrderedRing R] {G : Type u_2} [inst_3 : AddCommGroup G] [inst_4 : _root_.Module R G] {H : Type u_3} [inst_5 : AddCommGroup H] [inst_6 : _root_.Module R H] {C₁ : PointedCone R G} {C₂ : PointedCone R H} : ∃ taskWitness, (PointedCone.map (↑taskWitness) (C₁.maxTensorProduct C₂) = C₂.maxTensorProduct C₁) ∧ (PointedCone.map (↑taskWitness) (C₁.minTensorProduct C₂) = C₂.minTensorProduct C₁) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.PointedCone.maxTensorProduct_comm, _root_.PointedCone.minTensorProduct_comm]

#print axioms join_5239f8af5862726c
end
end Proof_1a6b694071a7c66e

namespace Proof_cb52e5982ac437ee
section
universe u_1
set_option autoImplicit false in
theorem join_0287cb6d6004b23a {α : Type u_1} (p : α → Prop) [inst : DecidablePred p] [inst_1 : DecidableEq α] (a : α) (s : Finset α) : ∃ taskWitness, (Finset.filter p (insert a s) = if p a then insert a taskWitness else Finset.filter p s) ∧ (Finset.filter p (s.erase a) = taskWitness.erase a) := by
  exact ⟨_, (_root_.Finset.filter_insert p a s), (_root_.Finset.filter_erase p a s)⟩

#print axioms join_0287cb6d6004b23a
end
end Proof_cb52e5982ac437ee

namespace Proof_ef55f2d5f454ce2a
section
universe u_1
set_option autoImplicit false in
theorem join_0287cb6d6004b23a {α : Type u_1} (p : α → Prop) [inst : DecidablePred p] [inst_1 : DecidableEq α] (a : α) (s : Finset α) : ∃ taskWitness, (Finset.filter p (insert a s) = if p a then insert a taskWitness else Finset.filter p s) ∧ (Finset.filter p (s.erase a) = taskWitness.erase a) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Finset.filter_insert, _root_.Finset.filter_erase]

#print axioms join_0287cb6d6004b23a
end
end Proof_ef55f2d5f454ce2a

namespace Proof_1ad2aef2fc9cb3cd
section
universe u_1
set_option autoImplicit false in
theorem join_0287cb6d6004b23a {α : Type u_1} (p : α → Prop) [inst : DecidablePred p] [inst_1 : DecidableEq α] (a : α) (s : Finset α) : ∃ taskWitness, (Finset.filter p (insert a s) = if p a then insert a taskWitness else Finset.filter p s) ∧ (Finset.filter p (s.erase a) = taskWitness.erase a) := by
  exact ⟨_, (_root_.Finset.filter_insert _ _ _), (_root_.Finset.filter_erase _ _ _)⟩

#print axioms join_0287cb6d6004b23a
end
end Proof_1ad2aef2fc9cb3cd

namespace Proof_5cf8529f656e061e
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_0e425851597acfab {α : Type u_1} {β : Type u_2} [inst : Preorder α] [inst_1 : Preorder β] (e : α ≃o β) (a b : α) : ∃ taskWitness, (⇑e '' Set.Ioc a b = Set.Ioc taskWitness (e b)) ∧ (⇑e '' Set.Ioo a b = Set.Ioo taskWitness (e b)) := by
  exact ⟨_, (_root_.OrderIso.image_Ioc e a b), (_root_.OrderIso.image_Ioo e a b)⟩

#print axioms join_0e425851597acfab
end
end Proof_5cf8529f656e061e

namespace Proof_6a2236445a58d7b2
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_0e425851597acfab {α : Type u_1} {β : Type u_2} [inst : Preorder α] [inst_1 : Preorder β] (e : α ≃o β) (a b : α) : ∃ taskWitness, (⇑e '' Set.Ioc a b = Set.Ioc taskWitness (e b)) ∧ (⇑e '' Set.Ioo a b = Set.Ioo taskWitness (e b)) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.OrderIso.image_Ioc, _root_.OrderIso.image_Ioo]

#print axioms join_0e425851597acfab
end
end Proof_6a2236445a58d7b2

namespace Proof_915676db8321ef84
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_0e425851597acfab {α : Type u_1} {β : Type u_2} [inst : Preorder α] [inst_1 : Preorder β] (e : α ≃o β) (a b : α) : ∃ taskWitness, (⇑e '' Set.Ioc a b = Set.Ioc taskWitness (e b)) ∧ (⇑e '' Set.Ioo a b = Set.Ioo taskWitness (e b)) := by
  exact ⟨_, (_root_.OrderIso.image_Ioc _ _ _), (_root_.OrderIso.image_Ioo _ _ _)⟩

#print axioms join_0e425851597acfab
end
end Proof_915676db8321ef84

namespace Proof_827579e953a18a6e
section
universe u_1
set_option autoImplicit false in
theorem join_064b6bc40f3101fd {A : Type u_1} [inst : CommRing A] [inst_1 : Algebra ℚ A] : ∃ taskWitness, ((PowerSeries.coeff 1) taskWitness = 1) ∧ (PowerSeries.constantCoeff taskWitness = 0) := by
  exact ⟨_, (_root_.PowerSeries.coeff_one_X), (_root_.PowerSeries.constantCoeff_X)⟩

#print axioms join_064b6bc40f3101fd
end
end Proof_827579e953a18a6e

namespace Proof_189b005ca986baf4
section
universe u_1
set_option autoImplicit false in
theorem join_064b6bc40f3101fd {A : Type u_1} [inst : CommRing A] [inst_1 : Algebra ℚ A] : ∃ taskWitness, ((PowerSeries.coeff 1) taskWitness = 1) ∧ (PowerSeries.constantCoeff taskWitness = 0) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.PowerSeries.coeff_one_X, _root_.PowerSeries.constantCoeff_X]

#print axioms join_064b6bc40f3101fd
end
end Proof_189b005ca986baf4

namespace Proof_3dfd3ad23f7d9f16
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_1e6e6af6953d0850 {ι : Type u_1} {α : Type u_2} [inst : ConditionallyCompleteLattice α] (s : Finset ι) (H : s.Nonempty) (f : ι → α) : ∃ taskWitness, (s.inf' H f = sInf taskWitness) ∧ (s.sup' H f = sSup taskWitness) := by
  exact ⟨_, (_root_.Finset.inf'_eq_csInf_image s H f), (_root_.Finset.sup'_eq_csSup_image s H f)⟩

#print axioms join_1e6e6af6953d0850
end
end Proof_3dfd3ad23f7d9f16

namespace Proof_547ad340204a7334
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_1e6e6af6953d0850 {ι : Type u_1} {α : Type u_2} [inst : ConditionallyCompleteLattice α] (s : Finset ι) (H : s.Nonempty) (f : ι → α) : ∃ taskWitness, (s.inf' H f = sInf taskWitness) ∧ (s.sup' H f = sSup taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Finset.inf'_eq_csInf_image, _root_.Finset.sup'_eq_csSup_image]

#print axioms join_1e6e6af6953d0850
end
end Proof_547ad340204a7334

namespace Proof_f2e1a910501066dd
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_1e6e6af6953d0850 {ι : Type u_1} {α : Type u_2} [inst : ConditionallyCompleteLattice α] (s : Finset ι) (H : s.Nonempty) (f : ι → α) : ∃ taskWitness, (s.inf' H f = sInf taskWitness) ∧ (s.sup' H f = sSup taskWitness) := by
  exact ⟨_, (_root_.Finset.inf'_eq_csInf_image _ _ _), (_root_.Finset.sup'_eq_csSup_image _ _ _)⟩

#print axioms join_1e6e6af6953d0850
end
end Proof_f2e1a910501066dd

namespace Proof_295f8266359267ae
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_50db912ef46679aa {R : Type u_1} {S : Type u_2} {T : Type u_3} [inst : Ring R] [inst_1 : Ring S] [inst_2 : Semiring T] (f : R →+* T) (g : S →+* T) : ∃ taskWitness, (f.comp taskWitness = g.comp (f.pullbackSnd g)) ∧ (Ideal.map (f.pullbackSnd g) (RingHom.ker taskWitness) = RingHom.ker g) := by
  exact ⟨_, (_root_.RingHom.pullback_comm_sq f g), (_root_.RingHom.map_pullbackSnd_ker_pullbackFst_eq f g)⟩

#print axioms join_50db912ef46679aa
end
end Proof_295f8266359267ae

namespace Proof_0f6f879fd6b1aacd
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_50db912ef46679aa {R : Type u_1} {S : Type u_2} {T : Type u_3} [inst : Ring R] [inst_1 : Ring S] [inst_2 : Semiring T] (f : R →+* T) (g : S →+* T) : ∃ taskWitness, (f.comp taskWitness = g.comp (f.pullbackSnd g)) ∧ (Ideal.map (f.pullbackSnd g) (RingHom.ker taskWitness) = RingHom.ker g) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.RingHom.pullback_comm_sq, _root_.RingHom.map_pullbackSnd_ker_pullbackFst_eq]

#print axioms join_50db912ef46679aa
end
end Proof_0f6f879fd6b1aacd

namespace Proof_5ea5428d420559ac
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_50db912ef46679aa {R : Type u_1} {S : Type u_2} {T : Type u_3} [inst : Ring R] [inst_1 : Ring S] [inst_2 : Semiring T] (f : R →+* T) (g : S →+* T) : ∃ taskWitness, (f.comp taskWitness = g.comp (f.pullbackSnd g)) ∧ (Ideal.map (f.pullbackSnd g) (RingHom.ker taskWitness) = RingHom.ker g) := by
  exact ⟨_, (_root_.RingHom.pullback_comm_sq _ _), (_root_.RingHom.map_pullbackSnd_ker_pullbackFst_eq _ _)⟩

#print axioms join_50db912ef46679aa
end
end Proof_5ea5428d420559ac

namespace Proof_0880a5f81bc8aa18
section
universe u_1 u_2 u_3 u_4
set_option autoImplicit false in
theorem join_4bc9927dc1e934e0 {k : Type u_1} {V : Type u_2} {P : Type u_3} [inst : Ring k] [inst_1 : AddCommGroup V] [inst_2 : _root_.Module k V] [S : AddTorsor V P] {ι : Type u_4} (s : Finset ι) [inst_3 : DecidableEq ι] (w : ι → k) (p : ι → P) (i : ι) : ∃ taskWitness, (((insert i s).weightedVSubOfPoint p taskWitness) w = (s.weightedVSubOfPoint p taskWitness) w) ∧ (((s.erase i).weightedVSubOfPoint p taskWitness) w = (s.weightedVSubOfPoint p taskWitness) w) := by
  exact ⟨_, (_root_.Finset.weightedVSubOfPoint_insert s w p i), (_root_.Finset.weightedVSubOfPoint_erase s w p i)⟩

#print axioms join_4bc9927dc1e934e0
end
end Proof_0880a5f81bc8aa18

namespace Proof_55a308e3d09f743d
section
universe u_1 u_2 u_3 u_4
set_option autoImplicit false in
theorem join_4bc9927dc1e934e0 {k : Type u_1} {V : Type u_2} {P : Type u_3} [inst : Ring k] [inst_1 : AddCommGroup V] [inst_2 : _root_.Module k V] [S : AddTorsor V P] {ι : Type u_4} (s : Finset ι) [inst_3 : DecidableEq ι] (w : ι → k) (p : ι → P) (i : ι) : ∃ taskWitness, (((insert i s).weightedVSubOfPoint p taskWitness) w = (s.weightedVSubOfPoint p taskWitness) w) ∧ (((s.erase i).weightedVSubOfPoint p taskWitness) w = (s.weightedVSubOfPoint p taskWitness) w) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Finset.weightedVSubOfPoint_insert, _root_.Finset.weightedVSubOfPoint_erase]

#print axioms join_4bc9927dc1e934e0
end
end Proof_55a308e3d09f743d

namespace Proof_66848f7a754e5248
section
universe u_1 u_2 u_3 u_4
set_option autoImplicit false in
theorem join_4bc9927dc1e934e0 {k : Type u_1} {V : Type u_2} {P : Type u_3} [inst : Ring k] [inst_1 : AddCommGroup V] [inst_2 : _root_.Module k V] [S : AddTorsor V P] {ι : Type u_4} (s : Finset ι) [inst_3 : DecidableEq ι] (w : ι → k) (p : ι → P) (i : ι) : ∃ taskWitness, (((insert i s).weightedVSubOfPoint p taskWitness) w = (s.weightedVSubOfPoint p taskWitness) w) ∧ (((s.erase i).weightedVSubOfPoint p taskWitness) w = (s.weightedVSubOfPoint p taskWitness) w) := by
  exact ⟨_, (_root_.Finset.weightedVSubOfPoint_insert _ _ _ _), (_root_.Finset.weightedVSubOfPoint_erase _ _ _ _)⟩

#print axioms join_4bc9927dc1e934e0
end
end Proof_66848f7a754e5248

namespace Proof_9709ed01a3a3bb00
section
universe u_1 u_3
set_option autoImplicit false in
theorem join_11e1c5580a1a8c78 (R : Type u_1) (n : Type u_3) [inst : CommRing R] [inst_1 : Fintype n] [inst_2 : DecidableEq n] : ∃ taskWitness, ((Matrix.charpoly.univ R n).coeff taskWitness = 1) ∧ (((MvPolynomial.optionEquivLeft R (n × n)).symm (Matrix.charpoly.univ R n)).IsHomogeneous taskWitness) := by
  exact ⟨_, (_root_.Matrix.charpoly.univ_coeff_card R n), (_root_.Matrix.charpoly.optionEquivLeft_symm_univ_isHomogeneous R n)⟩

#print axioms join_11e1c5580a1a8c78
end
end Proof_9709ed01a3a3bb00

namespace Proof_984ab479c8cbb89d
section
universe u_1 u_3
set_option autoImplicit false in
theorem join_11e1c5580a1a8c78 (R : Type u_1) (n : Type u_3) [inst : CommRing R] [inst_1 : Fintype n] [inst_2 : DecidableEq n] : ∃ taskWitness, ((Matrix.charpoly.univ R n).coeff taskWitness = 1) ∧ (((MvPolynomial.optionEquivLeft R (n × n)).symm (Matrix.charpoly.univ R n)).IsHomogeneous taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Matrix.charpoly.univ_coeff_card, _root_.Matrix.charpoly.optionEquivLeft_symm_univ_isHomogeneous]

#print axioms join_11e1c5580a1a8c78
end
end Proof_984ab479c8cbb89d

namespace Proof_76d1c1fe09af48af
section
universe u_1 u_3
set_option autoImplicit false in
theorem join_11e1c5580a1a8c78 (R : Type u_1) (n : Type u_3) [inst : CommRing R] [inst_1 : Fintype n] [inst_2 : DecidableEq n] : ∃ taskWitness, ((Matrix.charpoly.univ R n).coeff taskWitness = 1) ∧ (((MvPolynomial.optionEquivLeft R (n × n)).symm (Matrix.charpoly.univ R n)).IsHomogeneous taskWitness) := by
  exact ⟨_, (_root_.Matrix.charpoly.univ_coeff_card _ _), (_root_.Matrix.charpoly.optionEquivLeft_symm_univ_isHomogeneous _ _)⟩

#print axioms join_11e1c5580a1a8c78
end
end Proof_76d1c1fe09af48af

namespace Proof_0541df167c55c688
section
universe u_1
set_option autoImplicit false in
theorem join_002d5889b2526523 {α : Type u_1} [inst : TopologicalSpace α] [inst_1 : LinearOrder α] (a : α) : ∃ taskWitness, (nhdsWithin a taskWitness ⊔ nhdsWithin a {a} = nhdsWithin a (Set.Ici a)) ∧ (nhdsWithin a taskWitness ⊔ nhdsWithin a (Set.Iio a) = nhdsWithin a {a}ᶜ) := by
  exact ⟨_, (_root_.nhdsGT_sup_nhdsWithin_singleton a), (_root_.nhdsGT_sup_nhdsLT a)⟩

#print axioms join_002d5889b2526523
end
end Proof_0541df167c55c688

namespace Proof_6af7066c32c84559
section
universe u_1
set_option autoImplicit false in
theorem join_002d5889b2526523 {α : Type u_1} [inst : TopologicalSpace α] [inst_1 : LinearOrder α] (a : α) : ∃ taskWitness, (nhdsWithin a taskWitness ⊔ nhdsWithin a {a} = nhdsWithin a (Set.Ici a)) ∧ (nhdsWithin a taskWitness ⊔ nhdsWithin a (Set.Iio a) = nhdsWithin a {a}ᶜ) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.nhdsGT_sup_nhdsWithin_singleton, _root_.nhdsGT_sup_nhdsLT]

#print axioms join_002d5889b2526523
end
end Proof_6af7066c32c84559

namespace Proof_9ab40cdb92a2bdb8
section
universe u_1
set_option autoImplicit false in
theorem join_002d5889b2526523 {α : Type u_1} [inst : TopologicalSpace α] [inst_1 : LinearOrder α] (a : α) : ∃ taskWitness, (nhdsWithin a taskWitness ⊔ nhdsWithin a {a} = nhdsWithin a (Set.Ici a)) ∧ (nhdsWithin a taskWitness ⊔ nhdsWithin a (Set.Iio a) = nhdsWithin a {a}ᶜ) := by
  exact ⟨_, (_root_.nhdsGT_sup_nhdsWithin_singleton _), (_root_.nhdsGT_sup_nhdsLT _)⟩

#print axioms join_002d5889b2526523
end
end Proof_9ab40cdb92a2bdb8

namespace Proof_2ebe96e69add3bb7
section
universe u
set_option autoImplicit false in
theorem join_21c4e13fdf078164 (X Y : Type u) : ∃ taskWitness, ((CategoryTheory.Limits.Types.binaryProductCone X Y).pt = taskWitness) ∧ ((CategoryTheory.Limits.Types.binaryProductFunctor.obj X).obj Y = taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.CategoryTheory.Limits.Types.binaryProductCone_pt, _root_.CategoryTheory.Limits.Types.binaryProductFunctor_obj_obj]

#print axioms join_21c4e13fdf078164
end
end Proof_2ebe96e69add3bb7

namespace Proof_11b1c0ab8523ff00
section
universe u
set_option autoImplicit false in
theorem join_21c4e13fdf078164 (X Y : Type u) : ∃ taskWitness, ((CategoryTheory.Limits.Types.binaryProductCone X Y).pt = taskWitness) ∧ ((CategoryTheory.Limits.Types.binaryProductFunctor.obj X).obj Y = taskWitness) := by
  exact ⟨_, (_root_.CategoryTheory.Limits.Types.binaryProductCone_pt _ _), (_root_.CategoryTheory.Limits.Types.binaryProductFunctor_obj_obj _ _)⟩

#print axioms join_21c4e13fdf078164
end
end Proof_11b1c0ab8523ff00

namespace Proof_71a22fbc80a4e3bd
section
universe u
set_option autoImplicit false in
theorem join_21c4e13fdf078164 (X Y : Type u) : ∃ taskWitness, ((CategoryTheory.Limits.Types.binaryProductCone X Y).pt = taskWitness) ∧ ((CategoryTheory.Limits.Types.binaryProductFunctor.obj X).obj Y = taskWitness) := by
  exact ⟨_, (_root_.CategoryTheory.Limits.Types.binaryProductCone_pt X Y), (_root_.CategoryTheory.Limits.Types.binaryProductFunctor_obj_obj X Y)⟩

#print axioms join_21c4e13fdf078164
end
end Proof_71a22fbc80a4e3bd

namespace Proof_e57f758256eb2c52
section
set_option autoImplicit false in
theorem join_bcc3cfdcff268133 {n : ℕ} : ∃ taskWitness, (Finset.range taskWitness = insert n (Finset.range n)) ∧ ((Finset.range taskWitness).Nonempty) := by
  exact ⟨_, (_root_.Finset.range_add_one), (_root_.Finset.nonempty_range_add_one)⟩

#print axioms join_bcc3cfdcff268133
end
end Proof_e57f758256eb2c52

namespace Proof_2d7545db08b4bcf2
section
set_option autoImplicit false in
theorem join_bcc3cfdcff268133 {n : ℕ} : ∃ taskWitness, (Finset.range taskWitness = insert n (Finset.range n)) ∧ ((Finset.range taskWitness).Nonempty) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Finset.range_add_one, _root_.Finset.nonempty_range_add_one]

#print axioms join_bcc3cfdcff268133
end
end Proof_2d7545db08b4bcf2

namespace Proof_6c19492e43b894db
section
universe u_1
set_option autoImplicit false in
theorem join_a4631f90c84d7c7b {α : Type u_1} (s t : Set α) : ∃ taskWitness, (taskWitness ∩ sᶜ ⊆ t) ∧ (taskWitnessᶜ = sᶜ ∩ tᶜ) := by
  exact ⟨_, (_root_.Set.union_inter_compl_left_subset _ _), (_root_.Set.compl_union _ _)⟩

#print axioms join_a4631f90c84d7c7b
end
end Proof_6c19492e43b894db

namespace Proof_96f74a9b0345be1b
section
universe u_1
set_option autoImplicit false in
theorem join_a4631f90c84d7c7b {α : Type u_1} (s t : Set α) : ∃ taskWitness, (taskWitness ∩ sᶜ ⊆ t) ∧ (taskWitnessᶜ = sᶜ ∩ tᶜ) := by
  exact ⟨_, (_root_.Set.union_inter_compl_left_subset s t), (_root_.Set.compl_union s t)⟩

#print axioms join_a4631f90c84d7c7b
end
end Proof_96f74a9b0345be1b

namespace Proof_92953662c4184695
section
universe u_1
set_option autoImplicit false in
theorem join_a4631f90c84d7c7b {α : Type u_1} (s t : Set α) : ∃ taskWitness, (taskWitness ∩ sᶜ ⊆ t) ∧ (taskWitnessᶜ = sᶜ ∩ tᶜ) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Set.union_inter_compl_left_subset, _root_.Set.compl_union]

#print axioms join_a4631f90c84d7c7b
end
end Proof_92953662c4184695

namespace Proof_6e5da1cf7b563e03
section
universe u_3
set_option autoImplicit false in
theorem join_d07cead506894718 {𝕜 : Type u_3} [inst : Field 𝕜] {r : ℕ} (M : Matrix (Fin r ⊕ Unit) (Fin r ⊕ Unit) 𝕜) (i : Fin r ⊕ Unit) : ∃ taskWitness, (((Matrix.Pivot.listTransvecCol M).prod * M) taskWitness i = M taskWitness i) ∧ ((M * (Matrix.Pivot.listTransvecRow M).prod) i taskWitness = M i taskWitness) := by
  exact ⟨_, (_root_.Matrix.Pivot.listTransvecCol_mul_last_row M i), (_root_.Matrix.Pivot.mul_listTransvecRow_last_col M i)⟩

#print axioms join_d07cead506894718
end
end Proof_6e5da1cf7b563e03

namespace Proof_434f0335e31bd258
section
universe u_3
set_option autoImplicit false in
theorem join_d07cead506894718 {𝕜 : Type u_3} [inst : Field 𝕜] {r : ℕ} (M : Matrix (Fin r ⊕ Unit) (Fin r ⊕ Unit) 𝕜) (i : Fin r ⊕ Unit) : ∃ taskWitness, (((Matrix.Pivot.listTransvecCol M).prod * M) taskWitness i = M taskWitness i) ∧ ((M * (Matrix.Pivot.listTransvecRow M).prod) i taskWitness = M i taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Matrix.Pivot.listTransvecCol_mul_last_row, _root_.Matrix.Pivot.mul_listTransvecRow_last_col]

#print axioms join_d07cead506894718
end
end Proof_434f0335e31bd258

namespace Proof_42902c9d7e4a49f5
section
universe u_3
set_option autoImplicit false in
theorem join_d07cead506894718 {𝕜 : Type u_3} [inst : Field 𝕜] {r : ℕ} (M : Matrix (Fin r ⊕ Unit) (Fin r ⊕ Unit) 𝕜) (i : Fin r ⊕ Unit) : ∃ taskWitness, (((Matrix.Pivot.listTransvecCol M).prod * M) taskWitness i = M taskWitness i) ∧ ((M * (Matrix.Pivot.listTransvecRow M).prod) i taskWitness = M i taskWitness) := by
  exact ⟨_, (_root_.Matrix.Pivot.listTransvecCol_mul_last_row _ _), (_root_.Matrix.Pivot.mul_listTransvecRow_last_col _ _)⟩

#print axioms join_d07cead506894718
end
end Proof_42902c9d7e4a49f5

namespace Proof_8479746331a63ef0
section
universe u_1
set_option autoImplicit false in
theorem join_9dadcb0264b454c7 {α : Type u_1} [inst : LinearOrder α] (a b c : α) : ∃ taskWitness, (min (min a b) c = min a taskWitness) ∧ (min a taskWitness = min b (min a c)) := by
  exact ⟨_, (_root_.inf_assoc a b c), (_root_.inf_left_comm a b c)⟩

#print axioms join_9dadcb0264b454c7
end
end Proof_8479746331a63ef0

namespace Proof_5206c7054cfcb1b6
section
universe u_1
set_option autoImplicit false in
theorem join_9dadcb0264b454c7 {α : Type u_1} [inst : LinearOrder α] (a b c : α) : ∃ taskWitness, (min (min a b) c = min a taskWitness) ∧ (min a taskWitness = min b (min a c)) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.inf_assoc, _root_.inf_left_comm]

#print axioms join_9dadcb0264b454c7
end
end Proof_5206c7054cfcb1b6

namespace Proof_cf88f69edb370a5f
section
universe u_1
set_option autoImplicit false in
theorem join_9dadcb0264b454c7 {α : Type u_1} [inst : LinearOrder α] (a b c : α) : ∃ taskWitness, (min (min a b) c = min a taskWitness) ∧ (min a taskWitness = min b (min a c)) := by
  exact ⟨_, (_root_.inf_assoc _ _ _), (_root_.inf_left_comm _ _ _)⟩

#print axioms join_9dadcb0264b454c7
end
end Proof_cf88f69edb370a5f

namespace Proof_b6586423fde2874c
section
universe u_1 u_2 u_6
set_option autoImplicit false in
theorem join_0086d9cfb9bdaac6 {k : Type u_1} {P₁ : Type u_2} {V₁ : Type u_6} [inst : Ring k] [inst_1 : AddCommGroup V₁] [inst_2 : _root_.Module k V₁] [inst_3 : AddTorsor V₁ P₁] (e : P₁ ≃ᵃ[k] P₁) : ∃ taskWitness, (↑taskWitness⁻¹ = ↑e.symm) ∧ (↑taskWitness = ↑e) := by
  exact ⟨_, (_root_.AffineEquiv.inv_def e), (_root_.AffineEquiv.refl_trans e)⟩

#print axioms join_0086d9cfb9bdaac6
end
end Proof_b6586423fde2874c

namespace Proof_501002988a522c4b
section
universe u_1 u_2 u_6
set_option autoImplicit false in
theorem join_0086d9cfb9bdaac6 {k : Type u_1} {P₁ : Type u_2} {V₁ : Type u_6} [inst : Ring k] [inst_1 : AddCommGroup V₁] [inst_2 : _root_.Module k V₁] [inst_3 : AddTorsor V₁ P₁] (e : P₁ ≃ᵃ[k] P₁) : ∃ taskWitness, (↑taskWitness⁻¹ = ↑e.symm) ∧ (↑taskWitness = ↑e) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.AffineEquiv.inv_def, _root_.AffineEquiv.refl_trans]

#print axioms join_0086d9cfb9bdaac6
end
end Proof_501002988a522c4b

namespace Proof_38b65f1844a659d2
section
universe u_1 u_2 u_6
set_option autoImplicit false in
theorem join_0086d9cfb9bdaac6 {k : Type u_1} {P₁ : Type u_2} {V₁ : Type u_6} [inst : Ring k] [inst_1 : AddCommGroup V₁] [inst_2 : _root_.Module k V₁] [inst_3 : AddTorsor V₁ P₁] (e : P₁ ≃ᵃ[k] P₁) : ∃ taskWitness, (↑taskWitness⁻¹ = ↑e.symm) ∧ (↑taskWitness = ↑e) := by
  exact ⟨_, (_root_.AffineEquiv.inv_def _), (_root_.AffineEquiv.refl_trans _)⟩

#print axioms join_0086d9cfb9bdaac6
end
end Proof_38b65f1844a659d2

namespace Proof_85e8c7e2f51f551f
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_91b44077666b5a5f {α : Type u_1} {β : Type u_2} (m : α → β) : ∃ taskWitness, (GaloisConnection taskWitness (Filter.kernMap m)) ∧ (GaloisConnection (Filter.map m) taskWitness) := by
  exact ⟨_, (_root_.Filter.gc_comap_kernMap _), (_root_.Filter.gc_map_comap _)⟩

#print axioms join_91b44077666b5a5f
end
end Proof_85e8c7e2f51f551f

namespace Proof_ddc0836091d90783
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_91b44077666b5a5f {α : Type u_1} {β : Type u_2} (m : α → β) : ∃ taskWitness, (GaloisConnection taskWitness (Filter.kernMap m)) ∧ (GaloisConnection (Filter.map m) taskWitness) := by
  exact ⟨_, (_root_.Filter.gc_comap_kernMap m), (_root_.Filter.gc_map_comap m)⟩

#print axioms join_91b44077666b5a5f
end
end Proof_ddc0836091d90783

namespace Proof_7138563657e26577
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_91b44077666b5a5f {α : Type u_1} {β : Type u_2} (m : α → β) : ∃ taskWitness, (GaloisConnection taskWitness (Filter.kernMap m)) ∧ (GaloisConnection (Filter.map m) taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Filter.gc_comap_kernMap, _root_.Filter.gc_map_comap]

#print axioms join_91b44077666b5a5f
end
end Proof_7138563657e26577

namespace Proof_0043e9bd280c35c9
section
universe u v
set_option autoImplicit false in
theorem join_0be141390924e0c1 {R : Type u} {A : Type v} [inst : CommSemiring R] [inst_1 : Semiring A] [inst_2 : Bialgebra R A] (r : R) : ∃ taskWitness, (CoalgebraStruct.comul taskWitness = (algebraMap R (TensorProduct R A A)) r) ∧ (CoalgebraStruct.counit taskWitness = r) := by
  exact ⟨_, (_root_.Bialgebra.comul_algebraMap r), (_root_.Bialgebra.counit_algebraMap r)⟩

#print axioms join_0be141390924e0c1
end
end Proof_0043e9bd280c35c9

namespace Proof_c277b9e1b5fdd1ce
section
universe u v
set_option autoImplicit false in
theorem join_0be141390924e0c1 {R : Type u} {A : Type v} [inst : CommSemiring R] [inst_1 : Semiring A] [inst_2 : Bialgebra R A] (r : R) : ∃ taskWitness, (CoalgebraStruct.comul taskWitness = (algebraMap R (TensorProduct R A A)) r) ∧ (CoalgebraStruct.counit taskWitness = r) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Bialgebra.comul_algebraMap, _root_.Bialgebra.counit_algebraMap]

#print axioms join_0be141390924e0c1
end
end Proof_c277b9e1b5fdd1ce

namespace Proof_9fb3effcb3590fbb
section
universe u v
set_option autoImplicit false in
theorem join_0be141390924e0c1 {R : Type u} {A : Type v} [inst : CommSemiring R] [inst_1 : Semiring A] [inst_2 : Bialgebra R A] (r : R) : ∃ taskWitness, (CoalgebraStruct.comul taskWitness = (algebraMap R (TensorProduct R A A)) r) ∧ (CoalgebraStruct.counit taskWitness = r) := by
  exact ⟨_, (_root_.Bialgebra.comul_algebraMap _), (_root_.Bialgebra.counit_algebraMap _)⟩

#print axioms join_0be141390924e0c1
end
end Proof_9fb3effcb3590fbb

namespace Proof_39bf81c52d61d399
section
universe u_1 u_2 u_3 u_4
set_option autoImplicit false in
theorem join_07cd671f131de856 {ι : Type u_1} {R : Type u_2} {M : Type u_3} {N : Type u_4} [inst : CommRing R] [inst_1 : AddCommGroup M] [inst_2 : _root_.Module R M] [inst_3 : AddCommGroup N] [inst_4 : _root_.Module R N] (P : RootPairing ι R M N) (i : ι) : ∃ taskWitness, (taskWitness⁻¹ = RootPairing.Equiv.reflection P i) ∧ (RootPairing.Equiv.coweightEquiv P P taskWitness = P.coreflection i) := by
  exact ⟨_, (_root_.RootPairing.Equiv.reflection_inv P i), (_root_.RootPairing.Equiv.reflection_coweightEquiv P i)⟩

#print axioms join_07cd671f131de856
end
end Proof_39bf81c52d61d399

namespace Proof_8515d6eebc480a5d
section
universe u_1 u_2 u_3 u_4
set_option autoImplicit false in
theorem join_07cd671f131de856 {ι : Type u_1} {R : Type u_2} {M : Type u_3} {N : Type u_4} [inst : CommRing R] [inst_1 : AddCommGroup M] [inst_2 : _root_.Module R M] [inst_3 : AddCommGroup N] [inst_4 : _root_.Module R N] (P : RootPairing ι R M N) (i : ι) : ∃ taskWitness, (taskWitness⁻¹ = RootPairing.Equiv.reflection P i) ∧ (RootPairing.Equiv.coweightEquiv P P taskWitness = P.coreflection i) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.RootPairing.Equiv.reflection_inv, _root_.RootPairing.Equiv.reflection_coweightEquiv]

#print axioms join_07cd671f131de856
end
end Proof_8515d6eebc480a5d

namespace Proof_fe3738359f260a1a
section
universe u_1 u_2 u_3 u_4
set_option autoImplicit false in
theorem join_07cd671f131de856 {ι : Type u_1} {R : Type u_2} {M : Type u_3} {N : Type u_4} [inst : CommRing R] [inst_1 : AddCommGroup M] [inst_2 : _root_.Module R M] [inst_3 : AddCommGroup N] [inst_4 : _root_.Module R N] (P : RootPairing ι R M N) (i : ι) : ∃ taskWitness, (taskWitness⁻¹ = RootPairing.Equiv.reflection P i) ∧ (RootPairing.Equiv.coweightEquiv P P taskWitness = P.coreflection i) := by
  exact ⟨_, (_root_.RootPairing.Equiv.reflection_inv _ _), (_root_.RootPairing.Equiv.reflection_coweightEquiv _ _)⟩

#print axioms join_07cd671f131de856
end
end Proof_fe3738359f260a1a

namespace Proof_beb645daab5c8d05
section
universe u u_1 v
set_option autoImplicit false in
theorem join_00406f8ab970343c {R : Type u} {S : Type v} [inst : CommRing R] [inst_1 : Ring S] {f : Polynomial R} [inst_2 : Algebra R S] (h : IsAdjoinRoot S f) {T : Type u_1} [inst_3 : CommRing T] {x : T} [inst_4 : Algebra R T] (hx' : (Polynomial.aeval x) f = 0) : ∃ taskWitness, (↑taskWitness = h.lift (algebraMap R T) x hx') ∧ (taskWitness h.root = x) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.IsAdjoinRoot.eq_lift, _root_.IsAdjoinRoot.lift_root]

#print axioms join_00406f8ab970343c
end
end Proof_beb645daab5c8d05

namespace Proof_5b7e1e0c3ce0dfb0
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_10e568e0ec634755 {σ : Type u_1} {m : MonomialOrder σ} {R : Type u_2} [inst : CommSemiring R] (f g : MvPolynomial σ R) : ∃ taskWitness, (m.toWithBotSyn taskWitness ≤ m.toWithBotSyn (m.withBotDegree f + m.withBotDegree g)) ∧ (m.toWithBotSyn taskWitness ≤ m.toWithBotSyn (m.withBotDegree f) + m.toWithBotSyn (m.withBotDegree g)) := by
  exact ⟨_, (_root_.MonomialOrder.withBotDegree_mul_le f g), (_root_.MonomialOrder.toWithBotSyn_withBotDegree_mul_le f g)⟩

#print axioms join_10e568e0ec634755
end
end Proof_5b7e1e0c3ce0dfb0

namespace Proof_9edddabacb3cecb6
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_10e568e0ec634755 {σ : Type u_1} {m : MonomialOrder σ} {R : Type u_2} [inst : CommSemiring R] (f g : MvPolynomial σ R) : ∃ taskWitness, (m.toWithBotSyn taskWitness ≤ m.toWithBotSyn (m.withBotDegree f + m.withBotDegree g)) ∧ (m.toWithBotSyn taskWitness ≤ m.toWithBotSyn (m.withBotDegree f) + m.toWithBotSyn (m.withBotDegree g)) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.MonomialOrder.withBotDegree_mul_le, _root_.MonomialOrder.toWithBotSyn_withBotDegree_mul_le]

#print axioms join_10e568e0ec634755
end
end Proof_9edddabacb3cecb6

namespace Proof_0a668ea46c7d8c27
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_10e568e0ec634755 {σ : Type u_1} {m : MonomialOrder σ} {R : Type u_2} [inst : CommSemiring R] (f g : MvPolynomial σ R) : ∃ taskWitness, (m.toWithBotSyn taskWitness ≤ m.toWithBotSyn (m.withBotDegree f + m.withBotDegree g)) ∧ (m.toWithBotSyn taskWitness ≤ m.toWithBotSyn (m.withBotDegree f) + m.toWithBotSyn (m.withBotDegree g)) := by
  exact ⟨_, (_root_.MonomialOrder.withBotDegree_mul_le _ _), (_root_.MonomialOrder.toWithBotSyn_withBotDegree_mul_le _ _)⟩

#print axioms join_10e568e0ec634755
end
end Proof_0a668ea46c7d8c27

namespace Proof_c065ec6039ab18f2
section
universe u_1
set_option autoImplicit false in
theorem join_0df510d6e3f3d7d8 {M : Type u_1} [inst : TopologicalSpace M] (x : M) : ∃ taskWitness, (Filter.comap MulOpposite.unop taskWitness = nhds (MulOpposite.op x)) ∧ (Filter.map AddOpposite.op taskWitness = nhds (AddOpposite.op x)) := by
  exact ⟨_, (_root_.MulOpposite.comap_unop_nhds x), (_root_.AddOpposite.map_op_nhds x)⟩

#print axioms join_0df510d6e3f3d7d8
end
end Proof_c065ec6039ab18f2

namespace Proof_bb6ee194f3b09c41
section
universe u_1
set_option autoImplicit false in
theorem join_0df510d6e3f3d7d8 {M : Type u_1} [inst : TopologicalSpace M] (x : M) : ∃ taskWitness, (Filter.comap MulOpposite.unop taskWitness = nhds (MulOpposite.op x)) ∧ (Filter.map AddOpposite.op taskWitness = nhds (AddOpposite.op x)) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.MulOpposite.comap_unop_nhds, _root_.AddOpposite.map_op_nhds]

#print axioms join_0df510d6e3f3d7d8
end
end Proof_bb6ee194f3b09c41

namespace Proof_6a1296fbc9b1b9b7
section
universe u_1
set_option autoImplicit false in
theorem join_0df510d6e3f3d7d8 {M : Type u_1} [inst : TopologicalSpace M] (x : M) : ∃ taskWitness, (Filter.comap MulOpposite.unop taskWitness = nhds (MulOpposite.op x)) ∧ (Filter.map AddOpposite.op taskWitness = nhds (AddOpposite.op x)) := by
  exact ⟨_, (_root_.MulOpposite.comap_unop_nhds _), (_root_.AddOpposite.map_op_nhds _)⟩

#print axioms join_0df510d6e3f3d7d8
end
end Proof_6a1296fbc9b1b9b7

namespace Proof_e4a05783cc281f99
section
universe u_1
set_option autoImplicit false in
theorem join_92e881814128eade {A : Type u_1} [inst : CommSemiring A] {I : Ideal A} (hI hI' : DividedPowers I) : ∃ taskWitness, (hI.IsSubDPIdeal taskWitness) ∧ (hI'.IsSubDPIdeal taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.DividedPowers.IsSubDPIdeal.self, _root_.DividedPowers.dpEqualizer_is_dp_ideal_right]

#print axioms join_92e881814128eade
end
end Proof_e4a05783cc281f99

namespace Proof_ffaea697a443744c
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_02041481e2f19548 {α : Type u_1} {β : Type u_2} {γ : Type u_3} [inst : DecidableEq β] {f : α → β} {s : Finset α} [inst_1 : DecidableEq γ] {g : β → γ} : ∃ taskWitness, (Finset.image g taskWitness = Finset.image (g ∘ f) s) ∧ (Finset.image (g ∘ f) s = Finset.image g taskWitness) := by
  exact ⟨_, (_root_.Finset.image_image), (_root_.Finset.image_comp)⟩

#print axioms join_02041481e2f19548
end
end Proof_ffaea697a443744c

namespace Proof_e9954489cdbb5054
section
universe u_1 u_2 u_3
set_option autoImplicit false in
theorem join_02041481e2f19548 {α : Type u_1} {β : Type u_2} {γ : Type u_3} [inst : DecidableEq β] {f : α → β} {s : Finset α} [inst_1 : DecidableEq γ] {g : β → γ} : ∃ taskWitness, (Finset.image g taskWitness = Finset.image (g ∘ f) s) ∧ (Finset.image (g ∘ f) s = Finset.image g taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.Finset.image_image, _root_.Finset.image_comp]

#print axioms join_02041481e2f19548
end
end Proof_e9954489cdbb5054

namespace Proof_0acc14ab04bfc68f
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_4f3d8d36b8b18791 {α : Type u_1} {β : Type u_2} (f : α → β) (a : α) : ∃ taskWitness, (WithTop.map f ↑a = ↑taskWitness) ∧ (WithBot.map f ↑a = ↑taskWitness) := by
  exact ⟨_, (_root_.WithTop.map_coe f a), (_root_.WithBot.map_coe f a)⟩

#print axioms join_4f3d8d36b8b18791
end
end Proof_0acc14ab04bfc68f

namespace Proof_25f3e46c30ed747c
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_4f3d8d36b8b18791 {α : Type u_1} {β : Type u_2} (f : α → β) (a : α) : ∃ taskWitness, (WithTop.map f ↑a = ↑taskWitness) ∧ (WithBot.map f ↑a = ↑taskWitness) := by
  solve_by_elim only [Exists.intro, And.intro, _root_.WithTop.map_coe, _root_.WithBot.map_coe]

#print axioms join_4f3d8d36b8b18791
end
end Proof_25f3e46c30ed747c

namespace Proof_24b21ad6e19e7d05
section
universe u_1 u_2
set_option autoImplicit false in
theorem join_4f3d8d36b8b18791 {α : Type u_1} {β : Type u_2} (f : α → β) (a : α) : ∃ taskWitness, (WithTop.map f ↑a = ↑taskWitness) ∧ (WithBot.map f ↑a = ↑taskWitness) := by
  exact ⟨_, (_root_.WithTop.map_coe _ _), (_root_.WithBot.map_coe _ _)⟩

#print axioms join_4f3d8d36b8b18791
end
end Proof_24b21ad6e19e7d05
