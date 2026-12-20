import Mathlib

/- Three small generalizations using the same proof bodies as the development workers.
   No project-specific definitions or field structure are needed. -/
namespace LeanCompose

theorem completion_ultrametric (X : Type*) [PseudoMetricSpace X] [IsUltrametricDist X] :
    IsUltrametricDist (UniformSpace.Completion X) := by
  constructor
  intro x y z
  induction x, y, z using UniformSpace.Completion.induction_on₃
  · apply isClosed_le <;> fun_prop
  · rename_i a b c
    simpa only [UniformSpace.Completion.dist_eq] using dist_triangle_max a b c

theorem norm_sub_le_max_for_vectors {V : Type*} [SeminormedAddGroup V] [IsUltrametricDist V]
    (u v : V) : ‖u - v‖ ≤ max ‖u‖ ‖v‖ := by
  simpa only [sub_eq_add_neg, norm_neg] using IsUltrametricDist.norm_add_le_max u (-v)

theorem polynomial_sum_degree {R σ ι : Type*} [CommSemiring R]
    (s : Finset ι) (g : ι → MvPolynomial σ R) (d : ℕ)
    (h : ∀ i ∈ s, (g i).totalDegree ≤ d) : (∑ i ∈ s, g i).totalDegree ≤ d := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha]
    refine le_trans (b := max (g a).totalDegree (∑ x ∈ s, g x).totalDegree) ?_ ?_
    · apply MvPolynomial.totalDegree_add
    · exact max_le (h a (by simp)) (ih fun i hi => h i (by simp [hi]))

#print axioms completion_ultrametric
#print axioms norm_sub_le_max_for_vectors
#print axioms polynomial_sum_degree

end LeanCompose
