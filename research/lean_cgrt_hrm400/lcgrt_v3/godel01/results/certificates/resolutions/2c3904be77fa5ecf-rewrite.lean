import Mathlib
universe u v w

namespace Desingularization.FunctorialResolution.JetTubes.DilatedCoordinateChange

open MvPolynomial TensorProduct

noncomputable section

variable (k : Type u) [Field k] (B : Type v) [CommRing B] [Algebra k B] (ι σ : Type w) (cv : ι → B) (M : ℕ)

def substitution : MvPolynomial (ι ⊕ Unit) k →ₐ[k] MvPolynomial (Option (ι ⊕ σ)) B :=
  aeval (Sum.elim (fun l => C (cv l) + X none ^ M * X (some (Sum.inl l))) (fun _ => X none))

theorem substitution_parameter : substitution k B ι σ cv M (MvPolynomial.X (Sum.inr ()) : MvPolynomial (ι ⊕ Unit) k) = X none := by
  simp only [substitution, aeval_X, Sum.elim_inr]

theorem godelProbe (l : ι) : substitution k B ι σ cv M (X (Sum.inl l)) = C (cv l) + X none ^ M * X (some (Sum.inl l)) := by
  rw [substitution]
  norm_num
#print axioms godelProbe
