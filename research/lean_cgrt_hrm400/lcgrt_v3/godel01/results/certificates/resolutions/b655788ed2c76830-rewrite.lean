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

theorem substitution_constant (l : ι) : substitution k B ι σ cv M (X (Sum.inl l)) = C (cv l) + X none ^ M * X (some (Sum.inl l)) := by
  simp only [substitution, aeval_X, Sum.elim_inl]

def parameterMap : Localization.Away (MvPolynomial.X (Sum.inr ()) : MvPolynomial (ι ⊕ Unit) k) →ₐ[k]
    Localization.Away (MvPolynomial.X none : MvPolynomial (Option (ι ⊕ σ)) B) :=
  IsLocalization.Away.liftAlgHom
    (f := (IsScalarTower.toAlgHom k (MvPolynomial (Option (ι ⊕ σ)) B)
      (Localization.Away (MvPolynomial.X none : MvPolynomial (Option (ι ⊕ σ)) B))).comp (substitution k B ι σ cv M))
    (MvPolynomial.X (Sum.inr ()) : MvPolynomial (ι ⊕ Unit) k) (by
    simp only [AlgHom.comp_apply, IsScalarTower.coe_toAlgHom', substitution_parameter]
    exact IsLocalization.Away.algebraMap_isUnit _)

theorem parameterMap_algebraMap (p : MvPolynomial (ι ⊕ Unit) k) :
    parameterMap k B ι σ cv M (algebraMap (MvPolynomial (ι ⊕ Unit) k)
      (Localization.Away (MvPolynomial.X (Sum.inr ()) : MvPolynomial (ι ⊕ Unit) k)) p) =
      algebraMap (MvPolynomial (Option (ι ⊕ σ)) B)
        (Localization.Away (MvPolynomial.X none : MvPolynomial (Option (ι ⊕ σ)) B)) (substitution k B ι σ cv M p) := by
  rw [parameterMap, IsLocalization.Away.liftAlgHom_apply, IsLocalization.Away.lift_eq]
  rfl

def parameterInverse : Localization.Away (MvPolynomial.X (Sum.inr ()) : MvPolynomial (ι ⊕ Unit) k) :=
  IsLocalization.Away.invSelf
    (S := Localization.Away (MvPolynomial.X (Sum.inr ()) : MvPolynomial (ι ⊕ Unit) k))
    (MvPolynomial.X (Sum.inr ()) : MvPolynomial (ι ⊕ Unit) k)

theorem godelProbe : algebraMap (MvPolynomial (ι ⊕ Unit) k)
    (Localization.Away (MvPolynomial.X (Sum.inr ()) : MvPolynomial (ι ⊕ Unit) k))
    (MvPolynomial.X (Sum.inr ()) : MvPolynomial (ι ⊕ Unit) k) * parameterInverse k ι = 1 := by
  rw [parameterInverse]
  norm_num
#print axioms godelProbe
