import TwinGoldFqt.DerivativeNumerator

/-!
Local character sums and the zero-Wronskian exception of pp. 5–6.
The field of each local calculation is an arbitrary finite field of
odd characteristic. No estimate for these one- and two-root sums is
assumed. The geometric trace formula and the identification of actual
residue-field factors remain separate inputs.
-/
namespace TwinGoldFqt

noncomputable section

section Local
variable (L : Type*) [Field L] [Fintype L] [DecidableEq L]

theorem quadratic_abs_le_one (x : L) : |quadraticChar L x| ≤ 1 := by
  by_cases hx : x = 0
  · rw [hx, quadraticChar_zero]; norm_num
  · rcases quadraticChar_dichotomy hx with h | h <;> rw [h] <;> norm_num

/-- Affine reindexing works over every residue field, including
extension fields, without an enumeration of their elements. -/
def affineLocal (a c : L) (hc : c ≠ 0) : L ≃ L where
  toFun x := a + c*x
  invFun x := (x-a)/c
  left_inv x := by
    dsimp
    field_simp
    <;> ring
  right_inv x := by
    dsimp
    field_simp
    <;> ring

theorem single_character_sum (hL : ringChar L ≠ 2) (a : L) :
    (∑ x : L, quadraticChar L (x-a)) = 0 := by
  let e := affineLocal L a 1 one_ne_zero
  calc
    _ = ∑ x : L, quadraticChar L (e x-a) :=
      (e.sum_comp (fun x => quadraticChar L (x-a))).symm
    _ = ∑ x : L, quadraticChar L x := by
      apply Finset.sum_congr rfl
      intro x _
      change quadraticChar L (a + 1*x-a) = quadraticChar L x
      congr 1
      ring
    _ = _ := quadraticChar_sum_zero hL

/-- An even positive exponent at a second root deletes just that point. -/
def singlePunctured (a b x : L) : ℤ :=
  if x = b then 0 else quadraticChar L (x-a)

theorem single_punctured_sum (hL : ringChar L ≠ 2) (a b : L) :
    (∑ x : L, singlePunctured L a b x) = -quadraticChar L (b-a) := by
  classical
  have he : ∀ x : L, singlePunctured L a b x =
      quadraticChar L (x-a) - (if x = b then quadraticChar L (b-a) else 0) := by
    intro x
    by_cases h : x = b
    · subst x
      simp [singlePunctured]
    · simp [singlePunctured,h]
  simp_rw [he]
  rw [Finset.sum_sub_distrib,single_character_sum L hL a]
  simp

theorem godelProbe (hL : ringChar L ≠ 2) (a b : L) :
    |∑ x : L, singlePunctured L a b x| ≤ 1 := by
  rw [single_punctured_sum, abs_neg]
  apply quadratic_abs_le_one
  assumption
#print axioms godelProbe
