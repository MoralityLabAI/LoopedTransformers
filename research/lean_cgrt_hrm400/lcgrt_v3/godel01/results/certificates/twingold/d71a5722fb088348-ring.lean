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

theorem single_punctured_abs (hL : ringChar L ≠ 2) (a b : L) :
    |∑ x : L, singlePunctured L a b x| ≤ 1 := by
  rw [single_punctured_sum L hL a b, abs_neg]
  exact quadratic_abs_le_one L _

/-- Jacobi's sum identity for the two distinct odd roots.
We reduce by an affine change of variables to the library Jacobi sum. -/
theorem two_character_sum (hL : ringChar L ≠ 2) (a b : L) (hab : a ≠ b) :
    (∑ x : L, quadraticChar L ((x-a)*(x-b))) = -1 := by
  let c := b-a
  have hc : c ≠ 0 := sub_ne_zero.mpr (Ne.symm hab)
  let e := affineLocal L a c hc
  have hj : jacobiSum (quadraticChar L) (quadraticChar L) = -quadraticChar L (-1) := by
    have hh := jacobiSum_nontrivial_inv (quadraticChar_ne_one hL)
    rw [(quadraticChar_isQuadratic L).inv] at hh
    exact hh
  calc
    _ = ∑ x : L, quadraticChar L ((e x-a)*(e x-b)) :=
      (e.sum_comp (fun x => quadraticChar L ((x-a)*(x-b)))).symm
    _ = ∑ x : L, quadraticChar L (-1) *
          (quadraticChar L x * quadraticChar L (1-x)) := by
      apply Finset.sum_congr rfl
      intro x _
      have he : (e x-a)*(e x-b) = (-1 : L) * c^2 * (x*(1-x)) := by
        change (a+c*x-a)*(a+c*x-b) = _
        dsimp [c]
        ring
      rw [he,map_mul,map_mul,map_mul,quadraticChar_sq_one' hc,mul_one]
    _ = quadraticChar L (-1) * jacobiSum (quadraticChar L) (quadraticChar L) := by
      unfold jacobiSum
      rw [Finset.mul_sum]
    _ = -1 := by
      rw [hj]
      have hs := quadraticChar_sq_one (F := L) (show (-1 : L) ≠ 0 by simp)
      nlinarith

/-- Explicit parity reduction of a positive character exponent,
including the value zero at the puncture. -/
theorem character_positive_power (x : L) (e : ℕ) (he : 0 < e) :
    quadraticChar L x ^ e =
      if x = 0 then 0 else if e % 2 = 1 then quadraticChar L x else 1 := by
  by_cases hx : x = 0
  · rw [hx,quadraticChar_zero,zero_pow he.ne']
    simp
  · rw [if_neg hx, parity_power (quadraticChar L x) e]
    rw [← pow_mul, Nat.mul_comm, pow_mul, quadraticChar_sq_one hx, one_pow,mul_one]

/-- A pointwise factor with at most two roots. Positivity of both
exponents is essential because zero to the zeroth power is one. -/
theorem odd_even_local_sum (hL : ringChar L ≠ 2) (a b : L)
    (e f : ℕ) (he : e % 2 = 1) (hf : 0 < f) (hf2 : f % 2 = 0) :
    |∑ x : L, quadraticChar L (x-a)^e * quadraticChar L (x-b)^f| ≤ 1 := by
  have he0 : 0 < e := by omega
  have hpoint : ∀ x : L, quadraticChar L (x-a)^e * quadraticChar L (x-b)^f =
      singlePunctured L a b x := by
    intro x
    rw [character_positive_power L _ e he0, character_positive_power L _ f hf,he,hf2]
    by_cases ha : x = a <;> by_cases hb : x = b <;>
      simp [singlePunctured,ha,hb,sub_eq_zero,quadraticChar_zero]
  simp_rw [hpoint]
  exact single_punctured_abs L hL a b

theorem odd_odd_local_sum (hL : ringChar L ≠ 2) (a b : L) (hab : a ≠ b)
    (e f : ℕ) (he : e % 2 = 1) (hf : f % 2 = 1) :
    (∑ x : L, quadraticChar L (x-a)^e * quadraticChar L (x-b)^f) = -1 := by
  have he0 : 0 < e := by omega
  have hf0 : 0 < f := by omega
  have hpoint : ∀ x : L, quadraticChar L (x-a)^e * quadraticChar L (x-b)^f =
      quadraticChar L ((x-a)*(x-b)) := by
    intro x
    rw [character_positive_power L _ e he0,character_positive_power L _ f hf0,he,hf,map_mul]
    by_cases ha : x = a <;> by_cases hb : x = b <;>
      simp [ha,hb,sub_eq_zero,quadraticChar_zero]
  simp_rw [hpoint]
  exact two_character_sum L hL a b hab

/-- Normalize a complete sum bounded by one. This is the local
saving |P|^-1 used at a prime in the canonical parity support. -/
theorem normalized_complete_mean (u : L → ℤ)
    (h : |∑ x : L, u x| ≤ 1) :
    |((∑ x : L, u x) : ℝ) / (Fintype.card L : ℝ)| ≤
      1 / (Fintype.card L : ℝ) := by
  have hp : 0 < (Fintype.card L : ℝ) := by exact_mod_cast Fintype.card_pos
  have hc : |((∑ x : L, u x) : ℝ)| ≤ 1 := by exact_mod_cast h
  rw [abs_div,abs_of_pos hp]
  exact div_le_div_of_nonneg_right hc hp.le

end Local

variable (K : Type*) [Field K] [Fintype K]

/-- The Wronskian is constant on a derivative fiber. -/
theorem godelProbe (a B W : Polynomial K) :
    B * (a+B*W).derivative - B.derivative*(a+B*W) =
      B^2*W.derivative + B*a.derivative-B.derivative*a := by
  simp only [Polynomial.derivative_add, Polynomial.derivative_sub, Polynomial.derivative_mul]
  ring
#print axioms godelProbe
