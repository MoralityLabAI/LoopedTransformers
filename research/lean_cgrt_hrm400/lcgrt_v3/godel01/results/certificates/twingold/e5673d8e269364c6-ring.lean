import TwinGoldFqt.CharacterComparison

/-! Exact deletion of forbidden residue classes in the restricted and
complete averages. No geometric comparison is used for the deleted class. -/
namespace TwinGoldFqt
noncomputable section
attribute [local instance] Classical.propDecidable

theorem tail_nonnegative (M t : ℕ) (x : ℝ) (hx : 0 ≤ x) :
    0 ≤ binomialTail M t x := by
  unfold binomialTail
  exact Finset.sum_nonneg fun i _ => by positivity

theorem tail_pascal (M t : ℕ) (x : ℝ) :
    binomialTail (M+1) t x = binomialTail M t x + x * binomialTail M (t-1) x := by
  let w := fun (m s i : ℕ) => if s-1 ≤ i then (m.choose i : ℝ)*x^i else 0
  have he (m s : ℕ) : binomialTail m s x = ∑ i ∈ Finset.range (m+1), w m s i := by
    rw [binomialTail,Finset.sum_filter]
  have h0 : w (M+1) t 0 = w M t 0 := by simp [w]
  have hs (i : ℕ) : w (M+1) t (i+1) = w M t (i+1) + x * w M (t-1) i := by
    have hh : t-1-1 ≤ i ↔ t-1 ≤ i+1 := by omega
    simp only [w,hh,Nat.choose_succ_succ',Nat.cast_add,pow_succ]
    split_ifs <;> ring
  have hz : w M t (M+1) = 0 := by simp [w]
  have hpad : (∑ i ∈ Finset.range (M+1), w M t i) =
      ∑ i ∈ Finset.range (M+1+1), w M t i := by rw [Finset.sum_range_succ _ (M+1),hz,add_zero]
  rw [he,he,he,hpad,Finset.sum_range_succ' _ (M+1),Finset.sum_range_succ' (w M t) (M+1)]
  simp_rw [h0,hs,Finset.sum_add_distrib,← Finset.mul_sum]
  ring

theorem tail_mono_budget (M N t : ℕ) (x : ℝ) (hx : 0 ≤ x) (h : M ≤ N) :
    binomialTail M t x ≤ binomialTail N t x := by
  induction N, h using Nat.le_induction with
  | base => exact le_rfl
  | succ n _ ih =>
    rw [tail_pascal]
    exact ih.trans (le_add_of_nonneg_right (mul_nonneg hx (tail_nonnegative _ _ _ hx)))

theorem tail_at_zero (M : ℕ) (x : ℝ) (hx : 0 ≤ x) : 1 ≤ binomialTail M 0 x := by
  have h := tail_mono_budget 0 M 0 x hx (Nat.zero_le _)
  simpa [binomialTail] using h

/-- Keep the terms selecting none or all of e conjugate labels. -/
theorem tail_block (M e t : ℕ) (x : ℝ) (hx : 0 ≤ x) (he : 0 < e) :
    binomialTail M t x + x^e * binomialTail M (t-e) x ≤ binomialTail (M+e) t x := by
  induction e, he using Nat.le_induction generalizing t with
  | base => rw [pow_one,tail_pascal]
  | succ e he ih =>
    have h := (le_add_of_nonneg_left (tail_nonnegative M (t-1) x hx)).trans (ih (t-1))
    rw [← Nat.add_assoc,tail_pascal,pow_succ',mul_assoc,show t-(e+1) = t-1-e by omega]
    exact add_le_add (tail_mono_budget M _ _ _ hx (by omega)) (mul_le_mul_of_nonneg_left h hx)

variable (K : Type*) [Field K] [Fintype K]

def lowMean (t : ℕ) (F : Polynomial K → ℝ) : ℝ :=
  (∑ z ∈ residues K t, F z) / fieldSize K ^ t

theorem lowMean_abs (t : ℕ) (F : Polynomial K → ℝ) (h : ∀ z, |F z| ≤ 1) :
    |lowMean K t F| ≤ 1 := by
  have hq : 0 < fieldSize K := lt_trans zero_lt_one (fieldSize_gt_one K)
  rw [lowMean,abs_div,abs_of_pos (pow_pos hq _)]
  apply (div_le_iff₀ (pow_pos hq _)).mpr
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  calc
    _ ≤ ∑ _z ∈ residues K t, (1 : ℝ) := Finset.sum_le_sum fun z _ => h z
    _ = _ := by simp [residues_card,fieldSize]

theorem residue_degree_iff (t : ℕ) (z : Polynomial K) :
    z ∈ residues K t ↔ z.degree < (t : WithBot ℕ) :=
  (mem_residues_iff K t z).trans (Polynomial.degree_lt_iff_coeff_zero z t).symm

theorem residue_inclusion (s t : ℕ) (z : Polynomial K) (h : s ≤ t) (hz : z ∈ residues K s) :
    z ∈ residues K t :=
  (mem_residues_iff K t z).mpr fun i hi => (mem_residues_iff K s z).mp hz i (h.trans hi)

/-! Auxiliary prime separation for an averaged approach. This changes the
derivative partition itself. It makes no assertion about a single old fiber. -/

theorem godelProbe (Q B u v R a r : Polynomial K) :
    (Q*R)^2 * derivativeNumerator K (B*R) (v+B*a) r -
    (B*R)^2 * derivativeNumerator K (Q*R) (u+Q*a) r =
    R^2 * derivativeOffset K (Q*B*R) (Q*v-B*u) := by
  simp only [derivativeNumerator, derivativeOffset, Polynomial.derivative_add, Polynomial.derivative_sub, Polynomial.derivative_mul]
  ring
#print axioms godelProbe
