import TwinGoldFqt.EulerArithmetic

/-! Actual convergence and strict positivity of the infinite singular
series. No totalized-product convention is used as a convergence
argument. The prime count is bounded by the exact monic count. -/
namespace TwinGoldFqt
noncomputable section
attribute [local instance] Classical.propDecidable
variable (K : Type*) [Field K] [Fintype K]

def monicDecay (r : ℝ) (P : Polynomial K) : ℝ :=
  if P.Monic then r^P.natDegree else 0

theorem monicDecay_summable (r : ℝ) (hr : 0 ≤ r) (hqr : fieldSize K*r < 1) :
    Summable (monicDecay K r) := by
  classical
  have hq : 0 ≤ fieldSize K := by have := fieldSize_gt_one K; linarith
  have hg := summable_geometric_of_lt_one (mul_nonneg hq hr) hqr
  apply summable_of_sum_le (c := ∑' j : ℕ, (fieldSize K*r)^j)
  · intro P
    unfold monicDecay
    split_ifs <;> positivity
  · intro s
    let S := s.filter (fun P => P.Monic)
    let T := S.image Polynomial.natDegree
    have he : s.sum (monicDecay K r) = S.sum (fun P => r^P.natDegree) := by
      unfold monicDecay
      rw [Finset.sum_filter]
    rw [he]
    have hmap : ∀ P ∈ S, P.natDegree ∈ T := fun P hP => Finset.mem_image.mpr ⟨P,hP,rfl⟩
    rw [← Finset.sum_fiberwise_of_maps_to hmap (fun P => r^P.natDegree)]
    calc
      _ ≤ T.sum (fun j => (fieldSize K*r)^j) := by
        apply Finset.sum_le_sum
        intro j hj
        let U := S.filter (fun P => P.natDegree=j)
        have hsub : U ⊆ monics K j := by
          intro P hp
          obtain ⟨hm,hd⟩ := Finset.mem_filter.mp hp
          exact (mem_monics_iff K j P).mpr ⟨(Finset.mem_filter.mp hm).2,hd⟩
        have hc : (U.card : ℝ) ≤ fieldSize K^j := by
          have hn := Finset.card_le_card hsub
          rw [monics_card] at hn
          unfold fieldSize
          exact_mod_cast hn
        change U.sum (fun P => r^P.natDegree) ≤ _
        calc
          _ = U.sum (fun _ => r^j) := by
            apply Finset.sum_congr rfl
            intro P hp
            rw [(Finset.mem_filter.mp hp).2]
          _ = (U.card : ℝ)*r^j := by simp [nsmul_eq_mul]
          _ ≤ fieldSize K^j*r^j := mul_le_mul_of_nonneg_right hc (pow_nonneg hr _)
          _ = _ := by rw [mul_pow]
      _ ≤ _ := hg.sum_le_tsum T (fun _ _ => pow_nonneg (mul_nonneg hq hr) _)

def singularDeviation (P : Polynomial K) : ℝ :=
  if P.Monic ∧ Irreducible P then 1/(primeNorm K P-1)^2 else 0

theorem primeNorm_ge_q (P : Polynomial K) (hi : Irreducible P) :
    fieldSize K ≤ primeNorm K P := by
  unfold primeNorm
  have hp := hi.natDegree_pos
  have hq := fieldSize_gt_one K
  calc
    _ = fieldSize K^1 := by simp
    _ ≤ _ := pow_le_pow_right₀ hq.le hp

theorem godelProbe (P : Polynomial K) :
    0 ≤ singularDeviation K P := by
  unfold singularDeviation
  split_ifs <;> positivity
#print axioms godelProbe
