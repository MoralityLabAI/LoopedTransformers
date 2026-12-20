import Mathlib

/- The fixed-gain part of the ranker. Inputs may be any real anchors. -/
noncomputable section
namespace LeanStop

abbrev Hidden := Fin 8 → ℝ
abbrev State := Hidden × ℝ

def direction (i : Fin 8) : ℝ := if i.val < 4 then 1 else -1
def tick (a : Hidden) (y : ℝ) (z : Hidden) : Hidden :=
  fun i => max (a i + (z i + y) / 4) 0
def latent (a : Hidden) (p : State) := tick a p.2 (tick a p.2 p.1)
def readout (z : Hidden) := ∑ i, direction i * z i
def cycle (a : Hidden) (b : ℝ) (p : State) : State :=
  (latent a p, b + 3 / 16 * readout (latent a p) + p.2 / 8)

theorem tick_bound (a z u : Hidden) (y t D E : ℝ)
    (hz : ∀ i, |z i - u i| ≤ D) (hy : |y - t| ≤ E) (i : Fin 8) :
    |tick a y z i - tick a t u i| ≤ (D + E) / 4 := by
  refine (abs_max_sub_max_le_abs _ _ _).trans ?_
  obtain ⟨h₁, h₂⟩ := abs_le.mp (hz i)
  obtain ⟨h₃, h₄⟩ := abs_le.mp hy
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem latent_bound (a : Hidden) (p q : State) (i : Fin 8) :
    |latent a p i - latent a q i| ≤ 3 * dist p q / 8 := by
  have hz : ∀ j, |p.1 j - q.1 j| ≤ dist p q := by
    intro j
    rw [← Real.dist_eq, Prod.dist_eq]
    exact (dist_le_pi_dist p.1 q.1 j).trans (le_max_left _ _)
  have hy : |p.2 - q.2| ≤ dist p q := by
    rw [← Real.dist_eq, Prod.dist_eq]
    exact le_max_right _ _
  have h := tick_bound a _ _ _ _ _ _ (tick_bound a _ _ _ _ _ _ hz hy) hy i
  exact h.trans (by linarith)

theorem readout_bound (a : Hidden) (p q : State) :
    |readout (latent a p) - readout (latent a q)| ≤ 3 * dist p q := by
  unfold readout
  rw [← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc
    _ ≤ ∑ _i : Fin 8, 3 * dist p q / 8 := by
      apply Finset.sum_le_sum
      intro i _
      have hd : |direction i| = 1 := by unfold direction; split <;> norm_num
      rw [← mul_sub, abs_mul, hd, one_mul]
      exact latent_bound a p q i
    _ = _ := by simp; ring

theorem cycle_contracts (a : Hidden) (b : ℝ) :
    ContractingWith (11 / 16 : NNReal) (cycle a b) := by
  refine ⟨by norm_num, lipschitzWith_iff_dist_le_mul.mpr ?_⟩
  intro p q
  have h0 : 0 ≤ dist p q := dist_nonneg
  norm_num
  rw [Prod.dist_eq (x := cycle a b p)]
  apply max_le
  · apply (dist_pi_le_iff (by positivity)).mpr
    intro i
    rw [Real.dist_eq]
    exact (latent_bound a p q i).trans (by linarith)
  · have hy : |p.2 - q.2| ≤ dist p q := by
      rw [← Real.dist_eq, Prod.dist_eq]
      exact le_max_right _ _
    obtain ⟨h₁, h₂⟩ := abs_le.mp hy
    obtain ⟨h₃, h₄⟩ := abs_le.mp (readout_bound a p q)
    rw [Real.dist_eq]
    simp only [cycle]
    exact abs_le.mpr ⟨by linarith, by linarith⟩

end LeanStop
end
