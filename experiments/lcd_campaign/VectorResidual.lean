import Mathlib

namespace LCDVector

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

def mix (a c d : ℝ) (x y w : V) : V := a • x + c • y + d • w

private theorem mix_add (a c d : ℝ) (x y w X Y W : V) :
    mix a c d (x+X) (y+Y) (w+W) =
      mix a c d x y w + mix a c d X Y W := by
  simp only [mix, smul_add]
  abel

private theorem mix_sub (a c d : ℝ) (x y w X Y W : V) :
    mix a c d (x-X) (y-Y) (w-W) =
      mix a c d x y w - mix a c d X Y W := by
  simp only [mix, smul_sub]
  abel

private theorem mix_const (a c d : ℝ) (b : V) (hs : a+c+d=1) :
    mix a c d b b b = b := by
  unfold mix
  rw [← add_smul, ← add_smul, hs, one_smul]

private theorem mix_linear (L : V →ₗ[ℝ] V) (a c d : ℝ) (x y w : V) :
    mix a c d (L x) (L y) (L w) = L (mix a c d x y w) := by
  simp [mix, map_add, map_smul]

-- Full module-valued remainder identity; valid for signed affine weights.
theorem nonlinear_residual (L : V →ₗ[ℝ] V) (b : V) (F R : V → V)
    (hF : ∀ x, F x = L x+b+R x) (a c d : ℝ) (hs : a+c+d=1)
    (x y w z : V) (hz : z = mix a c d (F x) (F y) (F w)) :
    F z-z = L (mix a c d (F x-x) (F y-y) (F w-w)) +
      (R z - mix a c d (R x) (R y) (R w)) := by
  have hz2 : z = L (mix a c d x y w)+b+mix a c d (R x) (R y) (R w) := by
    rw [hz, hF x, hF y, hF w]
    simp only [mix_add, mix_linear, mix_const a c d b hs]
  rw [hF z, mix_sub, ← hz, map_sub, hz2]
  abel

theorem affine_residual (L : V →ₗ[ℝ] V) (b : V) (a c d : ℝ) (hs : a+c+d=1)
    (x y w z : V) (hz : z = mix a c d (L x+b) (L y+b) (L w+b)) :
    L z+b-z = L (mix a c d (L x+b-x) (L y+b-y) (L w+b-w)) := by
  have hz2 : z = L (mix a c d x y w)+b := by
    rw [hz]
    simp only [mix_add, mix_linear, mix_const a c d b hs]
  rw [mix_sub, ← hz, map_sub, hz2]
  abel

-- Composition for a shared fixed point in a two-phase linear recurrence.
theorem phase_two (A B : V →ₗ[ℝ] V) (t x : V) :
    t+B ((t+A (x-t))-t) = t+(B.comp A) (x-t) := by
  simp only [show t+A (x-t)-t = A (x-t) by abel, LinearMap.comp_apply]

section Normed
variable {E : Type*} [NormedAddCommGroup E]

theorem residual_bounds (F : E → E) (x t : E) (q : ℝ)
    (hc : ‖F x-t‖ ≤ q*‖x-t‖) :
    (1-q)*‖x-t‖ ≤ ‖x-F x‖ ∧ ‖x-F x‖ ≤ (1+q)*‖x-t‖ := by
  have h1 : ‖x-t‖ ≤ ‖x-F x‖+‖F x-t‖ := by
    calc
      ‖x-t‖ = ‖(x-F x)+(F x-t)‖ := by
        congr 1
        abel
      _ ≤ _ := norm_add_le _ _
  have h2 : ‖x-F x‖ ≤ ‖x-t‖+‖F x-t‖ := by
    calc
      ‖x-F x‖ = ‖(x-t)-(F x-t)‖ := by
        congr 1
        abel
      _ ≤ _ := norm_sub_le _ _
  constructor <;> linarith

-- A residual margin sufficient to certify strictly improved fixed-point error.
theorem residual_margin (F : E → E) (x z t : E) (q : ℝ)
    (h0 : 0 ≤ q) (h1 : q < 1)
    (hx : ‖F x-t‖ ≤ q*‖x-t‖) (hz : ‖F z-t‖ ≤ q*‖z-t‖)
    (hmargin : (1+q)*‖z-F z‖ < (1-q)*‖x-F x‖) :
    ‖z-t‖ < ‖x-t‖ := by
  have hplus : 0 ≤ 1+q := by linarith
  have hminus : 0 ≤ 1-q := by linarith
  have hl := mul_le_mul_of_nonneg_left (residual_bounds F z t q hz).1 hplus
  have hr := mul_le_mul_of_nonneg_left (residual_bounds F x t q hx).2 hminus
  by_contra! h
  have hprod := mul_le_mul_of_nonneg_left h (mul_nonneg hplus hminus)
  nlinarith only [hl, hr, hprod, hmargin]

-- Per-step additive perturbation (e.g. activation rounding).
theorem perturbation_step (F : E → E) (x y t : E) (q eps : ℝ)
    (hc : ‖F x-t‖ ≤ q*‖x-t‖) (hp : ‖y-F x‖ ≤ eps) :
    ‖y-t‖ ≤ q*‖x-t‖+eps := by
  calc
    ‖y-t‖ = ‖(y-F x)+(F x-t)‖ := by
        congr 1
        abel
    _ ≤ ‖y-F x‖+‖F x-t‖ := norm_add_le _ _
    _ ≤ _ := by linarith

variable [NormedSpace ℝ E]

-- Signed terminal readouts amplify observation errors according to coefficient magnitudes.
theorem readout_perturbation (a b : ℝ) (x y X Y : E) :
    ‖(a • x+b • y)-(a • X+b • Y)‖ ≤
      |a| * ‖x-X‖+|b| * ‖y-Y‖ := by
  rw [show (a • x+b • y)-(a • X+b • Y) =
      a • (x-X)+b • (y-Y) by simp only [smul_sub]; abel]
  simpa only [norm_smul, Real.norm_eq_abs] using
    (norm_add_le (a • (x-X)) (b • (y-Y)))

end Normed
end LCDVector
