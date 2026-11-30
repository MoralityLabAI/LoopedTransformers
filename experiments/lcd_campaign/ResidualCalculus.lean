import Mathlib

namespace LCD

-- Coordinatewise scalar form of the affine three-residual identity.
theorem affine_residual_three (m b x y w a c d : ℝ)
    (hs : a + c + d = 1) :
    let z := a * (m*x+b) + c * (m*y+b) + d * (m*w+b)
    m*z+b-z = m*(a*(m*x+b-x)+c*(m*y+b-y)+d*(m*w+b-w)) := by
  dsimp
  linear_combination -b * hs

-- Exact nonlinear remainder identity. No claim that the remainder is small.
theorem nonlinear_residual_three (m b x y w a c d : ℝ) (r : ℝ → ℝ)
    (hs : a + c + d = 1) :
    let f := fun v : ℝ => m*v+b+r v
    let z := a*f x+c*f y+d*f w
    f z-z = m*(a*(f x-x)+c*(f y-y)+d*(f w-w)) +
      r z - (a*r x+c*r y+d*r w) := by
  dsimp
  linear_combination -b * hs

-- Scalar exact cancellation expressed without division, to avoid singular modes.
theorem signed_scalar_cancel (e lam omega : ℝ)
    (h : omega * (1-lam) = lam) :
    lam*e + omega*(lam*e-e) = 0 := by
  linear_combination -e * h

-- Stationary phase composition has an affine fixed point when both maps share it.
theorem phase_two (m n t x : ℝ) :
    t+n*((t+m*(x-t))-t) = t+(n*m)*(x-t) := by ring

-- A contraction converts a residual upper bound into an error upper bound.
theorem residual_bound_real (f : ℝ → ℝ) (x t q : ℝ)
    (hfix : f t = t) (hcontract : |f x-f t| ≤ q*|x-t|) :
    (1-q)*|x-t| ≤ |x-f x| := by
  have htri : |x-t| ≤ |x-f x| + |f x-t| := by
    calc
      |x-t| = |(x-f x)+(f x-t)| := by
        congr 1
        ring
      _ ≤ |x-f x| + |f x-t| := abs_add_le _ _
  rw [hfix] at hcontract
  nlinarith

end LCD
