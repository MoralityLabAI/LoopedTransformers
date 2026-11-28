/-
OLR-09, workstream D. Reciprocal rescaling of BPD factors.

Core Lean 4 only, no Mathlib. Checked with Lean 4.19.0 (commit 6caaee842e94).

The algebra needed is tiny, so it is stated as explicit hypotheses instead of importing an
algebraic hierarchy. `K` is the scalar type of activations, `Y` the output space.
A factorisation has components c, each with an activation functional `v c : X → K`
(a column of V applied to the input) and an output direction `u c : Y` (a row of U).
The site output is an aggregate (the sum) of the per-component contributions
`smul (v c x) (u c)`.

Results
  contrib_rescale        (v·d, d⁻¹·u) has the same contribution as (v, u), component by component.
  output_rescale         Hence every aggregate of contributions, in particular the reconstruction
                         V U and the behavioural output x V U, is unchanged.
  contribution_functional_invariant
                         Any objective term that is a function of the per-component contribution
                         maps is invariant. This is the corrected penalty of Theorem D.2.

What is NOT invariant is the bare activation `v c x`, which the current objective penalises.
The real-analysis part (the penalty is absolutely homogeneous, so its infimum on a scaling
orbit is 0) is stated over ℝ in FactorRescalingMathlib.lean, which was not compiled here.
-/
namespace OLR09.BPD

/-- Scalars acting on outputs, with exactly the laws the argument uses. -/
structure ScaleAlg (K Y : Type) where
  mul  : K → K → K
  one  : K
  smul : K → Y → Y
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_one   : ∀ a, mul a one = a
  smul_smul : ∀ a b y, smul a (smul b y) = smul (mul a b) y

variable {K Y X ι Z : Type} (R : ScaleAlg K Y)

/-- Contribution of one component on input `x`: activation times output direction. -/
def contrib (v : X → K) (u : Y) (x : X) : Y := R.smul (v x) u

/-- Reciprocal rescaling of one component by `d` with right inverse `dinv`. -/
theorem contrib_rescale (v : X → K) (u : Y) (d dinv : K) (hd : R.mul d dinv = R.one) (x : X) :
    contrib R (fun x => R.mul (v x) d) (R.smul dinv u) x = contrib R v u x := by
  unfold contrib
  rw [R.smul_smul, R.mul_assoc, hd, R.mul_one]

/-- The per-component contribution map is invariant as a function. -/
theorem contrib_map_rescale (v : X → K) (u : Y) (d dinv : K) (hd : R.mul d dinv = R.one) :
    contrib R (fun x => R.mul (v x) d) (R.smul dinv u) = contrib R v u :=
  funext (contrib_rescale R v u d dinv hd)

/-- Theorem D.1(a). Reconstruction and behavioural output are invariant under independent
reciprocal rescaling of every component. `agg` is the sum over components; nothing about
it is used. -/
theorem output_rescale (agg : (ι → Y) → Y) (v : ι → X → K) (u : ι → Y) (d dinv : ι → K)
    (hd : ∀ c, R.mul (d c) (dinv c) = R.one) (x : X) :
    agg (fun c => contrib R (fun x => R.mul (v c x) (d c)) (R.smul (dinv c) (u c)) x)
      = agg (fun c => contrib R (v c) (u c) x) := by
  congr 1
  funext c
  exact contrib_rescale R (v c) (u c) (d c) (dinv c) (hd c) x

/-- Theorem D.2(a). Any penalty that is a function of the family of per-component
contribution maps is invariant under reciprocal rescaling. Sparsity, switching and
minimality penalties computed on contributions therefore cannot be gamed by scale. -/
theorem contribution_functional_invariant (Φ : (ι → X → Y) → Z)
    (v : ι → X → K) (u : ι → Y) (d dinv : ι → K) (hd : ∀ c, R.mul (d c) (dinv c) = R.one) :
    Φ (fun c => contrib R (fun x => R.mul (v c x) (d c)) (R.smul (dinv c) (u c)))
      = Φ (fun c => contrib R (v c) (u c)) := by
  congr 1
  funext c
  exact contrib_map_rescale R (v c) (u c) (d c) (dinv c) (hd c)

end OLR09.BPD

#print axioms OLR09.BPD.contrib_rescale
#print axioms OLR09.BPD.output_rescale
#print axioms OLR09.BPD.contribution_functional_invariant
