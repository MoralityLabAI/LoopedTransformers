/-
OLR-09, workstream D. Reciprocal rescaling of BPD factors over ℝ.

STATUS: PROPOSED, NOT COMPILED. Mathlib could not be fetched in the review environment.
The statements are the ones proved on paper in section D of the manuscript. Lemma names
follow recent Mathlib and may need adjusting to the pinned revision. The core-Lean file
FactorRescaling.lean proves the algebraic part and was compiled.

Shapes follow bpd_frontier.py: V is d_in × C, U is C × d_out, the reconstructed weight
is (V U)ᵀ and the activations of input row x are x ᵥ* V.
-/
import Mathlib

open Matrix

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] [DecidableEq k]

namespace OLR09.BPD

/-- Theorem D.1(a). The reconstruction is invariant under V ↦ V D, U ↦ D⁻¹ U for every
invertible D, not only diagonal D. -/
theorem recon_invariant (V : Matrix m k ℝ) (U : Matrix k n ℝ) (D : Matrix k k ℝ)
    (hD : IsUnit D.det) : (V * D) * (D⁻¹ * U) = V * U := by
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc D, Matrix.mul_nonsing_inv D hD, Matrix.one_mul]

/-- The behavioural output x V U is invariant for every input row x. -/
theorem behaviour_invariant (x : m → ℝ) (V : Matrix m k ℝ) (U : Matrix k n ℝ)
    (D : Matrix k k ℝ) (hD : IsUnit D.det) :
    x ᵥ* ((V * D) * (D⁻¹ * U)) = x ᵥ* (V * U) := by
  rw [recon_invariant V U D hD]

/-- Theorem D.1(b). Activations are homogeneous of degree one in V. -/
theorem activation_homogeneous (x : m → ℝ) (V : Matrix m k ℝ) (t : ℝ) :
    x ᵥ* (t • V) = t • (x ᵥ* V) := by
  simp [Matrix.vecMul_smul]

/-- The activation penalty of `bpd_frontier.fit_learned_bpd_site`, for T passes of N rows:
P(V) = l1 · mean_c max_t m_{t,c} + sw · mean_{t,c} |m_{t+1,c} − m_{t,c}|,
with m_{t,c} = mean_n |x_{t,n} V|_c. All the argument uses is absolute homogeneity. -/
structure AbsHomogeneous (P : Matrix m k ℝ → ℝ) : Prop where
  nonneg : ∀ V, 0 ≤ P V
  smul   : ∀ (t : ℝ) V, P (t • V) = |t| * P V

/-- Theorem D.1(c). On every scaling orbit the penalty has infimum 0 while the product is
fixed: for every ε > 0 there is t > 0 with P (t • V) < ε and (t • V) (t⁻¹ • U) = V U. -/
theorem penalty_inf_zero (P : Matrix m k ℝ → ℝ) (hP : AbsHomogeneous P)
    (V : Matrix m k ℝ) (U : Matrix k n ℝ) (ε : ℝ) (hε : 0 < ε) :
    ∃ t : ℝ, 0 < t ∧ P (t • V) < ε ∧ (t • V) * (t⁻¹ • U) = V * U := by
  have hnn := hP.nonneg V
  have hpos : 0 < P V + 1 := by linarith
  have ht : 0 < ε / (P V + 1) := div_pos hε hpos
  refine ⟨ε / (P V + 1), ht, ?_, ?_⟩
  · rw [hP.smul, abs_of_pos ht]
    have h1 : P V / (P V + 1) < 1 := (div_lt_one hpos).mpr (by linarith)
    calc ε / (P V + 1) * P V = ε * (P V / (P V + 1)) := by ring
      _ < ε := mul_lt_of_lt_one_right hε h1
  · rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ ht.ne', one_smul]

/-- Theorem D.1(d), ε-form. For any reconstruction loss `Rec` of the product and any
weight lam ≥ 0, the penalised objective can be brought within ε of the unpenalised value
at the same product. So the two objectives have the same infimum, and the penalty selects
nothing among reconstruction minimisers. -/
theorem penalised_within_eps (Rec : Matrix m n ℝ → ℝ) (P : Matrix m k ℝ → ℝ)
    (hP : AbsHomogeneous P) (lam : ℝ) (hlam : 0 ≤ lam)
    (V : Matrix m k ℝ) (U : Matrix k n ℝ) (ε : ℝ) (hε : 0 < ε) :
    ∃ (V' : Matrix m k ℝ) (U' : Matrix k n ℝ),
      V' * U' = V * U ∧ Rec (V' * U') + lam * P V' < Rec (V * U) + ε := by
  have hl : 0 < lam + 1 := by linarith
  obtain ⟨t, _, hPt, hrec⟩ := penalty_inf_zero P hP V U (ε / (lam + 1)) (div_pos hε hl)
  refine ⟨t • V, t⁻¹ • U, hrec, ?_⟩
  rw [hrec]
  have h1 : lam / (lam + 1) < 1 := (div_lt_one hl).mpr (by linarith)
  have h2 : lam * P (t • V) ≤ lam * (ε / (lam + 1)) := mul_le_mul_of_nonneg_left hPt.le hlam
  have h3 : lam * (ε / (lam + 1)) < ε := by
    calc lam * (ε / (lam + 1)) = ε * (lam / (lam + 1)) := by ring
      _ < ε := mul_lt_of_lt_one_right hε h1
  linarith

end OLR09.BPD
