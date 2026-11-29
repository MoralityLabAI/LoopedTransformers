import Mathlib

namespace EVALSA18

/-- Smaller certified input error yields no larger propagated envelope. -/
theorem precision_mono (L eps e e' : ℝ) (hL : 0 ≤ L) (h : e ≤ e') :
    L * e + eps ≤ L * e' + eps := by
  have hm := mul_le_mul_of_nonneg_left h hL
  linarith

/-- Quantization adds its own error to a compressed transition residual. -/
theorem quantization_residual (z g q eps delta : ℝ)
    (hr : |z - g| ≤ eps) (hq : |g - q| ≤ delta) :
    |z - q| ≤ eps + delta :=
  le_trans (abs_sub_le _ _ _) (add_le_add hr hq)

/-- Lower-bound certificate for a path in a finite planning graph.
    Each edge satisfies a Bellman inequality, and the terminal value is zero. -/
theorem bellman_path {S : Type*} (V : S → ℝ)
    (edges : List (S × ℝ × S)) (s g : S)
    (walk : List (S × ℝ × S) → S → S → Prop)
    (nilEnd : ∀ x y, walk [] x y → x = y)
    (consEnd : ∀ e es x y, walk (e :: es) x y →
      e.1 = x ∧ walk es e.2.2 y)
    (edgeBound : ∀ e ∈ edges, V e.1 ≤ e.2.1 + V e.2.2)
    (hw : walk edges s g) :
    V s ≤ (edges.map (fun e => e.2.1)).sum + V g := by
  induction edges generalizing s with
  | nil =>
    have h := nilEnd s g hw
    subst s
    simp
  | cons e es ih =>
    obtain ⟨hs, ht⟩ := consEnd e es s g hw
    have hb := edgeBound e (by simp)
    have htail := ih e.2.2 (by
      intro f hf
      exact edgeBound f (by simp [hf])) ht
    rw [← hs]
    simp only [List.map_cons, List.sum_cons]
    linarith

/-- Before a requirement is revealed, a policy must choose a common prefix.
    The minimum of a weighted sum is bounded below by the weighted sum of
    per-scenario lower bounds (the clairvoyant relaxation). -/
theorem nonanticipative_lower (p a b la lb : ℝ)
    (hp : 0 ≤ p) (hq : p ≤ 1) (ha : la ≤ a) (hb : lb ≤ b) :
    p * la + (1-p) * lb ≤ p * a + (1-p) * b := by
  have h1 := mul_le_mul_of_nonneg_left ha hp
  have h2 := mul_le_mul_of_nonneg_left hb (sub_nonneg.mpr hq)
  linarith

/-- Replaying a deterministic segment after approximating it has no smaller
    cost than executing the same raw segment once, under equal feasibility. -/
theorem replay_cost_dominance (raw approximate fee : ℝ)
    (ha : 0 ≤ approximate) (hf : 0 ≤ fee) :
    raw ≤ approximate + (raw + fee) := by linarith

end EVALSA18
#print axioms EVALSA18.precision_mono
#print axioms EVALSA18.quantization_residual
#print axioms EVALSA18.bellman_path
#print axioms EVALSA18.nonanticipative_lower
#print axioms EVALSA18.replay_cost_dominance
