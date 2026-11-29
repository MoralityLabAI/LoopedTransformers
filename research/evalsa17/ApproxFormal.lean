import Mathlib

namespace EVALSA17

/-- Triangle inequality separates approximation residual from propagated error. -/
theorem one_step (z zp q qp L eps e : ℝ) (g : ℝ → ℝ)
    (hL : 0 ≤ L) (hq : qp = g q)
    (hres : |zp - g z| ≤ eps)
    (hlip : |g z - g q| ≤ L * |z - q|)
    (herr : |z - q| ≤ e) :
    |zp - qp| ≤ L * e + eps := by
  rw [hq]
  calc
    |zp - g q| ≤ |zp - g z| + |g z - g q| := abs_sub_le _ _ _
    _ ≤ eps + L * |z - q| := add_le_add hres hlip
    _ ≤ L * e + eps := by
      have h := mul_le_mul_of_nonneg_left herr hL
      linarith

def budget (L eps : ℕ → ℝ) (e0 : ℝ) : ℕ → ℝ
  | 0 => e0
  | t + 1 => L t * budget L eps e0 t + eps t

/-- The bound is valid for every finite prefix with its declared actions. -/
theorem budget_sound (L eps err : ℕ → ℝ) (e0 : ℝ)
    (h0 : err 0 ≤ e0) (hL : ∀ t, 0 ≤ L t)
    (hstep : ∀ t, err (t + 1) ≤ L t * err t + eps t)
    (t : ℕ) : err t ≤ budget L eps e0 t := by
  induction t with
  | zero => exact h0
  | succ t ih =>
    change err (t + 1) ≤ L t * budget L eps e0 t + eps t
    exact le_trans (hstep t)
      (add_le_add_right (mul_le_mul_of_nonneg_left ih (hL t)) (eps t))

/-- Difference in terminal error envelopes from exchanging adjacent blocks.
    This identity says nothing about their semantic interchangeability. -/
theorem adjacent_order (e La Lb ea eb : ℝ) :
    (Lb * (La * e + ea) + eb) - (La * (Lb * e + eb) + ea) =
      (Lb - 1) * ea - (La - 1) * eb := by
  ring

/-- A positive estimated margin survives a bounded discrepancy. -/
theorem margin_positive (actual estimated delta : ℝ)
    (h : |actual - estimated| ≤ delta) (margin : delta < estimated) :
    0 < actual := by
  have hh := (abs_le.mp h).1
  linarith

/-- Score-gap error uses its own Lipschitz bound, which can be sharper than
    the sum of separate score Lipschitz constants. -/
theorem gap_error (actual exactCode approximate delta eta : ℝ)
    (h1 : |actual - exactCode| ≤ eta)
    (h2 : |exactCode - approximate| ≤ delta) :
    |actual - approximate| ≤ eta + delta :=
  le_trans (abs_sub_le _ _ _) (add_le_add h1 h2)

/-- Every state in a certified interval chooses the same monotone action. -/
theorem interval_decision (choose : ℝ → ℕ) (hm : Monotone choose)
    (lo hi z : ℝ) (hl : lo ≤ z) (hh : z ≤ hi)
    (same : choose lo = choose hi) : choose z = choose lo := by
  apply le_antisymm
  · simpa only [← same] using hm hh
  · exact hm hl

/-- Matched decisions and an invariant relation suffice for every adaptive
    action prefix. The paired update includes any declared exact fallback. -/
def actions {S A : Type*} (choose : S → A) (step : S → A → S) :
    ℕ → S → List A
  | 0, _ => []
  | n + 1, s => choose s :: actions choose step n (step s (choose s))

theorem guarded_trace {S Q A : Type*}
    (choose : S → A) (step : S → A → S)
    (guard : S × Q → A) (update : S × Q → A → S × Q)
    (R : S → Q → Prop)
    (decision : ∀ s q, R s q → guard (s,q) = choose s)
    (nextRaw : ∀ s q a, (update (s,q) a).1 = step s a)
    (preserve : ∀ s q, R s q →
      R (update (s,q) (guard (s,q))).1 (update (s,q) (guard (s,q))).2)
    (n : ℕ) (s : S) (q : Q) (h : R s q) :
    actions guard update n (s,q) = actions choose step n s := by
  induction n generalizing s q with
  | zero => rfl
  | succ n ih =>
    have hd := decision s q h
    have hp := preserve s q h
    let p := update (s,q) (guard (s,q))
    have he : p.1 = step s (choose s) := by
      dsimp [p]
      rw [nextRaw, hd]
    have htail := ih p.1 p.2 hp
    have hpair : (p.1,p.2) = p := Prod.eta _
    rw [hpair, he] at htail
    change guard (s,q) :: actions guard update n p =
      choose s :: actions choose step n (step s (choose s))
    rw [hd, htail]

end EVALSA17
#print axioms EVALSA17.one_step
#print axioms EVALSA17.budget_sound
#print axioms EVALSA17.adjacent_order
#print axioms EVALSA17.margin_positive
#print axioms EVALSA17.gap_error
#print axioms EVALSA17.interval_decision
#print axioms EVALSA17.guarded_trace
