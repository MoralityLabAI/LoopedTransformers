import Mathlib

open scoped BigOperators
namespace EVALSA13

abbrev F := ZMod 2
abbrev Bits (n : Nat) := Fin n → F

/-- Local projection factors through the compressed state of a predecessor. -/
theorem edge_factor {V : Type*} [AddCommMonoid V] [Module F V]
    {a b c : Nat} (D : V →ₗ[F] Bits a)
    (E : Bits a →ₗ[F] Bits b) (R : Bits b →ₗ[F] Bits c)
    (A : V →ₗ[F] Bits c)
    (h : ∀ x, R (E (D x)) = A x) (x : V) :
    (R.comp E) (D x) = A x := h x

/-- An arbitrary topologically numbered DAG, with heterogeneous compressed
    widths. Raw registers here share an ambient module V. Every declared
    predecessor is earlier, and every compressed edge has a injection factorization.
    The abstract proof does not assume disjoint ancestry. -/
theorem dag_correct {V : Type*} [AddCommMonoid V] [Module F V]
    (w : Nat → Nat) (pred : Nat → Finset Nat)
    (injection : Nat → V) (A : Nat → Nat → V →ₗ[F] V)
    (D : (i : Nat) → V →ₗ[F] Bits (w i))
    (K : (i j : Nat) → Bits (w j) →ₗ[F] Bits (w i))
    (raw : Nat → V) (q : (i : Nat) → Bits (w i))
    (topo : ∀ i j, j ∈ pred i → j < i)
    (compat : ∀ i j, j ∈ pred i → ∀ x, K i j (D j x) = D i (A i j x))
    (hr : ∀ i, raw i = injection i + ∑ j ∈ pred i, A i j (raw j))
    (hq : ∀ i, q i = D i (injection i) + ∑ j ∈ pred i, K i j (q j))
    (i : Nat) : q i = D i (raw i) := by
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    rw [hq i, hr i, map_add, map_sum]
    congr 1
    apply Finset.sum_congr rfl
    intro j hj
    rw [ih j (topo i j hj), compat i j hj]

/-- The output readout may be factored through the node's demanded coordinates. -/
theorem output_correct {V W : Type*} [AddCommMonoid V] [Module F V]
    [AddCommMonoid W] [Module F W] {n : Nat}
    (D : V →ₗ[F] Bits n) (R : Bits n →ₗ[F] W) (O : V →ₗ[F] W)
    (compat : ∀ x, R (D x) = O x)
    (x : V) (q : Bits n) (h : q = D x) :
    R q = O x := by
  rw [h, compat]

/-- Earliest feasible clock schedule is a pointwise lower bound on every
    legal schedule, given an exact next-allowed-tick oracle. Positive duration
    and precedence are already incorporated into next by the premises. -/
theorem schedule_minimal
    (pred : Nat → Finset Nat) (next : Nat → Nat → Nat)
    (earliest actual : Nat → Nat)
    (topo : ∀ i j, j ∈ pred i → j < i)
    (mono : ∀ i, Monotone (next i))
    (he : ∀ i, earliest i = next i (1 + (pred i).sup earliest))
    (ha : ∀ i, next i (1 + (pred i).sup actual) ≤ actual i)
    (i : Nat) : earliest i ≤ actual i := by
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    have hs : (pred i).sup earliest ≤ (pred i).sup actual := by
      apply Finset.sup_le
      intro j hj
      exact le_trans (ih j (topo i j hj)) (Finset.le_sup hj)
    rw [he i]
    exact le_trans (mono i (Nat.add_le_add_left hs 1)) (ha i)

/-- GF(2) repeated-path cancellation, unlike disjoint tree ownership. -/
theorem duplicate_cancel (x : F) : x + x = 0 := by
  have h : (2 : F) = 0 := by decide
  rw [← two_mul, h, zero_mul]

end EVALSA13
#print axioms EVALSA13.edge_factor
#print axioms EVALSA13.dag_correct
#print axioms EVALSA13.output_correct
#print axioms EVALSA13.schedule_minimal
#print axioms EVALSA13.duplicate_cancel
