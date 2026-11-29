import Mathlib

open scoped BigOperators
namespace EVALSA15
abbrev F := ZMod 2
abbrev Bits (n : Nat) := Fin n → F

section Signatures
variable {X U Y : Type*}
  [AddCommGroup X] [Module F X] [AddCommGroup U] [Module F U]
  [AddCommGroup Y] [Module F Y]

/-- Equality of augmented output maps is exactly equality of ordinary
    and intervention responses. No independence of intermediate nodes is assumed. -/
theorem augmented_equivalence
    (A A' : X →ₗ[F] Y) (B B' : U →ₗ[F] Y) :
    (∀ x u, A x + B u = A' x + B' u) ↔
      (∀ x, A x = A' x) ∧ (∀ u, B u = B' u) := by
  constructor
  · intro h
    exact ⟨fun x => by simpa using h x 0, fun u => by simpa using h 0 u⟩
  · rintro ⟨ha, hb⟩ x u
    rw [ha x, hb u]

/-- Once ordinary outputs agree, the intervention discrepancy is
    independent of the ordinary input. -/
theorem discrepancy_independent
    (A A' : X →ₗ[F] Y) (B B' : U →ₗ[F] Y)
    (h : ∀ x, A x = A' x) (x : X) (u : U) :
    (A x + B u = A' x + B' u) ↔ B u = B' u := by
  rw [h x]
  exact add_left_cancel_iff

/-- Restricting the intervention family to any linear embedding
    preserves an already established equivalence. -/
theorem restrict_interventions {W : Type*}
    [AddCommGroup W] [Module F W]
    (A A' : X →ₗ[F] Y) (B B' : U →ₗ[F] Y)
    (J : W →ₗ[F] U)
    (h : ∀ x u, A x + B u = A' x + B' u) :
    ∀ x w, A x + B (J w) = A' x + B' (J w) :=
  fun x w => h x (J w)

end Signatures

/-- The same topological DAG projection invariant needs compatibility only
    on reachable predecessor states. The exogenous arguments may include
    input and intervention coordinates. -/
theorem reachable_dag_correct {V X : Type*} [AddCommMonoid V] [Module F V]
    (w : Nat → Nat) (pred : Nat → Finset Nat)
    (injection : Nat → X → V) (A : Nat → Nat → V →ₗ[F] V)
    (D : (i : Nat) → V →ₗ[F] Bits (w i))
    (K : (i j : Nat) → Bits (w j) →ₗ[F] Bits (w i))
    (raw : Nat → X → V) (q : (i : Nat) → X → Bits (w i))
    (topo : ∀ i j, j ∈ pred i → j < i)
    (compat : ∀ i j, j ∈ pred i → ∀ x,
        K i j (D j (raw j x)) = D i (A i j (raw j x)))
    (hr : ∀ i x, raw i x = injection i x + ∑ j ∈ pred i, A i j (raw j x))
    (hq : ∀ i x, q i x = D i (injection i x) + ∑ j ∈ pred i, K i j (q j x))
    (i : Nat) (x : X) : q i x = D i (raw i x) := by
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    rw [hq i x, hr i x, map_add, map_sum]
    congr 1
    apply Finset.sum_congr rfl
    intro j hj
    rw [ih j (topo i j hj), compat i j hj]

end EVALSA15
#print axioms EVALSA15.augmented_equivalence
#print axioms EVALSA15.discrepancy_independent
#print axioms EVALSA15.restrict_interventions
#print axioms EVALSA15.reachable_dag_correct
