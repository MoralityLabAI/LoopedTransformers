import Mathlib

/-!
A certificate for the upper bound in the two-topology case of
Banakh et al., Kuratowski monoids of n-topological spaces (arXiv:1508.07703).
Letters act from right to left. Negative letters are dual interiors.
-/
namespace TwoClosures

structure Chain (X : Type*) [PartialOrder X] where
  a : X → X
  b : X → X
  B : X → X
  A : X → X
  c : X → X
  ma : Monotone a
  mb : Monotone b
  mB : Monotone B
  mA : Monotone A
  ia : ∀ x, a (a x) = a x
  ib : ∀ x, b (b x) = b x
  iB : ∀ x, B (B x) = B x
  iA : ∀ x, A (A x) = A x
  raisea : ∀ x, a x ≤ b x
  raiseB : ∀ x, B x ≤ A x
  dela : ∀ x, a x ≤ x
  delb : ∀ x, b x ≤ x
  insB : ∀ x, x ≤ B x
  insA : ∀ x, x ≤ A x
  negA : ∀ x, A (c x) = c (a x)
  negB : ∀ x, B (c x) = c (b x)
  inv : ∀ x, c (c x) = x

variable {X : Type*} [PartialOrder X] (s : Chain X)

inductive Op where
  | coarse | fine | complement

def run : List Op → X → X
  | [], x => x
  | .coarse :: w, x => s.A (run w x)
  | .fine :: w, x => s.B (run w x)
  | .complement :: w, x => s.c (run w x)

section Topology
variable {Y : Type*} {coarse fine : TopologicalSpace Y}

def pair (h : fine ≤ coarse) : Chain (Set Y) where
  a := @interior Y coarse
  b := @interior Y fine
  B := @closure Y fine
  A := @closure Y coarse
  c := fun u => uᶜ
  ma := fun _ _ hu => @interior_mono Y coarse _ _ hu
  mb := fun _ _ hu => @interior_mono Y fine _ _ hu
  mB := fun _ _ hu => @closure_mono Y fine _ _ hu
  mA := fun _ _ hu => @closure_mono Y coarse _ _ hu
  ia := fun u => @interior_interior Y coarse u
  ib := fun u => @interior_interior Y fine u
  iB := fun u => @closure_closure Y fine u
  iA := fun u => @closure_closure Y coarse u
  raisea := fun u => @interior_maximal Y fine _ _ (@interior_subset Y coarse u)
    (h _ (@isOpen_interior Y coarse u))
  raiseB := fun u => @closure_minimal Y fine _ _ (@subset_closure Y coarse u)
    ((@isClosed_closure Y coarse u).mono h)
  dela := fun u => @interior_subset Y coarse u
  delb := fun u => @interior_subset Y fine u
  insB := fun u => @subset_closure Y fine u
  insA := fun u => @subset_closure Y coarse u
  negA := fun u => @closure_compl Y coarse u
  negB := fun u => @closure_compl Y fine u
  inv := fun u => compl_compl u

end Topology
