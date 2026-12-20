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


theorem reduce_aa (x : X) : (s.a (s.a x)) = (s.a x) :=
  le_antisymm
    (s.ma (s.dela x))
    (le_of_eq (s.ia x).symm)

theorem reduce_ab (x : X) : (s.a (s.b x)) = (s.a x) :=
  le_antisymm
    (s.ma (s.delb x))
    (le_trans (le_of_eq (s.ia x).symm) (s.ma (s.raisea x)))

theorem reduce_ba (x : X) : (s.b (s.a x)) = (s.a x) :=
  le_antisymm
    (s.delb (s.a x))
    (le_trans (le_of_eq (s.ia x).symm) (s.raisea (s.a x)))

theorem reduce_bb (x : X) : (s.b (s.b x)) = (s.b x) :=
  le_antisymm
    (s.mb (s.delb x))
    (le_of_eq (s.ib x).symm)

theorem reduce_BB (x : X) : (s.B (s.B x)) = (s.B x) :=
  le_antisymm
    (le_of_eq (s.iB x))
    (le_of_eq (s.iB x).symm)

theorem reduce_BA (x : X) : (s.B (s.A x)) = (s.A x) :=
  le_antisymm
    (le_trans (s.raiseB (s.A x)) (le_of_eq (s.iA x)))
    (s.insB (s.A x))

theorem reduce_AB (x : X) : (s.A (s.B x)) = (s.A x) :=
  le_antisymm
    (le_trans (s.mA (s.raiseB x)) (le_of_eq (s.iA x)))
    (s.mA (s.insB x))

theorem reduce_AA (x : X) : (s.A (s.A x)) = (s.A x) :=
  le_antisymm
    (le_of_eq (s.iA x))
    (le_of_eq (s.iA x).symm)

theorem reduce_aBaB (x : X) : (s.a (s.B (s.a (s.B x)))) = (s.a (s.B x)) :=
  le_antisymm
    (le_trans (s.ma (s.mB (s.dela (s.B x)))) (s.ma (le_of_eq (s.iB x))))
    (le_trans (le_of_eq (s.ia (s.B x)).symm) (s.ma (s.insB (s.a (s.B x)))))

theorem reduce_aBaA (x : X) : (s.a (s.B (s.a (s.A x)))) = (s.a (s.A x)) :=
  le_antisymm
    (le_trans (s.ma (s.mB (s.dela (s.A x)))) (le_trans (s.ma (s.raiseB (s.A x))) (s.ma (le_of_eq (s.iA x)))))
    (le_trans (le_of_eq (s.ia (s.A x)).symm) (s.ma (s.insB (s.a (s.A x)))))

theorem reduce_aBbB (x : X) : (s.a (s.B (s.b (s.B x)))) = (s.a (s.B x)) :=
  le_antisymm
    (le_trans (s.ma (s.mB (s.delb (s.B x)))) (s.ma (le_of_eq (s.iB x))))
    (le_trans (le_of_eq (s.ia (s.B x)).symm) (le_trans (s.ma (s.raisea (s.B x))) (s.ma (s.insB (s.b (s.B x))))))

theorem reduce_aBbA (x : X) : (s.a (s.B (s.b (s.A x)))) = (s.a (s.A x)) :=
  le_antisymm
    (le_trans (s.ma (s.raiseB (s.b (s.A x)))) (le_trans (s.ma (s.mA (s.delb (s.A x)))) (s.ma (le_of_eq (s.iA x)))))
    (le_trans (le_of_eq (s.ia (s.A x)).symm) (le_trans (s.ma (s.raisea (s.A x))) (s.ma (s.insB (s.b (s.A x))))))

theorem reduce_aAaA (x : X) : (s.a (s.A (s.a (s.A x)))) = (s.a (s.A x)) :=
  le_antisymm
    (le_trans (s.ma (s.mA (s.dela (s.A x)))) (s.ma (le_of_eq (s.iA x))))
    (le_trans (le_of_eq (s.ia (s.A x)).symm) (s.ma (s.insA (s.a (s.A x)))))

theorem reduce_aAbA (x : X) : (s.a (s.A (s.b (s.A x)))) = (s.a (s.A x)) :=
  le_antisymm
    (le_trans (s.ma (s.mA (s.delb (s.A x)))) (s.ma (le_of_eq (s.iA x))))
    (le_trans (le_of_eq (s.ia (s.A x)).symm) (le_trans (s.ma (s.raisea (s.A x))) (s.ma (s.insA (s.b (s.A x))))))

theorem reduce_bBbB (x : X) : (s.b (s.B (s.b (s.B x)))) = (s.b (s.B x)) :=
  le_antisymm
    (le_trans (s.mb (s.mB (s.delb (s.B x)))) (s.mb (le_of_eq (s.iB x))))
    (le_trans (le_of_eq (s.ib (s.B x)).symm) (s.mb (s.insB (s.b (s.B x)))))

theorem reduce_bBbA (x : X) : (s.b (s.B (s.b (s.A x)))) = (s.b (s.A x)) :=
  le_antisymm
    (le_trans (s.mb (s.mB (s.delb (s.A x)))) (le_trans (s.mb (s.raiseB (s.A x))) (s.mb (le_of_eq (s.iA x)))))
    (le_trans (le_of_eq (s.ib (s.A x)).symm) (s.mb (s.insB (s.b (s.A x)))))

theorem reduce_bAbA (x : X) : (s.b (s.A (s.b (s.A x)))) = (s.b (s.A x)) :=
  le_antisymm
    (le_trans (s.mb (s.mA (s.delb (s.A x)))) (s.mb (le_of_eq (s.iA x))))
    (le_trans (le_of_eq (s.ib (s.A x)).symm) (s.mb (s.insA (s.b (s.A x)))))

theorem reduce_BaBa (x : X) : (s.B (s.a (s.B (s.a x)))) = (s.B (s.a x)) :=
  le_antisymm
    (le_trans (s.mB (s.dela (s.B (s.a x)))) (le_of_eq (s.iB (s.a x))))
    (le_trans (s.mB (le_of_eq (s.ia x).symm)) (s.mB (s.ma (s.insB (s.a x)))))

theorem reduce_BbBa (x : X) : (s.B (s.b (s.B (s.a x)))) = (s.B (s.a x)) :=
  le_antisymm
    (le_trans (s.mB (s.delb (s.B (s.a x)))) (le_of_eq (s.iB (s.a x))))
    (le_trans (s.mB (le_of_eq (s.ia x).symm)) (le_trans (s.mB (s.raisea (s.a x))) (s.mB (s.mb (s.insB (s.a x))))))

theorem reduce_BbBb (x : X) : (s.B (s.b (s.B (s.b x)))) = (s.B (s.b x)) :=
  le_antisymm
    (le_trans (s.mB (s.delb (s.B (s.b x)))) (le_of_eq (s.iB (s.b x))))
    (le_trans (s.mB (le_of_eq (s.ib x).symm)) (s.mB (s.mb (s.insB (s.b x)))))

theorem reduce_AaBa (x : X) : (s.A (s.a (s.B (s.a x)))) = (s.A (s.a x)) :=
  le_antisymm
    (le_trans (s.mA (s.dela (s.B (s.a x)))) (le_trans (s.mA (s.raiseB (s.a x))) (le_of_eq (s.iA (s.a x)))))
    (le_trans (s.mA (le_of_eq (s.ia x).symm)) (s.mA (s.ma (s.insB (s.a x)))))

theorem reduce_AaAa (x : X) : (s.A (s.a (s.A (s.a x)))) = (s.A (s.a x)) :=
  le_antisymm
    (le_trans (s.mA (s.dela (s.A (s.a x)))) (le_of_eq (s.iA (s.a x))))
    (le_trans (s.mA (le_of_eq (s.ia x).symm)) (s.mA (s.ma (s.insA (s.a x)))))

theorem reduce_AbBa (x : X) : (s.A (s.b (s.B (s.a x)))) = (s.A (s.a x)) :=
  le_antisymm
    (le_trans (s.mA (s.delb (s.B (s.a x)))) (le_trans (s.mA (s.raiseB (s.a x))) (le_of_eq (s.iA (s.a x)))))
    (le_trans (s.mA (le_of_eq (s.ia x).symm)) (le_trans (s.mA (s.raisea (s.a x))) (s.mA (s.mb (s.insB (s.a x))))))

theorem reduce_AbBb (x : X) : (s.A (s.b (s.B (s.b x)))) = (s.A (s.b x)) :=
  le_antisymm
    (le_trans (s.mA (s.delb (s.B (s.b x)))) (le_trans (s.mA (s.raiseB (s.b x))) (le_of_eq (s.iA (s.b x)))))
    (le_trans (s.mA (le_of_eq (s.ib x).symm)) (s.mA (s.mb (s.insB (s.b x)))))

theorem reduce_AbAa (x : X) : (s.A (s.b (s.A (s.a x)))) = (s.A (s.a x)) :=
  le_antisymm
    (le_trans (s.mA (s.delb (s.A (s.a x)))) (le_of_eq (s.iA (s.a x))))
    (le_trans (s.mA (le_of_eq (s.ia x).symm)) (le_trans (s.mA (s.raisea (s.a x))) (s.mA (s.mb (s.insA (s.a x))))))

theorem reduce_AbAb (x : X) : (s.A (s.b (s.A (s.b x)))) = (s.A (s.b x)) :=
  le_antisymm
    (le_trans (s.mA (s.delb (s.A (s.b x)))) (le_of_eq (s.iA (s.b x))))
    (le_trans (s.mA (le_of_eq (s.ib x).symm)) (s.mA (s.mb (s.insA (s.b x)))))

inductive Slot where
  | q0 | q1 | q2 | q3 | q4 | q5 | q6 | q7 | q8 | q9 | q10 | q11 | q12 | q13 | q14 | q15 | q16 | q17 | q18 | q19 | q20 | q21 | q22 | q23 | q24 | q25 | q26 | q27 | q28 | q29 | q30 | q31 | q32 | q33 | q34 | q35 | q36 | q37 | q38 | q39 | q40 | q41 | q42 | q43 | q44 | q45 | q46 | q47 | q48 | q49 | q50 | q51 | q52 | q53 | q54 | q55 | q56 | q57 | q58 | q59 | q60 | q61 | q62
  deriving DecidableEq

set_option maxHeartbeats 2000000 in
instance : Fintype Slot :=
  Fintype.ofList [.q0, .q1, .q2, .q3, .q4, .q5, .q6, .q7, .q8, .q9, .q10, .q11, .q12, .q13, .q14, .q15, .q16, .q17, .q18, .q19, .q20, .q21, .q22, .q23, .q24, .q25, .q26, .q27, .q28, .q29, .q30, .q31, .q32, .q33, .q34, .q35, .q36, .q37, .q38, .q39, .q40, .q41, .q42, .q43, .q44, .q45, .q46, .q47, .q48, .q49, .q50, .q51, .q52, .q53, .q54, .q55, .q56, .q57, .q58, .q59, .q60, .q61, .q62] (by intro i; cases i <;> decide)

def state : Slot → X → X
  | .q0, x => x
  | .q1, x => (s.a x)
  | .q2, x => (s.b x)
  | .q3, x => (s.B x)
  | .q4, x => (s.A x)
  | .q5, x => (s.B (s.a x))
  | .q6, x => (s.A (s.a x))
  | .q7, x => (s.B (s.b x))
  | .q8, x => (s.A (s.b x))
  | .q9, x => (s.a (s.B x))
  | .q10, x => (s.b (s.B x))
  | .q11, x => (s.a (s.A x))
  | .q12, x => (s.b (s.A x))
  | .q13, x => (s.a (s.B (s.a x)))
  | .q14, x => (s.b (s.B (s.a x)))
  | .q15, x => (s.a (s.A (s.a x)))
  | .q16, x => (s.b (s.A (s.a x)))
  | .q17, x => (s.a (s.B (s.b x)))
  | .q18, x => (s.b (s.B (s.b x)))
  | .q19, x => (s.a (s.A (s.b x)))
  | .q20, x => (s.b (s.A (s.b x)))
  | .q21, x => (s.B (s.a (s.B x)))
  | .q22, x => (s.A (s.a (s.B x)))
  | .q23, x => (s.B (s.b (s.B x)))
  | .q24, x => (s.A (s.b (s.B x)))
  | .q25, x => (s.B (s.a (s.A x)))
  | .q26, x => (s.A (s.a (s.A x)))
  | .q27, x => (s.B (s.b (s.A x)))
  | .q28, x => (s.A (s.b (s.A x)))
  | .q29, x => (s.B (s.a (s.A (s.a x))))
  | .q30, x => (s.B (s.b (s.A (s.a x))))
  | .q31, x => (s.B (s.a (s.B (s.b x))))
  | .q32, x => (s.A (s.a (s.B (s.b x))))
  | .q33, x => (s.B (s.a (s.A (s.b x))))
  | .q34, x => (s.A (s.a (s.A (s.b x))))
  | .q35, x => (s.B (s.b (s.A (s.b x))))
  | .q36, x => (s.b (s.B (s.a (s.B x))))
  | .q37, x => (s.a (s.A (s.a (s.B x))))
  | .q38, x => (s.b (s.A (s.a (s.B x))))
  | .q39, x => (s.a (s.A (s.b (s.B x))))
  | .q40, x => (s.b (s.A (s.b (s.B x))))
  | .q41, x => (s.b (s.B (s.a (s.A x))))
  | .q42, x => (s.b (s.A (s.a (s.A x))))
  | .q43, x => (s.b (s.B (s.a (s.A (s.a x)))))
  | .q44, x => (s.b (s.B (s.a (s.B (s.b x)))))
  | .q45, x => (s.a (s.A (s.a (s.B (s.b x)))))
  | .q46, x => (s.b (s.A (s.a (s.B (s.b x)))))
  | .q47, x => (s.b (s.B (s.a (s.A (s.b x)))))
  | .q48, x => (s.b (s.A (s.a (s.A (s.b x)))))
  | .q49, x => (s.B (s.a (s.A (s.a (s.B x)))))
  | .q50, x => (s.B (s.b (s.A (s.a (s.B x)))))
  | .q51, x => (s.B (s.a (s.A (s.b (s.B x)))))
  | .q52, x => (s.A (s.a (s.A (s.b (s.B x)))))
  | .q53, x => (s.B (s.b (s.A (s.b (s.B x)))))
  | .q54, x => (s.B (s.b (s.A (s.a (s.A x)))))
  | .q55, x => (s.B (s.a (s.A (s.a (s.B (s.b x))))))
  | .q56, x => (s.B (s.b (s.A (s.a (s.B (s.b x))))))
  | .q57, x => (s.B (s.b (s.A (s.a (s.A (s.b x))))))
  | .q58, x => (s.b (s.B (s.a (s.A (s.a (s.B x))))))
  | .q59, x => (s.b (s.B (s.a (s.A (s.b (s.B x))))))
  | .q60, x => (s.b (s.A (s.a (s.A (s.b (s.B x))))))
  | .q61, x => (s.b (s.B (s.a (s.A (s.a (s.B (s.b x)))))))
  | .q62, x => (s.B (s.b (s.A (s.a (s.A (s.b (s.B x)))))))

set_option maxHeartbeats 2000000 in
theorem slots : Fintype.card Slot = 63 := by decide

def goa : Slot → Slot
  | .q0 => .q1
  | .q1 => .q1
  | .q2 => .q1
  | .q3 => .q9
  | .q4 => .q11
  | .q5 => .q13
  | .q6 => .q15
  | .q7 => .q17
  | .q8 => .q19
  | .q9 => .q9
  | .q10 => .q9
  | .q11 => .q11
  | .q12 => .q11
  | .q13 => .q13
  | .q14 => .q13
  | .q15 => .q15
  | .q16 => .q15
  | .q17 => .q17
  | .q18 => .q17
  | .q19 => .q19
  | .q20 => .q19
  | .q21 => .q9
  | .q22 => .q37
  | .q23 => .q9
  | .q24 => .q39
  | .q25 => .q11
  | .q26 => .q11
  | .q27 => .q11
  | .q28 => .q11
  | .q29 => .q15
  | .q30 => .q15
  | .q31 => .q17
  | .q32 => .q45
  | .q33 => .q19
  | .q34 => .q19
  | .q35 => .q19
  | .q36 => .q9
  | .q37 => .q37
  | .q38 => .q37
  | .q39 => .q39
  | .q40 => .q39
  | .q41 => .q11
  | .q42 => .q11
  | .q43 => .q15
  | .q44 => .q17
  | .q45 => .q45
  | .q46 => .q45
  | .q47 => .q19
  | .q48 => .q19
  | .q49 => .q37
  | .q50 => .q37
  | .q51 => .q39
  | .q52 => .q39
  | .q53 => .q39
  | .q54 => .q11
  | .q55 => .q45
  | .q56 => .q45
  | .q57 => .q19
  | .q58 => .q37
  | .q59 => .q39
  | .q60 => .q39
  | .q61 => .q45
  | .q62 => .q39

set_option maxHeartbeats 4000000 in
theorem closeda (i : Slot) : ∀ x, s.a (state s i x) = state s (goa i) x := by
  cases i with
  | q0 => exact fun x => rfl
  | q1 => exact fun x => reduce_aa s x
  | q2 => exact fun x => reduce_ab s x
  | q3 => exact fun x => rfl
  | q4 => exact fun x => rfl
  | q5 => exact fun x => rfl
  | q6 => exact fun x => rfl
  | q7 => exact fun x => rfl
  | q8 => exact fun x => rfl
  | q9 => exact fun x => reduce_aa s (s.B x)
  | q10 => exact fun x => reduce_ab s (s.B x)
  | q11 => exact fun x => reduce_aa s (s.A x)
  | q12 => exact fun x => reduce_ab s (s.A x)
  | q13 => exact fun x => reduce_aa s (s.B (s.a x))
  | q14 => exact fun x => reduce_ab s (s.B (s.a x))
  | q15 => exact fun x => reduce_aa s (s.A (s.a x))
  | q16 => exact fun x => reduce_ab s (s.A (s.a x))
  | q17 => exact fun x => reduce_aa s (s.B (s.b x))
  | q18 => exact fun x => reduce_ab s (s.B (s.b x))
  | q19 => exact fun x => reduce_aa s (s.A (s.b x))
  | q20 => exact fun x => reduce_ab s (s.A (s.b x))
  | q21 => exact fun x => reduce_aBaB s x
  | q22 => exact fun x => rfl
  | q23 => exact fun x => reduce_aBbB s x
  | q24 => exact fun x => rfl
  | q25 => exact fun x => reduce_aBaA s x
  | q26 => exact fun x => reduce_aAaA s x
  | q27 => exact fun x => reduce_aBbA s x
  | q28 => exact fun x => reduce_aAbA s x
  | q29 => exact fun x => reduce_aBaA s (s.a x)
  | q30 => exact fun x => reduce_aBbA s (s.a x)
  | q31 => exact fun x => reduce_aBaB s (s.b x)
  | q32 => exact fun x => rfl
  | q33 => exact fun x => reduce_aBaA s (s.b x)
  | q34 => exact fun x => reduce_aAaA s (s.b x)
  | q35 => exact fun x => reduce_aBbA s (s.b x)
  | q36 => exact fun x => Eq.trans (reduce_ab s (s.B (s.a (s.B x)))) (reduce_aBaB s x)
  | q37 => exact fun x => reduce_aa s (s.A (s.a (s.B x)))
  | q38 => exact fun x => reduce_ab s (s.A (s.a (s.B x)))
  | q39 => exact fun x => reduce_aa s (s.A (s.b (s.B x)))
  | q40 => exact fun x => reduce_ab s (s.A (s.b (s.B x)))
  | q41 => exact fun x => Eq.trans (reduce_ab s (s.B (s.a (s.A x)))) (reduce_aBaA s x)
  | q42 => exact fun x => Eq.trans (reduce_ab s (s.A (s.a (s.A x)))) (reduce_aAaA s x)
  | q43 => exact fun x => Eq.trans (reduce_ab s (s.B (s.a (s.A (s.a x))))) (reduce_aBaA s (s.a x))
  | q44 => exact fun x => Eq.trans (reduce_ab s (s.B (s.a (s.B (s.b x))))) (reduce_aBaB s (s.b x))
  | q45 => exact fun x => reduce_aa s (s.A (s.a (s.B (s.b x))))
  | q46 => exact fun x => reduce_ab s (s.A (s.a (s.B (s.b x))))
  | q47 => exact fun x => Eq.trans (reduce_ab s (s.B (s.a (s.A (s.b x))))) (reduce_aBaA s (s.b x))
  | q48 => exact fun x => Eq.trans (reduce_ab s (s.A (s.a (s.A (s.b x))))) (reduce_aAaA s (s.b x))
  | q49 => exact fun x => reduce_aBaA s (s.a (s.B x))
  | q50 => exact fun x => reduce_aBbA s (s.a (s.B x))
  | q51 => exact fun x => reduce_aBaA s (s.b (s.B x))
  | q52 => exact fun x => reduce_aAaA s (s.b (s.B x))
  | q53 => exact fun x => reduce_aBbA s (s.b (s.B x))
  | q54 => exact fun x => Eq.trans (reduce_aBbA s (s.a (s.A x))) (reduce_aAaA s x)
  | q55 => exact fun x => reduce_aBaA s (s.a (s.B (s.b x)))
  | q56 => exact fun x => reduce_aBbA s (s.a (s.B (s.b x)))
  | q57 => exact fun x => Eq.trans (reduce_aBbA s (s.a (s.A (s.b x)))) (reduce_aAaA s (s.b x))
  | q58 => exact fun x => Eq.trans (reduce_ab s (s.B (s.a (s.A (s.a (s.B x)))))) (reduce_aBaA s (s.a (s.B x)))
  | q59 => exact fun x => Eq.trans (reduce_ab s (s.B (s.a (s.A (s.b (s.B x)))))) (reduce_aBaA s (s.b (s.B x)))
  | q60 => exact fun x => Eq.trans (reduce_ab s (s.A (s.a (s.A (s.b (s.B x)))))) (reduce_aAaA s (s.b (s.B x)))
  | q61 => exact fun x => Eq.trans (reduce_ab s (s.B (s.a (s.A (s.a (s.B (s.b x))))))) (reduce_aBaA s (s.a (s.B (s.b x))))
  | q62 => exact fun x => Eq.trans (reduce_aBbA s (s.a (s.A (s.b (s.B x))))) (reduce_aAaA s (s.b (s.B x)))

def gob : Slot → Slot
  | .q0 => .q2
  | .q1 => .q1
  | .q2 => .q2
  | .q3 => .q10
  | .q4 => .q12
  | .q5 => .q14
  | .q6 => .q16
  | .q7 => .q18
  | .q8 => .q20
  | .q9 => .q9
  | .q10 => .q10
  | .q11 => .q11
  | .q12 => .q12
  | .q13 => .q13
  | .q14 => .q14
  | .q15 => .q15
  | .q16 => .q16
  | .q17 => .q17
  | .q18 => .q18
  | .q19 => .q19
  | .q20 => .q20
  | .q21 => .q36
  | .q22 => .q38
  | .q23 => .q10
  | .q24 => .q40
  | .q25 => .q41
  | .q26 => .q42
  | .q27 => .q12
  | .q28 => .q12
  | .q29 => .q43
  | .q30 => .q16
  | .q31 => .q44
  | .q32 => .q46
  | .q33 => .q47
  | .q34 => .q48
  | .q35 => .q20
  | .q36 => .q36
  | .q37 => .q37
  | .q38 => .q38
  | .q39 => .q39
  | .q40 => .q40
  | .q41 => .q41
  | .q42 => .q42
  | .q43 => .q43
  | .q44 => .q44
  | .q45 => .q45
  | .q46 => .q46
  | .q47 => .q47
  | .q48 => .q48
  | .q49 => .q58
  | .q50 => .q38
  | .q51 => .q59
  | .q52 => .q60
  | .q53 => .q40
  | .q54 => .q42
  | .q55 => .q61
  | .q56 => .q46
  | .q57 => .q48
  | .q58 => .q58
  | .q59 => .q59
  | .q60 => .q60
  | .q61 => .q61
  | .q62 => .q60

set_option maxHeartbeats 4000000 in
theorem closedb (i : Slot) : ∀ x, s.b (state s i x) = state s (gob i) x := by
  cases i with
  | q0 => exact fun x => rfl
  | q1 => exact fun x => reduce_ba s x
  | q2 => exact fun x => reduce_bb s x
  | q3 => exact fun x => rfl
  | q4 => exact fun x => rfl
  | q5 => exact fun x => rfl
  | q6 => exact fun x => rfl
  | q7 => exact fun x => rfl
  | q8 => exact fun x => rfl
  | q9 => exact fun x => reduce_ba s (s.B x)
  | q10 => exact fun x => reduce_bb s (s.B x)
  | q11 => exact fun x => reduce_ba s (s.A x)
  | q12 => exact fun x => reduce_bb s (s.A x)
  | q13 => exact fun x => reduce_ba s (s.B (s.a x))
  | q14 => exact fun x => reduce_bb s (s.B (s.a x))
  | q15 => exact fun x => reduce_ba s (s.A (s.a x))
  | q16 => exact fun x => reduce_bb s (s.A (s.a x))
  | q17 => exact fun x => reduce_ba s (s.B (s.b x))
  | q18 => exact fun x => reduce_bb s (s.B (s.b x))
  | q19 => exact fun x => reduce_ba s (s.A (s.b x))
  | q20 => exact fun x => reduce_bb s (s.A (s.b x))
  | q21 => exact fun x => rfl
  | q22 => exact fun x => rfl
  | q23 => exact fun x => reduce_bBbB s x
  | q24 => exact fun x => rfl
  | q25 => exact fun x => rfl
  | q26 => exact fun x => rfl
  | q27 => exact fun x => reduce_bBbA s x
  | q28 => exact fun x => reduce_bAbA s x
  | q29 => exact fun x => rfl
  | q30 => exact fun x => reduce_bBbA s (s.a x)
  | q31 => exact fun x => rfl
  | q32 => exact fun x => rfl
  | q33 => exact fun x => rfl
  | q34 => exact fun x => rfl
  | q35 => exact fun x => reduce_bBbA s (s.b x)
  | q36 => exact fun x => reduce_bb s (s.B (s.a (s.B x)))
  | q37 => exact fun x => reduce_ba s (s.A (s.a (s.B x)))
  | q38 => exact fun x => reduce_bb s (s.A (s.a (s.B x)))
  | q39 => exact fun x => reduce_ba s (s.A (s.b (s.B x)))
  | q40 => exact fun x => reduce_bb s (s.A (s.b (s.B x)))
  | q41 => exact fun x => reduce_bb s (s.B (s.a (s.A x)))
  | q42 => exact fun x => reduce_bb s (s.A (s.a (s.A x)))
  | q43 => exact fun x => reduce_bb s (s.B (s.a (s.A (s.a x))))
  | q44 => exact fun x => reduce_bb s (s.B (s.a (s.B (s.b x))))
  | q45 => exact fun x => reduce_ba s (s.A (s.a (s.B (s.b x))))
  | q46 => exact fun x => reduce_bb s (s.A (s.a (s.B (s.b x))))
  | q47 => exact fun x => reduce_bb s (s.B (s.a (s.A (s.b x))))
  | q48 => exact fun x => reduce_bb s (s.A (s.a (s.A (s.b x))))
  | q49 => exact fun x => rfl
  | q50 => exact fun x => reduce_bBbA s (s.a (s.B x))
  | q51 => exact fun x => rfl
  | q52 => exact fun x => rfl
  | q53 => exact fun x => reduce_bBbA s (s.b (s.B x))
  | q54 => exact fun x => reduce_bBbA s (s.a (s.A x))
  | q55 => exact fun x => rfl
  | q56 => exact fun x => reduce_bBbA s (s.a (s.B (s.b x)))
  | q57 => exact fun x => reduce_bBbA s (s.a (s.A (s.b x)))
  | q58 => exact fun x => reduce_bb s (s.B (s.a (s.A (s.a (s.B x)))))
  | q59 => exact fun x => reduce_bb s (s.B (s.a (s.A (s.b (s.B x)))))
  | q60 => exact fun x => reduce_bb s (s.A (s.a (s.A (s.b (s.B x)))))
  | q61 => exact fun x => reduce_bb s (s.B (s.a (s.A (s.a (s.B (s.b x))))))
  | q62 => exact fun x => reduce_bBbA s (s.a (s.A (s.b (s.B x))))

def goB : Slot → Slot
  | .q0 => .q3
  | .q1 => .q5
  | .q2 => .q7
  | .q3 => .q3
  | .q4 => .q4
  | .q5 => .q5
  | .q6 => .q6
  | .q7 => .q7
  | .q8 => .q8
  | .q9 => .q21
  | .q10 => .q23
  | .q11 => .q25
  | .q12 => .q27
  | .q13 => .q5
  | .q14 => .q5
  | .q15 => .q29
  | .q16 => .q30
  | .q17 => .q31
  | .q18 => .q7
  | .q19 => .q33
  | .q20 => .q35
  | .q21 => .q21
  | .q22 => .q22
  | .q23 => .q23
  | .q24 => .q24
  | .q25 => .q25
  | .q26 => .q26
  | .q27 => .q27
  | .q28 => .q28
  | .q29 => .q29
  | .q30 => .q30
  | .q31 => .q31
  | .q32 => .q32
  | .q33 => .q33
  | .q34 => .q34
  | .q35 => .q35
  | .q36 => .q21
  | .q37 => .q49
  | .q38 => .q50
  | .q39 => .q51
  | .q40 => .q53
  | .q41 => .q25
  | .q42 => .q54
  | .q43 => .q29
  | .q44 => .q31
  | .q45 => .q55
  | .q46 => .q56
  | .q47 => .q33
  | .q48 => .q57
  | .q49 => .q49
  | .q50 => .q50
  | .q51 => .q51
  | .q52 => .q52
  | .q53 => .q53
  | .q54 => .q54
  | .q55 => .q55
  | .q56 => .q56
  | .q57 => .q57
  | .q58 => .q49
  | .q59 => .q51
  | .q60 => .q62
  | .q61 => .q55
  | .q62 => .q62

set_option maxHeartbeats 4000000 in
theorem closedB (i : Slot) : ∀ x, s.B (state s i x) = state s (goB i) x := by
  cases i with
  | q0 => exact fun x => rfl
  | q1 => exact fun x => rfl
  | q2 => exact fun x => rfl
  | q3 => exact fun x => reduce_BB s x
  | q4 => exact fun x => reduce_BA s x
  | q5 => exact fun x => reduce_BB s (s.a x)
  | q6 => exact fun x => reduce_BA s (s.a x)
  | q7 => exact fun x => reduce_BB s (s.b x)
  | q8 => exact fun x => reduce_BA s (s.b x)
  | q9 => exact fun x => rfl
  | q10 => exact fun x => rfl
  | q11 => exact fun x => rfl
  | q12 => exact fun x => rfl
  | q13 => exact fun x => reduce_BaBa s x
  | q14 => exact fun x => reduce_BbBa s x
  | q15 => exact fun x => rfl
  | q16 => exact fun x => rfl
  | q17 => exact fun x => rfl
  | q18 => exact fun x => reduce_BbBb s x
  | q19 => exact fun x => rfl
  | q20 => exact fun x => rfl
  | q21 => exact fun x => reduce_BB s (s.a (s.B x))
  | q22 => exact fun x => reduce_BA s (s.a (s.B x))
  | q23 => exact fun x => reduce_BB s (s.b (s.B x))
  | q24 => exact fun x => reduce_BA s (s.b (s.B x))
  | q25 => exact fun x => reduce_BB s (s.a (s.A x))
  | q26 => exact fun x => reduce_BA s (s.a (s.A x))
  | q27 => exact fun x => reduce_BB s (s.b (s.A x))
  | q28 => exact fun x => reduce_BA s (s.b (s.A x))
  | q29 => exact fun x => reduce_BB s (s.a (s.A (s.a x)))
  | q30 => exact fun x => reduce_BB s (s.b (s.A (s.a x)))
  | q31 => exact fun x => reduce_BB s (s.a (s.B (s.b x)))
  | q32 => exact fun x => reduce_BA s (s.a (s.B (s.b x)))
  | q33 => exact fun x => reduce_BB s (s.a (s.A (s.b x)))
  | q34 => exact fun x => reduce_BA s (s.a (s.A (s.b x)))
  | q35 => exact fun x => reduce_BB s (s.b (s.A (s.b x)))
  | q36 => exact fun x => reduce_BbBa s (s.B x)
  | q37 => exact fun x => rfl
  | q38 => exact fun x => rfl
  | q39 => exact fun x => rfl
  | q40 => exact fun x => rfl
  | q41 => exact fun x => reduce_BbBa s (s.A x)
  | q42 => exact fun x => rfl
  | q43 => exact fun x => reduce_BbBa s (s.A (s.a x))
  | q44 => exact fun x => reduce_BbBa s (s.B (s.b x))
  | q45 => exact fun x => rfl
  | q46 => exact fun x => rfl
  | q47 => exact fun x => reduce_BbBa s (s.A (s.b x))
  | q48 => exact fun x => rfl
  | q49 => exact fun x => reduce_BB s (s.a (s.A (s.a (s.B x))))
  | q50 => exact fun x => reduce_BB s (s.b (s.A (s.a (s.B x))))
  | q51 => exact fun x => reduce_BB s (s.a (s.A (s.b (s.B x))))
  | q52 => exact fun x => reduce_BA s (s.a (s.A (s.b (s.B x))))
  | q53 => exact fun x => reduce_BB s (s.b (s.A (s.b (s.B x))))
  | q54 => exact fun x => reduce_BB s (s.b (s.A (s.a (s.A x))))
  | q55 => exact fun x => reduce_BB s (s.a (s.A (s.a (s.B (s.b x)))))
  | q56 => exact fun x => reduce_BB s (s.b (s.A (s.a (s.B (s.b x)))))
  | q57 => exact fun x => reduce_BB s (s.b (s.A (s.a (s.A (s.b x)))))
  | q58 => exact fun x => reduce_BbBa s (s.A (s.a (s.B x)))
  | q59 => exact fun x => reduce_BbBa s (s.A (s.b (s.B x)))
  | q60 => exact fun x => rfl
  | q61 => exact fun x => reduce_BbBa s (s.A (s.a (s.B (s.b x))))
  | q62 => exact fun x => reduce_BB s (s.b (s.A (s.a (s.A (s.b (s.B x))))))

def goA : Slot → Slot
  | .q0 => .q4
  | .q1 => .q6
  | .q2 => .q8
  | .q3 => .q4
  | .q4 => .q4
  | .q5 => .q6
  | .q6 => .q6
  | .q7 => .q8
  | .q8 => .q8
  | .q9 => .q22
  | .q10 => .q24
  | .q11 => .q26
  | .q12 => .q28
  | .q13 => .q6
  | .q14 => .q6
  | .q15 => .q6
  | .q16 => .q6
  | .q17 => .q32
  | .q18 => .q8
  | .q19 => .q34
  | .q20 => .q8
  | .q21 => .q22
  | .q22 => .q22
  | .q23 => .q24
  | .q24 => .q24
  | .q25 => .q26
  | .q26 => .q26
  | .q27 => .q28
  | .q28 => .q28
  | .q29 => .q6
  | .q30 => .q6
  | .q31 => .q32
  | .q32 => .q32
  | .q33 => .q34
  | .q34 => .q34
  | .q35 => .q8
  | .q36 => .q22
  | .q37 => .q22
  | .q38 => .q22
  | .q39 => .q52
  | .q40 => .q24
  | .q41 => .q26
  | .q42 => .q26
  | .q43 => .q6
  | .q44 => .q32
  | .q45 => .q32
  | .q46 => .q32
  | .q47 => .q34
  | .q48 => .q34
  | .q49 => .q22
  | .q50 => .q22
  | .q51 => .q52
  | .q52 => .q52
  | .q53 => .q24
  | .q54 => .q26
  | .q55 => .q32
  | .q56 => .q32
  | .q57 => .q34
  | .q58 => .q22
  | .q59 => .q52
  | .q60 => .q52
  | .q61 => .q32
  | .q62 => .q52

set_option maxHeartbeats 4000000 in
theorem closedA (i : Slot) : ∀ x, s.A (state s i x) = state s (goA i) x := by
  cases i with
  | q0 => exact fun x => rfl
  | q1 => exact fun x => rfl
  | q2 => exact fun x => rfl
  | q3 => exact fun x => reduce_AB s x
  | q4 => exact fun x => reduce_AA s x
  | q5 => exact fun x => reduce_AB s (s.a x)
  | q6 => exact fun x => reduce_AA s (s.a x)
  | q7 => exact fun x => reduce_AB s (s.b x)
  | q8 => exact fun x => reduce_AA s (s.b x)
  | q9 => exact fun x => rfl
  | q10 => exact fun x => rfl
  | q11 => exact fun x => rfl
  | q12 => exact fun x => rfl
  | q13 => exact fun x => reduce_AaBa s x
  | q14 => exact fun x => reduce_AbBa s x
  | q15 => exact fun x => reduce_AaAa s x
  | q16 => exact fun x => reduce_AbAa s x
  | q17 => exact fun x => rfl
  | q18 => exact fun x => reduce_AbBb s x
  | q19 => exact fun x => rfl
  | q20 => exact fun x => reduce_AbAb s x
  | q21 => exact fun x => reduce_AB s (s.a (s.B x))
  | q22 => exact fun x => reduce_AA s (s.a (s.B x))
  | q23 => exact fun x => reduce_AB s (s.b (s.B x))
  | q24 => exact fun x => reduce_AA s (s.b (s.B x))
  | q25 => exact fun x => reduce_AB s (s.a (s.A x))
  | q26 => exact fun x => reduce_AA s (s.a (s.A x))
  | q27 => exact fun x => reduce_AB s (s.b (s.A x))
  | q28 => exact fun x => reduce_AA s (s.b (s.A x))
  | q29 => exact fun x => Eq.trans (reduce_AB s (s.a (s.A (s.a x)))) (reduce_AaAa s x)
  | q30 => exact fun x => Eq.trans (reduce_AB s (s.b (s.A (s.a x)))) (reduce_AbAa s x)
  | q31 => exact fun x => reduce_AB s (s.a (s.B (s.b x)))
  | q32 => exact fun x => reduce_AA s (s.a (s.B (s.b x)))
  | q33 => exact fun x => reduce_AB s (s.a (s.A (s.b x)))
  | q34 => exact fun x => reduce_AA s (s.a (s.A (s.b x)))
  | q35 => exact fun x => Eq.trans (reduce_AB s (s.b (s.A (s.b x)))) (reduce_AbAb s x)
  | q36 => exact fun x => reduce_AbBa s (s.B x)
  | q37 => exact fun x => reduce_AaAa s (s.B x)
  | q38 => exact fun x => reduce_AbAa s (s.B x)
  | q39 => exact fun x => rfl
  | q40 => exact fun x => reduce_AbAb s (s.B x)
  | q41 => exact fun x => reduce_AbBa s (s.A x)
  | q42 => exact fun x => reduce_AbAa s (s.A x)
  | q43 => exact fun x => Eq.trans (reduce_AbBa s (s.A (s.a x))) (reduce_AaAa s x)
  | q44 => exact fun x => reduce_AbBa s (s.B (s.b x))
  | q45 => exact fun x => reduce_AaAa s (s.B (s.b x))
  | q46 => exact fun x => reduce_AbAa s (s.B (s.b x))
  | q47 => exact fun x => reduce_AbBa s (s.A (s.b x))
  | q48 => exact fun x => reduce_AbAa s (s.A (s.b x))
  | q49 => exact fun x => Eq.trans (reduce_AB s (s.a (s.A (s.a (s.B x))))) (reduce_AaAa s (s.B x))
  | q50 => exact fun x => Eq.trans (reduce_AB s (s.b (s.A (s.a (s.B x))))) (reduce_AbAa s (s.B x))
  | q51 => exact fun x => reduce_AB s (s.a (s.A (s.b (s.B x))))
  | q52 => exact fun x => reduce_AA s (s.a (s.A (s.b (s.B x))))
  | q53 => exact fun x => Eq.trans (reduce_AB s (s.b (s.A (s.b (s.B x))))) (reduce_AbAb s (s.B x))
  | q54 => exact fun x => Eq.trans (reduce_AB s (s.b (s.A (s.a (s.A x))))) (reduce_AbAa s (s.A x))
  | q55 => exact fun x => Eq.trans (reduce_AB s (s.a (s.A (s.a (s.B (s.b x)))))) (reduce_AaAa s (s.B (s.b x)))
  | q56 => exact fun x => Eq.trans (reduce_AB s (s.b (s.A (s.a (s.B (s.b x)))))) (reduce_AbAa s (s.B (s.b x)))
  | q57 => exact fun x => Eq.trans (reduce_AB s (s.b (s.A (s.a (s.A (s.b x)))))) (reduce_AbAa s (s.A (s.b x)))
  | q58 => exact fun x => Eq.trans (reduce_AbBa s (s.A (s.a (s.B x)))) (reduce_AaAa s (s.B x))
  | q59 => exact fun x => reduce_AbBa s (s.A (s.b (s.B x)))
  | q60 => exact fun x => reduce_AbAa s (s.A (s.b (s.B x)))
  | q61 => exact fun x => Eq.trans (reduce_AbBa s (s.A (s.a (s.B (s.b x))))) (reduce_AaAa s (s.B (s.b x)))
  | q62 => exact fun x => Eq.trans (reduce_AB s (s.b (s.A (s.a (s.A (s.b (s.B x))))))) (reduce_AbAa s (s.A (s.b (s.B x))))

/-- The first component means that the displayed representative is complemented. -/
def push : Op → Bool × Slot → Bool × Slot
  | .coarse, (false, i) => (false, goA i)
  | .fine, (false, i) => (false, goB i)
  | .coarse, (true, i) => (true, goa i)
  | .fine, (true, i) => (true, gob i)
  | .complement, (t, i) => (!t, i)

def code : List Op → Bool × Slot
  | [] => (false, .q0)
  | op :: w => push op (code w)

def value (p : Bool × Slot) (x : X) : X :=
  if p.1 then s.c (state s p.2 x) else state s p.2 x

theorem sound (w : List Op) (x : X) : run s w x = value s (code w) x := by
  induction w with
  | nil => rfl
  | cons op w ih =>
    obtain ⟨t, i, e⟩ : ∃ t i, code w = (t, i) := ⟨_, _, rfl⟩
    cases op <;> cases t <;>
      simp only [run, code, ih, e, push, value, Bool.false_eq_true, if_false, if_true,
        closedA, closedB, closeda, closedb, s.inv, s.negA, s.negB, Bool.not_true, Bool.not_false]

theorem same_code {u v : List Op} (e : code u = code v) : run s u = run s v := by
  funext x
  rw [sound, sound, e]

/-- A common bound for the transformations and their projections. -/
theorem projected {Z : Type*} (f : (X → X) → Z) :
    (Set.range (fun w => f (run s w))).Finite ∧
    (Set.range (fun w => f (run s w))).ncard ≤ 126 := by
  let rep : Bool × Slot → Z := fun p => f (value s p)
  have sub : Set.range (fun w => f (run s w)) ⊆ rep '' Set.univ := by
    rintro _ ⟨w, rfl⟩
    exact ⟨code w, Set.mem_univ _, congrArg f (funext (sound s w)).symm⟩
  have fin := (Set.finite_univ (α := Bool × Slot)).image rep
  refine ⟨fin.subset sub, (Set.ncard_le_ncard sub fin).trans ?_⟩
  calc
    _ ≤ (Set.univ : Set (Bool × Slot)).ncard := Set.ncard_image_le Set.finite_univ
    _ = 126 := by simp [Set.ncard_univ, Fintype.card_prod, slots]

variable {Y : Type*} {coarse fine : TopologicalSpace Y}

/-- The monoid generated by two comparable closures and complementation has at most 126 maps. -/
theorem transformation_bound (h : fine ≤ coarse) :
    (Set.range (run (pair h))).Finite ∧ (Set.range (run (pair h))).ncard ≤ 126 :=
  projected (pair h) id

/-- Starting from any set, arbitrary finite sequences produce at most 126 distinct sets. -/
theorem orbit_bound (h : fine ≤ coarse) (u : Set Y) :
    (Set.range (fun w => run (pair h) w u)).Finite ∧
    (Set.range (fun w => run (pair h) w u)).ncard ≤ 126 :=
  projected (pair h) (fun g => g u)

#print axioms transformation_bound
#print axioms orbit_bound

end TwoClosures

/-! A finite example attaining the bound. The open sets are the upward-closed sets
for two explicitly checked preorders. Bit vectors make all finite tests decidable. -/
namespace TwoClosures.Example

abbrev Point := Fin 18
abbrev Bits := BitVec 18
abbrev Rows := Point → List Point

structure Frame where
  rows : Rows
  self : ∀ i, i ∈ rows i
  step : ∀ i, ∀ j ∈ rows i, ∀ k ∈ rows j, k ∈ rows i

@[instance_reducible] def topology (r : Frame) : TopologicalSpace Point where
  IsOpen s := ∀ i ∈ s, ∀ j ∈ r.rows i, j ∈ s
  isOpen_univ := fun _ _ _ _ => Set.mem_univ _
  isOpen_inter := fun _ _ ha hb i hi j hj => ⟨ha i hi.1 j hj, hb i hi.2 j hj⟩
  isOpen_sUnion := by
    intro family hf i hi j hj
    obtain ⟨u, hu, hiu⟩ := Set.mem_sUnion.mp hi
    exact Set.mem_sUnion.mpr ⟨u, hu, hf u hu i hiu j hj⟩

theorem closure_iff (r : Frame) (u : Set Point) (i : Point) :
    i ∈ @closure Point (topology r) u ↔ ∃ j ∈ r.rows i, j ∈ u := by
  rw [@mem_closure_iff Point (topology r)]
  constructor
  · intro h
    exact h {j | j ∈ r.rows i} (r.step i) (r.self i)
  · rintro ⟨j, hj, hju⟩ o ho hi
    exact ⟨j, ho i hi j hj, hju⟩

def decode (x : Bits) : Set Point := {i | x.getLsbD i.val = true}

theorem injective : Function.Injective decode := by
  intro x y h
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have e : x.getLsbD i = true ↔ y.getLsbD i = true :=
    show (⟨i, hi⟩ : Point) ∈ decode x ↔ (⟨i, hi⟩ : Point) ∈ decode y from by rw [h]
  cases hx : x.getLsbD i <;> cases hy : y.getLsbD i <;> simp_all

set_option maxHeartbeats 1600000

def fineRows (i : Point) : List Point :=
  match i.val with
  | 0 => [0]
  | 1 => [1, 3]
  | 2 => [2, 9]
  | 3 => [3]
  | 4 => [1, 2, 3, 4, 9]
  | 5 => [5, 6]
  | 6 => [5, 6]
  | 7 => [7, 8]
  | 8 => [8]
  | 9 => [9]
  | 10 => [9, 10]
  | 11 => [11]
  | 12 => [12]
  | 13 => [12, 13]
  | 14 => [14]
  | 15 => [3, 15]
  | 16 => [16]
  | _ => [17]

def fine : Frame := ⟨fineRows, by decide, by decide⟩

def coarseRows (i : Point) : List Point :=
  match i.val with
  | 0 => [0, 9, 10]
  | 1 => [1, 2, 3, 4, 9]
  | 2 => [2, 3, 9]
  | 3 => [3]
  | 4 => [1, 2, 3, 4, 9]
  | 5 => [5, 6]
  | 6 => [5, 6]
  | 7 => [7, 8]
  | 8 => [7, 8]
  | 9 => [9]
  | 10 => [9, 10]
  | 11 => [2, 3, 9, 10, 11]
  | 12 => [12, 13]
  | 13 => [12, 13]
  | 14 => [3, 14, 15]
  | 15 => [3, 15]
  | 16 => [16, 17]
  | _ => [16, 17]

def coarse : Frame := ⟨coarseRows, by decide, by decide⟩

theorem nested : topology fine ≤ topology coarse := by
  have inc : ∀ i, ∀ j ∈ fine.rows i, j ∈ coarse.rows i := by decide
  exact fun _ hopen i hi j hj => hopen i hi j (inc i j hj)

def orbit := Set.range (fun w => run (pair nested) w (decode 123700))
def hit (x : Bits) := decode x ∈ orbit

theorem neg {x y : Bits} (h : hit x)
    (e : ∀ i : Point, (¬ x.getLsbD i.val = true) ↔ y.getLsbD i.val = true) : hit y := by
  obtain ⟨w, hw⟩ := h
  change run (pair nested) w (decode 123700) = decode x at hw
  refine ⟨.complement :: w, ?_⟩
  change (run (pair nested) w (decode 123700))ᶜ = decode y
  rw [hw]
  exact Set.ext e

theorem apply_closure (r : Frame) (op : Op)
    (hop : ∀ w x, run (pair nested) (op :: w) x =
      @closure Point (topology r) (run (pair nested) w x))
    {x y : Bits} (h : hit x)
    (e : ∀ i : Point, (∃ j ∈ r.rows i, x.getLsbD j.val = true) ↔ y.getLsbD i.val = true) : hit y := by
  obtain ⟨w, hw⟩ := h
  change run (pair nested) w (decode 123700) = decode x at hw
  refine ⟨op :: w, ?_⟩
  change run (pair nested) (op :: w) (decode 123700) = decode y
  rw [hop, hw]
  exact Set.ext fun i => (closure_iff r (decode x) i).trans (e i)

theorem p0 : hit 123700 := ⟨[], rfl⟩
theorem n0 : hit 138443 := neg p0 (by decide)
theorem n1 : hit 261631 := apply_closure coarse .coarse (fun _ _ => rfl) n0 (by decide)
theorem p1 : hit 512 := neg n1 (by decide)
theorem n2 : hit 179451 := apply_closure fine .fine (fun _ _ => rfl) n0 (by decide)
theorem p2 : hit 82692 := neg n2 (by decide)
theorem p3 : hit 124916 := apply_closure fine .fine (fun _ _ => rfl) p0 (by decide)
theorem n3 : hit 137227 := neg p3 (by decide)
theorem p4 : hit 262135 := apply_closure coarse .coarse (fun _ _ => rfl) p0 (by decide)
theorem n4 : hit 8 := neg p4 (by decide)
theorem p5 : hit 1556 := apply_closure fine .fine (fun _ _ => rfl) p1 (by decide)
theorem n5 : hit 260587 := neg p5 (by decide)
theorem p6 : hit 3607 := apply_closure coarse .coarse (fun _ _ => rfl) p1 (by decide)
theorem n6 : hit 258536 := neg p6 (by decide)
theorem p7 : hit 83860 := apply_closure fine .fine (fun _ _ => rfl) p2 (by decide)
theorem n7 : hit 178283 := neg p7 (by decide)
theorem p8 : hit 216983 := apply_closure coarse .coarse (fun _ _ => rfl) p2 (by decide)
theorem n8 : hit 45160 := neg p8 (by decide)
theorem n9 : hit 260127 := apply_closure coarse .coarse (fun _ _ => rfl) n3 (by decide)
theorem p9 : hit 2016 := neg n9 (by decide)
theorem n10 : hit 178203 := apply_closure fine .fine (fun _ _ => rfl) n3 (by decide)
theorem p10 : hit 83940 := neg n10 (by decide)
theorem n11 : hit 51230 := apply_closure coarse .coarse (fun _ _ => rfl) n4 (by decide)
theorem p11 : hit 210913 := neg n11 (by decide)
theorem n12 : hit 32794 := apply_closure fine .fine (fun _ _ => rfl) n4 (by decide)
theorem p12 : hit 229349 := neg n12 (by decide)
theorem n13 : hit 260607 := apply_closure coarse .coarse (fun _ _ => rfl) n5 (by decide)
theorem p13 : hit 1536 := neg n13 (by decide)
theorem n14 : hit 260603 := apply_closure fine .fine (fun _ _ => rfl) n5 (by decide)
theorem p14 : hit 1540 := neg n14 (by decide)
theorem n15 : hit 260606 := apply_closure coarse .coarse (fun _ _ => rfl) n6 (by decide)
theorem p15 : hit 1537 := neg n15 (by decide)
theorem n16 : hit 258554 := apply_closure fine .fine (fun _ _ => rfl) n6 (by decide)
theorem p16 : hit 3589 := neg n16 (by decide)
theorem n17 : hit 260223 := apply_closure coarse .coarse (fun _ _ => rfl) n7 (by decide)
theorem p17 : hit 1920 := neg n17 (by decide)
theorem n18 : hit 178299 := apply_closure fine .fine (fun _ _ => rfl) n7 (by decide)
theorem p18 : hit 83844 := neg n18 (by decide)
theorem n19 : hit 63614 := apply_closure coarse .coarse (fun _ _ => rfl) n8 (by decide)
theorem p19 : hit 198529 := neg n19 (by decide)
theorem n20 : hit 45178 := apply_closure fine .fine (fun _ _ => rfl) n8 (by decide)
theorem p20 : hit 216965 := neg n20 (by decide)
theorem p21 : hit 2036 := apply_closure fine .fine (fun _ _ => rfl) p9 (by decide)
theorem n21 : hit 260107 := neg p21 (by decide)
theorem p22 : hit 4087 := apply_closure coarse .coarse (fun _ _ => rfl) p9 (by decide)
theorem n22 : hit 258056 := neg p22 (by decide)
theorem p23 : hit 83956 := apply_closure fine .fine (fun _ _ => rfl) p10 (by decide)
theorem n23 : hit 178187 := neg p23 (by decide)
theorem p24 : hit 217079 := apply_closure coarse .coarse (fun _ _ => rfl) p10 (by decide)
theorem n24 : hit 45064 := neg p24 (by decide)
theorem p25 : hit 210933 := apply_closure fine .fine (fun _ _ => rfl) p11 (by decide)
theorem n25 : hit 51210 := neg p25 (by decide)
theorem p26 : hit 212983 := apply_closure coarse .coarse (fun _ _ => rfl) p11 (by decide)
theorem n26 : hit 49160 := neg p26 (by decide)
theorem p27 : hit 229365 := apply_closure fine .fine (fun _ _ => rfl) p12 (by decide)
theorem n27 : hit 32778 := neg p27 (by decide)
theorem p28 : hit 229367 := apply_closure coarse .coarse (fun _ _ => rfl) p12 (by decide)
theorem n28 : hit 32776 := neg p28 (by decide)
theorem p29 : hit 1557 := apply_closure fine .fine (fun _ _ => rfl) p15 (by decide)
theorem n29 : hit 260586 := neg p29 (by decide)
theorem p30 : hit 3605 := apply_closure fine .fine (fun _ _ => rfl) p16 (by decide)
theorem n30 : hit 258538 := neg p30 (by decide)
theorem p31 : hit 1940 := apply_closure fine .fine (fun _ _ => rfl) p17 (by decide)
theorem n31 : hit 260203 := neg p31 (by decide)
theorem p32 : hit 3991 := apply_closure coarse .coarse (fun _ _ => rfl) p17 (by decide)
theorem n32 : hit 258152 := neg p32 (by decide)
theorem p33 : hit 198549 := apply_closure fine .fine (fun _ _ => rfl) p19 (by decide)
theorem n33 : hit 63594 := neg p33 (by decide)
theorem p34 : hit 200599 := apply_closure coarse .coarse (fun _ _ => rfl) p19 (by decide)
theorem n34 : hit 61544 := neg p34 (by decide)
theorem p35 : hit 216981 := apply_closure fine .fine (fun _ _ => rfl) p20 (by decide)
theorem n35 : hit 45162 := neg p35 (by decide)
theorem n36 : hit 260123 := apply_closure fine .fine (fun _ _ => rfl) n21 (by decide)
theorem p36 : hit 2020 := neg n36 (by decide)
theorem n37 : hit 260126 := apply_closure coarse .coarse (fun _ _ => rfl) n22 (by decide)
theorem p37 : hit 2017 := neg n37 (by decide)
theorem n38 : hit 258074 := apply_closure fine .fine (fun _ _ => rfl) n22 (by decide)
theorem p38 : hit 4069 := neg n38 (by decide)
theorem n39 : hit 63518 := apply_closure coarse .coarse (fun _ _ => rfl) n24 (by decide)
theorem p39 : hit 198625 := neg n39 (by decide)
theorem n40 : hit 45082 := apply_closure fine .fine (fun _ _ => rfl) n24 (by decide)
theorem p40 : hit 217061 := neg n40 (by decide)
theorem n41 : hit 51226 := apply_closure fine .fine (fun _ _ => rfl) n25 (by decide)
theorem p41 : hit 210917 := neg n41 (by decide)
theorem n42 : hit 49178 := apply_closure fine .fine (fun _ _ => rfl) n26 (by decide)
theorem p42 : hit 212965 := neg n42 (by decide)
theorem n43 : hit 260602 := apply_closure fine .fine (fun _ _ => rfl) n29 (by decide)
theorem p43 : hit 1541 := neg n43 (by decide)
theorem n44 : hit 260219 := apply_closure fine .fine (fun _ _ => rfl) n31 (by decide)
theorem p44 : hit 1924 := neg n44 (by decide)
theorem n45 : hit 260222 := apply_closure coarse .coarse (fun _ _ => rfl) n32 (by decide)
theorem p45 : hit 1921 := neg n45 (by decide)
theorem n46 : hit 258170 := apply_closure fine .fine (fun _ _ => rfl) n32 (by decide)
theorem p46 : hit 3973 := neg n46 (by decide)
theorem n47 : hit 63610 := apply_closure fine .fine (fun _ _ => rfl) n33 (by decide)
theorem p47 : hit 198533 := neg n47 (by decide)
theorem n48 : hit 61562 := apply_closure fine .fine (fun _ _ => rfl) n34 (by decide)
theorem p48 : hit 200581 := neg n48 (by decide)
theorem p49 : hit 2037 := apply_closure fine .fine (fun _ _ => rfl) p37 (by decide)
theorem n49 : hit 260106 := neg p49 (by decide)
theorem p50 : hit 4085 := apply_closure fine .fine (fun _ _ => rfl) p38 (by decide)
theorem n50 : hit 258058 := neg p50 (by decide)
theorem p51 : hit 198645 := apply_closure fine .fine (fun _ _ => rfl) p39 (by decide)
theorem n51 : hit 63498 := neg p51 (by decide)
theorem p52 : hit 200695 := apply_closure coarse .coarse (fun _ _ => rfl) p39 (by decide)
theorem n52 : hit 61448 := neg p52 (by decide)
theorem p53 : hit 217077 := apply_closure fine .fine (fun _ _ => rfl) p40 (by decide)
theorem n53 : hit 45066 := neg p53 (by decide)
theorem p54 : hit 212981 := apply_closure fine .fine (fun _ _ => rfl) p42 (by decide)
theorem n54 : hit 49162 := neg p54 (by decide)
theorem p55 : hit 1941 := apply_closure fine .fine (fun _ _ => rfl) p45 (by decide)
theorem n55 : hit 260202 := neg p55 (by decide)
theorem p56 : hit 3989 := apply_closure fine .fine (fun _ _ => rfl) p46 (by decide)
theorem n56 : hit 258154 := neg p56 (by decide)
theorem p57 : hit 200597 := apply_closure fine .fine (fun _ _ => rfl) p48 (by decide)
theorem n57 : hit 61546 := neg p57 (by decide)
theorem n58 : hit 260122 := apply_closure fine .fine (fun _ _ => rfl) n49 (by decide)
theorem p58 : hit 2021 := neg n58 (by decide)
theorem n59 : hit 63514 := apply_closure fine .fine (fun _ _ => rfl) n51 (by decide)
theorem p59 : hit 198629 := neg n59 (by decide)
theorem n60 : hit 61466 := apply_closure fine .fine (fun _ _ => rfl) n52 (by decide)
theorem p60 : hit 200677 := neg n60 (by decide)
theorem n61 : hit 260218 := apply_closure fine .fine (fun _ _ => rfl) n55 (by decide)
theorem p61 : hit 1925 := neg n61 (by decide)
theorem p62 : hit 200693 := apply_closure fine .fine (fun _ _ => rfl) p60 (by decide)
theorem n62 : hit 61450 := neg p62 (by decide)

def values : List Bits := [123700, 512, 82692, 124916, 262135, 1556, 3607, 83860, 216983, 2016, 83940, 210913, 229349, 1536, 1540, 1537, 3589, 1920, 83844, 198529, 216965, 2036, 4087, 83956, 217079, 210933, 212983, 229365, 229367, 1557, 3605, 1940, 3991, 198549, 200599, 216981, 2020, 2017, 4069, 198625, 217061, 210917, 212965, 1541, 1924, 1921, 3973, 198533, 200581, 2037, 4085, 198645, 200695, 217077, 212981, 1941, 3989, 200597, 2021, 198629, 200677, 1925, 200693, 138443, 261631, 179451, 137227, 8, 260587, 258536, 178283, 45160, 260127, 178203, 51230, 32794, 260607, 260603, 260606, 258554, 260223, 178299, 63614, 45178, 260107, 258056, 178187, 45064, 51210, 49160, 32778, 32776, 260586, 258538, 260203, 258152, 63594, 61544, 45162, 260123, 260126, 258074, 63518, 45082, 51226, 49178, 260602, 260219, 260222, 258170, 63610, 61562, 260106, 258058, 63498, 61448, 45066, 49162, 260202, 258154, 61546, 260122, 63514, 61466, 260218, 61450]

set_option maxRecDepth 8192 in
set_option maxHeartbeats 8000000 in
theorem distinct : values.Nodup := by decide

set_option maxRecDepth 4096 in
theorem reached : ∀ x ∈ values, hit x :=
  List.forall_mem_cons.mpr ⟨p0,
  List.forall_mem_cons.mpr ⟨p1,
  List.forall_mem_cons.mpr ⟨p2,
  List.forall_mem_cons.mpr ⟨p3,
  List.forall_mem_cons.mpr ⟨p4,
  List.forall_mem_cons.mpr ⟨p5,
  List.forall_mem_cons.mpr ⟨p6,
  List.forall_mem_cons.mpr ⟨p7,
  List.forall_mem_cons.mpr ⟨p8,
  List.forall_mem_cons.mpr ⟨p9,
  List.forall_mem_cons.mpr ⟨p10,
  List.forall_mem_cons.mpr ⟨p11,
  List.forall_mem_cons.mpr ⟨p12,
  List.forall_mem_cons.mpr ⟨p13,
  List.forall_mem_cons.mpr ⟨p14,
  List.forall_mem_cons.mpr ⟨p15,
  List.forall_mem_cons.mpr ⟨p16,
  List.forall_mem_cons.mpr ⟨p17,
  List.forall_mem_cons.mpr ⟨p18,
  List.forall_mem_cons.mpr ⟨p19,
  List.forall_mem_cons.mpr ⟨p20,
  List.forall_mem_cons.mpr ⟨p21,
  List.forall_mem_cons.mpr ⟨p22,
  List.forall_mem_cons.mpr ⟨p23,
  List.forall_mem_cons.mpr ⟨p24,
  List.forall_mem_cons.mpr ⟨p25,
  List.forall_mem_cons.mpr ⟨p26,
  List.forall_mem_cons.mpr ⟨p27,
  List.forall_mem_cons.mpr ⟨p28,
  List.forall_mem_cons.mpr ⟨p29,
  List.forall_mem_cons.mpr ⟨p30,
  List.forall_mem_cons.mpr ⟨p31,
  List.forall_mem_cons.mpr ⟨p32,
  List.forall_mem_cons.mpr ⟨p33,
  List.forall_mem_cons.mpr ⟨p34,
  List.forall_mem_cons.mpr ⟨p35,
  List.forall_mem_cons.mpr ⟨p36,
  List.forall_mem_cons.mpr ⟨p37,
  List.forall_mem_cons.mpr ⟨p38,
  List.forall_mem_cons.mpr ⟨p39,
  List.forall_mem_cons.mpr ⟨p40,
  List.forall_mem_cons.mpr ⟨p41,
  List.forall_mem_cons.mpr ⟨p42,
  List.forall_mem_cons.mpr ⟨p43,
  List.forall_mem_cons.mpr ⟨p44,
  List.forall_mem_cons.mpr ⟨p45,
  List.forall_mem_cons.mpr ⟨p46,
  List.forall_mem_cons.mpr ⟨p47,
  List.forall_mem_cons.mpr ⟨p48,
  List.forall_mem_cons.mpr ⟨p49,
  List.forall_mem_cons.mpr ⟨p50,
  List.forall_mem_cons.mpr ⟨p51,
  List.forall_mem_cons.mpr ⟨p52,
  List.forall_mem_cons.mpr ⟨p53,
  List.forall_mem_cons.mpr ⟨p54,
  List.forall_mem_cons.mpr ⟨p55,
  List.forall_mem_cons.mpr ⟨p56,
  List.forall_mem_cons.mpr ⟨p57,
  List.forall_mem_cons.mpr ⟨p58,
  List.forall_mem_cons.mpr ⟨p59,
  List.forall_mem_cons.mpr ⟨p60,
  List.forall_mem_cons.mpr ⟨p61,
  List.forall_mem_cons.mpr ⟨p62,
  List.forall_mem_cons.mpr ⟨n0,
  List.forall_mem_cons.mpr ⟨n1,
  List.forall_mem_cons.mpr ⟨n2,
  List.forall_mem_cons.mpr ⟨n3,
  List.forall_mem_cons.mpr ⟨n4,
  List.forall_mem_cons.mpr ⟨n5,
  List.forall_mem_cons.mpr ⟨n6,
  List.forall_mem_cons.mpr ⟨n7,
  List.forall_mem_cons.mpr ⟨n8,
  List.forall_mem_cons.mpr ⟨n9,
  List.forall_mem_cons.mpr ⟨n10,
  List.forall_mem_cons.mpr ⟨n11,
  List.forall_mem_cons.mpr ⟨n12,
  List.forall_mem_cons.mpr ⟨n13,
  List.forall_mem_cons.mpr ⟨n14,
  List.forall_mem_cons.mpr ⟨n15,
  List.forall_mem_cons.mpr ⟨n16,
  List.forall_mem_cons.mpr ⟨n17,
  List.forall_mem_cons.mpr ⟨n18,
  List.forall_mem_cons.mpr ⟨n19,
  List.forall_mem_cons.mpr ⟨n20,
  List.forall_mem_cons.mpr ⟨n21,
  List.forall_mem_cons.mpr ⟨n22,
  List.forall_mem_cons.mpr ⟨n23,
  List.forall_mem_cons.mpr ⟨n24,
  List.forall_mem_cons.mpr ⟨n25,
  List.forall_mem_cons.mpr ⟨n26,
  List.forall_mem_cons.mpr ⟨n27,
  List.forall_mem_cons.mpr ⟨n28,
  List.forall_mem_cons.mpr ⟨n29,
  List.forall_mem_cons.mpr ⟨n30,
  List.forall_mem_cons.mpr ⟨n31,
  List.forall_mem_cons.mpr ⟨n32,
  List.forall_mem_cons.mpr ⟨n33,
  List.forall_mem_cons.mpr ⟨n34,
  List.forall_mem_cons.mpr ⟨n35,
  List.forall_mem_cons.mpr ⟨n36,
  List.forall_mem_cons.mpr ⟨n37,
  List.forall_mem_cons.mpr ⟨n38,
  List.forall_mem_cons.mpr ⟨n39,
  List.forall_mem_cons.mpr ⟨n40,
  List.forall_mem_cons.mpr ⟨n41,
  List.forall_mem_cons.mpr ⟨n42,
  List.forall_mem_cons.mpr ⟨n43,
  List.forall_mem_cons.mpr ⟨n44,
  List.forall_mem_cons.mpr ⟨n45,
  List.forall_mem_cons.mpr ⟨n46,
  List.forall_mem_cons.mpr ⟨n47,
  List.forall_mem_cons.mpr ⟨n48,
  List.forall_mem_cons.mpr ⟨n49,
  List.forall_mem_cons.mpr ⟨n50,
  List.forall_mem_cons.mpr ⟨n51,
  List.forall_mem_cons.mpr ⟨n52,
  List.forall_mem_cons.mpr ⟨n53,
  List.forall_mem_cons.mpr ⟨n54,
  List.forall_mem_cons.mpr ⟨n55,
  List.forall_mem_cons.mpr ⟨n56,
  List.forall_mem_cons.mpr ⟨n57,
  List.forall_mem_cons.mpr ⟨n58,
  List.forall_mem_cons.mpr ⟨n59,
  List.forall_mem_cons.mpr ⟨n60,
  List.forall_mem_cons.mpr ⟨n61,
  List.forall_mem_cons.mpr ⟨n62,
  (by simp)⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩⟩

/-- This explicit finite space and starting set attain the upper bound. -/
theorem sharp : orbit.ncard = 126 := by
  have upper : orbit.Finite ∧ orbit.ncard ≤ 126 := orbit_bound nested (decode 123700)
  have sub : decode '' (values.toFinset : Set Bits) ⊆ orbit := by
    rintro _ ⟨x, hx, rfl⟩
    exact reached x (List.mem_toFinset.mp hx)
  apply le_antisymm upper.2
  have h := Set.ncard_le_ncard sub upper.1
  rw [Set.ncard_image_of_injective _ injective, Set.ncard_coe_finset,
    List.toFinset_card_of_nodup distinct] at h
  exact h

def testSet (p : Bool × Slot) := value (pair nested) p (decode 123700)

theorem separates : Function.Injective testSet := by
  have sub : orbit ⊆ testSet '' Set.univ := by
    rintro _ ⟨w, rfl⟩
    exact ⟨code w, Set.mem_univ _, (sound (pair nested) w _).symm⟩
  apply Set.injOn_univ.mp
  apply Set.injOn_of_ncard_image_eq _ Set.finite_univ
  apply le_antisymm (Set.ncard_image_le Set.finite_univ)
  have h := Set.ncard_le_ncard sub (Set.finite_univ.image testSet)
  rw [sharp] at h
  simpa [Set.ncard_univ, Fintype.card_prod, slots] using h

theorem one_test (u v : List Op) :
    run (pair nested) u (decode 123700) = run (pair nested) v (decode 123700) ↔ code u = code v := by
  rw [sound, sound]
  exact separates.eq_iff

#print axioms sharp
end TwoClosures.Example

namespace TwoClosures

/-- Agreement on every comparable pair is decidable by the finite table. -/
theorem exact_test (u v : List Op) :
    (∀ (Y : Type) (a b : TopologicalSpace Y) (h : b ≤ a), run (pair h) u = run (pair h) v) ↔
      code u = code v := by
  constructor
  · intro h
    exact (Example.one_test u v).mp (congrFun (h _ _ _ Example.nested) _)
  · intro e _ _ _ h
    exact same_code (pair h) e

example : ∀ (Y : Type) (a b : TopologicalSpace Y) (h : b ≤ a),
    run (pair h) [.coarse, .fine, .complement, .complement] = run (pair h) [.coarse] :=
  (exact_test _ _).mpr (by decide)

example : ¬ ∀ (Y : Type) (a b : TopologicalSpace Y) (h : b ≤ a),
    run (pair h) [.coarse] = run (pair h) [.fine] :=
  mt (exact_test _ _).mp (by decide)

#print axioms exact_test
end TwoClosures

/-!
# The smallest space attaining the two-closure bound
The proof transfers witnesses into open neighborhoods and constructs 18
pairwise distinct points. No separation axiom is assumed.
-/
namespace TwoClosures.Minimum

section Order
variable {X : Type*} [PartialOrder X] (s : Chain X) (x : X)

theorem law0 (i : Slot) : state s (goa i) x ≤ state s (gob i) x := by
  rw [← closeda, ← closedb]
  exact s.raisea _

theorem law1 (i : Slot) : state s (gob i) x ≤ state s i x := by
  rw [← closedb]
  exact s.delb _

theorem law2 (i : Slot) : state s i x ≤ state s (goB i) x := by
  rw [← closedB]
  exact s.insB _

theorem law3 (i : Slot) : state s (goB i) x ≤ state s (goA i) x := by
  rw [← closedB, ← closedA]
  exact s.raiseB _

theorem mapa {i j : Slot} (e : state s i x ≤ state s j x) :
    state s (goa i) x ≤ state s (goa j) x := by
  rw [← closeda, ← closeda]
  exact s.ma e

theorem mapb {i j : Slot} (e : state s i x ≤ state s j x) :
    state s (gob i) x ≤ state s (gob j) x := by
  rw [← closedb, ← closedb]
  exact s.mb e

theorem mapB {i j : Slot} (e : state s i x ≤ state s j x) :
    state s (goB i) x ≤ state s (goB j) x := by
  rw [← closedB, ← closedB]
  exact s.mB e

theorem mapA {i j : Slot} (e : state s i x ≤ state s j x) :
    state s (goA i) x ≤ state s (goA j) x := by
  rw [← closedA, ← closedA]
  exact s.mA e

theorem le_11_12 : state s .q11 x ≤ state s .q12 x :=
  law0 s x .q4

theorem le_26_28 : state s .q26 x ≤ state s .q28 x :=
  mapA s x (le_11_12 s x)

theorem le_54_26 : state s .q54 x ≤ state s .q26 x :=
  law3 s x .q42

theorem le_11_42 : state s .q11 x ≤ state s .q42 x :=
  law0 s x .q26

theorem le_25_54 : state s .q25 x ≤ state s .q54 x :=
  mapB s x (le_11_42 s x)

theorem le_41_25 : state s .q41 x ≤ state s .q25 x :=
  law1 s x .q25

theorem le_23_24 : state s .q23 x ≤ state s .q24 x :=
  law3 s x .q10

theorem le_9_39 : state s .q9 x ≤ state s .q39 x :=
  mapa s x (le_23_24 s x)

theorem le_22_52 : state s .q22 x ≤ state s .q52 x :=
  mapA s x (le_9_39 s x)

theorem le_9_21 : state s .q9 x ≤ state s .q21 x :=
  law2 s x .q9

theorem le_21_22 : state s .q21 x ≤ state s .q22 x :=
  law3 s x .q9

theorem le_9_22 : state s .q9 x ≤ state s .q22 x :=
  le_trans (le_9_21 s x) (le_21_22 s x)

theorem le_10_3 : state s .q10 x ≤ state s .q3 x :=
  law1 s x .q3

theorem le_24_4 : state s .q24 x ≤ state s .q4 x :=
  mapA s x (le_10_3 s x)

theorem le_39_11 : state s .q39 x ≤ state s .q11 x :=
  mapa s x (le_24_4 s x)

theorem le_12_4 : state s .q12 x ≤ state s .q4 x :=
  law1 s x .q4

theorem le_11_4 : state s .q11 x ≤ state s .q4 x :=
  le_trans (le_11_12 s x) (le_12_4 s x)

theorem le_9_10 : state s .q9 x ≤ state s .q10 x :=
  law0 s x .q3

theorem le_10_23 : state s .q10 x ≤ state s .q23 x :=
  law2 s x .q10

theorem le_9_23 : state s .q9 x ≤ state s .q23 x :=
  le_trans (le_9_10 s x) (le_10_23 s x)

theorem le_9_24 : state s .q9 x ≤ state s .q24 x :=
  le_trans (le_9_23 s x) (le_23_24 s x)

theorem le_39_59 : state s .q39 x ≤ state s .q59 x :=
  law0 s x .q51

theorem le_2_0 : state s .q2 x ≤ state s .q0 x :=
  law1 s x .q0

theorem le_7_3 : state s .q7 x ≤ state s .q3 x :=
  mapB s x (le_2_0 s x)

theorem le_17_9 : state s .q17 x ≤ state s .q9 x :=
  mapa s x (le_7_3 s x)

theorem le_32_22 : state s .q32 x ≤ state s .q22 x :=
  mapA s x (le_17_9 s x)

theorem le_2_7 : state s .q2 x ≤ state s .q7 x :=
  law2 s x .q2

theorem le_1_17 : state s .q1 x ≤ state s .q17 x :=
  mapa s x (le_2_7 s x)

theorem le_17_31 : state s .q17 x ≤ state s .q31 x :=
  law2 s x .q17

theorem le_1_31 : state s .q1 x ≤ state s .q31 x :=
  le_trans (le_1_17 s x) (le_17_31 s x)

theorem le_31_32 : state s .q31 x ≤ state s .q32 x :=
  law3 s x .q17

theorem le_1_32 : state s .q1 x ≤ state s .q32 x :=
  le_trans (le_1_31 s x) (le_31_32 s x)

theorem le_6_32 : state s .q6 x ≤ state s .q32 x :=
  mapA s x (le_1_17 s x)

theorem le_17_18 : state s .q17 x ≤ state s .q18 x :=
  law0 s x .q7

theorem le_18_7 : state s .q18 x ≤ state s .q7 x :=
  law1 s x .q7

theorem le_7_8 : state s .q7 x ≤ state s .q8 x :=
  law3 s x .q2

theorem le_18_8 : state s .q18 x ≤ state s .q8 x :=
  le_trans (le_18_7 s x) (le_7_8 s x)

theorem le_17_8 : state s .q17 x ≤ state s .q8 x :=
  le_trans (le_17_18 s x) (le_18_8 s x)

theorem le_28_4 : state s .q28 x ≤ state s .q4 x :=
  mapA s x (le_12_4 s x)

theorem le_12_28 : state s .q12 x ≤ state s .q28 x :=
  law1 s x .q28

theorem le_11_28 : state s .q11 x ≤ state s .q28 x :=
  le_trans (le_11_12 s x) (le_12_28 s x)

theorem le_1_5 : state s .q1 x ≤ state s .q5 x :=
  law2 s x .q1

theorem le_1_13 : state s .q1 x ≤ state s .q13 x :=
  mapa s x (le_1_5 s x)

theorem le_3_4 : state s .q3 x ≤ state s .q4 x :=
  law3 s x .q0

theorem le_10_4 : state s .q10 x ≤ state s .q4 x :=
  le_trans (le_10_3 s x) (le_3_4 s x)

theorem le_9_4 : state s .q9 x ≤ state s .q4 x :=
  le_trans (le_9_10 s x) (le_10_4 s x)

theorem le_5_6 : state s .q5 x ≤ state s .q6 x :=
  law3 s x .q1

theorem le_1_6 : state s .q1 x ≤ state s .q6 x :=
  le_trans (le_1_5 s x) (le_5_6 s x)

theorem le_9_37 : state s .q9 x ≤ state s .q37 x :=
  mapa s x (le_21_22 s x)

theorem le_30_6 : state s .q30 x ≤ state s .q6 x :=
  law3 s x .q16

theorem le_39_40 : state s .q39 x ≤ state s .q40 x :=
  law0 s x .q24

theorem le_40_24 : state s .q40 x ≤ state s .q24 x :=
  law1 s x .q24

theorem le_39_24 : state s .q39 x ≤ state s .q24 x :=
  le_trans (le_39_40 s x) (le_40_24 s x)

theorem le_39_4 : state s .q39 x ≤ state s .q4 x :=
  le_trans (le_39_24 s x) (le_24_4 s x)

theorem le_26_26 : state s .q26 x ≤ state s .q26 x :=
  le_rfl

theorem le_25_26 : state s .q25 x ≤ state s .q26 x :=
  law3 s x .q11

theorem le_11_25 : state s .q11 x ≤ state s .q25 x :=
  law2 s x .q11

theorem le_11_26 : state s .q11 x ≤ state s .q26 x :=
  le_trans (le_11_25 s x) (le_25_26 s x)

theorem le_39_26 : state s .q39 x ≤ state s .q26 x :=
  le_trans (le_39_11 s x) (le_11_26 s x)

theorem le_59_51 : state s .q59 x ≤ state s .q51 x :=
  law1 s x .q51

theorem le_51_52 : state s .q51 x ≤ state s .q52 x :=
  law3 s x .q39

theorem le_59_52 : state s .q59 x ≤ state s .q52 x :=
  le_trans (le_59_51 s x) (le_51_52 s x)

theorem le_52_26 : state s .q52 x ≤ state s .q26 x :=
  mapA s x (le_39_11 s x)

theorem le_59_26 : state s .q59 x ≤ state s .q26 x :=
  le_trans (le_59_52 s x) (le_52_26 s x)

theorem le_9_11 : state s .q9 x ≤ state s .q11 x :=
  mapa s x (le_3_4 s x)

theorem le_9_25 : state s .q9 x ≤ state s .q25 x :=
  le_trans (le_9_11 s x) (le_11_25 s x)

theorem le_9_26 : state s .q9 x ≤ state s .q26 x :=
  le_trans (le_9_25 s x) (le_25_26 s x)

theorem le_17_11 : state s .q17 x ≤ state s .q11 x :=
  le_trans (le_17_9 s x) (le_9_11 s x)

theorem le_17_26 : state s .q17 x ≤ state s .q26 x :=
  le_trans (le_17_11 s x) (le_11_26 s x)

theorem le_1_2 : state s .q1 x ≤ state s .q2 x :=
  law0 s x .q0

theorem le_5_7 : state s .q5 x ≤ state s .q7 x :=
  mapB s x (le_1_2 s x)

theorem le_13_17 : state s .q13 x ≤ state s .q17 x :=
  mapa s x (le_5_7 s x)

theorem le_13_26 : state s .q13 x ≤ state s .q26 x :=
  le_trans (le_13_17 s x) (le_17_26 s x)

theorem le_37_38 : state s .q37 x ≤ state s .q38 x :=
  law0 s x .q22

theorem le_38_22 : state s .q38 x ≤ state s .q22 x :=
  law1 s x .q22

theorem le_37_22 : state s .q37 x ≤ state s .q22 x :=
  le_trans (le_37_38 s x) (le_38_22 s x)

theorem le_22_26 : state s .q22 x ≤ state s .q26 x :=
  mapA s x (le_9_11 s x)

theorem le_37_26 : state s .q37 x ≤ state s .q26 x :=
  le_trans (le_37_22 s x) (le_22_26 s x)

theorem le_0_3 : state s .q0 x ≤ state s .q3 x :=
  law2 s x .q0

theorem le_1_9 : state s .q1 x ≤ state s .q9 x :=
  mapa s x (le_0_3 s x)

theorem le_1_26 : state s .q1 x ≤ state s .q26 x :=
  le_trans (le_1_9 s x) (le_9_26 s x)

theorem le_54_54 : state s .q54 x ≤ state s .q54 x :=
  le_rfl

theorem le_42_54 : state s .q42 x ≤ state s .q54 x :=
  law2 s x .q42

theorem le_11_54 : state s .q11 x ≤ state s .q54 x :=
  le_trans (le_11_42 s x) (le_42_54 s x)

theorem le_39_54 : state s .q39 x ≤ state s .q54 x :=
  le_trans (le_39_11 s x) (le_11_54 s x)

theorem le_51_54 : state s .q51 x ≤ state s .q54 x :=
  mapB s x (le_39_54 s x)

theorem le_59_54 : state s .q59 x ≤ state s .q54 x :=
  le_trans (le_59_51 s x) (le_51_54 s x)

theorem le_9_42 : state s .q9 x ≤ state s .q42 x :=
  le_trans (le_9_11 s x) (le_11_42 s x)

theorem le_9_54 : state s .q9 x ≤ state s .q54 x :=
  le_trans (le_9_42 s x) (le_42_54 s x)

theorem le_17_25 : state s .q17 x ≤ state s .q25 x :=
  le_trans (le_17_9 s x) (le_9_25 s x)

theorem le_17_54 : state s .q17 x ≤ state s .q54 x :=
  le_trans (le_17_25 s x) (le_25_54 s x)

theorem le_26_4 : state s .q26 x ≤ state s .q4 x :=
  le_trans (le_26_28 s x) (le_28_4 s x)

theorem le_13_54 : state s .q13 x ≤ state s .q54 x :=
  le_trans (le_13_17 s x) (le_17_54 s x)

theorem le_22_24 : state s .q22 x ≤ state s .q24 x :=
  mapA s x (le_9_10 s x)

theorem le_37_39 : state s .q37 x ≤ state s .q39 x :=
  mapa s x (le_22_24 s x)

theorem le_37_54 : state s .q37 x ≤ state s .q54 x :=
  le_trans (le_37_39 s x) (le_39_54 s x)

theorem le_1_54 : state s .q1 x ≤ state s .q54 x :=
  le_trans (le_1_9 s x) (le_9_54 s x)

theorem le_25_25 : state s .q25 x ≤ state s .q25 x :=
  le_rfl

theorem le_39_25 : state s .q39 x ≤ state s .q25 x :=
  le_trans (le_39_11 s x) (le_11_25 s x)

theorem le_51_25 : state s .q51 x ≤ state s .q25 x :=
  mapB s x (le_39_11 s x)

theorem le_59_25 : state s .q59 x ≤ state s .q25 x :=
  le_trans (le_59_51 s x) (le_51_25 s x)

theorem le_54_28 : state s .q54 x ≤ state s .q28 x :=
  le_trans (le_54_26 s x) (le_26_28 s x)

theorem le_54_4 : state s .q54 x ≤ state s .q4 x :=
  le_trans (le_54_28 s x) (le_28_4 s x)

theorem le_13_25 : state s .q13 x ≤ state s .q25 x :=
  le_trans (le_13_17 s x) (le_17_25 s x)

theorem le_37_11 : state s .q37 x ≤ state s .q11 x :=
  mapa s x (le_22_26 s x)

theorem le_37_25 : state s .q37 x ≤ state s .q25 x :=
  le_trans (le_37_11 s x) (le_11_25 s x)

theorem le_1_25 : state s .q1 x ≤ state s .q25 x :=
  le_trans (le_1_9 s x) (le_9_25 s x)

theorem le_11_41 : state s .q11 x ≤ state s .q41 x :=
  law0 s x .q25

theorem le_39_41 : state s .q39 x ≤ state s .q41 x :=
  le_trans (le_39_11 s x) (le_11_41 s x)

theorem le_59_41 : state s .q59 x ≤ state s .q41 x :=
  mapb s x (le_51_25 s x)

theorem le_9_41 : state s .q9 x ≤ state s .q41 x :=
  le_trans (le_9_11 s x) (le_11_41 s x)

theorem le_17_41 : state s .q17 x ≤ state s .q41 x :=
  le_trans (le_17_9 s x) (le_9_41 s x)

theorem le_25_28 : state s .q25 x ≤ state s .q28 x :=
  le_trans (le_25_26 s x) (le_26_28 s x)

theorem le_25_27 : state s .q25 x ≤ state s .q27 x :=
  mapB s x (le_11_12 s x)

theorem le_27_4 : state s .q27 x ≤ state s .q4 x :=
  mapB s x (le_12_4 s x)

theorem le_25_4 : state s .q25 x ≤ state s .q4 x :=
  le_trans (le_25_27 s x) (le_27_4 s x)

theorem le_13_41 : state s .q13 x ≤ state s .q41 x :=
  le_trans (le_13_17 s x) (le_17_41 s x)

theorem le_37_41 : state s .q37 x ≤ state s .q41 x :=
  le_trans (le_37_11 s x) (le_11_41 s x)

theorem le_1_41 : state s .q1 x ≤ state s .q41 x :=
  le_trans (le_1_9 s x) (le_9_41 s x)

theorem le_39_39 : state s .q39 x ≤ state s .q39 x :=
  le_rfl

theorem le_17_22 : state s .q17 x ≤ state s .q22 x :=
  le_trans (le_17_9 s x) (le_9_22 s x)

theorem le_39_28 : state s .q39 x ≤ state s .q28 x :=
  le_trans (le_39_11 s x) (le_11_28 s x)

theorem le_13_5 : state s .q13 x ≤ state s .q5 x :=
  law2 s x .q13

theorem le_13_6 : state s .q13 x ≤ state s .q6 x :=
  le_trans (le_13_5 s x) (le_5_6 s x)

theorem le_6_22 : state s .q6 x ≤ state s .q22 x :=
  mapA s x (le_1_9 s x)

theorem le_13_22 : state s .q13 x ≤ state s .q22 x :=
  le_trans (le_13_6 s x) (le_6_22 s x)

theorem le_1_21 : state s .q1 x ≤ state s .q21 x :=
  le_trans (le_1_9 s x) (le_9_21 s x)

theorem le_1_22 : state s .q1 x ≤ state s .q22 x :=
  le_trans (le_1_21 s x) (le_21_22 s x)

theorem le_52_24 : state s .q52 x ≤ state s .q24 x :=
  mapA s x (le_39_40 s x)

theorem le_51_24 : state s .q51 x ≤ state s .q24 x :=
  le_trans (le_51_52 s x) (le_52_24 s x)

theorem le_59_24 : state s .q59 x ≤ state s .q24 x :=
  le_trans (le_59_51 s x) (le_51_24 s x)

theorem le_0_0 : state s .q0 x ≤ state s .q0 x :=
  le_rfl

theorem le_2_10 : state s .q2 x ≤ state s .q10 x :=
  mapb s x (le_0_3 s x)

theorem le_8_24 : state s .q8 x ≤ state s .q24 x :=
  mapA s x (le_2_10 s x)

theorem le_17_24 : state s .q17 x ≤ state s .q24 x :=
  le_trans (le_17_8 s x) (le_8_24 s x)

theorem le_0_4 : state s .q0 x ≤ state s .q4 x :=
  le_trans (le_0_3 s x) (le_3_4 s x)

theorem le_1_10 : state s .q1 x ≤ state s .q10 x :=
  le_trans (le_1_9 s x) (le_9_10 s x)

theorem le_1_23 : state s .q1 x ≤ state s .q23 x :=
  le_trans (le_1_10 s x) (le_10_23 s x)

theorem le_1_24 : state s .q1 x ≤ state s .q24 x :=
  le_trans (le_1_23 s x) (le_23_24 s x)

theorem le_13_24 : state s .q13 x ≤ state s .q24 x :=
  le_trans (le_13_22 s x) (le_22_24 s x)

theorem le_37_24 : state s .q37 x ≤ state s .q24 x :=
  le_trans (le_37_22 s x) (le_22_24 s x)

theorem le_17_39 : state s .q17 x ≤ state s .q39 x :=
  le_trans (le_17_9 s x) (le_9_39 s x)

theorem le_10_12 : state s .q10 x ≤ state s .q12 x :=
  mapb s x (le_3_4 s x)

theorem le_24_28 : state s .q24 x ≤ state s .q28 x :=
  mapA s x (le_10_12 s x)

theorem le_52_28 : state s .q52 x ≤ state s .q28 x :=
  le_trans (le_52_24 s x) (le_24_28 s x)

theorem le_59_28 : state s .q59 x ≤ state s .q28 x :=
  le_trans (le_59_52 s x) (le_52_28 s x)

theorem le_59_4 : state s .q59 x ≤ state s .q4 x :=
  le_trans (le_59_24 s x) (le_24_4 s x)

theorem le_13_39 : state s .q13 x ≤ state s .q39 x :=
  le_trans (le_13_17 s x) (le_17_39 s x)

theorem le_1_39 : state s .q1 x ≤ state s .q39 x :=
  le_trans (le_1_9 s x) (le_9_39 s x)

theorem le_9_12 : state s .q9 x ≤ state s .q12 x :=
  le_trans (le_9_10 s x) (le_10_12 s x)

theorem le_12_27 : state s .q12 x ≤ state s .q27 x :=
  law2 s x .q12

theorem le_9_27 : state s .q9 x ≤ state s .q27 x :=
  le_trans (le_9_12 s x) (le_12_27 s x)

theorem le_27_28 : state s .q27 x ≤ state s .q28 x :=
  law3 s x .q12

theorem le_9_28 : state s .q9 x ≤ state s .q28 x :=
  le_trans (le_9_27 s x) (le_27_28 s x)

theorem le_17_32 : state s .q17 x ≤ state s .q32 x :=
  le_trans (le_17_31 s x) (le_31_32 s x)

theorem le_13_32 : state s .q13 x ≤ state s .q32 x :=
  le_trans (le_13_17 s x) (le_17_32 s x)

theorem le_9_3 : state s .q9 x ≤ state s .q3 x :=
  le_trans (le_9_10 s x) (le_10_3 s x)

theorem le_1_0 : state s .q1 x ≤ state s .q0 x :=
  le_trans (le_1_2 s x) (le_2_0 s x)

theorem le_17_28 : state s .q17 x ≤ state s .q28 x :=
  le_trans (le_17_11 s x) (le_11_28 s x)

theorem le_8_4 : state s .q8 x ≤ state s .q4 x :=
  mapA s x (le_2_0 s x)

theorem le_17_4 : state s .q17 x ≤ state s .q4 x :=
  le_trans (le_17_8 s x) (le_8_4 s x)

theorem le_17_7 : state s .q17 x ≤ state s .q7 x :=
  le_trans (le_17_18 s x) (le_18_7 s x)

theorem le_17_3 : state s .q17 x ≤ state s .q3 x :=
  le_trans (le_17_7 s x) (le_7_3 s x)

theorem le_1_28 : state s .q1 x ≤ state s .q28 x :=
  le_trans (le_1_9 s x) (le_9_28 s x)

theorem le_6_8 : state s .q6 x ≤ state s .q8 x :=
  mapA s x (le_1_2 s x)

theorem le_5_8 : state s .q5 x ≤ state s .q8 x :=
  le_trans (le_5_6 s x) (le_6_8 s x)

theorem le_13_8 : state s .q13 x ≤ state s .q8 x :=
  le_trans (le_13_5 s x) (le_5_8 s x)

theorem le_13_4 : state s .q13 x ≤ state s .q4 x :=
  le_trans (le_13_8 s x) (le_8_4 s x)

theorem le_37_4 : state s .q37 x ≤ state s .q4 x :=
  le_trans (le_37_24 s x) (le_24_4 s x)

theorem le_1_3 : state s .q1 x ≤ state s .q3 x :=
  le_trans (le_1_0 s x) (le_0_3 s x)

theorem le_1_4 : state s .q1 x ≤ state s .q4 x :=
  le_trans (le_1_3 s x) (le_3_4 s x)

theorem le_13_7 : state s .q13 x ≤ state s .q7 x :=
  le_trans (le_13_5 s x) (le_5_7 s x)

theorem le_13_3 : state s .q13 x ≤ state s .q3 x :=
  le_trans (le_13_7 s x) (le_7_3 s x)
end Order

variable {Y : Type*} {coarse fine : TopologicalSpace Y} (h : fine ≤ coarse) (u : Set Y)

abbrev region (i : Slot) := state (pair h) i u

def MaximalOrbit : Prop := (Set.range (fun w => run (pair h) w u)).ncard = 126

theorem slots_injective (full : MaximalOrbit h u) : Function.Injective (region h u) := by
  let f := fun p => value (pair h) p u
  have sub : Set.range (fun w => run (pair h) w u) ⊆ f '' Set.univ := by
    rintro _ ⟨w, rfl⟩
    exact ⟨code w, Set.mem_univ _, (sound (pair h) w u).symm⟩
  have eq : (f '' Set.univ).ncard = (Set.univ : Set (Bool × Slot)).ncard := by
    refine le_antisymm (Set.ncard_image_le Set.finite_univ) ?_
    have bound := Set.ncard_le_ncard sub (Set.finite_univ.image f)
    unfold MaximalOrbit at full
    rw [full] at bound
    simpa [Set.ncard_univ, Fintype.card_prod, slots] using bound
  have inj : Function.Injective f :=
    Set.injOn_univ.mp (Set.injOn_of_ncard_image_eq eq Set.finite_univ)
  intro i j e
  have p : f (false, i) = f (false, j) := e
  exact congrArg Prod.snd (inj p)

theorem gap (full : MaximalOrbit h u) (i j : Slot) (d : i ≠ j)
    (e : region h u i ⊆ region h u j) :
    ∃ x, x ∈ region h u j ∧ x ∉ region h u i :=
  Set.not_subset.mp fun rev => d (slots_injective h u full (Set.Subset.antisymm e rev))

theorem away {i j : Slot} {x y : Y} (e : region h u i ⊆ region h u j)
    (p : x ∈ region h u i) (n : y ∉ region h u j) : x ≠ y := by
  rintro rfl
  exact n (e p)

theorem opena (i : Slot) (fix : goa i = i) : @IsOpen Y coarse (region h u i) := by
  have e : @interior Y coarse (region h u i) = region h u i :=
    (closeda (pair h) i u).trans (congrArg (region h u) fix)
  exact e ▸ @isOpen_interior Y coarse (region h u i)

theorem openA (i : Slot) (fix : goA i = i) : @IsOpen Y coarse (region h u i)ᶜ := by
  have e : @closure Y coarse (region h u i) = region h u i :=
    (closedA (pair h) i u).trans (congrArg (region h u) fix)
  have cl : @IsClosed Y coarse (region h u i) := e ▸ @isClosed_closure Y coarse (region h u i)
  exact @IsClosed.isOpen_compl Y coarse _ cl

theorem viaA (i : Slot) (o : Set Y) (ho : @IsOpen Y coarse o) {x : Y}
    (m : x ∈ region h u (goA i)) (p : x ∈ o) : ∃ y, y ∈ o ∧ y ∈ region h u i := by
  have c : x ∈ @closure Y coarse (region h u i) := by
    change x ∈ (pair h).A (state (pair h) i u)
    rw [closedA]
    exact m
  exact (@mem_closure_iff Y coarse _ _).mp c o ho p

theorem viaa (i : Slot) (o : Set Y) (ho : @IsOpen Y coarse o) {x : Y}
    (m : x ∉ region h u (goa i)) (p : x ∈ o) : ∃ y, y ∈ o ∧ y ∉ region h u i := by
  have c : x ∈ @closure Y coarse (region h u i)ᶜ := by
    rw [@closure_compl Y coarse]
    change x ∉ (pair h).a (state (pair h) i u)
    rw [closeda]
    exact m
  exact (@mem_closure_iff Y coarse _ _).mp c o ho p

theorem openb (i : Slot) (fix : gob i = i) : @IsOpen Y fine (region h u i) := by
  have e : @interior Y fine (region h u i) = region h u i :=
    (closedb (pair h) i u).trans (congrArg (region h u) fix)
  exact e ▸ @isOpen_interior Y fine (region h u i)

theorem openB (i : Slot) (fix : goB i = i) : @IsOpen Y fine (region h u i)ᶜ := by
  have e : @closure Y fine (region h u i) = region h u i :=
    (closedB (pair h) i u).trans (congrArg (region h u) fix)
  have cl : @IsClosed Y fine (region h u i) := e ▸ @isClosed_closure Y fine (region h u i)
  exact @IsClosed.isOpen_compl Y fine _ cl

theorem viaB (i : Slot) (o : Set Y) (ho : @IsOpen Y fine o) {x : Y}
    (m : x ∈ region h u (goB i)) (p : x ∈ o) : ∃ y, y ∈ o ∧ y ∈ region h u i := by
  have c : x ∈ @closure Y fine (region h u i) := by
    change x ∈ (pair h).B (state (pair h) i u)
    rw [closedB]
    exact m
  exact (@mem_closure_iff Y fine _ _).mp c o ho p

theorem viab (i : Slot) (o : Set Y) (ho : @IsOpen Y fine o) {x : Y}
    (m : x ∉ region h u (gob i)) (p : x ∈ o) : ∃ y, y ∈ o ∧ y ∉ region h u i := by
  have c : x ∈ @closure Y fine (region h u i)ᶜ := by
    rw [@closure_compl Y fine]
    change x ∉ (pair h).b (state (pair h) i u)
    rw [closedb]
    exact m
  exact (@mem_closure_iff Y fine _ _).mp c o ho p

variable (full : MaximalOrbit h u)
include full

theorem point0 : ∃ x, x ∈ region h u .q28 ∧ x ∉ region h u .q26 := by
  exact gap h u full .q26 .q28 (by decide) (show region h u .q26 ⊆ region h u .q28 from le_26_28 (pair h) u)

theorem point1 : ∃ x, x ∈ region h u .q12 ∧ x ∉ region h u .q26 := by
  obtain ⟨x, h0, h1⟩ := point0 h u full
  obtain ⟨y, k0, fresh⟩ := viaA h u .q12 ((region h u .q26)ᶜ)
    (openA h u .q26 rfl) h0 h1
  exact ⟨y, fresh, k0⟩

theorem point2 : ∃ x, x ∈ region h u .q26 ∧ x ∉ region h u .q54 := by
  exact gap h u full .q54 .q26 (by decide) (show region h u .q54 ⊆ region h u .q26 from le_54_26 (pair h) u)

theorem point3 : ∃ x, x ∈ region h u .q54 ∧ x ∉ region h u .q25 := by
  exact gap h u full .q25 .q54 (by decide) (show region h u .q25 ⊆ region h u .q54 from le_25_54 (pair h) u)

theorem point4 : ∃ x, x ∈ region h u .q25 ∧ x ∉ region h u .q41 := by
  exact gap h u full .q41 .q25 (by decide) (show region h u .q41 ⊆ region h u .q25 from le_41_25 (pair h) u)

theorem point5 : ∃ x, x ∈ region h u .q52 ∧ x ∉ region h u .q22 := by
  exact gap h u full .q22 .q52 (by decide) (show region h u .q22 ⊆ region h u .q52 from le_22_52 (pair h) u)

theorem point6 : ∃ x, x ∈ region h u .q39 ∧ x ∉ region h u .q22 := by
  obtain ⟨x, h0, h1⟩ := point5 h u full
  obtain ⟨y, k0, fresh⟩ := viaA h u .q39 ((region h u .q22)ᶜ)
    (openA h u .q22 rfl) h0 h1
  exact ⟨y, fresh, k0⟩

theorem point7 : ∃ x, x ∈ region h u .q39 ∧ x ∉ region h u .q22 ∧ x ∉ region h u .q3 := by
  obtain ⟨x, h0, h1⟩ := point6 h u full
  obtain ⟨y, ⟨k0, k1⟩, fresh⟩ := viaa h u .q3 ((region h u .q39 ∩ (region h u .q22)ᶜ))
    (@IsOpen.inter Y coarse _ _ (opena h u .q39 rfl) (openA h u .q22 rfl)) (fun e => h1 ((show region h u .q9 ⊆ region h u .q22 from le_9_22 (pair h) u) e)) ⟨h0, h1⟩
  exact ⟨y, k0, k1, fresh⟩

theorem point8 : ∃ x, x ∈ region h u .q11 ∧ x ∉ region h u .q39 := by
  exact gap h u full .q39 .q11 (by decide) (show region h u .q39 ⊆ region h u .q11 from le_39_11 (pair h) u)

theorem point9 : ∃ x, x ∈ region h u .q11 ∧ x ∉ region h u .q24 := by
  obtain ⟨x, h0, h1⟩ := point8 h u full
  obtain ⟨y, k0, fresh⟩ := viaa h u .q24 (region h u .q11)
    (opena h u .q11 rfl) h1 h0
  exact ⟨y, k0, fresh⟩

theorem point10 : ∃ x, x ∈ region h u .q0 ∧ x ∈ region h u .q11 ∧ x ∉ region h u .q24 := by
  obtain ⟨x, h0, h1⟩ := point9 h u full
  obtain ⟨y, ⟨k0, k1⟩, fresh⟩ := viaA h u .q0 ((region h u .q11 ∩ (region h u .q24)ᶜ))
    (@IsOpen.inter Y coarse _ _ (opena h u .q11 rfl) (openA h u .q24 rfl)) ((show region h u .q11 ⊆ region h u .q4 from le_11_4 (pair h) u) h0) ⟨h0, h1⟩
  exact ⟨y, fresh, k0, k1⟩

theorem point11 : ∃ x, x ∈ region h u .q11 ∧ x ∉ region h u .q24 ∧ x ∉ region h u .q3 := by
  obtain ⟨x, h0, h1⟩ := point9 h u full
  obtain ⟨y, ⟨k0, k1⟩, fresh⟩ := viaa h u .q3 ((region h u .q11 ∩ (region h u .q24)ᶜ))
    (@IsOpen.inter Y coarse _ _ (opena h u .q11 rfl) (openA h u .q24 rfl)) (fun e => h1 ((show region h u .q9 ⊆ region h u .q24 from le_9_24 (pair h) u) e)) ⟨h0, h1⟩
  exact ⟨y, k0, k1, fresh⟩

theorem point12 : ∃ x, x ∈ region h u .q59 ∧ x ∉ region h u .q39 := by
  exact gap h u full .q39 .q59 (by decide) (show region h u .q39 ⊆ region h u .q59 from le_39_59 (pair h) u)

theorem point13 : ∃ x, x ∈ region h u .q22 ∧ x ∉ region h u .q32 := by
  exact gap h u full .q32 .q22 (by decide) (show region h u .q32 ⊆ region h u .q22 from le_32_22 (pair h) u)

theorem point14 : ∃ x, x ∈ region h u .q9 ∧ x ∉ region h u .q32 := by
  obtain ⟨x, h0, h1⟩ := point13 h u full
  obtain ⟨y, k0, fresh⟩ := viaA h u .q9 ((region h u .q32)ᶜ)
    (openA h u .q32 rfl) h0 h1
  exact ⟨y, fresh, k0⟩

theorem point15 : ∃ x, x ∈ region h u .q9 ∧ x ∉ region h u .q0 ∧ x ∉ region h u .q32 := by
  obtain ⟨x, h0, h1⟩ := point14 h u full
  obtain ⟨y, ⟨k0, k1⟩, fresh⟩ := viaa h u .q0 ((region h u .q9 ∩ (region h u .q32)ᶜ))
    (@IsOpen.inter Y coarse _ _ (opena h u .q9 rfl) (openA h u .q32 rfl)) (fun e => h1 ((show region h u .q1 ⊆ region h u .q32 from le_1_32 (pair h) u) e)) ⟨h0, h1⟩
  exact ⟨y, k0, fresh, k1⟩

theorem point16 : ∃ x, x ∈ region h u .q32 ∧ x ∉ region h u .q6 := by
  exact gap h u full .q6 .q32 (by decide) (show region h u .q6 ⊆ region h u .q32 from le_6_32 (pair h) u)

theorem point17 : ∃ x, x ∈ region h u .q17 ∧ x ∉ region h u .q6 := by
  obtain ⟨x, h0, h1⟩ := point16 h u full
  obtain ⟨y, k0, fresh⟩ := viaA h u .q17 ((region h u .q6)ᶜ)
    (openA h u .q6 rfl) h0 h1
  exact ⟨y, fresh, k0⟩

theorem point18 : ∃ x, x ∈ region h u .q17 ∧ x ∈ region h u .q2 ∧ x ∉ region h u .q6 := by
  obtain ⟨x, h0, h1⟩ := point17 h u full
  obtain ⟨y, ⟨k0, k1⟩, fresh⟩ := viaA h u .q2 ((region h u .q17 ∩ (region h u .q6)ᶜ))
    (@IsOpen.inter Y coarse _ _ (opena h u .q17 rfl) (openA h u .q6 rfl)) ((show region h u .q17 ⊆ region h u .q8 from le_17_8 (pair h) u) h0) ⟨h0, h1⟩
  exact ⟨y, k0, fresh, k1⟩

theorem point19 : ∃ x, x ∈ region h u .q4 ∧ x ∉ region h u .q28 := by
  exact gap h u full .q28 .q4 (by decide) (show region h u .q28 ⊆ region h u .q4 from le_28_4 (pair h) u)

theorem point20 : ∃ x, x ∈ region h u .q0 ∧ x ∉ region h u .q28 := by
  obtain ⟨x, h0, h1⟩ := point19 h u full
  obtain ⟨y, k0, fresh⟩ := viaA h u .q0 ((region h u .q28)ᶜ)
    (openA h u .q28 rfl) h0 h1
  exact ⟨y, fresh, k0⟩

theorem point21 : ∃ x, x ∉ region h u .q4 := by
  obtain ⟨x, h0, h1⟩ := point19 h u full
  obtain ⟨y, _, fresh⟩ := viaa h u .q4 (Set.univ)
    (@isOpen_univ Y coarse) (fun e => h1 ((show region h u .q11 ⊆ region h u .q28 from le_11_28 (pair h) u) e)) (Set.mem_univ x)
  exact ⟨y, fresh⟩

theorem point22 : ∃ x, x ∈ region h u .q13 ∧ x ∉ region h u .q1 := by
  exact gap h u full .q1 .q13 (by decide) (show region h u .q1 ⊆ region h u .q13 from le_1_13 (pair h) u)

theorem point23 : ∃ x, x ∈ region h u .q13 ∧ x ∉ region h u .q0 := by
  obtain ⟨x, h0, h1⟩ := point22 h u full
  obtain ⟨y, k0, fresh⟩ := viaa h u .q0 (region h u .q13)
    (opena h u .q13 rfl) h1 h0
  exact ⟨y, k0, fresh⟩

theorem point24 : ∃ x, x ∈ region h u .q0 ∧ x ∈ region h u .q9 ∧ x ∉ region h u .q32 := by
  obtain ⟨x, h0, h1⟩ := point14 h u full
  obtain ⟨y, ⟨k0, k1⟩, fresh⟩ := viaA h u .q0 ((region h u .q9 ∩ (region h u .q32)ᶜ))
    (@IsOpen.inter Y coarse _ _ (opena h u .q9 rfl) (openA h u .q32 rfl)) ((show region h u .q9 ⊆ region h u .q4 from le_9_4 (pair h) u) h0) ⟨h0, h1⟩
  exact ⟨y, fresh, k0, k1⟩

theorem point25 : ∃ x, x ∈ region h u .q17 ∧ x ∉ region h u .q0 ∧ x ∉ region h u .q6 := by
  obtain ⟨x, h0, h1⟩ := point17 h u full
  obtain ⟨y, ⟨k0, k1⟩, fresh⟩ := viaa h u .q0 ((region h u .q17 ∩ (region h u .q6)ᶜ))
    (@IsOpen.inter Y coarse _ _ (opena h u .q17 rfl) (openA h u .q6 rfl)) (fun e => h1 ((show region h u .q1 ⊆ region h u .q6 from le_1_6 (pair h) u) e)) ⟨h0, h1⟩
  exact ⟨y, k0, fresh, k1⟩

theorem point26 : ∃ x, x ∈ region h u .q37 ∧ x ∉ region h u .q9 := by
  exact gap h u full .q9 .q37 (by decide) (show region h u .q9 ⊆ region h u .q37 from le_9_37 (pair h) u)

theorem point27 : ∃ x, x ∈ region h u .q37 ∧ x ∉ region h u .q3 := by
  obtain ⟨x, h0, h1⟩ := point26 h u full
  obtain ⟨y, k0, fresh⟩ := viaa h u .q3 (region h u .q37)
    (opena h u .q37 rfl) h1 h0
  exact ⟨y, k0, fresh⟩

theorem point28 : ∃ x, x ∈ region h u .q6 ∧ x ∉ region h u .q30 := by
  exact gap h u full .q30 .q6 (by decide) (show region h u .q30 ⊆ region h u .q6 from le_30_6 (pair h) u)

theorem point29 : ∃ x, x ∈ region h u .q1 := by
  obtain ⟨x, h0, h1⟩ := point28 h u full
  obtain ⟨y, _, fresh⟩ := viaA h u .q1 (Set.univ)
    (@isOpen_univ Y coarse) h0 (Set.mem_univ x)
  exact ⟨y, fresh⟩

theorem point30 : ∃ x, x ∈ region h u .q0 ∧ x ∈ region h u .q39 ∧ x ∉ region h u .q22 := by
  obtain ⟨x, h0, h1⟩ := point6 h u full
  obtain ⟨y, ⟨k0, k1⟩, fresh⟩ := viaA h u .q0 ((region h u .q39 ∩ (region h u .q22)ᶜ))
    (@IsOpen.inter Y coarse _ _ (opena h u .q39 rfl) (openA h u .q22 rfl)) ((show region h u .q39 ⊆ region h u .q4 from le_39_4 (pair h) u) h0) ⟨h0, h1⟩
  exact ⟨y, fresh, k0, k1⟩

set_option maxHeartbeats 10000000 in
set_option maxRecDepth 4096 in
theorem distinct_points : ∃ xs : List Y, xs.Nodup ∧ xs.length = 18 := by
  obtain ⟨x0, f0_0, f0_1⟩ := point1 h u full
  obtain ⟨x1, f1_0, f1_1⟩ := point2 h u full
  obtain ⟨x2, f2_0, f2_1⟩ := point3 h u full
  obtain ⟨x3, f3_0, f3_1⟩ := point4 h u full
  obtain ⟨x4, f4_0, f4_1, f4_2⟩ := point7 h u full
  obtain ⟨x5, f5_0, f5_1, f5_2⟩ := point10 h u full
  obtain ⟨x6, f6_0, f6_1, f6_2⟩ := point11 h u full
  obtain ⟨x7, f7_0, f7_1⟩ := point12 h u full
  obtain ⟨x8, f8_0, f8_1, f8_2⟩ := point15 h u full
  obtain ⟨x9, f9_0, f9_1, f9_2⟩ := point18 h u full
  obtain ⟨x10, f10_0, f10_1⟩ := point20 h u full
  obtain ⟨x11, f11_0⟩ := point21 h u full
  obtain ⟨x12, f12_0, f12_1⟩ := point23 h u full
  obtain ⟨x13, f13_0, f13_1, f13_2⟩ := point24 h u full
  obtain ⟨x14, f14_0, f14_1, f14_2⟩ := point25 h u full
  obtain ⟨x15, f15_0, f15_1⟩ := point27 h u full
  obtain ⟨x16, f16_0⟩ := point29 h u full
  obtain ⟨x17, f17_0, f17_1, f17_2⟩ := point30 h u full
  refine ⟨[x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16, x17], ?_, rfl⟩
  unfold List.Nodup
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q26 ⊆ region h u .q26 from le_26_26 (pair h) u) f1_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q54 ⊆ region h u .q26 from le_54_26 (pair h) u) f2_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q25 ⊆ region h u .q26 from le_25_26 (pair h) u) f3_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q26 from le_39_26 (pair h) u) f4_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q11 ⊆ region h u .q26 from le_11_26 (pair h) u) f5_1 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q11 ⊆ region h u .q26 from le_11_26 (pair h) u) f6_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q59 ⊆ region h u .q26 from le_59_26 (pair h) u) f7_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q26 from le_9_26 (pair h) u) f8_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q26 from le_17_26 (pair h) u) f9_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q12 ⊆ region h u .q28 from le_12_28 (pair h) u) f0_0 f10_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q12 ⊆ region h u .q4 from le_12_4 (pair h) u) f0_0 f11_0, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q13 ⊆ region h u .q26 from le_13_26 (pair h) u) f12_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q26 from le_9_26 (pair h) u) f13_1 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q26 from le_17_26 (pair h) u) f14_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q37 ⊆ region h u .q26 from le_37_26 (pair h) u) f15_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q26 from le_1_26 (pair h) u) f16_0 f0_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q26 from le_39_26 (pair h) u) f17_1 f0_1), ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q54 ⊆ region h u .q54 from le_54_54 (pair h) u) f2_0 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q25 ⊆ region h u .q54 from le_25_54 (pair h) u) f3_0 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q54 from le_39_54 (pair h) u) f4_0 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q11 ⊆ region h u .q54 from le_11_54 (pair h) u) f5_1 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q11 ⊆ region h u .q54 from le_11_54 (pair h) u) f6_0 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q59 ⊆ region h u .q54 from le_59_54 (pair h) u) f7_0 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q54 from le_9_54 (pair h) u) f8_0 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q54 from le_17_54 (pair h) u) f9_0 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q26 ⊆ region h u .q28 from le_26_28 (pair h) u) f1_0 f10_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q26 ⊆ region h u .q4 from le_26_4 (pair h) u) f1_0 f11_0, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q13 ⊆ region h u .q54 from le_13_54 (pair h) u) f12_0 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q54 from le_9_54 (pair h) u) f13_1 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q54 from le_17_54 (pair h) u) f14_0 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q37 ⊆ region h u .q54 from le_37_54 (pair h) u) f15_0 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q54 from le_1_54 (pair h) u) f16_0 f1_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q54 from le_39_54 (pair h) u) f17_1 f1_1), ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q25 ⊆ region h u .q25 from le_25_25 (pair h) u) f3_0 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q25 from le_39_25 (pair h) u) f4_0 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q11 ⊆ region h u .q25 from le_11_25 (pair h) u) f5_1 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q11 ⊆ region h u .q25 from le_11_25 (pair h) u) f6_0 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q59 ⊆ region h u .q25 from le_59_25 (pair h) u) f7_0 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q25 from le_9_25 (pair h) u) f8_0 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q25 from le_17_25 (pair h) u) f9_0 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q54 ⊆ region h u .q28 from le_54_28 (pair h) u) f2_0 f10_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q54 ⊆ region h u .q4 from le_54_4 (pair h) u) f2_0 f11_0, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q13 ⊆ region h u .q25 from le_13_25 (pair h) u) f12_0 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q25 from le_9_25 (pair h) u) f13_1 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q25 from le_17_25 (pair h) u) f14_0 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q37 ⊆ region h u .q25 from le_37_25 (pair h) u) f15_0 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q25 from le_1_25 (pair h) u) f16_0 f2_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q25 from le_39_25 (pair h) u) f17_1 f2_1), ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q41 from le_39_41 (pair h) u) f4_0 f3_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q11 ⊆ region h u .q41 from le_11_41 (pair h) u) f5_1 f3_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q11 ⊆ region h u .q41 from le_11_41 (pair h) u) f6_0 f3_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q59 ⊆ region h u .q41 from le_59_41 (pair h) u) f7_0 f3_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q41 from le_9_41 (pair h) u) f8_0 f3_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q41 from le_17_41 (pair h) u) f9_0 f3_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q25 ⊆ region h u .q28 from le_25_28 (pair h) u) f3_0 f10_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q25 ⊆ region h u .q4 from le_25_4 (pair h) u) f3_0 f11_0, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q13 ⊆ region h u .q41 from le_13_41 (pair h) u) f12_0 f3_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q41 from le_9_41 (pair h) u) f13_1 f3_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q41 from le_17_41 (pair h) u) f14_0 f3_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q37 ⊆ region h u .q41 from le_37_41 (pair h) u) f15_0 f3_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q41 from le_1_41 (pair h) u) f16_0 f3_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q41 from le_39_41 (pair h) u) f17_1 f3_1), ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q39 ⊆ region h u .q24 from le_39_24 (pair h) u) f4_0 f5_2, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q39 ⊆ region h u .q24 from le_39_24 (pair h) u) f4_0 f6_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q39 ⊆ region h u .q39 from le_39_39 (pair h) u) f4_0 f7_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q22 from le_9_22 (pair h) u) f8_0 f4_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q22 from le_17_22 (pair h) u) f9_0 f4_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q39 ⊆ region h u .q28 from le_39_28 (pair h) u) f4_0 f10_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q39 ⊆ region h u .q4 from le_39_4 (pair h) u) f4_0 f11_0, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q13 ⊆ region h u .q22 from le_13_22 (pair h) u) f12_0 f4_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q22 from le_9_22 (pair h) u) f13_1 f4_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q22 from le_17_22 (pair h) u) f14_0 f4_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q37 ⊆ region h u .q22 from le_37_22 (pair h) u) f15_0 f4_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q22 from le_1_22 (pair h) u) f16_0 f4_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q0 ⊆ region h u .q3 from le_0_3 (pair h) u) f17_0 f4_2), ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q3 from le_0_3 (pair h) u) f5_0 f6_2, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q59 ⊆ region h u .q24 from le_59_24 (pair h) u) f7_0 f5_2), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q0 from le_0_0 (pair h) u) f5_0 f8_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q24 from le_17_24 (pair h) u) f9_0 f5_2), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q11 ⊆ region h u .q28 from le_11_28 (pair h) u) f5_1 f10_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q4 from le_0_4 (pair h) u) f5_0 f11_0, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q0 from le_0_0 (pair h) u) f5_0 f12_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q24 from le_9_24 (pair h) u) f13_1 f5_2), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q0 from le_0_0 (pair h) u) f5_0 f14_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q3 from le_0_3 (pair h) u) f5_0 f15_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q24 from le_1_24 (pair h) u) f16_0 f5_2), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q24 from le_39_24 (pair h) u) f17_1 f5_2), ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q59 ⊆ region h u .q24 from le_59_24 (pair h) u) f7_0 f6_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q24 from le_9_24 (pair h) u) f8_0 f6_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q24 from le_17_24 (pair h) u) f9_0 f6_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q11 ⊆ region h u .q28 from le_11_28 (pair h) u) f6_0 f10_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q11 ⊆ region h u .q4 from le_11_4 (pair h) u) f6_0 f11_0, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q13 ⊆ region h u .q24 from le_13_24 (pair h) u) f12_0 f6_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q24 from le_9_24 (pair h) u) f13_1 f6_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q24 from le_17_24 (pair h) u) f14_0 f6_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q37 ⊆ region h u .q24 from le_37_24 (pair h) u) f15_0 f6_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q24 from le_1_24 (pair h) u) f16_0 f6_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q24 from le_39_24 (pair h) u) f17_1 f6_1), ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q39 from le_9_39 (pair h) u) f8_0 f7_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q39 from le_17_39 (pair h) u) f9_0 f7_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q59 ⊆ region h u .q28 from le_59_28 (pair h) u) f7_0 f10_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q59 ⊆ region h u .q4 from le_59_4 (pair h) u) f7_0 f11_0, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q13 ⊆ region h u .q39 from le_13_39 (pair h) u) f12_0 f7_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q39 from le_9_39 (pair h) u) f13_1 f7_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q39 from le_17_39 (pair h) u) f14_0 f7_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q37 ⊆ region h u .q39 from le_37_39 (pair h) u) f15_0 f7_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q39 from le_1_39 (pair h) u) f16_0 f7_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q39 from le_39_39 (pair h) u) f17_1 f7_1), ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q2 ⊆ region h u .q0 from le_2_0 (pair h) u) f9_1 f8_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q9 ⊆ region h u .q28 from le_9_28 (pair h) u) f8_0 f10_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q9 ⊆ region h u .q4 from le_9_4 (pair h) u) f8_0 f11_0, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q13 ⊆ region h u .q32 from le_13_32 (pair h) u) f12_0 f8_2), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q0 ⊆ region h u .q0 from le_0_0 (pair h) u) f13_0 f8_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q32 from le_17_32 (pair h) u) f14_0 f8_2), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q9 ⊆ region h u .q3 from le_9_3 (pair h) u) f8_0 f15_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q0 from le_1_0 (pair h) u) f16_0 f8_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q9 ⊆ region h u .q22 from le_9_22 (pair h) u) f8_0 f17_2, ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q17 ⊆ region h u .q28 from le_17_28 (pair h) u) f9_0 f10_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q17 ⊆ region h u .q4 from le_17_4 (pair h) u) f9_0 f11_0, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q2 ⊆ region h u .q0 from le_2_0 (pair h) u) f9_1 f12_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q17 ⊆ region h u .q32 from le_17_32 (pair h) u) f9_0 f13_2, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q2 ⊆ region h u .q0 from le_2_0 (pair h) u) f9_1 f14_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q17 ⊆ region h u .q3 from le_17_3 (pair h) u) f9_0 f15_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q6 from le_1_6 (pair h) u) f16_0 f9_2), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q17 ⊆ region h u .q22 from le_17_22 (pair h) u) f9_0 f17_2, ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q4 from le_0_4 (pair h) u) f10_0 f11_0, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q0 from le_0_0 (pair h) u) f10_0 f12_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q9 ⊆ region h u .q28 from le_9_28 (pair h) u) f13_1 f10_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q0 from le_0_0 (pair h) u) f10_0 f14_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q3 from le_0_3 (pair h) u) f10_0 f15_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q28 from le_1_28 (pair h) u) f16_0 f10_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q39 ⊆ region h u .q28 from le_39_28 (pair h) u) f17_1 f10_1), ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q13 ⊆ region h u .q4 from le_13_4 (pair h) u) f12_0 f11_0), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q0 ⊆ region h u .q4 from le_0_4 (pair h) u) f13_0 f11_0), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q17 ⊆ region h u .q4 from le_17_4 (pair h) u) f14_0 f11_0), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q37 ⊆ region h u .q4 from le_37_4 (pair h) u) f15_0 f11_0), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q4 from le_1_4 (pair h) u) f16_0 f11_0), ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q0 ⊆ region h u .q4 from le_0_4 (pair h) u) f17_0 f11_0), ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q13 ⊆ region h u .q32 from le_13_32 (pair h) u) f12_0 f13_2, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q13 ⊆ region h u .q6 from le_13_6 (pair h) u) f12_0 f14_2, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q13 ⊆ region h u .q3 from le_13_3 (pair h) u) f12_0 f15_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q0 from le_1_0 (pair h) u) f16_0 f12_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q13 ⊆ region h u .q22 from le_13_22 (pair h) u) f12_0 f17_2, ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q0 from le_0_0 (pair h) u) f13_0 f14_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q0 ⊆ region h u .q3 from le_0_3 (pair h) u) f13_0 f15_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q32 from le_1_32 (pair h) u) f16_0 f13_2), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q9 ⊆ region h u .q22 from le_9_22 (pair h) u) f13_1 f17_2, ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q17 ⊆ region h u .q3 from le_17_3 (pair h) u) f14_0 f15_1, ?_⟩
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q0 from le_1_0 (pair h) u) f16_0 f14_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q17 ⊆ region h u .q22 from le_17_22 (pair h) u) f14_0 f17_2, ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨Ne.symm (away h u (show region h u .q1 ⊆ region h u .q3 from le_1_3 (pair h) u) f16_0 f15_1), ?_⟩
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q37 ⊆ region h u .q22 from le_37_22 (pair h) u) f15_0 f17_2, ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  refine List.forall_mem_cons.mpr ⟨away h u (show region h u .q1 ⊆ region h u .q22 from le_1_22 (pair h) u) f16_0 f17_2, ?_⟩
  simp
  refine List.Pairwise.cons ?_ ?_
  simp
  exact List.Pairwise.nil

/-- Every finite carrier attaining the bound has at least 18 points. -/
theorem lower [Fintype Y] : 18 ≤ Fintype.card Y := by
  obtain ⟨l, nodup, size⟩ := distinct_points h u full
  rw [← size]
  exact nodup.length_le_card

omit full in
theorem attained : ∃ (a b : TopologicalSpace (Fin 18)) (h' : b ≤ a) (v : Set (Fin 18)),
    MaximalOrbit h' v :=
  ⟨_, _, Example.nested, Example.decode 123700, Example.sharp⟩

#print axioms lower
#print axioms attained

end TwoClosures.Minimum

namespace TwoClosures.Minimum

/-- The least number of points allowing one 126-set orbit under two
comparable closures and complementation is exactly eighteen. -/
theorem least_size : IsLeast
    {n : ℕ | ∃ (a b : TopologicalSpace (Fin n)) (h : b ≤ a) (S : Set (Fin n)),
      (Set.range (fun w => run (pair h) w S)).ncard = 126} 18 := by
  refine ⟨attained, ?_⟩
  rintro n ⟨a, b, h, S, hS⟩
  simpa only [Fintype.card_fin] using lower h S hS

#print axioms least_size
end TwoClosures.Minimum
