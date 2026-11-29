import Mathlib

/-!
EVALSA-12: algebraic certificate boundary for compressed tree aggregation.
All theorems are ordinary kernel proofs. The concrete compiler parser and
finite optimum search are separate from this algebraic model.
-/
namespace EVALSA12

abbrev F := ZMod 2
abbrev Bits (n : Nat) := Fin n → F
abbrev Decoder (n : Nat) (V : Type*) [AddCommMonoid V] [Module F V] :=
  Bits n →ₗ[F] V

section Linear
variable {V : Type*} [AddCommMonoid V] [Module F V]

/-- Evaluation of an ordered family of binary syndrome columns. -/
def combine {n : Nat} (cols : Fin n → V) (a : Bits n) : V :=
  ∑ j, a j • cols j

/-- A column-wise transport receipt suffices for every coefficient vector. -/
theorem transfer_on_columns {w k : Nat} (D : Decoder w V)
    (T : Fin k → Bits w) (B : Fin k → V)
    (h : ∀ j, D (T j) = B j) (a : Bits k) :
    D (combine T a) = combine B a := by
  simp [combine, h]

/-- Local compressed-coordinate accumulation preserves decoded contributions. -/
theorem accumulate_transfer {w k : Nat} (D : Decoder w V)
    (E : Decoder k V) (T : Bits k →ₗ[F] Bits w)
    (h : ∀ a, D (T a) = E a) (a : Bits w) (b : Bits k) :
    D (a + T b) = D a + E b := by
  rw [map_add, h]

end Linear

section BasisTransfer
variable {V W : Type*} [AddCommGroup V] [Module F V]
  [AddCommGroup W] [Module F W]

/-- A chosen basis gives a coordinate encoder and inverse, including a child
    embedded linearly into the parent's contribution space. -/
theorem basis_transfer {w k : Nat}
    (P : Basis (Fin w) F V) (C : Basis (Fin k) F W)
    (incl : W →ₗ[F] V) (a : Bits k) :
    P.equivFun.symm (P.equivFun (incl (C.equivFun.symm a))) =
      incl (C.equivFun.symm a) := by
  simp
end BasisTransfer

/-- Finite typed tree syntax: a parent-local accumulator followed by any
    finite number of child attachments. Each edge has its own width. -/
inductive Plan : Nat → Type where
  | leaf {w : Nat} (localCode : Bits w) : Plan w
  | attach {w k : Nat} (parent : Plan w) (child : Plan k)
      (transfer : Bits k →ₗ[F] Bits w) : Plan w

def execute : {w : Nat} → Plan w → Bits w
  | _, .leaf a => a
  | _, .attach p c T => execute p + T (execute c)

section Tree
variable {V : Type*} [AddCommMonoid V] [Module F V]
variable {I : Type*} [DecidableEq I]

/-- Each leaf is locally certified. Each attachment must carry disjoint gain
    ownership and a compatible linear coordinate map. -/
inductive Certified (contribution : I → V) :
    {w : Nat} → Plan w → Decoder w V → Finset I → Prop where
  | leaf {w : Nat} (a : Bits w) (D : Decoder w V) (S : Finset I)
      (h : D a = S.sum contribution) :
      Certified contribution (.leaf a) D S
  | attach {w k : Nat} {p : Plan w} {c : Plan k}
      {D : Decoder w V} {E : Decoder k V}
      {T : Bits k →ₗ[F] Bits w} {S U : Finset I}
      (hp : Certified contribution p D S)
      (hc : Certified contribution c E U)
      (disjoint : Disjoint S U)
      (transport : ∀ a, D (T a) = E a) :
      Certified contribution (.attach p c T) D (S ∪ U)

/-- Root output is exactly the sum of the independently owned contributions. -/
theorem tree_correct (f : I → V) {w : Nat} {p : Plan w}
    {D : Decoder w V} {S : Finset I}
    (h : Certified f p D S) : D (execute p) = S.sum f := by
  induction h with
  | leaf a D S h => exact h
  | attach hp hc hd ht ihp ihc =>
      simp only [execute, map_add, ht, ihp, ihc, Finset.sum_union hd]

/-- Complete gain ownership yields the whole target syndrome. -/
theorem root_correct [Fintype I] (f : I → V) {w : Nat} {p : Plan w}
    {D : Decoder w V} (h : Certified f p D Finset.univ) :
    D (execute p) = ∑ i, f i :=
  tree_correct f h
end Tree

section Cut
variable {V : Type*} [AddCommGroup V] [Module F V]

/-- A fixed-length exact encoder must separate all independent coordinates,
    even if the encoder/decoder are nonlinear. -/
theorem cut_cardinality {r m : Nat} (B : Decoder r V)
    (independent : Function.Injective B)
    (encode : Bits r → Bits m) (decode : Bits m → V)
    (correct : ∀ x, decode (encode x) = B x) :
    2 ^ r ≤ 2 ^ m := by
  have hi : Function.Injective encode := by
    intro x y h
    apply independent
    calc
      B x = decode (encode x) := (correct x).symm
      _ = decode (encode y) := congrArg decode h
      _ = B y := correct y
  have hc := Fintype.card_le_of_injective encode hi
  simpa [Bits, F, Fintype.card_fun, ZMod.card] using hc

theorem pow_two_strict : StrictMono (fun n : Nat => (2 : Nat) ^ n) := by
  apply strictMono_nat_of_lt_succ
  intro n
  have hp : 0 < (2 : Nat) ^ n := pow_pos (by decide) _
  change (2 : Nat) ^ n < 2 ^ (n + 1)
  rw [pow_succ]
  omega

/-- Exact communication width lower bound (in binary coordinates). -/
theorem cut_width {r m : Nat} (B : Decoder r V)
    (independent : Function.Injective B)
    (encode : Bits r → Bits m) (decode : Bits m → V)
    (correct : ∀ x, decode (encode x) = B x) : r ≤ m := by
  have hc := cut_cardinality B independent encode decode correct
  by_contra h
  have hm : m < r := Nat.lt_of_not_ge h
  exact (not_lt_of_ge hc) (pow_two_strict hm)

/-- The independent-coordinate cut bound is attained by transmitting the
    basis coordinates, without any assumption of linearity on competitors. -/
theorem basis_optimal {r m : Nat} (B : Basis (Fin r) F V)
    (encode : V → Bits m) (decode : Bits m → V)
    (correct : ∀ x, decode (encode x) = x) : r ≤ m := by
  let D : Decoder r V := B.equivFun.symm.toLinearMap
  apply cut_width D B.equivFun.symm.injective
    (fun x => encode (D x)) decode
  intro x
  exact correct (D x)

theorem basis_achievable {r : Nat} (B : Basis (Fin r) F V) :
    ∃ (encode : V → Bits r) (decode : Bits r → V),
      ∀ x, decode (encode x) = x :=
  ⟨B.equivFun, B.equivFun.symm, fun x => B.equivFun.symm_apply_apply x⟩
end Cut

end EVALSA12
#print axioms EVALSA12.transfer_on_columns
#print axioms EVALSA12.accumulate_transfer
#print axioms EVALSA12.basis_transfer
#print axioms EVALSA12.tree_correct
#print axioms EVALSA12.root_correct
#print axioms EVALSA12.cut_cardinality
#print axioms EVALSA12.pow_two_strict
#print axioms EVALSA12.cut_width
#print axioms EVALSA12.basis_optimal
#print axioms EVALSA12.basis_achievable
