import Init
namespace Bounds

-- Action order simp, positive, split, ring, apply, rewrite
-- Root order 22b0a214b926c3a4, 2c3904be77fa5ecf, b655788ed2c76830, cfce0b314a3c9c12, d71a5722fb088348, d79e1e7d1fb07132, dbce98b695758d38, e5673d8e269364c6
-- Atom order abs, add, derivative, function, instance, local_proof, many_ids, mul, one, pow, sum, zero

def leq (i : Fin 8) : Bool :=
  match i.val with
  | 0 => false
  | 1 => false
  | 2 => false
  | 3 => true
  | 4 => false
  | 5 => true
  | 6 => true
  | _ => false

def bit (b : Fin 12) (i : Fin 8) : Bool :=
  match b.val with
  | 0 => (i.val == 6)
  | 1 => (i.val == 1) || (i.val == 4) || (i.val == 7)
  | 2 => (i.val == 4) || (i.val == 7)
  | 3 => false
  | 4 => (i.val == 6)
  | 5 => (i.val == 3) || (i.val == 6)
  | 6 => (i.val == 1) || (i.val == 4) || (i.val == 6) || (i.val == 7)
  | 7 => (i.val == 1) || (i.val == 2) || (i.val == 4) || (i.val == 7)
  | 8 => (i.val == 2) || (i.val == 6)
  | 9 => (i.val == 1) || (i.val == 4) || (i.val == 7)
  | 10 => false
  | _ => (i.val == 3) || (i.val == 5)

def known (i : Fin 8) (a : Fin 6) : Bool :=
  match i.val with
  | 0 => (a.val == 0) || (a.val == 5)
  | 1 => (a.val == 0) || (a.val == 5)
  | 2 => (a.val == 0) || (a.val == 5)
  | 3 => (a.val == 1)
  | 4 => (a.val == 3)
  | 5 => (a.val == 1) || (a.val == 2)
  | 6 => (a.val == 4)
  | _ => (a.val == 3)

def possible (i : Fin 8) (a : Fin 6) : Bool :=
  match i.val with
  | 0 => (a.val == 0) || (a.val == 5)
  | 1 => (a.val == 0) || (a.val == 4) || (a.val == 5)
  | 2 => (a.val == 0) || (a.val == 5)
  | 3 => (a.val == 1)
  | 4 => (a.val == 3)
  | 5 => (a.val == 1) || (a.val == 2)
  | 6 => (a.val == 4)
  | _ => (a.val == 3)

def pair (b : Fin 12) : Fin 8 × Fin 8 :=
  match b.val with
  | 0 => (0, 4)
  | 1 => (1, 4)
  | 2 => (3, 6)
  | 3 => (0, 4)
  | 4 => (0, 4)
  | 5 => (0, 4)
  | 6 => (1, 4)
  | 7 => (1, 4)
  | 8 => (0, 4)
  | 9 => (1, 4)
  | 10 => (0, 4)
  | _ => (0, 4)

theorem conflict : ∀ b : Fin 12,
    leq (pair b).1 = leq (pair b).2 ∧ bit b (pair b).1 = bit b (pair b).2 ∧
    ∀ a : Fin 6, ¬(possible (pair b).1 a = true ∧ possible (pair b).2 a = true) := by
  decide

theorem lower (ok : Fin 8 → Fin 6 → Prop)
    (bounded : ∀ i a, ok i a → possible i a = true)
    (b : Fin 12) (f : Bool → Bool → Fin 6) :
    ¬∀ i, ok i (f (leq i) (bit b i)) := by
  intro h
  obtain ⟨op, feature, disjoint⟩ := conflict b
  have left := bounded _ _ (h (pair b).1)
  rw [op, feature] at left
  exact disjoint _ ⟨left, bounded _ _ (h (pair b).2)⟩

def choose (isLe x : Bool) : Fin 6 :=
  if isLe then (if x then 4 else 1) else (if x then 3 else 5)

def extra (i : Fin 8) : Bool :=
  if leq i then bit 0 i else bit 2 i

theorem covers : ∀ i, known i (choose (leq i) (extra i)) = true := by
  decide

theorem upper (ok : Fin 8 → Fin 6 → Prop)
    (certified : ∀ i a, known i a = true → ok i a) :
    ∀ i, ok i (choose (leq i) (extra i)) :=
  fun i => certified i _ (covers i)

theorem coarse (ok : Fin 8 → Fin 6 → Prop)
    (bounded : ∀ i a, ok i a → possible i a = true) (f : Bool → Fin 6) :
    ¬∀ i, ok i (f (leq i)) :=
  lower ok bounded 0 (fun op _ => f op)

#print axioms conflict
#print axioms lower
#print axioms covers
#print axioms upper
#print axioms coarse
end Bounds
