import Init

namespace Bounded

/-- Coextension is explicit. Positive receipts alone only give one direction. -/
theorem obstruction {S O A : Type} (phi : S → O) (ok table : S → A → Prop)
    (s t : S) (same : phi s = phi t)
    (audit : ∀ u, u = s ∨ u = t → ∀ a, table u a ↔ ok u a)
    (solvable : (∃ a, table s a) ∧ (∃ b, table t b))
    (apart : ∀ a, table s a → table t a → False) :
    ((∃ a, ok s a) ∧ (∃ b, ok t b)) ∧
    ¬ ∃ f : O → A, ok s (f (phi s)) ∧ ok t (f (phi t)) := by
  have hs := audit s (.inl rfl)
  have ht := audit t (.inr rfl)
  obtain ⟨⟨a, ha⟩, ⟨b, hb⟩⟩ := solvable
  refine ⟨⟨⟨a,(hs a).mp ha⟩,⟨b,(ht b).mp hb⟩⟩, ?_⟩
  rintro ⟨f, h, k⟩
  rw [same] at h
  exact apart _ ((hs _).mpr h) ((ht _).mpr k)

/-- Repeating a deterministic transition with the same input cannot split a fiber. -/
theorem iterate_same {O H : Type} (step : O → H → H) (init : O → H)
    {x y : O} (e : x = y) (n : Nat) :
    Nat.rec (motive := fun _ => H) (init x) (fun _ => step x) n =
    Nat.rec (motive := fun _ => H) (init y) (fun _ => step y) n := by
  cases e
  rfl

/-- Merely small distance is insufficient. Both decisions must be unchanged
    at an actual common perturbation. -/
theorem robust {O A : Type} (decode : O → A) (B : O → O → Prop) (x y z : O)
    (hx : B x z) (hy : B y z)
    (rx : ∀ w, B x w → decode x = decode w)
    (ry : ∀ w, B y w → decode y = decode w) : decode x = decode y :=
  (rx z hx).trans (ry z hy).symm

/-- The side of the input hypothesis is erased. Action false commits to
    Or.inl and true commits to Or.inr. After committing, any *uniform*
    continuation proving the selected side is allowed. -/
def ok (s a : Bool) : Prop :=
  ∀ P Q : Prop, (if s then Q else P) → (if a then Q else P)

theorem complete (s a : Bool) : (s = a) ↔ ok s a := by
  constructor
  · intro h
    subst a
    exact fun _ _ h => h
  · intro h
    cases s <;> cases a
    · rfl
    · exact False.elim (h True False True.intro)
    · exact False.elim (h False True True.intro)
    · rfl

theorem witness :
    ((∃ a, ok false a) ∧ (∃ b, ok true b)) ∧
    ¬ ∃ f : Unit → Bool, ok false (f ()) ∧ ok true (f ()) :=
  obstruction (fun _ => ()) ok (fun s a => s = a) false true rfl
    (fun s _ => complete s) ⟨⟨false,rfl⟩,⟨true,rfl⟩⟩
    (fun _ h k => Bool.false_ne_true (h.trans k.symm))

theorem one_bit : ∃ f : Bool → Bool, ∀ s, ok s (f s) :=
  ⟨id, fun s => (complete s s).mp rfl⟩

theorem leftProof (P Q : Prop) (h : P) : P ∨ Q := by
  left
  exact h
theorem rightProof (P Q : Prop) (h : Q) : P ∨ Q := by
  right
  exact h

#print axioms obstruction
#print axioms iterate_same
#print axioms robust
#print axioms complete
#print axioms witness
#print axioms one_bit
#print axioms leftProof
#print axioms rightProof
end Bounded
