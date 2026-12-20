import Conditional

/-! Build a chain from designated closed and open sets. Level zero is identity.
The cap on new points allows finite bit masks in a universe of arbitrary size. -/
namespace Race.Named
variable {X : Type*}

structure Family (X : Type*) where
  cap : Set X
  gen : Bool → ℕ → Set (Set X)
  sub : ∀ s {i j : ℕ}, i ≤ j → gen s j ⊆ gen s i

namespace Family
variable (F : Family X)

def upper (i : ℕ) (a : Set X) : Set X :=
  a ∪ {x | x ∈ F.cap ∧ ∀ b ∈ F.gen true i, a ⊆ b → x ∈ b}

def lower (i : ℕ) (a : Set X) : Set X :=
  {x | ∃ b ∈ F.gen false i, b ⊆ a ∧ x ∈ b}

theorem grow (i : ℕ) (a : Set X) : a ⊆ F.upper i a := fun _ h => .inl h

theorem drop (i : ℕ) (a : Set X) : F.lower i a ⊆ a := by
  rintro x ⟨b,_,h,e⟩
  exact h e

theorem cover {i : ℕ} {a b : Set X} (h : b ∈ F.gen true i) (e : a ⊆ b) :
    F.upper i a ⊆ b := by
  rintro x (m|⟨_,f⟩)
  · exact e m
  · exact f _ h e

theorem under {i : ℕ} {a b : Set X} (h : b ∈ F.gen false i) (e : b ⊆ a) :
    b ⊆ F.lower i a := fun _ m => ⟨b,h,e,m⟩

theorem up {i j : ℕ} {a b : Set X} (e : i ≤ j) (h : a ⊆ b) : F.upper i a ⊆ F.upper j b := by
  rintro x (m|⟨c,f⟩)
  · exact .inl (h m)
  · exact .inr ⟨c,fun _ g t => f _ (F.sub true e g) (h.trans t)⟩

theorem down {i j : ℕ} {a b : Set X} (e : i ≤ j) (h : a ⊆ b) : F.lower j a ⊆ F.lower i b := by
  rintro x ⟨s,g,t,m⟩
  exact ⟨s,F.sub false e g,t.trans h,m⟩

theorem twiceC (i : ℕ) (a : Set X) : F.upper i (F.upper i a) = F.upper i a := by
  apply Set.Subset.antisymm _ (F.grow _ _)
  rintro x (m|⟨c,f⟩)
  · exact m
  · exact .inr ⟨c,fun _ g t => f _ g (F.cover g t)⟩

theorem twiceI (i : ℕ) (a : Set X) : F.lower i (F.lower i a) = F.lower i a := by
  apply Set.Subset.antisymm (F.drop _ _)
  rintro x ⟨s,g,h,e⟩
  exact ⟨s,g,F.under g h,e⟩

def sys : System (Set X) where
  op
    | _, 0 => id
    | true, k+1 => F.upper (k+1)
    | false, k+1 => F.lower (k+1)
  mono := by
    rintro (_ | _) (_ | _) a b h
    · exact h
    · exact F.down le_rfl h
    · exact h
    · exact F.up le_rfl h
  idem := by
    rintro (_ | _) (_ | _) x
    · rfl
    · exact F.twiceI _ _
    · rfl
    · exact F.twiceC _ _
  zero := by intro s x; cases s <;> rfl
  inc := by
    rintro (_ | i) (_ | j) e a
    · exact le_rfl
    · exact F.grow _ _
    · omega
    · exact F.up e (Set.Subset.refl _)
  dec := by
    rintro (_ | i) (_ | j) e a
    · exact le_rfl
    · exact F.drop _ _
    · omega
    · exact F.down e (Set.Subset.refl _)

end Family

/-! Lift an inequality up to a named closure, or down from a named interior. -/
theorem closeLeft {Y : Type*} [PartialOrder Y] (D : System Y) (i j : ℕ)
    {x y : Y} (e : i ≤ j) (h : x ≤ D.op true j y) : D.op true i x ≤ D.op true j y :=
  (D.inc e x).trans ((D.mono true j h).trans_eq (D.idem true j y))

theorem openRight {Y : Type*} [PartialOrder Y] (D : System Y) (i j : ℕ)
    {x y : Y} (e : i ≤ j) (h : D.op false j y ≤ x) : D.op false j y ≤ D.op false i x :=
  (D.idem false j y).symm.le.trans ((D.mono false j h).trans (D.dec e x))

#print axioms Family.sys
end Race.Named
