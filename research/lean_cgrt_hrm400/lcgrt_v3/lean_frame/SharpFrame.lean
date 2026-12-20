import Forcing

namespace Race.Frame
noncomputable section
local infix:50 " ≼ " => relates
variable {n : ℕ} {X : Type*} {D : Chain X} {v : ℕ → Set X}

theorem application (D : Chain X) (v : ℕ → Set X) (w : Word) (x : Term) :
    eval D.sys v (Route.wrap w x) = D.run w (eval D.sys v x) :=
  D.sys.append _ _ _

/-- A failure at the root forces one nonempty difference per word class.
    This argument applies on infinite spaces as well. -/
theorem necessary (h : Witness D v (rules n) (lhs n) (rhs n)) :
    ∃ f : World n → X, Function.Injective f := by
  have each (p : World n) : ∃ z : X, z ∈ eval D.sys v (yes p) ∧ z ∉ eval D.sys v (no p) := by
    by_contra! e
    apply h.2
    have a := h.1 (lhs n) (Route.wrap (rep p) (yes p)) (.inl (.inl ⟨p,rfl⟩))
    have b := h.1 (Route.wrap (rep p) (no p)) (rhs n) (.inl (.inr ⟨p,rfl⟩))
    rw [application] at a b
    have sub : eval D.sys v (yes p) ⊆ eval D.sys v (no p) := fun {x} m => e x m
    exact a.trans ((D.sys.monotone (rep p) sub).trans b)
  choose f pos neg using each
  have sep {p q : World n} (e : f p = f q) : p ≼ q := by
    by_contra bad
    have a := h.1 (yes p) (no q) (.inr ⟨⟨(p,q),bad⟩,rfl⟩) (pos p)
    rw [e] at a
    exact neg q a
  exact ⟨f,fun _ _ e => antisymm (sep e) (sep e.symm)⟩

/-- Uniform bound over all finite premise sets and all variable counts. -/
def Enough (n k : ℕ) : Prop :=
  ∀ (R : Set (Term × Term)) (_ : R.Finite) (a b : Term),
    Fits n (fun u v => (u,v) ∈ R) → Bounded n a.1 → Bounded n b.1 →
    ¬Meaning (fun u v => (u,v) ∈ R) a b →
    ∃ (Y : Type) (_ : Fintype Y) (T : Chain Y) (w : ℕ → Set Y),
      Fintype.card Y ≤ k ∧ Witness T w (fun u v => (u,v) ∈ R) a b

theorem sharp (n k : ℕ) : Enough n k ↔ size n ≤ k := by
  constructor
  · intro h
    have bad : ¬Meaning (rules n) (lhs n) (rhs n) :=
      fun m => (attained n).2 (m _ _ _ (attained n).1)
    obtain ⟨Y,F,T,w,bound,c⟩ := h (clauses n) (finite_rules n) (lhs n) (rhs n) (fits n)
      (by simp [lhs,yes,Bounded,peak]) (by simp [rhs,no,Bounded,peak]) bad
    obtain ⟨f,i⟩ := necessary (D := T) (v := w) (n := n) c
    exact (Fintype.card_le_of_injective f i).trans bound
  · intro k R _ a b e u v bad
    refine ⟨World n,inferInstance,space n,_,k,counterexample e u v ?_⟩
    exact fun r => bad ((complete e u v).mpr (Free.iff_route.mpr r))

def signed (z : Bool × World n) : Set (Model.Point n) :=
  if z.1 then z.2.val else z.2.valᶜ

theorem disjoint (p q : World n) : p.val ≠ q.valᶜ := by
  rw [← reads p, ← reads q]
  intro h
  have e := (Model.constant (n := n) true (rep p)).mpr rfl
  rw [h] at e
  exact e ((Model.constant true (rep q)).mpr rfl)

theorem signed_inj : Function.Injective (signed (n := n)) := by
  rintro ⟨_ | _,p⟩ ⟨_ | _,q⟩ e <;> simp [signed] at e ⊢
  · exact Subtype.ext e
  · exact False.elim (disjoint q p e.symm)
  · exact False.elim (disjoint p q e)
  · exact Subtype.ext e

theorem orbit_size (n : ℕ) :
    ((Model.space n).orbit n (Model.start n)).ncard = 2 * size n := by
  have image : (Model.space n).orbit n (Model.start n) = Set.range (signed (n := n)) := by
    ext x
    constructor
    · rintro ⟨w,h,rfl | rfl⟩
      · exact ⟨(true,point w h),rfl⟩
      · exact ⟨(false,point w h),rfl⟩
    · rintro ⟨⟨_ | _,p⟩,rfl⟩
      · exact ⟨rep p,bound p,.inr (congrArg Compl.compl (reads p))⟩
      · exact ⟨rep p,bound p,.inl (reads p)⟩
  rw [image,Set.ncard_range_of_injective signed_inj]
  simp [size,Nat.card_eq_fintype_card]

theorem orbit_bound (D : Chain X) (s : Set X) (n : ℕ) :
    (D.orbit n s).ncard ≤ 2 * size n := by
  rw [← orbit_size]
  exact (D.largest s n).2

#print axioms attained
#print axioms necessary
#print axioms sharp
#print axioms orbit_size
#print axioms orbit_bound
end
end Race.Frame
