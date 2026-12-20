import WordFrame

namespace Race.Frame
noncomputable section
open Route
variable {n : ℕ} {H : Facts} {a b : Term}
local infix:50 " ≼ " => relates

theorem step_eq (p : World n) (s : Bool) {k : ℕ} (hk : k ≤ n) :
    Below (rep (move p s k)) (rep p ++ [(s,k)]) ∧
    Below (rep p ++ [(s,k)]) (rep (move p s k)) := by
  constructor <;> apply Cut.from_all <;> intro Y inst D x <;>
    rw [run_move,System.append,min_eq_left hk] <;> exact le_rfl

def Up (A : Term → Prop) : Prop :=
  ∀ {u v : Word} {i : ℕ}, Below u v → A (u,i) → A (v,i)

def label (n : ℕ) (A : Term → Prop) (i : ℕ) : Set (World n) :=
  {p | A (rep p,i)}

theorem truth {A : Term → Prop} (up : Up A) (w : Word) (hw : Bounded n w)
    (i : ℕ) (p : World n) :
    p ∈ (space n).run w (label n A i) ↔ A (rep p ++ w,i) := by
  induction w generalizing p with
  | nil => simp [label]
  | cons l w ih =>
    rcases l with ⟨s,k⟩
    have g : k ≤ n ∧ Bounded n w := by
      cases s <;> simp [Bounded,peak] at hw ⊢ <;> omega
    have eq (u : Bool) : (p' : World n) → p' = move p u k →
        (p' ∈ (space n).run w (label n A i) ↔ A (rep p ++ (u,k)::w,i)) := by
      rintro _ rfl
      rw [ih g.2]
      have h := step_eq p u g.1
      have f := h.1.post w
      have b := h.2.post w
      rw [List.append_assoc,List.singleton_append] at f b
      exact ⟨up f,up b⟩
    have mono {q r : World n} (e : q ≼ r) (h : q ∈ (space n).run w (label n A i)) :
        r ∈ (space n).run w (label n A i) :=
      (ih g.2 r).mpr (up (Below.post w e) ((ih g.2 q).mp h))
    cases s
    · rw [Chain.interior_cons,at_I,← eq false _ rfl]
      exact ⟨fun h => h _ (endpoint false k p), fun h _ e => mono e.1 h⟩
    · rw [Chain.closure_cons,at_C,← eq true _ rfl]
      exact ⟨fun ⟨_,e,h⟩ => mono e.2 h,fun h => ⟨_,endpoint true k p,h⟩⟩

theorem truth_root {A : Term → Prop} (up : Up A) (x : Term) (hx : Bounded n x.1) :
    root n ∈ eval (space n).sys (label n A) x ↔ A x := by
  rcases x with ⟨w,i⟩
  rw [show eval _ _ (w,i) = (space n).run w (label n A i) from rfl, truth up w hx]
  have eq (Y : Type) [PartialOrder Y] (D : System Y) (y : Y) :
      D.run (rep (root n) ++ w) y = D.run w y := by rw [System.append,run_root]
  exact ⟨up (Cut.from_all fun _ _ D t => (eq _ D t).le),
    up (Cut.from_all fun _ _ D t => (eq _ D t).ge)⟩

def Fits (n : ℕ) (H : Facts) := ∀ u v, H u v → Bounded n u.1 ∧ Bounded n v.1

def Holds {X : Type*} (D : Chain X) (v : ℕ → Set X) (H : Facts) :=
  ∀ a b, H a b → eval D.sys v a ⊆ eval D.sys v b

def Witness {X : Type*} (D : Chain X) (v : ℕ → Set X) (H : Facts) (a b : Term) :=
  Holds D v H ∧ ¬eval D.sys v a ⊆ eval D.sys v b

def Meaning (H : Facts) (a b : Term) :=
  ∀ (X : Type) (D : Chain X) (v : ℕ → Set X), Holds D v H → eval D.sys v a ⊆ eval D.sys v b

/-- Any upward closed inductive invariant gives an actual topological valuation. -/
theorem realize {A : Term → Prop} (up : Up A) (f : Fits n H)
    (closed : ∀ x y, H x y → ∀ w, A (wrap w x) → A (wrap w y)) :
    Holds (space n) (label n A) H := by
  rintro ⟨u,i⟩ ⟨v,j⟩ e p h
  exact (truth up v (f _ _ e).2 j p).mpr
    (closed _ _ e (rep p) ((truth up u (f _ _ e).1 i p).mp h))

theorem counterexample (f : Fits n H) (ha : Bounded n a.1) (hb : Bounded n b.1)
    (bad : ¬Route H a b) :
    Witness (space n) (label n (Route H a)) H a b := by
  have up : Up (Route H a) := fun h q => q.trans (.finish h)
  refine ⟨realize up f (fun _ _ e w h => h.trans (Route.lift w (.premise e))),?_⟩
  intro sub
  exact bad ((truth_root up b hb).mp (sub ((truth_root up a ha).mpr (.refl a))))

/-- The same fixed finite topological chain works for all variables and hypotheses. -/
theorem fixed (f : Fits n H) (ha : Bounded n a.1) (hb : Bounded n b.1) :
    (∀ v, Holds (space n) v H → eval (space n).sys v a ⊆ eval (space n).sys v b)
      ↔ Route H a b := by
  constructor
  · intro h
    by_contra bad
    have c := counterexample f ha hb bad
    exact c.2 (h _ c.1)
  · exact fun h v e => h.sound _ v e

theorem complete (f : Fits n H) (ha : Bounded n a.1) (hb : Bounded n b.1) :
    Meaning H a b ↔ Valid H a b := by
  rw [Free.iff_route]
  exact ⟨fun h => (fixed f ha hb).mp (h _ _),fun h _ D v e => h.sound D.sys v e⟩

#print axioms truth
#print axioms counterexample
#print axioms fixed
#print axioms complete
end
end Race.Frame
