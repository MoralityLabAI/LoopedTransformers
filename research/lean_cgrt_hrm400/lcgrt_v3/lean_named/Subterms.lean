import Generators

/-! A subterm property for conditional inequalities. No bound on word length,
number of variables or number of levels is needed for the order-theoretic part. -/
namespace Race.Named

def node (s : Bool) (i : ℕ) (x : Term) : Term := ((s,i)::x.1,x.2)

variable {S : Set Term} {H : Facts} {a b : Term}

structure Scope (S : Set Term) (H : Facts) : Prop where
  tail : ∀ {s i x}, node s i x ∈ S → x ∈ S
  facts : ∀ {x y}, H x y → x ∈ S ∧ y ∈ S

inductive Derive (S : Set Term) (H : Facts) : Term → Term → Prop where
  | refl {x} : x ∈ S → Derive S H x x
  | fact {x y} : H x y → Derive S H x y
  | trans {x y z} : Derive S H x y → Derive S H y z → Derive S H x z
  | grow {i x} : node true i x ∈ S → Derive S H x (node true i x)
  | drop {i x} : node false i x ∈ S → Derive S H (node false i x) x
  | zeroC {x} : node true 0 x ∈ S → Derive S H (node true 0 x) x
  | zeroI {x} : node false 0 x ∈ S → Derive S H x (node false 0 x)
  | left {i j x y} : i ≤ j → node true i x ∈ S → Derive S H x (node true j y) →
      Derive S H (node true i x) (node true j y)
  | right {i j x y} : i ≤ j → node false i x ∈ S → Derive S H (node false j y) x →
      Derive S H (node false j y) (node false i x)

theorem confined (sc : Scope S H) (h : Derive S H a b) : a ∈ S ∧ b ∈ S := by
  induction h with
  | refl e => exact ⟨e,e⟩
  | fact e => exact sc.facts e
  | trans _ _ h k => exact ⟨h.1,k.2⟩
  | grow e | zeroI e => exact ⟨sc.tail e,e⟩
  | drop e | zeroC e => exact ⟨e,sc.tail e⟩
  | left _ e _ h => exact ⟨e,h.2⟩
  | right _ e _ h => exact ⟨h.1,e⟩

theorem sound (h : Derive S H a b) : Valid H a b := by
  intro Y inst D v facts
  induction h with
  | refl => exact le_rfl
  | fact e => exact facts _ _ e
  | trans _ _ h k => exact le_trans h k
  | grow e => exact D.expand _ _
  | drop e => exact D.shrink _ _
  | zeroC e => exact (D.zero true _).le
  | zeroI e => exact (D.zero false _).ge
  | left e _ _ h => exact closeLeft D _ _ e h
  | right e _ _ h => exact openRight D _ _ e h

variable (S H) in
def principal (x : Term) : Set Term := {y | Derive S H y x}

theorem incl (h : Derive S H a b) : principal S H a ⊆ principal S H b :=
  fun _ e => Derive.trans e h

theorem reflect (e : a ∈ S) (h : principal S H a ⊆ principal S H b) : Derive S H a b :=
  h (Derive.refl e)

variable (S H) in
def canonical : Family Term where
  cap := Set.univ
  gen s i := {B | ∃ j x, i ≤ j ∧ node s j x ∈ S ∧ B = principal S H (node s j x)}
  sub := by
    rintro s i j e B ⟨k,x,d,t,rfl⟩
    exact ⟨k,x,le_trans e d,t,rfl⟩

theorem atNode (sc : Scope S H) {s i x} (e : node s i x ∈ S) :
    (canonical S H).sys.op s i (principal S H x) = principal S H (node s i x) := by
  have t := sc.tail e
  have g : principal S H (node s i x) ∈ (canonical S H).gen s i :=
    ⟨i,x,le_rfl,e,rfl⟩
  cases i with
  | zero =>
    rw [System.zero]
    cases s
    · exact Set.Subset.antisymm (incl (.zeroI e)) (incl (.drop e))
    · exact Set.Subset.antisymm (incl (.grow e)) (incl (.zeroC e))
  | succ i =>
    cases s
    · refine Set.Subset.antisymm ?_ ((canonical S H).under g (incl (.drop e)))
      change (canonical S H).lower _ _ ⊆ _
      rintro z ⟨_,⟨j,y,d,m,rfl⟩,k,h⟩
      exact Derive.trans h (.right d e (reflect m k))
    · refine Set.Subset.antisymm ((canonical S H).cover g (incl (.grow e))) ?_
      change _ ⊆ (canonical S H).upper _ _
      refine fun z h => .inr ⟨Set.mem_univ _,?_⟩
      rintro _ ⟨j,y,d,m,rfl⟩ k
      exact Derive.trans h (.left d e (reflect t k))

theorem interpret (sc : Scope S H) (e : a ∈ S) :
    eval (canonical S H).sys (fun i => principal S H ([],i)) a = principal S H a := by
  rcases a with ⟨w,i⟩
  induction w with
  | nil => rfl
  | cons l w ih =>
    rcases l with ⟨s,j⟩
    change (canonical S H).sys.op s j (eval (canonical S H).sys (fun k => principal S H ([],k)) (w,i)) = _
    rw [ih (sc.tail (x := (w,i)) e)]
    exact atNode sc (x := (w,i)) e

theorem exact_order (sc : Scope S H) (ha : a ∈ S) (hb : b ∈ S) :
    Derive S H a b ↔ Valid H a b := by
  refine ⟨sound,fun h => reflect ha ?_⟩
  have r := h _ (canonical S H).sys (fun i => principal S H ([],i)) (by
    intro x y e
    rw [interpret sc (sc.facts e).1,interpret sc (sc.facts e).2]
    exact incl (.fact e))
  rwa [interpret sc ha, interpret sc hb] at r

def terms (rs : Block.Rules) (a b : Term) : List Term :=
  ((a,b)::rs).flatMap fun p => [p.1,p.2]

def names (rs : Block.Rules) (a b : Term) : Set Term :=
  {x | ∃ y ∈ terms rs a b, x.2 = y.2 ∧ x.1 ∈ y.1.tails}

variable {rs : Block.Rules}

theorem listed {x : Term} (h : x ∈ terms rs a b) : x ∈ names rs a b :=
  ⟨x,h,rfl,by simp⟩

theorem finite (rs : Block.Rules) (a b : Term) : (names rs a b).Finite := by
  let ts := (terms rs a b).flatMap fun y => y.1.tails.map fun w => (w,y.2)
  apply (List.finite_toSet ts).subset
  rintro ⟨w,i⟩ ⟨y,m,e,h⟩
  exact List.mem_flatMap.mpr ⟨y,m,List.mem_map.mpr ⟨w,h,Prod.ext rfl e.symm⟩⟩

theorem scope_names (rs : Block.Rules) (a b : Term) : Scope (names rs a b) (Block.facts rs) where
  tail := by
    rintro s i x ⟨y,h,e,d⟩
    refine ⟨y,h,e,(List.mem_tails _ _).mpr ?_⟩
    obtain ⟨u,t⟩ := (List.mem_tails _ _).mp d
    exact ⟨u ++ [(s,i)],by rw [List.append_assoc]; exact t⟩
  facts := by
    intro x y h
    have m : (x,y) ∈ (a,b)::rs := .tail _ h
    exact ⟨listed (List.mem_flatMap.mpr ⟨_,m,by simp⟩),
      listed (List.mem_flatMap.mpr ⟨_,m,by simp⟩)⟩

theorem subterms {n : ℕ} (f : Frame.Fits n (Block.facts rs)) (ha : Bounded n a.1)
    (hb : Bounded n b.1) :
    Derive (names rs a b) (Block.facts rs) a b ↔ Frame.Meaning (Block.facts rs) a b := by
  rw [Frame.complete f ha hb]
  exact exact_order (scope_names rs a b) (listed (by simp [terms])) (listed (by simp [terms]))

#print axioms confined
#print axioms finite
#print axioms exact_order
#print axioms subterms
end Race.Named
