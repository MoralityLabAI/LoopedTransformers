import LeanOrder
import Mathlib.Order.Closure

/-! Concrete systems for Lean goals. Index 0 is always identity. -/
namespace Race.Native
variable {X Y Z : Type*}

def pair [PartialOrder X] (c i : X → X)
    (cm : Monotone c) (im : Monotone i) (cu : ∀ x, x ≤ c x) (il : ∀ x, i x ≤ x)
    (cc : ∀ x, c (c x) = c x) (ii : ∀ x, i (i x) = i x) : System X where
  op
    | _, 0 => id
    | true, _ + 1 => c
    | false, _ + 1 => i
  mono := by rintro (_ | _) (_ | _) <;> first | exact monotone_id | exact cm | exact im
  idem := by rintro (_ | _) (_ | _) x <;> first | rfl | exact cc x | exact ii x
  zero := by intro s x; cases s <;> rfl
  inc := by rintro (_ | _) (_ | _) h x <;> first | exact le_rfl | exact cu x | omega
  dec := by rintro (_ | _) (_ | _) h x <;> first | exact le_rfl | exact il x | omega

def bounds [Lattice X] (a b : X) : System X :=
  pair (a ⊔ ·) (b ⊓ ·)
    (fun _ _ h => sup_le_sup_left h a) (fun _ _ h => inf_le_inf_left b h)
    (fun _ => le_sup_right) (fun _ => inf_le_right)
    (by intro x; rw [← sup_assoc, sup_idem]) (by intro x; rw [← inf_assoc, inf_idem])

def plain (X : Type*) [PartialOrder X] : System X :=
  pair id id monotone_id monotone_id (fun _ => le_rfl) (fun _ => le_rfl)
    (fun _ => rfl) (fun _ => rfl)

def closing [PartialOrder X] (c : ClosureOperator X) : System X :=
  pair c id c.monotone monotone_id c.le_closure (fun _ => le_rfl)
    c.idempotent (fun _ => rfl)

def operators [PartialOrder X] (c : ClosureOperator X) (i : ClosureOperator Xᵒᵈ) : System X :=
  pair c (fun x => i x) c.monotone (fun _ _ h => i.monotone h) c.le_closure
    i.le_closure c.idempotent i.idempotent

def adjoints [PartialOrder X] [Preorder Y] [Preorder Z]
    {l : X → Y} {u : Y → X} {a : Z → X} {b : X → Z}
    (g : GaloisConnection l u) (h : GaloisConnection a b) : System X :=
  pair (u ∘ l) (a ∘ b) (g.monotone_u.comp g.monotone_l) (h.monotone_l.comp h.monotone_u)
    g.le_u_l h.l_u_le (fun x => g.u_l_u_eq_u (l x)) (fun x => h.l_u_l_eq_l (b x))

def spaces (X : Type*) [TopologicalSpace X] : System (Set X) :=
  pair closure interior (fun _ _ h => closure_mono h) (fun _ _ h => interior_mono h)
    (fun _ => subset_closure) (fun _ => interior_subset)
    (fun _ => closure_closure) (fun _ => interior_interior)

theorem removeClosure [PartialOrder X] (D : System X) (k : Nat) (x y : X)
    (h : x ≤ D.op true k y) : D.op true k x ≤ D.op true k y :=
  (D.mono true k h).trans_eq (D.idem true k y)

theorem removeInterior [PartialOrder X] (D : System X) (k : Nat) (x y : X)
    (h : D.op false k x ≤ y) : D.op false k x ≤ D.op false k y :=
  (D.idem false k x).symm.le.trans (D.mono false k h)

theorem topEdge [PartialOrder X] [OrderTop X] (x : X) : x ≤ ⊤ := le_top
theorem botEdge [PartialOrder X] [OrderBot X] (x : X) : ⊥ ≤ x := bot_le

#print axioms pair
#print axioms plain
#print axioms closing
#print axioms bounds
#print axioms operators
#print axioms adjoints
#print axioms spaces
end Race.Native
