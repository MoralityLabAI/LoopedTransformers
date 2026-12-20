import Conditional

namespace Race.Frame
noncomputable section

local infix:50 " ≼ " => relates
variable {n : ℕ}

def atom (s : Bool) (p : World n) : ℕ := ((Fintype.equivFin (Bool × World n)) (s,p)).val
def yes (p : World n) : Term := ([],atom true p)
def no (p : World n) : Term := ([],atom false p)
def lhs (n : ℕ) := yes (root n)
def rhs (n : ℕ) := no (root n)

def clauses (n : ℕ) : Set (Term × Term) :=
  Set.range (fun p : World n => (lhs n,Route.wrap (rep p) (yes p))) ∪
  Set.range (fun p : World n => (Route.wrap (rep p) (no p),rhs n)) ∪
  Set.range (fun p : {a : World n × World n // ¬a.1 ≼ a.2} => (yes p.val.1,no p.val.2))

def rules (n : ℕ) : Facts := fun x y => (x,y) ∈ clauses n

theorem finite_rules (n : ℕ) : (clauses n).Finite :=
  ((Set.finite_range _).union (Set.finite_range _)).union (Set.finite_range _)

theorem fits (n : ℕ) : Fits n (rules n) := by
  intro x y e
  rcases e with ((⟨p,h⟩|⟨p,h⟩)|⟨p,h⟩) <;>
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj h <;>
    simp [lhs,rhs,yes,no,Route.wrap,Bounded,peak] <;> exact bound _

def pick (s : Bool) (p : World n) (w : Word) : Prop :=
  if s then Below (rep p) w else ¬Below w (rep p)

def mark (n : ℕ) (x : Term) := ∃ (s : Bool) (p : World n), atom s p = x.2 ∧ pick s p x.1

theorem mark_up (n : ℕ) : Up (mark n) := by
  rintro u v i h ⟨s,p,m,g⟩
  refine ⟨s,p,m,?_⟩
  cases s
  · exact fun a => (show ¬Below u (rep p) from g) (h.trans a)
  · exact Below.trans g h

theorem value (s : Bool) (p : World n) (w : Word) :
    mark n (w,atom s p) ↔ pick s p w := by
  constructor
  · rintro ⟨b,q,h,g⟩
    have eq := (Fintype.equivFin (Bool × World n)).injective
      (show (Fintype.equivFin _) (b,q) = (Fintype.equivFin _) (s,p) from Fin.ext h)
    cases eq
    exact g
  · exact fun h => ⟨s,p,rfl,h⟩

def valuation (n : ℕ) := label n (mark n)

theorem contains (p : World n) (b : Bool) (w : Word) (hw : Bounded n w) (q : World n) :
    q ∈ eval (space n).sys (valuation n) (w,atom b p) ↔ pick b p (rep q ++ w) :=
  (truth (mark_up n) w hw (atom b p) q).trans (value b p _)

theorem empty (p q : World n) (b : Bool) :
    q ∈ eval (space n).sys (valuation n) ([],atom b p) ↔ pick b p (rep q) := by
  simpa using contains p b [] (by simp [Bounded,peak]) q

theorem attained (n : ℕ) : Witness (space n) (valuation n) (rules n) (lhs n) (rhs n) := by
  have left {p : World n} (h : root n ≼ p) (w : Word) : Below w (rep p ++ w) := by
    apply Cut.from_all
    intro Y inst D x
    rw [System.append]
    have g := D.le_of_below h (D.run w x)
    rw [run_root] at g
    exact g
  have right {p : World n} (h : p ≼ root n) (w : Word) : Below (rep p ++ w) w := by
    apply Cut.from_all
    intro Y inst D x
    rw [System.append]
    have g := D.le_of_below h (D.run w x)
    rw [run_root] at g
    exact g
  constructor
  · intro x y e
    rcases e with ((⟨p,h⟩|⟨p,h⟩)|⟨p,h⟩) <;>
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj h <;> intro q hq
    · simp only [Route.wrap,yes,List.append_nil]
      exact (contains p true (rep p) (bound p) q).mpr
        (left ((empty (root n) q true).mp hq) _)
    · simp only [Route.wrap,no,List.append_nil] at hq
      exact (empty (root n) q false).mpr fun e =>
        (show ¬Below (rep q ++ rep p) (rep p) from
          (contains p false (rep p) (bound p) q).mp hq) (right e _)
    · exact (empty p.val.2 q false).mpr fun e =>
        p.property (trans ((empty p.val.1 q true).mp hq) e)
  · intro sub
    exact (show ¬Below (rep (root n)) (rep (root n)) from
      (empty (root n) (root n) false).mp
        (sub ((empty (root n) (root n) true).mpr (refl _)))) (refl _)

end
end Race.Frame
