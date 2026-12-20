import CountFrame

namespace Race.Frame
open Block Route
noncomputable section

def inside (n : ℕ) (t : Term) := decide (peak false t.1 ≤ n ∧ peak true t.1 ≤ n)
def validInput (n : ℕ) (rs : Rules) (a b : Term) :=
  inside n a && inside n b && rs.all (fun (x,y) => inside n x && inside n y)

def sets (n : ℕ) (s : List Term) := label n (fun t => hit s t = true)

theorem direct (n : ℕ) (rs : Rules) (s : List Term) (a b : Term)
    (good : validInput n rs a b && check rs s a b) :
    Witness (space n) (sets n s) (facts rs) a b := by
  simp only [validInput,inside,check,Bool.and_eq_true,decide_eq_true_iff,List.all_eq_true,
    Bool.not_eq_true'] at good
  obtain ⟨⟨⟨ha,hb⟩,h⟩,⟨init,c⟩,bad⟩ := good
  have up : Up (fun t => hit s t = true) := fun e g => weaker g e
  have f : Fits n (facts rs) := fun u v e => h (u,v) e
  constructor
  · apply realize up f
    exact fun x y e w => invariant c (Route.lift w (.premise e))
  · intro sub
    have g := (truth_root up b (n := n) hb).mp (sub ((truth_root up a ha).mpr init))
    exact Bool.false_ne_true (bad.symm.trans g)

def turn (x : Term) : Term := (x.1.map (fun (b,k) => (!b,k)),x.2)
def back (rs : Rules) : Rules := rs.map fun (x,y) => (turn y,turn x)
def opposite (n : ℕ) (s : List Term) := fun i => (sets n s i)ᶜ

theorem exchange {X : Type*} (D : Chain X) (v : ℕ → Set X) (t : Term) :
    eval D.sys (fun i => (v i)ᶜ) t = (eval D.sys v (turn t))ᶜ := by
  rcases t with ⟨w,i⟩
  change D.run w (v i)ᶜ = (D.run (w.map fun (b,k) => (!b,k)) (v i))ᶜ
  induction w with
  | nil => rfl
  | cons a w ih =>
    rcases a with ⟨_ | _,k⟩
    · rw [Chain.interior_cons,ih]
      exact @interior_compl X (D.top k) _
    · rw [Chain.closure_cons,ih]
      exact @closure_compl X (D.top k) _

theorem reverse (n : ℕ) (rs : Rules) (s : List Term) (a b : Term)
    (good : validInput n (back rs) (turn b) (turn a) && check (back rs) s (turn b) (turn a)) :
    Witness (space n) (opposite n s) (facts rs) a b := by
  have h := direct _ _ _ _ _ good
  constructor
  · intro x y e
    unfold opposite
    rw [exchange,exchange]
    exact Set.compl_subset_compl.mpr (h.1 _ _ (List.mem_map_of_mem e))
  · unfold opposite
    rw [exchange,exchange]
    exact fun e => h.2 (Set.compl_subset_compl.mp e)

#print axioms direct
#print axioms reverse
end
end Race.Frame
