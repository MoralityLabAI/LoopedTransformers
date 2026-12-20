import BitModel

/-! Any rating which increases by at most one per premise is a lower bound
certificate. It also covers cycles and repeated premises. -/
namespace Race.Named
open Block

def trivialOps : System Prop where
  op _ _ := id
  mono _ _ := monotone_id
  idem _ _ _ := rfl
  zero _ _ := rfl
  inc _ _ := le_rfl
  dec _ _ := le_rfl

theorem trivial_eval (v : ℕ → Prop) (x : Term) :
    eval trivialOps v x = v x.2 := by
  rcases x with ⟨w,i⟩
  induction w with
  | nil => rfl
  | cons l w ih => cases l; exact ih

theorem cost (r : ℕ → ℕ) (rs : Rules) (a b : Term)
    (step : ∀ x y, facts rs x y → r y.2 ≤ r x.2 + 1)
    (h : Valid (facts rs) a b) :
    r b.2 - r a.2 ≤ rs.length := by
  let starts := (rs.map fun p => r p.1.2 - r a.2).toFinset
  have sub : Finset.range (r b.2 - r a.2) ⊆ starts := by
    intro i e
    have lo := Finset.mem_range.mp e
    let k := i + r a.2
    have ha : r a.2 ≤ k := Nat.le_add_left _ _
    have hb : k < r b.2 := by unfold k; omega
    by_contra miss
    let v := fun i => r i ≤ k
    have sat : ∀ x y, facts rs x y → eval trivialOps v x ≤ eval trivialOps v y := by
      intro x y g
      rw [trivial_eval,trivial_eval]
      have neq : r x.2 ≠ k := by
        intro eq
        exact miss (List.mem_toFinset.mpr (List.mem_map.mpr ⟨(x,y),g,show r x.2 - r a.2 = i by rw [eq]; exact Nat.add_sub_cancel _ _⟩))
      have d := step x y g
      change r x.2 ≤ k → r y.2 ≤ k
      omega
    have q := h _ trivialOps v sat
    rw [trivial_eval,trivial_eval] at q
    exact (Nat.not_le_of_lt hb) (q ha)
  have z : starts.card ≤ rs.length := by
    simpa using List.toFinset_card_le (rs.map fun p => r p.1.2 - r a.2)
  simpa using le_trans (Finset.card_le_card sub) z

def validRating (n : ℕ) (r : List ℕ) (rs : Rules) (a b : Term) (d : ℕ) :=
  (Masks.inside n a && Masks.inside n b) &&
    decide (d ≤ r[b.2]?.getD 0 - r[a.2]?.getD 0) &&
    rs.all fun (x,y) => (Masks.inside n x && Masks.inside n y) &&
      decide (r[y.2]?.getD 0 ≤ r[x.2]?.getD 0 + 1)

def AtLeast (rs : Rules) (a b : Term) (d : ℕ) :=
  ∀ sub : Rules, sub ⊆ rs → Frame.Meaning (facts sub) a b → d ≤ sub.length

theorem bound (n : ℕ) (r : List ℕ) (rs : Rules) (a b : Term) (d : ℕ)
    (good : validRating n r rs a b d) : AtLeast rs a b d := by
  simp only [validRating,Masks.inside,Bool.and_eq_true,decide_eq_true_iff,
    List.all_eq_true] at good
  obtain ⟨⟨⟨ha,hb⟩,ge⟩,g⟩ := good
  intro sub inc h
  have f : Frame.Fits n (facts sub) := fun x y e => (g (x,y) (inc e)).1
  exact le_trans ge (cost (fun i => r[i]?.getD 0) sub a b
    (fun x y e => (g (x,y) (inc e)).2) ((Frame.complete f ha hb).mp h))

#print axioms cost
#print axioms bound
end Race.Named
