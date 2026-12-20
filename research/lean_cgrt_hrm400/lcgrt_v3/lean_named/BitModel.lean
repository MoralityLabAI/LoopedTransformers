import Subterms

/-! A bit vector certificate describes an ordered system. No assumption about
how it was generated, preorder laws or saturation is required. -/
namespace Race.Named.Masks
open Block

def bits (a : ℕ) : Set ℕ := {j | a.testBit j = true}

theorem band (a b : ℕ) : bits (a &&& b) = bits a ∩ bits b := by
  ext j
  simp [bits,Nat.testBit_and]

theorem bor (a b : ℕ) : bits (a ||| b) = bits a ∪ bits b := by
  ext j
  simp [bits,Nat.testBit_or]

def sub (a b : ℕ) : Bool := (a &&& b) == a

@[simp] theorem sub_ok (a b : ℕ) : sub a b = true ↔ bits a ⊆ bits b := by
  rw [sub,beq_iff_eq]
  constructor
  · intro h
    have e := band a b
    rw [h] at e
    exact fun j hj => (show j ∈ bits a ∩ bits b from e ▸ hj).2
  · intro h
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_and]
    cases e : a.testBit i with
    | false => rfl
    | true => simp [show b.testBit i = true from h e]

abbrev Gens := List (ℕ × ℕ)
def sets (gs : Gens) (i : ℕ) : Set (Set ℕ) :=
  {b | ∃ p ∈ gs, i ≤ p.1 ∧ bits p.2 = b}

structure Model where
  cap : ℕ
  cs : Gens
  os : Gens
  vars : List ℕ

def Model.F (M : Model) : Family ℕ where
  cap := bits M.cap
  gen s := sets (if s then M.cs else M.os)
  sub := by
    rintro s i j d b ⟨p,g,e,rfl⟩
    exact ⟨p,g,le_trans d e,rfl⟩

def meet (cap i a : ℕ) : Gens → ℕ
  | [] => cap
  | (k,b)::gs =>
    if i ≤ k ∧ sub a b then b &&& meet cap i a gs else meet cap i a gs

def join (i a : ℕ) : Gens → ℕ
  | [] => 0
  | (k,b)::gs =>
    if i ≤ k ∧ sub b a then b ||| join i a gs else join i a gs

theorem meet_ok (cap i a : ℕ) (gs : Gens) (x : ℕ) :
    x ∈ bits (meet cap i a gs) ↔ x ∈ bits cap ∧
      ∀ p ∈ gs, i ≤ p.1 → bits a ⊆ bits p.2 → x ∈ bits p.2 := by
  induction gs with
  | nil => simp [meet]
  | cons p gs ih =>
    rcases p with ⟨k,b⟩
    rw [meet]
    split
    · rename_i g
      rw [band,Set.mem_inter_iff,ih]
      simp only [sub_ok] at g
      simp only [List.forall_mem_cons]
      grind
    · rename_i g
      rw [ih]
      simp only [sub_ok] at g
      simp only [List.forall_mem_cons]
      grind

theorem join_ok (i a : ℕ) (gs : Gens) (x : ℕ) :
    x ∈ bits (join i a gs) ↔ ∃ p ∈ gs, i ≤ p.1 ∧ bits p.2 ⊆ bits a ∧ x ∈ bits p.2 := by
  induction gs with
  | nil => simp [join,bits]
  | cons p gs ih =>
    rcases p with ⟨k,b⟩
    rw [join]
    split
    · rename_i g
      rw [bor,Set.mem_union,ih]
      simp only [sub_ok] at g
      simp only [List.exists_mem_cons_iff]
      grind
    · rename_i g
      rw [ih]
      simp only [sub_ok] at g
      simp only [List.exists_mem_cons_iff]
      grind

def op (M : Model) : Bool → ℕ → ℕ → ℕ
  | _,0,a => a
  | true,k+1,a => a ||| meet M.cap (k+1) a M.cs
  | false,k+1,a => join (k+1) a M.os

theorem op_ok (M : Model) (s : Bool) (k a : ℕ) :
    bits (op M s k a) = M.F.sys.op s k (bits a) := by
  cases k with
  | zero => rw [System.zero,op]
  | succ k =>
    cases s
    · ext x
      rw [op,join_ok]
      change _ ↔ ∃ b ∈ sets M.os (k+1), b ⊆ bits a ∧ x ∈ b
      constructor
      · rintro ⟨p,g,e,h,m⟩
        exact ⟨_,⟨p,g,e,rfl⟩,h,m⟩
      · rintro ⟨_,⟨p,g,e,rfl⟩,h,m⟩
        exact ⟨p,g,e,h,m⟩
    · rw [op,bor]
      change _ = bits a ∪ {x | x ∈ bits M.cap ∧ ∀ b ∈ sets M.cs (k+1), bits a ⊆ b → x ∈ b}
      apply congrArg (bits a ∪ ·)
      ext x
      rw [meet_ok]
      refine and_congr_right fun _ => ⟨?_,?_⟩
      · rintro h _ ⟨p,g,e,rfl⟩
        exact h _ g e
      · exact fun h p g e => h _ ⟨p,g,e,rfl⟩

def value (M : Model) (t : Term) :=
  t.1.foldr (fun p => op M p.1 p.2) (M.vars[t.2]?.getD 0)

def env (M : Model) (i : ℕ) := bits (M.vars[i]?.getD 0)

theorem value_ok (M : Model) (t : Term) : bits (value M t) = eval M.F.sys (env M) t := by
  rcases t with ⟨w,i⟩
  induction w with
  | nil => rfl
  | cons p w ih =>
    change bits (op M p.1 p.2 (value M (w,i))) = _
    rw [op_ok,ih]
    rfl

def inside (n : ℕ) (t : Term) := decide (peak false t.1 ≤ n ∧ peak true t.1 ≤ n)

def check (n : ℕ) (rs : Rules) (a b : Term) (M : Model) :=
  (inside n a && inside n b) && !(sub (value M a) (value M b)) &&
    rs.all fun (u,v) => (inside n u && inside n v) && sub (value M u) (value M v)

theorem witness (n : ℕ) (rs : Rules) (a b : Term) (M : Model)
    (h : check n rs a b M) :
    Frame.Witness (Frame.space n) (Frame.label n (Route (facts rs) a)) (facts rs) a b := by
  simp only [check,inside,Bool.and_eq_true,decide_eq_true_iff,List.all_eq_true,
    Bool.not_eq_true',Bool.eq_false_iff,sub_ok,value_ok] at h
  obtain ⟨⟨⟨ha,hb⟩,bad⟩,g⟩ := h
  refine Frame.counterexample (fun x y e => (g (x,y) e).1) ha hb (fun d => bad ?_)
  rw [sub_ok,value_ok,value_ok]
  exact d.sound M.F.sys (env M) (fun x y e => (g (x,y) e).2)

#print axioms op_ok
#print axioms witness
end Race.Named.Masks
