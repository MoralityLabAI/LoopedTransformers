import LeanProfile

/-! Universal inequalities for words in a chain of monotone idempotents. -/
namespace Race

variable {i j : ℕ} {p q u v : Word}

theorem probe_small (i : ℕ) (w : Word) : probe i w ≤ peak true w := by
  induction w with
  | nil => exact le_rfl
  | cons l w ih =>
    rcases l with ⟨_ | _, k⟩
    · simp [probe,peak]; split <;> omega
    · simp [probe,peak]; omega

theorem probe_open (w : Word) (h : peak false w < i) : probe i w = peak true w := by
  induction w with
  | nil => rfl
  | cons a w ih =>
    rcases a with ⟨_ | _,k⟩ <;> simp [peak] at h
    · simp [peak,probe,h.1,ih h.2]
    · simp [peak,probe,ih h]

theorem probe_pre (i : ℕ) (p q : Word) : probe i p ≤ probe i (p ++ q) := by
  induction p with
  | nil => exact Nat.zero_le _
  | cons x p ih =>
    rcases x with ⟨_ | _,k⟩ <;> simp only [List.cons_append,probe]
    · split <;> omega
    · omega

theorem probe_block (p q : Word) (h : i ≤ peak false p) (pos : 0 < i) :
    probe i (p ++ q) = probe i p := by
  induction p with
  | nil => simp [peak] at h; omega
  | cons x p ih =>
    rcases x with ⟨_ | _,k⟩ <;> simp [peak] at h
    · simp only [List.cons_append,probe]
      split
      · exact ih (by omega)
      · rfl
    · simp [probe,ih h]

/-- Comparisons at thresholds already blocked by the right word. -/
def Before (p q : Word) : Prop :=
  ∀ t, 0 < t → t ≤ peak false q → probe t p ≤ probe t q

namespace System
variable {X : Type*} [PartialOrder X] (D : System X)

theorem monotone (w : Word) : Monotone (D.run w) := by
  induction w with
  | nil => exact monotone_id
  | cons a w ih => cases a; exact (D.mono _ _).comp ih

theorem small (w : Word) (x : X) (h : peak false w ≤ i) :
    D.op false i x ≤ D.run w x :=
  (D.bound i (peak true w) x h le_rfl).1

theorem big (w : Word) (x : X) (h : peak true w ≤ j) :
    D.run w x ≤ D.op true j x :=
  (D.bound (peak false w) j x le_rfl h).2

theorem shrink (i : ℕ) (x : X) : D.op false i x ≤ x :=
  D.small [] x (Nat.zero_le _)

theorem expand (j : ℕ) (x : X) : x ≤ D.op true j x :=
  D.big [] x (Nat.zero_le _)

/-- Two orientations of the same prefix comparison, with the end letters free. -/
def Pair (p q : Word) (i j : ℕ) : Prop :=
  ∀ x, D.run p (D.op false i x) ≤ D.run q (D.op true j x) ∧
    D.op false i (D.run p.reverse x) ≤ D.op true j (D.run q.reverse x)

theorem plain (a : peak false q ≤ i) (b : peak true p ≤ j)
    (h : peak true p = 0 ∨ peak false q = 0) : D.Pair p q i j := by
  intro x
  rcases h with hp | hq
  · have upper (w : Word) (e : peak true w = 0) (y : X) : D.run w y ≤ y := by
      simpa [D.zero] using D.big w y e.le
    exact ⟨(upper _ hp _).trans ((D.small q x a).trans (D.monotone q (D.expand j x))),
      (D.mono false i (upper _ (by simpa using hp) x)).trans
        ((D.small _ x (by simpa using a)).trans (D.expand j _))⟩
  · have lower (w : Word) (e : peak false w = 0) (y : X) : y ≤ D.run w y := by
      simpa [D.zero] using D.small w y e.le
    exact ⟨(D.monotone p (D.shrink i x)).trans ((D.big p x b).trans (lower q hq _)),
      (D.shrink i _).trans ((D.big _ x (by simpa using b)).trans
        (D.mono true j (lower _ (by simpa using hq) x)))⟩

theorem extend_left (u : Word) (b : peak true u ≤ j) (h : D.Pair p q k j) :
    D.Pair (p ++ (false,k)::u) q i j := by
  intro x
  rw [append,run,List.reverse_append,List.reverse_cons,List.append_assoc,List.singleton_append,
    append,run]
  constructor
  · refine (h _).1.trans (D.monotone q ?_)
    have z := (D.big u (D.op false i x) b).trans (D.mono true j (D.shrink i x))
    exact (D.mono true j z).trans_eq (D.idem true j x)
  · refine (D.shrink i _).trans ((D.big u.reverse _ (by simpa using b : peak true u.reverse ≤ j)).trans ?_)
    exact (D.mono true j (h x).2).trans_eq (D.idem true j _)

theorem extend_right (v : Word) (a : peak false v ≤ i) (h : D.Pair p q i k) :
    D.Pair p (q ++ (true,k)::v) i j := by
  intro x
  rw [append,run,List.reverse_append,List.reverse_cons,List.append_assoc,List.singleton_append,
    append,run]
  constructor
  · refine le_trans (D.monotone p ?_) (h _).1
    have z := (D.small v x a).trans (D.monotone v (D.expand j x))
    exact (D.idem false i x).symm.le.trans (D.mono false i z)
  · refine le_trans ?_ ((D.small v.reverse _ (by simpa using a : peak false v.reverse ≤ i)).trans (D.expand j _))
    exact (D.idem false i _).symm.le.trans (D.mono false i (h x).2)

theorem paired (p q : Word) (i j : ℕ) (a : peak false q ≤ i) (b : peak true p ≤ j)
    (h : Before p q) : D.Pair p q i j := by
  by_cases z : peak true p = 0 ∨ peak false q = 0
  · exact D.plain a b z
  by_cases cmp : peak false q ≤ peak false p
  · obtain ⟨l,r,e,_⟩ := peak_split false p (by omega)
    have f : Before l q := by
      intro t ht le
      exact (probe_pre t l _).trans (by rw [← e]; exact h t ht le)
    have g : max (peak true l) (peak true r) ≤ j := by
      rw [e] at b; simpa [peak] using b
    have step := paired l q (peak false p) j cmp (by omega) f
    exact (congrArg (fun w => D.Pair w q i j) e).mpr (D.extend_left r (by omega) step)
  · have c := h (peak false q) (by omega) le_rfl
    rw [probe_open p (by omega)] at c
    have d := c.trans (probe_small _ _)
    obtain ⟨l,r,e,_⟩ := peak_split true q (by omega)
    have g : max (peak false l) (peak false r) ≤ i := by
      rw [e] at a; simpa [peak] using a
    have f : Before p l := by
      intro t ht le
      have e' := congrArg (peak false) e
      simp only [peak_append,peak,Bool.true_eq_false,if_false] at e'
      rw [← probe_block l ((true,peak true q)::r) le ht, ← e]
      exact h t ht (by omega)
    have step := paired p l i (peak true q) (by omega) d f
    exact (congrArg (fun w => D.Pair p w i j) e).mpr (D.extend_right r (by omega) step)
termination_by p.length + q.length
decreasing_by
  · have := congrArg List.length e; simp at this; omega
  · have := congrArg List.length e; simp at this; omega

end System
end Race

namespace Race
variable {u v : Word} {i j : ℕ}

/-- The left and right comparisons only need the breakpoints of the two words. -/
structure Below (u v : Word) : Prop where
  low : peak false v ≤ peak false u
  high : peak true u ≤ peak true v
  left : ∀ t, 0 < t → probe t u ≤ probe t v
  right : ∀ t, 0 < t → probe t u.reverse ≤ probe t v.reverse

theorem ends_before {p q a b : Word}
    (f : ∀ t, 0 < t → probe t u ≤ probe t v) (hu : u = p ++ a) (hv : v = q ++ b) :
    Before p q := by
  intro t ht bound
  rw [← probe_block q b bound ht, ← hv]
  apply le_trans _ (f t ht)
  rw [hu]
  exact probe_pre _ _ _

namespace System
variable {X : Type*} [PartialOrder X] (D : System X)

/-- The left and right comparisons can share the same two extremal letters. -/
theorem splice (p q r s : Word) (a : D.Pair p q i j) (b : D.Pair r.reverse s.reverse i j)
    (x : X) : D.run (p ++ (false,i)::r) x ≤ D.run (q ++ (true,j)::s) x := by
  have h := (b x).2
  rw [List.reverse_reverse, List.reverse_reverse] at h
  rw [append,append,run,run]
  calc
    _ = D.run p (D.op false i (D.op false i (D.run r x))) := by rw [D.idem]
    _ ≤ D.run p (D.op false i (D.op true j (D.run s x))) := D.monotone p (D.mono _ _ h)
    _ ≤ D.run q (D.op true j (D.op true j (D.run s x))) := (a _).1
    _ = _ := by rw [D.idem]

theorem downward (x : X) (h : peak true u = 0) : D.run u x = D.op false (peak false u) x := by
  apply le_antisymm _ (D.small u x le_rfl)
  by_cases hz : peak false u = 0
  · rw [hz,D.zero]
    simpa [D.zero] using D.big u x h.le
  obtain ⟨p,r,e,_⟩ := peak_split false u (Nat.pos_of_ne_zero hz)
  have g := congrArg (peak true) e
  simp [peak,h] at g
  conv => lhs; rw [e,append,run]
  refine le_trans ?_ (D.mono false _ (show D.run r x ≤ x from ?_))
  · simpa [D.zero] using D.big p (D.op false (peak false u) (D.run r x))
      (by omega : peak true p ≤ 0)
  · simpa [D.zero] using D.big r x (by omega : peak true r ≤ 0)

/-- The frontiers are sufficient even for abstract operators. -/
theorem le_of_below (h : Below u v) (x : X) : D.run u x ≤ D.run v x := by
  have lo := h.low
  have hi := h.high
  by_cases z : peak false u = 0
  · rw [D.single x z,D.single x (by omega : peak false v = 0)]
    exact D.inc hi x
  by_cases t : peak true v = 0
  · rw [D.downward x t,D.downward x (by omega : peak true u = 0)]
    exact D.dec lo x
  obtain ⟨p,r,e,_⟩ := peak_split false u (Nat.pos_of_ne_zero z)
  obtain ⟨q,s,f,_⟩ := peak_split true v (Nat.pos_of_ne_zero t)
  have hu := congrArg (peak true) e
  have hv := congrArg (peak false) f
  simp only [peak_append, peak, Bool.true_eq_false, Bool.false_eq_true, if_false] at hu hv
  have a := ends_before h.left e f
  have eu := congrArg List.reverse e
  have ev := congrArg List.reverse f
  simp only [List.reverse_append,List.reverse_cons,List.append_assoc,List.singleton_append] at eu ev
  have b := ends_before h.right eu ev
  have g := D.paired p q (peak false u) (peak true v) (by omega) (by omega) a
  have l := D.paired r.reverse s.reverse (peak false u) (peak true v)
    (by rw [peak_reverse]; omega) (by rw [peak_reverse]; omega) b
  exact le_trans (congrArg (fun w => D.run w x) e).le
    ((D.splice p q r s g l x).trans_eq (congrArg (fun w => D.run w x) f.symm))

#print axioms le_of_below
end System

def below (u v : Word) : Bool :=
  decide (peak false v ≤ peak false u) && decide (peak true u ≤ peak true v) &&
    (cuts u v).all fun i => decide (probe i u ≤ probe i v) &&
      decide (probe i u.reverse ≤ probe i v.reverse)

theorem below_iff (u v : Word) : below u v = true ↔ Below u v := by
  simp only [below,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true]
  constructor
  · rintro ⟨⟨lo,hi⟩,h⟩
    have cover (i : ℕ) (pos : 0 < i) :
        probe i u ≤ probe i v ∧ probe i u.reverse ≤ probe i v.reverse := by
      induction i with
      | zero => omega
      | succ i ih =>
        by_cases a : i+1 ∈ cuts u v
        · exact h _ a
        have e : i ≠ 0 := by rintro rfl; exact a (by simp [cuts])
        have g : (false,i) ∉ u ++ v := by
          intro m
          exact a (List.mem_cons_of_mem _ (List.mem_map.mpr ⟨_,m,rfl⟩))
        simp at g
        rw [unchanged i u g.1,unchanged i v g.2,unchanged i u.reverse (by simpa using g.1),
          unchanged i v.reverse (by simpa using g.2)]
        exact ih (by omega)
    exact ⟨lo,hi,fun i a => (cover i a).1,fun i a => (cover i a).2⟩
  · intro h
    refine ⟨⟨h.low,h.high⟩,?_⟩
    intro i m
    have pos : 0 < i := by
      rcases List.mem_cons.mp m with rfl | m
      · omega
      obtain ⟨_,_,rfl⟩ := List.mem_map.mp m
      exact Nat.succ_pos _
    exact ⟨h.left _ pos,h.right _ pos⟩

end Race

namespace Race.Tiny

abbrev X := Option Bool
def seed : Set X := {some true}

/-- A fork with two fixed leaves, or a two-state component and an isolated point. -/
def edge (fork : Bool) (a b k : ℕ) : X → X → Prop
  | none, y => fork = true ∧ ((a < k ∧ y = some false) ∨ (b < k ∧ y = some true))
  | some c, y => fork = false ∧ (if c then a < k else b < k) ∧ y = some (!c)

def rel (f : Bool) (a b k : ℕ) (x y : X) := y = x ∨ edge f a b k x y

variable {f : Bool} {a b k l : ℕ}

theorem trans {x y z : X} (g : rel f a b k x y) (h : rel f a b k y z) : rel f a b k x z := by
  rcases g with rfl|g
  · exact h
  rcases h with rfl|h
  · exact Or.inr g
  cases x with
  | none =>
    simp [edge] at g
    rcases g with ⟨e,⟨_,rfl⟩|⟨_,rfl⟩⟩ <;> simp [edge,e] at h
  | some c =>
    rcases g with ⟨_,_,rfl⟩
    simp only [edge,Bool.not_not] at h
    exact Or.inl h.2.2

theorem up (e : k ≤ l) {x y : X} (h : rel f a b k x y) : rel f a b l x y := by
  rcases h with e|h
  · exact .inl e
  right
  rcases x with _|(_|_) <;> simp [edge] at * <;> grind

def space (f : Bool) (a b : ℕ) : Chain X where
  top k := {
    IsOpen := fun s => ∀ x ∈ s, ∀ y, rel f a b k x y → y ∈ s
    isOpen_univ := fun _ _ _ _ => Set.mem_univ _
    isOpen_inter := fun _ _ ha hb x hx y h => ⟨ha x hx.1 y h,hb x hx.2 y h⟩
    isOpen_sUnion := by
      intro family hf x hx y h
      obtain ⟨s,hs,m⟩ := Set.mem_sUnion.mp hx
      exact Set.mem_sUnion.mpr ⟨s,hs,hf s hs x m y h⟩
  }
  disc := by
    rintro s x hx y (rfl|h)
    · exact hx
    rcases x with _|(_|_) <;> simp [edge] at h
  nested := fun h _ o x hx y e => o x hx y (up h e)

theorem memC (f : Bool) (a b k : ℕ) (s : Set X) (x : X) :
    x ∈ (space f a b).C k s ↔ x ∈ s ∨ ∃ y, edge f a b k x y ∧ y ∈ s := by
  rw [Chain.C, @mem_closure_iff _ ((space f a b).top k)]
  constructor
  · intro h
    obtain ⟨y,hy,hs⟩ := h {y | rel f a b k x y} (fun _ e _ r => trans e r) (Or.inl rfl)
    rcases hy with rfl|hy
    · exact .inl hs
    · exact .inr ⟨y,hy,hs⟩
  · rintro (hx | ⟨y,hy,hs⟩) o ho hx'
    · exact ⟨x,hx',hx⟩
    · exact ⟨y,ho x hx' y (.inr hy),hs⟩

theorem memI (f : Bool) (a b k : ℕ) (s : Set X) (x : X) :
    x ∈ (space f a b).I k s ↔ x ∈ s ∧ ∀ y, edge f a b k x y → y ∈ s := by
  have g := memC f a b k sᶜ x
  unfold Chain.C at g
  rw [@closure_compl _ ((space f a b).top k)] at g
  change x ∈ @interior _ ((space f a b).top k) s ↔ _
  simpa [not_or] using not_congr g

abbrev read (f : Bool) (a b : ℕ) (w : Word) := (space f a b).run w seed

theorem leaf (a b : ℕ) (c : Bool) (w : Word) :
    some c ∈ read true a b w ↔ c = true := by
  induction w with
  | nil => simp [read,seed]
  | cons x w ih =>
    rcases x with ⟨_ | _,k⟩
    · rw [read,Chain.interior_cons,memI]
      simpa only [edge,Bool.true_eq_false,false_and,false_implies,implies_true,and_true] using ih
    · rw [read,Chain.closure_cons,memC]
      simpa only [edge,Bool.true_eq_false,false_and,exists_false,or_false] using ih

theorem left (a b : ℕ) (w : Word) :
    none ∈ read true a b w ↔ b < probe (a+1) w := by
  induction w with
  | nil => simp [read,seed,probe]
  | cons x w ih =>
    rcases x with ⟨_ | _,k⟩
    · change none ∈ (space true a b).I k (read true a b w) ↔ _
      rw [memI,ih]
      simp [edge,or_imp,forall_and,and_imp,leaf,probe]
      split <;> omega
    · change none ∈ (space true a b).C k (read true a b w) ↔ _
      rw [memC,ih]
      simp [edge,or_and_right,exists_or,and_assoc,leaf,probe]
      grind

theorem pair (a b : ℕ) (w : Word) :
    (some false ∈ read false a b w ↔ front false (a+1) (b+1) w.reverse) ∧
    (some true ∈ read false a b w ↔ front false (a+1) (b+1) w.reverse ∨
      (peak false w ≤ a ∧ peak true w ≤ b)) := by
  induction w with
  | nil => simp [read,seed,front,peak]
  | cons x w ih =>
    rcases x with ⟨_ | _,k⟩
    · rw [read,Chain.interior_cons,memI,memI,List.reverse_cons,
        Model.snoc _ _ (Nat.succ_pos _) (Nat.succ_pos _),peak_reverse,peak_reverse]
      simp only [edge,true_and,if_false,if_true,Bool.false_eq_true,Bool.not_true,
        Bool.not_false,and_imp,peak]
      unfold read at ih
      grind
    · rw [read,Chain.closure_cons,memC,memC,List.reverse_cons,
        Model.snoc _ _ (Nat.succ_pos _) (Nat.succ_pos _),peak_reverse,peak_reverse]
      simp only [edge,true_and,if_false,if_true,Bool.false_eq_true,Bool.not_true,
        Bool.not_false,and_assoc,exists_and_left,exists_eq_left,peak]
      unfold read at ih
      grind

theorem right (a b : ℕ) (w : Word) :
    some false ∈ read false a b w ↔ b < probe (a+1) w.reverse :=
  (pair a b w).1.trans (probe_spec _ _ _ (Nat.succ_pos _))

theorem high (a b : ℕ) (w : Word) (h : peak true w ≤ b) :
    some true ∈ read false a b w ↔ peak false w ≤ a := by
  rw [(pair a b w).2]
  have e : ¬front false (a+1) (b+1) w.reverse := by
    intro g
    have bad := front_peak g
    simp at bad
    omega
  simp [e,h]

end Race.Tiny

namespace Race

namespace Tiny

theorem reflect {u v : Word} (h : ∀ f a b, read f a b u ⊆ read f a b v) : Below u v := by
  have low : peak false v ≤ peak false u := by
    let b := max (peak true u) (peak true v)
    have g := (high (peak false u) b u (le_max_left _ _)).mpr le_rfl
    exact (high (peak false u) b v (le_max_right _ _)).mp (h _ _ _ g)
  have pre (i : ℕ) (hi : 0 < i) : probe i u ≤ probe i v := by
    cases i with
    | zero => omega
    | succ a =>
      by_contra! e
      have z := (left a _ v).mp (h _ _ _ ((left a (probe (a+1) v) u).mpr e))
      omega
  have top : peak true u ≤ peak true v := by
    have e := pre (peak false u + 1) (Nat.succ_pos _)
    rw [probe_open u (by omega),probe_open v (by omega)] at e
    exact e
  refine ⟨low,top,pre,?_⟩
  rintro (_|a) pos
  · omega
  by_contra! e
  have z := (right a _ v).mp (h _ _ _ ((right a (probe (a+1) v.reverse) u).mpr e))
  omega

end Tiny

def included (u v : Script) : Bool :=
  ((normal u).1 == (normal v).1) &&
    if (normal u).1 then below (normal v).2 (normal u).2 else below (normal u).2 (normal v).2

variable {u v : Script}

theorem Chain.include_of_test {X : Type*} (D : Chain X) (s : Set X)
    (h : included u v = true) : D.act s u ⊆ D.act s v := by
  simp only [included,Bool.and_eq_true,beq_iff_eq] at h
  rw [D.push,D.push,← h.1]
  have g := h.2
  split
  · rename_i e
    rw [if_pos e] at g
    exact Set.compl_subset_compl.mpr (D.sys.le_of_below ((below_iff _ _).mp g) s)
  · rename_i e
    rw [if_neg e] at g
    exact D.sys.le_of_below ((below_iff _ _).mp g) s

namespace Tiny

theorem detect (u v : Script) :
    included u v = true ↔ ∀ f a b, (space f a b).act seed u ⊆ (space f a b).act seed v := by
  constructor
  · exact fun h _ _ _ => Chain.include_of_test _ _ h
  intro h
  simp only [Chain.push] at h
  have same : (normal u).1 = (normal v).1 := by
    cases g : (normal u).1 <;> cases e : (normal v).1 <;> try rfl
    · have p := h true 0 0
      simp only [g,e,if_true,Bool.false_eq_true,if_false] at p
      exact False.elim ((p ((leaf 0 0 true _).mpr rfl)) ((leaf 0 0 true _).mpr rfl))
    · have p := h true 0 0
      simp only [g,e,if_true,Bool.false_eq_true,if_false] at p
      have z (w : Word) : some false ∉ read true 0 0 w :=
        fun m => Bool.false_ne_true ((leaf 0 0 false w).mp m)
      exact False.elim (z _ (p (z _)))
  rw [included,Bool.and_eq_true,beq_iff_eq]
  refine ⟨same,?_⟩
  simp only [← same] at h
  split
  · rename_i e
    simp only [if_pos e] at h
    exact (below_iff _ _).mpr (reflect fun f a b => Set.compl_subset_compl.mp (h f a b))
  · rename_i e
    simp only [if_neg e] at h
    exact (below_iff _ _).mpr (reflect h)

/-- All failures occur on one of two shapes with three points. -/
theorem refute (h : included u v = false) :
    ∃ f a b, ¬(space f a b).act seed u ⊆ (space f a b).act seed v := by
  by_contra! e
  exact Bool.false_ne_true (h.symm.trans ((detect u v).mpr e))

theorem universal (u v : Script) :
    included u v = true ↔ ∀ (Y : Type) (D : Chain Y) (s : Set Y), D.act s u ⊆ D.act s v := by
  constructor
  · exact fun h _ D s => D.include_of_test s h
  · exact fun h => (detect u v).mpr (fun _ _ _ => h _ _ _)

theorem size : Fintype.card X = 3 := by simp [X]

end Tiny

#print axioms Tiny.detect
#print axioms Tiny.universal
#print axioms Tiny.refute
end Race

namespace Race.Tiny
def ci : Script := [some (true,1),some (false,1)]
def ici : Script := some (false,1)::ci

theorem two {Y : Type*} [Fintype Y] (small : Fintype.card Y ≤ 2)
    (D : Chain Y) (s : Set Y) : D.act s ci ⊆ D.act s ici := by
  classical
  change D.C 1 (D.I 1 s) ⊆ D.I 1 (D.C 1 (D.I 1 s))
  intro x hx
  by_cases a : x ∈ D.I 1 s
  · apply D.mi 1 (D.up 1 (D.I 1 s))
    rwa [D.ii (show 1 ≤ 1 by omega)]
  have ex : ∃ y, y ∈ D.I 1 s := by
    obtain ⟨y,_,hy⟩ := (@mem_closure_iff _ (D.top 1) _ _).mp hx Set.univ
      (@isOpen_univ _ (D.top 1)) (Set.mem_univ _)
    exact ⟨y,hy⟩
  obtain ⟨y,hy⟩ := ex
  have full : D.C 1 (D.I 1 s) = Set.univ := by
    apply Set.eq_univ_of_forall
    intro z
    by_contra b
    have zy : z ≠ y := by rintro rfl; exact b (D.up 1 _ hy)
    have zx : z ≠ x := by rintro rfl; exact b hx
    have xy : x ≠ y := by rintro rfl; exact a hy
    have h := Finset.card_le_univ ({z,x,y} : Finset Y)
    simp [zx,zy,xy] at h
    omega
  rw [full,Chain.I,@interior_univ _ (D.top 1)]
  trivial

theorem three : ¬(space true 0 0).act seed ci ⊆ (space true 0 0).act seed ici := by
  intro h
  have hx : none ∈ read true 0 0 [(true,1),(false,1)] := (left _ _ _).mpr (by decide)
  have g := (left 0 0 [(false,1),(true,1),(false,1)]).mp (h hx)
  exact (by decide : ¬0 < probe 1 [(false,1),(true,1),(false,1)]) g

theorem sharp : IsLeast {n : ℕ | ∃ (Y : Type) (_ : Fintype Y) (D : Chain Y) (s : Set Y),
    Fintype.card Y = n ∧ ¬D.act s ci ⊆ D.act s ici} 3 := by
  refine ⟨⟨X,inferInstance,space true 0 0,seed,size,three⟩,?_⟩
  rintro n ⟨Y,F,D,s,e,h⟩
  by_contra! g
  exact h (two (by omega) D s)

#print axioms sharp
end Race.Tiny

/-! A second system acts on sets of partial words. It witnesses the cuts
    needed to interpolate an inequality at any chosen position on its right. -/
namespace Race.Cut

def Seg (k : ℕ) (p q : Word) : Prop := ∃ t : Word, q = p ++ t ∧ peak true t ≤ k

variable {p q r : Word} {i j k : ℕ}

theorem stay (p : Word) (k : ℕ) : Seg k p p := ⟨[],by simp,Nat.zero_le _⟩

theorem Seg.weaken (h : Seg i p q) (e : i ≤ j) : Seg j p q := by
  obtain ⟨t,rfl,g⟩ := h
  exact ⟨t,rfl,g.trans e⟩

theorem Seg.link (h : Seg k p q) (g : Seg k q r) : Seg k p r := by
  obtain ⟨t,rfl,a⟩ := h
  obtain ⟨s,rfl,b⟩ := g
  exact ⟨t ++ s, List.append_assoc _ _ _, by rw [peak_append]; omega⟩

/-- Saturation permits deletion of trailing interiors. -/
abbrev State := {s : Set Word // ∀ p q, Seg 0 p q → q ∈ s → p ∈ s}

def grow (k : ℕ) (s : State) : State :=
  ⟨{p | ∃ q ∈ s.val, Seg k p q}, by
    rintro p q e ⟨r,m,h⟩
    exact ⟨r,m,(e.weaken (Nat.zero_le _)).link h⟩⟩

def Anchor (k : ℕ) (w : Word) : Prop :=
  k = 0 ∨ ∃ (p : Word) (l : ℕ), w = p ++ [(false,l)] ∧ k ≤ l

def hold (k : ℕ) (s : State) : State :=
  ⟨{p | ∃ q ∈ s.val, Seg 0 p q ∧ Anchor k q}, by
    rintro p q e ⟨r,m,h,a⟩
    exact ⟨r,m,e.link h,a⟩⟩

theorem shrink (k : ℕ) (s : State) : hold k s ≤ s := by
  rintro p ⟨q,m,e,_⟩
  exact s.property p q e m

theorem grow_mono (k : ℕ) : Monotone (grow k) := by
  rintro s t u p ⟨q,m,e⟩
  exact ⟨q,u m,e⟩

theorem hold_mono (k : ℕ) : Monotone (hold k) := by
  rintro s t u p ⟨q,m,e,a⟩
  exact ⟨q,u m,e,a⟩

def machine : System State where
  op b := if b then grow else hold
  mono := by
    rintro (_|_) k
    · exact hold_mono k
    · exact grow_mono k
  idem := by
    rintro (_|_) k s
    · change hold k (hold k s) = hold k s
      refine le_antisymm (shrink _ _) ?_
      rintro p ⟨q,m,e,a⟩
      exact ⟨q,⟨q,m,stay q 0,a⟩,e,a⟩
    · change grow k (grow k s) = grow k s
      apply le_antisymm
      · rintro p ⟨q,⟨r,m,b⟩,a⟩
        exact ⟨r,m,a.link b⟩
      · exact fun p m => ⟨p,m,stay p k⟩
  zero := by
    rintro (_|_) s
    · change hold 0 s = s
      exact le_antisymm (shrink _ _) (fun p h => ⟨p,h,stay p 0,.inl rfl⟩)
    · change grow 0 s = s
      refine le_antisymm ?_ (fun p h => ⟨p,h,stay p 0⟩)
      rintro p ⟨q,h,e⟩
      exact s.property p q e h
  inc := by
    intro i j e s
    change grow i s ≤ grow j s
    rintro p ⟨q,m,h⟩
    exact ⟨q,m,h.weaken e⟩
  dec := by
    intro i j e s
    change hold j s ≤ hold i s
    rintro p ⟨q,m,h,a⟩
    refine ⟨q,m,h,?_⟩
    rcases a with rfl|⟨r,l,f,b⟩
    · exact .inl (by omega)
    · exact .inr ⟨r,l,f,by omega⟩

def start (w : Word) : State :=
  ⟨{p | Seg 0 p w},fun _ _ a b => a.link b⟩

theorem consume (p w : Word) (s : State) (m : p ++ w ∈ s.val) :
    p ∈ (machine.run w s).val := by
  induction w generalizing p with
  | nil => simpa [System.run] using m
  | cons x w ih =>
    have z := ih (p ++ [x]) (by simpa)
    rcases x with ⟨_|_,k⟩
    · change p ∈ (hold k _).val
      exact ⟨_,z,⟨[(false,k)],rfl,le_rfl⟩,.inr ⟨p,k,rfl,le_rfl⟩⟩
    · change p ∈ (grow k _).val
      exact ⟨_,z,⟨[(true,k)],rfl,by simp [peak]⟩⟩

end Race.Cut

namespace Race.Cut
variable {p q r : Word} {i j k : ℕ}

theorem from_all (h : ∀ (Y : Type) [PartialOrder Y] (D : System Y) (x : Y),
    D.run p x ≤ D.run q x) : Below p q :=
  Tiny.reflect fun f a b => h _ (Tiny.space f a b).sys Tiny.seed

theorem vanish {Y : Type*} [PartialOrder Y] (D : System Y)
    (e : Seg 0 p q) (x : Y) : D.run q x ≤ D.run p x := by
  obtain ⟨t,rfl,g⟩ := e
  rw [D.append]
  exact D.monotone _ ((D.big _ _ g).trans_eq (D.zero true x))

theorem fixed {Y : Type*} [PartialOrder Y] (D : System Y)
    (a : Anchor k q) (x : Y) : D.run q x ≤ D.run q (D.op false k x) := by
  rcases a with rfl | ⟨w,l,rfl,g⟩
  · rw [D.zero]
  rw [D.append,D.append,System.run,System.run,System.run,System.run]
  exact D.monotone w ((D.idem _ _ _).symm.le.trans (D.mono false l (D.dec g x)))

theorem trace (w : Word) (s : State) (m : p ∈ (machine.run w s).val) :
    ∃ q ∈ s.val, (∃ t, q = p ++ t) ∧ Below q (p ++ w) := by
  induction w generalizing p with
  | nil =>
    refine ⟨p,m,⟨[],by simp⟩,from_all ?_⟩
    intro Y inst D x
    simp
  | cons l w ih =>
    rcases l with ⟨_|_,k⟩
    · change p ∈ (hold k (machine.run w s)).val at m
      obtain ⟨q,g,e,a⟩ := m
      obtain ⟨r,rmem,⟨t,et⟩,b⟩ := ih g
      obtain ⟨z,ez,_⟩ := id e
      refine ⟨r,rmem,⟨z ++ t,by rw [et,ez,List.append_assoc]⟩,from_all ?_⟩
      intro Y inst D x
      have h := D.le_of_below b x
      rw [D.append] at h
      rw [D.append,System.run]
      exact h.trans ((fixed D a _).trans (vanish D e _))
    · change p ∈ (grow k (machine.run w s)).val at m
      obtain ⟨q,g,⟨z,ez,b⟩⟩ := m
      obtain ⟨r,rmem,⟨t,et⟩,c⟩ := ih g
      refine ⟨r,rmem,⟨z ++ t,by rw [et,ez,List.append_assoc]⟩,from_all ?_⟩
      intro Y inst D x
      have h := D.le_of_below c x
      rw [D.append,ez,D.append] at h
      rw [D.append,System.run]
      exact h.trans (D.monotone _ (D.big z _ b))

/-- Any context that can be applied can be replaced by a prefix of the source.
The resulting upper bound is at least as strong for every possible continuation. -/
theorem interpolate (w c u : Word) (h : Below w (c ++ u)) :
    ∃ p t : Word, w = p ++ t ∧ Below p c ∧ Below w (p ++ u) := by
  have init : [] ∈ (machine.run w (start w)).val :=
    consume [] w _ (by rw [List.nil_append]; exact stay w 0)
  have m : [] ∈ (machine.run (c ++ u) (start w)).val := machine.le_of_below h _ init
  rw [System.append] at m
  obtain ⟨p,g,_,b⟩ := trace c _ m
  rw [List.nil_append] at b
  obtain ⟨r,d,⟨v,f⟩,l⟩ := trace u _ g
  change Seg 0 r w at d
  obtain ⟨t,e,_⟩ := id d
  refine ⟨p,v ++ t,by rw [e,f,List.append_assoc],b,from_all ?_⟩
  intro Y inst D x
  exact (vanish D d x).trans (D.le_of_below l x)

#print axioms interpolate
end Race.Cut

namespace Race

abbrev Term := Word × ℕ
abbrev Facts := Term → Term → Prop

theorem Below.refl (w : Word) : Below w w :=
  Cut.from_all fun _ _ _ _ => le_rfl

theorem Below.trans {x y z : Word} (a : Below x y) (b : Below y z) : Below x z :=
  Cut.from_all fun _ _ D t => (D.le_of_below a t).trans (D.le_of_below b t)

theorem Below.pre {x y : Word} (w : Word) (a : Below x y) : Below (w ++ x) (w ++ y) := by
  apply Cut.from_all
  intro Y inst D t
  rw [D.append,D.append]
  exact D.monotone _ (D.le_of_below a t)

theorem Below.post {x y : Word} (w : Word) (a : Below x y) : Below (x ++ w) (y ++ w) := by
  apply Cut.from_all
  intro Y inst D t
  rw [D.append,D.append]
  exact D.le_of_below a _

/-- Each nonterminal step uses exactly one supplied inequality, in a prefix
    of the current term. No invented context or intermediate cut is required. -/
inductive Route (H : Facts) : Term → Term → Prop
  | finish {p q : Word} {x : ℕ} (e : Below p q) : Route H (p,x) (q,x)
  | use {p c t u v : Word} {x y : ℕ} {z : Term}
      (fact : H (u,x) (v,y)) (cut : p = c ++ t) (ok : Below p (c ++ u))
      (next : Route H (c ++ v,y) z) : Route H (p,x) z

def eval {Y : Type*} [PartialOrder Y] (D : System Y) (env : ℕ → Y) (a : Term) :=
  D.run a.1 (env a.2)

def Valid (H : Facts) (x y : Term) : Prop :=
  ∀ (Y : Type) [PartialOrder Y] (D : System Y) (env : ℕ → Y),
    (∀ a b, H a b → eval D env a ≤ eval D env b) → eval D env x ≤ eval D env y

namespace Route
variable {H : Facts} {a b d : Term}

theorem sound {Y : Type*} [PartialOrder Y] (D : System Y) (env : ℕ → Y)
    (h : ∀ x y, H x y → eval D env x ≤ eval D env y) (g : Route H a b) :
    eval D env a ≤ eval D env b := by
  induction g with
  | finish e => exact D.le_of_below e _
  | @use p c t u v x y z fact cut ok next ih =>
    refine le_trans (D.le_of_below ok (env x)) (le_trans ?_ ih)
    change D.run (c ++ u) (env x) ≤ D.run (c ++ v) (env y)
    rw [D.append,D.append]
    exact D.monotone _ (h _ _ fact)

theorem refl (a : Term) : Route H a a := .finish (Below.refl _)

theorem premise (h : H a b) : Route H a b :=
  .use (c := []) (t := a.1) h rfl (Below.refl _) (refl b)

theorem lower (g : Route H a b) {p : Word} (e : Below p a.1) : Route H (p,a.2) b := by
  induction g generalizing p with
  | finish f => exact .finish (e.trans f)
  | @use x c t u v l r z fact cut ok next ih =>
    obtain ⟨q,s,eq,h,i⟩ := Cut.interpolate p c u (e.trans ok)
    exact .use fact eq i (ih (h.post v))

theorem trans (g : Route H a b) (f : Route H b d) : Route H a d := by
  induction g with
  | finish e => exact f.lower e
  | use fact cut ok next ih => exact .use fact cut ok (ih f)

def wrap (w : Word) (a : Term) : Term := (w ++ a.1,a.2)

theorem lift (w : Word) (g : Route H a b) : Route H (wrap w a) (wrap w b) := by
  induction g with
  | finish e => exact .finish (e.pre w)
  | @use p c t u v x y z fact cut ok next ih =>
    refine .use (c := w ++ c) (t := t) fact ?_ ?_ ?_
    · simp [cut]
    · rw [List.append_assoc]; exact ok.pre w
    · rw [List.append_assoc]; exact ih

end Route
end Race

namespace Race.Free

open Route

abbrev State (H : Facts) := {s : Set Term // ∀ a b, Route H a b → b ∈ s → a ∈ s}

variable {H : Facts}

def principal (H : Facts) (x : Term) : State H :=
  ⟨{y | Route H y x},fun _ _ h g => h.trans g⟩

def push (w : Word) (s : State H) : State H :=
  ⟨{x | ∃ y ∈ s.val, Route H x (wrap w y)}, by
    rintro x y h ⟨z,m,e⟩
    exact ⟨z,m,h.trans e⟩⟩

theorem map (w : Word) : Monotone (push (H := H) w) := by
  rintro s t h x ⟨y,m,e⟩
  exact ⟨y,h m,e⟩

theorem compare {u v : Word} (g : Below u v) (s : State H) : push u s ≤ push v s := by
  rintro a ⟨b,m,e⟩
  exact ⟨b,m,e.trans (.finish (g.post b.1))⟩

theorem congruent {u v : Word}
    (h : ∀ (Y : Type) [PartialOrder Y] (D : System Y) (x : Y), D.run u x = D.run v x)
    (s : State H) : push u s = push v s :=
  le_antisymm (compare (Cut.from_all fun Y _ D x => (h Y D x).le) s)
    (compare (Cut.from_all fun Y _ D x => (h Y D x).symm.le) s)

theorem comp (u v : Word) (s : State H) : push u (push v s) = push (u ++ v) s := by
  apply le_antisymm
  · rintro a ⟨b,⟨c,m,h⟩,e⟩
    refine ⟨c,m,?_⟩
    simpa [wrap] using e.trans (h.lift u)
  · rintro a ⟨c,m,e⟩
    refine ⟨wrap v c,⟨c,m,.refl _⟩,?_⟩
    simpa [wrap] using e

theorem unit (s : State H) : push [] s = s := by
  apply le_antisymm
  · rintro a ⟨b,m,e⟩
    exact s.property _ _ e m
  · exact fun a h => ⟨a,h,.refl _⟩

def system (H : Facts) : System (State H) where
  op b k := push [(b,k)]
  mono := fun _ _ => map _
  idem := by
    intro b k s
    rw [comp]
    apply congruent
    intro Y inst D x
    exact D.idem b k x
  zero := by
    intro b s
    refine Eq.trans ?_ (unit s)
    exact congruent (u := [(b,0)]) (v := []) (fun _ _ D x => D.zero b x) s
  inc := fun {i j} h s => compare (u := [(true,i)]) (v := [(true,j)]) (Cut.from_all fun _ _ D x => D.inc h x) s
  dec := fun {i j} h s => compare (u := [(false,j)]) (v := [(false,i)]) (Cut.from_all fun _ _ D x => D.dec h x) s

def env (H : Facts) (n : ℕ) : State H := principal H ([],n)

theorem realize (a : Term) : eval (system H) (env H) a = principal H a := by
  rcases a with ⟨w,n⟩
  change (system H).run w (env H n) = _
  induction w with
  | nil => rfl
  | cons l w ih =>
    rcases l with ⟨b,k⟩
    rw [System.run,ih]
    change push [(b,k)] (principal H (w,n)) = _
    apply le_antisymm
    · rintro z ⟨y,m,h⟩
      exact h.trans (Route.lift [(b,k)] m)
    · exact fun z e => ⟨(w,n),.refl _,e⟩

theorem complete {a b : Term} (e : Valid H a b) : Route H a b := by
  have g := e _ (system H) (env H) (by
    intro u v f
    rw [realize,realize]
    exact fun x h => Route.trans h (Route.premise f))
  rw [realize,realize] at g
  exact g (show a ∈ (principal H a).val from Route.refl a)

/-- Completeness for arbitrary sets of positive unary order hypotheses,
    over all systems of nested closure and kernel operators on posets. -/
theorem iff_route {a b : Term} : Valid H a b ↔ Route H a b :=
  ⟨complete,fun h _ _ D val f => h.sound D val f⟩

#print axioms iff_route

end Race.Free

namespace Race

namespace Tiny

def bit (f : Bool) (a b : ℕ) (x : X) (w : Word) : Bool :=
  match f, x with
  | true, none => decide (b < probe (a+1) w)
  | true, some c => c
  | false, none => false
  | false, some false => decide (b < probe (a+1) w.reverse)
  | false, some true => decide (b < probe (a+1) w.reverse) ||
      (decide (peak false w ≤ a) && decide (peak true w ≤ b))

theorem isolate (a b : ℕ) (w : Word) : none ∉ read false a b w := by
  induction w with
  | nil => simp [read,seed]
  | cons x w ih =>
    rcases x with ⟨_|_,k⟩
    · rw [read,Chain.interior_cons,memI]
      exact fun h => ih h.1
    · rw [read,Chain.closure_cons,memC]
      simp only [edge,Bool.false_eq_true,false_and,exists_false,or_false]
      exact ih

theorem bit_correct (f : Bool) (a b : ℕ) (x : X) (w : Word) :
    x ∈ read f a b w ↔ bit f a b x w = true := by
  rcases f with _|_ <;> rcases x with _|(_|_)
  · simp [bit,isolate]
  · simpa [bit] using right a b w
  · simpa [bit,probe_spec _ _ _ (Nat.succ_pos b)] using (pair a b w).2
  · simpa [bit] using left a b w
  · exact leaf a b false w
  · exact leaf a b true w

def obs (f : Bool) (a b : ℕ) (x : X) (u : Script) : Bool :=
  xor (normal u).1 (bit f a b x (normal u).2)

theorem obs_correct (f : Bool) (a b : ℕ) (x : X) (u : Script) :
    x ∈ (space f a b).act seed u ↔ obs f a b x u = true := by
  rw [Chain.push]
  cases g : (normal u).1 <;> simp only [obs,g,if_true,Bool.false_eq_true,if_false,Set.mem_compl_iff]
  · simpa using bit_correct f a b x (normal u).2
  · rw [show x ∈ (space f a b).run (normal u).2 seed ↔ _ from bit_correct _ _ _ _ _]
    simp

theorem witness (f : Bool) (a b : ℕ) (x : X) (u v : Script)
    (h : obs f a b x u = true ∧ obs f a b x v = false) :
    ¬(space f a b).act seed u ⊆ (space f a b).act seed v := by
  intro e
  have t := (obs_correct f a b x v).mp (e ((obs_correct f a b x u).mpr h.1))
  exact Bool.false_ne_true (h.2.symm.trans t)

#print axioms witness
end Tiny

namespace System

variable {Y : Type*} [PartialOrder Y] (D : System Y)

theorem stop (p q : Word) (x : Y) (h : below p q = true) :
    D.run p x ≤ D.run q x :=
  D.le_of_below ((below_iff _ _).mp h) x

theorem link (p c : Word) {u v : Word} {x y z : Y}
    (h : D.run u x ≤ D.run v y) (a : below p (c ++ u) = true)
    (g : D.run (c ++ v) y ≤ z) : D.run p x ≤ z := by
  refine le_trans (D.stop p (c ++ u) x a) (le_trans ?_ g)
  rw [D.append,D.append]
  exact D.monotone _ h

#print axioms link
end System
end Race
