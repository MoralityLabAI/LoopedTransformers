import LeanExhaust

/-! One fixed finite chain tests every conditional inclusion at a given depth of nesting
    of topologies. A point is a class of unsigned words, modulo universal equality. -/
namespace Race.Frame
noncomputable section

variable {n : ℕ}

def World (n : ℕ) := {s : Set (Model.Point n) // ∃ w, Bounded n w ∧ Model.read n w = s}

instance (n : ℕ) : Fintype (World n) := by
  classical
  unfold World
  infer_instance

def size (n : ℕ) := Fintype.card (World n)

def rep (p : World n) : Word := p.property.choose

theorem bound (p : World n) : Bounded n (rep p) := p.property.choose_spec.1
theorem reads (p : World n) : Model.read n (rep p) = p.val := p.property.choose_spec.2

def point (w : Word) (h : Bounded n w) : World n := ⟨Model.read n w,w,h,rfl⟩
def root (n : ℕ) : World n := point [] (by simp [Bounded,peak])

theorem run_point {Y : Type*} [PartialOrder Y] (D : System Y)
    (w : Word) (h : Bounded n w) (x : Y) : D.run (rep (point w h)) x = D.run w x :=
  D.eq_of_same (Model.complete (bound _) h (reads (point w h))) x

theorem run_root {Y : Type*} [PartialOrder Y] (D : System Y) (x : Y) :
    D.run (rep (root n)) x = x :=
  run_point D [] (by simp [Bounded,peak]) x

theorem append_one {w : Word} (h : Bounded n w) (s : Bool) {k : ℕ} (hk : k ≤ n) :
    Bounded n (w ++ [(s,k)]) := by
  cases s <;> simp [Bounded,peak,hk] at * <;> exact h

def move (p : World n) (s : Bool) (k : ℕ) : World n :=
  point (rep p ++ [(s,min k n)]) (append_one (bound p) s (min_le_right k n))

theorem run_move {Y : Type*} [PartialOrder Y] (D : System Y) (p : World n)
    (s : Bool) (k : ℕ) (x : Y) :
    D.run (rep (move p s k)) x = D.run (rep p) (D.op s (min k n) x) := by
  unfold move
  rw [run_point, System.append]
  rfl

def relates (p q : World n) : Prop := Below (rep p) (rep q)
local infix:50 " ≼ " => relates

theorem refl (p : World n) : p ≼ p := Below.refl _
theorem trans {p q r : World n} (h : p ≼ q) (e : q ≼ r) : p ≼ r := Below.trans h e

theorem antisymm {p q : World n} (h : p ≼ q) (e : q ≼ p) : p = q := by
  apply Subtype.ext
  rw [← reads p, ← reads q]
  exact le_antisymm ((Model.space n).sys.le_of_below h _) ((Model.space n).sys.le_of_below e _)

theorem mono {p q : World n} (h : p ≼ q) (s : Bool) (k : ℕ) :
    move p s k ≼ move q s k := by
  apply Cut.from_all
  intro Y inst D x
  rw [run_move,run_move]
  exact D.le_of_below h _

theorem stable (p : World n) (s : Bool) (k : ℕ) : move (move p s k) s k = move p s k := by
  apply Subtype.ext
  rw [← reads,← reads]
  unfold Model.read Chain.run
  rw [run_move,run_move,run_move,System.idem]

theorem zero (p : World n) (s : Bool) : move p s 0 = p := by
  apply Subtype.ext
  rw [← reads,← reads]
  unfold Model.read Chain.run
  rw [run_move,Nat.zero_min,System.zero]

theorem inc (p : World n) {i j : ℕ} (h : i ≤ j) : move p true i ≼ move p true j := by
  apply Cut.from_all
  intro Y inst D x
  rw [run_move,run_move]
  exact D.monotone _ (D.inc (min_le_min_right n h) x)

theorem dec (p : World n) {i j : ℕ} (h : i ≤ j) : move p false j ≼ move p false i := by
  apply Cut.from_all
  intro Y inst D x
  rw [run_move,run_move]
  exact D.monotone _ (D.dec (min_le_min_right n h) x)

def edge (k : ℕ) (p q : World n) := move p false k ≼ q ∧ q ≼ move p true k

theorem self (k : ℕ) (p : World n) : edge k p p := by
  simpa [edge,zero] using And.intro (dec p (Nat.zero_le k)) (inc p (Nat.zero_le k))

theorem follow {k : ℕ} {p q r : World n} (h : edge k p q) (e : edge k q r) :
    edge k p r := by
  have a := mono h.1 false k
  have b := mono h.2 true k
  rw [stable] at a b
  exact ⟨trans a e.1,trans e.2 b⟩

theorem endpoint (s : Bool) (k : ℕ) (p : World n) : edge k p (move p s k) := by
  have h := self k p
  cases s
  · exact ⟨refl _,trans h.1 h.2⟩
  · exact ⟨trans h.1 h.2,refl _⟩

@[instance_reducible] def top (n k : ℕ) : TopologicalSpace (World n) where
  IsOpen s := ∀ p ∈ s, ∀ q, edge k p q → q ∈ s
  isOpen_univ := fun _ _ _ _ => Set.mem_univ _
  isOpen_inter := fun _ _ ha hb i hi j hj => ⟨ha i hi.1 j hj,hb i hi.2 j hj⟩
  isOpen_sUnion := by
    intro family hf i hi j hj
    obtain ⟨u,hu,hiu⟩ := Set.mem_sUnion.mp hi
    exact Set.mem_sUnion.mpr ⟨u,hu,hf u hu i hiu j hj⟩

def space (n : ℕ) : Chain (World n) where
  top := top n
  disc := by
    intro s p hp q e
    have eq : p = q := antisymm (by simpa [zero] using e.1) (by simpa [zero] using e.2)
    exact eq ▸ hp
  nested := fun h _ o p hp q e => o p hp q ⟨trans (dec p h) e.1,trans e.2 (inc p h)⟩

theorem at_C (k : ℕ) (s : Set (World n)) (p : World n) :
    p ∈ (space n).C k s ↔ ∃ q, edge k p q ∧ q ∈ s := by
  rw [Chain.C, @mem_closure_iff _ ((space n).top k)]
  constructor
  · exact fun h => h {q | edge k p q} (fun _ e _ a => follow e a) (self k p)
  · rintro ⟨q,e,m⟩ u o b
    exact ⟨q,o p b q e,m⟩

theorem at_I (k : ℕ) (s : Set (World n)) (p : World n) :
    p ∈ (space n).I k s ↔ ∀ q, edge k p q → q ∈ s := by
  have f := at_C k sᶜ p
  unfold Chain.C at f
  rw [@closure_compl _ ((space n).top k)] at f
  change p ∈ @interior _ ((space n).top k) s ↔ _
  simpa [not_or] using not_congr f

end
end Race.Frame
