import Mathlib.Data.List.Basic
import Mathlib.Order.Monotone.Basic
import Mathlib.Topology.Order
import Mathlib.Topology.Closure
import Mathlib.Data.Set.Card
import Mathlib.Data.Fintype.Sum
import Mathlib.Data.Fintype.Prod
import Mathlib.Tactic.Ring

/-!
A word in nested interior and closure operators is determined by threshold races
read from its two ends. Strength zero acts as the identity. The order of levels
runs from fine to coarse. No topology or bound on the number of levels is needed here.
-/
namespace Race

abbrev Letter := Bool × ℕ
abbrev Word := List Letter

def peak (s : Bool) : Word → ℕ
  | [] => 0
  | (b, k) :: w => if b = s then max k (peak s w) else peak s w

@[simp] theorem peak_append (s : Bool) (u v : Word) :
    peak s (u ++ v) = max (peak s u) (peak s v) := by
  induction u with
  | nil => simp [peak]
  | cons x u ih =>
    rcases x with ⟨b,k⟩
    simp only [List.cons_append, peak, ih]
    split <;> simp [max_assoc]

@[simp] theorem peak_reverse (s : Bool) (u : Word) : peak s u.reverse = peak s u := by
  induction u with
  | nil => rfl
  | cons x u ih =>
    rcases x with ⟨b,k⟩
    rw [List.reverse_cons, peak_append, ih]
    simp only [peak]
    split <;> omega

/-- The opposite color reaches j before color s reaches i. Ties with no arrival lose. -/
def front (s : Bool) (i j : ℕ) : Word → Prop
  | [] => False
  | (b,k) :: w =>
    if b = s then k < i ∧ front s i j w else j ≤ k ∨ front s i j w

variable {s : Bool} {u v w : Word} {i j k : ℕ}

theorem front_cut (s : Bool) (u v : Word) (j : ℕ) (hi : i ≤ k) :
    front s i j (u ++ (s,k) :: v) ↔ front s i j u := by
  induction u with
  | nil => simp [front, Nat.not_lt.mpr hi]
  | cons x u ih =>
    rcases x with ⟨b,l⟩
    simp only [List.cons_append, front, ih]

theorem front_free (j : ℕ) (hj : 0 < j) (h : peak s w < i) :
    front s i j w ↔ j ≤ peak (!s) w := by
  induction w with
  | nil => simp [front, peak, Nat.not_le.mpr hj]
  | cons x w ih =>
    rcases x with ⟨b,k⟩
    by_cases hb : b = s
    · subst b
      simp [peak] at h
      have g : k < i ∧ peak s w < i := by omega
      simp [front, peak, g.1, ih g.2]
    · have e : b = !s := by cases b <;> cases s <;> simp_all
      simp [peak, hb] at h
      simp [front, peak, e, ih h]

theorem front_swap (hj : 0 < j) (h : j ≤ peak (!s) w) :
    front s i j w ↔ ¬front (!s) j i w := by
  induction w with
  | nil => simp [peak] at h; omega
  | cons x w ih =>
    rcases x with ⟨b,k⟩
    by_cases hb : b = s
    · subst b
      simp [peak] at h
      simp [front, ih h]
    · have e : b = !s := by cases b <;> cases s <;> simp_all
      subst b
      simp [peak] at h
      by_cases hk : j ≤ k
      · simp [front, hk, Nat.not_lt.mpr hk]
      · have a := ih (by omega)
        simp [front, hk, Nat.lt_of_not_ge hk, a]

theorem peak_split (s : Bool) (w : Word) (h : 0 < peak s w) :
    ∃ p q : Word, w = p ++ (s,peak s w) :: q ∧ peak s p < peak s w := by
  induction w with
  | nil => simp [peak] at h
  | cons x w ih =>
    rcases x with ⟨b,k⟩
    by_cases hb : b = s ∧ peak s w ≤ k
    · obtain ⟨rfl,he⟩ := hb
      exact ⟨[],w, by simp [peak, max_eq_left he],h⟩
    · have H : peak s ((b,k)::w) = peak s w := by
        simp only [peak]
        split
        · next hs => exact max_eq_right (le_of_lt (Nat.lt_of_not_ge (fun hh => hb ⟨hs,hh⟩)))
        · rfl
      rw [H] at h ⊢
      obtain ⟨p,q,e,hp⟩ := ih h
      refine ⟨(b,k)::p,q,by rw [List.cons_append]; exact congrArg _ e,?_⟩
      simp only [peak]
      by_cases hs : b = s
      · have hk : k < peak s w := Nat.lt_of_not_ge (fun hh => hb ⟨hs,hh⟩)
        rw [if_pos hs]; omega
      · rw [if_neg hs]; exact hp

/-- Pointwise bounded monotone idempotents on either side of the identity. -/
structure System (X : Type*) [PartialOrder X] where
  op : Bool → ℕ → X → X
  mono : ∀ s i, Monotone (op s i)
  idem : ∀ s i x, op s i (op s i x) = op s i x
  zero : ∀ s x, op s 0 x = x
  inc : ∀ {i j}, i ≤ j → ∀ x, op true i x ≤ op true j x
  dec : ∀ {i j}, i ≤ j → ∀ x, op false j x ≤ op false i x

namespace System
variable {X : Type*} [PartialOrder X] (D : System X)

def run : Word → X → X
  | [], x => x
  | (b,k)::w, x => D.op b k (run w x)

@[simp] theorem append (u v : Word) (x : X) :
    D.run (u ++ v) x = D.run u (D.run v x) := by
  induction u with
  | nil => rfl
  | cons a u ih => cases a; simp only [List.cons_append, run, ih]

theorem bound (i j : ℕ) (x : X) (a : peak false w ≤ i) (b : peak true w ≤ j) :
    D.op false i x ≤ D.run w x ∧ D.run w x ≤ D.op true j x := by
  have lo : ∀ y k, D.op false k y ≤ y :=
    fun y k => (D.dec (Nat.zero_le k) y).trans_eq (D.zero false y)
  have hi : ∀ y k, y ≤ D.op true k y :=
    fun y k => (D.zero true y).symm.le.trans (D.inc (Nat.zero_le k) y)
  induction w with
  | nil => exact ⟨lo x i,hi x j⟩
  | cons l w ih =>
    rcases l with ⟨_ | _,k⟩
    · simp [peak] at a b
      have ak : k ≤ i ∧ peak false w ≤ i := by omega
      obtain ⟨f,g⟩ := ih ak.2 b
      exact ⟨(D.idem false i x).symm.le.trans ((D.mono false i f).trans (D.dec ak.1 _)),
        (lo _ k).trans g⟩
    · simp [peak] at a b
      have bk : k ≤ j ∧ peak true w ≤ j := by omega
      obtain ⟨f,g⟩ := ih a bk.2
      exact ⟨f.trans (hi _ k), (D.inc bk.1 _).trans ((D.mono true j g).trans_eq (D.idem true j x))⟩

theorem sandwich (s : Bool) (x : X) (a : peak s w ≤ i) (b : peak (!s) w ≤ j) :
    D.op s i (D.run w (D.op (!s) j x)) = D.op s i (D.op (!s) j x) := by
  cases s
  · obtain ⟨f,g⟩ := D.bound i j (D.op true j x) a b
    exact le_antisymm (D.mono false i (g.trans_eq (D.idem true j x)))
      ((D.idem false i _).symm.le.trans (D.mono false i f))
  · obtain ⟨f,g⟩ := D.bound j i (D.op false j x) b a
    exact le_antisymm ((D.mono true i g).trans_eq (D.idem true i _))
      (D.mono true i ((D.idem false j x).symm.le.trans f))

end System
end Race

namespace Race
variable {s : Bool} {u v w p q : Word} {i j k : ℕ}

def Matches (s : Bool) (k : ℕ) (u v : Word) :=
  ∀ i j, 0 < i → i ≤ k → 0 < j → (front s i j u ↔ front s i j v)

theorem peaks_equal (hk : 0 < k) (hu : peak s u < k) (hv : peak s v < k)
    (h : Matches s k u v) : peak (!s) u = peak (!s) v := by
  have all : ∀ j, 0 < j → (j ≤ peak (!s) u ↔ j ≤ peak (!s) v) := by
    intro j hj
    rw [← front_free j hj hu, ← front_free j hj hv]
    exact h k j hk le_rfl hj
  by_cases e : peak (!s) u < peak (!s) v
  · exact False.elim (Nat.not_le.mpr e ((all _ (by omega : 0 < peak (!s) v)).mpr le_rfl))
  by_cases f : peak (!s) v < peak (!s) u
  · exact False.elim (Nat.not_le.mpr f ((all _ (by omega : 0 < peak (!s) u)).mp le_rfl))
  omega

theorem front_peak (h : front s i j w) : j ≤ peak (!s) w := by
  induction w with
  | nil => exact False.elim h
  | cons x w ih =>
    rcases x with ⟨b,l⟩
    by_cases e : b = s
    · subst b; simp [front] at h; simpa [peak] using ih h.2
    · have f : b = !s := by cases b <;> cases s <;> simp_all
      subst b; simp [front] at h
      simp [peak]
      rcases h with t | t
      · omega
      · have := ih t; omega

theorem flip_match (hu : peak s (p ++ (!s,j)::u) < k) (hv : peak s (q ++ (!s,j)::v) < k)
    (h : Matches s k (p ++ (!s,j)::u) (q ++ (!s,j)::v)) : Matches (!s) j p q := by
  intro a b ha aj hb
  by_cases bk : b ≤ k
  · have t := h b a hb bk ha
    rw [front_swap ha (by simp [peak]; omega), front_swap ha (by simp [peak]; omega),
        front_cut _ p u b aj, front_cut _ q v b aj] at t
    exact not_iff_not.mp t
  · simp [peak] at hu hv
    constructor
    · intro f; have t := front_peak f; simp only [Bool.not_not] at t; omega
    · intro f; have t := front_peak f; simp only [Bool.not_not] at t; omega

namespace System
variable {X : Type*} [PartialOrder X] (D : System X)

theorem other_end (s : Bool) (x : X) (a : peak s w ≤ i) (b : peak (!s) w ≤ j) :
    D.op (!s) j (D.run w (D.op s i x)) = D.op (!s) j (D.op s i x) := by
  simpa only [Bool.not_not] using D.sandwich (!s) x b
    (by simpa only [Bool.not_not] using a : peak (!(!s)) w ≤ i)

theorem pure (s : Bool) (x : X) (a : peak s w ≤ i) (b : peak (!s) w ≤ 0) :
    D.run w (D.op s i x) = D.op s i x ∧ D.op s i (D.run w.reverse x) = D.op s i x := by
  constructor
  · simpa only [D.zero] using D.other_end s x a b
  · simpa only [D.zero] using D.sandwich s x (w := w.reverse)
      (by simpa using a : peak s w.reverse ≤ i) (by simpa using b : peak (!s) w.reverse ≤ 0)

theorem shorten (s : Bool) (p u : Word) (x : X) (a : peak s u ≤ i) (b : peak (!s) u ≤ j) :
    D.run (p ++ (!s,j)::u) (D.op s i x) = D.run p (D.op (!s) j (D.op s i x)) ∧
    D.op s i (D.run (p ++ (!s,j)::u).reverse x) =
      D.op s i (D.op (!s) j (D.run p.reverse x)) := by
  constructor
  · rw [append, run, D.other_end s x a b]
  · rw [List.reverse_append, List.reverse_cons, append, append, run, run]
    exact D.sandwich s _ (by simpa using a : peak s u.reverse ≤ i)
      (by simpa using b : peak (!s) u.reverse ≤ j)

theorem prefix_eq (s : Bool) (k : ℕ) (u v : Word)
    (hk : 0 < k) (hu : peak s u < k) (hv : peak s v < k) (h : Matches s k u v) :
    ∀ x, D.run u (D.op s k x) = D.run v (D.op s k x) ∧
      D.op s k (D.run u.reverse x) = D.op s k (D.run v.reverse x) := by
  have eq := peaks_equal hk hu hv h
  by_cases hz : peak (!s) u = 0
  · intro x
    rw [(D.pure s x hu.le hz.le).1, (D.pure s x hv.le (eq.symm.trans hz).le).1,
        (D.pure s x hu.le hz.le).2, (D.pure s x hv.le (eq.symm.trans hz).le).2]
    exact ⟨rfl,rfl⟩
  have hj : 0 < peak (!s) u := by omega
  obtain ⟨p,r,eu,hp⟩ := peak_split (!s) u hj
  obtain ⟨q,t,ev,hq⟩ := peak_split (!s) v (by omega)
  rw [← eq] at ev hq
  have h' : Matches s k (p ++ (!s,peak (!s) u)::r) (q ++ (!s,peak (!s) u)::t) :=
    (congrArg₂ (Matches s k) eu ev).mp h
  have a' := (congrArg (fun w => peak s w < k) eu).mp hu
  have b' := (congrArg (fun w => peak s w < k) ev).mp hv
  have hh := flip_match a' b' h'
  have recu := prefix_eq (!s) (peak (!s) u) p q hj hp hq hh
  have hu' := congrArg (peak (!s)) eu
  have hv' := congrArg (peak (!s)) ev
  simp [peak] at a' b' hu' hv'
  intro x
  have r1 := D.shorten s p r x (by omega : peak s r ≤ k)
    (by omega : peak (!s) r ≤ peak (!s) u)
  have r2 := D.shorten s q t x (by omega : peak s t ≤ k)
    (by omega : peak (!s) t ≤ peak (!s) u)
  rw [eu,ev,r1.1,r2.1,r1.2,r2.2,(recu (D.op s k x)).1,(recu x).2]
  exact ⟨rfl,rfl⟩
termination_by u.length
decreasing_by rw [eu, List.length_append, List.length_cons]; omega

end System
end Race

namespace Race

/-- The observations on the two ends of the word together with the two peak strengths. -/
structure Same (u v : Word) : Prop where
  low : peak false u = peak false v
  high : peak true u = peak true v
  left : ∀ i j, 0 < i → 0 < j → (front false i j u ↔ front false i j v)
  right : ∀ i j, 0 < i → 0 < j → (front false i j u.reverse ↔ front false i j v.reverse)

namespace System
variable {X : Type*} [PartialOrder X] (D : System X)
variable {i j : ℕ} {p r u v : Word}

theorem bridge (i j : ℕ) (p r : Word) (x : X)
    (ai : peak false p ≤ i) (bi : peak false r ≤ i)
    (hj : max (peak true p) (peak true r) = j) :
    D.run p (D.op false i (D.run r x)) =
      D.run p (D.op false i (D.op true j (D.op false i (D.run r x)))) := by
  by_cases e : j = 0
  · rw [e,D.zero,D.idem]
  by_cases pe : peak true p = j
  · obtain ⟨a,b,h,_⟩ := peak_split true p (by omega)
    rw [pe] at h
    have eq := congrArg (peak true) h
    rw [h] at ai ⊢
    simp [peak] at eq ai
    rw [append, append, run, run]
    have f (z : X) := D.sandwich true z (by omega : peak true b ≤ j)
      (show peak false b ≤ i by omega)
    simp only [Bool.not_true] at f
    rw [f, f]
    have g := D.sandwich true (D.run r x) (w := [(false,i),(true,j)])
      (show peak true [(false,i),(true,j)] ≤ j by simp [peak])
      (show peak false [(false,i),(true,j)] ≤ i by simp [peak])
    exact congrArg (D.run a) g.symm
  · have re : peak true r = j := by omega
    obtain ⟨a,b,h,_⟩ := peak_split true r (by omega)
    rw [re] at h
    have eq := congrArg (peak true) h
    rw [h] at bi ⊢
    simp [peak] at eq bi
    rw [append, run]
    have f := D.sandwich false (D.run b x) (by omega : peak false a ≤ i)
      (show peak true a ≤ j by omega)
    have g := D.sandwich false (D.run b x) (w := (true,j)::(false,i)::a)
      (show peak false ((true,j)::(false,i)::a) ≤ i by simp [peak]; omega)
      (show peak true ((true,j)::(false,i)::a) ≤ j by simp [peak]; omega)
    exact congrArg (D.run p) (f.trans g.symm)

theorem ends (x : X) (ei : peak false u = i) (ej : peak true u = j)
    (h : u = p ++ (false,i)::r) :
    D.run u x = D.run p (D.op false i (D.op true j (D.run u x))) := by
  rw [h] at ei ej ⊢
  simp [peak] at ei ej
  rw [append, run]
  have a := D.sandwich true (D.run r x) (by omega : peak true p ≤ j)
    (show peak false p ≤ i by omega)
  simp only [Bool.not_true] at a
  rw [a]
  exact D.bridge i j p r x (by omega) (by omega) ej

theorem single (x : X) (e : peak false u = 0) : D.run u x = D.op true (peak true u) x := by
  by_cases h : peak true u = 0
  · have b := D.bound 0 0 x e.le h.le
    rw [h, D.zero]
    simp only [D.zero] at b
    exact le_antisymm b.2 b.1
  obtain ⟨p,r,hp,_⟩ := peak_split true u (by omega)
  generalize he : peak true u = j at *
  have a := congrArg (peak true) hp
  rw [hp] at e ⊢
  simp [peak] at a e
  rw [append, run, (D.pure true (D.run r x) (by omega : peak true p ≤ j)
    (show peak false p ≤ 0 by omega)).1]
  simpa only [List.reverse_reverse] using (D.pure true x
    (show peak true r.reverse ≤ j by rw [peak_reverse]; omega)
    (show peak false r.reverse ≤ 0 by rw [peak_reverse]; omega)).2

theorem left_congr (u v : Word) (k : ℕ) (hk : 0 < k)
    (a : peak false u = k) (b : peak false v = k)
    (h : ∀ i j, 0 < i → 0 < j → (front false i j u ↔ front false i j v)) :
    ∃ p q r t : Word, u = p ++ (false,k)::r ∧ v = q ++ (false,k)::t ∧
      ∀ x, D.run p (D.op false k x) = D.run q (D.op false k x) ∧
        D.op false k (D.run p.reverse x) = D.op false k (D.run q.reverse x) := by
  obtain ⟨p,r,ep,hp⟩ := peak_split false u (by omega)
  obtain ⟨q,t,eq,hq⟩ := peak_split false v (by omega)
  rw [a] at ep hp
  rw [b] at eq hq
  refine ⟨p,q,r,t,ep,eq,D.prefix_eq false k p q hk hp hq ?_⟩
  intro i j hi ik hj
  rw [← front_cut false p r j ik, ← front_cut false q t j ik, ← ep, ← eq]
  exact h i j hi hj

theorem eq_of_same (h : Same u v) (x : X) : D.run u x = D.run v x := by
  by_cases he : peak false u = 0
  · rw [D.single x he,D.single x (h.low.symm.trans he),h.high]
  let k := peak false u
  let j := peak true u
  have hk : 0 < k := Nat.pos_of_ne_zero he
  obtain ⟨p,q,r,t,ep,eq,f⟩ := D.left_congr u v k hk rfl h.low.symm h.left
  obtain ⟨a,b,c,d,ea,eb,g⟩ := D.left_congr u.reverse v.reverse k hk
    (peak_reverse _ _) ((peak_reverse _ _).trans h.low.symm) h.right
  have suffix (w l z : Word) (i : peak false w = k) (o : peak true w = j)
      (e : w.reverse = l ++ (false,k)::z) :
      D.op true j (D.run w x) = D.op true j (D.op false k (D.run l.reverse x)) := by
    have m := congrArg (peak true) e
    have n := congrArg (peak false) e
    simp [peak] at m n
    have r' := congrArg List.reverse e
    simp only [List.reverse_reverse,List.reverse_append,List.reverse_cons,List.append_assoc,
      List.singleton_append] at r'
    rw [r',append,run]
    exact D.sandwich true _ (by rw [peak_reverse]; omega : peak true z.reverse ≤ j)
      (show peak false z.reverse ≤ k by rw [peak_reverse]; omega)
  have g' : D.op true j (D.run u x) = D.op true j (D.run v x) := by
    rw [suffix u a c rfl rfl ea, suffix v b d h.low.symm h.high.symm eb, (g x).2]
  calc
    D.run u x = _ := D.ends (j := j) x rfl rfl ep
    _ = D.run q (D.op false k (D.op true j (D.run v x))) := by rw [g', (f _).1]
    _ = _ := (D.ends x h.low.symm h.high.symm eq).symm

#print axioms eq_of_same
end System
end Race

namespace Race

/-- Strengths 1 through n are the given topologies, finest first.
The dummy level zero is discrete. Levels above n will never be used. -/
structure Chain (X : Type*) where
  top : ℕ → TopologicalSpace X
  disc : ∀ s, @IsOpen X (top 0) s
  nested : ∀ {i j : ℕ}, i ≤ j → top i ≤ top j

def Bounded (n : ℕ) (w : Word) := peak false w ≤ n ∧ peak true w ≤ n

namespace Chain
variable {X : Type*} (D : Chain X)

abbrev C (k : ℕ) (s : Set X) := @closure X (D.top k) s
abbrev I (k : ℕ) (s : Set X) := @interior X (D.top k) s

def sys : System (Set X) where
  op b := if b then D.C else D.I
  mono := by
    rintro (_ | _) k
    · exact fun _ _ h => @interior_mono X (D.top k) _ _ h
    · exact fun _ _ h => @closure_mono X (D.top k) _ _ h
  idem := by
    rintro (_ | _) k s
    · exact @interior_interior X (D.top k) s
    · exact @closure_closure X (D.top k) s
  zero := by
    rintro (_ | _) s
    · exact @IsOpen.interior_eq X (D.top 0) s (D.disc s)
    · exact @IsClosed.closure_eq X (D.top 0) s (@IsClosed.mk X (D.top 0) s (D.disc sᶜ))
  inc := fun {i j} h s => @closure_minimal X (D.top i) _ _ (@subset_closure X (D.top j) s)
    ((@isClosed_closure X (D.top j) s).mono (D.nested h))
  dec := fun {i j} h s => @interior_maximal X (D.top i) _ _ (@interior_subset X (D.top j) s)
    (D.nested h _ (@isOpen_interior X (D.top j) s))

abbrev run (w : Word) (s : Set X) := D.sys.run w s

@[simp] theorem interior_cons (k : ℕ) (w : Word) (s : Set X) :
    D.run ((false,k)::w) s = D.I k (D.run w s) := rfl
@[simp] theorem closure_cons (k : ℕ) (w : Word) (s : Set X) :
    D.run ((true,k)::w) s = D.C k (D.run w s) := rfl
@[simp] theorem empty_word (s : Set X) : D.run [] s = s := rfl

def orbit (n : ℕ) (s : Set X) : Set (Set X) :=
  {v | ∃ w, Bounded n w ∧ (D.run w s = v ∨ (D.run w s)ᶜ = v)}

/-- Closure plus complement generate exactly the signed words. -/
inductive Generated (n : ℕ) (s : Set X) : Set X → Prop
  | start : Generated n s s
  | step {k v} : 0 < k → k ≤ n → Generated n s v → Generated n s (D.C k v)
  | flip {v} : Generated n s v → Generated n s vᶜ

theorem orbit_iff (n : ℕ) (s v : Set X) : v ∈ D.orbit n s ↔ D.Generated n s v := by
  constructor
  · rintro ⟨w,b,e⟩
    have g : D.Generated n s (D.run w s) := by
      clear e
      induction w with
      | nil => exact .start
      | cons l w ih =>
        rcases l with ⟨c,k⟩
        have a : k ≤ n ∧ Bounded n w := by
          cases c <;> simp [Bounded, peak] at * <;> omega
        have h := ih a.2
        by_cases hk : k = 0
        · rw [hk]
          change D.Generated n s (D.sys.op c 0 (D.run w s))
          rw [D.sys.zero]; exact h
        cases c
        · have p := Generated.flip (Generated.step (Nat.pos_of_ne_zero hk) a.1 (Generated.flip h))
          unfold C at p
          rw [@closure_compl X (D.top k), compl_compl] at p
          exact p
        · exact .step (Nat.pos_of_ne_zero hk) a.1 h
    rcases e with rfl | rfl
    · exact g
    · exact .flip g
  · intro h
    induction h with
    | start => exact ⟨[], by simp [Bounded,peak], .inl rfl⟩
    | flip h ih =>
      obtain ⟨w,b,rfl | rfl⟩ := ih
      · exact ⟨w,b,.inr rfl⟩
      · exact ⟨w,b,.inl (compl_compl _).symm⟩
    | @step k v h le g ih =>
      obtain ⟨w,b,rfl | rfl⟩ := ih
      · exact ⟨(true,k)::w, by simp [Bounded,peak] at b ⊢; omega, .inl rfl⟩
      · exact ⟨(false,k)::w, by simp [Bounded,peak] at b ⊢; omega,
          .inr (@closure_compl X (D.top k) _).symm⟩

end Chain
end Race

namespace Race.Model

/-- Two constants, n single points, n(n+1) left probes, n² two-point right probes. -/
abbrev Point (n : ℕ) :=
  Bool ⊕ Fin n ⊕ (Fin (n+1) × Fin n) ⊕ (Fin n × Fin n × Bool)

variable {n : ℕ}

theorem size (n : ℕ) : Fintype.card (Point n) = 3*n^2+2*n+2 := by
  simp [Point, Fintype.card_sum, Fintype.card_prod]
  ring

abbrev const (b : Bool) : Point n := .inl b
abbrev fall (i : Fin n) : Point n := .inr (.inl i)
abbrev left (i : Fin (n+1)) (j : Fin n) : Point n := .inr (.inr (.inl (i,j)))
abbrev right (i j : Fin n) (b : Bool) : Point n := .inr (.inr (.inr (i,j,b)))

def start (n : ℕ) : Set (Point n)
  | .inl b => b
  | .inr (.inl _) => True
  | .inr (.inr (.inl _)) => False
  | .inr (.inr (.inr (_,_,b))) => b

def extra (k : ℕ) : Point n → Point n → Prop
  | .inl _, _ => False
  | .inr (.inl i), y => i.val < k ∧ y = const false
  | .inr (.inr (.inl (i,j))), y =>
    (i.val < k ∧ y = const false) ∨ (j.val < k ∧ y = const true)
  | .inr (.inr (.inr (i,j,b))), y =>
    (if b then i.val < k else j.val < k) ∧ y = right i j (!b)

def rel (k : ℕ) (x y : Point n) := y = x ∨ extra k x y

theorem trans (k : ℕ) {x y z : Point n} (a : rel k x y) (b : rel k y z) : rel k x z := by
  rcases a with rfl | a
  · exact b
  rcases b with rfl | b
  · exact .inr a
  rcases x with _ | (i | (⟨i,j⟩ | ⟨i,j,c⟩))
  · exact False.elim a
  · simp only [extra] at a
    rw [a.2] at b
    exact False.elim b
  · simp only [extra] at a
    rcases a with a | a <;> rw [a.2] at b <;> exact False.elim b
  · simp only [extra] at a
    rw [a.2] at b
    simp only [right, extra, Bool.not_not] at b
    exact .inl b.2

theorem refl_only (x y : Point n) (h : rel 0 x y) : y = x := by
  rcases h with h|h
  · exact h
  rcases x with b | (i | (⟨i,j⟩ | ⟨i,j,c⟩)) <;> simp [extra] at h

theorem mono {k l : ℕ} (h : k ≤ l) (x y : Point n) (a : rel k x y) : rel l x y := by
  rcases a with e|a
  · exact .inl e
  right
  rcases x with b | (i | (⟨i,j⟩ | ⟨i,j,c⟩)) <;> simp only [extra] at a ⊢
  · exact ⟨lt_of_lt_of_le a.1 h,a.2⟩
  · rcases a with a | a
    · exact .inl ⟨lt_of_lt_of_le a.1 h,a.2⟩
    · exact .inr ⟨lt_of_lt_of_le a.1 h,a.2⟩
  · cases c <;> simp only [Bool.false_eq_true, if_false,if_true] at a ⊢ <;>
      exact ⟨lt_of_lt_of_le a.1 h,a.2⟩

@[instance_reducible] def top (n k : ℕ) : TopologicalSpace (Point n) where
  IsOpen s := ∀ x ∈ s, ∀ y, rel k x y → y ∈ s
  isOpen_univ := fun _ _ _ _ => Set.mem_univ _
  isOpen_inter := fun _ _ ha hb i hi j hj => ⟨ha i hi.1 j hj,hb i hi.2 j hj⟩
  isOpen_sUnion := by
    intro family hf i hi j hj
    obtain ⟨u,hu,hiu⟩ := Set.mem_sUnion.mp hi
    exact Set.mem_sUnion.mpr ⟨u,hu,hf u hu i hiu j hj⟩

def space (n : ℕ) : Chain (Point n) where
  top := top n
  disc := fun _ x hx y h => (refl_only x y h).symm ▸ hx
  nested := fun h _ o x hx y a => o x hx y (mono h x y a)

theorem memC (k : ℕ) (s : Set (Point n)) (x : Point n) :
    x ∈ (space n).C k s ↔ x ∈ s ∨ ∃ y, extra k x y ∧ y ∈ s := by
  rw [Chain.C, @mem_closure_iff _ ((space n).top k)]
  constructor
  · intro h
    obtain ⟨y,hy,hs⟩ := h {y | rel k x y} (fun _ e _ a => trans k e a) (Or.inl rfl)
    rcases hy with rfl|hy
    · exact .inl hs
    · exact .inr ⟨y,hy,hs⟩
  · rintro (a | ⟨y,hy,hs⟩) o ho hx
    · exact ⟨x,hx,a⟩
    · exact ⟨y,ho x hx y (.inr hy),hs⟩

theorem memI (k : ℕ) (s : Set (Point n)) (x : Point n) :
    x ∈ (space n).I k s ↔ x ∈ s ∧ ∀ y, extra k x y → y ∈ s := by
  have f := memC k sᶜ x
  unfold Chain.C at f
  rw [@closure_compl _ ((space n).top k)] at f
  change x ∈ @interior _ ((space n).top k) s ↔ _
  simpa [not_or] using not_congr f

end Race.Model

namespace Race.Model
variable {n : ℕ}

abbrev read (n : ℕ) (w : Word) := (space n).run w (start n)

theorem constant (b : Bool) (w : Word) : const b ∈ read n w ↔ b = true := by
  induction w with
  | nil => rfl
  | cons l w ih =>
    rcases l with ⟨_ | _,k⟩
    · rw [read,Chain.interior_cons,memI]
      simp only [const,extra, false_implies, implies_true, and_true]
      exact ih
    · rw [read,Chain.closure_cons,memC]
      simp only [const,extra,false_and,exists_false,or_false]
      exact ih

theorem falling (i : Fin n) (w : Word) :
    fall i ∈ read n w ↔ peak false w ≤ i.val := by
  induction w with
  | nil => exact iff_of_true trivial (Nat.zero_le _)
  | cons l w ih =>
    rcases l with ⟨_ | _,k⟩
    · change fall i ∈ (space n).I k (read n w) ↔ _
      rw [memI,ih]
      simp [extra, and_imp, constant, peak]
      grind
    · change fall i ∈ (space n).C k (read n w) ↔ _
      rw [memC,ih]
      simp [extra, and_assoc, constant, peak]

theorem left_bit (i : Fin (n+1)) (j : Fin n) (w : Word) :
    left i j ∈ read n w ↔ front false (i.val+1) (j.val+1) w := by
  induction w with
  | nil => rfl
  | cons l w ih =>
    rcases l with ⟨_ | _,k⟩
    · change left i j ∈ (space n).I k (read n w) ↔ _
      rw [memI,ih]
      simp [extra,or_imp,forall_and,and_imp,constant,front]
      grind
    · change left i j ∈ (space n).C k (read n w) ↔ _
      rw [memC,ih]
      simp [extra,or_and_right,exists_or,and_assoc,constant,front]
      grind

theorem snoc (i j : ℕ) (hi : 0 < i) (hj : 0 < j) (w : Word) (b : Bool) (k : ℕ) :
    front false i j (w ++ [(b,k)]) ↔
      front false i j w ∨ (peak false w < i ∧ peak true w < j ∧ b = true ∧ j ≤ k) := by
  induction w with
  | nil => simp [peak,front]; grind
  | cons l w ih =>
    rcases l with ⟨_ | _,m⟩ <;>
      simp [List.cons_append,front,ih,peak] <;> grind

theorem right_bits (i j : Fin n) (w : Word) :
    (right i j false ∈ read n w ↔ front false (i.val+1) (j.val+1) w.reverse) ∧
    (right i j true ∈ read n w ↔ front false (i.val+1) (j.val+1) w.reverse ∨
      (peak false w ≤ i.val ∧ peak true w ≤ j.val)) := by
  induction w with
  | nil => simp only [read,Chain.empty_word,List.reverse_nil,front,peak]
           exact ⟨⟨fun h => Bool.false_ne_true h, False.elim⟩, iff_of_true rfl (Or.inr ⟨Nat.zero_le _,Nat.zero_le _⟩)⟩
  | cons l w ih =>
    rcases l with ⟨_ | _,k⟩
    · change (right i j false ∈ (space n).I k (read n w) ↔ _) ∧
        (right i j true ∈ (space n).I k (read n w) ↔ _)
      rw [memI,memI,List.reverse_cons,snoc _ _ (Nat.succ_pos _) (Nat.succ_pos _),peak_reverse,peak_reverse]
      simp only [right,extra,Bool.false_eq_true, if_false,if_true, Bool.not_true,Bool.not_false,
        and_imp, peak]
      unfold right at ih
      grind
    · change (right i j false ∈ (space n).C k (read n w) ↔ _) ∧
        (right i j true ∈ (space n).C k (read n w) ↔ _)
      rw [memC,memC,List.reverse_cons,snoc _ _ (Nat.succ_pos _) (Nat.succ_pos _),peak_reverse,peak_reverse]
      simp only [right,extra,Bool.false_eq_true, if_false,if_true, Bool.not_true,Bool.not_false,
        and_assoc, exists_and_left, exists_eq_left, peak]
      unfold right at ih
      grind

end Race.Model

namespace Race
namespace Model

variable {n : ℕ} {u v : Word}

theorem read_peaks (a : Bounded n u) (b : Bounded n v) (e : read n u = read n v) :
    peak false u = peak false v ∧ peak true u = peak true v := by
  have h (i : Fin n) : peak false u ≤ i.val ↔ peak false v ≤ i.val := by
    rw [← falling i, ← falling i, e]
  have k (j : Fin n) : j.val + 1 ≤ peak true u ↔ j.val + 1 ≤ peak true v := by
    let i : Fin (n+1) := ⟨n, Nat.lt_succ_self _⟩
    have f : front false (n+1) (j.val+1) u ↔ front false (n+1) (j.val+1) v := by
      change front false (i.val+1) (j.val+1) u ↔ front false (i.val+1) (j.val+1) v
      rw [← left_bit i j, ← left_bit i j, e]
    rw [front_free _ (Nat.succ_pos _) (Nat.lt_succ_of_le a.1),
        front_free _ (Nat.succ_pos _) (Nat.lt_succ_of_le b.1)] at f
    exact f
  unfold Bounded at a b
  constructor
  · rcases lt_trichotomy (peak false u) (peak false v) with l|r|l
    · have := h ⟨peak false u,by omega⟩; simp at this; omega
    · exact r
    · have := h ⟨peak false v,by omega⟩; simp at this; omega
  · rcases lt_trichotomy (peak true u) (peak true v) with l|r|l
    · have := k ⟨peak true u,by omega⟩; simp at this; omega
    · exact r
    · have := k ⟨peak true v,by omega⟩; simp at this; omega

theorem complete (a : Bounded n u) (b : Bounded n v) (e : read n u = read n v) : Same u v := by
  obtain ⟨lo,hi⟩ := read_peaks a b e
  have extend (w z : Word) (aw : Bounded n w) (az : Bounded n z) (high : peak true w = peak true z)
      (f : ∀ i j : Fin n, front false (i.val+1) (j.val+1) w ↔ front false (i.val+1) (j.val+1) z)
      (i j : ℕ) (ii : 0 < i) (jj : 0 < j) : front false i j w ↔ front false i j z := by
    unfold Bounded at aw az
    by_cases l : n < i
    · rw [front_free j jj (by omega : peak false w < i),front_free j jj (by omega : peak false z < i)]
      simp only [Bool.not_false, high]
    by_cases t : n < j
    · constructor <;> intro m <;> have h := front_peak m <;> simp at h <;> omega
    obtain _ | i := i
    · omega
    obtain _ | j := j
    · omega
    exact f ⟨i,by omega⟩ ⟨j,by omega⟩
  refine ⟨lo,hi,extend u v a b hi ?_,extend u.reverse v.reverse ?_ ?_ ?_ ?_⟩
  · intro i j
    let i' : Fin (n+1) := ⟨i.val,by omega⟩
    have f := (left_bit i' j u).symm.trans ((show left i' j ∈ read n u ↔ left i' j ∈ read n v by rw [e]).trans (left_bit i' j v))
    exact f
  · simpa [Bounded] using a
  · simpa [Bounded] using b
  · simpa using hi
  · intro i j
    rw [← (right_bits i j u).1, ← (right_bits i j v).1,e]

theorem different (u v : Word) : read n u ≠ (read n v)ᶜ := by
  intro eq
  have f : const true ∈ read n u := (constant true u).mpr rfl
  rw [eq] at f
  exact f ((constant true v).mpr rfl)

end Model

namespace Chain
open Model
variable {X : Type*} (D : Chain X) (s : Set X) {n : ℕ} {u v : Word}

def lift (n : ℕ) (t : Set (Point n)) : Set X :=
  {x | ∃ w, Bounded n w ∧ ((read n w = t ∧ x ∈ D.run w s) ∨
    ((read n w)ᶜ = t ∧ x ∉ D.run w s))}

theorem lift_read (a : Bounded n u) :
    D.lift s n (read n u) = D.run u s ∧ D.lift s n (read n u)ᶜ = (D.run u s)ᶜ := by
  constructor
  · ext x
    constructor
    · rintro ⟨w,b,⟨e,h⟩|⟨e,h⟩⟩
      · rw [Chain.run, ← D.sys.eq_of_same (complete b a e) s]
        exact h
      · exact False.elim (different _ _ e.symm)
    · exact fun h => ⟨u,a,.inl ⟨rfl,h⟩⟩
  · ext x
    constructor
    · rintro ⟨w,b,⟨e,h⟩|⟨e,h⟩⟩
      · exact False.elim (different _ _ e)
      · have f : read n w = read n u := compl_injective e
        rw [Chain.run, ← D.sys.eq_of_same (complete b a f) s]
        exact h
    · exact fun h => ⟨u,a,.inr ⟨rfl,h⟩⟩

theorem image_eq (n : ℕ) :
    D.lift s n '' (space n).orbit n (start n) = D.orbit n s := by
  ext x
  constructor
  · rintro ⟨_,⟨w,a,rfl|rfl⟩,rfl⟩
    · exact ⟨w,a,.inl (D.lift_read s a).1.symm⟩
    · exact ⟨w,a,.inr (D.lift_read s a).2.symm⟩
  · rintro ⟨w,a,rfl|rfl⟩
    · exact ⟨_,⟨w,a,.inl rfl⟩,(D.lift_read s a).1⟩
    · exact ⟨_,⟨w,a,.inr rfl⟩,(D.lift_read s a).2⟩

theorem largest (n : ℕ) :
    (D.orbit n s).Finite ∧ (D.orbit n s).ncard ≤ ((space n).orbit n (start n)).ncard := by
  have f : ((space n).orbit n (start n)).Finite := Set.toFinite _
  rw [← D.image_eq s n]
  exact ⟨f.image _,Set.ncard_image_le f⟩

def Full (n : ℕ) := (D.orbit n s).ncard = ((space n).orbit n (start n)).ncard

theorem reflect (full : D.Full s n) (a : Bounded n u) (b : Bounded n v)
    (e : D.run u s = D.run v s) : Same u v := by
  have f : ((space n).orbit n (start n)).Finite := Set.toFinite _
  unfold Full at full
  rw [← D.image_eq s n] at full
  have g := Set.injOn_of_ncard_image_eq full f
  apply complete a b
  exact g ⟨u,a,.inl rfl⟩ ⟨v,b,.inl rfl⟩ (by rw [(D.lift_read s a).1,(D.lift_read s b).1,e])

#print axioms largest
#print axioms reflect
end Chain
end Race

namespace Race

theorem backwards {n : ℕ} (P : ℕ → Prop) (a : P n) (b : ∀ i, i < n → P (i+1) → P i) :
    ∀ i, i ≤ n → P i := by
  intro i hi
  by_cases e : i = n
  · exact e.symm ▸ a
  exact b i (by omega) (backwards P a b (i+1) (by omega))
termination_by i => n-i
decreasing_by omega

theorem grow (f : ℕ → ℕ) (n d : ℕ) (h : ∀ i, i < n → f i + d ≤ f (i+1)) :
    f 0 + n*d ≤ f n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have a := ih (fun i g => h i (by omega))
    have b := h n (by omega)
    rw [Nat.succ_mul]; omega

namespace Chain

variable {X : Type*} (D : Chain X) {i j n : ℕ} {s t : Set X}

theorem down (i : ℕ) (s : Set X) : D.I i s ⊆ s := @interior_subset X (D.top i) s
theorem up (i : ℕ) (s : Set X) : s ⊆ D.C i s := @subset_closure X (D.top i) s
theorem mi (i : ℕ) (h : s ⊆ t) : D.I i s ⊆ D.I i t := D.sys.mono false i h
theorem mc (i : ℕ) (h : s ⊆ t) : D.C i s ⊆ D.C i t := D.sys.mono true i h
theorem ci (e : i ≤ j) (s : Set X) : D.I j s ⊆ D.I i s := D.sys.dec e s
theorem cc (e : i ≤ j) (s : Set X) : D.C i s ⊆ D.C j s := D.sys.inc e s
@[simp] theorem c_zero (s : Set X) : D.C 0 s = s := D.sys.zero true _
@[simp] theorem i_zero (s : Set X) : D.I 0 s = s := D.sys.zero false _
@[simp] theorem closed (i : ℕ) (s : Set X) : D.C i (D.C i s) = D.C i s := D.sys.idem true i _
@[simp] theorem opened (i : ℕ) (s : Set X) : D.I i (D.I i s) = D.I i s := D.sys.idem false i _

theorem ii (e : i ≤ j) (s : Set X) : D.I i (D.I j s) = D.I j s := by
  exact Set.Subset.antisymm (D.down _ _) ((D.opened j s).symm.subset.trans (D.ci e _))

theorem ii' (e : i ≤ j) (s : Set X) : D.I j (D.I i s) = D.I j s := by
  exact Set.Subset.antisymm (D.mi _ (D.down _ _))
    ((D.opened j s).symm.subset.trans (D.mi _ (D.ci e _)))

theorem coarsest (e : i ≤ n) (s : Set X) : D.C i (D.C n s) = D.C n s :=
  Set.Subset.antisymm ((D.cc e _).trans (D.closed _ _).subset) (D.up _ _)

variable [Fintype X]

theorem step_card (st : s ⊆ t) (d : s ≠ t) : s.ncard + 1 ≤ t.ncard :=
  Set.ncard_lt_ncard (Set.ssubset_iff_subset_ne.mpr ⟨st,d⟩)

/-- Two different colors are needed in an open part of the boundary. -/
theorem two {p q : Set X}
    (nested : p ⊆ q) (lo : D.I n s ⊆ p) (hi : q ⊆ D.C n s)
    (cl : D.C n p = p) (ne : D.I n p ≠ D.I n q) :
    p.ncard + 2 ≤ q.ncard := by
  have h : ¬ D.I n q ⊆ p := by
    intro sub
    apply ne
    exact Set.Subset.antisymm (D.mi _ nested)
      ((D.opened _ _).symm.subset.trans (D.mi _ sub))
  obtain ⟨x,hx,hn⟩ := Set.not_subset.mp h
  have cp : @IsClosed X (D.top n) p := cl ▸ @isClosed_closure X (D.top n) p
  let o := D.I n q ∩ pᶜ
  have ho : @IsOpen X (D.top n) o :=
    @IsOpen.inter X (D.top n) _ _ (@isOpen_interior X (D.top n) q)
      (@IsClosed.isOpen_compl X (D.top n) p cp)
  have hx' : x ∈ o := ⟨hx,hn⟩
  have x1 : x ∈ D.C n s := hi (D.down _ _ hx)
  have x2 : x ∈ D.C n sᶜ := by
    rw [C,@closure_compl X (D.top n)]
    exact fun z => hn (lo z)
  obtain ⟨y,hy,ys⟩ := (@mem_closure_iff X (D.top n) _ _).mp x1 o ho hx'
  obtain ⟨z,hz,zs⟩ := (@mem_closure_iff X (D.top n) _ _).mp x2 o ho hx'
  have neq : y ≠ z := by rintro rfl; exact zs ys
  have sub : ({y,z} : Set X) ⊆ q \ p := by
    intro a ha
    rcases ha with rfl | ha
    · exact ⟨D.down _ _ hy.1, hy.2⟩
    · obtain rfl := Set.mem_singleton_iff.mp ha
      exact ⟨D.down _ _ hz.1,hz.2⟩
  have e := Set.ncard_le_ncard sub
  rw [Set.ncard_pair neq] at e
  have g := Set.ncard_sdiff_add_ncard_of_subset nested
  omega

end Chain
end Race

namespace Race.Chain
variable {X : Type*} [Fintype X] (D : Chain X) (s : Set X) {n : ℕ}

/-- Sweep all closure strengths inside a fixed interior. The next threshold
sees the new closure before any competing operation. -/
theorem sweep (full : D.Full s n) {i : ℕ} (hi : i ≤ n) (w : Word)
    (hw : Bounded n w) (act : ∀ j, j < n → ¬front false (i+1) (j+1) w)
    (fix : D.I i (D.run w s) = D.run w s)
    (sub : D.run w s ⊆ D.C n (D.I n s)) :
    (D.run w s).ncard + n ≤ (D.I i (D.C n (D.I n s))).ncard := by
  let f := fun j => D.I i (D.C j (D.run w s))
  have h : ∀ j, j < n → (f j).ncard + 1 ≤ (f (j+1)).ncard := by
    intro j hj
    apply step_card (D.mi _ (D.cc (Nat.le_succ _) _))
    intro e
    have b (k : ℕ) (hk : k ≤ n) : Bounded n ((false,i)::(true,k)::w) := by
      unfold Bounded at hw ⊢
      simp only [peak, Bool.false_eq_true, Bool.true_eq_false, if_true, if_false]
      omega
    have g := (D.reflect s full (b j hj.le) (b (j+1) hj) e).left (i+1) (j+1) (by omega) (by omega)
    simp [front,act j hj] at g
  have count := grow (fun j => (f j).ncard) n 1 h
  simp only [f,Nat.mul_one,c_zero,fix] at count
  have h' : D.C n (D.run w s) ⊆ D.C n (D.I n s) :=
    (D.mc _ sub).trans (D.closed _ _).subset
  exact count.trans (Set.ncard_le_ncard (D.mi _ h'))

theorem inner (hn : 0 < n) (full : D.Full s n) :
    1 + (n+1)*n ≤ (D.C n (D.I n s)).ncard := by
  have pos : 1 ≤ (D.I n s).ncard := by
    have b : Bounded n [(false,n)] := by simp [Bounded,peak]
    have c : Bounded n [(true,n),(false,n)] := by simp [Bounded,peak]
    apply (Set.ncard_pos (Set.toFinite _)).mpr
    by_contra h
    have z := Set.not_nonempty_iff_eq_empty.mp h
    have e : D.I n s = D.C n (D.I n s) := by rw [z,C,@closure_empty X (D.top n)]
    have f := (D.reflect s full b c e).high
    simp [peak] at f
    omega
  let P := fun i => 1 + (n+1-i)*n ≤ (D.I i (D.C n (D.I n s))).ncard
  have base : P n := by
    have h := D.sweep s full (le_refl n) [(false,n)] (by simp [Bounded,peak])
      (by intro j _; simp [front]) (D.opened n s) (D.up _ _)
    simp only [interior_cons,empty_word] at h
    unfold P
    rw [show n+1-n=1 by omega, one_mul]
    omega
  have step : ∀ i, i < n → P (i+1) → P i := by
    intro i hi ih
    have h := D.sweep s full hi.le [(false,i+1),(true,n),(false,n)]
      (by simp [Bounded,peak]; omega)
      (by intro j _; simp [front]) (D.ii (Nat.le_succ i) _) (D.down _ _)
    simp only [interior_cons,closure_cons,empty_word] at h
    unfold P at ih ⊢
    rw [show n+1-i = (n+1-(i+1))+1 by omega,Nat.succ_mul]
    omega
  have h := backwards P base step 0 (Nat.zero_le _)
  simpa [P] using h

end Race.Chain

namespace Race.Chain
variable {X : Type*} [Fintype X] (D : Chain X) (s : Set X) {n : ℕ}

/-- Between consecutive interior strengths we force n open boundary pieces
and one additional point. -/
theorem band (full : D.Full s n) {i : ℕ} (hi : i < n) :
    (D.C n (D.I (i+1) s)).ncard + (2*n+1) ≤ (D.C n (D.I i s)).ncard := by
  let f := fun j => D.C n (D.I (i+1) (D.C j (D.I i s)))
  have le (j : ℕ) (hj : j ≤ n) : f j ⊆ D.C n (D.I i s) :=
    (D.mc _ ((D.down _ _).trans (D.cc hj _))).trans (D.closed _ _).subset
  have st (j : ℕ) (hj : j < n) : (f j).ncard + 2 ≤ (f (j+1)).ncard := by
    apply D.two (n := n) (s := s)
    · exact D.mc _ (D.mi _ (D.cc (Nat.le_succ _) _))
    · have e := D.ci hi s
      rw [← D.ii' (Nat.le_succ i) s] at e
      exact e.trans ((D.mi _ (D.up _ _)).trans (D.up _ _))
    · exact (le _ hj).trans (D.mc _ (D.down _ _))
    · exact D.closed _ _
    · intro e
      let w := fun k => [(false,n),(true,n),(false,i+1),(true,k),(false,i)]
      have b (k : ℕ) (hk : k ≤ n) : Bounded n (w k) := by
        simp [w,Bounded,peak]; omega
      have t := (D.reflect s full (b j hj.le) (b (j+1) hj) e).right (i+1) (j+1) (by omega) (by omega)
      simp [w,front] at t
  have count := grow (fun j => (f j).ncard) n 2 st
  have first : f 0 = D.C n (D.I (i+1) s) := by simp [f,D.ii' (Nat.le_succ i)]
  rw [first] at count
  have extra : (f n).ncard + 1 ≤ (D.C n (D.I i s)).ncard := by
    apply step_card (le n le_rfl)
    intro e
    have a : Bounded n [(true,n),(false,i+1),(true,n),(false,i)] := by
      simp [Bounded,peak]; omega
    have b : Bounded n [(true,n),(false,i)] := by simp [Bounded,peak]; omega
    have z := (D.reflect s full a b e).low
    simp [peak] at z
  omega

theorem lower (hn : 0 < n) (full : D.Full s n) :
    3*n^2+2*n+2 ≤ Fintype.card X := by
  have inner := D.inner s hn full
  let P := fun i => 1 + (n+1)*n + (n-i)*(2*n+1) ≤ (D.C n (D.I i s)).ncard
  have base : P n := by simpa [P] using inner
  have step : ∀ i, i < n → P (i+1) → P i := by
    intro i h ih
    have e := D.band s full h
    unfold P at ih ⊢
    rw [show n-i = n-(i+1)+1 by omega,Nat.succ_mul (n-(i+1)) (2*n+1)]
    omega
  have count := backwards P base step 0 (Nat.zero_le _)
  simp only [P,Nat.sub_zero,i_zero] at count
  have ext : (D.C n s).ncard + 1 ≤ (Set.univ : Set X).ncard := by
    apply step_card (Set.subset_univ _)
    intro h
    have a : Bounded n [(false,n),(true,n)] := by simp [Bounded,peak]
    have b : Bounded n [(true,n)] := by simp [Bounded,peak]
    have e : D.I n (D.C n s) = D.C n s := by rw [h,I,@interior_univ X (D.top n)]
    have z := (D.reflect s full a b e).low
    simp [peak] at z
    omega
  rw [Set.ncard_univ,Nat.card_eq_fintype_card] at ext
  rw [show 3*n^2+2*n+2 = 1 + (n+1)*n + n*(2*n+1) + 1 by ring]
  omega

#print axioms lower
end Race.Chain

namespace Race

/-- Maximization compares all starting sets in all chains, including infinite carriers. -/
def Maximal {X : Type} (D : Chain X) (s : Set X) (n : ℕ) : Prop :=
  ∀ (Y : Type) (E : Chain Y) (t : Set Y), (E.orbit n t).ncard ≤ (D.orbit n s).ncard

def sizes (n : ℕ) : Set ℕ :=
  {m | ∃ (X : Type) (f : Fintype X) (D : Chain X) (s : Set X),
    @Fintype.card X f = m ∧ Maximal D s n}

theorem minimum (n : ℕ) (hn : 0 < n) :
    IsLeast (sizes n) (3*n^2+2*n+2) := by
  constructor
  · refine ⟨Model.Point n,inferInstance,Model.space n,Model.start n,Model.size n,?_⟩
    exact fun Y E t => (E.largest t n).2
  · rintro m ⟨X,f,D,s,rfl,h⟩
    have full : D.Full s n :=
      le_antisymm (D.largest s n).2 (h (Model.Point n) (Model.space n) (Model.start n))
    exact D.lower s hn full

example : IsLeast (sizes 1) 7 := minimum 1 (by decide)
example : IsLeast (sizes 2) 18 := minimum 2 (by decide)
example : IsLeast (sizes 3) 35 := minimum 3 (by decide)
example : IsLeast (sizes 4) 58 := minimum 4 (by decide)
example : IsLeast (sizes 5) 87 := minimum 5 (by decide)

#print axioms Chain.orbit_iff
#print axioms Model.size
#print axioms minimum

end Race

namespace Race

/-- The strongest closure to the left of the first interior of strength at least i. -/
def probe (i : ℕ) : Word → ℕ
  | [] => 0
  | (false,k)::w => if k < i then probe i w else 0
  | (true,k)::w => max k (probe i w)

theorem probe_spec (i j : ℕ) (w : Word) (h : 0 < j) :
    front false i j w ↔ j ≤ probe i w := by
  induction w with
  | nil => simp [front,probe,Nat.not_le.mpr h]
  | cons l w ih =>
    rcases l with ⟨_ | _,k⟩
    · simp [front,probe,ih]; split <;> grind
    · simp [front,probe,ih]

theorem unchanged (i : ℕ) (w : Word) (h : (false,i) ∉ w) : probe (i+1) w = probe i w := by
  induction w with
  | nil => rfl
  | cons l w ih =>
    rcases l with ⟨_ | _,k⟩ <;> simp at h
    · simp only [probe, ih h.2]
      simp only [show k < i+1 ↔ k < i by omega]
    · simp only [probe, ih h]

def cuts (u v : Word) := 1 :: (u ++ v).map (fun e => e.2 + 1)

def agrees (u v : Word) : Bool :=
  peak false u == peak false v && peak true u == peak true v &&
    (cuts u v).all (fun i => probe i u == probe i v && probe i u.reverse == probe i v.reverse)

theorem cover_cuts (u v : Word)
    (f : ∀ i ∈ cuts u v, probe i u = probe i v ∧ probe i u.reverse = probe i v.reverse) :
    ∀ i, 0 < i → probe i u = probe i v ∧ probe i u.reverse = probe i v.reverse := by
  intro i h
  induction i with
  | zero => omega
  | succ i ih =>
    by_cases b : i+1 ∈ cuts u v
    · exact f _ b
    have a : 0 < i := by
      cases i with
      | zero => exact False.elim (b (by simp [cuts]))
      | succ => omega
    have g : (false,i) ∉ u ++ v := by
      intro m
      exact b (List.mem_cons_of_mem _ (List.mem_map.mpr ⟨_,m,rfl⟩))
    simp at g
    rw [unchanged i u g.1,unchanged i v g.2,unchanged i u.reverse (by simpa using g.1),
      unchanged i v.reverse (by simpa using g.2)]
    exact ih a

theorem agrees_iff (u v : Word) : agrees u v = true ↔ Same u v := by
  simp only [agrees, Bool.and_eq_true, beq_iff_eq, List.all_eq_true]
  constructor
  · rintro ⟨⟨lo,hi⟩,h⟩
    have all := cover_cuts u v h
    refine ⟨lo,hi,?_,?_⟩ <;> intro i j a b <;> rw [probe_spec _ _ _ b,probe_spec _ _ _ b]
    · rw [(all i a).1]
    · rw [(all i a).2]
  · intro h
    refine ⟨⟨h.low,h.high⟩,?_⟩
    intro i hi
    have pos : 0 < i := by
      rcases List.mem_cons.mp hi with rfl | f
      · omega
      obtain ⟨x,_,rfl⟩ := List.mem_map.mp f
      exact Nat.succ_pos _
    have eq (w z : Word) (p : ∀ j, 0 < j → (front false i j w ↔ front false i j z)) :
        probe i w = probe i z := by
      have all (j : ℕ) (hj : 0 < j) : j ≤ probe i w ↔ j ≤ probe i z := by
        rw [← probe_spec _ _ _ hj, ← probe_spec _ _ _ hj]; exact p _ hj
      have := all (probe i w + 1) (by omega)
      have := all (probe i z + 1) (by omega)
      omega
    exact ⟨eq u v (fun j => h.left i j pos),eq _ _ (fun j => h.right i j pos)⟩

/-- A missing operator is complement. Read from the right. -/
abbrev Script := List (Option Letter)

def normal : Script → Bool × Word
  | [] => (false,[])
  | none :: w => (!(normal w).1,(normal w).2)
  | some (b,k) :: w =>
    ((normal w).1, ((if (normal w).1 then !b else b),k)::(normal w).2)

def test (u v : Script) : Bool :=
  (normal u).1 == (normal v).1 && agrees (normal u).2 (normal v).2

namespace Chain

variable {X : Type*} (D : Chain X) (s : Set X)

def act : Script → Set X
  | [] => s
  | none :: w => (act w)ᶜ
  | some (b,k)::w => D.sys.op b k (act w)

theorem push (w : Script) :
    D.act s w = if (normal w).1 then (D.run (normal w).2 s)ᶜ else D.run (normal w).2 s := by
  induction w with
  | nil => rfl
  | cons op w ih =>
    rcases op with _ | ⟨b,k⟩
    · rw [act,ih]; cases e : (normal w).1 <;> simp [normal,e]
    · rw [act,ih]
      cases e : (normal w).1
      · simp only [normal,e,Bool.false_eq_true,if_false]; rfl
      · cases b
        · change D.I k (D.run (normal w).2 s)ᶜ = _
          simp only [normal,e,if_true,Bool.not_false,closure_cons]
          exact @interior_compl X (D.top k) _
        · change D.C k (D.run (normal w).2 s)ᶜ = _
          simp only [normal,e,if_true,Bool.not_true,interior_cons]
          exact @closure_compl X (D.top k) _

theorem certify {u v : Script} (h : test u v = true) : D.act s u = D.act s v := by
  simp only [test,Bool.and_eq_true,beq_iff_eq,agrees_iff] at h
  have e : D.run (normal u).2 s = D.run (normal v).2 s := D.sys.eq_of_same h.2 s
  rw [push,push,h.1,e]

end Chain

theorem refute (n : ℕ) {u v : Script} (a : Bounded n (normal u).2) (b : Bounded n (normal v).2)
    (h : test u v = false) :
    (Model.space n).act (Model.start n) u ≠ (Model.space n).act (Model.start n) v := by
  intro e
  rw [Chain.push,Chain.push] at e
  unfold test at h
  cases eu : (normal u).1 <;> cases ev : (normal v).1 <;> simp only [eu,ev,Bool.false_eq_true,
    if_true,if_false,Bool.false_beq, Bool.true_beq, Bool.true_and] at e h
  · have g := (agrees_iff _ _).mpr (Model.complete a b e)
    simp [g] at h
  · exact Model.different _ _ e
  · exact Model.different _ _ e.symm
  · have g := (agrees_iff _ _).mpr (Model.complete a b (compl_injective e))
    simp [g] at h

#print axioms Chain.certify
#print axioms refute
end Race
