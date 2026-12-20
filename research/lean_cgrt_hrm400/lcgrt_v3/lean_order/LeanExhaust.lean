import LeanOrder
import Mathlib.Data.Fintype.Powerset

namespace Race.Free
variable {H : Facts} {m n : ℕ}

/-- Restrict the proof model to bounded principal elements. -/
def Range (H : Facts) (m n : ℕ) (s : State H) : Prop :=
  ∃ x : Fin (m+1), ∃ w : Word, Bounded n w ∧ eval (system H) (env H) (w,x.val) = s

abbrev Box (H : Facts) (m n : ℕ) := {s : State H // Range H m n s}

theorem embed (H : Facts) (m n : ℕ) :
    ∃ f : Box H m n → Fin (m+1) × Set (Model.Point n), Function.Injective f := by
  classical
  have g (s : Box H m n) := s.property
  unfold Range at g
  choose x w b e using g
  refine ⟨fun s => (x s,Model.read n (w s)),?_⟩
  intro s t h
  have ex : x s = x t := congrArg Prod.fst h
  have same := Model.complete (b s) (b t) (congrArg Prod.snd h)
  apply Subtype.ext
  rw [← e s,← e t,ex]
  exact (system H).eq_of_same same _

theorem bounded_card (H : Facts) (m n : ℕ) :
    ∃ F : Fintype (Box H m n), @Fintype.card _ F ≤ (m+1) * 2^(3*n^2+2*n+2) := by
  classical
  obtain ⟨f,g⟩ := embed H m n
  let inst := Fintype.ofInjective f g
  refine ⟨inferInstance,?_⟩
  have c := Fintype.card_le_of_injective f g
  rw [Fintype.card_prod,Fintype.card_fin,Fintype.card_set,Model.size] at c
  exact c

def act (b : Bool) (i : ℕ) (s : Box H m n) : Box H m n :=
  ⟨(system H).op b (min i n) s.val, by
    obtain ⟨x,w,h,e⟩ := s.property
    refine ⟨x,(b,min i n)::w,?_,?_⟩
    · cases b <;> simp [Bounded,peak] at h ⊢ <;> omega
    · rw [← e]; rfl⟩

def finiteSystem (H : Facts) (m n : ℕ) : System (Box H m n) where
  op := act
  mono := fun b i _ _ h => (system H).mono b (min i n) h
  idem := fun b i s => Subtype.ext ((system H).idem b (min i n) s.val)
  zero := by
    intro b s
    apply Subtype.ext
    change (system H).op b (min 0 n) s.val = s.val
    rw [Nat.zero_min,System.zero]
  inc := by
    intro i j h s
    exact (system H).inc (min_le_min_right n h) s.val
  dec := by
    intro i j h s
    exact (system H).dec (min_le_min_right n h) s.val

def finiteEnv (H : Facts) (m n : ℕ) (i : ℕ) : Box H m n :=
  ⟨env H (min i m),⟨⟨min i m,by omega⟩,[],by simp [Bounded,peak],rfl⟩⟩

def fits (m n : ℕ) (x : Term) := x.2 ≤ m ∧ Bounded n x.1

theorem agrees {x : Term} (h : fits m n x) :
    (eval (finiteSystem H m n) (finiteEnv H m n) x).val = eval (system H) (env H) x := by
  rcases x with ⟨w,i⟩
  change i ≤ m ∧ Bounded n w at h
  change ((finiteSystem H m n).run w (finiteEnv H m n i)).val = (system H).run w (env H i)
  induction w with
  | nil =>
    change env H (min i m) = env H i
    rw [min_eq_left h.1]
  | cons l w ih =>
    rcases l with ⟨b,k⟩
    have g : k ≤ n ∧ Bounded n w := by
      cases b <;> simp [Bounded,peak] at h ⊢ <;> omega
    change (system H).op b (min k n) (((finiteSystem H m n).run w (finiteEnv H m n i)).val) = _
    rw [min_eq_left g.1,ih ⟨h.1,g.2⟩]
    rfl

/-- Failure of derivability has a bounded countermodel in the abstract poset semantics. -/
theorem countermodel {a b : Term} (ha : fits m n a) (hb : fits m n b)
    (hs : ∀ x y, H x y → fits m n x ∧ fits m n y) (bad : ¬Route H a b) :
    ∃ (Y : Type) (_ : PartialOrder Y) (_ : Fintype Y) (D : System Y) (v : ℕ → Y),
      Fintype.card Y ≤ (m+1)*2^(3*n^2+2*n+2) ∧
      (∀ x y, H x y → eval D v x ≤ eval D v y) ∧ ¬eval D v a ≤ eval D v b := by
  obtain ⟨F,hF⟩ := bounded_card H m n
  refine ⟨Box H m n,inferInstance,F,finiteSystem H m n,finiteEnv H m n,hF,?_,?_⟩
  · intro x y f
    change (eval _ _ x : Box H m n).val ≤ (eval _ _ y : Box H m n).val
    rw [agrees (hs _ _ f).1,agrees (hs _ _ f).2,realize,realize]
    exact fun _ h => Route.trans h (Route.premise f)
  · intro g
    change (eval _ _ a : Box H m n).val ≤ (eval _ _ b : Box H m n).val at g
    rw [agrees ha,agrees hb,realize,realize] at g
    exact bad (g (show a ∈ (principal H a).val from Route.refl a))

#print axioms countermodel
end Race.Free
namespace Race.Block

abbrev Rules := List (Term × Term)
def facts (rs : Rules) : Facts := fun x y => (x,y) ∈ rs

def hit (s : List Term) (t : Term) : Bool :=
  s.any fun e => e.2 == t.2 && below e.1 t.1

def closed (rs : Rules) (s : List Term) : Bool :=
  s.all fun e => rs.all fun r =>
    if e.2 == r.1.2 then
      e.1.inits.all fun c => !(below e.1 (c ++ r.1.1)) || hit s (c ++ r.2.1,r.2.2)
    else true

def check (rs : Rules) (s : List Term) (a b : Term) : Bool :=
  hit s a && closed rs s && !(hit s b)

variable {a b : Term} {s : List Term} {rs : Rules}

theorem hit_iff (s : List Term) (t : Term) : hit s t = true ↔
    ∃ e ∈ s, e.2 = t.2 ∧ Below e.1 t.1 := by
  simp only [hit,List.any_eq_true,Bool.and_eq_true,beq_iff_eq,below_iff]

theorem weaker {p q : Word} {x : ℕ} (h : hit s (p,x) = true)
    (e : Below p q) : hit s (q,x) = true := by
  obtain ⟨r,m,f,g⟩ := (hit_iff _ _).mp h
  exact (hit_iff _ _).mpr ⟨r,m,f,g.trans e⟩

theorem invariant (g : closed rs s = true) (r : Route (facts rs) a b)
    (init : hit s a = true) : hit s b = true := by
  induction r with
  | finish le => exact weaker init le
  | @use p c t u v x y z fact cut ok next ih =>
    obtain ⟨e,m,f,h⟩ := (hit_iff _ _).mp init
    obtain ⟨q,b,eq,le,d⟩ := Cut.interpolate e.1 c u (h.trans ok)
    have mem : q ∈ e.1.inits := (List.mem_inits _ _).mpr ⟨b,eq.symm⟩
    simp only [closed,List.all_eq_true] at g
    have step := g e m ((u,x),(v,y)) fact
    change e.2 = x at f
    simp only [f,beq_self_eq_true,if_true] at step
    have o := List.all_eq_true.mp step q mem
    have hit' : hit s (q ++ v,y) = true := by
      simpa only [(below_iff _ _).mpr d,Bool.not_true,Bool.false_or] using o
    exact ih (weaker hit' (le.post v))

theorem reject (rs : Rules) (s : List Term) (a b : Term)
    (h : check rs s a b = true) : ¬Valid (facts rs) a b := by
  simp only [check,Bool.and_eq_true] at h
  intro valid
  have e := invariant h.1.2 (Free.complete valid) h.1.1
  simp [e] at h

#print axioms reject
end Race.Block
