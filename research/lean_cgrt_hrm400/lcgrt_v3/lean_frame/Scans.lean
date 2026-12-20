import SharpFrame
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Sigma
import Mathlib.Data.Nat.Choose.Basic

namespace Race.Frame
noncomputable section

/-- The entry at t is the largest closure index before the first
    interior with index at least t + 1. -/
@[ext] structure Scan (i j : ℕ) where
  get : ℕ → ℕ
  mono : Monotone get
  tail : ∀ t, i ≤ t → get t = j

namespace Scan
variable {i j : ℕ}

theorem le (f : Scan i j) (t : ℕ) : f.get t ≤ j :=
  (f.mono (le_max_left t i)).trans_eq (f.tail _ (le_max_right _ _))

def lastI (f : Scan i (j+1)) : Scan (i+1) (j+1) :=
  ⟨f.get,f.mono,fun t h => f.tail t (by omega)⟩

def lastC (f : Scan (i+1) j) : Scan (i+1) (j+1) where
  get t := if t ≤ i then f.get t else j+1
  mono := by
    intro a b h
    dsimp only
    split <;> split
    · exact f.mono h
    · exact (f.le _).trans (Nat.le_succ _)
    · omega
    · exact le_rfl
  tail := by intro t h; simp [show ¬t ≤ i by omega]

theorem choice (f : Scan (i+1) (j+1)) :
    (∃ u, f = lastI u) ∨ (∃ v, f = lastC v) := by
  by_cases e : f.get i = j+1
  · left
    exact ⟨⟨f.get,f.mono,fun t h => le_antisymm (f.le _) (e.ge.trans (f.mono h))⟩,by ext; rfl⟩
  · right
    have b := f.le i
    let v : Scan (i+1) j :=
      ⟨fun t => min (f.get t) j,fun _ _ h => min_le_min_right j (f.mono h),
       fun t h => by simp [f.tail t h]⟩
    refine ⟨v,?_⟩
    ext t
    simp only [lastC,v]
    split
    · next h => have := f.mono h; omega
    · next h => exact f.tail t (by omega)

def splitEquiv (i j : ℕ) : (Scan i (j+1) ⊕ Scan (i+1) j) ≃ Scan (i+1) (j+1) := by
  apply Equiv.ofBijective (Sum.elim lastI lastC)
  constructor
  · rintro (p | p) (q | q) h <;> simp only [Sum.elim_inl,Sum.elim_inr] at h
    · exact congrArg Sum.inl (Scan.ext (congrArg (@Scan.get (i+1) (j+1)) h))
    · have a := congrArg (fun f => f.get i) h
      simp [lastI,lastC,p.tail i le_rfl] at a
      have := q.le i
      omega
    · have a := congrArg (fun f => f.get i) h
      simp [lastI,lastC,q.tail i le_rfl] at a
      have := p.le i
      omega
    · apply congrArg Sum.inr
      ext t
      by_cases e : t ≤ i
      · simpa [lastC,e] using congrArg (fun f => f.get t) h
      · rw [p.tail t (by omega),q.tail t (by omega)]
  · intro f
    rcases choice f with ⟨u,rfl⟩ | ⟨v,rfl⟩
    · exact ⟨.inl u,rfl⟩
    · exact ⟨.inr v,rfl⟩

instance (i j : ℕ) : Fintype (Scan i j) := by
  classical
  let encode := fun (f : Scan i j) (t : Fin i) => (⟨f.get t, Nat.lt_succ_of_le (f.le t)⟩ : Fin (j+1))
  apply Fintype.ofInjective encode
  intro f g h
  ext t
  by_cases a : t < i
  · exact congrArg Fin.val (congrFun h ⟨t,a⟩)
  · rw [f.tail t (by omega),g.tail t (by omega)]

theorem count (i j : ℕ) : Fintype.card (Scan i j) = (i+j).choose i := by
  induction i generalizing j with
  | zero =>
    simp only [Nat.zero_add,Nat.choose_zero_right,Fintype.card_eq_one_iff]
    refine ⟨⟨fun _ => j,monotone_const,fun _ _ => rfl⟩,fun f => ?_⟩
    ext t
    exact f.tail _ (Nat.zero_le t)
  | succ i ih =>
    induction j with
    | zero =>
      simp only [Nat.add_zero,Nat.choose_self,Fintype.card_eq_one_iff]
      refine ⟨⟨fun _ => 0,monotone_const,fun _ _ => rfl⟩,fun f => ?_⟩
      ext t
      exact Nat.eq_zero_of_le_zero (f.le t)
    | succ j prev =>
      rw [← Fintype.card_congr (splitEquiv i j),Fintype.card_sum,ih,prev,
        show i+1+(j+1) = i+j+1+1 by omega, Nat.choose_succ_succ]
      rw [show i + (j+1) = i+j+1 by omega,show i+1+j = i+j+1 by omega]

#print axioms count
end Scan
end
end Race.Frame
