import SmallTable

namespace Race.Stair
open Frame Block

/-- Force a different witness in each of m consecutive set differences. -/
def left (i : ℕ) : Term := ([],i+2)
def goal : Term := ([],0)
def dest : Term := ([],1)

def pattern (ws : List Word) (rs : Rules) : Prop :=
  (∀ i : Fin ws.length,
    (goal,(ws.get i,i.val+2)) ∈ rs ∧ ((ws.get i,i.val+3),dest) ∈ rs) ∧
  (∀ i : Fin ws.length, 0 < i.val → i.val+1 < ws.length → (left (i.val+1),left i.val) ∈ rs)

instance (ws : List Word) (rs : Rules) : Decidable (pattern ws rs) := by
  unfold pattern
  apply instDecidableAnd

theorem force {X : Type*} (D : Chain X) (v : ℕ → Set X) (ws : List Word) (rs : Rules)
    (pat : pattern ws rs) (h : Witness D v (facts rs) goal dest) :
    ∃ f : Fin ws.length → X, Function.Injective f := by
  have each (i : Fin ws.length) : ∃ x : X, x ∈ v (i.val+2) ∧ x ∉ v (i.val+3) := by
    by_contra! e
    have a := h.1 _ _ (show facts rs goal (ws.get i,i.val+2) from (pat.1 i).1)
    have b := h.1 _ _ (show facts rs (ws.get i,i.val+3) dest from (pat.1 i).2)
    exact h.2 (a.trans ((D.sys.monotone (ws.get i)
      (show v (i.val+2) ⊆ v (i.val+3) from fun {x} m => e x m)).trans b))
  have decreasing (i j : ℕ) (hi : 0 < i) (e : i ≤ j) (hj : j < ws.length) :
      v (j+2) ⊆ v (i+2) := by
    induction e with
    | refl => exact Set.Subset.refl _
    | @step t le ih =>
      have g := pat.2 ⟨t,by omega⟩ (lt_of_lt_of_le hi le) hj
      exact (h.1 (left (t+1)) (left t) g).trans (ih (by omega))
  choose f yes no using each
  have sep (i j : Fin ws.length) (lt : i.val < j.val) (e : f i = f j) : False := by
    have hit := decreasing (i.val+1) j.val (by omega) lt j.isLt (yes j)
    rw [← e] at hit
    exact no i hit
  refine ⟨f,fun i j e => Fin.ext ?_⟩
  exact le_antisymm (le_of_not_gt fun a => sep _ _ a e.symm)
    (le_of_not_gt fun a => sep _ _ a e)

theorem lower {X : Type*} [Fintype X] (D : Chain X) (v : ℕ → Set X) (ws : List Word) (rs : Rules)
    (pat : pattern ws rs) (h : Witness D v (facts rs) goal dest) :
    ws.length ≤ Fintype.card X := by
  obtain ⟨f,inj⟩ := force D v ws rs pat h
  simpa using Fintype.card_le_of_injective f inj

#print axioms lower
end Race.Stair
