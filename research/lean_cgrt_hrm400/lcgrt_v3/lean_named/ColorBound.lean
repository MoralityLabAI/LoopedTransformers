import PremiseBound

/-! If removing all facts of any one color permits a counterexample, every
sufficient context uses each color. Repeated facts are allowed. -/
namespace Race.Named
open Block

abbrev Tagged := List (ℕ × (Term × Term))

def omitColor (rs : Tagged) (i : ℕ) : Rules :=
  (rs.filter fun p => p.1 != i).map Prod.snd

theorem lift_tags {rs : Tagged} {xs : Rules} (h : xs ⊆ rs.map Prod.snd) :
    ∃ ys : Tagged, ys ⊆ rs ∧ ys.map Prod.snd = xs := by
  induction xs with
  | nil => exact ⟨[],by simp,rfl⟩
  | cons x xs ih =>
    obtain ⟨p,hp,hx⟩ := List.mem_map.mp (h List.mem_cons_self)
    obtain ⟨ys,g,e⟩ := ih (fun _ m => h (List.mem_cons_of_mem _ m))
    exact ⟨p::ys,List.cons_subset.mpr ⟨hp,g⟩,by simp [hx,e]⟩

def packed (n : ℕ) (rs : Tagged) (a b : Term) (k : ℕ)
    (ms : List (ℕ × Masks.Model)) :=
  ((ms.map Prod.fst) == List.range k) &&
    ms.all fun m => Masks.check n (omitColor rs m.1) a b m.2

theorem packing (n : ℕ) (rs : Tagged) (a b : Term) (k : ℕ)
    (ms : List (ℕ × Masks.Model)) (good : packed n rs a b k ms) :
    AtLeast (rs.map Prod.snd) a b k := by
  simp only [packed,Bool.and_eq_true,beq_iff_eq,List.all_eq_true] at good
  intro xs sub h
  obtain ⟨ys,inc,rfl⟩ := lift_tags sub
  have covers : Finset.range k ⊆ (ys.map Prod.fst).toFinset := by
    intro i e
    by_contra miss
    have m : i ∈ ms.map Prod.fst := good.1.symm ▸ List.mem_range.mpr (Finset.mem_range.mp e)
    obtain ⟨p,hp,rfl⟩ := List.mem_map.mp m
    have smaller : ys.map Prod.snd ⊆ omitColor rs p.1 := by
      intro t ht
      obtain ⟨z,hz,rfl⟩ := List.mem_map.mp ht
      have ne : z.1 ≠ p.1 :=
        fun eq => miss (List.mem_toFinset.mpr (List.mem_map.mpr ⟨z,hz,eq⟩))
      exact List.mem_map.mpr ⟨z,List.mem_filter.mpr ⟨inc hz,bne_iff_ne.mpr ne⟩,rfl⟩
    have w := Masks.witness _ _ _ _ _ (good.2 _ hp)
    exact w.2 (h _ _ _ (fun x y m => w.1 x y (smaller m)))
  simpa using le_trans (Finset.card_le_card covers) (List.toFinset_card_le _)

#print axioms packing
end Race.Named
