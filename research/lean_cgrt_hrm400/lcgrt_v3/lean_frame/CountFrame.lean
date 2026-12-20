import TwoScans
namespace Race.Frame
noncomputable section

variable {n : ℕ}

abbrev Code (n : ℕ) :=
  Σ i : Fin (n+1), Σ j : Fin (n+1), Scan i.val j.val × Scan i.val j.val

theorem bounded_build (i j : Fin (n+1)) (f g : Scan i.val j.val) :
    Bounded n (build f g) := by
  have h := build_left f g
  simp only [Bounded,h.1,h.2.1]
  exact ⟨Nat.le_of_lt_succ i.isLt,Nat.le_of_lt_succ j.isLt⟩

def decode (z : Code n) : World n :=
  point (build z.2.2.1 z.2.2.2) (bounded_build z.1 z.2.1 _ _)

theorem bijective (n : ℕ) : Function.Bijective (decode (n := n)) := by
  constructor
  · rintro ⟨i,j,f,g⟩ ⟨k,l,p,q⟩ e
    have h := Model.complete (bounded_build i j f g) (bounded_build k l p q)
      (congrArg (fun w : World n => w.val) e)
    have ei : i = k := Fin.ext (((build_left f g).1.symm.trans h.low).trans (build_left p q).1)
    have ej : j = l := Fin.ext (((build_left f g).2.1.symm.trans h.high).trans (build_left p q).2.1)
    subst k l
    have a := recover (build_left f g) (build_left p q) h.left
    have b := recover (build_right f g) (build_right p q) h.right
    rw [a,b]
  · intro p
    obtain ⟨w,hw,he⟩ := p.property
    let i : Fin (n+1) := ⟨peak false w,Nat.lt_succ_of_le hw.1⟩
    let j : Fin (n+1) := ⟨peak true w,Nat.lt_succ_of_le hw.2⟩
    obtain ⟨f,a⟩ := from_word (i := i) (j := j) w rfl rfl
    obtain ⟨g,b⟩ := from_word (i := i) (j := j) w.reverse (peak_reverse _ _) (peak_reverse _ _)
    refine ⟨⟨i,j,f,g⟩,Subtype.ext ?_⟩
    change Model.read n (build f g) = _
    rw [← he]
    exact (Model.space n).sys.eq_of_same
      ⟨(build_left f g).1,(build_left f g).2.1,
        sameFront (build_left f g) a,sameFront (build_right f g) b⟩ _

/-- The number of unsigned words up to universal equality. -/
def K (n : ℕ) : ℕ :=
  ∑ i ∈ Finset.range (n+1), ∑ j ∈ Finset.range (n+1), (Nat.choose (i+j) i)^2

theorem count (n : ℕ) : size n = K n := by
  unfold size
  rw [← Fintype.card_congr (Equiv.ofBijective decode (bijective n))]
  simp only [Code,Fintype.card_sigma,Fintype.card_prod,Scan.count,K,pow_two]
  rw [← Fin.sum_univ_eq_sum_range]
  apply Finset.sum_congr rfl
  intro i _
  rw [← Fin.sum_univ_eq_sum_range]

theorem minimum (n k : ℕ) : Enough n k ↔ K n ≤ k := by rw [sharp,count]

theorem examples : K 0 = 1 ∧ K 1 = 7 ∧ K 2 = 63 ∧ K 3 = 697 ∧ K 4 = 8549 := by decide

#print axioms count
#print axioms minimum
#print axioms examples
end
end Race.Frame
