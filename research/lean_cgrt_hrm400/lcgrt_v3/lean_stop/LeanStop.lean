import Mathlib

/- The fixed-gain part of the ranker. Inputs may be any real anchors. -/
noncomputable section
namespace LeanStop

abbrev Hidden := Fin 8 → ℝ
abbrev State := Hidden × ℝ

def direction (i : Fin 8) : ℝ := if i.val < 4 then 1 else -1
def tick (a : Hidden) (y : ℝ) (z : Hidden) : Hidden :=
  fun i => max (a i + (z i + y) / 4) 0
def latent (a : Hidden) (p : State) := tick a p.2 (tick a p.2 p.1)
def readout (z : Hidden) := ∑ i, direction i * z i
def cycle (a : Hidden) (b : ℝ) (p : State) : State :=
  (latent a p, b + 3 / 16 * readout (latent a p) + p.2 / 8)

theorem tick_bound (a z u : Hidden) (y t D E : ℝ)
    (hz : ∀ i, |z i - u i| ≤ D) (hy : |y - t| ≤ E) (i : Fin 8) :
    |tick a y z i - tick a t u i| ≤ (D + E) / 4 := by
  refine (abs_max_sub_max_le_abs _ _ _).trans ?_
  obtain ⟨h₁, h₂⟩ := abs_le.mp (hz i)
  obtain ⟨h₃, h₄⟩ := abs_le.mp hy
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem latent_bound (a : Hidden) (p q : State) (i : Fin 8) :
    |latent a p i - latent a q i| ≤ 3 * dist p q / 8 := by
  have hz : ∀ j, |p.1 j - q.1 j| ≤ dist p q := by
    intro j
    rw [← Real.dist_eq, Prod.dist_eq]
    exact (dist_le_pi_dist p.1 q.1 j).trans (le_max_left _ _)
  have hy : |p.2 - q.2| ≤ dist p q := by
    rw [← Real.dist_eq, Prod.dist_eq]
    exact le_max_right _ _
  have h := tick_bound a _ _ _ _ _ _ (tick_bound a _ _ _ _ _ _ hz hy) hy i
  exact h.trans (by linarith)

theorem readout_bound (a : Hidden) (p q : State) :
    |readout (latent a p) - readout (latent a q)| ≤ 3 * dist p q := by
  unfold readout
  rw [← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc
    _ ≤ ∑ _i : Fin 8, 3 * dist p q / 8 := by
      apply Finset.sum_le_sum
      intro i _
      have hd : |direction i| = 1 := by unfold direction; split <;> norm_num
      rw [← mul_sub, abs_mul, hd, one_mul]
      exact latent_bound a p q i
    _ = _ := by simp; ring

theorem cycle_contracts (a : Hidden) (b : ℝ) :
    ContractingWith (11 / 16 : NNReal) (cycle a b) := by
  refine ⟨by norm_num, lipschitzWith_iff_dist_le_mul.mpr ?_⟩
  intro p q
  have h0 : 0 ≤ dist p q := dist_nonneg
  norm_num
  rw [Prod.dist_eq (x := cycle a b p)]
  apply max_le
  · apply (dist_pi_le_iff (by positivity)).mpr
    intro i
    rw [Real.dist_eq]
    exact (latent_bound a p q i).trans (by linarith)
  · have hy : |p.2 - q.2| ≤ dist p q := by
      rw [← Real.dist_eq, Prod.dist_eq]
      exact le_max_right _ _
    obtain ⟨h₁, h₂⟩ := abs_le.mp hy
    obtain ⟨h₃, h₄⟩ := abs_le.mp (readout_bound a p q)
    rw [Real.dist_eq]
    simp only [cycle]
    exact abs_le.mpr ⟨by linarith, by linarith⟩

end LeanStop
end

theorem limitWitness {α : Type*} [MetricSpace α] [CompleteSpace α] [Nonempty α]
    {K : NNReal} (f : α → α) (hf : ContractingWith K f) :
    ∃ w, Function.IsFixedPt f w ∧
      (∀ x, Function.IsFixedPt f x → x = w) ∧
      (∀ x, Filter.Tendsto (fun n : ℕ => f^[n] x) Filter.atTop (nhds w)) ∧
      (∀ x, dist x w ≤ dist x (f x) / (1 - (K : ℝ))) := by
  refine ⟨_root_.ContractingWith.fixedPoint f hf, ?_, ?_, ?_, ?_⟩
  · apply _root_.ContractingWith.fixedPoint_isFixedPt
  · intros; apply _root_.ContractingWith.fixedPoint_unique; assumption
  · intros; apply _root_.ContractingWith.tendsto_iterate_fixedPoint
  · intros; apply _root_.ContractingWith.dist_fixedPoint_le

#print axioms limitWitness

noncomputable section
namespace LeanStop

def equilibrium (a : Hidden) (b : ℝ) : State :=
  Classical.choose (limitWitness _ (cycle_contracts a b))

theorem converges (a : Hidden) (b : ℝ) (p : State) :
    Filter.Tendsto (fun n : ℕ => (cycle a b)^[n] p)
      Filter.atTop (nhds (equilibrium a b)) :=
  (Classical.choose_spec (limitWitness _ (cycle_contracts a b))).2.2.1 p

theorem score_error (a : Hidden) (b : ℝ) (p : State) :
    |(cycle a b p).2 - (equilibrium a b).2| ≤ 11 / 5 * dist p (cycle a b p) := by
  have h := cycle_contracts a b
  have spec := Classical.choose_spec (limitWitness _ h)
  have fix : cycle a b (equilibrium a b) = equilibrium a b := spec.1
  have hb : dist p (equilibrium a b) ≤ dist p (cycle a b p) /
      (1 - ((↑(11 / 16 : NNReal)) : ℝ)) := spec.2.2.2 p
  have step := h.dist_le_mul p (equilibrium a b)
  rw [fix] at step
  norm_num at hb step
  have sub : |(cycle a b p).2 - (equilibrium a b).2| ≤
      dist (cycle a b p) (equilibrium a b) := by
    rw [← Real.dist_eq, Prod.dist_eq]
    exact le_max_right _ _
  linarith

/-- Each candidate may be at its own stage. Strict separation preserves all ties. -/
theorem eliminate (a c : Hidden) (b d : ℝ) (p q : State)
    (h : 5 * (cycle a b p).2 + 11 * dist p (cycle a b p) <
         5 * (cycle c d q).2 - 11 * dist q (cycle c d q)) :
    (equilibrium a b).2 < (equilibrium c d).2 := by
  obtain ⟨h₁,h₂⟩ := abs_le.mp (score_error a b p)
  obtain ⟨h₃,h₄⟩ := abs_le.mp (score_error c d q)
  linarith

/-- Reconstruct the full hidden state from one scalar. -/
def reconstruct (a : Hidden) (y : ℝ) : Hidden := fun i => max (4 * a i + y) 0 / 3

theorem tick_reconstruct (a : Hidden) (y : ℝ) :
    tick a y (reconstruct a y) = reconstruct a y := by
  funext i
  simp only [tick, reconstruct]
  rcases le_total 0 (4 * a i + y) with h | h
  · rw [max_eq_left h, max_eq_left (by linarith)]
    ring
  · rw [max_eq_right h, max_eq_right (by linarith)]
    ring

/-- A checkable scalar equation suffices for the exact limiting score. -/
theorem direct_score (a : Hidden) (b y : ℝ)
    (h : 14 * y = 16 * b + ∑ i, direction i * max (4 * a i + y) 0) :
    (equilibrium a b).2 = y := by
  have he : 3 * readout (reconstruct a y) = ∑ i, direction i * max (4 * a i + y) 0 := by
    unfold readout
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    unfold reconstruct
    ring
  have fix : Function.IsFixedPt (cycle a b) (reconstruct a y, y) := by
    change cycle a b (reconstruct a y, y) = (reconstruct a y, y)
    simp only [cycle, latent, tick_reconstruct, Prod.mk.injEq, true_and]
    linarith
  have eq : (reconstruct a y, y) = equilibrium a b :=
    (Classical.choose_spec (limitWitness _ (cycle_contracts a b))).2.1 _ fix
  exact congrArg Prod.snd eq.symm

#print axioms cycle_contracts
#print axioms converges
#print axioms score_error
#print axioms eliminate
#print axioms direct_score

end LeanStop
end

noncomputable section
namespace LeanStop.Sample

/- Quantized inputs to the first MCP query, in original slot order. -/
def value0 : ℝ := (equilibrium ![(6396 : ℝ) / 4096, (5922 : ℝ) / 4096, (6190 : ℝ) / 4096, (5514 : ℝ) / 4096, (-3234 : ℝ) / 4096, (-2808 : ℝ) / 4096, (-5873 : ℝ) / 4096, (-4537 : ℝ) / 4096] ((7789 : ℝ) / 4096)).2
theorem score0 : value0 = (65757 : ℝ) / 13312 := by
  unfold value0
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value1 : ℝ := (equilibrium ![(4743 : ℝ) / 4096, (4575 : ℝ) / 4096, (4726 : ℝ) / 4096, (4180 : ℝ) / 4096, (-640 : ℝ) / 4096, (489 : ℝ) / 4096, (-4743 : ℝ) / 4096, (-2151 : ℝ) / 4096] ((5728 : ℝ) / 4096)).2
theorem score1 : value1 = (21719 : ℝ) / 6656 := by
  unfold value1
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value2 : ℝ := (equilibrium ![(4120 : ℝ) / 4096, (4132 : ℝ) / 4096, (4134 : ℝ) / 4096, (3677 : ℝ) / 4096, (880 : ℝ) / 4096, (2399 : ℝ) / 4096, (-4249 : ℝ) / 4096, (-949 : ℝ) / 4096] ((5006 : ℝ) / 4096)).2
theorem score2 : value2 = (33757 : ℝ) / 13312 := by
  unfold value2
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value3 : ℝ := (equilibrium ![(4241 : ℝ) / 4096, (4266 : ℝ) / 4096, (4251 : ℝ) / 4096, (3825 : ℝ) / 4096, (894 : ℝ) / 4096, (2398 : ℝ) / 4096, (-4356 : ℝ) / 4096, (-960 : ℝ) / 4096] ((5087 : ℝ) / 4096)).2
theorem score3 : value3 = (34599 : ℝ) / 13312 := by
  unfold value3
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value4 : ℝ := (equilibrium ![(4275 : ℝ) / 4096, (4282 : ℝ) / 4096, (4326 : ℝ) / 4096, (4013 : ℝ) / 4096, (654 : ℝ) / 4096, (2043 : ℝ) / 4096, (-4372 : ℝ) / 4096, (-1229 : ℝ) / 4096] ((5275 : ℝ) / 4096)).2
theorem score4 : value4 = (2283 : ℝ) / 832 := by
  unfold value4
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value5 : ℝ := (equilibrium ![(4570 : ℝ) / 4096, (4482 : ℝ) / 4096, (4716 : ℝ) / 4096, (3958 : ℝ) / 4096, (-178 : ℝ) / 4096, (1088 : ℝ) / 4096, (-4840 : ℝ) / 4096, (-1526 : ℝ) / 4096] ((5308 : ℝ) / 4096)).2
theorem score5 : value5 = (19787 : ℝ) / 6656 := by
  unfold value5
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value6 : ℝ := (equilibrium ![(4559 : ℝ) / 4096, (4544 : ℝ) / 4096, (4602 : ℝ) / 4096, (4234 : ℝ) / 4096, (648 : ℝ) / 4096, (2059 : ℝ) / 4096, (-4619 : ℝ) / 4096, (-1292 : ℝ) / 4096] ((5522 : ℝ) / 4096)).2
theorem score6 : value6 = (9653 : ℝ) / 3328 := by
  unfold value6
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value7 : ℝ := (equilibrium ![(4919 : ℝ) / 4096, (4882 : ℝ) / 4096, (4942 : ℝ) / 4096, (4554 : ℝ) / 4096, (557 : ℝ) / 4096, (1969 : ℝ) / 4096, (-4920 : ℝ) / 4096, (-1476 : ℝ) / 4096] ((5931 : ℝ) / 4096)).2
theorem score7 : value7 = (41971 : ℝ) / 13312 := by
  unfold value7
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value8 : ℝ := (equilibrium ![(4616 : ℝ) / 4096, (4635 : ℝ) / 4096, (4637 : ℝ) / 4096, (4234 : ℝ) / 4096, (1093 : ℝ) / 4096, (2641 : ℝ) / 4096, (-4619 : ℝ) / 4096, (-1017 : ℝ) / 4096] ((5519 : ℝ) / 4096)).2
theorem score8 : value8 = (37481 : ℝ) / 13312 := by
  unfold value8
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value9 : ℝ := (equilibrium ![(3644 : ℝ) / 4096, (3717 : ℝ) / 4096, (3711 : ℝ) / 4096, (3456 : ℝ) / 4096, (1487 : ℝ) / 4096, (3014 : ℝ) / 4096, (-3926 : ℝ) / 4096, (-407 : ℝ) / 4096] ((4475 : ℝ) / 4096)).2
theorem score9 : value9 = (14167 : ℝ) / 6656 := by
  unfold value9
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value10 : ℝ := (equilibrium ![(3110 : ℝ) / 4096, (3264 : ℝ) / 4096, (3180 : ℝ) / 4096, (2952 : ℝ) / 4096, (2201 : ℝ) / 4096, (3881 : ℝ) / 4096, (-3495 : ℝ) / 4096, (266 : ℝ) / 4096] ((3833 : ℝ) / 4096)).2
theorem score10 : value10 = (10745 : ℝ) / 6656 := by
  unfold value10
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value11 : ℝ := (equilibrium ![(3545 : ℝ) / 4096, (3665 : ℝ) / 4096, (3569 : ℝ) / 4096, (3347 : ℝ) / 4096, (2154 : ℝ) / 4096, (3829 : ℝ) / 4096, (-3785 : ℝ) / 4096, (45 : ℝ) / 4096] ((4323 : ℝ) / 4096)).2
theorem score11 : value11 = (12695 : ℝ) / 6656 := by
  unfold value11
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value12 : ℝ := (equilibrium ![(3962 : ℝ) / 4096, (3952 : ℝ) / 4096, (4048 : ℝ) / 4096, (3618 : ℝ) / 4096, (1011 : ℝ) / 4096, (2435 : ℝ) / 4096, (-4258 : ℝ) / 4096, (-700 : ℝ) / 4096] ((4679 : ℝ) / 4096)).2
theorem score12 : value12 = (15775 : ℝ) / 6656 := by
  unfold value12
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value13 : ℝ := (equilibrium ![(3267 : ℝ) / 4096, (3418 : ℝ) / 4096, (3299 : ℝ) / 4096, (3097 : ℝ) / 4096, (2475 : ℝ) / 4096, (4211 : ℝ) / 4096, (-3575 : ℝ) / 4096, (360 : ℝ) / 4096] ((4000 : ℝ) / 4096)).2
theorem score13 : value13 = (1695 : ℝ) / 1024 := by
  unfold value13
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value14 : ℝ := (equilibrium ![(3383 : ℝ) / 4096, (3498 : ℝ) / 4096, (3437 : ℝ) / 4096, (3217 : ℝ) / 4096, (1888 : ℝ) / 4096, (3478 : ℝ) / 4096, (-3748 : ℝ) / 4096, (-21 : ℝ) / 4096] ((4100 : ℝ) / 4096)).2
theorem score14 : value14 = (12295 : ℝ) / 6656 := by
  unfold value14
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value15 : ℝ := (equilibrium ![(3585 : ℝ) / 4096, (3656 : ℝ) / 4096, (3613 : ℝ) / 4096, (3422 : ℝ) / 4096, (1946 : ℝ) / 4096, (3522 : ℝ) / 4096, (-3869 : ℝ) / 4096, (-98 : ℝ) / 4096] ((4379 : ℝ) / 4096)).2
theorem score15 : value15 = (13211 : ℝ) / 6656 := by
  unfold value15
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value16 : ℝ := (equilibrium ![(3408 : ℝ) / 4096, (3481 : ℝ) / 4096, (3452 : ℝ) / 4096, (3328 : ℝ) / 4096, (1571 : ℝ) / 4096, (2982 : ℝ) / 4096, (-3725 : ℝ) / 4096, (-292 : ℝ) / 4096] ((4196 : ℝ) / 4096)).2
theorem score16 : value16 = (1637 : ℝ) / 832 := by
  unfold value16
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value17 : ℝ := (equilibrium ![(3305 : ℝ) / 4096, (3398 : ℝ) / 4096, (3362 : ℝ) / 4096, (3236 : ℝ) / 4096, (1648 : ℝ) / 4096, (3066 : ℝ) / 4096, (-3662 : ℝ) / 4096, (-184 : ℝ) / 4096] ((4101 : ℝ) / 4096)).2
theorem score17 : value17 = (25175 : ℝ) / 13312 := by
  unfold value17
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value18 : ℝ := (equilibrium ![(3495 : ℝ) / 4096, (3568 : ℝ) / 4096, (3531 : ℝ) / 4096, (3362 : ℝ) / 4096, (1803 : ℝ) / 4096, (3243 : ℝ) / 4096, (-3783 : ℝ) / 4096, (-121 : ℝ) / 4096] ((4297 : ℝ) / 4096)).2
theorem score18 : value18 = (26219 : ℝ) / 13312 := by
  unfold value18
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value19 : ℝ := (equilibrium ![(2857 : ℝ) / 4096, (2944 : ℝ) / 4096, (2944 : ℝ) / 4096, (2866 : ℝ) / 4096, (1661 : ℝ) / 4096, (2971 : ℝ) / 4096, (-3325 : ℝ) / 4096, (-13 : ℝ) / 4096] ((3621 : ℝ) / 4096)).2
theorem score19 : value19 = (413 : ℝ) / 256 := by
  unfold value19
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value20 : ℝ := (equilibrium ![(2810 : ℝ) / 4096, (2938 : ℝ) / 4096, (2847 : ℝ) / 4096, (2787 : ℝ) / 4096, (2307 : ℝ) / 4096, (3804 : ℝ) / 4096, (-3327 : ℝ) / 4096, (447 : ℝ) / 4096] ((3494 : ℝ) / 4096)).2
theorem score20 : value20 = (1175 : ℝ) / 832 := by
  unfold value20
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value21 : ℝ := (equilibrium ![(2292 : ℝ) / 4096, (2406 : ℝ) / 4096, (2382 : ℝ) / 4096, (2360 : ℝ) / 4096, (2155 : ℝ) / 4096, (3488 : ℝ) / 4096, (-2902 : ℝ) / 4096, (508 : ℝ) / 4096] ((2952 : ℝ) / 4096)).2
theorem score21 : value21 = (15097 : ℝ) / 13312 := by
  unfold value21
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value22 : ℝ := (equilibrium ![(2613 : ℝ) / 4096, (2692 : ℝ) / 4096, (2692 : ℝ) / 4096, (2651 : ℝ) / 4096, (1910 : ℝ) / 4096, (3195 : ℝ) / 4096, (-3186 : ℝ) / 4096, (255 : ℝ) / 4096] ((3329 : ℝ) / 4096)).2
theorem score22 : value22 = (4651 : ℝ) / 3328 := by
  unfold value22
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value23 : ℝ := (equilibrium ![(2371 : ℝ) / 4096, (2475 : ℝ) / 4096, (2471 : ℝ) / 4096, (2448 : ℝ) / 4096, (1946 : ℝ) / 4096, (3214 : ℝ) / 4096, (-2979 : ℝ) / 4096, (351 : ℝ) / 4096] ((3067 : ℝ) / 4096)).2
theorem score23 : value23 = (8261 : ℝ) / 6656 := by
  unfold value23
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value24 : ℝ := (equilibrium ![(2904 : ℝ) / 4096, (2985 : ℝ) / 4096, (2944 : ℝ) / 4096, (2858 : ℝ) / 4096, (2233 : ℝ) / 4096, (3638 : ℝ) / 4096, (-3377 : ℝ) / 4096, (382 : ℝ) / 4096] ((3605 : ℝ) / 4096)).2
theorem score24 : value24 = (9929 : ℝ) / 6656 := by
  unfold value24
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value25 : ℝ := (equilibrium ![(2398 : ℝ) / 4096, (2517 : ℝ) / 4096, (2480 : ℝ) / 4096, (2397 : ℝ) / 4096, (2483 : ℝ) / 4096, (3900 : ℝ) / 4096, (-2995 : ℝ) / 4096, (748 : ℝ) / 4096] ((3077 : ℝ) / 4096)).2
theorem score25 : value25 = (14969 : ℝ) / 13312 := by
  unfold value25
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value26 : ℝ := (equilibrium ![(2274 : ℝ) / 4096, (2377 : ℝ) / 4096, (2360 : ℝ) / 4096, (2353 : ℝ) / 4096, (2186 : ℝ) / 4096, (3498 : ℝ) / 4096, (-2894 : ℝ) / 4096, (526 : ℝ) / 4096] ((2916 : ℝ) / 4096)).2
theorem score26 : value26 = (7409 : ℝ) / 6656 := by
  unfold value26
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value27 : ℝ := (equilibrium ![(2656 : ℝ) / 4096, (2724 : ℝ) / 4096, (2730 : ℝ) / 4096, (2680 : ℝ) / 4096, (2013 : ℝ) / 4096, (3306 : ℝ) / 4096, (-3221 : ℝ) / 4096, (318 : ℝ) / 4096] ((3367 : ℝ) / 4096)).2
theorem score27 : value27 = (18621 : ℝ) / 13312 := by
  unfold value27
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value28 : ℝ := (equilibrium ![(2452 : ℝ) / 4096, (2508 : ℝ) / 4096, (2500 : ℝ) / 4096, (2521 : ℝ) / 4096, (2190 : ℝ) / 4096, (3499 : ℝ) / 4096, (-3064 : ℝ) / 4096, (439 : ℝ) / 4096] ((3059 : ℝ) / 4096)).2
theorem score28 : value28 = (16089 : ℝ) / 13312 := by
  unfold value28
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value29 : ℝ := (equilibrium ![(2205 : ℝ) / 4096, (2334 : ℝ) / 4096, (2281 : ℝ) / 4096, (2270 : ℝ) / 4096, (2513 : ℝ) / 4096, (3897 : ℝ) / 4096, (-2867 : ℝ) / 4096, (800 : ℝ) / 4096] ((2826 : ℝ) / 4096)).2
theorem score29 : value29 = (103 : ℝ) / 104 := by
  unfold value29
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

def value30 : ℝ := (equilibrium ![(2164 : ℝ) / 4096, (2297 : ℝ) / 4096, (2232 : ℝ) / 4096, (2212 : ℝ) / 4096, (2734 : ℝ) / 4096, (4174 : ℝ) / 4096, (-2839 : ℝ) / 4096, (971 : ℝ) / 4096] ((2766 : ℝ) / 4096)).2
theorem score30 : value30 = (465 : ℝ) / 512 := by
  unfold value30
  apply direct_score
  norm_num [Fin.sum_univ_succ, direction, max_def]

theorem uniqueBest :
    value1 < value0 ∧
    value2 < value0 ∧
    value3 < value0 ∧
    value4 < value0 ∧
    value5 < value0 ∧
    value6 < value0 ∧
    value7 < value0 ∧
    value8 < value0 ∧
    value9 < value0 ∧
    value10 < value0 ∧
    value11 < value0 ∧
    value12 < value0 ∧
    value13 < value0 ∧
    value14 < value0 ∧
    value15 < value0 ∧
    value16 < value0 ∧
    value17 < value0 ∧
    value18 < value0 ∧
    value19 < value0 ∧
    value20 < value0 ∧
    value21 < value0 ∧
    value22 < value0 ∧
    value23 < value0 ∧
    value24 < value0 ∧
    value25 < value0 ∧
    value26 < value0 ∧
    value27 < value0 ∧
    value28 < value0 ∧
    value29 < value0 ∧
    value30 < value0 := by
  norm_num [score0, score1, score2, score3, score4, score5, score6, score7, score8, score9, score10, score11, score12, score13, score14, score15, score16, score17, score18, score19, score20, score21, score22, score23, score24, score25, score26, score27, score28, score29, score30]

#print axioms uniqueBest

end LeanStop.Sample
end
