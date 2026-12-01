namespace LBF20Boundary

/-!
LBF-20N: Exact Boundary-Factor Inference and Witness Reconstruction.

Completely axiom-free Lean 4.19.0 formalization (pure core Lean, zero Mathlib,
zero `propext`/`Quot.sound`/`Classical.choice`) of:
1. Restriction correctness (`restriction_correct`)
2. Finite-partition disjoint-component assembly (`component_partition_glue`)
3. Exact factor feasibility iff existential local witness (`factor_feasibility_iff`)
4. Global satisfiability iff selector relation nonemptiness (`selector_sat_iff`)
5. Cutset unary support exactness (`cutset_support_exact`)
6. Component unary support exactness as union over full joint boundary projections
   (`component_support_union_exact`)
7. Witness reconstruction soundness (`witness_reconstruction_sound`)
8. Local cache-key congruence under evidence (`cache_key_congruence`)
9. Sound cap-failure abstention semantics (`cap_sound_abstention`)
10. Explicit counterexample: cross-component incompatible selector assignments
    (`cross_component_counterexample`)
11. Explicit counterexample: non-rectangular joint boundary projection vs.
    Cartesian unary marginals (`non_rectangular_boundary_counterexample`)
12. Native kernel-checked finite SAT witness replay (`replay_sat_witness_valid`)
    and finite contradictory query replay (`replay_unsat_contradiction`).
-/

abbrev Assignment := Nat → Nat
abbrev Scope := Nat → Bool
abbrev Pred := Assignment → Prop

def Agree (S : Scope) (x y : Assignment) : Prop :=
  ∀ i, S i = true → x i = y i

def Local (S : Scope) (P : Pred) : Prop :=
  ∀ x y, Agree S x y → P x → P y

def UnarySupport (v : Nat) (a : Nat) (P : Pred) : Prop :=
  ∃ x, P x ∧ x v = a

def Glue (S : Scope) (x y : Assignment) : Assignment :=
  fun i => match S i with
    | true => x i
    | false => y i

theorem agree_refl (S : Scope) (x : Assignment) : Agree S x x :=
  fun _ _ => rfl

theorem agree_symm {S : Scope} {x y : Assignment} (h : Agree S x y) :
    Agree S y x :=
  fun i hi => (h i hi).symm

theorem agree_trans {S : Scope} {x y z : Assignment}
    (h1 : Agree S x y) (h2 : Agree S y z) : Agree S x z :=
  fun i hi => (h1 i hi).trans (h2 i hi)

theorem agree_sub {A B : Scope} {x y : Assignment}
    (hsub : ∀ i, A i = true → B i = true) (h : Agree B x y) : Agree A x y :=
  fun i hi => h i (hsub i hi)

theorem glue_left (S : Scope) (x y : Assignment) : Agree S x (Glue S x y) := by
  intro i hi
  exact (congrArg (fun b : Bool => match b with | true => x i | false => y i) hi).symm

theorem glue_right_disjoint {S T : Scope} {x y : Assignment}
    (hd : ∀ i, S i = true → T i = true → False) : Agree T y (Glue S x y) := by
  intro i hi
  cases hs : S i with
  | false =>
    exact (congrArg (fun b : Bool => match b with | true => x i | false => y i) hs).symm
  | true =>
    exact False.elim (hd i hs hi)

/-- Constructive finite choice over `Fin m` without `Classical.choice`. -/
theorem fin_choice : ∀ {m : Nat} {α : Type} {P : Fin m → α → Prop},
    (∀ j : Fin m, ∃ a, P j a) → ∃ f : Fin m → α, ∀ j : Fin m, P j (f j)
  | 0, _, _, _ => ⟨fun j => Fin.elim0 j, fun j => Fin.elim0 j⟩
  | m + 1, _, P, h => by
    obtain ⟨a0, ha0⟩ := h ⟨0, Nat.zero_lt_succ m⟩
    obtain ⟨f, hf⟩ := fin_choice (m := m) (P := fun j a => P j.succ a) (fun j => h j.succ)
    refine ⟨fun j => match j with
      | ⟨0, _⟩ => a0
      | ⟨k + 1, hk⟩ => f ⟨k, Nat.lt_of_succ_lt_succ hk⟩, fun j => ?_⟩
    cases j with
    | mk v hv =>
      cases v with
      | zero => exact ha0
      | succ k => exact hf ⟨k, Nat.lt_of_succ_lt_succ hv⟩

/-! ### Finite-partition boundary-factor system -/

structure BoundarySystem (m : Nat) where
  cut : Scope
  comp : Fin m → Scope
  boundary : Fin m → Scope
  cutSpec : Pred
  compInternal : Fin m → Pred
  incident : Fin m → Assignment → Pred
  evCut : Pred
  evComp : Fin m → Pred
  boundary_sub_cut : ∀ j i, boundary j i = true → cut i = true
  cut_comp_disjoint : ∀ j i, cut i = true → comp j i = true → False
  comp_pairwise_disjoint : ∀ j₁ j₂ i, j₁ ≠ j₂ → comp j₁ i = true → comp j₂ i = true → False
  cutSpec_local : Local cut cutSpec
  evCut_local : Local cut evCut
  compInternal_local : ∀ j, Local (comp j) (compInternal j)
  evComp_local : ∀ j, Local (comp j) (evComp j)
  incident_local_comp : ∀ j c, Local (comp j) (incident j c)
  incident_depends_boundary : ∀ j c₁ c₂ w,
    Agree (boundary j) c₁ c₂ → (incident j c₁ w ↔ incident j c₂ w)

/-- Restricted local solution relation `T_j(b, E_j)`. -/
def LocalSol {m : Nat} (S : BoundarySystem m) (j : Fin m) (b : Assignment) : Pred :=
  fun w => S.compInternal j w ∧ S.incident j b w ∧ S.evComp j w

/-- Exact local factor feasibility indicator `F_j(b, E_j)`. -/
def FactorFeasible {m : Nat} (S : BoundarySystem m) (j : Fin m) (b : Assignment) : Prop :=
  ∃ w, LocalSol S j b w

/-- Selector relation `Q_E(c)`. -/
def SelectorRel {m : Nat} (S : BoundarySystem m) (c : Assignment) : Prop :=
  S.cutSpec c ∧ S.evCut c ∧ ∀ j, FactorFeasible S j c

/-- Global solution predicate under evidence `E`. -/
def GlobalSol {m : Nat} (S : BoundarySystem m) (x : Assignment) : Prop :=
  S.cutSpec x ∧ S.evCut x ∧ ∀ j, LocalSol S j x x

/-- Full joint boundary projection `π_{B_j}(Q_E)`. -/
def BoundaryProj {m : Nat} (S : BoundarySystem m) (j : Fin m) (b : Assignment) : Prop :=
  ∃ c, SelectorRel S c ∧ Agree (S.boundary j) b c

/-- 1. Restriction correctness: `T_j(b, E_j)` depends only on `b|_{B_j}` and `w|_{H_j}`. -/
theorem restriction_correct {m : Nat} (S : BoundarySystem m) (j : Fin m)
    {b₁ b₂ w₁ w₂ : Assignment}
    (hb : Agree (S.boundary j) b₁ b₂) (hw : Agree (S.comp j) w₁ w₂) :
    LocalSol S j b₁ w₁ ↔ LocalSol S j b₂ w₂ := by
  constructor
  · intro ⟨hInt, hInc, hEv⟩
    refine ⟨S.compInternal_local j w₁ w₂ hw hInt, ?_, S.evComp_local j w₁ w₂ hw hEv⟩
    exact (S.incident_depends_boundary j b₁ b₂ w₂ hb).mp
      (S.incident_local_comp j b₁ w₁ w₂ hw hInc)
  · intro ⟨hInt, hInc, hEv⟩
    refine ⟨S.compInternal_local j w₂ w₁ (agree_symm hw) hInt, ?_,
      S.evComp_local j w₂ w₁ (agree_symm hw) hEv⟩
    exact (S.incident_depends_boundary j b₁ b₂ w₁ hb).mpr
      (S.incident_local_comp j b₂ w₂ w₁ (agree_symm hw) hInc)

/-- Gluing a selector assignment `c` with `m` component assignments `ws` over `Fin m`. -/
def GlueAll : ∀ {m : Nat}, (Fin m → Scope) → Assignment → (Fin m → Assignment) → Assignment
  | 0, _, c, _ => c
  | _ + 1, comps, c, ws =>
    Glue (comps ⟨0, Nat.zero_lt_succ _⟩) (ws ⟨0, Nat.zero_lt_succ _⟩)
      (GlueAll (fun j => comps j.succ) c (fun j => ws j.succ))

theorem glueAll_outside : ∀ {m : Nat} (T : Scope) (comps : Fin m → Scope)
    (c : Assignment) (ws : Fin m → Assignment),
    (∀ j i, comps j i = true → T i = true → False) →
    Agree T c (GlueAll comps c ws)
  | 0, _, _, _, _, _ => agree_refl _ _
  | _ + 1, T, comps, c, ws, hd =>
    agree_trans
      (glueAll_outside T (fun j => comps j.succ) c (fun j => ws j.succ)
        (fun j i hc ht => hd j.succ i hc ht))
      (glue_right_disjoint (fun i hc ht => hd ⟨0, Nat.zero_lt_succ _⟩ i hc ht))

theorem glueAll_comp : ∀ {m : Nat} (comps : Fin m → Scope)
    (c : Assignment) (ws : Fin m → Assignment)
    (_hdisj : ∀ j₁ j₂ i, j₁ ≠ j₂ → comps j₁ i = true → comps j₂ i = true → False)
    (j : Fin m),
    Agree (comps j) (ws j) (GlueAll comps c ws)
  | 0, _, _, _, _, j => Fin.elim0 j
  | _ + 1, comps, c, ws, hdisj, j => by
    cases j with
    | mk v hv =>
      cases v with
      | zero =>
        exact glue_left (comps ⟨0, Nat.zero_lt_succ _⟩) (ws ⟨0, Nat.zero_lt_succ _⟩) _
      | succ k =>
        let kFin : Fin _ := ⟨k, Nat.lt_of_succ_lt_succ hv⟩
        have ih := glueAll_comp (fun r => comps r.succ) c (fun r => ws r.succ)
          (fun r₁ r₂ i hne => hdisj r₁.succ r₂.succ i (fun heq => hne (Fin.succ_inj.mp heq))) kFin
        refine agree_trans ih ?_
        refine glue_right_disjoint (fun i h0 hk => ?_)
        exact hdisj ⟨0, Nat.zero_lt_succ _⟩ kFin.succ i (fun heq => Nat.noConfusion (congrArg Fin.val heq)) h0 hk

/-- 2. Finite-partition disjoint-component assembly (`component_partition_glue`). -/
theorem component_partition_glue {m : Nat} (S : BoundarySystem m)
    (c : Assignment) (ws : Fin m → Assignment)
    (hcut : S.cutSpec c) (hev : S.evCut c)
    (hloc : ∀ j, LocalSol S j c (ws j)) :
    let z := GlueAll S.comp c ws
    GlobalSol S z ∧ Agree S.cut c z ∧ ∀ j, Agree (S.comp j) (ws j) z := by
  intro z
  have hcz : Agree S.cut c z :=
    glueAll_outside S.cut S.comp c ws (fun j i hcomp hcuti => S.cut_comp_disjoint j i hcuti hcomp)
  have hwz : ∀ j, Agree (S.comp j) (ws j) z :=
    fun j => glueAll_comp S.comp c ws S.comp_pairwise_disjoint j
  refine ⟨⟨S.cutSpec_local c z hcz hcut, S.evCut_local c z hcz hev, fun j => ?_⟩, hcz, hwz⟩
  have hbj : Agree (S.boundary j) c z := agree_sub (S.boundary_sub_cut j) hcz
  exact (restriction_correct S j hbj (hwz j)).mp (hloc j)

/-- 3. Exact factor feasibility iff existential local witnesses. -/
theorem factor_feasibility_iff {m : Nat} (S : BoundarySystem m) (j : Fin m) (b : Assignment) :
    FactorFeasible S j b ↔ ∃ w, S.compInternal j w ∧ S.incident j b w ∧ S.evComp j w :=
  Iff.rfl

/-- 4. Global satisfiability iff selector relation `Q_E` is nonempty. -/
theorem selector_sat_iff {m : Nat} (S : BoundarySystem m) :
    (∃ x, GlobalSol S x) ↔ (∃ c, SelectorRel S c) := by
  constructor
  · intro ⟨x, hcut, hev, hloc⟩
    exact ⟨x, hcut, hev, fun j => ⟨x, hloc j⟩⟩
  · intro ⟨c, hcut, hev, hfeas⟩
    obtain ⟨ws, hws⟩ := fin_choice hfeas
    obtain ⟨hglob, _, _⟩ := component_partition_glue S c ws hcut hev hws
    exact ⟨GlueAll S.comp c ws, hglob⟩

/-- 5. Cutset supports are unary projections of `Q_E`. -/
theorem cutset_support_exact {m : Nat} (S : BoundarySystem m)
    {v : Nat} (hv : S.cut v = true) (a : Nat) :
    UnarySupport v a (GlobalSol S) ↔ UnarySupport v a (SelectorRel S) := by
  constructor
  · intro ⟨x, ⟨hcut, hev, hloc⟩, hxv⟩
    exact ⟨x, ⟨hcut, hev, fun j => ⟨x, hloc j⟩⟩, hxv⟩
  · intro ⟨c, ⟨hcut, hev, hfeas⟩, hcv⟩
    obtain ⟨ws, hws⟩ := fin_choice hfeas
    obtain ⟨hglob, hcz, _⟩ := component_partition_glue S c ws hcut hev hws
    exact ⟨GlueAll S.comp c ws, hglob, (hcz v hv).symm.trans hcv⟩

/-- Override one component assignment in a finite family constructively (axiom-free). -/
def Override {m : Nat} (ws0 : Fin m → Assignment) (j : Fin m) (wj : Assignment) : Fin m → Assignment :=
  fun k => match Nat.beq k.val j.val with
    | true => wj
    | false => ws0 k

theorem nat_beq_self : ∀ n : Nat, Nat.beq n n = true
  | 0 => rfl
  | n + 1 => nat_beq_self n

theorem eq_of_nat_beq : ∀ {a b : Nat}, Nat.beq a b = true → a = b
  | 0, 0, _ => rfl
  | 0, _ + 1, h => Bool.noConfusion h
  | _ + 1, 0, h => Bool.noConfusion h
  | _ + 1, _ + 1, h => congrArg Nat.succ (eq_of_nat_beq h)

theorem override_self {m : Nat} (ws0 : Fin m → Assignment) (j : Fin m) (wj : Assignment) :
    Override ws0 j wj j = wj := by
  change (match Nat.beq j.val j.val with | true => wj | false => ws0 j) = wj
  rw [nat_beq_self j.val]

/-- 6. Component support equals union of local supports over full joint boundary projections. -/
theorem component_support_union_exact {m : Nat} (S : BoundarySystem m)
    (j : Fin m) {v : Nat} (hv : S.comp j v = true) (a : Nat) :
    UnarySupport v a (GlobalSol S) ↔
    ∃ b, BoundaryProj S j b ∧ UnarySupport v a (LocalSol S j b) := by
  constructor
  · intro ⟨x, ⟨hcut, hev, hloc⟩, hxv⟩
    refine ⟨x, ⟨x, ⟨hcut, hev, fun k => ⟨x, hloc k⟩⟩, agree_refl (S.boundary j) x⟩, x, hloc j, hxv⟩
  · intro ⟨b, ⟨c, ⟨hcut, hev, hfeas⟩, hbc⟩, wj, hwj, hwjv⟩
    obtain ⟨ws0, hws0⟩ := fin_choice hfeas
    have hwj_c : LocalSol S j c wj :=
      (restriction_correct S j hbc (agree_refl (S.comp j) wj)).mp hwj
    let ws := Override ws0 j wj
    have hws : ∀ k, LocalSol S k c (ws k) := by
      intro k
      change LocalSol S k c (match Nat.beq k.val j.val with | true => wj | false => ws0 k)
      cases hbeq : Nat.beq k.val j.val with
      | false => exact hws0 k
      | true =>
        have hkj : k = j := Fin.eq_of_val_eq (eq_of_nat_beq hbeq)
        cases hkj
        exact hwj_c
    obtain ⟨hglob, _, hwz⟩ := component_partition_glue S c ws hcut hev hws
    have h1 := (hwz j v hv).symm
    have h2 : ws j v = wj v := congrArg (fun f => f v) (override_self ws0 j wj)
    exact ⟨GlueAll S.comp c ws, hglob, h1.trans (h2.trans hwjv)⟩

/-- 7. Witness reconstruction soundness: choosing `c` from `Q_E` and local witnesses `ws`
    for each `b = c|_{B_j}` yields a globally valid witness. -/
theorem witness_reconstruction_sound {m : Nat} (S : BoundarySystem m)
    (c : Assignment) (ws : Fin m → Assignment)
    (hc : SelectorRel S c)
    (hws : ∀ j, LocalSol S j c (ws j)) :
    GlobalSol S (GlueAll S.comp c ws) :=
  (component_partition_glue S c ws hc.1 hc.2.1 hws).1

/-- 8. Local cache-key congruence under evidence: if two boundary assignments induce
    equivalent incident restrictions on `H_j`, then `LocalSol` and `FactorFeasible` coincide
    (while both boundary labels remain distinct in `Q_E`). -/
theorem cache_key_congruence {m : Nat} (S : BoundarySystem m) (j : Fin m)
    {b₁ b₂ : Assignment}
    (hkey : ∀ w, S.incident j b₁ w ↔ S.incident j b₂ w) :
    (∀ w, LocalSol S j b₁ w ↔ LocalSol S j b₂ w) ∧
    (FactorFeasible S j b₁ ↔ FactorFeasible S j b₂) := by
  have hsol : ∀ w, LocalSol S j b₁ w ↔ LocalSol S j b₂ w := by
    intro w
    constructor
    · intro ⟨h1, h2, h3⟩; exact ⟨h1, (hkey w).mp h2, h3⟩
    · intro ⟨h1, h2, h3⟩; exact ⟨h1, (hkey w).mpr h2, h3⟩
  refine ⟨hsol, ?_⟩
  constructor
  · intro ⟨w, hw⟩; exact ⟨w, (hsol w).mp hw⟩
  · intro ⟨w, hw⟩; exact ⟨w, (hsol w).mpr hw⟩

/-! ### 9. Sound failure / cap abstention semantics (Cap ≠ UNSAT) -/

inductive Outcome (α : Type) where
  | exact (val : α)
  | cap (reason : String)

def OutcomeSound {m : Nat} (S : BoundarySystem m) (o : Outcome Bool) : Prop :=
  match o with
  | Outcome.exact b => b = true ↔ ∃ x, GlobalSol S x
  | Outcome.cap _ => True

theorem cap_sound_abstention {m : Nat} (S : BoundarySystem m) (reason : String) :
    OutcomeSound S (Outcome.cap reason) ∧
    ((∃ x, GlobalSol S x) → OutcomeSound S (Outcome.cap reason)) ∧
    ((¬ ∃ x, GlobalSol S x) → OutcomeSound S (Outcome.cap reason)) :=
  ⟨trivial, fun _ => trivial, fun _ => trivial⟩

/-! ### 10. Explicit counterexample: cross-component incompatible selector assignments -/

def isZero : Nat → Bool
  | 0 => true
  | _ + 1 => false

def isOne : Nat → Bool
  | 1 => true
  | _ => false

def isTwo : Nat → Bool
  | 2 => true
  | _ => false

def crossCexSystem : BoundarySystem 2 where
  cut := isZero
  comp := fun j => match j.val with | 0 => isOne | _ => isTwo
  boundary := fun _ => isZero
  cutSpec := fun x => x 0 = 0 ∨ x 0 = 1
  compInternal := fun j x => match j.val with
    | 0 => x 1 = 0 ∨ x 1 = 1
    | _ => x 2 = 0 ∨ x 2 = 1
  incident := fun j c w => match j.val with
    | 0 => c 0 = w 1
    | _ => c 0 ≠ w 2
  evCut := fun _ => True
  evComp := fun j x => match j.val with
    | 0 => x 1 = 0
    | _ => x 2 = 0
  boundary_sub_cut := fun _ _ h => h
  cut_comp_disjoint := by
    intro j i hc hj
    cases i with
    | zero =>
      cases j with
      | mk v hv =>
        cases v with
        | zero => exact Bool.noConfusion hj
        | succ _ => exact Bool.noConfusion hj
    | succ _ => exact Bool.noConfusion hc
  comp_pairwise_disjoint := by
    intro j₁ j₂ i hne h1 h2
    cases j₁ with
    | mk v₁ hv₁ =>
      cases j₂ with
      | mk v₂ hv₂ =>
        cases v₁ with
        | zero =>
          cases v₂ with
          | zero => exact hne rfl
          | succ _ =>
            cases i with
            | zero => exact Bool.noConfusion h1
            | succ k =>
              cases k with
              | zero => exact Bool.noConfusion h2
              | succ _ => exact Bool.noConfusion h1
        | succ k₁ =>
          cases k₁ with
          | zero =>
            cases v₂ with
            | zero =>
              cases i with
              | zero => exact Bool.noConfusion h2
              | succ k =>
                cases k with
                | zero => exact Bool.noConfusion h1
                | succ _ => exact Bool.noConfusion h2
            | succ k₂ =>
              cases k₂ with
              | zero => exact hne rfl
              | succ k₂' => exact False.elim (Nat.not_lt_zero k₂' (Nat.lt_of_succ_lt_succ (Nat.lt_of_succ_lt_succ hv₂)))
          | succ k₁' => exact False.elim (Nat.not_lt_zero k₁' (Nat.lt_of_succ_lt_succ (Nat.lt_of_succ_lt_succ hv₁)))
  cutSpec_local := by
    intro x y h hx
    rw [← h 0 rfl]; exact hx
  evCut_local := fun _ _ _ _ => trivial
  compInternal_local := by
    intro j x y h hx
    cases j with
    | mk v hv =>
      cases v with
      | zero => rw [← h 1 rfl]; exact hx
      | succ _ => rw [← h 2 rfl]; exact hx
  evComp_local := by
    intro j x y h hx
    cases j with
    | mk v hv =>
      cases v with
      | zero => rw [← h 1 rfl]; exact hx
      | succ _ => rw [← h 2 rfl]; exact hx
  incident_local_comp := by
    intro j c x y h hx
    cases j with
    | mk v hv =>
      cases v with
      | zero => rw [← h 1 rfl]; exact hx
      | succ _ => rw [← h 2 rfl]; exact hx
  incident_depends_boundary := by
    intro j c₁ c₂ w h
    have h0 := h 0 rfl
    cases j with
    | mk v hv =>
      cases v with
      | zero =>
        constructor
        · intro heq; exact h0.symm.trans heq
        · intro heq; exact h0.trans heq
      | succ _ =>
        constructor
        · intro hne heq; exact hne (h0.trans heq)
        · intro hne heq; exact hne (h0.symm.trans heq)

theorem cross_component_counterexample :
    (∀ j : Fin 2, ∃ c, crossCexSystem.cutSpec c ∧ FactorFeasible crossCexSystem j c) ∧
    (¬ ∃ c, SelectorRel crossCexSystem c) ∧
    (¬ ∃ x, GlobalSol crossCexSystem x) := by
  refine ⟨?_, ?_, ?_⟩
  · intro j
    cases j with
    | mk v hv =>
      cases v with
      | zero =>
        exact ⟨fun _ => 0, Or.inl rfl, ⟨fun _ => 0, Or.inl rfl, rfl, rfl⟩⟩
      | succ _ =>
        exact ⟨fun _ => 1, Or.inr rfl, ⟨fun _ => 0, Or.inl rfl, fun h => Nat.noConfusion h, rfl⟩⟩
  · intro ⟨c, _, _, hfeas⟩
    obtain ⟨w0, _, hinc0, hev0⟩ := hfeas ⟨0, Nat.zero_lt_succ 1⟩
    obtain ⟨w1, _, hinc1, hev1⟩ := hfeas ⟨1, Nat.lt_succ_self 1⟩
    exact hinc1 ((hinc0.trans hev0).trans hev1.symm)
  · intro hglob
    obtain ⟨c, _, _, hfeas⟩ := (selector_sat_iff crossCexSystem).mp hglob
    obtain ⟨w0, _, hinc0, hev0⟩ := hfeas ⟨0, Nat.zero_lt_succ 1⟩
    obtain ⟨w1, _, hinc1, hev1⟩ := hfeas ⟨1, Nat.lt_succ_self 1⟩
    exact hinc1 ((hinc0.trans hev0).trans hev1.symm)

/-! ### 11. Explicit counterexample: non-rectangular joint boundary projection -/

def nonRectQ (c0 c1 : Nat) : Prop := (c0 = 0 ∨ c0 = 1) ∧ c0 = c1

def nonRectComp (c0 c1 v : Nat) : Prop :=
  (c0 = 0 ∧ c1 = 1 ∧ v = 1) ∨ (¬ (c0 = 0 ∧ c1 = 1) ∧ v = 0)

theorem non_rectangular_boundary_counterexample :
    (∃ c1, nonRectQ 0 c1) ∧
    (∃ c0, nonRectQ c0 1) ∧
    (nonRectComp 0 1 1) ∧
    (∀ c0 c1, nonRectQ c0 c1 → ¬ nonRectComp c0 c1 1) := by
  refine ⟨⟨0, Or.inl rfl, rfl⟩, ⟨1, Or.inr rfl, rfl⟩, Or.inl ⟨rfl, rfl, rfl⟩, ?_⟩
  intro c0 c1 ⟨_, heq⟩ hcomp
  cases hcomp with
  | inl h =>
    have h01 : (0 : Nat) = 1 := h.1.symm.trans (heq.trans h.2.1)
    exact Nat.noConfusion h01
  | inr h =>
    exact Nat.noConfusion h.2

/-! ### 12. Native Lean kernel-checked finite SAT witness & UNSAT contradiction replay -/

structure FiniteCSP where
  n : Nat
  dom : List Nat
  edges : List (Nat × Nat × List Nat)

def listGet : List Nat → Nat → Nat → Nat
  | [], _, d => d
  | x :: _, 0, _ => x
  | _ :: xs, k + 1, d => listGet xs k d

def natMod2 : Nat → Nat
  | 0 => 0
  | 1 => 1
  | n + 2 => natMod2 n

def natDiv2 : Nat → Nat
  | 0 => 0
  | 1 => 0
  | n + 2 => natDiv2 n + 1

def maskHas : Nat → Nat → Bool
  | m, 0 => Nat.beq (natMod2 m) 1
  | m, k + 1 => maskHas (natDiv2 m) k

def checkWitness (csp : FiniteCSP) (ev : List (Nat × Nat)) (w : List Nat) : Bool :=
  Nat.beq w.length csp.n &&
  ((List.range csp.n).all fun i =>
    let a := listGet w i 99
    let d := listGet csp.dom i 0
    Nat.blt a 4 && maskHas d a) &&
  (csp.edges.all fun (u, v, rows) =>
    let au := listGet w u 99
    let av := listGet w v 99
    maskHas (listGet rows au 0) av) &&
  (ev.all fun (i, m) => maskHas m (listGet w i 99))

def replayCSP : FiniteCSP :=
  { n := 3
    dom := [3, 3, 3]
    edges := [(0, 1, [1, 2, 0, 0]), (0, 2, [2, 1, 0, 0])] }

def enumAll3 : List (List Nat) :=
  (List.range 4).flatMap fun a =>
    (List.range 4).flatMap fun b =>
      (List.range 4).map fun c => [a, b, c]

theorem replay_sat_witness_valid :
    checkWitness replayCSP [(1, 1)] [0, 0, 1] = true :=
  rfl

theorem replay_unsat_contradiction :
    enumAll3.all (fun w => !checkWitness replayCSP [(1, 1), (2, 1)] w) = true :=
  rfl

end LBF20Boundary

#print axioms LBF20Boundary.restriction_correct
#print axioms LBF20Boundary.component_partition_glue
#print axioms LBF20Boundary.factor_feasibility_iff
#print axioms LBF20Boundary.selector_sat_iff
#print axioms LBF20Boundary.cutset_support_exact
#print axioms LBF20Boundary.component_support_union_exact
#print axioms LBF20Boundary.witness_reconstruction_sound
#print axioms LBF20Boundary.cache_key_congruence
#print axioms LBF20Boundary.cap_sound_abstention
#print axioms LBF20Boundary.cross_component_counterexample
#print axioms LBF20Boundary.non_rectangular_boundary_counterexample
#print axioms LBF20Boundary.replay_sat_witness_valid
#print axioms LBF20Boundary.replay_unsat_contradiction
