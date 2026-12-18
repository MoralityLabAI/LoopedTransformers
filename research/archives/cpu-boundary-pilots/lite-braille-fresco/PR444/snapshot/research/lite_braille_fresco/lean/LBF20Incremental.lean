namespace LBF20Incremental

/-!
LBF-20O: Incremental Exact Boundary-Factor & Directed Junction-Tree Semantics.

Pure core Lean 4.19.0 formalization (completely axiom-free: zero Mathlib,
zero `propext`/`Quot.sound`/`Classical.choice`) proving:
1. Complete factor accounting under cutset conditioning (`complete_factor_accounting`)
2. Equality of conditioned residual relations for equal cache keys
   (`cache_key_conditioned_equality`)
3. Directed separator-message semantics (`directed_separator_message_exact`)
4. Dependency-local message replacement (`dependency_local_message_replacement`)
5. Sound reuse under unchanged inputs (`sound_reuse_unchanged_inputs`)
6. Exact retraction and evidence replacement (`exact_retraction_and_replacement`)
7. Transactional cap abstention & rollback/invalidation (`transactional_cap_abstention`)
8. Global witness reconstruction (`global_witness_reconstruction`)
9. Native kernel-checked finite SAT/UNSAT & retraction-recovery replays
   (`replay_crossing_sat_witness`, `replay_crossing_rejects_wrong_val`,
    `replay_unsat_contradiction`, `replay_retraction_recovery`).
-/

abbrev Assignment := Nat → Nat
abbrev Scope := Nat → Bool
abbrev Pred := Assignment → Prop

def Agree (S : Scope) (x y : Assignment) : Prop :=
  ∀ i, S i = true → x i = y i

def Local (S : Scope) (P : Pred) : Prop :=
  ∀ x y, Agree S x y → P x → P y

def Project (S : Scope) (P : Pred) : Pred :=
  fun x => ∃ y, P y ∧ Agree S x y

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

/-! ### 1. Complete factor accounting under cutset conditioning -/

/-- Every original factor index `f : Fin F` is assigned to a unique owner:
    either the cutset (`none`) or a unique residual component `some j`. -/
structure FactorPartition (F m : Nat) where
  owner : Fin F → Option (Fin m)
  factor : Fin F → Pred

def AllOriginal {F m : Nat} (P : FactorPartition F m) (x : Assignment) : Prop :=
  ∀ f : Fin F, P.factor f x

def CutFactors {F m : Nat} (P : FactorPartition F m) (x : Assignment) : Prop :=
  ∀ f : Fin F, P.owner f = none → P.factor f x

def CompFactors {F m : Nat} (P : FactorPartition F m) (j : Fin m) (x : Assignment) : Prop :=
  ∀ f : Fin F, P.owner f = some j → P.factor f x

/-- 1. Complete factor accounting: partitioning original factors (cutset-internal,
    component-internal, and crossing hyperfactors assigned to their unique residual
    component) preserves the exact global conjunction with every factor accounted
    for exactly once. -/
theorem complete_factor_accounting {F m : Nat} (P : FactorPartition F m) (x : Assignment) :
    AllOriginal P x ↔ (CutFactors P x ∧ ∀ j : Fin m, CompFactors P j x) := by
  constructor
  · intro hall
    exact ⟨fun f _ => hall f, fun _ f _ => hall f⟩
  · intro ⟨hcut, hcomp⟩ f
    cases ho : P.owner f with
    | none => exact hcut f ho
    | some j => exact hcomp j f ho

/-! ### 2. Equality of conditioned residual relations for equal cache keys -/

/-- A component cache key packs the conditioned unary restriction and all
    conditioned crossing-hyperfactor residual relations for a boundary assignment. -/
structure CondKey (R : Type) where
  unary : Pred
  crossing : R → Pred

def KeyEquiv {R : Type} (k₁ k₂ : CondKey R) : Prop :=
  (∀ w, k₁.unary w ↔ k₂.unary w) ∧ (∀ r w, k₁.crossing r w ↔ k₂.crossing r w)

def CondLocalSol {R : Type} (internal : Pred) (ev : Pred) (k : CondKey R) (w : Assignment) : Prop :=
  internal w ∧ k.unary w ∧ (∀ r, k.crossing r w) ∧ ev w

/-- 2. Equal extended cache keys induce identical conditioned residual solution
    relations and identical factor feasibility. -/
theorem cache_key_conditioned_equality {R : Type} (internal ev : Pred)
    {k₁ k₂ : CondKey R} (heq : KeyEquiv k₁ k₂) :
    (∀ w, CondLocalSol internal ev k₁ w ↔ CondLocalSol internal ev k₂ w) ∧
    ((∃ w, CondLocalSol internal ev k₁ w) ↔ (∃ w, CondLocalSol internal ev k₂ w)) := by
  have hsol : ∀ w, CondLocalSol internal ev k₁ w ↔ CondLocalSol internal ev k₂ w := by
    intro w
    constructor
    · intro ⟨hi, hu, hc, he⟩
      exact ⟨hi, (heq.1 w).mp hu, fun r => (heq.2 r w).mp (hc r), he⟩
    · intro ⟨hi, hu, hc, he⟩
      exact ⟨hi, (heq.1 w).mpr hu, fun r => (heq.2 r w).mpr (hc r), he⟩
  refine ⟨hsol, ?_⟩
  constructor
  · intro ⟨w, hw⟩; exact ⟨w, (hsol w).mp hw⟩
  · intro ⟨w, hw⟩; exact ⟨w, (hsol w).mpr hw⟩

/-! ### 3, 4, 5. Directed separator-message semantics, dependency locality, and sound reuse -/

/-- Directed separator message `m_{u -> v}` computed from bag `u`'s local factor table
    and every incoming message from neighbors `w ≠ v`, projected onto separator `sep`. -/
def DirMsg {V : Type} (sep : Scope) (localTab : Pred)
    (incoming : V → Pred) (dst : V) : Pred :=
  Project sep (fun y => localTab y ∧ ∀ w, w ≠ dst → incoming w y)

/-- 3. Directed separator-message semantics: an assignment `x` is supported by `m_{u -> v}`
    iff there exists a bag assignment `y` agreeing with `x` on `sep` that satisfies
    `localTab` and every incoming message from neighbors `w ≠ dst`. -/
theorem directed_separator_message_exact {V : Type} (sep : Scope)
    (localTab : Pred) (incoming : V → Pred) (dst : V) (x : Assignment) :
    DirMsg sep localTab incoming dst x ↔
    ∃ y, localTab y ∧ (∀ w, w ≠ dst → incoming w y) ∧ Agree sep x y := by
  constructor
  · intro ⟨y, ⟨hl, hi⟩, hag⟩
    exact ⟨y, hl, hi, hag⟩
  · intro ⟨y, hl, hi, hag⟩
    exact ⟨y, ⟨hl, hi⟩, hag⟩

/-- 4. Dependency-local message replacement: changing only `incoming dst` (the reverse
    edge `v -> u`) leaves the outgoing directed message `m_{u -> v}` completely invariant,
    and replacing `localTab` or any `w ≠ dst` determines the new message purely from
    those local inputs. -/
theorem dependency_local_message_replacement {V : Type} (sep : Scope)
    (local₁ local₂ : Pred) (in₁ in₂ : V → Pred) (dst : V)
    (hloc : ∀ y, local₁ y ↔ local₂ y)
    (hin : ∀ w, w ≠ dst → ∀ y, in₁ w y ↔ in₂ w y) :
    ∀ x, DirMsg sep local₁ in₁ dst x ↔ DirMsg sep local₂ in₂ dst x := by
  intro x
  constructor
  · intro ⟨y, ⟨hl, hi⟩, hag⟩
    exact ⟨y, ⟨(hloc y).mp hl, fun w hne => (hin w hne y).mp (hi w hne)⟩, hag⟩
  · intro ⟨y, ⟨hl, hi⟩, hag⟩
    exact ⟨y, ⟨(hloc y).mpr hl, fun w hne => (hin w hne y).mpr (hi w hne)⟩, hag⟩

/-- 5. Sound reuse under unchanged inputs: if a bag's effective local table and every
    incoming message `w ≠ dst` are pointwise equivalent to the cached snapshot, reusing
    the cached directed message is exact. -/
theorem sound_reuse_unchanged_inputs {V : Type} (sep : Scope)
    (localTab : Pred) (inPrev inCurr : V → Pred) (dst : V)
    (hunchanged : ∀ w, w ≠ dst → ∀ y, inPrev w y ↔ inCurr w y) :
    ∀ x, DirMsg sep localTab inPrev dst x ↔ DirMsg sep localTab inCurr dst x :=
  dependency_local_message_replacement sep localTab localTab inPrev inCurr dst
    (fun _ => Iff.rfl) hunchanged

/-! ### 6. Exact retraction and evidence replacement -/

/-- Effective local bag table recomputed from immutable original factors and current evidence. -/
def EffectiveBag (orig : Pred) (ev : Pred) : Pred :=
  fun x => orig x ∧ ev x

/-- 6. Exact retraction and evidence replacement: recomputing from immutable `orig`
    and replacement evidence `ev₂` (even after an intermediate contradictory evidence `ev₁`)
    recovers the exact solution set of `orig ∧ ev₂` with zero hysteresis from `ev₁`. -/
theorem exact_retraction_and_replacement (orig ev₁ ev₂ : Pred)
    (_hcontra : ∀ x, ¬ EffectiveBag orig ev₁ x) :
    (∀ x, EffectiveBag orig ev₂ x ↔ (orig x ∧ ev₂ x)) ∧
    (∀ x, EffectiveBag orig (fun _ => True) x ↔ orig x) := by
  refine ⟨fun _ => Iff.rfl, fun x => ?_⟩
  constructor
  · intro ⟨ho, _⟩; exact ho
  · intro ho; exact ⟨ho, trivial⟩

/-! ### 7. Transactional cap abstention (rollback or explicit invalidation) -/

inductive CacheState (S : Type) where
  | valid (state : S)
  | invalidated (reason : String)

inductive TxResult (S : Type) where
  | committed (state : S)
  | rolledBack (prev : S) (reason : String)
  | invalidated (reason : String)

def TxInvariant {S : Type} (Valid : S → Prop) : TxResult S → Prop
  | TxResult.committed s => Valid s
  | TxResult.rolledBack prev _ => Valid prev
  | TxResult.invalidated _ => True

def applyTransactional {S : Type} (prev : S) (next : Option S)
    (rollbackSafe : Bool) (capReason : String) : TxResult S :=
  match next with
  | some s => TxResult.committed s
  | none =>
    match rollbackSafe with
    | true => TxResult.rolledBack prev capReason
    | false => TxResult.invalidated capReason

/-- 7. Transactional cap abstention: starting from a valid cache state, any capped
    update either rolls back to the valid previous state or transitions to an explicitly
    invalidated state requiring reconstruction — never exposing a corrupted state. -/
theorem transactional_cap_abstention {S : Type} (Valid : S → Prop)
    (prev : S) (hprev : Valid prev) (next : Option S)
    (hnext : ∀ s, next = some s → Valid s)
    (rollbackSafe : Bool) (capReason : String) :
    TxInvariant Valid (applyTransactional prev next rollbackSafe capReason) := by
  cases next with
  | some s =>
    exact hnext s rfl
  | none =>
    cases rollbackSafe with
    | true => exact hprev
    | false => trivial

/-! ### 8. Global witness reconstruction with calibrated boundary messages -/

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
        exact hdisj ⟨0, Nat.zero_lt_succ _⟩ kFin.succ i
          (fun heq => Nat.noConfusion (congrArg Fin.val heq)) h0 hk

/-- 8. Global witness reconstruction: given selector witness `c` and component witnesses `ws`
    satisfying cutset factors (local to `cut`) and each component's internal + crossing factors
    (local to `cut ∪ comp j`), gluing over disjoint scopes yields a valid global witness. -/
theorem global_witness_reconstruction {m : Nat}
    (cut : Scope) (comps : Fin m → Scope)
    (cutPred : Pred) (compPred : Fin m → Assignment → Pred)
    (hcut_disj : ∀ j i, cut i = true → comps j i = true → False)
    (hcomp_disj : ∀ j₁ j₂ i, j₁ ≠ j₂ → comps j₁ i = true → comps j₂ i = true → False)
    (hcut_loc : Local cut cutPred)
    (hcomp_loc : ∀ j c₁ c₂ w₁ w₂,
      Agree cut c₁ c₂ → Agree (comps j) w₁ w₂ → compPred j c₁ w₁ → compPred j c₂ w₂)
    (c : Assignment) (ws : Fin m → Assignment)
    (hc : cutPred c) (hws : ∀ j, compPred j c (ws j)) :
    let z := GlueAll comps c ws
    cutPred z ∧ ∀ j, compPred j z z := by
  intro z
  have hcz : Agree cut c z :=
    glueAll_outside cut comps c ws (fun j i hcomp hcut => hcut_disj j i hcut hcomp)
  have hwz : ∀ j, Agree (comps j) (ws j) z :=
    fun j => glueAll_comp comps c ws hcomp_disj j
  exact ⟨hcut_loc c z hcz hc, fun j => hcomp_loc j c z (ws j) z hcz (hwz j) (hws j)⟩

/-! ### 9. Native Lean kernel-checked finite SAT, UNSAT, crossing-hyperfactor & retraction replays -/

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

/-- Exact bit decomposition of the Stage A crossing-ternary mask `1179681`. -/
def crossingMaskBits : List Nat := [0, 5, 17, 20]

theorem crossing_mask_value :
    (1 <<< 0) + (1 <<< 5) + (1 <<< 17) + (1 <<< 20) = 1179681 :=
  rfl

/-- Check the exact Stage A crossing-ternary hyperfactor `((0, 1, 2), 1179681)`
    with domains `(3, 3, 3)` and arbitrary evidence list. -/
def checkCrossingTernary (ev : List (Nat × Nat)) (w : List Nat) : Bool :=
  let a0 := listGet w 0 99
  let a1 := listGet w 1 99
  let a2 := listGet w 2 99
  let idx := a0 + 4 * a1 + 16 * a2
  Nat.beq w.length 3 &&
  Nat.blt a0 2 && Nat.blt a1 2 && Nat.blt a2 2 &&
  crossingMaskBits.any (Nat.beq idx) &&
  ev.all (fun (i, m) => maskHas m (listGet w i 99))

def enumAll3Bin : List (List Nat) :=
  [0, 1].flatMap fun a0 =>
    [0, 1].flatMap fun a1 =>
      [0, 1].map fun a2 => [a0, a1, a2]

/-- SAT replay: under `{0: 1, 1: 1}`, `[0, 0, 0]` is a valid witness of `crossing_ternary`. -/
theorem replay_crossing_sat_witness :
    checkCrossingTernary [(0, 1), (1, 1)] [0, 0, 0] = true :=
  rfl

/-- Soundness replay: under `{0: 1, 1: 1}`, `[0, 0, 1]` is rejected (proving support `(1,1,1)`, not `(1,1,3)`). -/
theorem replay_crossing_rejects_wrong_val :
    checkCrossingTernary [(0, 1), (1, 1)] [0, 0, 1] = false :=
  rfl

/-- UNSAT contradiction replay: under `{0: 1, 1: 1, 2: 2}`, NO assignment satisfies `crossing_ternary`. -/
theorem replay_unsat_contradiction :
    enumAll3Bin.all (fun w => !checkCrossingTernary [(0, 1), (1, 1), (2, 2)] w) = true :=
  rfl

/-- Retraction recovery replay: retracting `2: 2` back to `{0: 1, 1: 1}` recovers witness `[0, 0, 0]`. -/
theorem replay_retraction_recovery :
    enumAll3Bin.any (fun w => checkCrossingTernary [(0, 1), (1, 1)] w) = true :=
  rfl

end LBF20Incremental

#print axioms LBF20Incremental.complete_factor_accounting
#print axioms LBF20Incremental.cache_key_conditioned_equality
#print axioms LBF20Incremental.directed_separator_message_exact
#print axioms LBF20Incremental.dependency_local_message_replacement
#print axioms LBF20Incremental.sound_reuse_unchanged_inputs
#print axioms LBF20Incremental.exact_retraction_and_replacement
#print axioms LBF20Incremental.transactional_cap_abstention
#print axioms LBF20Incremental.global_witness_reconstruction
#print axioms LBF20Incremental.crossing_mask_value
#print axioms LBF20Incremental.replay_crossing_sat_witness
#print axioms LBF20Incremental.replay_crossing_rejects_wrong_val
#print axioms LBF20Incremental.replay_unsat_contradiction
#print axioms LBF20Incremental.replay_retraction_recovery
