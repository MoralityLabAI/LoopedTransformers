/-
OLR-09, workstream A. Finite budgeted transition systems.

Core Lean 4 only, no Mathlib. Checked with Lean 4.19.0 (commit 6caaee842e94),
the toolchain pinned by research/lean_cgrt_hrm400/olr08/lean/lean-toolchain.

Contents
  reach_mono, solvable_mono   Theorem A.1: reachability is monotone under conservative expansion.
  exhaust_sound               Certified finite exhaustion implies unreachability (depth-indexed).
  discovery_not_monotone      Theorem A.2: discovery within a step budget can decline.
  topk_not_monotone           A larger premise pool is not a larger menu under a top-k cut.
  goals_le_steps              Crude obligation-count bound for independent goals (Theorem A.4, special case).
-/
namespace OLR09

/-- A depth-bounded deterministic transition system over states `S` and actions `A`.
`menu s a` says action `a` is offered at `s`; `step` is the (partial) verifier transition;
`acc` marks closed and kernel-certified states. -/
structure TSys (S A : Type) where
  menu  : S → A → Prop
  step  : S → A → Option S
  acc   : S → Prop
  depth : Nat

variable {S A : Type}

/-- `Reach T s n t`: `t` is reached from `s` by exactly `n` offered, successful steps. -/
inductive Reach (T : TSys S A) (s : S) : Nat → S → Prop
  | refl : Reach T s 0 s
  | tail {t u : S} {a : A} {n : Nat} :
      Reach T s n t → T.menu t a → T.step t a = some u → Reach T s (n + 1) u

/-- Existential, grammar-relative reachability of an accepting state within the depth bound. -/
def Solvable (T : TSys S A) (s : S) : Prop :=
  ∃ n t, n ≤ T.depth ∧ Reach T s n t ∧ T.acc t

/-- Definition A.5. `T'` conservatively expands `T`. -/
structure Conservative (T T' : TSys S A) : Prop where
  menu_le  : ∀ s a, T.menu s a → T'.menu s a
  step_eq  : ∀ s a u, T.menu s a → T.step s a = some u → T'.step s a = some u
  acc_le   : ∀ s, T.acc s → T'.acc s
  depth_le : T.depth ≤ T'.depth

/-- Theorem A.1, step-indexed form. -/
theorem reach_mono {T T' : TSys S A} (h : Conservative T T') {s t : S} {n : Nat}
    (r : Reach T s n t) : Reach T' s n t := by
  induction r with
  | refl => exact Reach.refl
  | tail _ hm hs ih => exact Reach.tail ih (h.menu_le _ _ hm) (h.step_eq _ _ _ hm hs)

/-- Theorem A.1. -/
theorem solvable_mono {T T' : TSys S A} (h : Conservative T T') {s : S} :
    Solvable T s → Solvable T' s := by
  intro ⟨n, t, hn, hr, ha⟩
  exact ⟨n, t, Nat.le_trans hn h.depth_le, reach_mono h hr, h.acc_le t ha⟩

/-- A depth-indexed exhaustion certificate. `C n s` is the explored set at depth `n`.
It contains the root, is closed under every offered successful step below the depth bound,
and contains no accepting state. "Offered" and "successful" are with respect to `T` itself:
if `T` is the heartbeat-capped system, the certificate speaks about the capped system only. -/
structure ExhaustCert (T : TSys S A) (s₀ : S) (C : Nat → S → Prop) : Prop where
  root   : C 0 s₀
  closed : ∀ n s a u, n < T.depth → C n s → T.menu s a → T.step s a = some u → C (n + 1) u
  no_acc : ∀ n s, n ≤ T.depth → C n s → ¬ T.acc s

theorem reach_in_cert {T : TSys S A} {s₀ : S} {C : Nat → S → Prop} (c : ExhaustCert T s₀ C)
    {n : Nat} {t : S} (r : Reach T s₀ n t) : n ≤ T.depth → C n t := by
  induction r with
  | refl => intro _; exact c.root
  | tail _ hm hs ih =>
      intro hn
      exact c.closed _ _ _ _ (Nat.lt_of_succ_le hn) (ih (Nat.le_of_succ_le hn)) hm hs

/-- Certified finite-space exhaustion is sound. -/
theorem exhaust_sound {T : TSys S A} {s₀ : S} {C : Nat → S → Prop} (c : ExhaustCert T s₀ C) :
    ¬ Solvable T s₀ := by
  intro ⟨n, t, hn, hr, ha⟩
  exact c.no_acc n t hn (reach_in_cert c hr hn) ha

/-! ### Discovery under a step budget is not monotone (Theorem A.2)

A root whose actions are popped in list order; `true` marks a certified closing action.
`foundWithin b order` says the closing action is among the first `b` pops. -/

def foundWithin (b : Nat) (order : List Bool) : Bool := (order.take b).any id

/-- The expanded menu `false :: l` contains every action of `l` and changes none of them,
so it is a conservative expansion of the one-state system. -/
theorem expansion_keeps_actions (l : List Bool) : ∀ x, x ∈ l → x ∈ false :: l :=
  fun _ hx => List.mem_cons_of_mem _ hx

theorem foundWithin_replicate (b : Nat) :
    foundWithin (b + 1) (List.replicate b false ++ [true]) = true := by
  induction b with
  | zero => rfl
  | succ k ih =>
      have : foundWithin (k + 1 + 1) (List.replicate (k + 1) false ++ [true])
          = foundWithin (k + 1) (List.replicate k false ++ [true]) := by
        simp [foundWithin, List.replicate_succ]
      rw [this]; exact ih

theorem not_foundWithin_replicate (b : Nat) :
    foundWithin b (List.replicate b false ++ [true]) = false := by
  induction b with
  | zero => rfl
  | succ k ih =>
      have : foundWithin (k + 1) (List.replicate (k + 1) false ++ [true])
          = foundWithin k (List.replicate k false ++ [true]) := by
        simp [foundWithin, List.replicate_succ]
      rw [this]; exact ih

/-- Theorem A.2. For every budget `b + 1` there is a menu solved within budget and a
conservative expansion of it that is not. -/
theorem discovery_not_monotone (b : Nat) :
    ∃ l : List Bool,
      (∀ x, x ∈ l → x ∈ false :: l) ∧
      foundWithin (b + 1) l = true ∧ foundWithin (b + 1) (false :: l) = false := by
  refine ⟨List.replicate b false ++ [true], expansion_keeps_actions _, foundWithin_replicate b, ?_⟩
  have h := not_foundWithin_replicate (b + 1)
  simpa [List.replicate_succ] using h

/-! ### Top-k truncation is not conservative -/

/-- The menu keeps the first `k` premises of a ranked pool. -/
def topk (k : Nat) (pool : List String) : List String := pool.take k

/-- Enlarging the pool can remove an action from the menu. -/
theorem topk_not_monotone :
    "p" ∈ topk 1 ["p"] ∧ (∀ x, x ∈ ["p"] → x ∈ ["q", "p"]) ∧ "p" ∉ topk 1 ["q", "p"] := by
  decide

/-! ### Crude obligation-count bound (independent goals)

A step acts on the head goal and replaces it by `k ≥ 0` new goals. No step closes two
independent goals. `GRun n m r`: from `n` open goals, `m` steps leave `r` open goals. -/

inductive GRun : Nat → Nat → Nat → Prop
  | done (n : Nat) : GRun n 0 n
  | step {n k m r : Nat} : GRun (n + k) m r → GRun (n + 1) (m + 1) r

theorem goals_le_steps_add {n m r : Nat} (h : GRun n m r) : n ≤ m + r := by
  induction h with
  | done n => exact Nat.le_of_eq (Nat.zero_add n).symm
  | step _ ih => omega

/-- Closing `n` independent goals takes at least `n` steps. A state at depth `d` with
`d + n > D` is therefore dead. -/
theorem goals_le_steps {n m : Nat} (h : GRun n m 0) : n ≤ m := by
  simpa using goals_le_steps_add h

end OLR09

#print axioms OLR09.reach_mono
#print axioms OLR09.solvable_mono
#print axioms OLR09.exhaust_sound
#print axioms OLR09.discovery_not_monotone
#print axioms OLR09.topk_not_monotone
#print axioms OLR09.goals_le_steps
