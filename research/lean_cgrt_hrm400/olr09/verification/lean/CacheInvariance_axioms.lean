/-
OLR-09, workstream F. Cache-invariant search trajectories under canonical work accounting.

Core Lean 4 only, no Mathlib. Checked with Lean 4.19.0 (commit 6caaee842e94).

Model
  A verifier is a deterministic function from a query (a native RPC with its arguments)
  to a response and a canonical cost. A policy chooses the next query from the visible
  history, which contains each query, the response the policy saw, and the cost charged.
  The meter and every stopping rule are functions of that history, so they are part of
  the policy. A cache is any partial map from queries to responses; a manager is any rule
  that rewrites the cache after a query (admission, eviction, byte budget, nothing at all).

Results
  cache_invariant        Under canonical accounting, for every sound cache, every
                         soundness-preserving manager and every policy, the trajectory
                         equals the cache-free trajectory. The byte budget, including
                         zero, enters only through the manager, so it cannot matter.
  phys_accounting_breaks A two-query counterexample: charging zero on a hit changes the
                         trajectory of a policy that reads the meter.
  unsound_key_breaks     A cache that conflates two queries under one key changes the
                         trajectory even under canonical accounting.
-/
namespace OLR09.Cache

/-- Deterministic verifier with canonical per-query cost. -/
structure Verifier (Q R : Type) where
  ans  : Q → R
  cost : Q → Nat

/-- One visible history entry. There is deliberately no hit/miss bit and no wall time. -/
structure Entry (Q R : Type) where
  q : Q
  r : R
  charged : Nat
deriving DecidableEq, Repr

abbrev Policy (Q R : Type) := List (Entry Q R) → Option Q
abbrev Store (Q R : Type) := Q → Option R
abbrev Manager (Q R : Type) := Store Q R → Q → R → Store Q R

variable {Q R : Type}

/-- A store is sound when every stored response is the verifier's response. -/
def Sound (V : Verifier Q R) (c : Store Q R) : Prop := ∀ q r, c q = some r → r = V.ans q

/-- A manager preserves soundness when feeding it a genuine verifier response keeps the store sound. -/
def PreservesSound (V : Verifier Q R) (M : Manager Q R) : Prop :=
  ∀ c q, Sound V c → Sound V (M c q (V.ans q))

/-- Serve from the store on a hit and from the verifier on a miss. -/
def serve (V : Verifier Q R) (c : Store Q R) (q : Q) : R := (c q).getD (V.ans q)

theorem serve_eq {V : Verifier Q R} {c : Store Q R} (hc : Sound V c) (q : Q) :
    serve V c q = V.ans q := by
  unfold serve
  cases h : c q with
  | none => rfl
  | some r => simp [hc q r h]

/-- Search with a store, canonical accounting: the canonical cost is charged on hit and miss alike. -/
def runCanon (V : Verifier Q R) (π : Policy Q R) (M : Manager Q R) :
    Nat → Store Q R → List (Entry Q R) → List (Entry Q R)
  | 0, _, h => h
  | n + 1, c, h =>
    match π h with
    | none => h
    | some q => runCanon V π M n (M c q (serve V c q)) (h ++ [⟨q, serve V c q, V.cost q⟩])

/-- Reference search with no store. -/
def runRef (V : Verifier Q R) (π : Policy Q R) : Nat → List (Entry Q R) → List (Entry Q R)
  | 0, h => h
  | n + 1, h =>
    match π h with
    | none => h
    | some q => runRef V π n (h ++ [⟨q, V.ans q, V.cost q⟩])

/-- Theorem F.2. Cache invariance under canonical work accounting. -/
theorem cache_invariant (V : Verifier Q R) (π : Policy Q R) (M : Manager Q R)
    (hM : PreservesSound V M) :
    ∀ (n : Nat) (c : Store Q R) (h : List (Entry Q R)), Sound V c →
      runCanon V π M n c h = runRef V π n h := by
  intro n
  induction n with
  | zero => intro c h _; rfl
  | succ k ih =>
      intro c h hc
      unfold runCanon runRef
      cases hq : π h with
      | none => rfl
      | some q =>
          simp only [serve_eq hc q]
          exact ih _ _ (hM c q hc)

/-- The empty store is sound, and so is the manager that never stores anything (budget 0)
and the manager that memoises everything (unbounded budget). -/
theorem empty_sound (V : Verifier Q R) : Sound V (fun _ => none) := by
  intro q r h; cases h

theorem never_store_preserves (V : Verifier Q R) : PreservesSound V (fun c _ _ => c) :=
  fun _ _ hc => hc

theorem memo_preserves [DecidableEq Q] (V : Verifier Q R) :
    PreservesSound V (fun c q r => fun q' => if q' = q then some r else c q') := by
  intro c q hc q' r' h
  by_cases e : q' = q
  · subst e; simp at h; exact h.symm
  · simp [e] at h; exact hc q' r' h

/-- Corollary: every byte budget gives the same trajectory as every other, zero included. -/
theorem budget_irrelevant [DecidableEq Q] (V : Verifier Q R) (π : Policy Q R) (n : Nat) :
    runCanon V π (fun c q r => fun q' => if q' = q then some r else c q') n (fun _ => none) []
      = runCanon V π (fun c _ _ => c) n (fun _ => none) [] := by
  rw [cache_invariant V π _ (memo_preserves V) n _ _ (empty_sound V),
      cache_invariant V π _ (never_store_preserves V) n _ _ (empty_sound V)]

/-! ### Counterexample 1: physical accounting

Charging nothing on a hit lets the store change what the meter shows, and a policy that
reads the meter then diverges. This is the mechanism behind the UCB schedule divergence
reported for one root in the PR 399 memory tiers. -/

def runPhys (V : Verifier Q R) (π : Policy Q R) (M : Manager Q R) :
    Nat → Store Q R → List (Entry Q R) → List (Entry Q R)
  | 0, _, h => h
  | n + 1, c, h =>
    match π h with
    | none => h
    | some q =>
      let charged := match c q with
        | some _ => 0
        | none => V.cost q
      runPhys V π M n (M c q (serve V c q)) (h ++ [⟨q, serve V c q, charged⟩])

/-- Queries are `Bool`; every query costs 1 and answers itself. -/
def V₀ : Verifier Bool Bool := ⟨id, fun _ => 1⟩

/-- Ask `false` twice; then stop if at least 2 units were charged, else ask `true`. -/
def π₀ : Policy Bool Bool := fun h =>
  if h.length < 2 then some false
  else if (h.map (·.charged)).foldl (· + ·) 0 ≥ 2 then none
  else if h.length < 3 then some true else none

def memo : Manager Bool Bool := fun c q r => fun q' => if q' = q then some r else c q'

theorem phys_accounting_breaks :
    (runPhys V₀ π₀ memo 5 (fun _ => none) []).length = 3 ∧
    (runRef V₀ π₀ 5 []).length = 2 := by
  decide

/-- Under canonical accounting the same store and policy agree with the reference. -/
theorem canon_accounting_agrees :
    runCanon V₀ π₀ memo 5 (fun _ => none) [] = runRef V₀ π₀ 5 [] := by
  decide

/-! ### Counterexample 2: an unsound key

A store keyed too coarsely returns one query's response for another. Canonical
accounting does not help: soundness of the key is a separate hypothesis. Here the
store answers every query with the response to `false`. -/

def coarse : Manager Bool Bool := fun _ _ r => fun _ => some r

/-- Ask `false`, then `true`, then ask `false` again only if the second response was `true`. -/
def π₁ : Policy Bool Bool := fun h =>
  match h with
  | [] => some false
  | [_] => some true
  | [_, e] => if e.r = true then some false else none
  | _ => none

theorem unsound_key_breaks :
    runCanon V₀ π₁ coarse 5 (fun _ => none) [] ≠ runRef V₀ π₁ 5 [] := by
  decide

end OLR09.Cache

#print axioms OLR09.Cache.cache_invariant
#print axioms OLR09.Cache.budget_irrelevant
#print axioms OLR09.Cache.phys_accounting_breaks
#print axioms OLR09.Cache.canon_accounting_agrees
#print axioms OLR09.Cache.unsound_key_breaks
