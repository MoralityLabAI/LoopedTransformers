/-
LOOP-UTILITY-02: Formal Mathematical Qualification for Certified Proposal Search (LSA-02CSP)
Lean 4.36.0 — Core `Init` library only (zero external packages, zero `sorry`, zero custom axioms).

Evidence Class: Class I (General Mathematical Theorems over explicit finite domains/types)
and exact rational/integer finite witnesses (`rk2_lipschitz_counterexample`,
`correlated_greedy_counterexample`, `binding_budget_greedy_counterexample`).

Every theorem states its exact domain and hypotheses explicitly; no real normed-space or
population empirical claim is implied beyond the proved signature.
-/

namespace LoopUtility02

-- ============================================================================
-- Helper arithmetic and finite sums (self-contained, core Init only)
-- ============================================================================

def sumFin : (n : Nat) -> (Fin n -> Int) -> Int
  | 0, _ => 0
  | n + 1, f => sumFin n (fun i => f i.castSucc) + f (Fin.last n)

theorem sumFin_add (n : Nat) (f g : Fin n -> Int) :
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem sumFin_le (n : Nat) (f g : Fin n -> Int) (h : ∀ i, f i <= g i) :
    sumFin n f <= sumFin n g := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ n ih =>
    simp only [sumFin]
    have h1 := ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc)
    have h2 := h (Fin.last n)
    omega

theorem sumFin_nonneg (n : Nat) (f : Fin n -> Int) (h : ∀ i, 0 <= f i) :
    0 <= sumFin n f := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ n ih =>
    simp only [sumFin]
    have h1 := ih (fun i => f i.castSucc) (fun i => h i.castSucc)
    have h2 := h (Fin.last n)
    omega

theorem sumFin_const_mul (n : Nat) (c : Int) (f : Fin n -> Int) :
    sumFin n (fun i => c * f i) = c * sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc), Int.mul_add]

theorem nat_strong_ind {P : Nat -> Prop}
    (step : ∀ n, (∀ m, m < n -> P m) -> P n) : ∀ n, P n := by
  have h : ∀ k n, n < k -> P n := by
    intro k
    induction k with
    | zero => intro n hn; omega
    | succ k ih =>
      intro n hn
      apply step
      intro m hm
      exact ih m (by omega)
  intro n
  exact h (n + 1) n (Nat.lt_succ_self n)

def maxFin : (m : Nat) -> (Fin (m + 1) -> Int) -> Int
  | 0, f => f ⟨0, Nat.zero_lt_succ 0⟩
  | m + 1, f =>
    let prev := maxFin m (fun i => f i.castSucc)
    let cur := f (Fin.last (m + 1))
    if prev >= cur then prev else cur

def argmaxFin : (m : Nat) -> (Fin (m + 1) -> Int) -> Fin (m + 1)
  | 0, _ => ⟨0, Nat.zero_lt_succ 0⟩
  | m + 1, f =>
    let prev := maxFin m (fun i => f i.castSucc)
    let cur := f (Fin.last (m + 1))
    if prev >= cur then (argmaxFin m (fun i => f i.castSucc)).castSucc else Fin.last (m + 1)

theorem le_maxFin (m : Nat) (f : Fin (m + 1) -> Int) (j : Fin (m + 1)) :
    f j <= maxFin m f := by
  induction m with
  | zero =>
    have hj : j = ⟨0, Nat.zero_lt_succ 0⟩ := Fin.ext (by omega)
    subst hj
    exact Int.le_refl _
  | succ m ih =>
    simp only [maxFin]
    by_cases hlast : j.val = m + 1
    · have hj : j = Fin.last (m + 1) := Fin.ext hlast
      subst hj
      split <;> omega
    · have hjlt : j.val < m + 1 := by omega
      have hcast : j = (⟨j.val, hjlt⟩ : Fin (m + 1)).castSucc := Fin.ext rfl
      rw [hcast]
      have hprev := ih (fun i => f i.castSucc) ⟨j.val, hjlt⟩
      split <;> omega

theorem argmaxFin_attains (m : Nat) (f : Fin (m + 1) -> Int) :
    f (argmaxFin m f) = maxFin m f := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [argmaxFin, maxFin]
    split
    · exact ih (fun i => f i.castSucc)
    · rfl

-- ============================================================================
-- SECTION 1: Sound Acceptance, Incomplete Verifiers, Baseline Preservation,
--            and No-Refund Rollback / Resource Conservation
-- ============================================================================

inductive Verdict where
  | pass
  | reject
  | unknown
  deriving DecidableEq, Repr

inductive TermStatus where
  | certified
  | unresolved
  | budgetExhausted
  deriving DecidableEq, Repr

structure Proposal (Cand : Type) where
  cand : Cand
  propCost : Nat

structure SearchOutcome (Cand : Type) where
  status : TermStatus
  certifiedCand : Option Cand
  baselineDiagnostic : Option Cand
  spent : Nat
  verCalls : Nat
  recSteps : Nat
  obsCalls : Nat

/-- A checker `V` is sound for specification predicate `P` iff `pass` implies `P`. -/
def CheckerSound {Cand : Type} (P : Cand -> Prop) (V : Cand -> Verdict) : Prop :=
  ∀ c, V c = Verdict.pass -> P c

/-- Exact LSA-02CSP sequential bounded search with definitive-REJECT dedup (no refund
    of proposal cost) and UNKNOWN retryability. -/
def runCascade {Cand : Type} [DecidableEq Cand]
    (V : Cand -> Verdict) (verCost : Nat) (budget : Nat)
    (baseline : Option Cand)
    (spent verCalls recSteps obsCalls : Nat)
    (rejected : List Cand)
    : List (Proposal Cand) -> SearchOutcome Cand
  | [] =>
      { status := TermStatus.unresolved
        certifiedCand := none
        baselineDiagnostic := baseline
        spent := spent
        verCalls := verCalls
        recSteps := recSteps
        obsCalls := obsCalls }
  | p :: rest =>
      if spent + p.propCost > budget then
        { status := TermStatus.budgetExhausted
          certifiedCand := none
          baselineDiagnostic := baseline
          spent := spent
          verCalls := verCalls
          recSteps := recSteps
          obsCalls := obsCalls }
      else
        let spent1 := spent + p.propCost
        let rec1 := recSteps + 1
        if p.cand ∈ rejected then
          -- Definitive-reject dedup skips checker call, NEVER refunds propCost.
          runCascade V verCost budget baseline spent1 verCalls rec1 (obsCalls + 1) rejected rest
        else if spent1 + verCost > budget then
          { status := TermStatus.budgetExhausted
            certifiedCand := none
            baselineDiagnostic := baseline
            spent := spent1
            verCalls := verCalls
            recSteps := rec1
            obsCalls := obsCalls }
        else
          let spent2 := spent1 + verCost
          let calls2 := verCalls + 1
          match V p.cand with
          | Verdict.pass =>
              { status := TermStatus.certified
                certifiedCand := some p.cand
                baselineDiagnostic := baseline
                spent := spent2
                verCalls := calls2
                recSteps := rec1
                obsCalls := obsCalls }
          | Verdict.reject =>
              runCascade V verCost budget baseline spent2 calls2 rec1 obsCalls
                (p.cand :: rejected) rest
          | Verdict.unknown =>
              -- UNKNOWN never enters rejected cache (retryable within budget).
              runCascade V verCost budget baseline spent2 calls2 rec1 obsCalls
                rejected rest

/-- Theorem 1 (Sound Acceptance): Under a sound checker `V`, every certified output
    returned by `runCascade` satisfies the fixed external specification `P`. -/
theorem sound_acceptance_cascade {Cand : Type} [DecidableEq Cand]
    (P : Cand -> Prop) (V : Cand -> Verdict)
    (hsound : CheckerSound P V) (verCost budget : Nat)
    (baseline : Option Cand) (spent verCalls recSteps obsCalls : Nat)
    (rejected : List Cand) (props : List (Proposal Cand)) :
    ∀ c, (runCascade V verCost budget baseline spent verCalls recSteps obsCalls rejected props).certifiedCand = some c -> P c := by
  induction props generalizing spent verCalls recSteps obsCalls rejected with
  | nil =>
    intro c hc
    simp [runCascade] at hc
  | cons p rest ih =>
    intro c hc
    unfold runCascade at hc
    by_cases h1 : spent + p.propCost > budget
    · simp [h1] at hc
    · simp only [h1, ↓reduceIte] at hc
      by_cases h2 : p.cand ∈ rejected
      · simp only [h2, ↓reduceIte] at hc
        exact ih _ _ _ _ _ c hc
      · simp only [h2, ↓reduceIte] at hc
        by_cases h3 : spent + p.propCost + verCost > budget
        · simp [h3] at hc
        · simp only [h3, ↓reduceIte] at hc
          cases hV : V p.cand with
          | pass =>
            rw [hV] at hc
            simp at hc
            subst hc
            exact hsound p.cand hV
          | reject =>
            rw [hV] at hc
            exact ih _ _ _ _ _ c hc
          | unknown =>
            rw [hV] at hc
            exact ih _ _ _ _ _ c hc

/-- Theorem 2 (No-Refund Resource Conservation & Hard Budget Cap):
    `runCascade` never decreases `spent`, never exceeds `budget` (provided `spent <= budget`),
    and never decreases any of the three orthogonal clocks `(recSteps, obsCalls, verCalls)`. -/
theorem cascade_resource_conservation {Cand : Type} [DecidableEq Cand]
    (V : Cand -> Verdict) (verCost budget : Nat)
    (baseline : Option Cand) (spent verCalls recSteps obsCalls : Nat)
    (rejected : List Cand) (props : List (Proposal Cand))
    (hinit : spent <= budget) :
    let out := runCascade V verCost budget baseline spent verCalls recSteps obsCalls rejected props
    spent <= out.spent ∧ out.spent <= budget ∧
    verCalls <= out.verCalls ∧ recSteps <= out.recSteps ∧ obsCalls <= out.obsCalls := by
  induction props generalizing spent verCalls recSteps obsCalls rejected with
  | nil =>
    simp [runCascade]
    omega
  | cons p rest ih =>
    dsimp only [runCascade]
    split
    · dsimp only
      omega
    · split
      · have hsub := ih (spent + p.propCost) verCalls (recSteps + 1) (obsCalls + 1) rejected (by omega)
        dsimp only at hsub ⊢
        omega
      · split
        · dsimp only
          omega
        · cases hV : V p.cand with
          | pass =>
            dsimp only
            omega
          | reject =>
            have hsub := ih (spent + p.propCost + verCost) (verCalls + 1) (recSteps + 1) obsCalls (p.cand :: rejected) (by omega)
            dsimp only at hsub ⊢
            omega
          | unknown =>
            have hsub := ih (spent + p.propCost + verCost) (verCalls + 1) (recSteps + 1) obsCalls rejected (by omega)
            dsimp only at hsub ⊢
            omega

/-- Theorem 3 (Baseline Preservation when Checker Accepts Baseline):
    If the first proposal is the baseline `b0`, `V b0 = pass`, and initial budget covers
    `b0.propCost + verCost`, then baseline-first `runCascade` immediately certifies `b0`
    using exactly 1 verifier call and exact spent cost `b0.propCost + verCost`. -/
theorem baseline_preserved_when_checker_accepts {Cand : Type} [DecidableEq Cand]
    (V : Cand -> Verdict) (verCost budget : Nat)
    (b0 : Proposal Cand) (rest : List (Proposal Cand))
    (hpass : V b0.cand = Verdict.pass)
    (hbud : b0.propCost + verCost <= budget) :
    let out := runCascade V verCost budget (some b0.cand) 0 0 0 0 [] (b0 :: rest)
    out.status = TermStatus.certified ∧
    out.certifiedCand = some b0.cand ∧
    out.spent = b0.propCost + verCost ∧
    out.verCalls = 1 := by
  dsimp only
  unfold runCascade
  have h1 : ¬ (0 + b0.propCost > budget) := by omega
  have h2 : ¬ (b0.cand ∈ ([] : List Cand)) := by simp
  have h3 : ¬ (0 + b0.propCost + verCost > budget) := by omega
  simp only [h1, h2, h3, ↓reduceIte, hpass]
  simp

/-- Theorem 4 (Incomplete-Verifier Abstention Obstruction):
    Soundness alone does NOT imply zero regressions when `V` is incomplete (`V b0 = unknown`
    on a valid baseline `P b0`) and unresolved abstention is scored as 0; however, the
    baseline diagnostic is preserved uncertified (`baselineDiagnostic = some b0.cand`,
    `certifiedCand = none`, `status = unresolved`). -/
theorem incomplete_verifier_abstention_obstruction :
    ∃ (P : Nat -> Prop) (V : Nat -> Verdict) (b0 : Proposal Nat),
      CheckerSound P V ∧ P b0.cand ∧
      let out := runCascade V 1 10 (some b0.cand) 0 0 0 0 [] [b0]
      out.status = TermStatus.unresolved ∧
      out.certifiedCand = none ∧
      out.baselineDiagnostic = some b0.cand := by
  refine ⟨fun x => x = 0, fun _ => Verdict.unknown, ⟨0, 1⟩, ?_, rfl, ?_⟩
  · intro c hc; cases hc
  · simp [runCascade]

/-- Theorem 5 (UNKNOWN Retry vs REJECT No-Refund Dedup Separation):
    Exact operational proof that (a) a repeated candidate after `REJECT` is deduplicated
    without refunding proposal cost (`spent = 3, verCalls = 1`), whereas (b) an `UNKNOWN`
    verdict does NOT enter the rejection cache (allowing subsequent verification). -/
theorem reject_dedup_no_refund_and_unknown_uncached :
    let p : Proposal Nat := ⟨7, 1⟩
    let outRej := runCascade (fun _ => Verdict.reject) 1 4 (some 7) 0 0 0 0 [] [p, p]
    let outUnk := runCascade (fun _ => Verdict.unknown) 1 4 (some 7) 0 0 0 0 [] [p, p]
    outRej.verCalls = 1 ∧ outRej.spent = 3 ∧ outRej.obsCalls = 1 ∧
    outUnk.verCalls = 2 ∧ outUnk.spent = 4 ∧ outUnk.obsCalls = 0 := by
  decide

-- ============================================================================
-- SECTION 2: Optimal Ordering Under Independent Successes (Pairwise Swap)
--            and Exact Counterexamples (Correlated Success & Binding Budget)
-- ============================================================================

/-- Theorem 6 (Smith's Rule / Adjacent Pairwise Swap Optimality Under Independence):
    Consider two independent proposal actions `i, j` with integer-scaled success
    probabilities `p_i, p_j ∈ [0, D]` (common scale `D > 0`, survival `q_i = D - p_i`,
    `q_j = D - p_j`), positive deterministic costs `c_i, c_j > 0`, and any tail expected
    cost `R_tail` incurred only if both `i` and `j` fail.
    Scaled by `D^2`:
      E_scaled[cost(i, j, tail)] = D^2 * c_i + D * q_i * c_j + q_i * q_j * R_tail.
    Then ordering `(i, j)` has expected cost `<=` ordering `(j, i)` if and only if
    `p_i * c_j >= p_j * c_i` (equivalently `p_i / c_i >= p_j / c_j`). -/
theorem independent_adjacent_swap_iff
    (D p_i p_j c_i c_j R_tail : Int) (hD : 0 < D) :
    let q_i := D - p_i
    let q_j := D - p_j
    let cost_ij := D * D * c_i + D * q_i * c_j + q_i * q_j * R_tail
    let cost_ji := D * D * c_j + D * q_j * c_i + q_j * q_i * R_tail
    cost_ij <= cost_ji ↔ p_j * c_i <= p_i * c_j := by
  dsimp only
  have hdiff :
      (D * D * c_j + D * (D - p_j) * c_i + (D - p_j) * (D - p_i) * R_tail) -
      (D * D * c_i + D * (D - p_i) * c_j + (D - p_i) * (D - p_j) * R_tail) =
      D * (p_i * c_j - p_j * c_i) := by
    have hcomm : (D - p_j) * (D - p_i) = (D - p_i) * (D - p_j) := Int.mul_comm _ _
    rw [hcomm]
    have h1 : D * (D - p_j) * c_i = D * D * c_i - D * (p_j * c_i) := by
      rw [Int.mul_sub, Int.sub_mul, Int.mul_assoc D p_j c_i]
    have h2 : D * (D - p_i) * c_j = D * D * c_j - D * (p_i * c_j) := by
      rw [Int.mul_sub, Int.sub_mul, Int.mul_assoc D p_i c_j]
    have h3 : D * (p_i * c_j - p_j * c_i) = D * (p_i * c_j) - D * (p_j * c_i) := by
      rw [Int.mul_sub]
    rw [h1, h2, h3]
    omega
  constructor
  · intro hle
    have hpos : 0 <= D * (p_i * c_j - p_j * c_i) := by omega
    by_cases hok : p_j * c_i <= p_i * c_j
    · exact hok
    · have hneg : p_i * c_j - p_j * c_i < 0 := by omega
      have hprod_neg : D * (p_i * c_j - p_j * c_i) < 0 := by
        have := Int.mul_lt_mul_of_pos_left hneg hD
        simpa using this
      omega
  · intro hratio
    have hnonneg : 0 <= p_i * c_j - p_j * c_i := by omega
    have hmul : 0 <= D * (p_i * c_j - p_j * c_i) := Int.mul_nonneg (by omega) hnonneg
    omega

/-- Theorem 7 (Counterexample to Greedy `p_i / c_i` Ordering Under Correlated Successes):
    Over 8 uniform worlds `{0..7}` with unit-cost actions `A, B, C` (`c = 1`):
      `A` solves `{0,1,2,3,4}` (`p_A = 5/8`),
      `B` solves `{0,1,2,3}`   (`p_B = 4/8`, subset of `A`, so `Pr(PASS_B | FAIL_A) = 0`),
      `C` solves `{5,6,7}`     (`p_C = 3/8`, disjoint from `A`, so `Pr(PASS_C | FAIL_A) = 1`).
    Marginal ratios are strictly ordered `p_A/c_A > p_B/c_B > p_C/c_C` (`5 > 4 > 3`),
    forcing greedy order `(A, B, C)`. Yet conditional order `(A, C, B)` achieves strictly
    lower total expected cost (`11/8 < 14/8`) AND strictly higher solve rate at budget `2`
    (`8/8 > 5/8`). -/
theorem correlated_greedy_counterexample :
    let passA : Fin 8 -> Bool := fun w => decide (w.val < 5)
    let passB : Fin 8 -> Bool := fun w => decide (w.val < 4)
    let passC : Fin 8 -> Bool := fun w => decide (w.val >= 5)
    let pA := sumFin 8 (fun w => if passA w then 1 else 0)
    let pB := sumFin 8 (fun w => if passB w then 1 else 0)
    let pC := sumFin 8 (fun w => if passC w then 1 else 0)
    -- Total cost across 8 worlds until first PASS (unit cost 1 per action):
    let costABC := sumFin 8 (fun w =>
      if passA w then 1 else if passB w then 2 else if passC w then 3 else 3)
    let costACB := sumFin 8 (fun w =>
      if passA w then 1 else if passC w then 2 else if passB w then 3 else 3)
    -- Solves within budget 2:
    let solve2ABC := sumFin 8 (fun w => if passA w || passB w then 1 else 0)
    let solve2ACB := sumFin 8 (fun w => if passA w || passC w then 1 else 0)
    pA > pB ∧ pB > pC ∧ costACB < costABC ∧ solve2ABC < solve2ACB := by
  decide

/-- Theorem 8 (Counterexample to Greedy `p_i / c_i` Under Binding Finite Budget):
    Even with independent successes, under hard budget `B = 3`:
      Action `A`: `c_A = 2`, `p_A = 5/10` (`p_A/c_A = 1/4 = 15/60`),
      Action `B`: `c_B = 3`, `p_B = 7/10` (`p_B/c_B = 7/30 = 14/60`).
    Greedy `p/c` selects `A` (`5*3 > 7*2`), leaving budget `1 < c_B` and solve rate `5/10`,
    whereas picking `B` fits budget `3` and achieves solve rate `7/10 > 5/10`. -/
theorem binding_budget_greedy_counterexample :
    let B := 3
    let cA := 2; let pA := 5
    let cB := 3; let pB := 7
    pA * cB > pB * cA ∧ cA <= B ∧ cB <= B ∧ cA + cB > B ∧ pB > pA := by
  decide

-- ============================================================================
-- SECTION 3: Value of Conditional Rejection History & Switching vs Resampling
-- ============================================================================

/-- Theorem 9 (Value of Conditioning Next Action on Authoritative History `H`):
    Over finite world space `Fin N` with nonnegative weights `w`, finite history partition
    `H : Fin N -> Fin K`, and finite next-action set `Fin (M + 1)` with net utility
    `u : Fin (M + 1) -> Fin N -> Int` (e.g., `R * 1[PASS_a] - lambda * c_a` conditioned on
    still being unresolved), the history-conditioned Bayes policy achieves total value
    `>=` every history-blind static action `a`. -/
theorem conditional_history_value_dominates_static
    (N K M : Nat) (w : Fin N -> Int) (H : Fin N -> Fin K)
    (u : Fin (M + 1) -> Fin N -> Int) :
    let V_H := sumFin K (fun h =>
      maxFin M (fun a => sumFin N (fun i => if H i = h then w i * u a i else 0)))
    ∀ a : Fin (M + 1),
      sumFin N (fun i => w i * u a i) <= V_H := by
  intro V_H a
  have hpart : ∀ x : Fin N,
      w x * u a x = sumFin K (fun h => if H x = h then w x * u a x else 0) := by
    intro x
    have hzero_below : ∀ (m : Nat), m <= (H x).val ->
        sumFin m (fun (h : Fin m) => if (H x).val = h.val then w x * u a x else 0) = 0 := by
      intro m
      induction m with
      | zero => intro _; rfl
      | succ m ih =>
        intro hm
        simp only [sumFin]
        have hne : (H x).val ≠ m := by omega
        have h1 := ih (by omega)
        simp [hne, h1]
    have hgen : ∀ (k : Nat), (H x).val < k ->
        sumFin k (fun (h : Fin k) => if (H x).val = h.val then w x * u a x else 0) = w x * u a x := by
      intro k
      induction k with
      | zero => intro hk; omega
      | succ k ih =>
        intro hk
        simp only [sumFin]
        by_cases heq : (H x).val = k
        · have hz := hzero_below k (by omega)
          have hcast : (fun (i : Fin k) => if (H x).val = (i.castSucc).val then w x * u a x else 0) =
              (fun (i : Fin k) => if (H x).val = i.val then w x * u a x else 0) := rfl
          rw [hcast, hz]
          simp [heq]
        · have h1 := ih (by omega)
          simp [heq, h1]
    have hval := hgen K (H x).isLt
    have hcongr :
        sumFin K (fun h => if H x = h then w x * u a x else 0) =
        sumFin K (fun h => if (H x).val = h.val then w x * u a x else 0) := by
      have haux : ∀ (k : Nat) (f g : Fin k -> Int), (∀ i, f i = g i) -> sumFin k f = sumFin k g := by
        intro k f g hfg
        induction k with
        | zero => rfl
        | succ k ih =>
          simp only [sumFin]
          rw [ih _ _ (fun i => hfg i.castSucc), hfg (Fin.last k)]
      apply haux
      intro h
      by_cases hEq : H x = h
      · simp [hEq]
      · have hv : (H x).val ≠ h.val := fun hv => hEq (Fin.ext hv)
        simp [hEq, hv]
    rw [hcongr, hval]
  have hsum_zero : ∀ (k : Nat), sumFin k (fun _ => (0 : Int)) = 0 := by
    intro k
    induction k with
    | zero => rfl
    | succ k ih => simp [sumFin, ih]
  have hswap : ∀ (n k : Nat) (F : Fin n -> Fin k -> Int),
      sumFin n (fun i => sumFin k (fun h => F i h)) =
      sumFin k (fun h => sumFin n (fun i => F i h)) := by
    intro n
    induction n with
    | zero =>
      intro k F
      simp only [sumFin]
      exact (hsum_zero k).symm
    | succ n ih =>
      intro k F
      simp only [sumFin]
      rw [ih k (fun i h => F i.castSucc h)]
      rw [← sumFin_add]
  have hrew : sumFin N (fun i => w i * u a i) =
      sumFin K (fun h => sumFin N (fun i => if H i = h then w i * u a i else 0)) := by
    have haux : ∀ (n : Nat) (f g : Fin n -> Int), (∀ i, f i = g i) -> sumFin n f = sumFin n g := by
      intro n f g hfg
      induction n with
      | zero => rfl
      | succ n ih =>
        simp only [sumFin]
        rw [ih _ _ (fun i => hfg i.castSucc), hfg (Fin.last n)]
    rw [haux N _ _ hpart]
    exact hswap N K (fun i h => if H i = h then w i * u a i else 0)
  rw [hrew]
  apply sumFin_le
  intro h
  exact le_maxFin M (fun a' => sumFin N (fun i => if H i = h then w i * u a' i else 0)) a

/-- Theorem 10 (Cost-Adjusted Marginal Switching vs Resampling Criterion):
    Given unresolved history `H`, reward `R >= 0`, cost weight `lam >= 0`, conditional novel
    success probabilities `p_a, p_b` (integer-scaled by `D > 0`), and costs `c_a, c_b`,
    switching to mechanism `b` yields strictly higher marginal net value than resampling `a`
    iff `R * (p_b - p_a) > D * lam * (c_b - c_a)`. -/
theorem marginal_switch_vs_resample_iff
    (D R lam p_a p_b c_a c_b : Int) :
    (R * p_b - D * lam * c_b) > (R * p_a - D * lam * c_a) ↔
    R * (p_b - p_a) > D * lam * (c_b - c_a) := by
  rw [Int.mul_sub, Int.mul_sub]
  omega

-- ============================================================================
-- SECTION 4: Monitorability Coefficient M_lambda(Z) Structural Bounds
-- ============================================================================

/-- Theorem 11 (Cleared-Denominator Monitorability Bounds):
    When `V_oracle > V_static`, `V_Z <= V_oracle`, and observation charge `obsCost >= 0`:
    (1) `V_Z - V_static - obsCost <= V_oracle - V_static` (so `M_lambda(Z) <= 1`);
    (2) if `obsCost > V_Z - V_static`, the numerator is strictly negative (`M_lambda(Z) < 0`);
    (3) if `obsCost > V_oracle - V_static`, even an oracle-quality observation has `M_lambda < 0`. -/
theorem monitorability_bounds
    (V_static V_Z V_oracle obsCost : Int)
    (h_ord : V_Z <= V_oracle)
    (h_cost : 0 <= obsCost) :
    (V_Z - V_static - obsCost <= V_oracle - V_static) ∧
    (obsCost > V_Z - V_static -> V_Z - V_static - obsCost < 0) ∧
    (obsCost > V_oracle - V_static -> V_Z - V_static - obsCost < 0) := by
  omega

-- ============================================================================
-- SECTION 5: Finite-Budget Certified Search Bellman DP Optimality
-- ============================================================================

/-- Finite-budget certified proposal search MDP with absorbing `CERTIFIED` state:
    - States `Fin S` represent sufficient unresolved history states `H`.
    - Actions `Fin (A + 1)` are proposal+verify actions with integer cost `cost a >= 1`,
      scaled novel success probability `passProb s a ∈ [0, D]` (common scale `D > 0`),
      failure transition distribution `failTrans s a : Fin S -> Int` summing to `D - passProb s a`
      (nonnegative), immediate certification reward `certReward`, and step cost penalty `stepPen a`.
    - At every `(b, s)`, the controller may either STOP/ABSTAIN (value `0`) or take an affordable
      action `a` (`cost a <= b`), earning `passProb s a * certReward` on `PASS` (terminating) plus
      continuation value on non-PASS minus `D * stepPen a`. -/
structure SearchMDP (S A : Nat) where
  scaleD : Int
  hScalePos : 0 < scaleD
  certReward : Int
  cost : Fin (A + 1) -> Nat
  hCostPos : ∀ a, 0 < cost a
  stepPen : Fin (A + 1) -> Int
  passProb : Fin S -> Fin (A + 1) -> Int
  failTrans : Fin S -> Fin (A + 1) -> Fin S -> Int
  hFailNonneg : ∀ s a s', 0 <= failTrans s a s'

def searchBellmanV {S A : Nat} (M : SearchMDP S A) : Nat -> Fin S -> Int
  | 0, _ => 0
  | b + 1, s =>
    let qAction : Fin (A + 1) -> Int := fun a =>
      if M.cost a <= b + 1 then
        M.passProb s a * M.certReward
          + sumFin S (fun s' => M.failTrans s a s' * searchBellmanV M (b + 1 - M.cost a) s')
          - M.scaleD * M.stepPen a
      else
        0
    let bestAct := maxFin A qAction
    if bestAct >= 0 then bestAct else 0
termination_by b _ => b
decreasing_by exact Nat.sub_lt (Nat.succ_pos b) (M.hCostPos a)

def searchBellmanQ {S A : Nat} (M : SearchMDP S A) (b : Nat) (s : Fin S) (a : Fin (A + 1)) : Int :=
  if M.cost a <= b + 1 then
    M.passProb s a * M.certReward
      + sumFin S (fun s' => M.failTrans s a s' * searchBellmanV M (b + 1 - M.cost a) s')
      - M.scaleD * M.stepPen a
  else
    0

def searchBellmanPolicy {S A : Nat} (M : SearchMDP S A) : Nat -> Fin S -> Option (Fin (A + 1))
  | 0, _ => none
  | b + 1, s =>
    let aBest := argmaxFin A (searchBellmanQ M b s)
    if M.cost aBest <= b + 1 ∧ searchBellmanQ M b s aBest > 0 then some aBest else none

def evalSearchPolicy {S A : Nat} (M : SearchMDP S A)
    (pi : Nat -> Fin S -> Option (Fin (A + 1))) : Nat -> Fin S -> Int
  | 0, _ => 0
  | b + 1, s =>
    match pi (b + 1) s with
    | none => 0
    | some a =>
      if M.cost a <= b + 1 then
        M.passProb s a * M.certReward
          + sumFin S (fun s' => M.failTrans s a s' * evalSearchPolicy M pi (b + 1 - M.cost a) s')
          - M.scaleD * M.stepPen a
      else
        0
termination_by b _ => b
decreasing_by exact Nat.sub_lt (Nat.succ_pos b) (M.hCostPos a)

theorem searchBellmanV_succ_eq {S A : Nat} (M : SearchMDP S A) (b : Nat) (s : Fin S) :
    searchBellmanV M (b + 1) s =
      if maxFin A (searchBellmanQ M b s) >= 0 then maxFin A (searchBellmanQ M b s) else 0 := by
  unfold searchBellmanV
  rfl

/-- Theorem 12 (Certified Search Bellman Optimality & Abstention Dominance):
    For every finite search MDP `M`, budget `b`, history state `s`, and arbitrary
    non-anticipating policy `pi`:
    (1) `evalSearchPolicy M pi b s <= searchBellmanV M b s`;
    (2) `evalSearchPolicy M (searchBellmanPolicy M) b s = searchBellmanV M b s`;
    (3) `0 <= searchBellmanV M b s` (dominates immediate abstention). -/
theorem search_bellman_optimality {S A : Nat} (M : SearchMDP S A) :
    (∀ (pi : Nat -> Fin S -> Option (Fin (A + 1))) (b : Nat) (s : Fin S),
      evalSearchPolicy M pi b s <= searchBellmanV M b s) ∧
    (∀ (b : Nat) (s : Fin S),
      evalSearchPolicy M (searchBellmanPolicy M) b s = searchBellmanV M b s) ∧
    (∀ (b : Nat) (s : Fin S), 0 <= searchBellmanV M b s) := by
  have h1 : ∀ (pi : Nat -> Fin S -> Option (Fin (A + 1))) (b : Nat) (s : Fin S),
      evalSearchPolicy M pi b s <= searchBellmanV M b s := by
    intro pi
    apply nat_strong_ind
    intro b ih s
    cases b with
    | zero =>
      simp [evalSearchPolicy, searchBellmanV]
    | succ b =>
      rw [searchBellmanV_succ_eq]
      unfold evalSearchPolicy
      cases hpi : pi (b + 1) s with
      | none =>
        dsimp only
        split <;> omega
      | some a =>
        dsimp only
        by_cases hcost : M.cost a <= b + 1
        · simp only [hcost, ↓reduceIte]
          have hsublt : b + 1 - M.cost a < b + 1 := Nat.sub_lt (Nat.succ_pos b) (M.hCostPos a)
          have hsum_le :
              sumFin S (fun s' => M.failTrans s a s' * evalSearchPolicy M pi (b + 1 - M.cost a) s') <=
              sumFin S (fun s' => M.failTrans s a s' * searchBellmanV M (b + 1 - M.cost a) s') := by
            apply sumFin_le
            intro s'
            exact Int.mul_le_mul_of_nonneg_left (ih (b + 1 - M.cost a) hsublt s') (M.hFailNonneg s a s')
          have hq_le : searchBellmanQ M b s a <= maxFin A (searchBellmanQ M b s) :=
            le_maxFin A (searchBellmanQ M b s) a
          have hqa : searchBellmanQ M b s a =
              M.passProb s a * M.certReward
                + sumFin S (fun s' => M.failTrans s a s' * searchBellmanV M (b + 1 - M.cost a) s')
                - M.scaleD * M.stepPen a := by
            unfold searchBellmanQ
            simp only [hcost, ↓reduceIte]
          rw [hqa] at hq_le
          split <;> omega
        · simp only [hcost, ↓reduceIte]
          split <;> omega
  have h2 : ∀ (b : Nat) (s : Fin S),
      evalSearchPolicy M (searchBellmanPolicy M) b s = searchBellmanV M b s := by
    apply nat_strong_ind
    intro b ih s
    cases b with
    | zero =>
      simp [evalSearchPolicy, searchBellmanV]
    | succ b =>
      rw [searchBellmanV_succ_eq]
      unfold evalSearchPolicy
      dsimp only [searchBellmanPolicy]
      have hatt : searchBellmanQ M b s (argmaxFin A (searchBellmanQ M b s)) =
          maxFin A (searchBellmanQ M b s) :=
        argmaxFin_attains A (searchBellmanQ M b s)
      generalize ha : argmaxFin A (searchBellmanQ M b s) = aBest at hatt ⊢
      by_cases hcond : M.cost aBest <= b + 1 ∧ searchBellmanQ M b s aBest > 0
      · have hcost : M.cost aBest <= b + 1 := hcond.1
        have hpos : searchBellmanQ M b s aBest > 0 := hcond.2
        simp [hcond]
        have hsublt : b + 1 - M.cost aBest < b + 1 := Nat.sub_lt (Nat.succ_pos b) (M.hCostPos aBest)
        have hsum_eq :
            sumFin S (fun s' => M.failTrans s aBest s' * evalSearchPolicy M (searchBellmanPolicy M) (b + 1 - M.cost aBest) s') =
            sumFin S (fun s' => M.failTrans s aBest s' * searchBellmanV M (b + 1 - M.cost aBest) s') := by
          have haux : ∀ (n : Nat) (f g : Fin n -> Int), (∀ i, f i = g i) -> sumFin n f = sumFin n g := by
            intro n f g hfg
            induction n with
            | zero => rfl
            | succ n ihn =>
              simp only [sumFin]
              rw [ihn _ _ (fun i => hfg i.castSucc), hfg (Fin.last n)]
          apply haux
          intro s'
          rw [ih (b + 1 - M.cost aBest) hsublt s']
        rw [hsum_eq]
        have hqa : searchBellmanQ M b s aBest =
            M.passProb s aBest * M.certReward
              + sumFin S (fun s' => M.failTrans s aBest s' * searchBellmanV M (b + 1 - M.cost aBest) s')
              - M.scaleD * M.stepPen aBest := by
          unfold searchBellmanQ
          simp only [hcost, ↓reduceIte]
        have hge : maxFin A (searchBellmanQ M b s) >= 0 := by omega
        simp only [hge, ↓reduceIte]
        omega
      · simp only [hcond, ↓reduceIte]
        have hle0 : searchBellmanQ M b s aBest <= 0 := by
          by_cases hcost : M.cost aBest <= b + 1
          · omega
          · unfold searchBellmanQ; simp only [hcost, ↓reduceIte]; omega
        split <;> omega
  have h3 : ∀ (b : Nat) (s : Fin S), 0 <= searchBellmanV M b s := by
    intro b s
    cases b with
    | zero => simp [searchBellmanV]
    | succ b =>
      rw [searchBellmanV_succ_eq]
      split <;> omega
  exact ⟨h1, h2, h3⟩

-- ============================================================================
-- SECTION 6: Exact Dyadic RK2 vs Euler Displacement Counterexample (0 axioms)
-- ============================================================================

/-- Piecewise-linear Lipschitz vector field `F` from LU01 `PUBLICATION_SCOPE.md` and
    `finite_preflight.mjs`, scaled by 12 so every intermediate point is an exact integer:
    `x_scaled = 12 * x`, `F_scaled(12 * x) = 12 * F(x)`:
      x <= 1/4 (xs <= 3):  F(x) = 1                     => Fs = 12
      x <= 1/2 (xs <= 6):  F(x) = 1 + 8*(x - 1/4)       => Fs = 12 + 8*(xs - 3)
      x <= 5/4 (xs <= 15): F(x) = 3 - (8/3)*(x - 1/2)   => Fs = 36 - (8*(xs - 6))/3
      x > 5/4  (xs > 15):  F(x) = 1                     => Fs = 12 -/
def Fscaled (xs : Int) : Int :=
  if xs <= 3 then 12
  else if xs <= 6 then 12 + 8 * (xs - 3)
  else if xs <= 15 then 36 - (8 * (xs - 6)) / 3
  else 12

/-- Theorem 13 (Exact RK2 Counterexample — Constructive, Zero Axioms):
    For `z = 0`, `K = 2`, `h = 1/2`:
      - Baseline `U(0) = 1` (`12/12`),
      - Damped Euler visits `0 -> 1/2 -> 2` (`24/12`, distance `1` from `U(0)`),
      - Midpoint RK2 visits `0 -> 1/2 -> 1` (`12/12`, distance `0` from `U(0)`).
    Disproves any universal inequality `||RK2 - U|| >= ||Euler - U||`. -/
theorem rk2_lipschitz_counterexample :
    let z0 : Int := 0
    let base : Int := z0 + Fscaled z0
    let e1 : Int := z0 + Fscaled z0 / 2
    let e2 : Int := e1 + Fscaled e1 / 2
    let r1 : Int := z0 + Fscaled (z0 + Fscaled z0 / 4) / 2
    let r2 : Int := r1 + Fscaled (r1 + Fscaled r1 / 4) / 2
    base = 12 ∧ e1 = 6 ∧ e2 = 24 ∧ r1 = 6 ∧ r2 = 12 ∧
    Int.natAbs (r2 - base) < Int.natAbs (e2 - base) := by
  decide

end LoopUtility02

-- Axiom audit for all 13 theorems:
#print axioms LoopUtility02.sound_acceptance_cascade
#print axioms LoopUtility02.cascade_resource_conservation
#print axioms LoopUtility02.baseline_preserved_when_checker_accepts
#print axioms LoopUtility02.incomplete_verifier_abstention_obstruction
#print axioms LoopUtility02.reject_dedup_no_refund_and_unknown_uncached
#print axioms LoopUtility02.independent_adjacent_swap_iff
#print axioms LoopUtility02.correlated_greedy_counterexample
#print axioms LoopUtility02.binding_budget_greedy_counterexample
#print axioms LoopUtility02.conditional_history_value_dominates_static
#print axioms LoopUtility02.marginal_switch_vs_resample_iff
#print axioms LoopUtility02.monitorability_bounds
#print axioms LoopUtility02.search_bellman_optimality
#print axioms LoopUtility02.rk2_lipschitz_counterexample
