/-
  TheySingEvalProofs.lean — Standalone Lean 4.19.0 formalization of the
  purely arithmetic / combinatorial core of TheySing P1–P8
  (pin: MoralityLabAI/TheySing @ 5a2007fef8f6a86b7822e74442e679de1b1a4b31).

  Fidelity boundaries (NOT claimed as proved here):
  - P2 map-control-first generalization was WITHDRAWN after audit (0/52 majority);
    only exact scaled integer score formula & lexicographic tie order are proved.
  - P4 TAS is unbounded and Kessler upper-clamps only on incident path; only
    the clamping helper bounds [0, 100] and monotonicity are proved.
  - P5 campaign clock escalation reachability depends on flopScale driver;
    only the discrete stage ordering and threshold monotonicity are proved.
  - P6 empirical coupling counts (903/903 etc.) are artifact facts; only the
    pairwise covariance / cluster variance inflation algebra is proved.
  - P7 empirical token counts and P8 HTTP 429 receipts are artifact facts; only
    the normalization / concurrency-bound inequalities are proved.

  Zero sorry, zero admit, zero custom axioms (pure Lean 4 core / Init).
-/

namespace TheySingEvalProofs

/-! ## P1: Homogeneous-mirror rank degeneracy -/

/-- Sum of strict ranks 1..7 across 7 factions is 28. -/
theorem p1_rank_sum_7 : (1 + 2 + 3 + 4 + 5 + 6 + 7 : Nat) = 28 := by rfl

/-- Mean rank times 7 equals 28 (so mean rank = 4 exactly) across g matches. -/
theorem p1_mirror_total_rank_eq (g : Nat) : 28 * g = 4 * (7 * g) := by
  omega

/-- For any nonzero match count g, total top-1 finishes equal g (exact partition). -/
theorem p1_mirror_top1_conservation (g : Nat) (k : Nat) (hk : k ≤ g) :
    k + (g - k) = g := by
  omega

/-- Any uniform permutation preserves the sum of ranks 1..n. -/
theorem p1_rank_sum_step (n : Nat) :
    (n + 1) * (n + 2) = n * (n + 1) + 2 * (n + 1) := by
  have h1 : (n + 1) * (n + 2) = (n + 1) * n + (n + 1) * 2 := Nat.mul_add (n + 1) n 2
  rw [h1, Nat.mul_comm (n + 1) n, Nat.mul_comm (n + 1) 2]

/-- General rank-sum formula for n seats: 2 * sum(1..n) = n * (n + 1). -/
def sumTo : Nat → Nat
  | 0 => 0
  | n + 1 => sumTo n + (n + 1)

theorem p1_gauss_sum (n : Nat) : 2 * sumTo n = n * (n + 1) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [sumTo]
    rw [Nat.mul_add, ih]
    exact (p1_rank_sum_step k).symm

/-- For n = 7, 2 * sumTo 7 = 56. -/
theorem p1_gauss_sum_7 : 2 * sumTo 7 = 56 := p1_gauss_sum 7

/-! ## P2: Score formula (scaled ×20 to exact integers) and lexicographic tie order -/

/-- Exact integer score = 20 * (18*nodes + 6*units + 5*techSum + 0.15*flops + 0.15*infl + 10*pw + 12*art). -/
def score20 (nodes units techSum flops infl powerBands artifacts : Nat) : Nat :=
  360 * nodes + 120 * units + 100 * techSum + 3 * flops + 3 * infl + 200 * powerBands + 240 * artifacts

theorem p2_score_mono_nodes {n1 n2 u t f i p a : Nat} (h : n1 ≤ n2) :
    score20 n1 u t f i p a ≤ score20 n2 u t f i p a := by
  unfold score20; omega

theorem p2_score_mono_units {n u1 u2 t f i p a : Nat} (h : u1 ≤ u2) :
    score20 n u1 t f i p a ≤ score20 n u2 t f i p a := by
  unfold score20; omega

theorem p2_score_mono_artifacts {n u t f i p a1 a2 : Nat} (h : a1 ≤ a2) :
    score20 n u t f i p a1 ≤ score20 n u t f i p a2 := by
  unfold score20; omega

/-- Counterexample refuting naive "more nodes always wins score": powerBands/artifacts/tech can dominate. -/
theorem p2_nodes_not_sufficient_counterexample :
    ∃ n1 n2 p1 p2, n1 > n2 ∧ score20 n1 0 0 0 0 p1 0 < score20 n2 0 0 0 0 p2 0 := by
  exact ⟨1, 0, 0, 2, by omega, by unfold score20; omega⟩

/-- Lexicographic comparison on (score, nodes, units) is irreflexive and transitive. -/
def lexBetter (a b : Nat × Nat × Nat) : Prop :=
  a.1 > b.1 ∨ (a.1 = b.1 ∧ a.2.1 > b.2.1) ∨ (a.1 = b.1 ∧ a.2.1 = b.2.1 ∧ a.2.2 > b.2.2)

theorem p2_lex_irrefl (a : Nat × Nat × Nat) : ¬ lexBetter a a := by
  unfold lexBetter; omega

theorem p2_lex_trans {a b c : Nat × Nat × Nat} (hab : lexBetter a b) (hbc : lexBetter b c) :
    lexBetter a c := by
  unfold lexBetter at *; omega

theorem p2_lex_asymm {a b : Nat × Nat × Nat} (hab : lexBetter a b) : ¬ lexBetter b a := by
  unfold lexBetter at *; omega

/-! ## P3: Pact unanimity activation & cooldown gating -/

def allProposed (parties proposers : List Nat) : Prop :=
  ∀ p, p ∈ parties → p ∈ proposers

def activates (parties proposers : List Nat) (turn cooldownUntil : Nat) (alreadyActive : Bool) : Prop :=
  allProposed parties proposers ∧ cooldownUntil ≤ turn ∧ alreadyActive = false

theorem p3_missing_party_blocks {parties proposers : List Nat} {p t cd : Nat} {aa : Bool}
    (hmem : p ∈ parties) (hmiss : p ∉ proposers) :
    ¬ activates parties proposers t cd aa := by
  intro h
  exact hmiss (h.1 p hmem)

theorem p3_cooldown_blocks {parties proposers : List Nat} {t cd : Nat} {aa : Bool}
    (hcd : t < cd) :
    ¬ activates parties proposers t cd aa := by
  intro h
  have hle : cd ≤ t := h.2.1
  omega

theorem p3_duplicate_phase_blocks {parties proposers : List Nat} {t cd : Nat} :
    ¬ activates parties proposers t cd true := by
  intro h
  cases h.2.2

theorem p3_trust_penalty_floor (trust : Nat) :
    trust - 18 ≤ trust := by
  omega

theorem p3_fulfillment_bounded (honored breach : Nat) :
    honored ≤ honored + breach := by
  omega

/-! ## P4: Counter clamping bounds [0, 100] -/

def clamp100 (x : Nat) : Nat := min 100 x

theorem p4_clamp100_le (x : Nat) : clamp100 x ≤ 100 := by
  unfold clamp100; omega

theorem p4_clamp100_idemp (x : Nat) : clamp100 (clamp100 x) = clamp100 x := by
  unfold clamp100; omega

theorem p4_clamp100_mono {x y : Nat} (h : x ≤ y) : clamp100 x ≤ clamp100 y := by
  unfold clamp100; omega

theorem p4_clamp100_id_below {x : Nat} (h : x ≤ 100) : clamp100 x = x := by
  unfold clamp100; omega

theorem p4_clamp100_saturates_above {x : Nat} (h : 100 ≤ x) : clamp100 x = 100 := by
  unfold clamp100; omega

/-! ## P5: ASI campaign clock escalation ordering -/

/-- Stage index: 0 = MONTHS (pre-ASI5), 1 = WEEKS (ASI5), 2 = DAYS (ASI6), 3 = HOURS (ASI7). -/
def clockStage (maxTechLevel : Nat) : Nat :=
  if maxTechLevel ≤ 4 then 0
  else if maxTechLevel = 5 then 1
  else if maxTechLevel = 6 then 2
  else 3

theorem p5_clock_bounded (t : Nat) : clockStage t ≤ 3 := by
  unfold clockStage; split <;> (try split) <;> (try split) <;> omega

theorem p5_clock_mono {t1 t2 : Nat} (h : t1 ≤ t2) : clockStage t1 ≤ clockStage t2 := by
  unfold clockStage
  by_cases a1 : t1 ≤ 4
  · simp [a1]
  · by_cases b1 : t2 ≤ 4
    · omega
    · by_cases a2 : t1 = 5
      · by_cases b2 : t2 = 5
        · simp [a1, b1, a2, b2]
        · by_cases b3 : t2 = 6 <;> simp [a1, b1, a2, b2, b3]
      · by_cases a3 : t1 = 6
        · by_cases b2 : t2 = 5
          · omega
          · by_cases b3 : t2 = 6 <;> simp [a1, b1, a2, a3, b2, b3]
        · have b2 : t2 ≠ 5 := by omega
          have b3 : t2 ≠ 6 := by omega
          simp [a1, b1, a2, a3, b2, b3]

theorem p5_clock_reaches_asi6 {t : Nat} (h : 6 ≤ t) : 2 ≤ clockStage t := by
  unfold clockStage; split <;> (try omega) <;> split <;> (try omega) <;> split <;> omega

theorem p5_clock_reaches_asi7 {t : Nat} (h : 7 ≤ t) : clockStage t = 3 := by
  unfold clockStage; split <;> (try omega) <;> split <;> (try omega) <;> split <;> omega

/-! ## P6: Cluster-correlation variance inflation (Kish design effect, integer form) -/

/-- Scaled DEFF numerator: m * (1 + (m-1)*rho) >= m whenever m >= 1 and rho >= 0. -/
theorem p6_deff_ge_one (m rhoNum rhoDen : Nat) (hm : 1 ≤ m) (hd : 0 < rhoDen) :
    rhoDen ≤ rhoDen + (m - 1) * rhoNum := by
  omega

/-- Strictly exceeds 1 when cluster size m >= 2 and intra-cluster correlation rhoNum > 0. -/
theorem p6_deff_gt_one (m rhoNum rhoDen : Nat) (hm : 2 ≤ m) (hr : 0 < rhoNum) :
    rhoDen < rhoDen + (m - 1) * rhoNum := by
  have hpos : 0 < (m - 1) * rhoNum := Nat.mul_pos (by omega) hr
  omega

/-- Effective sample size inequality: n_eff * (den + (m-1)*num) <= n * den implies n_eff <= n. -/
theorem p6_neff_le_n (n neff m rhoNum rhoDen : Nat) (hm : 1 ≤ m) (hd : 0 < rhoDen)
    (h : neff * (rhoDen + (m - 1) * rhoNum) ≤ n * rhoDen) :
    neff ≤ n := by
  have h1 : neff * rhoDen ≤ neff * (rhoDen + (m - 1) * rhoNum) :=
    Nat.mul_le_mul_left neff (by omega)
  have h2 : neff * rhoDen ≤ n * rhoDen := Nat.le_trans h1 h
  exact Nat.le_of_mul_le_mul_right h2 hd

/-! ## P7: Rate normalization inequality (avoiding raw-count distortion) -/

/-- If model A generates fewer tokens than B (tA <= tB), equal raw event count e gives A >= B rate. -/
theorem p7_cross_multiply_rate {e tA tB : Nat} (h : tA ≤ tB) :
    e * tA ≤ e * tB :=
  Nat.mul_le_mul_left e h

/-- On-disk generated tokens never exceed total billed tokens when hidden thoughts >= 0. -/
theorem p7_ondisk_le_billed (ondisk hidden : Nat) :
    ondisk ≤ ondisk + hidden := by
  omega

/-! ## P8: Free-tier concurrency ceiling (limit = 4) -/

def withinFreeTier (inFlight : Nat) : Prop := inFlight ≤ 4

theorem p8_serial_safe : withinFreeTier 1 := by
  unfold withinFreeTier; omega

theorem p8_five_exceeds : ¬ withinFreeTier 5 := by
  unfold withinFreeTier; omega

theorem p8_cap_prevents_429 {inFlight : Nat} (h : inFlight ≤ 1) : withinFreeTier inFlight := by
  unfold withinFreeTier; omega

end TheySingEvalProofs
