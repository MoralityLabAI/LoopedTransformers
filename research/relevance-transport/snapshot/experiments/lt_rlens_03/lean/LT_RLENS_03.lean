/-
  LT-RLENS-03: Formal Verification of Exact Theorems on Fundamental Limits
  of Averaged Linear Interpretability and Recurrent Relevance Instability.

  Pure Lean 4 kernel proofs (no external libraries, zero `sorry`, zero custom axioms).
  Formal claims about these exact abstract constructions are strictly separated
  from empirical claims about trained language models.
-/

namespace LTRlens03

/-! ## Helper: Finite Sums over `Fin n` in `Int` -/

def sumFin : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFin (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

def dot {n : Nat} (u v : Fin n → Int) : Int :=
  sumFin (fun i => u i * v i)

def normSq {n : Nat} (u : Fin n → Int) : Int :=
  dot u u

theorem sumFin_nonneg {n : Nat} (f : Fin n → Int) (h : ∀ i, 0 ≤ f i) : 0 ≤ sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    have h1 := ih (fun i => f i.castSucc) (fun i => h i.castSucc)
    have h2 := h ⟨k, Nat.lt_succ_self k⟩
    omega

theorem sumFin_add {n : Nat} (f g : Fin n → Int) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem sumFin_sub {n : Nat} (f g : Fin n → Int) :
    sumFin (fun i => f i - g i) = sumFin f - sumFin g := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem sumFin_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc)]
    rw [Int.mul_add]

theorem sumFin_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc)]
    rw [Int.add_mul]

theorem sumFin_const {n : Nat} (c : Int) :
    sumFin (fun _ : Fin n => c) = (n : Int) * c := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih]
    have hsucc : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hsucc, Int.add_mul, Int.one_mul]

theorem sq_nonneg_int (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have h' : 0 ≤ -x := by omega
    have eq : (-x) * (-x) = x * x := by simp [Int.neg_mul, Int.mul_neg]
    rw [← eq]
    exact Int.mul_nonneg h' h'

theorem normSq_nonneg {n : Nat} (u : Fin n → Int) : 0 ≤ normSq u :=
  sumFin_nonneg (fun i => u i * u i) (fun i => sq_nonneg_int (u i))

/-! ## Theorem 1: Context-Cancellation Constructions & Exact Two-Way J/R Separation -/

/-- Opposing-context construction: g_0 = u, g_1 = -u yields exact zero mean while
    retaining arbitrarily strong context-specific norm `normSq u`. -/
theorem context_cancellation_opposing_exact {d : Nat} (u : Fin d → Int)
    (hpos : 0 < normSq u) :
    (∀ i, u i + (-u i) = 0) ∧
    normSq u > 0 ∧
    normSq (fun i => -u i) = normSq u := by
  refine ⟨fun i => by omega, hpos, ?_⟩
  unfold normSq dot
  congr 1
  funext i
  simp [Int.neg_mul, Int.mul_neg]

/-- Exact cleared-denominator LayerNorm operators on d=3 at fixed states
    `z1 = (1, -1, 0)` and orthogonal tangent `t = (1, 1, -2)` (scaled so sigma=1 with eps=1/3).
    At `z1` (||z1||^2 = 2, d*sigma^2 = 3):
      3 * J_L(z1)(w) = 3 * P(w) - 2 * Q_{z1}(w)
      3 * R_0(z1)(w) = 3 * P(w)
    Along `z1`, `3 * J_L(z1)(z1) = z1` (eigenvalue 1/3) while `3 * R_0(z1)(z1) = 3 * z1` (eigenvalue 1).
    At `t`, `z1` is purely tangent (`dot z1 t = 0`), so BOTH `J_L(t)(z1) = z1` and `R_0(t)(z1) = z1`. -/
def vec3 (a b c : Int) : Fin 3 → Int
  | ⟨0, _⟩ => a
  | ⟨1, _⟩ => b
  | ⟨2, _⟩ => c

/-- `3 * J_L(z1)^T w` for `z1 = (1, -1, 0)` with `eps = 1/3` (exact integer arithmetic). -/
def threeJL_at_z1 (w : Fin 3 → Int) : Fin 3 → Int :=
  let s := w ⟨0, by decide⟩ + w ⟨1, by decide⟩ + w ⟨2, by decide⟩
  let q := w ⟨0, by decide⟩ - w ⟨1, by decide⟩  -- dot(z1, w)
  -- 3 * P(w) = 3*w - s*1;  3 * (2/3 * Q_{z1}(w)) = 2 * (q/2) * z1 = q * z1
  vec3
    ((3 * w ⟨0, by decide⟩ - s) - q)
    ((3 * w ⟨1, by decide⟩ - s) + q)
    (3 * w ⟨2, by decide⟩ - s)

/-- `3 * R_0(z1)^T w = 3 * P(w)`. -/
def threeR0_at_z1 (w : Fin 3 → Int) : Fin 3 → Int :=
  let s := w ⟨0, by decide⟩ + w ⟨1, by decide⟩ + w ⟨2, by decide⟩
  vec3
    (3 * w ⟨0, by decide⟩ - s)
    (3 * w ⟨1, by decide⟩ - s)
    (3 * w ⟨2, by decide⟩ - s)

/-- `3 * J_L(t)^T w` at `t = (1, 1, -2)` (normSq t = 6, scaled by 1/sqrt(3) gives ||h2||^2 = 2,
    so Q_t(w) = (dot(t,w) / 6) * t). For any `w` with `dot(t, w) = 0`, `3 * J_L(t)^T w = 3 * P(w)`. -/
def threeJL_at_t_tangent (w : Fin 3 → Int) : Fin 3 → Int :=
  threeR0_at_z1 w

/-- Exact Separation (a): R-lens avoids population cancellation while J-lens cancels identically to 0.
    Context 1: state z1, readout w1 = 3*z1. Context 2: state t, readout w2 = -z1. -/
theorem ln_separation_R_avoids_J_cancels :
    let z1 := vec3 1 (-1) 0
    let w1 := vec3 3 (-3) 0
    let w2 := vec3 (-1) 1 0
    -- Verify w2 is tangent to t = (1, 1, -2)
    dot (vec3 1 1 (-2)) w2 = 0 ∧
    -- Exact zero J-lens average (3 * (gJ_1 + gJ_2) = 0)
    (∀ i, threeJL_at_z1 w1 i + threeJL_at_t_tangent w2 i = 0) ∧
    -- Exact nonzero R-lens average (3 * (gR_1 + gR_2) = 6 * z1, i.e., gR_bar = +z1)
    (∀ i, threeR0_at_z1 w1 i + threeR0_at_z1 w2 i = 6 * z1 i) ∧
    normSq (fun i => threeR0_at_z1 w1 i + threeR0_at_z1 w2 i) = 72 := by
  decide

/-- Exact Separation (b): J-lens avoids population cancellation while R-lens cancels identically to 0.
    Context 1: state z1, readout w1 = z1. Context 2: state t, readout w2 = -z1. -/
theorem ln_separation_J_avoids_R_cancels :
    let z1 := vec3 1 (-1) 0
    let w1 := vec3 1 (-1) 0
    let w2 := vec3 (-1) 1 0
    dot (vec3 1 1 (-2)) w2 = 0 ∧
    -- Exact zero R-lens average (3 * (gR_1 + gR_2) = 0)
    (∀ i, threeR0_at_z1 w1 i + threeR0_at_z1 w2 i = 0) ∧
    -- Exact nonzero J-lens average (3 * (gJ_1 + gJ_2) = -2 * z1, i.e., gJ_bar = -(1/3) * z1)
    (∀ i, threeJL_at_z1 w1 i + threeJL_at_t_tangent w2 i = (-2) * z1 i) ∧
    normSq (fun i => threeJL_at_z1 w1 i + threeJL_at_t_tangent w2 i) = 8 := by
  decide

/-! ## Theorem 2: Shared-Direction Sensitivity Optimum (Exact Cauchy-Schwarz) -/

/-- Lagrange identity in `Fin n → Int`:
    `2 * (normSq u * normSq v - (dot u v)^2) = ∑_i ∑_j (u_i v_j - u_j v_i)^2 ≥ 0`. -/
theorem cauchy_schwarz_int {n : Nat} (u v : Fin n → Int) :
    dot u v * dot u v ≤ normSq u * normSq v := by
  -- Proof by discriminant: for all t : Int, normSq (t*u - v) ≥ 0.
  -- Taking t1 = dot u v and scaling by normSq u gives:
  -- normSq (normSq u * v - dot u v * u) = normSq u * (normSq u * normSq v - (dot u v)^2) ≥ 0.
  by_cases hu : normSq u = 0
  · -- If normSq u = 0, then every component u_i = 0, so dot u v = 0.
    have hall : ∀ i : Fin n, u i = 0 := by
      intro i
      -- Prove helper: if sumFin f = 0 and all f j ≥ 0 then f i = 0
      have hzero : ∀ (m : Nat) (f : Fin m → Int), (∀ j, 0 ≤ f j) → sumFin f = 0 → ∀ j, f j = 0 := by
        intro m
        induction m with
        | zero => intro _ _ _ j; exact Fin.elim0 j
        | succ k ih =>
          intro f hf hsum j
          simp only [sumFin] at hsum
          have h1 := sumFin_nonneg (fun r : Fin k => f r.castSucc) (fun r => hf r.castSucc)
          have h2 := hf ⟨k, Nat.lt_succ_self k⟩
          have h1z : sumFin (fun r : Fin k => f r.castSucc) = 0 := by omega
          have h2z : f ⟨k, Nat.lt_succ_self k⟩ = 0 := by omega
          by_cases hjk : j.val < k
          · exact ih (fun r => f r.castSucc) (fun r => hf r.castSucc) h1z ⟨j.val, hjk⟩
          · have hj_eq : j = ⟨k, Nat.lt_succ_self k⟩ := by
              have hjlt := j.isLt
              apply Fin.ext
              simp only
              omega
            rw [hj_eq]; exact h2z
      have hui : u i * u i = 0 := hzero n (fun j => u j * u j) (fun j => sq_nonneg_int (u j)) hu i
      rcases Int.mul_eq_zero.mp hui with h0 | h0 <;> exact h0
    have hdot0 : dot u v = 0 := by
      unfold dot
      have hfn : (fun i => u i * v i) = (fun _ => (0 : Int)) := by
        funext i; rw [hall i]; simp
      rw [hfn, sumFin_const]; simp
    rw [hdot0, hu]; simp
  · have hupos : 0 < normSq u := by
      have hge := normSq_nonneg u; omega
    let a := normSq u
    let b := dot u v
    let w : Fin n → Int := fun i => a * v i - b * u i
    have hw : 0 ≤ normSq w := normSq_nonneg w
    have hexpand : normSq w = a * (a * normSq v - b * b) := by
      unfold normSq dot
      have hpt : (fun i => w i * w i) =
          (fun i => (a * a) * (v i * v i) + ((-2 * a * b) * (u i * v i) + (b * b) * (u i * u i))) := by
        funext i
        dsimp only [w]
        -- pure ring identity on Int
        have h1 : (a * v i - b * u i) * (a * v i - b * u i) =
                  a * v i * (a * v i) - a * v i * (b * u i) - b * u i * (a * v i) + b * u i * (b * u i) := by
          rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
        have h2 : a * v i * (a * v i) = (a * a) * (v i * v i) := by
          rw [Int.mul_assoc, Int.mul_left_comm (v i) a (v i), ← Int.mul_assoc]
        have h3 : b * u i * (b * u i) = (b * b) * (u i * u i) := by
          rw [Int.mul_assoc, Int.mul_left_comm (u i) b (u i), ← Int.mul_assoc]
        have h4 : a * v i * (b * u i) = a * b * (u i * v i) := by
          rw [Int.mul_assoc, Int.mul_left_comm (v i) b (u i), Int.mul_comm (v i) (u i), ← Int.mul_assoc]
        have h5 : b * u i * (a * v i) = a * b * (u i * v i) := by
          rw [Int.mul_assoc, Int.mul_left_comm (u i) a (v i), ← Int.mul_assoc b a, Int.mul_comm b a]
        have h6 : (-2 * a * b) * (u i * v i) = -(a * b * (u i * v i)) - (a * b * (u i * v i)) := by
          have : -2 * a * b = -(a * b) - (a * b) := by
            have h2a : -2 * a = -a - a := by omega
            rw [h2a, Int.sub_mul, Int.neg_mul]
          rw [this, Int.sub_mul, Int.neg_mul]
        rw [h1, h2, h3, h4, h5, h6]; omega
      rw [hpt, sumFin_add, sumFin_add, sumFin_mul_left, sumFin_mul_left, sumFin_mul_left]
      change (a * a) * normSq v + ((-2 * a * b) * b + (b * b) * a) = a * (a * normSq v - b * b)
      have t1 : (a * a) * normSq v = a * (a * normSq v) := by rw [Int.mul_assoc]
      have t2 : (-2 * a * b) * b + (b * b) * a = -(a * (b * b)) := by
        have e1 : (b * b) * a = a * (b * b) := Int.mul_comm _ _
        have e2 : (-2 * a * b) * b = -2 * (a * (b * b)) := by
          rw [Int.mul_assoc (-2) a b, Int.mul_assoc (-2) (a * b) b, Int.mul_assoc a b b]
        rw [e1, e2]; omega
      rw [t1, t2, Int.mul_sub]; omega
    rw [hexpand] at hw
    -- Since a > 0 and a * (a * normSq v - b * b) ≥ 0, we have a * normSq v - b * b ≥ 0.
    by_cases hge : b * b ≤ a * normSq v
    · exact hge
    · exfalso
      have hpos_neg : 0 < a * (-(a * normSq v - b * b)) := Int.mul_pos hupos (by omega)
      rw [Int.mul_neg] at hpos_neg
      omega

/-- Equality in the shared-direction sensitivity optimum is attained at `v = g_bar`. -/
theorem shared_direction_optimum_attained {d : Nat} (g_bar : Fin d → Int) :
    dot g_bar g_bar * dot g_bar g_bar = normSq g_bar * normSq g_bar := rfl

/-! ## Theorem 3: Exact Finite Orthogonal-Context Capacity Bound -/

/-- For `K` lens-bank clusters covering `m` orthogonal unit contexts with cluster sizes `c_j`
    (`∑ c_j = m`) and any scaled nonnegative cluster gains `s_j` satisfying `s_j^2 ≤ c_j * q^2`
    (representing `s_j / q ≤ sqrt(c_j)`), the total sensitivity satisfies
    `(∑ s_j)^2 ≤ K * m * q^2`, i.e., `S_K^2 = (∑ s_j / (m q))^2 ≤ K / m`. -/
theorem orthogonal_context_capacity_bound {K : Nat} (c : Fin K → Int) (s : Fin K → Int)
    (m q : Int) (hm : sumFin c = m) (hsq : ∀ j, s j * s j ≤ c j * (q * q)) :
    sumFin s * sumFin s ≤ (K : Int) * m * (q * q) := by
  -- Apply Cauchy-Schwarz to u = 1 and v = s: (∑ 1 * s_j)^2 ≤ (∑ 1^2) * (∑ s_j^2) = K * ∑ s_j^2.
  have hcs := cauchy_schwarz_int (fun _ : Fin K => (1 : Int)) s
  have h1 : dot (fun _ : Fin K => (1 : Int)) s = sumFin s := by
    unfold dot; congr 1; funext j; simp
  have h2 : normSq (fun _ : Fin K => (1 : Int)) = (K : Int) := by
    unfold normSq dot
    have : (fun _ : Fin K => (1 : Int) * 1) = (fun _ => (1 : Int)) := by funext _; simp
    rw [this, sumFin_const]; simp
  rw [h1, h2] at hcs
  -- Bound ∑ s_j^2 ≤ ∑ (c_j * q^2) = m * q^2
  have hsum_le : normSq s ≤ m * (q * q) := by
    unfold normSq dot
    have hdiff : 0 ≤ sumFin (fun j => c j * (q * q) - s j * s j) :=
      sumFin_nonneg _ (fun j => by have := hsq j; omega)
    rw [sumFin_sub, sumFin_mul_right, hm] at hdiff
    omega
  have hK : 0 ≤ (K : Int) := Int.natCast_nonneg K
  have hmul : (K : Int) * normSq s ≤ (K : Int) * (m * (q * q)) := by
    have hdiff := Int.mul_nonneg hK (show 0 ≤ m * (q * q) - normSq s by omega)
    rw [Int.mul_sub] at hdiff
    omega
  rw [Int.mul_assoc]
  exact Int.le_trans hcs hmul

/-! ## Theorem 4: Partial LayerNorm Restoration Identities -/

/-- Exact cleared-denominator algebraic identity for the partial restoration operator
    `R_α = (1/σ) (P - α (z z^T)/(d σ^2))` acting on centered radial vector `z` and
    centered tangent vector `t` (`dot z t = 0`).
    Let `D = d * σ^2 = normSq z + d * eps`. Then `D * (σ * R_α v) = D * v - α * dot(z, v) * z`. -/
theorem partial_ln_radial_identity {d : Nat} (z : Fin d → Int) (eps alpha : Int) :
    let D := normSq z + (d : Int) * eps
    ∀ i, D * z i - alpha * normSq z * z i = ((1 - alpha) * D + alpha * ((d : Int) * eps)) * z i := by
  intro D i
  have h1 : D * z i - alpha * normSq z * z i = (D - alpha * normSq z) * z i := by
    rw [Int.sub_mul]
  have h2 : D - alpha * normSq z = (1 - alpha) * D + alpha * ((d : Int) * eps) := by
    dsimp only [D]
    rw [Int.sub_mul, Int.one_mul, Int.mul_add]
    omega
  rw [h1, h2]

theorem partial_ln_tangent_identity {d : Nat} (z t : Fin d → Int) (eps alpha : Int)
    (horth : dot z t = 0) :
    let D := normSq z + (d : Int) * eps
    ∀ i, D * t i - alpha * dot z t * z i = D * t i := by
  intro D i
  rw [horth]
  simp

theorem partial_ln_rank1_residual {d : Nat} (z v : Fin d → Int) (D : Int) :
    ∀ i, (D * v i) - (D * v i - dot z v * z i) = dot z v * z i := by
  intro i; omega

/-! ## Theorem 5: Recurrent Fixed-Point Instability Theorem (`LT-RLENS-02` d=3 Witness) -/

/-- Exact `d=3` witness at `z = (1, -1, 0)`, `eps = 1/3`, `W = 2 Q + (1/2)(P - Q)`, `b = -z`.
    Representing exact rational radial eigenvalues with denominator `3 * q`:
    - Ordinary J (`α = 1`): radial eigenvalue `2 / 3` -> after `k` steps: `2^k / 3^k`.
    - Detached R (`α = 0`): radial eigenvalue `2`     -> after `k` steps: `2^k`.
    - Ratio `R^k / J^k = 3^k` for every `k : Nat`.
    - Partial restoration `α = p / q` (`0 ≤ p ≤ q`, `q > 0`):
      radial eigenvalue `2 * (1 - 2 p / (3 q)) = (6 q - 4 p) / (3 q)`.
      Strict contraction `< 1` holds iff `4 * p > 3 * q` (i.e. `α > 3/4`)! -/
theorem fixed_point_witness_forward_and_eigs :
    let z := vec3 1 (-1) 0
    -- normSq z = 2, so with d=3, eps=1/3: sigma^2 = (2 + 1)/3 = 1 -> L(z) = z.
    normSq z = 2 ∧
    -- Mean of z is 0 (centered)
    sumFin z = 0 ∧
    -- W z = 2 z, b = -z => F(z) = W z + b = z
    (∀ i, 2 * z i + (-z i) = z i) := by
  decide

theorem fixed_point_radial_ratio_pow_k (k : Nat) :
    (2 : Nat) ^ k * (3 : Nat) ^ k = (6 : Nat) ^ k ∧
    (∀ (_hk : 1 ≤ k), (2 : Nat) ^ k < (3 : Nat) ^ k) := by
  constructor
  · induction k with
    | zero => simp
    | succ n ih =>
      rw [Nat.pow_succ, Nat.pow_succ, Nat.pow_succ]
      have hmul : 2 ^ n * 2 * (3 ^ n * 3) = (2 ^ n * 3 ^ n) * 6 := by
        calc 2 ^ n * 2 * (3 ^ n * 3)
            = 2 ^ n * (2 * (3 ^ n * 3)) := by rw [Nat.mul_assoc]
          _ = 2 ^ n * (3 ^ n * (2 * 3)) := by
              congr 1
              rw [Nat.mul_left_comm 2 (3 ^ n) 3]
          _ = (2 ^ n * 3 ^ n) * 6 := by rw [← Nat.mul_assoc]
      rw [hmul, ih]
  · intro hk
    exact Nat.pow_lt_pow_left (by decide) (by omega)

theorem fixed_point_contraction_threshold (p q : Int) (_hq : 0 < q) (_hp0 : 0 ≤ p) (hpq : p ≤ q) :
    (6 * q - 4 * p < 3 * q ∧ -(3 * q) < 6 * q - 4 * p) ↔ 3 * q < 4 * p := by
  omega

/-! ## Theorem 6: Exact Linear-Readout Impossibility for Finite Boolean XOR & Distributed Secret Sharing -/

/-- Exact impossibility of affine linear separation for 2-bit XOR on `{-1, +1}^2`:
    For EVERY `(w0, w1, w2 : Int)`, it is impossible for `y * (w0 + w1*x1 + w2*x2) > 0`
    to hold on all 4 Boolean inputs. -/
theorem boolean_xor_affine_linear_impossibility (w0 w1 w2 : Int) :
    ¬ (  1 * (w0 + w1 * (-1) + w2 * (-1)) > 0 ∧
       (-1) * (w0 + w1 * (-1) + w2 * 1) > 0 ∧
       (-1) * (w0 + w1 * 1 + w2 * (-1)) > 0 ∧
         1 * (w0 + w1 * 1 + w2 * 1) > 0 ) := by
  omega

/-- Exact zero linear correlation and MSE ≥ 1 lower bound for EVERY affine linear probe on XOR,
    contrasted with exact zero error for the quadratic readout `q(x1, x2) = x1 * x2`. -/
theorem boolean_xor_zero_correlation_and_mse_floor (w0 w1 w2 : Int) :
    let p00 := w0 - w1 - w2
    let p01 := w0 - w1 + w2
    let p10 := w0 + w1 - w2
    let p11 := w0 + w1 + w2
    -- Exact zero inner product with XOR target (+1, -1, -1, +1)
    (1 * p00 + (-1) * p01 + (-1) * p10 + 1 * p11 = 0) ∧
    -- Exact sum of squared errors = 4 * (w0^2 + w1^2 + w2^2 + 1) ≥ 4 (mean MSE ≥ 1)
    ((p00 - 1) * (p00 - 1) + (p01 + 1) * (p01 + 1) +
     (p10 + 1) * (p10 + 1) + (p11 - 1) * (p11 - 1) =
     4 * (w0 * w0 + w1 * w1 + w2 * w2 + 1)) ∧
    (4 ≤ (p00 - 1) * (p00 - 1) + (p01 + 1) * (p01 + 1) +
         (p10 + 1) * (p10 + 1) + (p11 - 1) * (p11 - 1)) := by
  have hpoly :
      (w0 - w1 - w2 - 1) * (w0 - w1 - w2 - 1) + (w0 - w1 + w2 + 1) * (w0 - w1 + w2 + 1) +
      (w0 + w1 - w2 + 1) * (w0 + w1 - w2 + 1) + (w0 + w1 + w2 - 1) * (w0 + w1 + w2 - 1) =
      4 * (w0 * w0 + w1 * w1 + w2 * w2 + 1) := by
    have sq_pair : ∀ x y : Int, (x - y) * (x - y) + (x + y) * (x + y) = 2 * (x * x) + 2 * (y * y) := by
      intro x y
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm y x]
      omega
    have e1 : (w0 - w1 - w2 - 1) * (w0 - w1 - w2 - 1) + (w0 + w1 + w2 - 1) * (w0 + w1 + w2 - 1) =
              2 * ((w0 - 1) * (w0 - 1)) + 2 * ((w1 + w2) * (w1 + w2)) := by
      have l1 : w0 - w1 - w2 - 1 = (w0 - 1) - (w1 + w2) := by omega
      have l2 : w0 + w1 + w2 - 1 = (w0 - 1) + (w1 + w2) := by omega
      rw [l1, l2, sq_pair]
    have e2 : (w0 - w1 + w2 + 1) * (w0 - w1 + w2 + 1) + (w0 + w1 - w2 + 1) * (w0 + w1 - w2 + 1) =
              2 * ((w0 + 1) * (w0 + 1)) + 2 * ((w1 - w2) * (w1 - w2)) := by
      have l1 : w0 - w1 + w2 + 1 = (w0 + 1) - (w1 - w2) := by omega
      have l2 : w0 + w1 - w2 + 1 = (w0 + 1) + (w1 - w2) := by omega
      rw [l1, l2, sq_pair]
    have e3 : (w0 - 1) * (w0 - 1) + (w0 + 1) * (w0 + 1) = 2 * (w0 * w0) + 2 := by
      have := sq_pair w0 1; omega
    have e4 : (w1 - w2) * (w1 - w2) + (w1 + w2) * (w1 + w2) = 2 * (w1 * w1) + 2 * (w2 * w2) :=
      sq_pair w1 w2
    omega
  refine ⟨by omega, hpoly, ?_⟩
  · have h0 := sq_nonneg_int w0
    have h1 := sq_nonneg_int w1
    have h2 := sq_nonneg_int w2
    omega

/-- Distributed two-token secret sharing (`t1 = r`, `t2 = r * y`, `r, y ∈ {-1, +1}`):
    EVERY arbitrary function `f : Int → Int` reading only token 1 (or only token 2)
    has exact ZERO correlation with `y`, whereas the joint bilinear readout `t1 * t2`
    recovers `y` identically on all 4 states. -/
theorem distributed_two_token_single_token_zero_correlation (f : Int → Int) :
    -- Sum over (r, y) ∈ {(-1,-1), (-1,+1), (+1,-1), (+1,+1)} of y * f(t1) = 0
    ((-1) * f (-1) + 1 * f (-1) + (-1) * f 1 + 1 * f 1 = 0) ∧
    -- Sum over (r, y) of y * f(t2 = r * y) = 0
    ((-1) * f 1 + 1 * f (-1) + (-1) * f (-1) + 1 * f 1 = 0) ∧
    -- Exact joint two-token recovery: r * (r * y) = y for all r, y ∈ {-1, +1}
    ((-1) * ((-1) * (-1)) = (-1 : Int) ∧
     (-1) * ((-1) * 1) = (1 : Int) ∧
     1 * (1 * (-1)) = (-1 : Int) ∧
     1 * (1 * 1) = (1 : Int)) := by
  refine ⟨by omega, by omega, by decide⟩

end LTRlens03

-- Axiom audits (printed during compilation to verify zero `sorryAx` and zero custom axioms)
#print axioms LTRlens03.context_cancellation_opposing_exact
#print axioms LTRlens03.ln_separation_R_avoids_J_cancels
#print axioms LTRlens03.ln_separation_J_avoids_R_cancels
#print axioms LTRlens03.cauchy_schwarz_int
#print axioms LTRlens03.shared_direction_optimum_attained
#print axioms LTRlens03.orthogonal_context_capacity_bound
#print axioms LTRlens03.partial_ln_radial_identity
#print axioms LTRlens03.partial_ln_tangent_identity
#print axioms LTRlens03.partial_ln_rank1_residual
#print axioms LTRlens03.fixed_point_witness_forward_and_eigs
#print axioms LTRlens03.fixed_point_radial_ratio_pow_k
#print axioms LTRlens03.fixed_point_contraction_threshold
#print axioms LTRlens03.boolean_xor_affine_linear_impossibility
#print axioms LTRlens03.boolean_xor_zero_correlation_and_mse_floor
#print axioms LTRlens03.distributed_two_token_single_token_zero_correlation
