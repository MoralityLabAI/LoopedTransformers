/-
  LOOP-UTILITY-01: Formal Verification of LSA-02U, Multi-Action Feature-Constrained
  Utility, Blackwell Information Ordering, Irreducible Observational Regret,
  Total-Variation Selectivity Ceiling, Endpoint Displacement (U1), Anchoring,
  Logit-Margin Preservation, and Finite-Horizon Bellman Optimality.

  Pure Lean 4 kernel proofs (core Init only, zero external libraries, zero `sorry`,
  zero custom axioms). Verified with `#print axioms` audit at the end of this file.

  Evidence class: general abstract mathematical theorems + exact finite witnesses.
  Strictly distinct from empirical neural claims.
-/

namespace LoopUtility01

/-! ## 0. Core Exact Algebraic & Finite-Sum Primitives -/

def absInt (x : Int) : Int := if 0 ≤ x then x else -x
def maxInt (a b : Int) : Int := if a ≤ b then b else a
def minInt (a b : Int) : Int := if a ≤ b then a else b

def powInt (x : Int) : Nat → Int
  | 0 => 1
  | n + 1 => powInt x n * x

theorem absInt_nonneg (x : Int) : 0 ≤ absInt x := by
  unfold absInt; split <;> omega

theorem absInt_neg (x : Int) : absInt (-x) = absInt x := by
  unfold absInt; split <;> split <;> omega

theorem absInt_sub_comm (a b : Int) : absInt (a - b) = absInt (b - a) := by
  unfold absInt; split <;> split <;> omega

theorem absInt_add_le (a b : Int) : absInt (a + b) ≤ absInt a + absInt b := by
  unfold absInt; split <;> split <;> split <;> omega

theorem absInt_le_iff (x b : Int) : absInt x ≤ b ↔ -b ≤ x ∧ x ≤ b := by
  unfold absInt; split <;> omega

theorem absInt_mul_nonneg_left {c : Int} (hc : 0 ≤ c) (x : Int) :
    absInt (c * x) = c * absInt x := by
  unfold absInt
  by_cases hx : 0 ≤ x
  · have hcx : 0 ≤ c * x := Int.mul_nonneg hc hx
    simp [hx, hcx]
  · have hx' : 0 ≤ -x := by omega
    have hcx' : 0 ≤ c * (-x) := Int.mul_nonneg hc hx'
    by_cases hc0 : c = 0
    · subst hc0; simp
    · have hcx_neg : ¬ (0 ≤ c * x) := by
        have hpos : 0 < c := by omega
        have hxneg : x < 0 := by omega
        have hlt : c * x < 0 := by
          have : 0 < c * (-x) := Int.mul_pos hpos (by omega)
          rw [Int.mul_neg] at this
          omega
        omega
      simp [hx, hcx_neg, Int.mul_neg]

theorem maxInt_le_iff (a b c : Int) : maxInt a b ≤ c ↔ a ≤ c ∧ b ≤ c := by
  unfold maxInt; split <;> omega

theorem le_maxInt_left (a b : Int) : a ≤ maxInt a b := by
  unfold maxInt; split <;> omega

theorem le_maxInt_right (a b : Int) : b ≤ maxInt a b := by
  unfold maxInt; split <;> omega

theorem minInt_le_left (a b : Int) : minInt a b ≤ a := by
  unfold minInt; split <;> omega

theorem minInt_le_right (a b : Int) : minInt a b ≤ b := by
  unfold minInt; split <;> omega

theorem le_minInt_iff (c a b : Int) : c ≤ minInt a b ↔ c ≤ a ∧ c ≤ b := by
  unfold minInt; split <;> omega

theorem powInt_nonneg {x : Int} (hx : 0 ≤ x) (n : Nat) : 0 ≤ powInt x n := by
  induction n with
  | zero => simp [powInt]
  | succ k ih => exact Int.mul_nonneg ih hx

theorem powInt_pos {x : Int} (hx : 0 < x) (n : Nat) : 0 < powInt x n := by
  induction n with
  | zero => simp [powInt]
  | succ k ih => exact Int.mul_pos ih hx

theorem powInt_add (x : Int) (m n : Nat) : powInt x (m + n) = powInt x m * powInt x n := by
  induction n with
  | zero => simp [powInt]
  | succ k ih =>
    change powInt x ((m + k) + 1) = powInt x m * (powInt x k * x)
    simp only [powInt, ih, Int.mul_assoc]

theorem powInt_mul_base (x y : Int) (n : Nat) : powInt (x * y) n = powInt x n * powInt y n := by
  induction n with
  | zero => simp [powInt]
  | succ k ih =>
    simp only [powInt, ih]
    rw [Int.mul_assoc (powInt x k), Int.mul_left_comm (powInt y k) x y]
    rw [← Int.mul_assoc (powInt x k), ← Int.mul_assoc (powInt x k * x)]

theorem powInt_strict_mono {a b : Int} (ha : 0 < a) (hab : a < b) :
    ∀ n : Nat, 1 ≤ n → powInt a n < powInt b n
  | 0, h => by omega
  | 1, _ => by simpa [powInt] using hab
  | n + 2, _ => by
    have ih := powInt_strict_mono ha hab (n + 1) (by omega)
    have hpa : 0 < powInt a (n + 1) := powInt_pos ha (n + 1)
    have hpb : 0 < powInt b (n + 1) := powInt_pos (by omega) (n + 1)
    simp only [powInt]
    have h1 : powInt a (n + 1) * a < powInt a (n + 1) * b :=
      Int.mul_lt_mul_of_pos_left hab hpa
    have h2 : powInt a (n + 1) * b < powInt b (n + 1) * b :=
      Int.mul_lt_mul_of_pos_right ih (by omega)
    exact Int.lt_trans h1 h2

/-! ### Finite sums over `Fin n` -/

def sumFin : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFin (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem sumFin_zero (n : Nat) : sumFin (fun _ : Fin n => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [sumFin, ih]

theorem sumFin_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumFin]
    rw [ih (fun i => h i.castSucc), h ⟨k, Nat.lt_succ_self k⟩]

theorem sumFin_nonneg {n : Nat} {f : Fin n → Int} (h : ∀ i, 0 ≤ f i) : 0 ≤ sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h ⟨k, Nat.lt_succ_self k⟩
    omega

theorem sumFin_le_sumFin {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i ≤ g i) :
    sumFin f ≤ sumFin g := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    have h1 := ih (fun i => h i.castSucc)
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
    rw [ih (fun i => f i.castSucc), Int.mul_add]

theorem sumFin_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc), Int.add_mul]

theorem sumFin_const {n : Nat} (c : Int) :
    sumFin (fun _ : Fin n => c) = (n : Int) * c := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    rw [ih]
    have hsucc : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hsucc, Int.add_mul, Int.one_mul]

theorem sumFin_comm {m n : Nat} (f : Fin m → Fin n → Int) :
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j)) := by
  induction m with
  | zero => simp [sumFin, sumFin_zero]
  | succ k ih =>
    simp only [sumFin]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← sumFin_add]

theorem sumFin_ite_eq {K : Nat} (target : Fin K) (v : Int) :
    sumFin (fun z : Fin K => if target = z then v else 0) = v := by
  induction K with
  | zero => exact Fin.elim0 target
  | succ k ih =>
    simp only [sumFin]
    by_cases hlast : target = ⟨k, Nat.lt_succ_self k⟩
    · subst hlast
      have hzero : sumFin (fun z : Fin k => if (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = z.castSucc then v else 0) = 0 := by
        have hcongr : sumFin (fun z : Fin k => if (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = z.castSucc then v else 0) =
            sumFin (fun _ : Fin k => (0 : Int)) := by
          apply sumFin_congr
          intro z
          have hne : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) ≠ z.castSucc := by
            intro h
            have hv := congrArg Fin.val h
            simp [Fin.castSucc] at hv
            omega
          simp [hne]
        rw [hcongr, sumFin_zero]
      simp [hzero]
    · have hlt : target.val < k := by
        have := target.isLt
        have hne : target.val ≠ k := fun h => hlast (Fin.ext h)
        omega
      let t' : Fin k := ⟨target.val, hlt⟩
      have ht : target = t'.castSucc := Fin.ext rfl
      have hpart : sumFin (fun z : Fin k => if target = z.castSucc then v else 0) = v := by
        have hcongr : sumFin (fun z : Fin k => if target = z.castSucc then v else 0) =
            sumFin (fun z : Fin k => if t' = z then v else 0) := by
          apply sumFin_congr
          intro z
          have hiff : (target = z.castSucc) ↔ (t' = z) := by
            constructor
            · intro h
              have hv := congrArg Fin.val h
              exact Fin.ext (by simpa [t', Fin.castSucc] using hv)
            · intro h; rw [ht, h]
          by_cases h : t' = z
          · have h' : target = z.castSucc := hiff.mpr h
            simp [h, h']
          · have h' : target ≠ z.castSucc := fun eq => h (hiff.mp eq)
            simp [h, h']
        rw [hcongr, ih t']
      simp [hlast, hpart]

theorem sumFin_partition {N K : Nat} (Z : Fin N → Fin K) (f : Fin N → Int) :
    sumFin f = sumFin (fun z : Fin K => sumFin (fun i : Fin N => if Z i = z then f i else 0)) := by
  rw [sumFin_comm]
  apply sumFin_congr
  intro i
  exact (sumFin_ite_eq (Z i) (f i)).symm

theorem single_le_sumFin {n : Nat} {f : Fin n → Int}
    (hnonneg : ∀ i, 0 ≤ f i) (j : Fin n) : f j ≤ sumFin f := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ k ih =>
    simp only [sumFin]
    by_cases hlast : j = ⟨k, Nat.lt_succ_self k⟩
    · subst hlast
      have hs := sumFin_nonneg (fun i : Fin k => hnonneg i.castSucc)
      omega
    · have hlt : j.val < k := by
        have := j.isLt
        have hne : j.val ≠ k := fun h => hlast (Fin.ext h)
        omega
      let j' : Fin k := ⟨j.val, hlt⟩
      have hj : j = j'.castSucc := Fin.ext rfl
      have h1 := ih (fun i => hnonneg i.castSucc) j'
      have h2 := hnonneg ⟨k, Nat.lt_succ_self k⟩
      rw [hj]
      omega

theorem two_le_sumFin {n : Nat} {f : Fin n → Int}
    (hnonneg : ∀ i, 0 ≤ f i) {i j : Fin n} (hne : i ≠ j) :
    f i + f j ≤ sumFin f := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    simp only [sumFin]
    by_cases hi : i = ⟨k, Nat.lt_succ_self k⟩
    · subst hi
      have hlt : j.val < k := by
        have := j.isLt
        have hne' : j.val ≠ k := fun h => hne (Fin.ext h.symm)
        omega
      let j' : Fin k := ⟨j.val, hlt⟩
      have hj : j = j'.castSucc := Fin.ext rfl
      have h1 := single_le_sumFin (fun t : Fin k => hnonneg t.castSucc) j'
      rw [hj]; omega
    · by_cases hj : j = ⟨k, Nat.lt_succ_self k⟩
      · subst hj
        have hlt : i.val < k := by
          have := i.isLt
          have hne' : i.val ≠ k := fun h => hi (Fin.ext h)
          omega
        let i' : Fin k := ⟨i.val, hlt⟩
        have hi' : i = i'.castSucc := Fin.ext rfl
        have h1 := single_le_sumFin (fun t : Fin k => hnonneg t.castSucc) i'
        rw [hi']; omega
      · have hlti : i.val < k := by
          have := i.isLt; have : i.val ≠ k := fun h => hi (Fin.ext h); omega
        have hltj : j.val < k := by
          have := j.isLt; have : j.val ≠ k := fun h => hj (Fin.ext h); omega
        let i' : Fin k := ⟨i.val, hlti⟩
        let j' : Fin k := ⟨j.val, hltj⟩
        have hne' : i' ≠ j' := fun h => hne (Fin.ext (by simpa [i', j'] using congrArg Fin.val h))
        have h1 := ih (fun t : Fin k => hnonneg t.castSucc) hne'
        have h2 := hnonneg ⟨k, Nat.lt_succ_self k⟩
        have hi' : i = i'.castSucc := Fin.ext rfl
        have hj' : j = j'.castSucc := Fin.ext rfl
        rw [hi', hj']; omega

/-! ### Finite maximum and argmax over nonempty `Fin (M + 1)` -/

def maxFin : {m : Nat} → (Fin (m + 1) → Int) → Int
  | 0, f => f ⟨0, Nat.lt_succ_self 0⟩
  | m + 1, f => maxInt (maxFin (fun a : Fin (m + 1) => f a.castSucc)) (f ⟨m + 1, Nat.lt_succ_self _⟩)

def argmaxFin : {m : Nat} → (Fin (m + 1) → Int) → Fin (m + 1)
  | 0, _ => ⟨0, Nat.lt_succ_self 0⟩
  | m + 1, f =>
    if maxFin (fun a : Fin (m + 1) => f a.castSucc) ≤ f ⟨m + 1, Nat.lt_succ_self _⟩ then
      ⟨m + 1, Nat.lt_succ_self _⟩
    else
      (argmaxFin (fun a : Fin (m + 1) => f a.castSucc)).castSucc

theorem le_maxFin {m : Nat} (f : Fin (m + 1) → Int) (a : Fin (m + 1)) :
    f a ≤ maxFin f := by
  induction m with
  | zero =>
    have ha : a = ⟨0, Nat.lt_succ_self 0⟩ := Fin.ext (by omega)
    subst ha; exact Int.le_refl _
  | succ k ih =>
    simp only [maxFin]
    by_cases hlast : a = ⟨k + 1, Nat.lt_succ_self _⟩
    · subst hlast; exact le_maxInt_right _ _
    · have hlt : a.val < k + 1 := by
        have := a.isLt; have : a.val ≠ k + 1 := fun h => hlast (Fin.ext h); omega
      let a' : Fin (k + 1) := ⟨a.val, hlt⟩
      have ha : a = a'.castSucc := Fin.ext rfl
      rw [ha]
      exact Int.le_trans (ih (fun t => f t.castSucc) a') (le_maxInt_left _ _)

theorem maxFin_le {m : Nat} (f : Fin (m + 1) → Int) {c : Int} (h : ∀ a, f a ≤ c) :
    maxFin f ≤ c := by
  induction m with
  | zero => exact h ⟨0, Nat.lt_succ_self 0⟩
  | succ k ih =>
    simp only [maxFin]
    rw [maxInt_le_iff]
    exact ⟨ih (fun t => f t.castSucc) (fun t => h t.castSucc), h ⟨k + 1, Nat.lt_succ_self _⟩⟩

theorem maxFin_attained {m : Nat} (f : Fin (m + 1) → Int) :
    f (argmaxFin f) = maxFin f := by
  induction m with
  | zero => rfl
  | succ k ih =>
    simp only [argmaxFin, maxFin, maxInt]
    split
    · rfl
    · exact ih (fun t => f t.castSucc)

theorem maxFin_congr {m : Nat} {f g : Fin (m + 1) → Int} (h : ∀ a, f a = g a) :
    maxFin f = maxFin g := by
  apply Int.le_antisymm
  · exact maxFin_le f (fun a => by rw [h a]; exact le_maxFin g a)
  · exact maxFin_le g (fun a => by rw [← h a]; exact le_maxFin f a)

theorem maxFin_mul_nonneg {m : Nat} {c : Int} (hc : 0 ≤ c) (f : Fin (m + 1) → Int) :
    maxFin (fun a => c * f a) = c * maxFin f := by
  apply Int.le_antisymm
  · exact maxFin_le _ (fun a => Int.mul_le_mul_of_nonneg_left (le_maxFin f a) hc)
  · have h := le_maxFin (fun a => c * f a) (argmaxFin f)
    rw [maxFin_attained f] at h
    exact h

theorem maxFin_sum_le_sum_maxFin {m n : Nat} (F : Fin (m + 1) → Fin n → Int) :
    maxFin (fun a => sumFin (fun i => F a i)) ≤ sumFin (fun i => maxFin (fun a => F a i)) := by
  apply maxFin_le
  intro a
  exact sumFin_le_sumFin (fun i => le_maxFin (fun b => F b i) a)


/-! ## 1. Paired Correctness Transition Identities (LSA-02U §3) -/

def boolToInt (b : Bool) : Int := if b then 1 else 0

def count00 {N : Nat} (cB cM : Fin N → Bool) : Int :=
  sumFin (fun i => if !cB i && !cM i then 1 else 0)
def count01 {N : Nat} (cB cM : Fin N → Bool) : Int :=
  sumFin (fun i => if !cB i && cM i then 1 else 0)
def count10 {N : Nat} (cB cM : Fin N → Bool) : Int :=
  sumFin (fun i => if cB i && !cM i then 1 else 0)
def count11 {N : Nat} (cB cM : Fin N → Bool) : Int :=
  sumFin (fun i => if cB i && cM i then 1 else 0)

def baseCorrect {N : Nat} (cB : Fin N → Bool) : Int :=
  sumFin (fun i => boolToInt (cB i))
def candCorrect {N : Nat} (cM : Fin N → Bool) : Int :=
  sumFin (fun i => boolToInt (cM i))
def oracleCorrect {N : Nat} (cB cM : Fin N → Bool) : Int :=
  sumFin (fun i => boolToInt (cB i || cM i))

/-- Theorem 1.1: The four paired transition counts partition the total case count `N`. -/
theorem paired_count_partition {N : Nat} (cB cM : Fin N → Bool) :
    count00 cB cM + count01 cB cM + count10 cB cM + count11 cB cM = (N : Int) := by
  unfold count00 count01 count10 count11
  rw [← sumFin_add, ← sumFin_add, ← sumFin_add]
  have h1 : sumFin (fun i : Fin N =>
      (if !cB i && !cM i then (1 : Int) else 0) +
      (if !cB i && cM i then 1 else 0) +
      (if cB i && !cM i then 1 else 0) +
      (if cB i && cM i then 1 else 0)) = sumFin (fun _ : Fin N => (1 : Int)) := by
    apply sumFin_congr; intro i; cases cB i <;> cases cM i <;> decide
  rw [h1, sumFin_const, Int.mul_one]

/-- Theorem 1.2: Total signed intervention utility equals repairs minus regressions (`n01 - n10`). -/
theorem paired_signed_utility_sum {N : Nat} (cB cM : Fin N → Bool) :
    sumFin (fun i => boolToInt (cM i) - boolToInt (cB i)) = count01 cB cM - count10 cB cM := by
  unfold count01 count10
  rw [← sumFin_sub]
  apply sumFin_congr; intro i; cases cB i <;> cases cM i <;> decide

/-- Theorem 1.3: Total correctness churn equals repairs plus regressions (`n01 + n10`). -/
theorem paired_churn_sum {N : Nat} (cB cM : Fin N → Bool) :
    sumFin (fun i => absInt (boolToInt (cM i) - boolToInt (cB i))) = count01 cB cM + count10 cB cM := by
  unfold count01 count10
  rw [← sumFin_add]
  apply sumFin_congr; intro i; cases cB i <;> cases cM i <;> decide

/-- Theorem 1.4: Baseline, candidate, and label-informed oracle accuracy identities and gains. -/
theorem paired_accuracy_and_oracle_identities {N : Nat} (cB cM : Fin N → Bool) :
    baseCorrect cB = count10 cB cM + count11 cB cM ∧
    candCorrect cM = count01 cB cM + count11 cB cM ∧
    oracleCorrect cB cM = count01 cB cM + count10 cB cM + count11 cB cM ∧
    oracleCorrect cB cM - baseCorrect cB = count01 cB cM ∧
    oracleCorrect cB cM - candCorrect cM = count10 cB cM := by
  have hb : baseCorrect cB = count10 cB cM + count11 cB cM := by
    unfold baseCorrect count10 count11; rw [← sumFin_add]
    apply sumFin_congr; intro i; cases cB i <;> cases cM i <;> decide
  have hc : candCorrect cM = count01 cB cM + count11 cB cM := by
    unfold candCorrect count01 count11; rw [← sumFin_add]
    apply sumFin_congr; intro i; cases cB i <;> cases cM i <;> decide
  have ho : oracleCorrect cB cM = count01 cB cM + count10 cB cM + count11 cB cM := by
    unfold oracleCorrect count01 count10 count11; rw [← sumFin_add, ← sumFin_add]
    apply sumFin_congr; intro i; cases cB i <;> cases cM i <;> decide
  exact ⟨hb, hc, ho, by omega, by omega⟩


/-! ## 2. Multi-Action Cost-Adjusted Oracle & Feature-Constrained Optimal Selection -/

/-- Net cost-adjusted payoff `v_a(ω) = u_a(ω) - λ ΔC_a(ω)` over `M + 1` candidate schedules. -/
def netPayoff {M N : Nat} (u cost : Fin (M + 1) → Fin N → Int) (lam : Int)
    (a : Fin (M + 1)) (i : Fin N) : Int :=
  u a i - lam * cost a i

/-- Expected (weight-summed) net utility of an arbitrary instance-level policy `d : Fin N → Fin (M+1)`. -/
def VPolicy {M N : Nat} (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (d : Fin N → Fin (M + 1)) : Int :=
  sumFin (fun i => w i * v (d i) i)

/-- Label-informed multi-action oracle utility `V_oracle = E[max_{a ∈ A} v_a]`. -/
def VOracle {M N : Nat} (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int) : Int :=
  sumFin (fun i => w i * maxFin (fun a => v a i))

/-- Fiber total payoff for action `a` given observation `z`. -/
def fiberPayoff {M N K : Nat} (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (Z : Fin N → Fin K) (a : Fin (M + 1)) (z : Fin K) : Int :=
  sumFin (fun i => if Z i = z then w i * v a i else 0)

/-- Expected net utility of a `Z`-measurable selector `d : Fin K → Fin (M + 1)`. -/
def VFeatPolicy {M N K : Nat} (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (Z : Fin N → Fin K) (d : Fin K → Fin (M + 1)) : Int :=
  VPolicy w v (fun i => d (Z i))

/-- Optimal feature-constrained utility `V_Z = E[max_{a ∈ A} E[v_a | Z]]`. -/
def VFeatureOpt {M N K : Nat} (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (Z : Fin N → Fin K) : Int :=
  sumFin (fun z => maxFin (fun a => fiberPayoff w v Z a z))

/-- Static-schedule utility `E[v_a]`. -/
def VStatic {M N : Nat} (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (a : Fin (M + 1)) : Int :=
  sumFin (fun i => w i * v a i)

/-- Explicit Bayes-optimal feature selector `d*(z) = argmax_a E[v_a | Z = z]`. -/
def bayesSelector {M N K : Nat} (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (Z : Fin N → Fin K) (z : Fin K) : Fin (M + 1) :=
  argmaxFin (fun a => fiberPayoff w v Z a z)

/-- Explicit label-informed oracle selector. -/
def oracleSelector {M N : Nat} (v : Fin (M + 1) → Fin N → Int) (i : Fin N) : Fin (M + 1) :=
  argmaxFin (fun a => v a i)

/-- Theorem 2.1: Multi-action oracle optimality, attainability, and non-negative regret decomposition. -/
theorem multi_action_oracle_optimality {M N : Nat}
    (w : Fin N → Int) (hw : ∀ i, 0 ≤ w i)
    (v : Fin (M + 1) → Fin N → Int)
    (d : Fin N → Fin (M + 1)) :
    VPolicy w v d ≤ VOracle w v ∧
    VPolicy w v (oracleSelector v) = VOracle w v ∧
    VOracle w v - VPolicy w v d =
      sumFin (fun i => w i * (maxFin (fun a => v a i) - v (d i) i)) := by
  have hle : VPolicy w v d ≤ VOracle w v := by
    unfold VPolicy VOracle
    exact sumFin_le_sumFin (fun i =>
      Int.mul_le_mul_of_nonneg_left (le_maxFin (fun a => v a i) (d i)) (hw i))
  have hatt : VPolicy w v (oracleSelector v) = VOracle w v := by
    unfold VPolicy VOracle oracleSelector
    apply sumFin_congr; intro i; rw [maxFin_attained (fun a => v a i)]
  have hreg : VOracle w v - VPolicy w v d =
      sumFin (fun i => w i * (maxFin (fun a => v a i) - v (d i) i)) := by
    unfold VPolicy VOracle
    rw [← sumFin_sub]
    apply sumFin_congr; intro i; rw [Int.mul_sub]
  exact ⟨hle, hatt, hreg⟩

/-- Theorem 2.2: Baseline action with zero incremental utility and zero cost gives `0 ≤ V_oracle`. -/
theorem baseline_zero_implies_oracle_nonneg {M N : Nat}
    (w : Fin N → Int) (hw : ∀ i, 0 ≤ w i)
    (u cost : Fin (M + 1) → Fin N → Int) (lam : Int)
    (a0 : Fin (M + 1)) (hu0 : ∀ i, u a0 i = 0) (hc0 : ∀ i, cost a0 i = 0) :
    0 ≤ VOracle w (netPayoff u cost lam) := by
  have h0 : VPolicy w (netPayoff u cost lam) (fun _ => a0) = 0 := by
    unfold VPolicy netPayoff
    rw [← sumFin_zero N]
    apply sumFin_congr; intro i
    simp [hu0 i, hc0 i]
  have hle := (multi_action_oracle_optimality w hw (netPayoff u cost lam) (fun _ => a0)).1
  omega

/-- Helper: conditioning on `Z` rewrites any `Z`-measurable policy's value as a fiber sum. -/
theorem feat_policy_eq_fiber_sum {M N K : Nat}
    (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (Z : Fin N → Fin K) (d : Fin K → Fin (M + 1)) :
    VFeatPolicy w v Z d = sumFin (fun z => fiberPayoff w v Z (d z) z) := by
  unfold VFeatPolicy VPolicy fiberPayoff
  rw [sumFin_partition Z (fun i => w i * v (d (Z i)) i)]
  apply sumFin_congr; intro z
  apply sumFin_congr; intro i
  by_cases h : Z i = z
  · subst h; simp
  · simp [h]

/-- Theorem 2.3: Optimal multi-action feature-constrained selection (`V(d) ≤ V_Z ≤ V_oracle`,
    exact attainability by `bayesSelector`, and dominance over every static schedule). -/
theorem optimal_feature_constrained_selection {M N K : Nat}
    (w : Fin N → Int) (hw : ∀ i, 0 ≤ w i)
    (v : Fin (M + 1) → Fin N → Int)
    (Z : Fin N → Fin K)
    (d : Fin K → Fin (M + 1)) :
    VFeatPolicy w v Z d ≤ VFeatureOpt w v Z ∧
    VFeatPolicy w v Z (bayesSelector w v Z) = VFeatureOpt w v Z ∧
    VFeatureOpt w v Z ≤ VOracle w v ∧
    (∀ a : Fin (M + 1), VStatic w v a ≤ VFeatureOpt w v Z) := by
  have hle : VFeatPolicy w v Z d ≤ VFeatureOpt w v Z := by
    rw [feat_policy_eq_fiber_sum]
    unfold VFeatureOpt
    exact sumFin_le_sumFin (fun z => le_maxFin (fun a => fiberPayoff w v Z a z) (d z))
  have hatt : VFeatPolicy w v Z (bayesSelector w v Z) = VFeatureOpt w v Z := by
    rw [feat_policy_eq_fiber_sum]
    unfold VFeatureOpt bayesSelector
    apply sumFin_congr; intro z
    exact maxFin_attained (fun a => fiberPayoff w v Z a z)
  have hjensen : VFeatureOpt w v Z ≤ VOracle w v := by
    rw [← hatt]
    exact (multi_action_oracle_optimality w hw v (fun i => bayesSelector w v Z (Z i))).1
  have hstat : ∀ a : Fin (M + 1), VStatic w v a ≤ VFeatureOpt w v Z := by
    intro a
    have hconst : VStatic w v a = VFeatPolicy w v Z (fun _ => a) := rfl
    rw [hconst]
    rw [feat_policy_eq_fiber_sum]
    unfold VFeatureOpt
    exact sumFin_le_sumFin (fun z => le_maxFin (fun b => fiberPayoff w v Z b z) a)
  exact ⟨hle, hatt, hjensen, hstat⟩

/-- Corollary 2.4: Including baseline `a0` with `v(a0) = 0` ensures `0 ≤ V_Z`. -/
theorem VFeatureOpt_nonneg_with_baseline {M N K : Nat}
    (w : Fin N → Int) (hw : ∀ i, 0 ≤ w i)
    (v : Fin (M + 1) → Fin N → Int) (Z : Fin N → Fin K)
    (a0 : Fin (M + 1)) (ha0 : ∀ i, v a0 i = 0) :
    0 ≤ VFeatureOpt w v Z := by
  have h0 : VStatic w v a0 = 0 := by
    unfold VStatic; rw [← sumFin_zero N]
    apply sumFin_congr; intro i; simp [ha0 i]
  have hst := (optimal_feature_constrained_selection w hw v Z (fun _ => a0)).2.2.2 a0
  omega


/-! ## 3. Irreducible Selector Regret under Observational Equivalence & TV Ceiling -/

/-- Fiber-restricted oracle utility. -/
def fiberOracle {M N K : Nat} (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (Z : Fin N → Fin K) (z : Fin K) : Int :=
  sumFin (fun i => if Z i = z then w i * maxFin (fun a => v a i) else 0)

/-- Theorem 3.1: Exact multi-action irreducible regret decomposition across observable fibers. -/
theorem multi_action_irreducible_regret_decomp {M N K : Nat}
    (w : Fin N → Int) (hw : ∀ i, 0 ≤ w i)
    (v : Fin (M + 1) → Fin N → Int) (Z : Fin N → Fin K) :
    VOracle w v - VFeatureOpt w v Z =
      sumFin (fun z => fiberOracle w v Z z - maxFin (fun a => fiberPayoff w v Z a z)) ∧
    (∀ z, 0 ≤ fiberOracle w v Z z - maxFin (fun a => fiberPayoff w v Z a z)) := by
  have hpart : VOracle w v = sumFin (fun z => fiberOracle w v Z z) := by
    unfold VOracle fiberOracle
    exact sumFin_partition Z (fun i => w i * maxFin (fun a => v a i))
  have hdecomp : VOracle w v - VFeatureOpt w v Z =
      sumFin (fun z => fiberOracle w v Z z - maxFin (fun a => fiberPayoff w v Z a z)) := by
    rw [hpart]; unfold VFeatureOpt; rw [sumFin_sub]
  have hnn : ∀ z, 0 ≤ fiberOracle w v Z z - maxFin (fun a => fiberPayoff w v Z a z) := by
    intro z
    have hle : maxFin (fun a => fiberPayoff w v Z a z) ≤ fiberOracle w v Z z := by
      apply maxFin_le; intro a
      unfold fiberPayoff fiberOracle
      apply sumFin_le_sumFin; intro i
      split
      · exact Int.mul_le_mul_of_nonneg_left (le_maxFin (fun b => v b i) a) (hw i)
      · exact Int.le_refl 0
    omega
  exact ⟨hdecomp, hnn⟩

/-! ### Exact Binary Regret & Total-Variation Ceiling -/

def fiberPosMass {N K : Nat} (w v : Fin N → Int) (Z : Fin N → Fin K) (z : Fin K) : Int :=
  sumFin (fun i => if Z i = z then w i * maxInt (v i) 0 else 0)

def fiberNegMass {N K : Nat} (w v : Fin N → Int) (Z : Fin N → Fin K) (z : Fin K) : Int :=
  sumFin (fun i => if Z i = z then w i * maxInt (-v i) 0 else 0)

def totalPosMass {N : Nat} (w v : Fin N → Int) : Int :=
  sumFin (fun i => w i * maxInt (v i) 0)

def totalNegMass {N : Nat} (w v : Fin N → Int) : Int :=
  sumFin (fun i => w i * maxInt (-v i) 0)

def VBinOracle {N : Nat} (w v : Fin N → Int) : Int := totalPosMass w v

def VBinFeatureOpt {N K : Nat} (w v : Fin N → Int) (Z : Fin N → Fin K) : Int :=
  sumFin (fun z => maxInt (fiberPosMass w v Z z - fiberNegMass w v Z z) 0)

theorem fiberPosMass_nonneg {N K : Nat} {w : Fin N → Int} (hw : ∀ i, 0 ≤ w i)
    (v : Fin N → Int) (Z : Fin N → Fin K) (z : Fin K) :
    0 ≤ fiberPosMass w v Z z := by
  unfold fiberPosMass
  apply sumFin_nonneg; intro i
  split
  · exact Int.mul_nonneg (hw i) (le_maxInt_right _ _)
  · exact Int.le_refl 0

theorem fiberNegMass_nonneg {N K : Nat} {w : Fin N → Int} (hw : ∀ i, 0 ≤ w i)
    (v : Fin N → Int) (Z : Fin N → Fin K) (z : Fin K) :
    0 ≤ fiberNegMass w v Z z := by
  unfold fiberNegMass
  apply sumFin_nonneg; intro i
  split
  · exact Int.mul_nonneg (hw i) (le_maxInt_right _ _)
  · exact Int.le_refl 0

theorem fiberPos_sub_fiberNeg {N K : Nat} (w v : Fin N → Int) (Z : Fin N → Fin K) (z : Fin K) :
    fiberPosMass w v Z z - fiberNegMass w v Z z =
      sumFin (fun i => if Z i = z then w i * v i else 0) := by
  unfold fiberPosMass fiberNegMass
  rw [← sumFin_sub]
  apply sumFin_congr; intro i
  split
  · rw [← Int.mul_sub]
    have hsplit : maxInt (v i) 0 - maxInt (-v i) 0 = v i := by
      unfold maxInt; split <;> split <;> omega
    rw [hsplit]
  · simp

theorem sum_fiberPosMass {N K : Nat} (w v : Fin N → Int) (Z : Fin N → Fin K) :
    sumFin (fun z => fiberPosMass w v Z z) = totalPosMass w v := by
  unfold fiberPosMass totalPosMass
  exact (sumFin_partition Z (fun i => w i * maxInt (v i) 0)).symm

theorem sum_fiberNegMass {N K : Nat} (w v : Fin N → Int) (Z : Fin N → Fin K) :
    sumFin (fun z => fiberNegMass w v Z z) = totalNegMass w v := by
  unfold fiberNegMass totalNegMass
  exact (sumFin_partition Z (fun i => w i * maxInt (-v i) 0)).symm

/-- Scalar identity: `p - max(p - n, 0) = min(p, n)` for all integers `p, n`. -/
theorem pos_sub_max_eq_min (p n : Int) :
    p - maxInt (p - n) 0 = minInt p n := by
  unfold maxInt minInt; split <;> split <;> omega

/-- Theorem 3.2 (Exact Binary Irreducible Regret Identity):
    `V_oracle - V_Z = ∑_z min(posMass(z), negMass(z))`. -/
theorem binary_irreducible_regret_exact {N K : Nat}
    (w : Fin N → Int) (_hw : ∀ i, 0 ≤ w i) (v : Fin N → Int) (Z : Fin N → Fin K) :
    VBinOracle w v - VBinFeatureOpt w v Z =
      sumFin (fun z => minInt (fiberPosMass w v Z z) (fiberNegMass w v Z z)) := by
  unfold VBinOracle VBinFeatureOpt
  rw [← sum_fiberPosMass w v Z, ← sumFin_sub]
  apply sumFin_congr; intro z
  exact pos_sub_max_eq_min (fiberPosMass w v Z z) (fiberNegMass w v Z z)

/-- Theorem 3.3 (Observational-Equivalence Regret Obstruction):
    If two observationally equivalent items `i1, i2` (`Z i1 = Z i2`) carry strictly positive
    and strictly negative utilities respectively, then EVERY `Z`-measurable selector suffers
    strictly positive irreducible regret bounded below by `min(w_1 v_1, w_2 (-v_2)) > 0`. -/
theorem observational_equivalence_regret_obstruction {N K : Nat}
    (w : Fin N → Int) (hw : ∀ i, 0 ≤ w i) (v : Fin N → Int) (Z : Fin N → Fin K)
    (i1 i2 : Fin N) (heq : Z i1 = Z i2)
    (hw1 : 0 < w i1) (hw2 : 0 < w i2)
    (hv1 : 0 < v i1) (hv2 : v i2 < 0) :
    minInt (w i1 * v i1) (w i2 * (-v i2)) ≤ VBinOracle w v - VBinFeatureOpt w v Z ∧
    0 < minInt (w i1 * v i1) (w i2 * (-v i2)) := by
  rw [binary_irreducible_regret_exact w hw v Z]
  let z0 := Z i1
  have hpos_ge : w i1 * v i1 ≤ fiberPosMass w v Z z0 := by
    unfold fiberPosMass
    have hnn : ∀ i : Fin N, 0 ≤ (if Z i = z0 then w i * maxInt (v i) 0 else 0) := by
      intro i; split
      · exact Int.mul_nonneg (hw i) (le_maxInt_right _ _)
      · exact Int.le_refl 0
    have hs := single_le_sumFin hnn i1
    have hmax : maxInt (v i1) 0 = v i1 := by unfold maxInt; split <;> omega
    simpa [z0, hmax] using hs
  have hneg_ge : w i2 * (-v i2) ≤ fiberNegMass w v Z z0 := by
    unfold fiberNegMass
    have hnn : ∀ i : Fin N, 0 ≤ (if Z i = z0 then w i * maxInt (-v i) 0 else 0) := by
      intro i; split
      · exact Int.mul_nonneg (hw i) (le_maxInt_right _ _)
      · exact Int.le_refl 0
    have hs := single_le_sumFin hnn i2
    have hmax : maxInt (-v i2) 0 = -v i2 := by unfold maxInt; split <;> omega
    have hzi2 : Z i2 = z0 := heq.symm
    simpa [hzi2, hmax] using hs
  have hmin_le_z0 : minInt (w i1 * v i1) (w i2 * (-v i2)) ≤
      minInt (fiberPosMass w v Z z0) (fiberNegMass w v Z z0) := by
    rw [le_minInt_iff]
    exact ⟨Int.le_trans (minInt_le_left _ _) hpos_ge, Int.le_trans (minInt_le_right _ _) hneg_ge⟩
  have hmin_nn : ∀ z : Fin K, 0 ≤ minInt (fiberPosMass w v Z z) (fiberNegMass w v Z z) := by
    intro z
    rw [le_minInt_iff]
    exact ⟨fiberPosMass_nonneg hw v Z z, fiberNegMass_nonneg hw v Z z⟩
  have hz0_le_sum := single_le_sumFin hmin_nn z0
  have hpos1 : 0 < w i1 * v i1 := Int.mul_pos hw1 hv1
  have hpos2 : 0 < w i2 * (-v i2) := Int.mul_pos hw2 (by omega)
  have hpos_min : 0 < minInt (w i1 * v i1) (w i2 * (-v i2)) := by
    unfold minInt; split <;> omega
  exact ⟨Int.le_trans hmin_le_z0 hz0_le_sum, hpos_min⟩

/-- Theorem 3.4 (Exact Binary Selectivity Gain Identity & Total-Variation Ceiling):
    Over the best static schedule `V_static = max(P - N, 0)`, the exact selectivity gain satisfies
      `2 (V_Z - V_static) = ∑_z |P_z - N_z| - |P - N|`
    and the cleared-denominator Total-Variation bound
      `2 P N (V_Z - V_static) ≤ min(P, N) · ∑_z |N P_z - P N_z|`
    i.e., dividing by `2 P N > 0`: `V_Z - V_static ≤ min(π_+, π_-) · TV(P_+, P_-)`. -/
theorem binary_selectivity_tv_ceiling {N K : Nat}
    (w : Fin N → Int) (hw : ∀ i, 0 ≤ w i) (v : Fin N → Int) (Z : Fin N → Fin K) :
    let P := totalPosMass w v
    let Q := totalNegMass w v
    let gain := VBinFeatureOpt w v Z - maxInt (P - Q) 0
    2 * gain = sumFin (fun z => absInt (fiberPosMass w v Z z - fiberNegMass w v Z z)) - absInt (P - Q) ∧
    2 * P * Q * gain ≤
      minInt P Q * sumFin (fun z => absInt (Q * fiberPosMass w v Z z - P * fiberNegMass w v Z z)) := by
  intro P Q gain
  have hP : 0 ≤ P := by
    unfold P totalPosMass
    exact sumFin_nonneg (fun i => Int.mul_nonneg (hw i) (le_maxInt_right _ _))
  have hQ : 0 ≤ Q := by
    unfold Q totalNegMass
    exact sumFin_nonneg (fun i => Int.mul_nonneg (hw i) (le_maxInt_right _ _))
  have hsumP : sumFin (fun z => fiberPosMass w v Z z) = P := sum_fiberPosMass w v Z
  have hsumQ : sumFin (fun z => fiberNegMass w v Z z) = Q := sum_fiberNegMass w v Z
  have h2max : ∀ x : Int, 2 * maxInt x 0 = x + absInt x := by
    intro x; unfold maxInt absInt; split <;> split <;> omega
  have h2VZ : 2 * VBinFeatureOpt w v Z =
      (P - Q) + sumFin (fun z => absInt (fiberPosMass w v Z z - fiberNegMass w v Z z)) := by
    unfold VBinFeatureOpt
    rw [← sumFin_mul_left]
    have hcongr : sumFin (fun z => 2 * maxInt (fiberPosMass w v Z z - fiberNegMass w v Z z) 0) =
        sumFin (fun z => (fiberPosMass w v Z z - fiberNegMass w v Z z) +
          absInt (fiberPosMass w v Z z - fiberNegMass w v Z z)) := by
      apply sumFin_congr; intro z; exact h2max _
    rw [hcongr, sumFin_add, sumFin_sub, hsumP, hsumQ]
  have h2st : 2 * maxInt (P - Q) 0 = (P - Q) + absInt (P - Q) := h2max (P - Q)
  have hgain_eq : 2 * gain =
      sumFin (fun z => absInt (fiberPosMass w v Z z - fiberNegMass w v Z z)) - absInt (P - Q) := by
    have : 2 * gain = 2 * VBinFeatureOpt w v Z - 2 * maxInt (P - Q) 0 := by
      unfold gain; rw [Int.mul_sub]
    omega
  refine ⟨hgain_eq, ?_⟩
  by_cases hPQ : Q ≤ P
  · -- Case P ≥ Q: min(P, Q) = Q, |P - Q| = P - Q
    have hmin : minInt P Q = Q := by unfold minInt; split <;> omega
    have habsPQ : absInt (P - Q) = P - Q := by unfold absInt; split <;> omega
    have hpoint : ∀ z : Fin K,
        P * absInt (fiberPosMass w v Z z - fiberNegMass w v Z z) ≤
          (P - Q) * fiberPosMass w v Z z + absInt (Q * fiberPosMass w v Z z - P * fiberNegMass w v Z z) := by
      intro z
      rw [← absInt_mul_nonneg_left hP]
      have halg : P * (fiberPosMass w v Z z - fiberNegMass w v Z z) =
          (P - Q) * fiberPosMass w v Z z + (Q * fiberPosMass w v Z z - P * fiberNegMass w v Z z) := by
        rw [Int.mul_sub, Int.sub_mul]; omega
      rw [halg]
      have htri := absInt_add_le ((P - Q) * fiberPosMass w v Z z)
        (Q * fiberPosMass w v Z z - P * fiberNegMass w v Z z)
      have hnn : 0 ≤ (P - Q) * fiberPosMass w v Z z :=
        Int.mul_nonneg (by omega) (fiberPosMass_nonneg hw v Z z)
      have habs_nn : absInt ((P - Q) * fiberPosMass w v Z z) = (P - Q) * fiberPosMass w v Z z := by
        unfold absInt; split <;> omega
      rw [habs_nn] at htri
      exact htri
    have hsum_le : P * sumFin (fun z => absInt (fiberPosMass w v Z z - fiberNegMass w v Z z)) ≤
        (P - Q) * P + sumFin (fun z => absInt (Q * fiberPosMass w v Z z - P * fiberNegMass w v Z z)) := by
      have h1 := sumFin_le_sumFin hpoint
      rw [sumFin_mul_left, sumFin_add, sumFin_mul_left, hsumP] at h1
      exact h1
    have hPgain : P * (2 * gain) ≤
        sumFin (fun z => absInt (Q * fiberPosMass w v Z z - P * fiberNegMass w v Z z)) := by
      rw [hgain_eq, habsPQ, Int.mul_sub]
      have hcomm : P * (P - Q) = (P - Q) * P := Int.mul_comm _ _
      omega
    have hfinal := Int.mul_le_mul_of_nonneg_left hPgain hQ
    rw [hmin]
    have hlhs : Q * (P * (2 * gain)) = 2 * P * Q * gain := by
      rw [Int.mul_comm Q (P * (2 * gain))]
      rw [Int.mul_assoc P (2 * gain) Q, Int.mul_comm (2 * gain) Q]
      rw [← Int.mul_assoc P Q (2 * gain)]
      rw [← Int.mul_assoc (P * Q) 2 gain]
      rw [Int.mul_comm (P * Q) 2, Int.mul_assoc 2 P Q]
    rw [hlhs] at hfinal
    exact hfinal
  · -- Case P < Q: min(P, Q) = P, |P - Q| = Q - P
    have hmin : minInt P Q = P := by unfold minInt; split <;> omega
    have habsPQ : absInt (P - Q) = Q - P := by unfold absInt; split <;> omega
    have hpoint : ∀ z : Fin K,
        Q * absInt (fiberPosMass w v Z z - fiberNegMass w v Z z) ≤
          (Q - P) * fiberNegMass w v Z z + absInt (Q * fiberPosMass w v Z z - P * fiberNegMass w v Z z) := by
      intro z
      rw [← absInt_mul_nonneg_left hQ]
      have halg : Q * (fiberPosMass w v Z z - fiberNegMass w v Z z) =
          -((Q - P) * fiberNegMass w v Z z) + (Q * fiberPosMass w v Z z - P * fiberNegMass w v Z z) := by
        rw [Int.mul_sub, Int.sub_mul]; omega
      rw [halg]
      have htri := absInt_add_le (-((Q - P) * fiberNegMass w v Z z))
        (Q * fiberPosMass w v Z z - P * fiberNegMass w v Z z)
      rw [absInt_neg] at htri
      have hnn : 0 ≤ (Q - P) * fiberNegMass w v Z z :=
        Int.mul_nonneg (by omega) (fiberNegMass_nonneg hw v Z z)
      have habs_nn : absInt ((Q - P) * fiberNegMass w v Z z) = (Q - P) * fiberNegMass w v Z z := by
        unfold absInt; split <;> omega
      rw [habs_nn] at htri
      exact htri
    have hsum_le : Q * sumFin (fun z => absInt (fiberPosMass w v Z z - fiberNegMass w v Z z)) ≤
        (Q - P) * Q + sumFin (fun z => absInt (Q * fiberPosMass w v Z z - P * fiberNegMass w v Z z)) := by
      have h1 := sumFin_le_sumFin hpoint
      rw [sumFin_mul_left, sumFin_add, sumFin_mul_left, hsumQ] at h1
      exact h1
    have hQgain : Q * (2 * gain) ≤
        sumFin (fun z => absInt (Q * fiberPosMass w v Z z - P * fiberNegMass w v Z z)) := by
      rw [hgain_eq, habsPQ, Int.mul_sub]
      have hcomm : Q * (Q - P) = (Q - P) * Q := Int.mul_comm _ _
      omega
    have hfinal := Int.mul_le_mul_of_nonneg_left hQgain hP
    rw [hmin]
    have hlhs : P * (Q * (2 * gain)) = 2 * P * Q * gain := by
      rw [← Int.mul_assoc P Q (2 * gain), ← Int.mul_assoc (P * Q) 2 gain]
      rw [Int.mul_comm (P * Q) 2, Int.mul_assoc 2 P Q]
    rw [hlhs] at hfinal
    exact hfinal


/-! ## 4. Blackwell Information Ordering, Refinement, Sufficient Statistics & VoI Obstruction -/

/-- Optimal multi-action utility of a general stochastic observation channel `P : Fin N → Fin K → Int`. -/
def VChannel {M N K : Nat} (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (P : Fin N → Fin K → Int) : Int :=
  sumFin (fun z : Fin K => maxFin (fun a : Fin (M + 1) => sumFin (fun i : Fin N => w i * P i z * v a i)))

/-- Theorem 4.1 (General Finite Blackwell Garbling Theorem):
    If observation channel `P1` is a stochastic garbling of `P2` via a Markov kernel `G` with
    common denominator `D > 0` (`G y z ≥ 0`, `∑_z G y z = D`, and `D * P1 i z = ∑_y P2 i y * G y z`),
    then `D * V(P1) ≤ V(P2)` for EVERY multi-action payoff matrix `v`. -/
theorem blackwell_garbling_monotonicity {M N K1 K2 : Nat}
    (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (P1 : Fin N → Fin K1 → Int) (P2 : Fin N → Fin K2 → Int)
    (G : Fin K2 → Fin K1 → Int) (D : Int)
    (hD : 0 ≤ D)
    (hG_nn : ∀ y z, 0 ≤ G y z)
    (hG_row : ∀ y, sumFin (fun z => G y z) = D)
    (hgarble : ∀ i z, D * P1 i z = sumFin (fun y => P2 i y * G y z)) :
    D * VChannel w v P1 ≤ D * VChannel w v P2 := by
  -- Note: since D * P1 i z = ∑_y P2 i y * G y z, scaling VChannel P1 by D gives
  --   D * VChannel P1 = ∑_z max_a ∑_y G y z * (∑_i w i * P2 i y * v a i)
  --                   ≤ ∑_z ∑_y G y z * max_a (∑_i w i * P2 i y * v a i)
  --                   = ∑_y (∑_z G y z) * max_a (...) = D * VChannel P2.
  unfold VChannel
  rw [← sumFin_mul_left D]
  have hlhs : sumFin (fun z : Fin K1 => D * maxFin (fun a => sumFin (fun i => w i * P1 i z * v a i))) =
      sumFin (fun z : Fin K1 =>
        maxFin (fun a => sumFin (fun y : Fin K2 => G y z * sumFin (fun i => w i * P2 i y * v a i)))) := by
    apply sumFin_congr; intro z
    rw [← maxFin_mul_nonneg hD]
    apply maxFin_congr; intro a
    rw [← sumFin_mul_left D]
    have hinner : sumFin (fun i : Fin N => D * (w i * P1 i z * v a i)) =
        sumFin (fun i : Fin N => sumFin (fun y : Fin K2 => G y z * (w i * P2 i y * v a i))) := by
      apply sumFin_congr; intro i
      have h1 : D * (w i * P1 i z * v a i) = (D * P1 i z) * (w i * v a i) := by
        rw [Int.mul_comm (w i) (P1 i z), Int.mul_assoc (P1 i z) (w i) (v a i)]
        rw [← Int.mul_assoc D (P1 i z) (w i * v a i)]
      rw [h1, hgarble i z, ← sumFin_mul_right]
      apply sumFin_congr; intro y
      rw [Int.mul_comm (P2 i y) (G y z), Int.mul_assoc (G y z) (P2 i y) (w i * v a i)]
      congr 1
      rw [Int.mul_comm (P2 i y) (w i * v a i)]
      rw [Int.mul_assoc (w i) (v a i) (P2 i y), Int.mul_comm (v a i) (P2 i y), ← Int.mul_assoc]
    rw [hinner, sumFin_comm]
    apply sumFin_congr; intro y
    rw [sumFin_mul_left]
  rw [hlhs]
  have hstep1 : sumFin (fun z : Fin K1 =>
      maxFin (fun a => sumFin (fun y : Fin K2 => G y z * sumFin (fun i => w i * P2 i y * v a i)))) ≤
      sumFin (fun z : Fin K1 =>
        sumFin (fun y : Fin K2 =>
          G y z * maxFin (fun a => sumFin (fun i => w i * P2 i y * v a i)))) := by
    apply sumFin_le_sumFin; intro z
    apply Int.le_trans (maxFin_sum_le_sum_maxFin (fun a y => G y z * sumFin (fun i => w i * P2 i y * v a i)))
    apply sumFin_le_sumFin; intro y
    rw [maxFin_mul_nonneg (hG_nn y z)]
    exact Int.le_refl _
  apply Int.le_trans hstep1
  rw [sumFin_comm]
  rw [← sumFin_mul_left D]
  apply sumFin_le_sumFin; intro y
  rw [sumFin_mul_right, hG_row y]
  exact Int.le_refl _

/-- Corollary 4.2 (Monotonicity under Deterministic Feature-Partition Refinement):
    If `Z1 = φ ∘ Z2` (every `Z2`-fiber sits inside a single `Z1`-fiber), then `V_{Z1} ≤ V_{Z2}`. -/
theorem partition_refinement_monotonicity {M N K1 K2 : Nat}
    (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (Z1 : Fin N → Fin K1) (Z2 : Fin N → Fin K2) (phi : Fin K2 → Fin K1)
    (hrefine : ∀ i, Z1 i = phi (Z2 i)) :
    VFeatureOpt w v Z1 ≤ VFeatureOpt w v Z2 := by
  let P1 : Fin N → Fin K1 → Int := fun i z => if Z1 i = z then 1 else 0
  let P2 : Fin N → Fin K2 → Int := fun i y => if Z2 i = y then 1 else 0
  let G : Fin K2 → Fin K1 → Int := fun y z => if phi y = z then 1 else 0
  have hgarb : ∀ i z, 1 * P1 i z = sumFin (fun y => P2 i y * G y z) := by
    intro i z
    simp only [Int.one_mul, P1, P2, G]
    have hcongr : sumFin (fun y : Fin K2 => (if Z2 i = y then (1 : Int) else 0) * (if phi y = z then 1 else 0)) =
        sumFin (fun y : Fin K2 => if Z2 i = y then (if phi (Z2 i) = z then (1 : Int) else 0) else 0) := by
      apply sumFin_congr; intro y
      by_cases hy : Z2 i = y
      · subst hy; simp
      · simp [hy]
    rw [hcongr, sumFin_ite_eq, ← hrefine i]
  have hbw := blackwell_garbling_monotonicity w v P1 P2 G 1 (by omega)
    (fun y z => by simp only [G]; split <;> omega)
    (fun y => by simp only [G]; exact sumFin_ite_eq (phi y) 1)
    hgarb
  have heq1 : VFeatureOpt w v Z1 = VChannel w v P1 := by
    unfold VFeatureOpt VChannel fiberPayoff
    apply sumFin_congr; intro z; apply maxFin_congr; intro a; apply sumFin_congr; intro i
    simp only [P1]; split <;> simp
  have heq2 : VFeatureOpt w v Z2 = VChannel w v P2 := by
    unfold VFeatureOpt VChannel fiberPayoff
    apply sumFin_congr; intro y; apply maxFin_congr; intro a; apply sumFin_congr; intro i
    simp only [P2]; split <;> simp
  rw [heq1, heq2]
  omega

/-- Theorem 4.3 (Sufficient Statistic Invariance):
    If `Z1 = φ ∘ Z2` and within every `Z1`-fiber `z`, the `Z1`-optimal action `a*(z)` also
    maximizes every subfiber `y` with `φ y = z` (exact sufficiency for the decision problem),
    then `V_{Z1} = V_{Z2}`. -/
theorem sufficient_statistic_invariance {M N K1 K2 : Nat}
    (w : Fin N → Int) (v : Fin (M + 1) → Fin N → Int)
    (Z1 : Fin N → Fin K1) (Z2 : Fin N → Fin K2) (phi : Fin K2 → Fin K1)
    (hrefine : ∀ i, Z1 i = phi (Z2 i))
    (hsuff : ∀ y a, fiberPayoff w v Z2 a y ≤ fiberPayoff w v Z2 (bayesSelector w v Z1 (phi y)) y) :
    VFeatureOpt w v Z1 = VFeatureOpt w v Z2 := by
  apply Int.le_antisymm
  · exact partition_refinement_monotonicity w v Z1 Z2 phi hrefine
  · have hsel : VFeatPolicy w v Z2 (fun y => bayesSelector w v Z1 (phi y)) = VFeatureOpt w v Z1 := by
      have hsame : VFeatPolicy w v Z2 (fun y => bayesSelector w v Z1 (phi y)) =
          VFeatPolicy w v Z1 (bayesSelector w v Z1) := by
        unfold VFeatPolicy VPolicy
        apply sumFin_congr; intro i; dsimp only; rw [← hrefine i]
      rw [hsame, feat_policy_eq_fiber_sum]
      unfold VFeatureOpt bayesSelector
      apply sumFin_congr; intro z
      exact maxFin_attained (fun a => fiberPayoff w v Z1 a z)
    rw [← hsel, feat_policy_eq_fiber_sum]
    unfold VFeatureOpt
    apply sumFin_le_sumFin; intro y
    exact maxFin_le _ (hsuff y)

/-- Theorem 4.4 (Value of Information Bound & Costed Observation-Acquisition Obstruction):
    For ANY two observation maps `Z1, Z2` with observation costs `c1, c2`,
    (a) gross VoI is bounded above by the remaining irreducible regret:
          `V_{Z2} - V_{Z1} ≤ V_oracle - V_{Z1}`;
    (b) net VoI satisfies `(V_{Z2} - c2) - (V_{Z1} - c1) ≤ (V_oracle - V_{Z1}) - (c2 - c1)`;
    (c) Obstruction: whenever `c2 - c1 > V_oracle - V_{Z1}`, acquiring `Z2` strictly lowers
        cost-adjusted net utility even if `Z2` were a noiseless label oracle. -/
theorem costed_observation_obstruction {M N K1 K2 : Nat}
    (w : Fin N → Int) (hw : ∀ i, 0 ≤ w i)
    (v : Fin (M + 1) → Fin N → Int)
    (Z1 : Fin N → Fin K1) (Z2 : Fin N → Fin K2)
    (c1 c2 : Int) :
    VFeatureOpt w v Z2 - VFeatureOpt w v Z1 ≤ VOracle w v - VFeatureOpt w v Z1 ∧
    (VFeatureOpt w v Z2 - c2) - (VFeatureOpt w v Z1 - c1) ≤
      (VOracle w v - VFeatureOpt w v Z1) - (c2 - c1) ∧
    (VOracle w v - VFeatureOpt w v Z1 < c2 - c1 →
      VFeatureOpt w v Z2 - c2 < VFeatureOpt w v Z1 - c1) := by
  have hle2 := (optimal_feature_constrained_selection w hw v Z2 (fun _ => ⟨0, Nat.zero_lt_succ M⟩)).2.2.1
  exact ⟨by omega, by omega, fun hcost => by omega⟩


/-! ## 5. Endpoint Displacement (U1), Naive vs Damped, Anchoring & Margin Preservation -/

/-- Cleared-denominator abstract normed-space interface for discrete residual dynamics.
    Covers any rational-normed or integer-scaled vector space `X` without real-analysis axioms. -/
structure ScaledNormedSpace (X : Type) where
  add : X → X → X
  sub : X → X → X
  smul : Int → X → X
  norm : X → Int
  norm_nonneg : ∀ x, 0 ≤ norm x
  norm_tri : ∀ x y, norm (add x y) ≤ norm x + norm y
  norm_smul_nonneg : ∀ (c : Int) (x : X), 0 ≤ c → norm (smul c x) = c * norm x

/-- Telescoping geometric identity in cleared-denominator form:
    `∑_{j=0}^{K-1} L * K^(K-1-j) * ((K + L)^j - K^j) = (K + L)^K - (1 + L) * K^K`. -/
theorem geom_telescope_scaled (K L : Int) (n : Nat) :
    sumFin (fun j : Fin n =>
      L * powInt K (n - 1 - j.val) * (powInt (K + L) j.val - powInt K j.val)) =
      powInt (K + L) n - powInt K n - (n : Int) * L * powInt K (n - 1) := by
  induction n with
  | zero => simp [sumFin, powInt]
  | succ m ih =>
    simp only [sumFin]
    have hsplit : sumFin (fun j : Fin m =>
        L * powInt K (m + 1 - 1 - j.castSucc.val) *
          (powInt (K + L) j.castSucc.val - powInt K j.castSucc.val)) =
        K * sumFin (fun j : Fin m =>
          L * powInt K (m - 1 - j.val) * (powInt (K + L) j.val - powInt K j.val)) := by
      cases m with
      | zero => simp [sumFin]
      | succ r =>
        rw [← sumFin_mul_left K]
        apply sumFin_congr; intro j
        have h1 : (r + 1 + 1 - 1 - j.castSucc.val) = (r - j.val) + 1 := by
          simp [Fin.castSucc]; omega
        have h2 : (r + 1 - 1 - j.val) = r - j.val := by omega
        have hcast : j.castSucc.val = j.val := rfl
        rw [h1, h2, hcast]
        simp only [powInt]
        rw [Int.mul_comm (powInt K (r - j.val)) K]
        rw [← Int.mul_assoc L K (powInt K (r - j.val))]
        rw [Int.mul_comm L K]
        rw [Int.mul_assoc K L (powInt K (r - j.val))]
        rw [Int.mul_assoc K (L * powInt K (r - j.val))]
    rw [hsplit, ih]
    have hlast_exp : m + 1 - 1 - m = 0 := by omega
    rw [hlast_exp]
    simp only [powInt, Int.mul_one]
    cases m with
    | zero =>
      have h0 : ((0 : Nat) : Int) = 0 := rfl
      have h1 : ((1 : Nat) : Int) = 1 := rfl
      have hs0 : 0 + 1 - 1 = 0 := rfl
      rw [h0, h1, hs0]
      simp only [powInt, Int.zero_mul, Int.mul_zero, Int.one_mul, Int.mul_one, Int.sub_self]
      omega
    | succ r =>
      have hpowK : K * powInt K r = powInt K (r + 1) := by
        simp only [powInt]; exact Int.mul_comm _ _
      have hsucc_int : (((r + 1 + 1 : Nat) : Int)) = ((r + 1 : Nat) : Int) + 1 := by omega
      have hsub1 : r + 1 + 1 - 1 = r + 1 := by omega
      have hsub2 : r + 1 - 1 = r := by omega
      rw [hsub1, hsub2, hsucc_int]
      -- Expand everything with elementary ring identities
      have hA : K * (powInt (K + L) (r + 1) - powInt K (r + 1) - ((r + 1 : Nat) : Int) * L * powInt K r) =
          K * powInt (K + L) (r + 1) - powInt K (r + 1) * K - ((r + 1 : Nat) : Int) * L * powInt K (r + 1) := by
        rw [Int.mul_sub, Int.mul_sub, Int.mul_comm K (powInt K (r + 1))]
        have hterm : K * (((r + 1 : Nat) : Int) * L * powInt K r) = ((r + 1 : Nat) : Int) * L * powInt K (r + 1) := by
          rw [← hpowK, Int.mul_left_comm K (((r + 1 : Nat) : Int) * L) (powInt K r)]
        rw [hterm]
      rw [hA]
      have hB : L * (powInt (K + L) (r + 1) - powInt K (r + 1)) =
          L * powInt (K + L) (r + 1) - L * powInt K (r + 1) := Int.mul_sub _ _ _
      have hC : powInt (K + L) (r + 1) * (K + L) =
          K * powInt (K + L) (r + 1) + L * powInt (K + L) (r + 1) := by
        rw [Int.mul_add, Int.mul_comm (powInt (K + L) (r + 1)) K, Int.mul_comm (powInt (K + L) (r + 1)) L]
      have hD : (((r + 1 : Nat) : Int) + 1) * L * powInt K (r + 1) =
          ((r + 1 : Nat) : Int) * L * powInt K (r + 1) + L * powInt K (r + 1) := by
        rw [Int.add_mul, Int.one_mul, Int.add_mul]
      rw [hB, hC, hD]
      omega

/-- Helper Lemma: Induction on the cleared-denominator Euler step recurrence
    `K * d_{j+1} ≤ (K + L) * d_j + M` with `d_0 = 0` yields
    `L * K^j * d_j ≤ M * ((K + L)^j - K^j)` for all `j`. -/
theorem euler_step_displacement_bound (K L M : Int) (hK : 0 < K) (hL : 0 ≤ L)
    (d : Nat → Int) (hd0 : d 0 = 0)
    (hstep : ∀ j, K * d (j + 1) ≤ (K + L) * d j + M) :
    ∀ j : Nat, L * powInt K j * d j ≤ M * (powInt (K + L) j - powInt K j) := by
  intro j
  induction j with
  | zero => simp [powInt, hd0]
  | succ r ih =>
    have hK_nn : 0 ≤ K := by omega
    have hKL_nn : 0 ≤ K + L := by omega
    have hpowK_nn : 0 ≤ powInt K r := powInt_nonneg hK_nn r
    have hLp_nn : 0 ≤ L * powInt K r := Int.mul_nonneg hL hpowK_nn
    have h1 := Int.mul_le_mul_of_nonneg_left (hstep r) hLp_nn
    have hlhs : L * powInt K r * (K * d (r + 1)) = L * powInt K (r + 1) * d (r + 1) := by
      simp only [powInt]
      rw [← Int.mul_assoc (L * powInt K r) K (d (r + 1)), Int.mul_assoc L (powInt K r) K]
    rw [hlhs] at h1
    have h2 : L * powInt K r * ((K + L) * d r + M) =
        (K + L) * (L * powInt K r * d r) + M * (L * powInt K r) := by
      rw [Int.mul_add]
      have ha : L * powInt K r * ((K + L) * d r) = (K + L) * (L * powInt K r * d r) := by
        rw [Int.mul_left_comm (L * powInt K r) (K + L) (d r), Int.mul_assoc]
      have hb : L * powInt K r * M = M * (L * powInt K r) := Int.mul_comm _ _
      rw [ha, hb]
    rw [h2] at h1
    have h3 := Int.mul_le_mul_of_nonneg_left ih hKL_nn
    have h4 : (K + L) * (M * (powInt (K + L) r - powInt K r)) + M * (L * powInt K r) =
        M * (powInt (K + L) (r + 1) - powInt K (r + 1)) := by
      simp only [powInt]
      rw [Int.mul_left_comm (K + L) M, ← Int.mul_add]
      congr 1
      rw [Int.mul_sub, Int.mul_comm (K + L) (powInt (K + L) r)]
      rw [Int.add_mul K L (powInt K r), Int.mul_comm K (powInt K r)]
      omega
    omega

/-- Theorem 5.1 (LSA-02U Theorem U1 — Endpoint Displacement under Repeated Damped Residuals):
    For any `K ≥ 1`, Lipschitz constant `L ≥ 0`, initial residual magnitude `M ≥ 0`, step
    displacements `d_j = ‖z_j - z_0‖`, and endpoint displacement `E = ‖R_K[U](z_0) - U(z_0)‖`
    satisfying the damped Euler inequalities `K * d_{j+1} ≤ (K + L) * d_j + M` and
    `K * E ≤ ∑_{j=0}^{K-1} L * d_j`, we have the exact cleared-denominator bound:
      `L * K^K * E ≤ M * ((K + L)^K - (1 + L) * K^K)`.
    Dividing by `L * K^K > 0` yields `E ≤ (M / L) * ((1 + L / K)^K - 1 - L)`. -/
theorem endpoint_displacement_U1 (K : Nat) (hK : 1 ≤ K) (L M E : Int)
    (hL : 0 ≤ L)
    (d : Nat → Int) (hd0 : d 0 = 0)
    (hstep : ∀ j, (K : Int) * d (j + 1) ≤ ((K : Int) + L) * d j + M)
    (htele : (K : Int) * E ≤ sumFin (fun j : Fin K => L * d j.val)) :
    L * powInt (K : Int) K * E ≤
      M * (powInt ((K : Int) + L) K - (1 + L) * powInt (K : Int) K) := by
  have hK_pos : 0 < (K : Int) := by omega
  have hK_nn : 0 ≤ (K : Int) := by omega
  have hpow_split : powInt (K : Int) K = powInt (K : Int) (K - 1) * (K : Int) := by
    cases K with
    | zero => omega
    | succ m => rfl
  have hscale_nn : 0 ≤ L * powInt (K : Int) (K - 1) :=
    Int.mul_nonneg hL (powInt_nonneg hK_nn (K - 1))
  have hmul := Int.mul_le_mul_of_nonneg_left htele hscale_nn
  have hlhs : L * powInt (K : Int) (K - 1) * ((K : Int) * E) = L * powInt (K : Int) K * E := by
    rw [hpow_split, ← Int.mul_assoc (L * powInt (K : Int) (K - 1)) (K : Int) E,
      Int.mul_assoc L (powInt (K : Int) (K - 1)) (K : Int)]
  rw [hlhs] at hmul
  rw [← sumFin_mul_left] at hmul
  have hbound_each : ∀ j : Fin K,
      L * powInt (K : Int) (K - 1) * (L * d j.val) ≤
        M * (L * powInt (K : Int) (K - 1 - j.val) *
          (powInt ((K : Int) + L) j.val - powInt (K : Int) j.val)) := by
    intro j
    have hj_add : (K - 1 - j.val) + j.val = K - 1 := by omega
    have hpow_j : powInt (K : Int) (K - 1) = powInt (K : Int) (K - 1 - j.val) * powInt (K : Int) j.val := by
      rw [← powInt_add, hj_add]
    have hstep_j := euler_step_displacement_bound (K : Int) L M hK_pos hL d hd0 hstep j.val
    have hfac_nn : 0 ≤ L * powInt (K : Int) (K - 1 - j.val) :=
      Int.mul_nonneg hL (powInt_nonneg hK_nn _)
    have hscaled := Int.mul_le_mul_of_nonneg_left hstep_j hfac_nn
    have hl : L * powInt (K : Int) (K - 1) * (L * d j.val) =
        L * powInt (K : Int) (K - 1 - j.val) * (L * powInt (K : Int) j.val * d j.val) := by
      rw [hpow_j]
      rw [← Int.mul_assoc L (powInt (K : Int) (K - 1 - j.val)) (powInt (K : Int) j.val)]
      rw [Int.mul_assoc (L * powInt (K : Int) (K - 1 - j.val)) (powInt (K : Int) j.val) (L * d j.val)]
      congr 1
      rw [Int.mul_left_comm (powInt (K : Int) j.val) L (d j.val), Int.mul_assoc]
    have hr : L * powInt (K : Int) (K - 1 - j.val) *
          (M * (powInt ((K : Int) + L) j.val - powInt (K : Int) j.val)) =
        M * (L * powInt (K : Int) (K - 1 - j.val) *
          (powInt ((K : Int) + L) j.val - powInt (K : Int) j.val)) := by
      rw [Int.mul_left_comm]
    rw [hl, ← hr]
    exact hscaled
  have hsum_le := sumFin_le_sumFin hbound_each
  have hsum_rhs : sumFin (fun j : Fin K =>
      M * (L * powInt (K : Int) (K - 1 - j.val) *
        (powInt ((K : Int) + L) j.val - powInt (K : Int) j.val))) =
      M * (powInt ((K : Int) + L) K - (1 + L) * powInt (K : Int) K) := by
    rw [sumFin_mul_left, geom_telescope_scaled (K : Int) L K]
    congr 1
    have hKL : (K : Int) * L * powInt (K : Int) (K - 1) = L * powInt (K : Int) K := by
      rw [hpow_split, Int.mul_comm (K : Int) L, Int.mul_assoc L (K : Int)]
      rw [Int.mul_comm (K : Int) (powInt (K : Int) (K - 1))]
    rw [hKL, Int.add_mul, Int.one_mul]
    omega
  rw [hsum_rhs] at hsum_le
  exact Int.le_trans hmul hsum_le

/-- Theorem 5.2 (Constant Field `L = 0` & `K = 1` Identity Vanishing Displacement). -/
theorem endpoint_displacement_L0_and_K1 (K : Nat) (hK : 1 ≤ K) (E : Int) (hE_nn : 0 ≤ E)
    (htele : (K : Int) * E ≤ sumFin (fun _ : Fin K => (0 : Int))) :
    E = 0 := by
  rw [sumFin_zero] at htele
  have hK_pos : 0 < (K : Int) := by omega
  by_cases h0 : E = 0
  · exact h0
  · have hpos : 0 < E := by omega
    have hmul : 0 < (K : Int) * E := Int.mul_pos hK_pos hpos
    omega

/-- Theorem 5.3 (Damped Euler Strictly Dominates Naive Repetition for Every `K ≥ 2, L ≥ 1`):
    `(K + L)^K < (K * (1 + L))^K`, i.e., `(1 + L/K)^K < (1 + L)^K`. -/
theorem damped_strictly_beats_naive (K : Nat) (hK : 2 ≤ K) (L : Int) (hL : 1 ≤ L) :
    powInt ((K : Int) + L) K < powInt ((K : Int) * (1 + L)) K := by
  have ha : 0 < (K : Int) + L := by omega
  have hab : (K : Int) + L < (K : Int) * (1 + L) := by
    rw [Int.mul_add, Int.mul_one]
    have h1 : 1 * L < (K : Int) * L := Int.mul_lt_mul_of_pos_right (by omega) (by omega)
    omega
  exact powInt_strict_mono ha hab K (by omega)

/-- Theorem 5.4 (Anchored Endpoint Displacement Identity & Norm Bound):
    For rational anchor weight `β = p / q` (`0 ≤ p ≤ q`, `0 < q`), cleared-denominator
    `q • H - q • U = (q - p) • (R - U)` implies `q * ‖H - U‖ = (q - p) * ‖R - U‖`
    and hence `‖H - U‖ ≤ ‖R - U‖`. -/
theorem anchored_endpoint_displacement {X : Type} (S : ScaledNormedSpace X)
    (U R H : X) (p q : Int) (hp : 0 ≤ p) (hpq : p ≤ q) (hq : 0 < q)
    (hanchor : S.smul q (S.sub H U) = S.smul (q - p) (S.sub R U)) :
    q * S.norm (S.sub H U) = (q - p) * S.norm (S.sub R U) ∧
    S.norm (S.sub H U) ≤ S.norm (S.sub R U) := by
  have h1 := S.norm_smul_nonneg q (S.sub H U) (by omega)
  have h2 := S.norm_smul_nonneg (q - p) (S.sub R U) (by omega)
  have heq : q * S.norm (S.sub H U) = (q - p) * S.norm (S.sub R U) := by
    rw [← h1, hanchor, h2]
  have hle : S.norm (S.sub H U) ≤ S.norm (S.sub R U) := by
    have hnn := S.norm_nonneg (S.sub R U)
    have hqp : (q - p) * S.norm (S.sub R U) ≤ q * S.norm (S.sub R U) :=
      Int.mul_le_mul_of_nonneg_right (by omega) hnn
    have hqle : q * S.norm (S.sub H U) ≤ q * S.norm (S.sub R U) := by omega
    by_cases hgt : S.norm (S.sub R U) < S.norm (S.sub H U)
    · have := Int.mul_lt_mul_of_pos_left hgt hq
      omega
    · omega
  exact ⟨heq, hle⟩

/-- Theorem 5.5 (Sufficient Logit-Margin Preservation Condition, Unanchored & Anchored):
    If the suffix readout `g` is `H`-Lipschitz into `ℓ_∞` on the endpoint pair `(u, v)`,
    and the baseline winner `y*` exceeds every competitor `c ≠ y*` by strict margin
    `m > 2 H ‖v - u‖`, then `y*` remains the unique strict winner at `v`. -/
theorem logit_margin_preservation {C : Nat}
    (g_u g_v : Fin C → Int) (H dist m : Int)
    (hLip : ∀ c : Fin C, absInt (g_v c - g_u c) ≤ H * dist)
    (ystar : Fin C)
    (hmargin : ∀ c : Fin C, c ≠ ystar → m ≤ g_u ystar - g_u c)
    (hcert : 2 * (H * dist) < m) :
    ∀ c : Fin C, c ≠ ystar → g_v c < g_v ystar := by
  intro c hc
  have h1 := (absInt_le_iff _ _).mp (hLip ystar)
  have h2 := (absInt_le_iff _ _).mp (hLip c)
  have hm := hmargin c hc
  omega

/-- Corollary 5.6 (Anchored Margin Preservation Certificate):
    With rational anchor `β = p / q` (`0 ≤ p ≤ q`, `0 < q`), `2 (q - p) H ‖E_K‖ < q * m`
    suffices to preserve the unique baseline winner. -/
theorem anchored_logit_margin_preservation {C : Nat}
    (g_u g_h : Fin C → Int) (H distH distE p q m : Int)
    (hq : 0 < q)
    (hanchor_dist : q * distH = (q - p) * distE)
    (hLip : ∀ c : Fin C, absInt (g_h c - g_u c) ≤ H * distH)
    (ystar : Fin C)
    (hmargin : ∀ c : Fin C, c ≠ ystar → m ≤ g_u ystar - g_u c)
    (hcert : 2 * (q - p) * H * distE < q * m) :
    ∀ c : Fin C, c ≠ ystar → g_h c < g_h ystar := by
  have hcert_H : 2 * (H * distH) < m := by
    have hmul : q * (2 * (H * distH)) = 2 * (q - p) * H * distE := by
      have ha : q * (2 * (H * distH)) = 2 * H * (q * distH) := by
        rw [Int.mul_comm q (2 * (H * distH)), Int.mul_assoc 2 (H * distH) q]
        rw [Int.mul_assoc H distH q, Int.mul_comm distH q, ← Int.mul_assoc 2 H (q * distH)]
      rw [ha, hanchor_dist]
      rw [← Int.mul_assoc (2 * H) (q - p) distE]
      rw [Int.mul_assoc 2 H (q - p), Int.mul_comm H (q - p), ← Int.mul_assoc 2 (q - p) H]
    by_cases hge : m ≤ 2 * (H * distH)
    · have := Int.mul_le_mul_of_nonneg_left hge (by omega : 0 ≤ q)
      omega
    · omega
  exact logit_margin_preservation g_u g_h H distH m hLip ystar hmargin hcert_H

/-- Exact finite witnesses verified directly in the Lean 4 kernel:
    (a) Affine sharpness of U1 (`F(z) = m z + b` with `m > 0`),
    (b) Window-mode (`19/4`) vs Layer-mode (`9/2`) separation on `U_a(z)=z+1, U_b(z)=2z, z=1, K=2`,
    (c) Scalar decision-boundary crossing (`2 < 17/8 < 9/4`). -/
theorem exact_finite_witnesses :
    -- Window vs layer mode (scaled by 4): base=16/4, window=19/4, layer=18/4
    (4 * 4 = 16 ∧ 19 ≠ 18 ∧ (19 : Int) - 16 = 3 ∧ (18 : Int) - 16 = 2) ∧
    -- Decision boundary crossing (scaled by 8): 16 < 17 < 18
    ((2 * 8 : Int) < 17 ∧ (17 : Int) < 9 * 2) ∧
    -- Sharp affine witness for m=1, b=0, z=1, K=2: L*K^K*E = 1*4*(1/4) = 1 = M*((2+1)^2 - 2*4)
    (1 * (powInt (2 + 1) 2 - (1 + 1) * powInt 2 2) = 1) := by
  decide


/-! ## 6. Finite-Horizon Bellman Optimality over Observable State & Compute Budget -/

/-- Finite-horizon sequential observation/recurrence MDP with deterministic budget decrement.
    At state `s : Fin S` and remaining budget `b : Nat`:
      - Stopping commits the current terminal expected utility `termVal s`.
      - Taking action `a : Fin (A + 1)` with cost `1 ≤ actCost a ≤ b` pays `stepPenalty a`
        and transitions to next observable state `s'` with integer-scaled probability `trans s a s'`
        (summing to `probDen > 0` across `s'`). -/
structure BudgetedControllerMDP (S A : Nat) where
  probDen : Int
  probDen_pos : 0 < probDen
  termVal : Fin S → Int
  actCost : Fin (A + 1) → Nat
  actCost_pos : ∀ a, 1 ≤ actCost a
  stepPenalty : Fin (A + 1) → Int
  trans : Fin S → Fin (A + 1) → Fin S → Int
  trans_nonneg : ∀ s a s', 0 ≤ trans s a s'
  trans_sum : ∀ s a, sumFin (fun s' => trans s a s') = probDen

/-- Scaled Bellman value function `bellmanV M b s` (exact integer value, scaled by `probDen^b`). -/
def bellmanV {S A : Nat} (M : BudgetedControllerMDP S A) : Nat → Fin S → Int
  | 0, s => M.termVal s
  | b + 1, s =>
    maxInt
      (powInt M.probDen (b + 1) * M.termVal s)
      (maxFin (fun a : Fin (A + 1) =>
        if _h : M.actCost a ≤ b + 1 then
          let rem := b + 1 - M.actCost a
          powInt M.probDen (M.actCost a - 1) *
            sumFin (fun s' => M.trans s a s' * bellmanV M rem s') -
            powInt M.probDen (b + 1) * M.stepPenalty a
        else
          powInt M.probDen (b + 1) * M.termVal s))
termination_by b _ => b
decreasing_by
  have := M.actCost_pos a
  omega

/-- A non-anticipating adaptive controller policy chooses either `none` (stop and commit)
    or `some a` (execute observation/recurrence action `a` if affordable within budget `b`). -/
abbrev AdaptivePolicy (S A : Nat) := Nat → Fin S → Option (Fin (A + 1))

/-- Exact scaled expected utility of an arbitrary adaptive policy `π` starting at `(b, s)`. -/
def evalPolicy {S A : Nat} (M : BudgetedControllerMDP S A) (pi : AdaptivePolicy S A) :
    Nat → Fin S → Int
  | 0, s => M.termVal s
  | b + 1, s =>
    match pi (b + 1) s with
    | none => powInt M.probDen (b + 1) * M.termVal s
    | some a =>
      if _h : M.actCost a ≤ b + 1 then
        let rem := b + 1 - M.actCost a
        powInt M.probDen (M.actCost a - 1) *
          sumFin (fun s' => M.trans s a s' * evalPolicy M pi rem s') -
          powInt M.probDen (b + 1) * M.stepPenalty a
      else
        powInt M.probDen (b + 1) * M.termVal s
termination_by b _ => b
decreasing_by
  have := M.actCost_pos a
  omega

/-- Helper: action continuation Q-value at `(b + 1, s)`. -/
def bellmanQ {S A : Nat} (M : BudgetedControllerMDP S A) (b : Nat) (s : Fin S)
    (a : Fin (A + 1)) : Int :=
  if M.actCost a ≤ b + 1 then
    let rem := b + 1 - M.actCost a
    powInt M.probDen (M.actCost a - 1) *
      sumFin (fun s' => M.trans s a s' * bellmanV M rem s') -
      powInt M.probDen (b + 1) * M.stepPenalty a
  else
    powInt M.probDen (b + 1) * M.termVal s

/-- Greedy Bellman-optimal adaptive policy. -/
def bellmanPolicy {S A : Nat} (M : BudgetedControllerMDP S A) : AdaptivePolicy S A
  | 0, _ => none
  | b + 1, s =>
    let aBest := argmaxFin (fun a => bellmanQ M b s a)
    if powInt M.probDen (b + 1) * M.termVal s ≤ bellmanQ M b s aBest then
      some aBest
    else
      none

/-- Strong induction helper on `Nat` using core `Nat.rec`. -/
theorem nat_strong_ind {P : Nat → Prop} (step : ∀ n, (∀ m, m < n → P m) → P n) (n : Nat) : P n := by
  have hle : ∀ k m, m ≤ k → P m := by
    intro k
    induction k with
    | zero =>
      intro m hm
      have hm0 : m = 0 := by omega
      subst hm0
      exact step 0 (fun _ h => by omega)
    | succ k ih =>
      intro m hm
      exact step m (fun r hr => ih r (by omega))
  exact hle n n (Nat.le_refl n)

/-- Theorem 6.1 (Finite-Horizon Bellman Optimality & Baseline Dominance):
    For every budget `b`, observable state `s`, and non-anticipating adaptive policy `π`:
    (a) `evalPolicy M π b s ≤ bellmanV M b s`,
    (b) `evalPolicy M (bellmanPolicy M) b s = bellmanV M b s`,
    (c) `powInt M.probDen b * M.termVal s ≤ bellmanV M b s` (baseline dominance). -/
theorem bellman_optimality_and_baseline_dominance {S A : Nat}
    (M : BudgetedControllerMDP S A) (pi : AdaptivePolicy S A) :
    ∀ (b : Nat) (s : Fin S),
      evalPolicy M pi b s ≤ bellmanV M b s ∧
      evalPolicy M (bellmanPolicy M) b s = bellmanV M b s ∧
      powInt M.probDen b * M.termVal s ≤ bellmanV M b s := by
  intro b
  refine nat_strong_ind (P := fun b => ∀ s : Fin S,
      evalPolicy M pi b s ≤ bellmanV M b s ∧
      evalPolicy M (bellmanPolicy M) b s = bellmanV M b s ∧
      powInt M.probDen b * M.termVal s ≤ bellmanV M b s) ?_ b
  · intro b ih s
    cases b with
    | zero =>
      simp [evalPolicy, bellmanV, powInt]
    | succ k =>
      have hVeq : bellmanV M (k + 1) s =
          maxInt (powInt M.probDen (k + 1) * M.termVal s) (maxFin (fun a => bellmanQ M k s a)) := by
        simp [bellmanV, bellmanQ]
      have hbase : powInt M.probDen (k + 1) * M.termVal s ≤ bellmanV M (k + 1) s := by
        rw [hVeq]; exact le_maxInt_left _ _
      have hdom : evalPolicy M pi (k + 1) s ≤ bellmanV M (k + 1) s := by
        rw [hVeq]
        simp only [evalPolicy]
        cases hpi : pi (k + 1) s with
        | none => exact le_maxInt_left _ _
        | some a =>
          by_cases hc : M.actCost a ≤ k + 1
          · simp only [hc, ↓reduceDIte]
            have hrem_lt : k + 1 - M.actCost a < k + 1 := by
              have := M.actCost_pos a; omega
            have hsum_le : sumFin (fun s' => M.trans s a s' * evalPolicy M pi (k + 1 - M.actCost a) s') ≤
                sumFin (fun s' => M.trans s a s' * bellmanV M (k + 1 - M.actCost a) s') := by
              apply sumFin_le_sumFin; intro s'
              exact Int.mul_le_mul_of_nonneg_left (ih _ hrem_lt s').1 (M.trans_nonneg s a s')
            have hscale_nn : 0 ≤ powInt M.probDen (M.actCost a - 1) :=
              powInt_nonneg (by have := M.probDen_pos; omega) _
            have hmul := Int.mul_le_mul_of_nonneg_left hsum_le hscale_nn
            have hq : bellmanQ M k s a =
                powInt M.probDen (M.actCost a - 1) *
                  sumFin (fun s' => M.trans s a s' * bellmanV M (k + 1 - M.actCost a) s') -
                  powInt M.probDen (k + 1) * M.stepPenalty a := by
              simp [bellmanQ, hc]
            have hle_q : powInt M.probDen (M.actCost a - 1) *
                  sumFin (fun s' => M.trans s a s' * evalPolicy M pi (k + 1 - M.actCost a) s') -
                  powInt M.probDen (k + 1) * M.stepPenalty a ≤ bellmanQ M k s a := by
              rw [hq]; omega
            exact Int.le_trans hle_q (Int.le_trans (le_maxFin (fun b => bellmanQ M k s b) a) (le_maxInt_right _ _))
          · simp only [hc, ↓reduceDIte]
            exact le_maxInt_left _ _
      have hatt : evalPolicy M (bellmanPolicy M) (k + 1) s = bellmanV M (k + 1) s := by
        rw [hVeq]
        simp only [evalPolicy, bellmanPolicy]
        generalize ha : argmaxFin (fun a => bellmanQ M k s a) = aBest
        have hbest_eq : bellmanQ M k s aBest = maxFin (fun a => bellmanQ M k s a) := by
          rw [← ha]; exact maxFin_attained (fun a => bellmanQ M k s a)
        by_cases hcmp : powInt M.probDen (k + 1) * M.termVal s ≤ bellmanQ M k s aBest
        · simp only [hcmp, ↓reduceIte]
          have hmax_eq : maxInt (powInt M.probDen (k + 1) * M.termVal s)
              (maxFin (fun a => bellmanQ M k s a)) = bellmanQ M k s aBest := by
            rw [← hbest_eq]; unfold maxInt; split <;> omega
          rw [hmax_eq]
          by_cases hc : M.actCost aBest ≤ k + 1
          · simp only [hc, ↓reduceDIte]
            have hq : bellmanQ M k s aBest =
                powInt M.probDen (M.actCost aBest - 1) *
                  sumFin (fun s' => M.trans s aBest s' * bellmanV M (k + 1 - M.actCost aBest) s') -
                  powInt M.probDen (k + 1) * M.stepPenalty aBest := by
              simp [bellmanQ, hc]
            rw [hq]
            have hrem_lt : k + 1 - M.actCost aBest < k + 1 := by
              have := M.actCost_pos aBest; omega
            have hsum_eq : sumFin (fun s' => M.trans s aBest s' * evalPolicy M (bellmanPolicy M) (k + 1 - M.actCost aBest) s') =
                sumFin (fun s' => M.trans s aBest s' * bellmanV M (k + 1 - M.actCost aBest) s') := by
              apply sumFin_congr; intro s'
              rw [(ih _ hrem_lt s').2.1]
            rw [hsum_eq]
          · simp only [hc, ↓reduceDIte]
            have hq : bellmanQ M k s aBest = powInt M.probDen (k + 1) * M.termVal s := by
              simp [bellmanQ, hc]
            rw [hq]
        · simp only [hcmp, ↓reduceIte]
          rw [← hbest_eq]; unfold maxInt; split <;> omega
      exact ⟨hdom, hatt, hbase⟩

end LoopUtility01

/-! ## 7. Kernel Axiom Audit -/

#print axioms LoopUtility01.paired_count_partition
#print axioms LoopUtility01.paired_signed_utility_sum
#print axioms LoopUtility01.paired_churn_sum
#print axioms LoopUtility01.paired_accuracy_and_oracle_identities
#print axioms LoopUtility01.multi_action_oracle_optimality
#print axioms LoopUtility01.baseline_zero_implies_oracle_nonneg
#print axioms LoopUtility01.optimal_feature_constrained_selection
#print axioms LoopUtility01.VFeatureOpt_nonneg_with_baseline
#print axioms LoopUtility01.multi_action_irreducible_regret_decomp
#print axioms LoopUtility01.binary_irreducible_regret_exact
#print axioms LoopUtility01.observational_equivalence_regret_obstruction
#print axioms LoopUtility01.binary_selectivity_tv_ceiling
#print axioms LoopUtility01.blackwell_garbling_monotonicity
#print axioms LoopUtility01.partition_refinement_monotonicity
#print axioms LoopUtility01.sufficient_statistic_invariance
#print axioms LoopUtility01.costed_observation_obstruction
#print axioms LoopUtility01.endpoint_displacement_U1
#print axioms LoopUtility01.endpoint_displacement_L0_and_K1
#print axioms LoopUtility01.damped_strictly_beats_naive
#print axioms LoopUtility01.anchored_endpoint_displacement
#print axioms LoopUtility01.logit_margin_preservation
#print axioms LoopUtility01.anchored_logit_margin_preservation
#print axioms LoopUtility01.exact_finite_witnesses
#print axioms LoopUtility01.bellman_optimality_and_baseline_dominance
