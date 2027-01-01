/-
  DarbouxIdentity.lean — Standalone pure Lean 4.35.0 formalization for BD-COMPACT-01.

  Zero external dependencies (pure Lean 4 core / Init), zero sorry, zero admit,
  zero unsafe, zero native_decide, standard axioms only.

  Pinned upstream references (context only; not imported here):
  - Astra KdV-07: MoralityLabAI/RSITopology @ b2bc6bfff489c2cb32d8029b6f3cef705a17e407
    (research/kdv-holonomy-01/fixed/README.md, research/kdv-holonomy-01/FixedKP.lean)
  - Lean-CGRT-SOAK-02: MoralityLabAI/LoopedTransformers @ 4ae41fdca531cf54483dea8d97f31a11efe2c77e

  Fidelity boundary:
  - FixedKP.lean certifies a fixed rational transverse KP field attaining exact depth
    H = 2L, B_min = L + 3, H/B_min -> 2; it does NOT prove matrix Darboux compression.
  - This file machine-checks:
      1. Rectangular factor identity: A * (B * A + lam * I_n) = (A * B + lam * I_m) * A
         (and dual) over any commutative ring R and all finite m, n : Nat.
      2. Finite-horizon power intertwining (all t : Nat), polynomial intertwining,
         and readout preservation under C_t = C_s * A.
      3. Over any field K, constructive bijection of ALL nonzero generalized eigenspaces
         ker((B*A - mu*I_n)^k) ≃ ker((A*B - mu*I_m)^k) for all mu ≠ 0 and k : Nat
         (implying identical nonzero eigenvalues, multiplicities, and Jordan blocks),
         plus shifted transfer away from lam (mu ≠ lam).
      4. Six exact counterexample witnesses over Int separating common nonzero spectrum
         from: (a) zero-mode nilpotent index, (b) unbounded nonnormal transient norm growth,
         (c) readout/kernel blind spot, (d) ReLU non-commutation, (e) local-Jacobian vs
         nonlinear trajectory divergence, and (f) the mu = lam shift blind spot.
-/

set_option autoImplicit false

namespace BDCompact01

structure CommRingOps (R : Type) where
  zero : R
  one  : R
  add  : R → R → R
  mul  : R → R → R
  neg  : R → R
  add_assoc    : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm     : ∀ a b, add a b = add b a
  zero_add     : ∀ a, add zero a = a
  add_neg      : ∀ a, add a (neg a) = zero
  mul_assoc    : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm     : ∀ a b, mul a b = mul b a
  one_mul      : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)

structure FieldOps (R : Type) extends CommRingOps R where
  inv : R → R
  mul_inv_cancel : ∀ a, a ≠ zero → mul a (inv a) = one
  one_ne_zero    : one ≠ zero

section RingTheory

variable {R : Type} (C : CommRingOps R)

def rSub (a b : R) : R := C.add a (C.neg b)

theorem add_zero (a : R) : C.add a C.zero = a := by
  rw [C.add_comm, C.zero_add]

theorem neg_add (a : R) : C.add (C.neg a) a = C.zero := by
  rw [C.add_comm, C.add_neg]

theorem mul_one (a : R) : C.mul a C.one = a := by
  rw [C.mul_comm, C.one_mul]

theorem right_distrib (a b c : R) :
    C.mul (C.add a b) c = C.add (C.mul a c) (C.mul b c) := by
  rw [C.mul_comm, C.left_distrib, C.mul_comm c a, C.mul_comm c b]

theorem add_left_cancel {a b c : R} (h : C.add a b = C.add a c) : b = c := by
  have h1 := congrArg (C.add (C.neg a)) h
  rw [← C.add_assoc, ← C.add_assoc, neg_add C, C.zero_add, C.zero_add] at h1
  exact h1

theorem mul_zero (a : R) : C.mul a C.zero = C.zero := by
  have h : C.add (C.mul a C.zero) C.zero = C.add (C.mul a C.zero) (C.mul a C.zero) := by
    rw [add_zero C, ← C.left_distrib, C.zero_add]
  exact (add_left_cancel C h).symm

theorem zero_mul (a : R) : C.mul C.zero a = C.zero := by
  rw [C.mul_comm, mul_zero C]

theorem neg_eq_of_add_eq_zero {a b : R} (h : C.add a b = C.zero) : b = C.neg a := by
  apply add_left_cancel C (a := a)
  rw [h, C.add_neg]

theorem mul_neg (a b : R) : C.mul a (C.neg b) = C.neg (C.mul a b) := by
  apply neg_eq_of_add_eq_zero C
  rw [← C.left_distrib, C.add_neg, mul_zero C]

theorem neg_mul (a b : R) : C.mul (C.neg a) b = C.neg (C.mul a b) := by
  rw [C.mul_comm, mul_neg C, C.mul_comm]

theorem neg_zero : C.neg C.zero = C.zero := by
  have h := C.add_neg C.zero
  rw [C.zero_add] at h
  exact h

theorem neg_neg (a : R) : C.neg (C.neg a) = a :=
  (neg_eq_of_add_eq_zero C (neg_add C a)).symm

theorem neg_add_distrib (a b : R) :
    C.neg (C.add a b) = C.add (C.neg a) (C.neg b) := by
  symm
  apply neg_eq_of_add_eq_zero C
  calc
    C.add (C.add a b) (C.add (C.neg a) (C.neg b))
      = C.add a (C.add b (C.add (C.neg a) (C.neg b))) := C.add_assoc _ _ _
    _ = C.add a (C.add (C.add b (C.neg b)) (C.neg a)) := by
          congr 1; rw [C.add_comm (C.neg a) (C.neg b), ← C.add_assoc]
    _ = C.add a (C.neg a) := by rw [C.add_neg, C.zero_add]
    _ = C.zero := C.add_neg a

/-! ## Finite sums over `Fin n` -/

def sumFin : (n : Nat) → (Fin n → R) → R
  | 0, _     => C.zero
  | n + 1, f => C.add (f ⟨0, Nat.zero_lt_succ n⟩) (sumFin n (fun i => f i.succ))

theorem sumFin_zero (n : Nat) : sumFin C n (fun _ => C.zero) = C.zero := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih, C.zero_add]

theorem sumFin_congr {n : Nat} {f g : Fin n → R} (h : ∀ i, f i = g i) :
    sumFin C n f = sumFin C n g := by
  rw [funext h]

theorem sumFin_add (n : Nat) (f g : Fin n → R) :
    sumFin C n (fun i => C.add (f i) (g i)) = C.add (sumFin C n f) (sumFin C n g) := by
  induction n with
  | zero => simp only [sumFin]; rw [C.zero_add]
  | succ n ih =>
    simp only [sumFin]
    rw [ih]
    calc
      C.add (C.add (f ⟨0, Nat.zero_lt_succ n⟩) (g ⟨0, Nat.zero_lt_succ n⟩))
            (C.add (sumFin C n (fun i => f i.succ)) (sumFin C n (fun i => g i.succ)))
        = C.add (f ⟨0, Nat.zero_lt_succ n⟩)
            (C.add (g ⟨0, Nat.zero_lt_succ n⟩)
              (C.add (sumFin C n (fun i => f i.succ)) (sumFin C n (fun i => g i.succ)))) :=
            C.add_assoc _ _ _
      _ = C.add (f ⟨0, Nat.zero_lt_succ n⟩)
            (C.add (sumFin C n (fun i => f i.succ))
              (C.add (g ⟨0, Nat.zero_lt_succ n⟩) (sumFin C n (fun i => g i.succ)))) := by
            congr 1
            rw [← C.add_assoc (g ⟨0, Nat.zero_lt_succ n⟩),
                C.add_comm (g ⟨0, Nat.zero_lt_succ n⟩),
                C.add_assoc]
      _ = C.add (C.add (f ⟨0, Nat.zero_lt_succ n⟩) (sumFin C n (fun i => f i.succ)))
                (C.add (g ⟨0, Nat.zero_lt_succ n⟩) (sumFin C n (fun i => g i.succ))) :=
            (C.add_assoc _ _ _).symm

theorem sumFin_neg (n : Nat) (f : Fin n → R) :
    sumFin C n (fun i => C.neg (f i)) = C.neg (sumFin C n f) := by
  induction n with
  | zero => simp only [sumFin]; exact (neg_zero C).symm
  | succ n ih =>
    simp only [sumFin]
    rw [ih, neg_add_distrib C]

theorem mul_sumFin (n : Nat) (a : R) (f : Fin n → R) :
    C.mul a (sumFin C n f) = sumFin C n (fun i => C.mul a (f i)) := by
  induction n with
  | zero => simp only [sumFin]; exact mul_zero C a
  | succ n ih => simp only [sumFin]; rw [C.left_distrib, ih]

theorem sumFin_mul (n : Nat) (f : Fin n → R) (a : R) :
    C.mul (sumFin C n f) a = sumFin C n (fun i => C.mul (f i) a) := by
  induction n with
  | zero => simp only [sumFin]; exact zero_mul C a
  | succ n ih => simp only [sumFin]; rw [right_distrib C, ih]

theorem sumFin_swap (m n : Nat) (f : Fin m → Fin n → R) :
    sumFin C m (fun i => sumFin C n (fun j => f i j)) =
    sumFin C n (fun j => sumFin C m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumFin]
    exact (sumFin_zero C n).symm
  | succ m ih =>
    simp only [sumFin]
    rw [ih, ← sumFin_add C]

theorem sumFin_delta_left {n : Nat} (k : Fin n) (f : Fin n → R) :
    sumFin C n (fun i => C.mul (if i = k then C.one else C.zero) (f i)) = f k := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    refine Fin.cases ?_ ?_ k
    · simp only [sumFin]
      have h0 : (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) = 0 := rfl
      rw [h0, ite_eq_left rfl, C.one_mul]
      have htail :
          sumFin C n (fun i : Fin n =>
            C.mul (if i.succ = (0 : Fin (n + 1)) then C.one else C.zero) (f i.succ)) = C.zero := by
        rw [sumFin_congr C (g := fun _ => C.zero) (fun i => by
          rw [ite_eq_right (Fin.succ_ne_zero i), zero_mul C])]
        exact sumFin_zero C n
      rw [htail, add_zero C]
    · intro k'
      simp only [sumFin]
      have h0 : (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) ≠ k'.succ :=
        fun h => Fin.succ_ne_zero k' h.symm
      rw [ite_eq_right h0, zero_mul C, C.zero_add]
      have hstep :
          sumFin C n (fun i : Fin n =>
            C.mul (if i.succ = k'.succ then C.one else C.zero) (f i.succ)) =
          sumFin C n (fun i : Fin n =>
            C.mul (if i = k' then C.one else C.zero) (f i.succ)) :=
        sumFin_congr C (fun i => by
          have : (i.succ = k'.succ) ↔ (i = k') := Fin.succ_inj
          simp [this])
      rw [hstep]
      exact ih k' (fun i => f i.succ)

theorem sumFin_delta_right {n : Nat} (k : Fin n) (f : Fin n → R) :
    sumFin C n (fun i => C.mul (f i) (if i = k then C.one else C.zero)) = f k := by
  have heq : (fun i => C.mul (f i) (if i = k then C.one else C.zero)) =
             (fun i => C.mul (if i = k then C.one else C.zero) (f i)) := by
    funext i; exact C.mul_comm _ _
  rw [heq]
  exact sumFin_delta_left C k f

/-! ## Finite rectangular matrices and vectors -/

def Mat (R : Type) (m n : Nat) : Type := Fin m → Fin n → R
def Vec (R : Type) (n : Nat) : Type := Fin n → R

def mZero (m n : Nat) : Mat R m n := fun _ _ => C.zero
def vZero (n : Nat) : Vec R n := fun _ => C.zero
def mId (n : Nat) : Mat R n n := fun i j => if i = j then C.one else C.zero
def mAdd {m n : Nat} (X Y : Mat R m n) : Mat R m n := fun i j => C.add (X i j) (Y i j)
def mNeg {m n : Nat} (X : Mat R m n) : Mat R m n := fun i j => C.neg (X i j)
def mSub {m n : Nat} (X Y : Mat R m n) : Mat R m n := mAdd C X (mNeg C Y)
def mSmul {m n : Nat} (s : R) (X : Mat R m n) : Mat R m n := fun i j => C.mul s (X i j)
def vAdd {n : Nat} (x y : Vec R n) : Vec R n := fun i => C.add (x i) (y i)
def vNeg {n : Nat} (x : Vec R n) : Vec R n := fun i => C.neg (x i)
def vSub {n : Nat} (x y : Vec R n) : Vec R n := vAdd C x (vNeg C y)
def vSmul {n : Nat} (s : R) (x : Vec R n) : Vec R n := fun i => C.mul s (x i)

def mMul {m n p : Nat} (X : Mat R m n) (Y : Mat R n p) : Mat R m p :=
  fun i k => sumFin C n (fun j => C.mul (X i j) (Y j k))

def mulVec {m n : Nat} (X : Mat R m n) (v : Vec R n) : Vec R m :=
  fun i => sumFin C n (fun j => C.mul (X i j) (v j))

def mPow {n : Nat} (M : Mat R n n) : Nat → Mat R n n
  | 0     => mId C n
  | t + 1 => mMul C M (mPow M t)

theorem mAdd_assoc {m n : Nat} (X Y Z : Mat R m n) :
    mAdd C (mAdd C X Y) Z = mAdd C X (mAdd C Y Z) := by
  funext i j; exact C.add_assoc _ _ _

theorem mAdd_zero {m n : Nat} (X : Mat R m n) : mAdd C X (mZero C m n) = X := by
  funext i j; exact add_zero C (X i j)

theorem mZero_add {m n : Nat} (X : Mat R m n) : mAdd C (mZero C m n) X = X := by
  funext i j; exact C.zero_add (X i j)

theorem mSmul_smul {m n : Nat} (a b : R) (X : Mat R m n) :
    mSmul C a (mSmul C b X) = mSmul C (C.mul a b) X := by
  funext i j; simp only [mSmul]; exact (C.mul_assoc _ _ _).symm

theorem mSmul_one {m n : Nat} (X : Mat R m n) : mSmul C C.one X = X := by
  funext i j; simp only [mSmul]; exact C.one_mul _

theorem mMul_assoc {m n p q : Nat}
    (X : Mat R m n) (Y : Mat R n p) (Z : Mat R p q) :
    mMul C (mMul C X Y) Z = mMul C X (mMul C Y Z) := by
  funext i l
  simp only [mMul]
  calc
    sumFin C p (fun k => C.mul (sumFin C n (fun j => C.mul (X i j) (Y j k))) (Z k l))
      = sumFin C p (fun k => sumFin C n (fun j => C.mul (C.mul (X i j) (Y j k)) (Z k l))) :=
          sumFin_congr C (fun k => sumFin_mul C n _ _)
    _ = sumFin C n (fun j => sumFin C p (fun k => C.mul (C.mul (X i j) (Y j k)) (Z k l))) :=
          (sumFin_swap C n p _).symm
    _ = sumFin C n (fun j => sumFin C p (fun k => C.mul (X i j) (C.mul (Y j k) (Z k l)))) :=
          sumFin_congr C (fun j => sumFin_congr C (fun k => C.mul_assoc _ _ _))
    _ = sumFin C n (fun j => C.mul (X i j) (sumFin C p (fun k => C.mul (Y j k) (Z k l)))) :=
          sumFin_congr C (fun j => (mul_sumFin C p _ _).symm)

theorem mMul_add {m n p : Nat} (X : Mat R m n) (Y Z : Mat R n p) :
    mMul C X (mAdd C Y Z) = mAdd C (mMul C X Y) (mMul C X Z) := by
  funext i k
  simp only [mMul, mAdd]
  calc
    sumFin C n (fun j => C.mul (X i j) (C.add (Y j k) (Z j k)))
      = sumFin C n (fun j => C.add (C.mul (X i j) (Y j k)) (C.mul (X i j) (Z j k))) :=
          sumFin_congr C (fun j => C.left_distrib _ _ _)
    _ = C.add (sumFin C n (fun j => C.mul (X i j) (Y j k)))
              (sumFin C n (fun j => C.mul (X i j) (Z j k))) :=
          sumFin_add C n _ _

theorem mAdd_mul {m n p : Nat} (X Y : Mat R m n) (Z : Mat R n p) :
    mMul C (mAdd C X Y) Z = mAdd C (mMul C X Z) (mMul C Y Z) := by
  funext i k
  simp only [mMul, mAdd]
  calc
    sumFin C n (fun j => C.mul (C.add (X i j) (Y i j)) (Z j k))
      = sumFin C n (fun j => C.add (C.mul (X i j) (Z j k)) (C.mul (Y i j) (Z j k))) :=
          sumFin_congr C (fun j => right_distrib C _ _ _)
    _ = C.add (sumFin C n (fun j => C.mul (X i j) (Z j k)))
              (sumFin C n (fun j => C.mul (Y i j) (Z j k))) :=
          sumFin_add C n _ _

theorem mMul_id {m n : Nat} (X : Mat R m n) : mMul C X (mId C n) = X := by
  funext i k
  simp only [mMul, mId]
  exact sumFin_delta_right C k (fun j => X i j)

theorem mId_mul {m n : Nat} (X : Mat R m n) : mMul C (mId C m) X = X := by
  funext i k
  simp only [mMul, mId]
  have heq : (fun j : Fin m => C.mul (if i = j then C.one else C.zero) (X j k)) =
             (fun j : Fin m => C.mul (if j = i then C.one else C.zero) (X j k)) := by
    funext j
    by_cases h : i = j
    · rw [ite_eq_left h, ite_eq_left h.symm]
    · rw [ite_eq_right h, ite_eq_right (fun hs => h hs.symm)]
  rw [heq]
  exact sumFin_delta_left C i (fun j => X j k)

theorem mMul_smul {m n p : Nat} (s : R) (X : Mat R m n) (Y : Mat R n p) :
    mMul C X (mSmul C s Y) = mSmul C s (mMul C X Y) := by
  funext i k
  simp only [mMul, mSmul]
  rw [mul_sumFin C]
  refine sumFin_congr C (fun j => ?_)
  rw [← C.mul_assoc, C.mul_comm (X i j) s, C.mul_assoc]

theorem mSmul_mul {m n p : Nat} (s : R) (X : Mat R m n) (Y : Mat R n p) :
    mMul C (mSmul C s X) Y = mSmul C s (mMul C X Y) := by
  funext i k
  simp only [mMul, mSmul]
  rw [mul_sumFin C]
  exact sumFin_congr C (fun j => C.mul_assoc s (X i j) (Y j k))

theorem mMul_neg {m n p : Nat} (X : Mat R m n) (Y : Mat R n p) :
    mMul C X (mNeg C Y) = mNeg C (mMul C X Y) := by
  funext i k
  simp only [mMul, mNeg]
  rw [← sumFin_neg C]
  exact sumFin_congr C (fun j => mul_neg C _ _)

theorem mMul_zero_right {m n p : Nat} (X : Mat R m n) :
    mMul C X (mZero C n p) = mZero C m p := by
  funext i k
  simp only [mMul, mZero]
  rw [sumFin_congr C (g := fun _ => C.zero) (fun j => mul_zero C _)]
  exact sumFin_zero C n

theorem mMul_zero_left {m n p : Nat} (Y : Mat R n p) :
    mMul C (mZero C m n) Y = mZero C m p := by
  funext i k
  simp only [mMul, mZero]
  rw [sumFin_congr C (g := fun _ => C.zero) (fun j => zero_mul C _)]
  exact sumFin_zero C n

theorem mulVec_mul {m n p : Nat}
    (X : Mat R m n) (Y : Mat R n p) (v : Vec R p) :
    mulVec C (mMul C X Y) v = mulVec C X (mulVec C Y v) := by
  funext i
  simp only [mulVec, mMul]
  calc
    sumFin C p (fun k => C.mul (sumFin C n (fun j => C.mul (X i j) (Y j k))) (v k))
      = sumFin C p (fun k => sumFin C n (fun j => C.mul (C.mul (X i j) (Y j k)) (v k))) :=
          sumFin_congr C (fun k => sumFin_mul C n _ _)
    _ = sumFin C n (fun j => sumFin C p (fun k => C.mul (C.mul (X i j) (Y j k)) (v k))) :=
          (sumFin_swap C n p _).symm
    _ = sumFin C n (fun j => sumFin C p (fun k => C.mul (X i j) (C.mul (Y j k) (v k)))) :=
          sumFin_congr C (fun j => sumFin_congr C (fun k => C.mul_assoc _ _ _))
    _ = sumFin C n (fun j => C.mul (X i j) (sumFin C p (fun k => C.mul (Y j k) (v k)))) :=
          sumFin_congr C (fun j => (mul_sumFin C p _ _).symm)

theorem mulVec_add {m n : Nat} (X : Mat R m n) (u v : Vec R n) :
    mulVec C X (vAdd C u v) = vAdd C (mulVec C X u) (mulVec C X v) := by
  funext i; simp only [mulVec, vAdd]; rw [← sumFin_add C]
  exact sumFin_congr C (fun j => C.left_distrib _ _ _)

theorem mulVec_matAdd {m n : Nat} (X Y : Mat R m n) (v : Vec R n) :
    mulVec C (mAdd C X Y) v = vAdd C (mulVec C X v) (mulVec C Y v) := by
  funext i; simp only [mulVec, mAdd, vAdd]; rw [← sumFin_add C]
  exact sumFin_congr C (fun j => right_distrib C _ _ _)

theorem mulVec_neg {m n : Nat} (X : Mat R m n) (v : Vec R n) :
    mulVec C X (vNeg C v) = vNeg C (mulVec C X v) := by
  funext i; simp only [mulVec, vNeg]; rw [← sumFin_neg C]
  exact sumFin_congr C (fun j => mul_neg C _ _)

theorem mulVec_matNeg {m n : Nat} (X : Mat R m n) (v : Vec R n) :
    mulVec C (mNeg C X) v = vNeg C (mulVec C X v) := by
  funext i; simp only [mulVec, mNeg, vNeg]; rw [← sumFin_neg C]
  exact sumFin_congr C (fun j => neg_mul C _ _)

theorem mulVec_smul {m n : Nat} (X : Mat R m n) (s : R) (v : Vec R n) :
    mulVec C X (vSmul C s v) = vSmul C s (mulVec C X v) := by
  funext i; simp only [mulVec, vSmul]; rw [mul_sumFin C]
  refine sumFin_congr C (fun j => ?_)
  rw [← C.mul_assoc, C.mul_comm (X i j) s, C.mul_assoc]

theorem mulVec_matSmul {m n : Nat} (s : R) (X : Mat R m n) (v : Vec R n) :
    mulVec C (mSmul C s X) v = vSmul C s (mulVec C X v) := by
  funext i; simp only [mulVec, mSmul, vSmul]; rw [mul_sumFin C]
  exact sumFin_congr C (fun j => C.mul_assoc s (X i j) (v j))

theorem mulVec_id {n : Nat} (v : Vec R n) : mulVec C (mId C n) v = v := by
  funext i; simp only [mulVec, mId]
  have heq : (fun j : Fin n => C.mul (if i = j then C.one else C.zero) (v j)) =
             (fun j : Fin n => C.mul (if j = i then C.one else C.zero) (v j)) := by
    funext j
    by_cases h : i = j
    · rw [ite_eq_left h, ite_eq_left h.symm]
    · rw [ite_eq_right h, ite_eq_right (fun hs => h hs.symm)]
  rw [heq]
  exact sumFin_delta_left C i v

theorem mulVec_zero {m n : Nat} (X : Mat R m n) :
    mulVec C X (vZero C n) = vZero C m := by
  funext i; simp only [mulVec, vZero]
  rw [sumFin_congr C (g := fun _ => C.zero) (fun j => mul_zero C _)]
  exact sumFin_zero C n

/-! ## Core Darboux rectangular factor identities -/

/-- **Main rectangular Darboux factor identity:**
    `A * (B * A + lam * I_n) = (A * B + lam * I_m) * A` for ALL finite `m, n : Nat` and `lam : R`. -/
theorem intertwine_factor {m n : Nat} (A : Mat R m n) (B : Mat R n m) (lam : R) :
    mMul C A (mAdd C (mMul C B A) (mSmul C lam (mId C n))) =
    mMul C (mAdd C (mMul C A B) (mSmul C lam (mId C m))) A := by
  rw [mMul_add C, mAdd_mul C, ← mMul_assoc C, mMul_smul C, mMul_id C, mSmul_mul C, mId_mul C]

/-- Dual rectangular Darboux factor identity intertwining via `B`. -/
theorem intertwine_factor_dual {m n : Nat} (A : Mat R m n) (B : Mat R n m) (lam : R) :
    mMul C B (mAdd C (mMul C A B) (mSmul C lam (mId C m))) =
    mMul C (mAdd C (mMul C B A) (mSmul C lam (mId C n))) B :=
  intertwine_factor C B A lam

theorem intertwine_pow_general {m n : Nat}
    (A : Mat R m n) (L : Mat R n n) (L' : Mat R m m)
    (h : mMul C A L = mMul C L' A) (t : Nat) :
    mMul C A (mPow C L t) = mMul C (mPow C L' t) A := by
  induction t with
  | zero => simp only [mPow]; rw [mMul_id C, mId_mul C]
  | succ t ih =>
    simp only [mPow]
    rw [← mMul_assoc C, h, mMul_assoc C, ih, ← mMul_assoc C]

/-- **Finite-horizon Darboux intertwining for EVERY rollout depth `t : Nat`.** -/
theorem intertwine_pow {m n : Nat} (A : Mat R m n) (B : Mat R n m) (lam : R) (t : Nat) :
    mMul C A (mPow C (mAdd C (mMul C B A) (mSmul C lam (mId C n))) t) =
    mMul C (mPow C (mAdd C (mMul C A B) (mSmul C lam (mId C m))) t) A :=
  intertwine_pow_general C A _ _ (intertwine_factor C A B lam) t

/-- Exact vector rollout intertwining at every horizon `t : Nat`. -/
theorem intertwine_matVec_pow {m n : Nat} (A : Mat R m n) (B : Mat R n m)
    (lam : R) (t : Nat) (x : Vec R n) :
    mulVec C A (mulVec C (mPow C (mAdd C (mMul C B A) (mSmul C lam (mId C n))) t) x) =
    mulVec C (mPow C (mAdd C (mMul C A B) (mSmul C lam (mId C m))) t) (mulVec C A x) := by
  rw [← mulVec_mul C, intertwine_pow C A B lam t, mulVec_mul C]

/-- Exact readout preservation holds when the teacher readout factors through `A` (`C_t = C_s * A`). -/
theorem intertwine_readout {m n p : Nat}
    (A : Mat R m n) (B : Mat R n m) (C_s : Mat R p m)
    (lam : R) (t : Nat) (x : Vec R n) :
    mulVec C (mMul C C_s A)
      (mulVec C (mPow C (mAdd C (mMul C B A) (mSmul C lam (mId C n))) t) x) =
    mulVec C C_s
      (mulVec C (mPow C (mAdd C (mMul C A B) (mSmul C lam (mId C m))) t) (mulVec C A x)) := by
  rw [mulVec_mul C, intertwine_matVec_pow C A B lam t x]

/-- Subtracted shift intertwining: `A * (B*A - mu*I_n)^k = (A*B - mu*I_m)^k * A`. -/
theorem intertwine_sub_pow {m n : Nat} (A : Mat R m n) (B : Mat R n m) (mu : R) (k : Nat) :
    mMul C A (mPow C (mSub C (mMul C B A) (mSmul C mu (mId C n))) k) =
    mMul C (mPow C (mSub C (mMul C A B) (mSmul C mu (mId C m))) k) A := by
  have hneg : ∀ d : Nat, mNeg C (mSmul C mu (mId C d)) = mSmul C (C.neg mu) (mId C d) := by
    intro d; funext i j; simp only [mNeg, mSmul]; exact (neg_mul C mu _).symm
  unfold mSub
  rw [hneg n, hneg m]
  exact intertwine_pow C A B (C.neg mu) k

/-! ## Polynomial intertwining & finite Neumann inverse -/

def evalPolyMat {n : Nat} (M : Mat R n n) : List R → Mat R n n
  | []      => mZero C n n
  | c :: cs => mAdd C (mSmul C c (mId C n)) (mMul C M (evalPolyMat M cs))

theorem intertwine_poly_general {m n : Nat}
    (A : Mat R m n) (L : Mat R n n) (L' : Mat R m m)
    (h : mMul C A L = mMul C L' A) (p : List R) :
    mMul C A (evalPolyMat C L p) = mMul C (evalPolyMat C L' p) A := by
  induction p with
  | nil => simp only [evalPolyMat]; rw [mMul_zero_right C, mMul_zero_left C]
  | cons c cs ih =>
    simp only [evalPolyMat]
    rw [mMul_add C, mAdd_mul C, mMul_smul C, mMul_id C, mSmul_mul C, mId_mul C]
    rw [← mMul_assoc C, h, mMul_assoc C, ih, ← mMul_assoc C]

theorem intertwine_poly {m n : Nat} (A : Mat R m n) (B : Mat R n m) (lam : R) (p : List R) :
    mMul C A (evalPolyMat C (mAdd C (mMul C B A) (mSmul C lam (mId C n))) p) =
    mMul C (evalPolyMat C (mAdd C (mMul C A B) (mSmul C lam (mId C m))) p) A :=
  intertwine_poly_general C A _ _ (intertwine_factor C A B lam) p

theorem mPow_comm_self {n : Nat} (M : Mat R n n) (k : Nat) :
    mMul C M (mPow C M k) = mMul C (mPow C M k) M := by
  induction k with
  | zero => simp only [mPow]; rw [mMul_id C, mId_mul C]
  | succ k ih =>
    simp only [mPow]
    calc
      mMul C M (mMul C M (mPow C M k))
        = mMul C M (mMul C (mPow C M k) M) := by rw [ih]
      _ = mMul C (mMul C M (mPow C M k)) M := (mMul_assoc C _ _ _).symm

theorem mPow_evalPoly_comm {n : Nat} (N : Mat R n n) (p : List R) (k : Nat) :
    mMul C (mPow C N k) (evalPolyMat C N p) = mMul C (evalPolyMat C N p) (mPow C N k) := by
  induction p with
  | nil => simp only [evalPolyMat]; rw [mMul_zero_right C, mMul_zero_left C]
  | cons c cs ih =>
    simp only [evalPolyMat]
    rw [mMul_add C, mAdd_mul C, mMul_smul C, mMul_id C, mSmul_mul C, mId_mul C]
    congr 1
    rw [← mMul_assoc C, ← mPow_comm_self C N k, mMul_assoc C, ih, ← mMul_assoc C]

def rPow (s : R) : Nat → R
  | 0     => C.one
  | k + 1 => C.mul s (rPow s k)

theorem mPow_smul {n : Nat} (s : R) (N : Mat R n n) (k : Nat) :
    mPow C (mSmul C s N) k = mSmul C (rPow C s k) (mPow C N k) := by
  induction k with
  | zero => simp only [mPow, rPow]; rw [mSmul_one C]
  | succ k ih =>
    simp only [mPow, rPow, ih]
    rw [mSmul_mul C, mMul_smul C, mSmul_smul C]

def neumannPoly (invMu : R) : Nat → List R
  | 0     => []
  | k + 1 => invMu :: (neumannPoly invMu k).map (C.mul (C.neg invMu))

theorem evalPolyMat_map_smul {n : Nat} (M : Mat R n n) (s : R) (p : List R) :
    evalPolyMat C M (p.map (C.mul s)) = mSmul C s (evalPolyMat C M p) := by
  induction p with
  | nil =>
    funext i j; simp only [List.map_nil, evalPolyMat, mSmul, mZero]
    exact (mul_zero C s).symm
  | cons c cs ih =>
    simp only [List.map_cons, evalPolyMat, ih]
    funext i j
    simp only [mAdd, mSmul, mMul]
    rw [C.left_distrib]
    congr 1
    · rw [C.mul_assoc]
    · rw [mul_sumFin C]
      refine sumFin_congr C (fun l => ?_)
      rw [← C.mul_assoc, C.mul_comm (M i l) s, C.mul_assoc]

theorem neumann_telescoping {n : Nat} (N : Mat R n n) (mu invMu : R)
    (hinv : C.mul mu invMu = C.one) (k : Nat) :
    mMul C (mAdd C (mSmul C mu (mId C n)) N) (evalPolyMat C N (neumannPoly C invMu k)) =
    mSub C (mId C n) (mPow C (mSmul C (C.neg invMu) N) k) := by
  induction k with
  | zero =>
    simp only [neumannPoly, evalPolyMat, mPow]
    rw [mMul_zero_right C]
    funext i j
    simp only [mSub, mAdd, mNeg, mZero]
    exact (C.add_neg (mId C n i j)).symm
  | succ k ih =>
    simp only [neumannPoly, evalPolyMat, mPow]
    rw [evalPolyMat_map_smul C]
    let Q := evalPolyMat C N (neumannPoly C invMu k)
    let s := C.neg invMu
    let L := mAdd C (mSmul C mu (mId C n)) N
    have hcomm : mMul C L N = mMul C N L := by
      simp only [L]
      rw [mAdd_mul C, mMul_add C, mSmul_mul C, mId_mul C, mMul_smul C, mMul_id C]
    have hpull : mMul C L (mMul C N (mSmul C s Q)) = mMul C (mSmul C s N) (mMul C L Q) := by
      calc
        mMul C L (mMul C N (mSmul C s Q))
          = mMul C (mMul C L N) (mSmul C s Q) := (mMul_assoc C L N _).symm
        _ = mMul C (mMul C N L) (mSmul C s Q) := by rw [hcomm]
        _ = mMul C N (mMul C L (mSmul C s Q)) := mMul_assoc C N L _
        _ = mMul C N (mSmul C s (mMul C L Q)) := by rw [mMul_smul C]
        _ = mSmul C s (mMul C N (mMul C L Q)) := mMul_smul C s N _
        _ = mMul C (mSmul C s N) (mMul C L Q) := (mSmul_mul C s N _).symm
    show mMul C L (mAdd C (mSmul C invMu (mId C n)) (mMul C N (mSmul C s Q))) = _
    rw [mMul_add C, mMul_smul C, mMul_id C, hpull, ih]
    simp only [L, mSub]
    have h1 : mSmul C invMu (mAdd C (mSmul C mu (mId C n)) N) =
              mAdd C (mId C n) (mSmul C invMu N) := by
      funext i j; simp only [mSmul, mAdd]
      rw [C.left_distrib, ← C.mul_assoc, C.mul_comm invMu mu, hinv, C.one_mul]
    rw [h1, mMul_add C (mSmul C s N), mMul_id C, mMul_neg C]
    have hcancel : mAdd C (mSmul C invMu N) (mSmul C s N) = mZero C n n := by
      funext i j; simp only [mAdd, mSmul, mZero, s]
      rw [neg_mul C]; exact C.add_neg _
    calc
      mAdd C (mAdd C (mId C n) (mSmul C invMu N))
             (mAdd C (mSmul C s N) (mNeg C (mMul C (mSmul C s N) (mPow C (mSmul C s N) k))))
        = mAdd C (mId C n)
            (mAdd C (mAdd C (mSmul C invMu N) (mSmul C s N))
              (mNeg C (mMul C (mSmul C s N) (mPow C (mSmul C s N) k)))) := by
            rw [mAdd_assoc C, ← mAdd_assoc C (mSmul C invMu N)]
      _ = mAdd C (mId C n) (mNeg C (mMul C (mSmul C s N) (mPow C (mSmul C s N) k))) := by
            rw [hcancel, mZero_add C]

end RingTheory

section FieldTheory

variable {K : Type} (F : FieldOps K)

theorem mul_eq_zero_right {a b : K} (ha : a ≠ F.zero) (h : F.mul a b = F.zero) : b = F.zero := by
  have h1 := congrArg (F.mul (F.inv a)) h
  rw [← F.mul_assoc, F.mul_comm (F.inv a) a, F.mul_inv_cancel a ha,
      F.one_mul, mul_zero F.toCommRingOps] at h1
  exact h1

/-- **Nonzero eigenvector transfer (`B*A → A*B`).** -/
theorem nonzero_eigenvector_transfer {m n : Nat}
    (A : Mat K m n) (B : Mat K n m) (mu : K) (v : Vec K n)
    (hmu : mu ≠ F.zero) (hv : v ≠ vZero F.toCommRingOps n)
    (heig : mulVec F.toCommRingOps (mMul F.toCommRingOps B A) v = vSmul F.toCommRingOps mu v) :
    mulVec F.toCommRingOps A v ≠ vZero F.toCommRingOps m ∧
    mulVec F.toCommRingOps (mMul F.toCommRingOps A B) (mulVec F.toCommRingOps A v) =
      vSmul F.toCommRingOps mu (mulVec F.toCommRingOps A v) := by
  constructor
  · intro hAv
    apply hv
    have h1 : vSmul F.toCommRingOps mu v = vZero F.toCommRingOps n := by
      rw [← heig, mulVec_mul F.toCommRingOps, hAv, mulVec_zero F.toCommRingOps]
    funext i
    exact mul_eq_zero_right F hmu (congrFun h1 i)
  · rw [← mulVec_mul F.toCommRingOps, mMul_assoc F.toCommRingOps,
        mulVec_mul F.toCommRingOps, heig, mulVec_smul F.toCommRingOps]

/-- Dual nonzero eigenvector transfer (`A*B → B*A`). -/
theorem nonzero_eigenvector_transfer_dual {m n : Nat}
    (A : Mat K m n) (B : Mat K n m) (mu : K) (w : Vec K m)
    (hmu : mu ≠ F.zero) (hw : w ≠ vZero F.toCommRingOps m)
    (heig : mulVec F.toCommRingOps (mMul F.toCommRingOps A B) w = vSmul F.toCommRingOps mu w) :
    mulVec F.toCommRingOps B w ≠ vZero F.toCommRingOps n ∧
    mulVec F.toCommRingOps (mMul F.toCommRingOps B A) (mulVec F.toCommRingOps B w) =
      vSmul F.toCommRingOps mu (mulVec F.toCommRingOps B w) :=
  nonzero_eigenvector_transfer F B A mu w hmu hw heig

/-- **Shifted eigenvector transfer for every `μ ≠ λ`.** -/
theorem shifted_eigenvector_transfer {m n : Nat}
    (A : Mat K m n) (B : Mat K n m) (lam mu : K) (v : Vec K n)
    (hne : rSub F.toCommRingOps mu lam ≠ F.zero) (hv : v ≠ vZero F.toCommRingOps n)
    (heig : mulVec F.toCommRingOps
              (mAdd F.toCommRingOps (mMul F.toCommRingOps B A) (mSmul F.toCommRingOps lam (mId F.toCommRingOps n))) v =
            vSmul F.toCommRingOps mu v) :
    mulVec F.toCommRingOps A v ≠ vZero F.toCommRingOps m ∧
    mulVec F.toCommRingOps
      (mAdd F.toCommRingOps (mMul F.toCommRingOps A B) (mSmul F.toCommRingOps lam (mId F.toCommRingOps m)))
      (mulVec F.toCommRingOps A v) =
    vSmul F.toCommRingOps mu (mulVec F.toCommRingOps A v) := by
  have hBA : mulVec F.toCommRingOps (mMul F.toCommRingOps B A) v =
             vSmul F.toCommRingOps (rSub F.toCommRingOps mu lam) v := by
    rw [mulVec_matAdd F.toCommRingOps, mulVec_matSmul F.toCommRingOps, mulVec_id F.toCommRingOps] at heig
    funext i
    have hi := congrFun heig i
    simp only [vAdd, vSmul, rSub] at hi ⊢
    rw [right_distrib F.toCommRingOps, neg_mul F.toCommRingOps]
    have h1 := congrArg (fun x => F.add x (F.neg (F.mul lam (v i)))) hi
    rw [F.add_assoc, F.add_neg, add_zero F.toCommRingOps] at h1
    exact h1
  have ⟨hAv_ne, hAB⟩ := nonzero_eigenvector_transfer F A B (rSub F.toCommRingOps mu lam) v hne hv hBA
  refine ⟨hAv_ne, ?_⟩
  rw [mulVec_matAdd F.toCommRingOps, mulVec_matSmul F.toCommRingOps, mulVec_id F.toCommRingOps, hAB]
  funext i
  simp only [vAdd, vSmul, rSub]
  rw [right_distrib F.toCommRingOps, neg_mul F.toCommRingOps, F.add_assoc, neg_add F.toCommRingOps, add_zero F.toCommRingOps]

/-- Generalized eigenspace mapping: `ker((B*A - μI)^k) → ker((A*B - μI)^k)`. -/
theorem gen_eig_maps_into {m n : Nat}
    (A : Mat K m n) (B : Mat K n m) (mu : K) (k : Nat) (v : Vec K n)
    (hv : mulVec F.toCommRingOps
            (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps B A) (mSmul F.toCommRingOps mu (mId F.toCommRingOps n))) k)
            v = vZero F.toCommRingOps n) :
    mulVec F.toCommRingOps
      (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps A B) (mSmul F.toCommRingOps mu (mId F.toCommRingOps m))) k)
      (mulVec F.toCommRingOps A v) = vZero F.toCommRingOps m := by
  rw [← mulVec_mul F.toCommRingOps, ← intertwine_sub_pow F.toCommRingOps A B mu k,
      mulVec_mul F.toCommRingOps, hv, mulVec_zero F.toCommRingOps]

/-- Injectivity of `A` on `ker((B*A - μI)^k)` for every `μ ≠ 0` and `k : Nat`. -/
theorem gen_eig_injective {m n : Nat}
    (A : Mat K m n) (B : Mat K n m) (mu : K) (hmu : mu ≠ F.zero) (k : Nat)
    (v : Vec K n)
    (hv : mulVec F.toCommRingOps
            (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps B A) (mSmul F.toCommRingOps mu (mId F.toCommRingOps n))) k)
            v = vZero F.toCommRingOps n)
    (hAv : mulVec F.toCommRingOps A v = vZero F.toCommRingOps m) :
    v = vZero F.toCommRingOps n := by
  induction k generalizing v with
  | zero =>
    simpa [mPow, mulVec_id F.toCommRingOps] using hv
  | succ k ih =>
    let N := mSub F.toCommRingOps (mMul F.toCommRingOps B A) (mSmul F.toCommRingOps mu (mId F.toCommRingOps n))
    let w := mulVec F.toCommRingOps N v
    have hpow : mulVec F.toCommRingOps (mPow F.toCommRingOps N k) w = vZero F.toCommRingOps n := by
      have hv' : mulVec F.toCommRingOps (mMul F.toCommRingOps (mPow F.toCommRingOps N k) N) v = vZero F.toCommRingOps n := by
        rw [← mPow_comm_self F.toCommRingOps N k]; exact hv
      rwa [mulVec_mul F.toCommRingOps] at hv'
    have hAw : mulVec F.toCommRingOps A w = vZero F.toCommRingOps m := by
      show mulVec F.toCommRingOps A (mulVec F.toCommRingOps N v) = vZero F.toCommRingOps m
      rw [← mulVec_mul F.toCommRingOps]
      have hstep := intertwine_sub_pow F.toCommRingOps A B mu 1
      simp only [mPow, mMul_id F.toCommRingOps] at hstep
      rw [hstep, mulVec_mul F.toCommRingOps, hAv, mulVec_zero F.toCommRingOps]
    have hw0 : w = vZero F.toCommRingOps n := ih w hpow hAw
    have hw_exp : w = vSmul F.toCommRingOps (F.neg mu) v := by
      show mulVec F.toCommRingOps (mAdd F.toCommRingOps (mMul F.toCommRingOps B A)
             (mNeg F.toCommRingOps (mSmul F.toCommRingOps mu (mId F.toCommRingOps n)))) v = _
      rw [mulVec_matAdd F.toCommRingOps, mulVec_mul F.toCommRingOps, hAv, mulVec_zero F.toCommRingOps,
          mulVec_matNeg F.toCommRingOps, mulVec_matSmul F.toCommRingOps, mulVec_id F.toCommRingOps]
      funext i
      simp only [vAdd, vZero, vNeg, vSmul]
      rw [F.zero_add, neg_mul F.toCommRingOps]
    have hneg_zero : vSmul F.toCommRingOps (F.neg mu) v = vZero F.toCommRingOps n := hw_exp.symm.trans hw0
    have hne_neg : F.neg mu ≠ F.zero := by
      intro hneg
      apply hmu
      have h := congrArg F.neg hneg
      rw [neg_neg F.toCommRingOps, neg_zero F.toCommRingOps] at h
      exact h
    funext i
    exact mul_eq_zero_right F hne_neg (congrFun hneg_zero i)

/-- **Constructive surjectivity onto `ker((A*B - μI)^k)` for every `μ ≠ 0, k : Nat`.** -/
theorem gen_eig_surjective {m n : Nat}
    (A : Mat K m n) (B : Mat K n m) (mu : K) (hmu : mu ≠ F.zero) (k : Nat)
    (w : Vec K m)
    (hw : mulVec F.toCommRingOps
            (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps A B) (mSmul F.toCommRingOps mu (mId F.toCommRingOps m))) k)
            w = vZero F.toCommRingOps m) :
    ∃ v : Vec K n,
      mulVec F.toCommRingOps
        (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps B A) (mSmul F.toCommRingOps mu (mId F.toCommRingOps n))) k)
        v = vZero F.toCommRingOps n ∧
      mulVec F.toCommRingOps A v = w := by
  let N' := mSub F.toCommRingOps (mMul F.toCommRingOps A B) (mSmul F.toCommRingOps mu (mId F.toCommRingOps m))
  let Q  := evalPolyMat F.toCommRingOps N' (neumannPoly F.toCommRingOps (F.inv mu) k)
  let v  := mulVec F.toCommRingOps B (mulVec F.toCommRingOps Q w)
  refine ⟨v, ?_, ?_⟩
  · have hpow_B := (intertwine_sub_pow F.toCommRingOps B A mu k).symm
    show mulVec F.toCommRingOps _ (mulVec F.toCommRingOps B (mulVec F.toCommRingOps Q w)) = _
    rw [← mulVec_mul F.toCommRingOps, hpow_B, mulVec_mul F.toCommRingOps,
        ← mulVec_mul F.toCommRingOps (mPow F.toCommRingOps N' k) Q w,
        mPow_evalPoly_comm F.toCommRingOps N' _ k, mulVec_mul F.toCommRingOps, hw,
        mulVec_zero F.toCommRingOps, mulVec_zero F.toCommRingOps]
  · have hAB_eq : mMul F.toCommRingOps A B = mAdd F.toCommRingOps (mSmul F.toCommRingOps mu (mId F.toCommRingOps m)) N' := by
      funext i j
      simp only [N', mAdd, mSub, mNeg, mSmul]
      rw [← F.add_assoc, F.add_comm (F.mul mu _) (mMul F.toCommRingOps A B i j),
          F.add_assoc, F.add_neg, add_zero F.toCommRingOps]
    show mulVec F.toCommRingOps A (mulVec F.toCommRingOps B (mulVec F.toCommRingOps Q w)) = w
    rw [← mulVec_mul F.toCommRingOps, hAB_eq, ← mulVec_mul F.toCommRingOps,
        neumann_telescoping F.toCommRingOps N' mu (F.inv mu) (F.mul_inv_cancel mu hmu) k,
        mPow_smul F.toCommRingOps]
    simp only [mSub]
    rw [mulVec_matAdd F.toCommRingOps, mulVec_id F.toCommRingOps,
        mulVec_matNeg F.toCommRingOps, mulVec_matSmul F.toCommRingOps, hw]
    have hsm0 : vSmul F.toCommRingOps (rPow F.toCommRingOps (F.neg (F.inv mu)) k) (vZero F.toCommRingOps m) =
                vZero F.toCommRingOps m := by
      funext i; exact mul_zero F.toCommRingOps _
    rw [hsm0]
    funext i
    simp only [vAdd, vNeg, vZero]
    rw [neg_zero F.toCommRingOps, add_zero F.toCommRingOps]

/-- **Constructive bijection on EVERY nonzero generalized eigenspace.** -/
theorem gen_eig_bijection {m n : Nat}
    (A : Mat K m n) (B : Mat K n m) (mu : K) (hmu : mu ≠ F.zero) (k : Nat) :
    (∀ v, mulVec F.toCommRingOps (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps B A) (mSmul F.toCommRingOps mu (mId F.toCommRingOps n))) k) v = vZero F.toCommRingOps n →
          mulVec F.toCommRingOps (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps A B) (mSmul F.toCommRingOps mu (mId F.toCommRingOps m))) k) (mulVec F.toCommRingOps A v) = vZero F.toCommRingOps m) ∧
    (∀ v₁ v₂,
          mulVec F.toCommRingOps (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps B A) (mSmul F.toCommRingOps mu (mId F.toCommRingOps n))) k) v₁ = vZero F.toCommRingOps n →
          mulVec F.toCommRingOps (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps B A) (mSmul F.toCommRingOps mu (mId F.toCommRingOps n))) k) v₂ = vZero F.toCommRingOps n →
          mulVec F.toCommRingOps A v₁ = mulVec F.toCommRingOps A v₂ → v₁ = v₂) ∧
    (∀ w, mulVec F.toCommRingOps (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps A B) (mSmul F.toCommRingOps mu (mId F.toCommRingOps m))) k) w = vZero F.toCommRingOps m →
          ∃ v, mulVec F.toCommRingOps (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps B A) (mSmul F.toCommRingOps mu (mId F.toCommRingOps n))) k) v = vZero F.toCommRingOps n ∧
               mulVec F.toCommRingOps A v = w) := by
  refine ⟨gen_eig_maps_into F A B mu k, ?_, gen_eig_surjective F A B mu hmu k⟩
  intro v₁ v₂ hv₁ hv₂ heq
  let d := vSub F.toCommRingOps v₁ v₂
  have hd_pow : mulVec F.toCommRingOps (mPow F.toCommRingOps (mSub F.toCommRingOps (mMul F.toCommRingOps B A) (mSmul F.toCommRingOps mu (mId F.toCommRingOps n))) k) d = vZero F.toCommRingOps n := by
    show mulVec F.toCommRingOps _ (vAdd F.toCommRingOps v₁ (vNeg F.toCommRingOps v₂)) = _
    rw [mulVec_add F.toCommRingOps, hv₁, mulVec_neg F.toCommRingOps, hv₂]
    funext i; simp only [vAdd, vNeg, vZero]; rw [neg_zero F.toCommRingOps, F.zero_add]
  have hAd : mulVec F.toCommRingOps A d = vZero F.toCommRingOps m := by
    show mulVec F.toCommRingOps A (vAdd F.toCommRingOps v₁ (vNeg F.toCommRingOps v₂)) = _
    rw [mulVec_add F.toCommRingOps, mulVec_neg F.toCommRingOps, heq]
    funext i; exact F.add_neg _
  have hd0 := gen_eig_injective F A B mu hmu k d hd_pow hAd
  funext i
  have hi := congrFun hd0 i
  simp only [d, vSub, vAdd, vNeg, vZero] at hi
  have h1 := congrArg (fun x => F.add x (v₂ i)) hi
  rw [F.add_assoc, neg_add F.toCommRingOps, add_zero F.toCommRingOps, F.zero_add] at h1
  exact h1

end FieldTheory

/-! ## Concrete `Int` witnesses separating nonzero spectrum from stability & function preservation -/

def intRing : CommRingOps Int where
  zero := 0
  one  := 1
  add  := Int.add
  mul  := Int.mul
  neg  := Int.neg
  add_assoc    := Int.add_assoc
  add_comm     := Int.add_comm
  zero_add     := Int.zero_add
  add_neg      := Int.add_right_neg
  mul_assoc    := Int.mul_assoc
  mul_comm     := Int.mul_comm
  one_mul      := Int.one_mul
  left_distrib := Int.mul_add

/-- Witness 1 (`zero_mode_asymmetry`): `Az = [[1],[0]] : 2×1`, `Bz = [[0, 1]] : 1×2`.
    Identical nonzero spectrum (`∅ = ∅`), yet `Bz*Az = 0` while `Az*Bz ≠ 0` and `(Az*Bz)^2 = 0`. -/
def Az : Mat Int 2 1
  | ⟨0, _⟩, _ => 1
  | ⟨1, _⟩, _ => 0

def Bz : Mat Int 1 2
  | _, ⟨0, _⟩ => 0
  | _, ⟨1, _⟩ => 1

theorem zero_mode_BA_eq_zero : mMul intRing Bz Az = mZero intRing 1 1 := by
  funext ⟨i, hi⟩ ⟨j, hj⟩
  match i, j with
  | 0, 0 => simp [intRing, mMul, mZero, sumFin, Az, Bz]
  | i + 1, _ => omega
  | _, j + 1 => omega

theorem zero_mode_AB_ne_zero : mMul intRing Az Bz ≠ mZero intRing 2 2 := by
  intro h
  have h01 := congrFun (congrFun h ⟨0, by omega⟩) ⟨1, by omega⟩
  simp [intRing, mMul, mZero, sumFin, Az, Bz] at h01

theorem zero_mode_AB_sq_eq_zero :
    mPow intRing (mMul intRing Az Bz) 2 = mZero intRing 2 2 := by
  funext ⟨i, hi⟩ ⟨j, hj⟩
  match i, j with
  | 0, 0 => simp [intRing, mPow, mMul, mId, mZero, sumFin, Az, Bz]
  | 0, 1 => simp [intRing, mPow, mMul, mId, mZero, sumFin, Az, Bz]
  | 1, 0 => simp [intRing, mPow, mMul, mId, mZero, sumFin, Az, Bz]
  | 1, 1 => simp [intRing, mPow, mMul, mId, mZero, sumFin, Az, Bz]
  | i + 2, _ => omega
  | _, j + 2 => omega

/-- Witness 2 (`nonnormal_transient_amplification`):
    Scaled by 4 over `Int`: `Ac * Bc = diag(2, 1)` (representing `diag(1/2, 1/4)`, normal),
    while `Bc * Ac` has identical nonzero spectrum `{2, 1}` AND exact intertwining,
    yet `‖(Bc * Ac) e_3‖² = 4 * c²` grows unboundedly in `c : Int`. -/
def Ac (c : Int) : Mat Int 2 3 :=
  fun i j =>
    if i.val = 0 ∧ j.val = 0 then 1
    else if i.val = 0 ∧ j.val = 2 then c
    else if i.val = 1 ∧ j.val = 1 then 1
    else 0

def Bc : Mat Int 3 2 :=
  fun i j =>
    if i.val = 0 ∧ j.val = 0 then 2
    else if i.val = 1 ∧ j.val = 1 then 1
    else 0

def e3 : Vec Int 3 := fun i => if i.val = 2 then 1 else 0

def vecNormSq {n : Nat} (v : Vec Int n) : Int :=
  sumFin intRing n (fun i => v i * v i)

theorem rect_intertwine_witness (c : Int) :
    mMul intRing (Ac c) (mMul intRing Bc (Ac c)) =
    mMul intRing (mMul intRing (Ac c) Bc) (Ac c) :=
  (mMul_assoc intRing (Ac c) Bc (Ac c)).symm

theorem rect_AB_diag (c : Int) :
    mMul intRing (Ac c) Bc ⟨0, by omega⟩ ⟨0, by omega⟩ = 2 ∧
    mMul intRing (Ac c) Bc ⟨0, by omega⟩ ⟨1, by omega⟩ = 0 ∧
    mMul intRing (Ac c) Bc ⟨1, by omega⟩ ⟨0, by omega⟩ = 0 ∧
    mMul intRing (Ac c) Bc ⟨1, by omega⟩ ⟨1, by omega⟩ = 1 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp [intRing, mMul, sumFin, Ac, Bc]

theorem rect_BA_norm_unbounded (c : Int) :
    vecNormSq (mulVec intRing (mMul intRing Bc (Ac c)) e3) = 4 * c * c := by
  simp [vecNormSq, intRing, mulVec, mMul, sumFin, Ac, Bc, e3]
  calc
    (2 * c) * (2 * c) = 2 * (c * (2 * c)) := Int.mul_assoc 2 c (2 * c)
    _ = 2 * ((2 * c) * c) := by rw [Int.mul_comm c (2 * c)]
    _ = 2 * (2 * (c * c)) := by rw [Int.mul_assoc 2 c c]
    _ = (2 * 2) * (c * c) := (Int.mul_assoc 2 2 (c * c)).symm
    _ = 4 * c * c := by rw [Int.mul_assoc 4 c c]; rfl

theorem rect_transient_spike_c100 :
    mMul intRing (Ac 100) Bc ⟨0, by omega⟩ ⟨0, by omega⟩ = 2 ∧
    mMul intRing (Ac 100) Bc ⟨1, by omega⟩ ⟨1, by omega⟩ = 1 ∧
    vecNormSq (mulVec intRing (mMul intRing Bc (Ac 100)) e3) = 40000 := by
  refine ⟨(rect_AB_diag 100).1, (rect_AB_diag 100).2.2.2, ?_⟩
  rw [rect_BA_norm_unbounded 100]
  decide

/-- Witness 3 (`readout_blind_spot`): `Ac c` collapses `xA` and `xB c` to the same latent state,
    while readout `Ct = [0, 0, 1]` distinguishes them (`0 ≠ 1`). -/
def Ct : Mat Int 1 3 := fun _ j => if j.val = 2 then 1 else 0

def xA : Vec Int 3 := fun i => if i.val = 0 then 1 else 0

def xB (c : Int) : Vec Int 3 :=
  fun i => if i.val = 0 then 1 - c else if i.val = 2 then 1 else 0

theorem readout_blind_spot (c : Int) :
    mulVec intRing (Ac c) xA = mulVec intRing (Ac c) (xB c) ∧
    mulVec intRing Ct xA ≠ mulVec intRing Ct (xB c) := by
  constructor
  · funext ⟨i, hi⟩
    match i with
    | 0 => simp [intRing, mulVec, sumFin, Ac, xA, xB]
    | 1 => simp [intRing, mulVec, sumFin, Ac, xA, xB]
    | i + 2 => omega
  · intro h
    have h0 := congrFun h ⟨0, by omega⟩
    simp [intRing, mulVec, sumFin, Ct, xA, xB] at h0

/-- Witness 4 (`relu_noncommute_witness`): pointwise ReLU fails to commute with `A = [[1, -1]]`. -/
def reluInt (x : Int) : Int := if x < 0 then 0 else x
def Arelu : Mat Int 1 2
  | _, ⟨0, _⟩ => 1
  | _, ⟨1, _⟩ => -1
def xRelu : Vec Int 2
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 2

theorem relu_noncommute_witness :
    reluInt (mulVec intRing Arelu xRelu ⟨0, by omega⟩) ≠
    mulVec intRing Arelu (fun i => reluInt (xRelu i)) ⟨0, by omega⟩ := by
  decide

/-- Witness 5 (`nonlinear_local_jacobian_divergence`):
    Scaled by 2: `f1(x) = x/2` and `f2(x) = x/2 + x^2` share `f1'(0) = f2'(0) = 1/2`,
    yet `f1(1) = 1/2 < 1` contracts while `f2(x) ≥ (3/2) x` expands for every `x ≥ 1`. -/
def f1Num (x : Int) : Int := x
def f2Num (x : Int) : Int := x + 2 * x * x

theorem nonlinear_local_jacobian_divergence :
    f1Num 1 < 2 ∧ f2Num 1 > 2 ∧ ∀ x : Int, x ≥ 1 → f2Num x ≥ 3 * x := by
  refine ⟨by decide, by decide, ?_⟩
  intro x hx
  unfold f2Num
  have hsq : x * x ≥ x := by
    have := Int.mul_le_mul_of_nonneg_left hx (by omega : 0 ≤ x)
    simpa using this
  have h2sq : 2 * x * x ≥ 2 * x := by
    have hmul : 2 * (x * x) ≥ 2 * x := Int.mul_le_mul_of_nonneg_left hsq (by decide : (0 : Int) ≤ 2)
    rwa [← Int.mul_assoc 2 x x] at hmul
  omega

/-- Witness 6 (`shifted_blind_spot_at_lambda`):
    For EVERY shift `lam : Int`, `L = Bz*Az + lam*I_1` and `L' = Az*Bz + lam*I_2` intertwine
    exactly via `Az`, yet `L - lam*I_1 = 0` while `L' - lam*I_2 ≠ 0` and `(L' - lam*I_2)^2 = 0`. -/
theorem shifted_blind_spot_at_lambda (lam : Int) :
    let L  := mAdd intRing (mMul intRing Bz Az) (mSmul intRing lam (mId intRing 1))
    let L' := mAdd intRing (mMul intRing Az Bz) (mSmul intRing lam (mId intRing 2))
    mMul intRing Az L = mMul intRing L' Az ∧
    mSub intRing L (mSmul intRing lam (mId intRing 1)) = mZero intRing 1 1 ∧
    mSub intRing L' (mSmul intRing lam (mId intRing 2)) ≠ mZero intRing 2 2 ∧
    mPow intRing (mSub intRing L' (mSmul intRing lam (mId intRing 2))) 2 = mZero intRing 2 2 := by
  have hcancel : ∀ x : Int, x + x.neg = 0 := Int.add_right_neg
  refine ⟨intertwine_factor intRing Az Bz lam, ?_, ?_, ?_⟩
  · funext ⟨i, hi⟩ ⟨j, hj⟩
    match i, j with
    | 0, 0 => simp [intRing, mSub, mAdd, mNeg, mSmul, mId, mZero, mMul, sumFin, Az, Bz, hcancel]
    | i + 1, _ => omega
    | _, j + 1 => omega
  · intro h
    have h01 := congrFun (congrFun h ⟨0, by omega⟩) ⟨1, by omega⟩
    simp [intRing, mSub, mAdd, mNeg, mSmul, mId, mZero, mMul, sumFin, Az, Bz] at h01
    exact absurd h01 (by decide)
  · funext ⟨i, hi⟩ ⟨j, hj⟩
    match i, j with
    | 0, 0 => simp [intRing, mPow, mSub, mAdd, mNeg, mSmul, mId, mZero, mMul, sumFin, Az, Bz, hcancel]
    | 0, 1 => simp [intRing, mPow, mSub, mAdd, mNeg, mSmul, mId, mZero, mMul, sumFin, Az, Bz, hcancel]
    | 1, 0 => simp [intRing, mPow, mSub, mAdd, mNeg, mSmul, mId, mZero, mMul, sumFin, Az, Bz, hcancel]
    | 1, 1 => simp [intRing, mPow, mSub, mAdd, mNeg, mSmul, mId, mZero, mMul, sumFin, Az, Bz, hcancel]
    | i + 2, _ => omega
    | _, j + 2 => omega

end BDCompact01
