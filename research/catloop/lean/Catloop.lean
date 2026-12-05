import Std

/-!
# CATLOOP exact algebra certificates

These theorems concern functions, integer tangent programs, and deterministic
replay.  Analytic differentiability of real primitives and floating-point
execution are separate obligations, exercised by the Python parity tests.

No additional axioms, admission tactics, external decision procedures, or
Mathlib dependency occur in this file.
-/

namespace Catloop

/-- A forward function with a state-dependent reverse function.  This structure
does not itself assert that `reverse` is a derivative. -/
structure Lens (X XBar Y YBar : Type) where
  forward : X → Y
  reverse : X → YBar → XBar

namespace Lens

def identity (X XBar : Type) : Lens X XBar X XBar where
  forward := id
  reverse := fun _ dx => dx

def compose (f : Lens X XBar Y YBar) (g : Lens Y YBar Z ZBar) :
    Lens X XBar Z ZBar where
  forward := fun x => g.forward (f.forward x)
  reverse := fun x dz => f.reverse x (g.reverse (f.forward x) dz)

theorem compose_assoc (f : Lens W WBar X XBar)
    (g : Lens X XBar Y YBar) (h : Lens Y YBar Z ZBar) :
    compose (compose f g) h = compose f (compose g h) := rfl

theorem compose_identity (f : Lens X XBar Y YBar) :
    compose f (identity Y YBar) = f := by
  cases f
  rfl

theorem identity_compose (f : Lens X XBar Y YBar) :
    compose (identity X XBar) f = f := by
  cases f
  rfl

theorem compose_reverse (f : Lens X XBar Y YBar)
    (g : Lens Y YBar Z ZBar) (x : X) (dz : ZBar) :
    (compose f g).reverse x dz =
      f.reverse x (g.reverse (f.forward x) dz) := rfl

end Lens

/-- Transpose expressed solely by swapping index arguments. -/
def transpose (a : I → J → K) : J → I → K := fun j i => a i j

theorem transpose_twice (a : I → J → K) :
    transpose (transpose a) = a := rfl

theorem add_zero_int (x : Int) : x + 0 = x := Int.add_zero x

theorem zero_add_int (x : Int) : 0 + x = x := Int.zero_add x

theorem mul_one_int (x : Int) : x * 1 = x := Int.mul_one x

theorem one_mul_int (x : Int) : 1 * x = x := Int.one_mul x

def sumFin : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => f 0 + sumFin (fun i : Fin n => f i.succ)

theorem sumFin_zero (n : Nat) : sumFin (fun _ : Fin n => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simpa only [sumFin, Int.zero_add] using ih

theorem sumFin_delta {n : Nat} (f : Fin n → Int) (k : Fin n) :
    sumFin (fun j => f j * (if j = k then 1 else 0)) = f k := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
      refine Fin.cases ?_ (fun j => ?_) k
      · simp [sumFin, Fin.succ_ne_zero, sumFin_zero]
      · have hz : (0 : Fin (n + 1)) ≠ j.succ :=
          fun h => Fin.succ_ne_zero j h.symm
        simpa [sumFin, hz] using ih (fun i : Fin n => f i.succ) j

def matrixIdentity (n : Nat) : Fin n → Fin n → Int :=
  fun j k => if j = k then 1 else 0

def matmul (a : Fin m → Fin n → Int) (b : Fin n → Fin p → Int) :
    Fin m → Fin p → Int := fun i k => sumFin (fun j => a i j * b j k)

theorem matrix_identity_right (a : Fin m → Fin n → Int) (i : Fin m) (k : Fin n) :
    matmul a (matrixIdentity n) i k = a i k := by
  exact sumFin_delta (a i) k

theorem matrix_add_zero_right (a : I → J → Int) (i : I) (j : J) :
    a i j + 0 = a i j := Int.add_zero (a i j)

/-- Copying a primal value adds cotangents.  This is the shared-weight rule
for two uses, expressed as an exact integer pairing identity. -/
theorem copy_pullback (dx left right : Int) :
    dx * left + dx * right = dx * (left + right) :=
  (Int.mul_add dx left right).symm

/-- A local tangent rule `dh_next = a * dh + b * dtheta`.
All visits share the same `dtheta`. -/
abbrev Visit := Int × Int

def tangent : List Visit → Int → Int → Int
  | [], dx, _ => dx
  | p :: ps, dx, dt => tangent ps (p.1 * dx + p.2 * dt) dt

/-- Reverse recurrence with accumulation into the shared parameter slot. -/
def pullback : List Visit → Int → Int × Int
  | [], dy => (dy, 0)
  | p :: ps, dy =>
      let back := pullback ps dy
      (p.1 * back.1, p.2 * back.1 + back.2)

def propagated : List Visit → Int → Int
  | [], dy => dy
  | p :: ps, dy => p.1 * propagated ps dy

def contributions : List Visit → Int → List Int
  | [], _ => []
  | p :: ps, dy => p.2 * propagated ps dy :: contributions ps dy

theorem input_cotangent (visits : List Visit) (dy : Int) :
    (pullback visits dy).1 = propagated visits dy := by
  induction visits with
  | nil => rfl
  | cons p ps ih => simp only [pullback, propagated, ih]

/-- The shared parameter gradient is the sum of the contribution from every
visit, including repeated visits to the same parameter. -/
theorem shared_gradient_sum (visits : List Visit) (dy : Int) :
    (pullback visits dy).2 = (contributions visits dy).sum := by
  induction visits with
  | nil => rfl
  | cons p ps ih =>
      simp only [pullback, contributions, List.sum_cons, input_cotangent, ih]

/-- Exact adjoint duality for a sequence of scalar tangent rules. -/
theorem tangent_pullback_duality (visits : List Visit) (dx dt dy : Int) :
    dy * tangent visits dx dt =
      dx * (pullback visits dy).1 + dt * (pullback visits dy).2 := by
  induction visits generalizing dx with
  | nil => simp [tangent, pullback, Int.mul_comm]
  | cons p ps ih =>
      simp only [tangent, pullback]
      rw [ih]
      simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
      rw [Int.mul_left_comm p.1 dx (pullback ps dy).1,
        Int.mul_left_comm p.2 dt (pullback ps dy).1,
        Int.add_assoc]

/-- Replaying a deterministic transition; hidden mutable state must be made
part of `S` for this definition to describe execution faithfully. -/
def run (step : S → S) : Nat → S → S
  | 0, s => s
  | n + 1, s => run step n (step s)

theorem run_add (step : S → S) (n m : Nat) (s : S) :
    run step (n + m) s = run step m (run step n s) := by
  induction n generalizing s with
  | zero => simp [run]
  | succ n ih =>
      simpa only [Nat.succ_add, run] using ih (step s)

theorem replay_from_checkpoint (step : S → S) (n m : Nat) (s saved : S)
    (hsaved : saved = run step n s) :
    run step m saved = run step (n + m) s := by
  rw [hsaved, run_add]

/-- Replacing a transition by an extensionally equal one preserves all finite
replays.  A numerical comparison alone does not supply this premise. -/
theorem run_congr (f g : S → S) (h : ∀ s, f s = g s) (n : Nat) (s : S) :
    run f n s = run g n s := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
      simp only [run]
      rw [h s]
      exact ih (g s)

end Catloop

#print axioms Catloop.Lens.compose_assoc
#print axioms Catloop.Lens.compose_identity
#print axioms Catloop.Lens.identity_compose
#print axioms Catloop.Lens.compose_reverse
#print axioms Catloop.transpose_twice
#print axioms Catloop.add_zero_int
#print axioms Catloop.zero_add_int
#print axioms Catloop.mul_one_int
#print axioms Catloop.one_mul_int
#print axioms Catloop.sumFin_zero
#print axioms Catloop.sumFin_delta
#print axioms Catloop.matrix_identity_right
#print axioms Catloop.matrix_add_zero_right
#print axioms Catloop.copy_pullback
#print axioms Catloop.input_cotangent
#print axioms Catloop.shared_gradient_sum
#print axioms Catloop.tangent_pullback_duality
#print axioms Catloop.run_add
#print axioms Catloop.replay_from_checkpoint
#print axioms Catloop.run_congr
