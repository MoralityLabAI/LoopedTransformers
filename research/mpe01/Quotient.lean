import Std

namespace MPE01

-- A run-to-stop state is observed through its remaining steps and terminal result.
-- The hidden representative can contain a graph position, repair state or factor state.
structure PolicyState (Answer Hidden : Type) where
  remaining : Nat
  answer : Answer
  hidden : Hidden

def policyClass (s : PolicyState A H) : Nat × A := (s.remaining, s.answer)
def observe (s : PolicyState A H) : Option A :=
  if s.remaining = 0 then some s.answer else none
def advance (f : H → H) (s : PolicyState A H) : PolicyState A H :=
  { s with remaining := s.remaining - 1, hidden := if s.remaining = 0 then s.hidden else f s.hidden }

def reducedStep (q : Nat × A) : Nat × A := (q.1 - 1, q.2)
def reducedObserve (q : Nat × A) : Option A :=
  if q.1 = 0 then some q.2 else none

theorem step_commutes (f : H → H) (s : PolicyState A H) :
    policyClass (advance f s) = reducedStep (policyClass s) := rfl

theorem observation_commutes (s : PolicyState A H) :
    observe s = reducedObserve (policyClass s) := rfl

def iterate (step : S → S) (n : Nat) (s : S) : S :=
  match n with
  | 0 => s
  | k + 1 => step (iterate step k s)

theorem iterate_commutes (f : H → H) (n : Nat) (s : PolicyState A H) :
    policyClass (iterate (advance f) n s) = iterate reducedStep n (policyClass s) := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [iterate, step_commutes, ih]

theorem equal_classes_preserve_future (f : H → H) (g : J → J)
    (s : PolicyState A H) (t : PolicyState A J) (h : policyClass s = policyClass t) (n : Nat) :
    observe (iterate (advance f) n s) = observe (iterate (advance g) n t) := by
  simp only [observation_commutes, iterate_commutes, h]

theorem reduced_remaining (q : Nat × A) (n : Nat) :
    (iterate reducedStep n q).1 = q.1 - n := by
  induction n with
  | zero => simp [iterate]
  | succ n ih => simp only [iterate, reducedStep, ih]; omega

theorem reduced_answer (q : Nat × A) (n : Nat) :
    (iterate reducedStep n q).2 = q.2 := by
  induction n with
  | zero => rfl
  | succ n ih => exact ih

theorem future_distinguishes_classes (q r : Nat × A)
    (h : ∀ n, reducedObserve (iterate reducedStep n q) = reducedObserve (iterate reducedStep n r)) :
    q = r := by
  have left := h q.1
  have right := h r.1
  simp only [reducedObserve, reduced_remaining, reduced_answer, Nat.sub_self, ite_true] at left right
  have rq : r.1 - q.1 = 0 := by
    by_cases hz : r.1 - q.1 = 0
    · exact hz
    · simp [hz] at left
  have qr : q.1 - r.1 = 0 := by
    by_cases hz : q.1 - r.1 = 0
    · exact hz
    · simp [hz] at right
  have remaining_eq : q.1 = r.1 := by omega
  simp [rq] at left
  exact Prod.ext remaining_eq left

end MPE01
