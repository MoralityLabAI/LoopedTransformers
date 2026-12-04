import Std

namespace SLTQuotient

universe u v w z

def run {S : Type u} {A : Type v} (F : S → A → S) (s : S) :
    List A → S
  | [] => s
  | a :: as => run F (F s a) as

def trace {S : Type u} {A : Type v} {O : Type w}
    (F : S → A → S) (obs : S → O) (s : S) : List A → List O
  | [] => [obs s]
  | a :: as => obs s :: trace F obs (F s a) as

theorem run_commutes {S : Type u} {A : Type v} {Q : Type w}
    (F : S → A → S) (G : Q → A → Q) (π : S → Q)
    (step : ∀ s a, π (F s a) = G (π s) a)
    (s : S) (xs : List A) :
    π (run F s xs) = run G (π s) xs := by
  induction xs generalizing s with
  | nil => rfl
  | cons a as ih =>
    simp only [run]
    rw [ih, step]

theorem trace_commutes {S : Type u} {A : Type v} {Q : Type w}
    {O : Type z} (F : S → A → S) (G : Q → A → Q) (π : S → Q)
    (obsS : S → O) (obsQ : Q → O)
    (step : ∀ s a, π (F s a) = G (π s) a)
    (out : ∀ s, obsS s = obsQ (π s))
    (s : S) (xs : List A) :
    trace F obsS s xs = trace G obsQ (π s) xs := by
  induction xs generalizing s with
  | nil =>
    exact congrArg (fun o : O => [o]) (out s)
  | cons a as ih =>
    change obsS s :: trace F obsS (F s a) as =
      obsQ (π s) :: trace G obsQ (G (π s) a) as
    rw [out, ih, step]

theorem congruence_iff_all_words {S : Type u} {A : Type v} {Q : Type w}
    (F : S → A → S) (π : S → Q) :
    (∀ s t a, π s = π t → π (F s a) = π (F t a)) ↔
    (∀ s t xs, π s = π t → π (run F s xs) = π (run F t xs)) := by
  constructor
  · intro h s t xs
    induction xs generalizing s t with
    | nil => exact fun e => e
    | cons a as ih =>
      intro e
      exact ih (F s a) (F t a) (h s t a e)
  · intro h s t a e
    exact h s t [a] e

end SLTQuotient

#print axioms SLTQuotient.run_commutes
#print axioms SLTQuotient.trace_commutes
#print axioms SLTQuotient.congruence_iff_all_words
