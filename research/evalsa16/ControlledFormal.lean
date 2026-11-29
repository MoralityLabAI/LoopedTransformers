import Mathlib

namespace EVALSA16

/-- Actions include all declared exogenous input amplitudes. -/
def exec {S L : Type*} (step : L → S → S) : List L → S → S
  | [], x => x
  | a :: w, x => exec step w (step a x)

/-- Two states agree on every finite future observation. -/
def ObsEq {S L Y : Type*} (step : L → S → S) (obs : S → Y) (x y : S) : Prop :=
  ∀ w, obs (exec step w x) = obs (exec step w y)

theorem obsEq_current {S L Y : Type*} (step : L → S → S) (obs : S → Y)
    {x y : S} (h : ObsEq step obs x y) : obs x = obs y :=
  h []

theorem obsEq_step {S L Y : Type*} (step : L → S → S) (obs : S → Y)
    {x y : S} (h : ObsEq step obs x y) (a : L) :
    ObsEq step obs (step a x) (step a y) :=
  fun w => h (a :: w)

theorem obsEq_equivalence {S L Y : Type*} (step : L → S → S) (obs : S → Y) :
    Equivalence (ObsEq step obs) := by
  constructor
  · intro x w
    rfl
  · intro x y h w
    exact (h w).symm
  · intro x y z h k w
    exact (h w).trans (k w)

/-- A code that identifies exactly observation classes has a well-defined
    transition, on any domain closed under all declared actions. -/
theorem code_transition_well_defined {S L Y Z : Type*}
    (step : L → S → S) (obs : S → Y) (code : S → Z)
    (domain : S → Prop)
    (closed : ∀ x, domain x → ∀ a, domain (step a x))
    (codeExact : ∀ x y, domain x → domain y → (code x = code y ↔ ObsEq step obs x y))
    {x y : S} (hx : domain x) (hy : domain y) (same : code x = code y) (a : L) :
    code (step a x) = code (step a y) := by
  apply (codeExact (step a x) (step a y) (closed x hx a) (closed y hy a)).mpr
  exact obsEq_step step obs ((codeExact x y hx hy).mp same) a

/-- Conversely, every exact commuting code preserves all finite suffixes. -/
theorem code_replay {S L Y Z : Type*} (step : L → S → S) (obs : S → Y)
    (code : S → Z) (update : L → Z → Z) (readout : Z → Y)
    (domain : S → Prop)
    (closed : ∀ x, domain x → ∀ a, domain (step a x))
    (commute : ∀ x, domain x → ∀ a, code (step a x) = update a (code x))
    (readOK : ∀ x, domain x → readout (code x) = obs x)
    (w : List L) (x : S) (hx : domain x) :
    readout (exec update w (code x)) = obs (exec step w x) := by
  induction w generalizing x with
  | nil => exact readOK x hx
  | cons a w ih =>
    change readout (exec update w (update a (code x))) =
      obs (exec step w (step a x))
    rw [← commute x hx a]
    exact ih (step a x) (closed x hx a)

abbrev F := ZMod 2
abbrev Bits (n : Nat) := Fin n → F

/-- Common intervention amplitudes cancel from the state difference. -/
theorem common_shock_difference {V U : Type*} [AddCommGroup V] [Module F V]
    [AddCommGroup U] [Module F U]
    (A : V →ₗ[F] V) (B : U →ₗ[F] V) (x y : V) (u : U) :
    (A x + B u) - (A y + B u) = A (x - y) := by
  rw [map_sub]
  abel

/-- A list of k pairwise distinguishable representatives injects into the
    fixed-length binary code of every exact observation-preserving encoder. -/
theorem finite_code_bound {S L Y : Type*} {k m : Nat}
    (step : L → S → S) (obs : S → Y) (rep : Fin k → S)
    (distinct : ∀ i j, ObsEq step obs (rep i) (rep j) → i = j)
    (code : S → Bits m)
    (sound : ∀ x y, code x = code y → ObsEq step obs x y) :
    k ≤ 2 ^ m := by
  have hi : Function.Injective (fun i => code (rep i)) := by
    intro i j h
    exact distinct i j (sound (rep i) (rep j) h)
  have hc := Fintype.card_le_of_injective (fun i => code (rep i)) hi
  simpa [Bits, F, Fintype.card_fun, ZMod.card] using hc

end EVALSA16
#print axioms EVALSA16.obsEq_current
#print axioms EVALSA16.obsEq_step
#print axioms EVALSA16.obsEq_equivalence
#print axioms EVALSA16.code_transition_well_defined
#print axioms EVALSA16.code_replay
#print axioms EVALSA16.common_shock_difference
#print axioms EVALSA16.finite_code_bound
