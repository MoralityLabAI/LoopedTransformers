import Std

namespace AKC

/- A finite-domain capsule returns the same discrete behavior on every listed
   input. Repeated entries in a readout are counted with their multiplicity. -/
def disagreements (xs : List α) (p : α → Bool) : Nat :=
  (xs.filter p).length

theorem zero_iff_exact [DecidableEq β] (xs : List α) (f g : α → β) :
    disagreements xs (fun x => decide (f x ≠ g x)) = 0 ↔
      ∀ x ∈ xs, f x = g x := by
  induction xs with
  | nil => simp [disagreements]
  | cons a xs ih =>
    by_cases h : f a = g a
    · simp [disagreements, h] at ih ⊢
    · simp [disagreements, h]

/- If decoding is exact outside declared exceptional inputs, the number of
   failures on any finite readout is bounded by its exceptional mass. -/
theorem abstraction_bound [DecidableEq β] (xs : List α) (reference : α → β)
    (encode : α → γ) (decode : γ → β) (exceptional : α → Bool)
    (sound : ∀ x, exceptional x = false → decode (encode x) = reference x) :
    disagreements xs (fun x => decide (decode (encode x) ≠ reference x)) ≤
      disagreements xs exceptional := by
  induction xs with
  | nil => simp [disagreements]
  | cons a xs ih =>
    cases h : exceptional a with
    | false => simpa [disagreements, h, sound a h] using ih
    | true =>
      by_cases eq : decode (encode a) = reference a
      · simpa [disagreements, h, eq] using Nat.le_succ_of_le ih
      · simpa [disagreements, h, eq] using ih

/- A four-value boundary relation admits exactly the diagonal. Its exact
   abstract key is the equality bit. Projecting to its first coordinate loses
   the coupling; accepting all pairs then makes twelve errors out of sixteen. -/
def domain := (List.range 4).flatMap fun i => (List.range 4).map fun j => (i, j)
def joint (p : Nat × Nat) := decide (p.1 = p.2)
example : disagreements domain (fun p => decide ((if joint p then 1 else 0) ≠
    (if p.1 = p.2 then 1 else 0))) = 0 := by decide
example : disagreements domain (fun p => decide (true ≠ joint p)) = 12 := by decide

end AKC
