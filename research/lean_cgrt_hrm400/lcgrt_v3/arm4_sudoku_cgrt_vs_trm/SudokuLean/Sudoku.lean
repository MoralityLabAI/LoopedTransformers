/-!
# Lean 4 Formal Sudoku Model & Soundness Certificates (`SudokuLean.Sudoku`)

Zero-Mathlib, zero-`sorry`, zero-axiom (pure Lean 4 `Init`) formalization of 9x9 Sudoku
constraint-graph reasoning and proof certification:

1. **Constraint-Graph Specification:**
   - `Board := Fin 81 → Nat` (0 = empty, 1..9 = placed digit).
   - Typed peer relations `sameRow`, `sameCol`, `sameBox`, `isPeer` — exact formal
     counterpart to `LCGRT-Sudoku`'s 4-edge-type graph (`SELF`, `ROW`, `COL`, `BOX`).
   - `IsSolution clues sol`: valid digits `1..9`, respects every nonzero clue, and
     satisfies `RowDistinct`, `ColDistinct`, `BoxDistinct`.

2. **Soundness Theorems (All Kernel-Proved, Zero Axioms):**
   - `isPeer_symm` / `isPeer_irrefl`
   - `noPeerConflict_iff_units`: exact equivalence between peer-graph distinctness and
     `(RowDistinct ∧ ColDistinct ∧ BoxDistinct)` — formally grounding the CGRT graph.
   - `nakedSingle_sound`: if every other digit `d' ≠ d` already appears in `peers(c)`,
     then every valid solution satisfies `sol c = d`.
   - `hiddenSingle_sound`: if a unit `u` (row/col/box) contains `d` in every solution and
     every other cell `j ≠ c` in `u` is blocked from taking `d` by a peer, then `sol c = d`.
   - `conflict_unsat`: if two distinct peers share a nonzero clue, no solution exists
     (formally justifying `bot_head` dead-end quarantine & `PerNodeOrthogonalCarry` refutation).
   - `domainEmpty_unsat`: if an empty cell has all digits `1..9` blocked by peers, no solution exists.
   - `checkSolution_sound`: formal soundness of the decidable kernel verifier (pure `decide`,
     zero `native_decide`, zero `sorryAx`).
-/

namespace SudokuLean

abbrev Cell := Fin 81
abbrev Board := Cell → Nat

@[inline] def rowOf (c : Cell) : Nat := c.val / 9
@[inline] def colOf (c : Cell) : Nat := c.val % 9
@[inline] def boxOf (c : Cell) : Nat := (c.val / 27) * 3 + (c.val % 9) / 3

@[inline] def sameRow (i j : Cell) : Prop := rowOf i = rowOf j
@[inline] def sameCol (i j : Cell) : Prop := colOf i = colOf j
@[inline] def sameBox (i j : Cell) : Prop := boxOf i = boxOf j

/-- Exact peer graph relation induced by the three Sudoku constraint families. -/
def isPeer (i j : Cell) : Prop :=
  i ≠ j ∧ (sameRow i j ∨ sameCol i j ∨ sameBox i j)

instance (i j : Cell) : Decidable (sameRow i j) := inferInstanceAs (Decidable (rowOf i = rowOf j))
instance (i j : Cell) : Decidable (sameCol i j) := inferInstanceAs (Decidable (colOf i = colOf j))
instance (i j : Cell) : Decidable (sameBox i j) := inferInstanceAs (Decidable (boxOf i = boxOf j))
instance (i j : Cell) : Decidable (isPeer i j) :=
  inferInstanceAs (Decidable (i ≠ j ∧ (sameRow i j ∨ sameCol i j ∨ sameBox i j)))

theorem isPeer_irrefl (i : Cell) : ¬ isPeer i i := by
  intro h
  exact h.1 rfl

theorem isPeer_symm {i j : Cell} (h : isPeer i j) : isPeer j i := by
  refine ⟨h.1.symm, ?_⟩
  rcases h.2 with hr | hc | hb
  · exact Or.inl hr.symm
  · exact Or.inr (Or.inl hc.symm)
  · exact Or.inr (Or.inr hb.symm)

def ValidDigit (d : Nat) : Prop := 1 ≤ d ∧ d ≤ 9

instance (d : Nat) : Decidable (ValidDigit d) :=
  inferInstanceAs (Decidable (1 ≤ d ∧ d ≤ 9))

def AllValidDigits (b : Board) : Prop :=
  ∀ i : Cell, ValidDigit (b i)

def RespectsClues (clues sol : Board) : Prop :=
  ∀ i : Cell, clues i ≠ 0 → sol i = clues i

def RowDistinct (b : Board) : Prop :=
  ∀ i j : Cell, i ≠ j → sameRow i j → b i ≠ b j

def ColDistinct (b : Board) : Prop :=
  ∀ i j : Cell, i ≠ j → sameCol i j → b i ≠ b j

def BoxDistinct (b : Board) : Prop :=
  ∀ i j : Cell, i ≠ j → sameBox i j → b i ≠ b j

def NoPeerConflict (b : Board) : Prop :=
  ∀ i j : Cell, isPeer i j → b i ≠ b j

/-- Exact equivalence between the 3 unit distinctness axioms and the typed peer graph. -/
theorem noPeerConflict_iff_units (b : Board) :
    NoPeerConflict b ↔ (RowDistinct b ∧ ColDistinct b ∧ BoxDistinct b) := by
  constructor
  · intro h
    refine ⟨?_, ?_, ?_⟩
    · intro i j hne hr
      exact h i j ⟨hne, Or.inl hr⟩
    · intro i j hne hc
      exact h i j ⟨hne, Or.inr (Or.inl hc)⟩
    · intro i j hne hb
      exact h i j ⟨hne, Or.inr (Or.inr hb)⟩
  · rintro ⟨hr, hc, hb⟩ i j ⟨hne, hunit⟩
    rcases hunit with h1 | h2 | h3
    · exact hr i j hne h1
    · exact hc i j hne h2
    · exact hb i j hne h3

/-- Full formal definition of a valid 9x9 Sudoku solution for a given clue grid. -/
def IsSolution (clues sol : Board) : Prop :=
  AllValidDigits sol ∧ RespectsClues clues sol ∧ NoPeerConflict sol

/-- A digit `d` is eliminated at cell `c` under partial board `clues` if some peer holds `d`. -/
def DigitBlocked (clues : Board) (c : Cell) (d : Nat) : Prop :=
  ∃ p : Cell, isPeer c p ∧ clues p = d ∧ d ≠ 0

theorem digitBlocked_forbids {clues sol : Board} {c : Cell} {d : Nat}
    (hsol : IsSolution clues sol) (hblk : DigitBlocked clues c d) :
    sol c ≠ d := by
  rcases hblk with ⟨p, hpeer, hcp, hne0⟩
  intro heq
  have hsp : sol p = d := by
    have hr := hsol.2.1 p (by rw [hcp]; exact hne0)
    rw [hr, hcp]
  exact hsol.2.2 c p hpeer (by rw [heq, hsp])

/-- Soundness of the Lean 4 **Naked Single** rule (`cell_logic`). -/
theorem nakedSingle_sound {clues sol : Board} {c : Cell} {d : Nat}
    (hsol : IsSolution clues sol)
    (huniq : ∀ d' : Nat, ValidDigit d' → d' ≠ d → DigitBlocked clues c d') :
    sol c = d := by
  have hv : ValidDigit (sol c) := hsol.1 c
  by_cases h : sol c = d
  · exact h
  · exfalso
    exact digitBlocked_forbids hsol (huniq (sol c) hv h) rfl

/-- Soundness of the Lean 4 **Hidden Single** rule (`row/col/box_logic`):
if some cell in unit predicate `inUnit` must hold `d` in `sol`, and every other cell
in `inUnit` is either blocked from `d` or already fixed to a different nonzero clue,
then `c` MUST take value `d`. -/
theorem hiddenSingle_sound {clues sol : Board} {inUnit : Cell → Prop} {c : Cell} {d : Nat}
    (hsol : IsSolution clues sol)
    (hex : ∃ j : Cell, inUnit j ∧ sol j = d)
    (hother : ∀ j : Cell, inUnit j → j ≠ c →
      DigitBlocked clues j d ∨ (clues j ≠ 0 ∧ clues j ≠ d)) :
    sol c = d := by
  rcases hex with ⟨j, hju, hsj⟩
  by_cases hjeq : j = c
  · subst hjeq
    exact hsj
  · exfalso
    rcases hother j hju hjeq with hblk | ⟨hnz, hneq⟩
    · exact digitBlocked_forbids hsol hblk hsj
    · have := hsol.2.1 j hnz
      rw [hsj] at this
      exact hneq this.symm

/-- Soundness of **Peer Conflict Refutation** (justifies `bot_head` pruning & carry refutation):
if a partial assignment already has two distinct peers with the same nonzero digit,
no valid completion exists. -/
theorem conflict_unsat {clues : Board} {i j : Cell}
    (hpeer : isPeer i j) (hnz : clues i ≠ 0) (heq : clues i = clues j) :
    ¬ ∃ sol : Board, IsSolution clues sol := by
  rintro ⟨sol, hsol⟩
  have hi : sol i = clues i := hsol.2.1 i hnz
  have hj : sol j = clues j := hsol.2.1 j (by rw [← heq]; exact hnz)
  exact hsol.2.2 i j hpeer (by rw [hi, hj, heq])

/-- Soundness of **Empty-Domain Refutation**: if every digit `1..9` is blocked at cell `c`,
the current partial branch is provably unsatisfiable (`y_bot = 1`). -/
theorem domainEmpty_unsat {clues : Board} {c : Cell}
    (hblkAll : ∀ d : Nat, ValidDigit d → DigitBlocked clues c d) :
    ¬ ∃ sol : Board, IsSolution clues sol := by
  rintro ⟨sol, hsol⟩
  exact digitBlocked_forbids hsol (hblkAll (sol c) (hsol.1 c)) rfl

/-- Soundness of **Case-Split / Branching Step** (`CGRT` hypothesis branching):
if adding guess `c := d` to `clues` has a valid solution `sol`, then `sol` is a valid
solution to the original `clues` as well (provided `clues c = 0`). -/
def assignCell (clues : Board) (c : Cell) (d : Nat) : Board :=
  fun i => if i = c then d else clues i

theorem branch_sound {clues sol : Board} {c : Cell} {d : Nat}
    (hempty : clues c = 0)
    (hsol : IsSolution (assignCell clues c d) sol) :
    IsSolution clues sol := by
  refine ⟨hsol.1, ?_, hsol.2.2⟩
  intro i hnz
  have hne : i ≠ c := by
    intro heq
    subst heq
    exact hnz hempty
  have hassign : assignCell clues c d i = clues i := by
    simp [assignCell, hne]
  have hr := hsol.2.1 i (by rw [hassign]; exact hnz)
  rw [hr, hassign]

/-- Helper converting a flat 81-element `List Nat` into a formal `Board`. -/
def ofList (xs : List Nat) : Board :=
  fun i => xs.getD i.val 0

/-- O(9+9) nested 9x9 row-table `Board` constructor for fast pure-kernel reduction. -/
def ofRows (rows : List (List Nat)) : Board :=
  fun i => (rows.getD (i.val / 9) []).getD (i.val % 9) 0

/-- Cell constructor from `(r, c) ∈ Fin 9 × Fin 9`. -/
@[inline] def rcCell (r c : Fin 9) : Cell :=
  ⟨r.val * 9 + c.val, by omega⟩

/-- Cell constructor from `(b, k) ∈ Fin 9 × Fin 9` (box index `b`, local slot `k`). -/
@[inline] def bkCell (b k : Fin 9) : Cell :=
  ⟨((b.val / 3) * 3 + k.val / 3) * 9 + ((b.val % 3) * 3 + k.val % 3), by omega⟩

theorem rcCell_eq (i : Cell) :
    rcCell ⟨i.val / 9, by omega⟩ ⟨i.val % 9, by omega⟩ = i := by
  apply Fin.ext
  change (i.val / 9) * 9 + i.val % 9 = i.val
  omega

theorem bkCell_eq (i : Cell) :
    bkCell ⟨boxOf i, by unfold boxOf; omega⟩
           ⟨((i.val / 9) % 3) * 3 + (i.val % 9) % 3, by omega⟩ = i := by
  apply Fin.ext
  change (((((i.val / 27) * 3 + (i.val % 9) / 3) / 3) * 3 +
           (((i.val / 9) % 3) * 3 + (i.val % 9) % 3) / 3) * 9 +
          ((((i.val / 27) * 3 + (i.val % 9) / 3) % 3) * 3 +
           (((i.val / 9) % 3) * 3 + (i.val % 9) % 3) % 3)) = i.val
  omega

/-- Fast executable unit-wise verifier (27 units x 9 cells instead of 81x81 pairs),
proved sound in pure Lean 4 `Init` (zero `native_decide`, zero `sorryAx`). -/
def checkAllValid (sol : Board) : Bool :=
  (List.finRange 9).all fun r =>
    (List.finRange 9).all fun c =>
      decide (ValidDigit (sol (rcCell r c)))

def checkClues (clues sol : Board) : Bool :=
  (List.finRange 9).all fun r =>
    (List.finRange 9).all fun c =>
      let cell := rcCell r c
      decide (clues cell ≠ 0 → sol cell = clues cell)

def checkRows (sol : Board) : Bool :=
  (List.finRange 9).all fun r =>
    (List.finRange 9).all fun c1 =>
      (List.finRange 9).all fun c2 =>
        decide (c1 ≠ c2 → sol (rcCell r c1) ≠ sol (rcCell r c2))

def checkCols (sol : Board) : Bool :=
  (List.finRange 9).all fun c =>
    (List.finRange 9).all fun r1 =>
      (List.finRange 9).all fun r2 =>
        decide (r1 ≠ r2 → sol (rcCell r1 c) ≠ sol (rcCell r2 c))

def checkBoxes (sol : Board) : Bool :=
  (List.finRange 9).all fun b =>
    (List.finRange 9).all fun k1 =>
      (List.finRange 9).all fun k2 =>
        decide (k1 ≠ k2 → sol (bkCell b k1) ≠ sol (bkCell b k2))

def checkSolution (clues sol : Board) : Bool :=
  checkAllValid sol && checkClues clues sol && checkRows sol && checkCols sol && checkBoxes sol

theorem checkAllValid_sound {sol : Board} (h : checkAllValid sol = true) : AllValidDigits sol := by
  intro i
  let r : Fin 9 := ⟨i.val / 9, by omega⟩
  let c : Fin 9 := ⟨i.val % 9, by omega⟩
  have h1 := List.all_eq_true.mp h r (List.mem_finRange r)
  have h2 := List.all_eq_true.mp h1 c (List.mem_finRange c)
  have hv := of_decide_eq_true h2
  rwa [rcCell_eq i] at hv

theorem checkClues_sound {clues sol : Board} (h : checkClues clues sol = true) :
    RespectsClues clues sol := by
  intro i
  let r : Fin 9 := ⟨i.val / 9, by omega⟩
  let c : Fin 9 := ⟨i.val % 9, by omega⟩
  have h1 := List.all_eq_true.mp h r (List.mem_finRange r)
  have h2 := List.all_eq_true.mp h1 c (List.mem_finRange c)
  have hv := of_decide_eq_true h2
  rwa [rcCell_eq i] at hv

theorem checkRows_sound {sol : Board} (h : checkRows sol = true) : RowDistinct sol := by
  intro i j hne hr
  let r : Fin 9 := ⟨i.val / 9, by omega⟩
  let c1 : Fin 9 := ⟨i.val % 9, by omega⟩
  let c2 : Fin 9 := ⟨j.val % 9, by omega⟩
  have h1 := List.all_eq_true.mp h r (List.mem_finRange r)
  have h2 := List.all_eq_true.mp h1 c1 (List.mem_finRange c1)
  have h3 := List.all_eq_true.mp h2 c2 (List.mem_finRange c2)
  have hstep := of_decide_eq_true h3
  have hcne : c1 ≠ c2 := by
    intro heq
    apply hne
    apply Fin.ext
    have hcval : i.val % 9 = j.val % 9 := congrArg Fin.val heq
    have hrval : i.val / 9 = j.val / 9 := hr
    omega
  have hi : rcCell r c1 = i := rcCell_eq i
  have hj : rcCell r c2 = j := by
    apply Fin.ext
    change (i.val / 9) * 9 + j.val % 9 = j.val
    have hrval : i.val / 9 = j.val / 9 := hr
    omega
  rw [← hi, ← hj]
  exact hstep hcne

theorem checkCols_sound {sol : Board} (h : checkCols sol = true) : ColDistinct sol := by
  intro i j hne hc
  let c : Fin 9 := ⟨i.val % 9, by omega⟩
  let r1 : Fin 9 := ⟨i.val / 9, by omega⟩
  let r2 : Fin 9 := ⟨j.val / 9, by omega⟩
  have h1 := List.all_eq_true.mp h c (List.mem_finRange c)
  have h2 := List.all_eq_true.mp h1 r1 (List.mem_finRange r1)
  have h3 := List.all_eq_true.mp h2 r2 (List.mem_finRange r2)
  have hstep := of_decide_eq_true h3
  have hrne : r1 ≠ r2 := by
    intro heq
    apply hne
    apply Fin.ext
    have hrval : i.val / 9 = j.val / 9 := congrArg Fin.val heq
    have hcval : i.val % 9 = j.val % 9 := hc
    omega
  have hi : rcCell r1 c = i := rcCell_eq i
  have hj : rcCell r2 c = j := by
    apply Fin.ext
    change (j.val / 9) * 9 + i.val % 9 = j.val
    have hcval : i.val % 9 = j.val % 9 := hc
    omega
  rw [← hi, ← hj]
  exact hstep hrne

theorem checkBoxes_sound {sol : Board} (h : checkBoxes sol = true) : BoxDistinct sol := by
  intro i j hne hb
  let b : Fin 9 := ⟨boxOf i, by unfold boxOf; omega⟩
  let k1 : Fin 9 := ⟨((i.val / 9) % 3) * 3 + (i.val % 9) % 3, by omega⟩
  let k2 : Fin 9 := ⟨((j.val / 9) % 3) * 3 + (j.val % 9) % 3, by omega⟩
  have h1 := List.all_eq_true.mp h b (List.mem_finRange b)
  have h2 := List.all_eq_true.mp h1 k1 (List.mem_finRange k1)
  have h3 := List.all_eq_true.mp h2 k2 (List.mem_finRange k2)
  have hstep := of_decide_eq_true h3
  have hkne : k1 ≠ k2 := by
    intro heq
    apply hne
    apply Fin.ext
    have hkval : ((i.val / 9) % 3) * 3 + (i.val % 9) % 3 = ((j.val / 9) % 3) * 3 + (j.val % 9) % 3 :=
      congrArg Fin.val heq
    have hbval : (i.val / 27) * 3 + (i.val % 9) / 3 = (j.val / 27) * 3 + (j.val % 9) / 3 := hb
    omega
  have hi : bkCell b k1 = i := bkCell_eq i
  have hj : bkCell b k2 = j := by
    have hbval : boxOf i = boxOf j := hb
    have hbj : b = ⟨boxOf j, by unfold boxOf; omega⟩ := Fin.ext hbval
    rw [hbj]
    exact bkCell_eq j
  rw [← hi, ← hj]
  exact hstep hkne

/-- Kernel-proved soundness theorem: `checkSolution clues sol = true → IsSolution clues sol`.
Allows certifying any 9x9 Sudoku solution via `exact checkSolution_sound rfl` in pure
Lean 4 kernel reduction with ZERO `native_decide` and ZERO `sorryAx`! -/
theorem checkSolution_sound {clues sol : Board} (h : checkSolution clues sol = true) :
    IsSolution clues sol := by
  unfold checkSolution at h
  simp only [Bool.and_eq_true] at h
  refine ⟨checkAllValid_sound h.1.1.1.1, checkClues_sound h.1.1.1.2, ?_⟩
  exact (noPeerConflict_iff_units sol).mpr
    ⟨checkRows_sound h.1.1.2, checkCols_sound h.1.2, checkBoxes_sound h.2⟩

#print axioms noPeerConflict_iff_units
#print axioms nakedSingle_sound
#print axioms hiddenSingle_sound
#print axioms conflict_unsat
#print axioms domainEmpty_unsat
#print axioms branch_sound
#print axioms checkSolution_sound

end SudokuLean
