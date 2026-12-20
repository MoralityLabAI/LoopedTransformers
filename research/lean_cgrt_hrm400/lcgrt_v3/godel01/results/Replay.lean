import Init
namespace Replay

-- 22b0a214b926c3a4 / d71a5722fb088348
def left0 (a : Fin 6) : Prop := a = 5 ∨ a = 0
def right0 (a : Fin 6) : Prop := a = 3
theorem disjoint0 : ∀ a : Fin 6, ¬ (left0 a ∧ right0 a) := by
  unfold left0 right0
  decide
theorem feasible0 : (∃ a, left0 a) ∧ (∃ b, right0 b) := by
  unfold left0 right0
  decide
theorem blocked0 (f : Unit → Fin 6) : ¬ (left0 (f ()) ∧ right0 (f ())) :=
  disjoint0 (f ())
#print axioms disjoint0
#print axioms feasible0
#print axioms blocked0

-- Bit add, left = false, right = true
def choose0 (v : Bool) : Fin 6 := if v = false then 5 else 3
theorem restore0 : left0 (choose0 false) ∧ right0 (choose0 true) ∧
    ¬left0 (choose0 true) ∧ ¬right0 (choose0 false) := by
  unfold left0 right0 choose0
  decide
#print axioms restore0

-- d79e1e7d1fb07132 / dbce98b695758d38
def left1 (a : Fin 6) : Prop := a = 1 ∨ a = 2
def right1 (a : Fin 6) : Prop := a = 4
theorem disjoint1 : ∀ a : Fin 6, ¬ (left1 a ∧ right1 a) := by
  unfold left1 right1
  decide
theorem feasible1 : (∃ a, left1 a) ∧ (∃ b, right1 b) := by
  unfold left1 right1
  decide
theorem blocked1 (f : Unit → Fin 6) : ¬ (left1 (f ()) ∧ right1 (f ())) :=
  disjoint1 (f ())
#print axioms disjoint1
#print axioms feasible1
#print axioms blocked1

-- Bit abs, left = false, right = true
def choose1 (v : Bool) : Fin 6 := if v = false then 1 else 4
theorem restore1 : left1 (choose1 false) ∧ right1 (choose1 true) ∧
    ¬left1 (choose1 true) ∧ ¬right1 (choose1 false) := by
  unfold left1 right1 choose1
  decide
#print axioms restore1

-- b655788ed2c76830 / d71a5722fb088348
def left2 (a : Fin 6) : Prop := a = 5 ∨ a = 0
def right2 (a : Fin 6) : Prop := a = 3
theorem disjoint2 : ∀ a : Fin 6, ¬ (left2 a ∧ right2 a) := by
  unfold left2 right2
  decide
theorem feasible2 : (∃ a, left2 a) ∧ (∃ b, right2 b) := by
  unfold left2 right2
  decide
theorem blocked2 (f : Unit → Fin 6) : ¬ (left2 (f ()) ∧ right2 (f ())) :=
  disjoint2 (f ())
#print axioms disjoint2
#print axioms feasible2
#print axioms blocked2

-- Bit add, left = false, right = true
def choose2 (v : Bool) : Fin 6 := if v = false then 5 else 3
theorem restore2 : left2 (choose2 false) ∧ right2 (choose2 true) ∧
    ¬left2 (choose2 true) ∧ ¬right2 (choose2 false) := by
  unfold left2 right2 choose2
  decide
#print axioms restore2

-- cfce0b314a3c9c12 / dbce98b695758d38
def left3 (a : Fin 6) : Prop := a = 1
def right3 (a : Fin 6) : Prop := a = 4
theorem disjoint3 : ∀ a : Fin 6, ¬ (left3 a ∧ right3 a) := by
  unfold left3 right3
  decide
theorem feasible3 : (∃ a, left3 a) ∧ (∃ b, right3 b) := by
  unfold left3 right3
  decide
theorem blocked3 (f : Unit → Fin 6) : ¬ (left3 (f ()) ∧ right3 (f ())) :=
  disjoint3 (f ())
#print axioms disjoint3
#print axioms feasible3
#print axioms blocked3

-- Bit abs, left = false, right = true
def choose3 (v : Bool) : Fin 6 := if v = false then 1 else 4
theorem restore3 : left3 (choose3 false) ∧ right3 (choose3 true) ∧
    ¬left3 (choose3 true) ∧ ¬right3 (choose3 false) := by
  unfold left3 right3 choose3
  decide
#print axioms restore3

-- 22b0a214b926c3a4 / e5673d8e269364c6
def left4 (a : Fin 6) : Prop := a = 5 ∨ a = 0
def right4 (a : Fin 6) : Prop := a = 3
theorem disjoint4 : ∀ a : Fin 6, ¬ (left4 a ∧ right4 a) := by
  unfold left4 right4
  decide
theorem feasible4 : (∃ a, left4 a) ∧ (∃ b, right4 b) := by
  unfold left4 right4
  decide
theorem blocked4 (f : Unit → Fin 6) : ¬ (left4 (f ()) ∧ right4 (f ())) :=
  disjoint4 (f ())
#print axioms disjoint4
#print axioms feasible4
#print axioms blocked4

-- Bit add, left = false, right = true
def choose4 (v : Bool) : Fin 6 := if v = false then 5 else 3
theorem restore4 : left4 (choose4 false) ∧ right4 (choose4 true) ∧
    ¬left4 (choose4 true) ∧ ¬right4 (choose4 false) := by
  unfold left4 right4 choose4
  decide
#print axioms restore4

-- b655788ed2c76830 / e5673d8e269364c6
def left5 (a : Fin 6) : Prop := a = 5 ∨ a = 0
def right5 (a : Fin 6) : Prop := a = 3
theorem disjoint5 : ∀ a : Fin 6, ¬ (left5 a ∧ right5 a) := by
  unfold left5 right5
  decide
theorem feasible5 : (∃ a, left5 a) ∧ (∃ b, right5 b) := by
  unfold left5 right5
  decide
theorem blocked5 (f : Unit → Fin 6) : ¬ (left5 (f ()) ∧ right5 (f ())) :=
  disjoint5 (f ())
#print axioms disjoint5
#print axioms feasible5
#print axioms blocked5

-- Bit add, left = false, right = true
def choose5 (v : Bool) : Fin 6 := if v = false then 5 else 3
theorem restore5 : left5 (choose5 false) ∧ right5 (choose5 true) ∧
    ¬left5 (choose5 true) ∧ ¬right5 (choose5 false) := by
  unfold left5 right5 choose5
  decide
#print axioms restore5

end Replay
