import NativeSystems
import Lean

/-! Reify elaborated inequalities, retaining each hypothesis or lattice projection as a proof. -/
open Lean Meta
namespace Race.Native

structure Point where
  atom : Nat
  word : Word

structure Edge where
  src : Point
  dst : Point
  proof : Expr

structure Graph where
  atoms : Array Expr := #[]
  facts : Array Edge := #[]

def signs (w : Word) : List Int :=
  w.map fun (up, i) => if up then Int.ofNat i else -Int.ofNat i

def request (g : Graph) (n : Nat) (s t : Point) : Json :=
  Json.arr #[toJson n, toJson s.atom, toJson (signs s.word), toJson t.atom, toJson (signs t.word),
    Json.arr (g.facts.map fun e => Json.arr #[toJson e.src.atom, toJson (signs e.src.word),
      toJson e.dst.atom, toJson (signs e.dst.word)])]

structure View where
  sys : Expr
  carrier : Expr
  levels : Nat

/-- Only peel an operation when applying it to a strict subterm reconstructs the term.
    Two arguments down the right spine allow e.g. u (l x) from a Galois connection. -/
def peel (v : View) (e : Expr) : MetaM (Option ((Bool × Nat) × Expr)) := do
  let mut x := e.consumeMData
  for _ in [:2] do
    unless x.isApp do break
    x := x.appArg!.consumeMData
    unless ← isDefEq (← inferType x) v.carrier do continue
    for j in [:v.levels] do
      for up in [true, false] do
        let op ← mkAppM ``Race.System.op #[v.sys, toExpr up, toExpr (j+1), x]
        if ← isDefEq e op then return some ((up, j+1), x)
  return none

def point (v : View) (e : Expr) : StateT Graph MetaM Point := do
  let mut x := e.consumeMData
  let mut w : Word := []
  for _ in [:24] do
    let some (letter, y) ← peel v x | break
    w := letter :: w
    x := y
  let atoms := (← get).atoms
  for h : j in [:atoms.size] do
    if ← isDefEq atoms[j] x then return ⟨j, w.reverse⟩
  if atoms.size ≥ 64 then throwError "mesh atom limit exceeded"
  modify fun g => {g with atoms := atoms.push x}
  return ⟨atoms.size, w.reverse⟩

def endpoints (v : View) (e : Expr) : MetaM (Option (Expr × Expr)) := do
  let ty := e.consumeMData
  unless ty.isAppOf ``LE.le || ty.isAppOf ``HasSubset.Subset || ty.isAppOf ``Set.Subset ||
      ty.isAppOf ``Eq do return none
  if ty.getAppNumArgs < 3 then return none
  let x := ty.appFn!.appArg!
  let y := ty.appArg!
  unless ← isDefEq (← inferType x) v.carrier do return none
  -- X and its order dual are definitionally equal as types. Their relations differ.
  unless ty.isAppOf ``Eq do
    let cmp ← mkAppOptM ``LE.le #[some v.carrier, none, some x, some y]
    unless ← isDefEq ty cmp do return none
  return some (x,y)

theorem eqEdges {X : Type*} [PartialOrder X] {x y : X} (h : x = y) :
    x ≤ y ∧ y ≤ x := ⟨h.le,h.ge⟩

def addFact (v : View) (h : Expr) : StateT Graph MetaM Unit := do
  let ty := (← inferType h).consumeMData
  let some (x,y) ← endpoints v ty | return
  let s ← point v x
  let t ← point v y
  if ty.isAppOf ``Eq then
    let both ← mkAppOptM ``eqEdges #[some v.carrier,none,some x,some y,some h]
    let f ← mkAppM ``And.left #[both]
    let b ← mkAppM ``And.right #[both]
    modify fun g => {g with facts := (g.facts.push ⟨s,t,f⟩).push ⟨t,s,b⟩}
  else
    modify fun g => {g with facts := g.facts.push ⟨s,t,h⟩}

theorem projections {X : Type*} [SemilatticeInf X] (x y : X) :
    x ⊓ y ≤ x ∧ x ⊓ y ≤ y := ⟨inf_le_left, inf_le_right⟩
theorem injections {X : Type*} [SemilatticeSup X] (x y : X) :
    x ≤ x ⊔ y ∧ y ≤ x ⊔ y := ⟨le_sup_left, le_sup_right⟩

def isMeet (x : Expr) : Bool := x.isAppOf ``Min.min || x.isAppOf ``Inter.inter
def isJoin (x : Expr) : Bool := x.isAppOf ``Max.max || x.isAppOf ``Union.union

def collect (v : View) (x y : Expr) : StateT Graph MetaM (Point × Point) := do
  let s ← point v x
  let t ← point v y
  for decl in ← getLCtx do
    if decl.isImplementationDetail then continue
    let ty := decl.type.consumeMData
    if ty.isAppOf ``IsOpen then
      addFact v (← mkAppM ``IsOpen.interior_eq #[decl.toExpr])
    else if ty.isAppOf ``IsClosed then
      addFact v (← mkAppM ``IsClosed.closure_eq #[decl.toExpr])
    else
      addFact v decl.toExpr
  -- Processing new atoms too exposes nested meets and joins. Only add facts
  -- whose projections are themselves theorems in the ambient order.
  for j in [:64] do
    let some a := (← get).atoms[j]? | break
    unless isMeet a || isJoin a do continue
    let some p ← liftM (observing? (mkAppM (if isMeet a then ``projections else ``injections)
      #[a.appFn!.appArg!,a.appArg!]) : MetaM _) | continue
    addFact v (← mkAppM ``And.left #[p])
    addFact v (← mkAppM ``And.right #[p])
  if (← get).facts.size > 96 then throwError "mesh fact limit exceeded"
  return (s,t)

end Race.Native
