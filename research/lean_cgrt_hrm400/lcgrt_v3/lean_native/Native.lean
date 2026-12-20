import NativeGraph

/-! The elaborator accepts numeric certificates only. No declarations from the worker
    are imported. Every proof term is rebuilt against the original local context. -/
open Lean Meta Elab Tactic
namespace Race.Native

abbrev Path := List (Nat × List Int)

def word (n : Nat) (xs : List Int) : MetaM Word := do
  if xs.length > 4096 || xs.any (fun x => x == 0 || x.natAbs > n) then
    throwError "invalid operator"
  return xs.map fun x => (decide (0 < x), x.natAbs)

def replay (v : View) (g : Graph) (t : Point) (s : Point) (p : Path) : MetaM Expr := do
  let mut trace := #[]
  let mut a := s
  for (j,cs) in p do
    let some e := g.facts[j]? | throwError "unknown fact {j}"
    let c ← word v.levels cs
    unless a.atom == e.src.atom && below a.word (c ++ e.src.word) do
      throwError "invalid step at fact {j}"
    trace := trace.push (a.word, c, e)
    a := ⟨e.dst.atom, c ++ e.dst.word⟩
  unless a.atom == t.atom && below a.word t.word do throwError "path leaves an open goal"
  let yes ← mkEqRefl (toExpr true)
  let z ← mkAppM ``Race.System.run #[v.sys,toExpr t.word,g.atoms[t.atom]!]
  let mut pr ← mkAppM ``Race.System.stop #[v.sys,toExpr a.word,toExpr t.word,g.atoms[t.atom]!,yes]
  for (w,c,e) in trace.reverse do
    pr ← mkAppOptM ``Race.System.link #[none,none,some v.sys,some (toExpr w),some (toExpr c),
      some (toExpr e.src.word),some (toExpr e.dst.word),some g.atoms[e.src.atom]!,
      some g.atoms[e.dst.atom]!,some z,some e.proof,some yes,some pr]
  return pr

inductive Tree where
  | done (pr : Expr)
  | wrap (rule : Name) (args : Array Expr) (sub : Tree)
  | leaf (g : Graph) (s t : Point)
  | fork (rule : Name) (left right : Tree)

def tree (v : View) (x y : Expr) : Nat → MetaM Tree
  | 0 => throwError "mesh split depth exceeded"
  | k+1 => do
    let px ← peel v x
    let py ← peel v y
    if let some ((sx,i),a) := px then
      if let some ((sy,j),b) := py then
        if i == j && sx && sy && isJoin a then
          return .wrap ``removeClosure #[v.sys,toExpr i,a,b] (← tree v a y k)
        if i == j && !sx && !sy && isMeet b then
          return .wrap ``removeInterior #[v.sys,toExpr i,a,b] (← tree v x b k)
    if isJoin x && px.isNone then
      return .fork ``sup_le (← tree v x.appFn!.appArg! y k) (← tree v x.appArg! y k)
    if isMeet y && py.isNone then
      return .fork ``le_inf (← tree v x y.appFn!.appArg! k) (← tree v x y.appArg! k)
    if y.isAppOf ``Top.top || y.isAppOf ``Set.univ || x.isAppOf ``Bot.bot ||
        x.isAppOf ``EmptyCollection.emptyCollection then
      let ty ← mkAppM ``LE.le #[x,y]
      for (rule,a) in [(``topEdge,x),(``botEdge,y)] do
        if let some pr ← observing? (mkAppM rule #[a]) then
          if ← isDefEq (← inferType pr) ty then return .done pr
    let ((a,b),g) ← (collect v x y).run {}
    return .leaf g a b

def prepare (v : View) (ty : Expr) : MetaM Tree := do
  if ty.hasMVar || v.sys.hasMVar then throwError "unresolved metavariable in input"
  let some (a,b) ← endpoints v ty | throwError "expected an equality or inequality on {v.carrier}"
  if ty.consumeMData.isAppOf ``Eq then
    return .fork ``le_antisymm (← tree v a b 16) (← tree v b a 16)
  tree v a b 16

def tasks (n : Nat) : Tree → List Json
  | .done _ => []
  | .wrap _ _ sub => tasks n sub
  | .leaf g s t => [request g n s t]
  | .fork _ l r => tasks n l ++ tasks n r

def assemble (v : View) : Tree → StateT (List Path) MetaM Expr
  | .done pr => pure pr
  | .wrap rule args sub => do mkAppM rule (args.push (← assemble v sub))
  | .leaf g s t => do
    let p::ps ← get | throwError "missing certificate"
    set ps
    replay v g t s p
  | .fork rule l r => do
    let left ← assemble v l
    let right ← assemble v r
    mkAppM rule #[left,right]

def view (d : Syntax) (n : Nat) : TacticM View := do
  unless 1 ≤ n && n ≤ 64 do throwError "expected 1 to 64 levels"
  let sys ← elabTerm d none
  let ty ← whnf (← inferType sys)
  unless ty.isAppOf ``Race.System do throwError "expected a Race.System"
  return ⟨sys,ty.getAppArgs[0]!,n⟩

def emitTasks (v : View) (ty : Expr) : TacticM Unit := do
  let q := tasks v.levels (← prepare v ty)
  logInfo m!"MESH {(toJson q).compress}"

elab "mesh_query " d:term:max n:num " => " t:term : tactic => withMainContext do
  let v ← view d n.getNat
  emitTasks v (← elabTerm t (some (mkSort .zero)))

elab "mesh_dump " d:term:max n:num : tactic => withMainContext do
  emitTasks (← view d n.getNat) (← getMainTarget)

elab "mesh_path " d:term:max n:num p:str : tactic => withMainContext do
  let v ← view d n.getNat
  let ty ← getMainTarget
  let tr ← prepare v ty
  let .ok data := Json.parse p.getString | throwError "expected JSON array"
  let .ok paths := (fromJson? data : Except String (List Path)) | throwError "invalid certificate"
  unless (toJson paths).compress == data.compress do throwError "invalid numeric fields"
  let (pr,rest) ← (assemble v tr).run paths
  unless rest.isEmpty do throwError "unused certificate"
  unless ← isDefEq ty (← inferType pr) do throwError "certificate type mismatch"
  closeMainGoal `mesh_path pr

end Race.Native
