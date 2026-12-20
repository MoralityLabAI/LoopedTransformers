import Wire
namespace Reprove
open Lean Meta

/-- Tree of constant heads and their arguments. No theorem names from proof text. -/
partial def view (e : Expr) (depth : Nat := 8) : Json := Id.run do
  if depth == 0 then return toJson "_"
  let sub := fun x => view x (depth-1)
  let fn := e.getAppFn.consumeMData
  let tag := match fn with
    | .const n _ => n.toString
    | .bvar i => "?" ++ toString i
    | .fvar _ => "?"
    | .lit (.natVal k) => "#" ++ toString k
    | .lam .. => "λ"
    | .forallE .. => "∀"
    | .sort .. => "*"
    | _ => "_"
  let fields := match fn with
    | .lam _ _ b _ => #[sub b]
    | .forallE _ d b _ => #[sub d,sub b]
    | _ => #[]
  if !e.isApp && fields.isEmpty then return toJson tag
  return Json.arr ((#[toJson tag] ++ fields) ++ (e.getAppArgs.map sub))

partial def summary (t : Expr) (ds : Array Json := #[]) : Json :=
  match t.consumeMData with
  | .forallE _ d b _ => summary b (ds.push (view d))
  | e => Json.arr #[view e,Json.arr ds]

def scopeName (m : Name) : Bool :=
  [`Mathlib.Topology,`Mathlib.Order,`Mathlib.Data,`Mathlib.Algebra,`Mathlib.Logic,
   `Mathlib.GroupTheory,`Mathlib.SetTheory].any (·.isPrefixOf m)

def allowed (env : Environment) (n : Name) : Bool := Id.run do
  let some i := env.getModuleIdxFor? n | return false
  let some c := env.find? n | return false
  return scopeName env.header.modules[i.toNat]!.module && publicTheorem c

def inspectGoal (g : MVarId) : MetaM Json := g.withContext do
  let mut ctx := #[]
  for localDecl in ← getLCtx do
    if localDecl.isImplementationDetail then continue
    let t ← instantiateMVars localDecl.type
    if ← isProp t then ctx := ctx.push (view t)
  return Json.arr #[view (← instantiateMVars (← g.getType)),Json.arr ctx]

end Reprove
