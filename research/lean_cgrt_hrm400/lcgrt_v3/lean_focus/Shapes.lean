import Mathlib

namespace GoalInspection
open Lean Meta Elab Tactic Command

/- A shallow syntactic tree. A mismatch is NOT evidence of inapplicability. -/
def sketch (e : Expr) (depth : Nat) : Json :=
  match depth with
  | 0 => .str "*"
  | n+1 =>
    let term := e.consumeMData
    let head := term.getAppFn
    let label := match head with
      | .const c _ => c.toString
      | .bvar i => "$" ++ toString i
      | .fvar _ => "%"
      | .mvar _ => "?"
      | .lam .. => "fun"
      | .forallE .. => "forall"
      | .sort .. => "Sort"
      | .lit (.natVal i) => toString i
      | _ => "*"
    let args := term.getAppArgs
    if args.isEmpty then .str label else
    .arr (#[Json.str label] ++ (args.extract (args.size - 5) args.size).map fun x => sketch x n)

partial def rule (e : Expr) (args : Array Json := #[]) : Json :=
  match e.consumeMData with
  | .forallE _ ty body bi =>
    let args := if bi == .default then args.push (sketch ty 2) else args
    rule body args
  | rest => .arr #[sketch rest 4, .arr args]

elab "recordTargets" : tactic => do
  for g in ← getGoals do
    g.withContext do
      let t ← instantiateMVars (← g.getType)
      let mut hypotheses := #[]
      for decl in ← getLCtx do
        if decl.isImplementationDetail then continue
        let ty ← instantiateMVars decl.type
        if ← isProp ty then hypotheses := hypotheses.push (sketch ty 3)
      let data := Json.mkObj [("target", toJson (← ppExpr t).pretty), ("shape", sketch t 4),
        ("facts", Json.arr hypotheses)]
      logInfo m!"FOCUS {data.compress}"

private def allowed (s : String) : Bool :=
  ["Mathlib.RingTheory.", "Mathlib.LinearAlgebra.", "Mathlib.Topology.",
   "Mathlib.FieldTheory.", "Mathlib.Order.", "Mathlib.Analysis.Normed.",
   "Mathlib.GroupTheory.Subgroup.", "Mathlib.Data.Finset.", "Mathlib.Data.Set.",
   "Mathlib.CategoryTheory.Limits.", "Mathlib.Geometry."].any (s.startsWith ·)

set_option maxHeartbeats 0 in
run_cmd do
  let some dest ← IO.getEnv "FOCUS_TYPE_EXPORT" | return
  let out ← IO.FS.Handle.mk dest .writeNew
  let env ← getEnv
  let mut count : Nat := 0
  for (name, info) in env.constants do
    if name.isInternal || !info.isTheorem then continue
    let some i := env.getModuleIdxFor? name | continue
    let mod := toString env.header.moduleNames[i.toNat]!
    if !allowed mod then continue
    let n := name.toString
    if n.contains "«" || n.contains "_private" then continue
    out.putStrLn (Json.arr #[toJson n, toJson mod, rule info.type]).compress
    count := count + 1
  out.flush
  logInfo m!"Exported {count} theorem type sketches"

end GoalInspection
