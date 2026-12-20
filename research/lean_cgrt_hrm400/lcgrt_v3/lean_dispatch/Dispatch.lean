import BaseLibrary
import Engine

open Lean Meta Reprove
namespace Dispatch

/-- A route is data, not an interactive tactic expression. Only canonical
    names from the base library may populate a bounded context. -/
def tacticFor (method : String) (names : Array Name) : MetaM Syntax := do
  if names.size > 4 || names.toList.eraseDups.length != names.size then
    throwError "invalid evidence budget"
  let env ← getEnv
  for n in names do
    unless allowed env n do throwError "unknown premise"
  if !names.isEmpty && !(["guide", "point", "derive"].contains method) then
    throwError "unused evidence"
  let ids := names.map mkCIdent
  match method with
  | "clean" => `(tactic| simp_all)
  | "ext" => `(tactic| ext <;> simp_all)
  | "split" => `(tactic| constructor <;> simp_all)
  | "logic" => `(tactic| grind (gen := 4) (ematch := 3))
  | "auto" => `(tactic| aesop (config := { maxRuleApplications := 20, maxRuleApplicationDepth := 5 }))
  | "guide" => `(tactic| simp_all [$[$ids:ident],*])
  | "point" => `(tactic| ext <;> simp_all [$[$ids:ident],*])
  | "derive" => `(tactic| solve_by_elim (maxDepth := 4) [$[$ids:ident],*])
  | _ => throwError "unknown route"

def run (p : Problem) (path : Array Action) (n : Name) : MetaM Json := do
  let some first := path[0]? | return ← build p path n
  if ["apply","simp","back"].contains first.method then return ← build p path n
  if first.lemmaName != `dispatch then throwError "invalid marker"
  let tail := path.extract 1 path.size
  unless tail.all (·.method == "hint") do throwError "bad hint"
  let names := tail.map (·.lemmaName)
  if first.method == "bridge" then
    if names.isEmpty || names.size > 4 || names.toList.eraseDups.length != names.size then
      throwError "bad context"
    let env ← getEnv
    unless names.all (allowed env) do throwError "invalid lemma"
    return ← build p #[first] n fun g _ => g.withContext do
      let saved ← saveState
      for name in names do
        try
          let code ← `(tactic| apply $(mkCIdent name):ident <;> simp_all)
          let (gs,_) ← Lean.Elab.runTactic g code
          if gs.isEmpty then return []
        catch _ => pure ()
        saved.restore
      throwError "no bridge"
  let code ← tacticFor first.method names
  build p #[first] n fun g _ => g.withContext do
    let (gs,_) ← Lean.Elab.runTactic g code
    return gs

end Dispatch
