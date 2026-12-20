import Dispatch
open Lean Elab Command Reprove

namespace Dispatch

/-- Check a recorded action sequence on the exact proposition and reject a partial proof. -/
def prove (p : Problem) (actions : Array Action) (n : Name) : CommandElabM Json := do
  let result ← liftTermElabM (Dispatch.run p actions n)
  unless (result.getObjValAs? String "status") == .ok "solved" do
    throwError "proof left subgoals"
  return result

def replay (text : String) (n : Name) : CommandElabM Unit := do
  let .ok (p,actions) := (Json.parse text).bind (fromJson? (α := Problem × Array Action))
    | throwError "malformed proof data"
  let result ← prove p actions n
  logInfo m!"{p.target} {result.compress}"

/-- Resolve the original definition again in the caller's environment. The
    generated example checks the resulting theorem against that definition. -/
def confirm (goal n : Name) (text : String) : CommandElabM Unit := do
  let .defnInfo c ← getConstInfo goal | throwError "expected a proposition definition"
  unless c.type == mkSort .zero do throwError "expected a proposition"
  let some v := Ty.read c.value | throwError "unsupported statement"
  unless ← liftTermElabM (Meta.isDefEq v.build c.value) do throwError "statement changed"
  let .ok actions := (Json.parse text).bind (fromJson? (α := Array Action))
    | throwError "bad actions"
  let _ ← prove ⟨`custom,n,c.levelParams,v⟩ actions n

end Dispatch
