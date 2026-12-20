import BaseLibrary
import Engine
open Lean Elab Command Tactic Reprove

/-- Dump the type of a named proposition as data. No tactic text is sent. -/
elab "#capture_goal " id:ident : command => do
  let name ← resolveGlobalConstNoOverload id
  let .defnInfo c ← getConstInfo name | throwError "expected a definition of a proposition"
  unless c.type == mkSort .zero do throwError "expected a proposition"
  let some v := Ty.read c.value | throwError "expected a closed proposition"
  let p : Problem := ⟨`custom,c.name,c.levelParams,v⟩
  let text := (toJson p).compress
  let .ok other := (Json.parse text).bind (fromJson? (α := Problem)) | throwError "cannot serialize"
  unless other.target == name && other.params == c.levelParams &&
      (← liftTermElabM (Meta.isDefEq c.value other.statement.build)) do
    throwError "changed proposition"
  logInfo ("REPROVE " ++ text)

/-- Direct replay on the caller's actual Lean goal with no model at verification time. -/
elab "premise_replay " s:str : tactic => do
  let .ok acts := (Json.parse s.getString).bind (fromJson? (α := Array Action))
    | throwError "bad action list"
  liftMetaTactic fun g => do
    let mut goals ← finish [g]
    for a in acts do
      let g::rest := goals | throwError "trailing action"
      goals ← finish ((← applyOne g a) ++ rest)
    unless goals.isEmpty do throwError "proof still has open goals"
    return []
