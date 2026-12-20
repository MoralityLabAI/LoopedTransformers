import Lean

/- Run only on trusted, locally assembled Lean source. No proof is shared
   between branches, even when two branches use the same declaration name. -/
open Lean Elab

structure CaseInput where
  key : String
  context : String
  reduced : Option String := none
  attempts : Array String
  deriving FromJson

private def compilePart (base : Command.State) (source : String) : IO Command.State := do
  let ictx := Parser.mkInputContext source "<local>"
  let result ← IO.processCommands ictx {} { base with messages := {}, infoState := {} }
  return result.commandState

private def report (st : Command.State) : IO String := do
  let mut lines := #[]
  for msg in st.messages.toList do
    if msg.severity == .error then
      return "error " ++ ((← msg.data.toString).take 150).toString
    if msg.severity == .information then
      let line ← msg.data.toString
      if line.contains "axioms" then lines := lines.push line
  return String.intercalate "\n" lines.toList

private def runCase (s : Command.State) (row : CaseInput) : IO Json := do
  let start ← IO.monoNanosNow
  let full ← compilePart s row.context
  let reduced := full.messages.hasErrors && row.reduced.isSome
  let base ← if reduced then compilePart s (row.reduced.getD "") else pure full
  let setup := (← IO.monoNanosNow) - start
  let mut replies := #[]
  if !base.messages.hasErrors then
    for text in row.attempts do
      let t ← IO.monoNanosNow
      let st ← compilePart base text
      let reply ← report st
      replies := replies.push (toJson (reply, (← IO.monoNanosNow) - t))
  let err ← if base.messages.hasErrors then report base else pure ""
  return Json.mkObj [("key", toJson row.key), ("context_ns",toJson setup),
    ("reduced",toJson reduced), ("error",toJson err), ("results",toJson replies),
    ("lean",toJson Lean.versionString)]

unsafe def main (args : List String) : IO Unit := do
  let [input, output] := args | throw <| IO.userError "expected input.jsonl output.jsonl"
  initSearchPath (← findSysroot)
  enableInitializersExecution
  let opts := ({} : Options).setBool `Elab.async false
  let env ← importModules #[{module := `Mathlib}] opts (loadExts := true)
  let state := Command.mkState (env.setMainModule `LocalProofTrial) {} opts
  let file ← IO.FS.Handle.mk output .writeNew
  for line in (← IO.FS.lines input) do
    let row : CaseInput ← IO.ofExcept ((Json.parse line).bind fromJson?)
    let result ← runCase state row
    file.putStrLn result.compress
    file.flush
