import Lean

open Lean Elab

private def run (base : Command.State) (text : String) : IO Command.State := do
  let result ← IO.processCommands (Parser.mkInputContext text "<focus>") {}
    {base with messages := {}, infoState := {}}
  return result.commandState

private def inspectBranch (base : Command.State) (source : String) : IO Json := do
  let t ← IO.monoNanosNow
  let st ← run base source
  let mut errors := #[]
  let mut targets := #[]
  let mut reports := #[]
  for msg in st.messages.toList do
    let s ← msg.data.toString
    if msg.severity == .error then
      errors := errors.push (s.take 240).toString
    if msg.severity == .information then
      if s.startsWith "FOCUS " then
        targets := targets.push (← IO.ofExcept (Json.parse (s.drop 6).toString))
      if s.startsWith "'" && s.contains "axioms" then reports := reports.push s
  return Json.mkObj [("ns",toJson ((← IO.monoNanosNow) - t)),
    ("errors",toJson errors), ("targets", Json.arr targets), ("reports", toJson reports)]

/- The host supplies only locally assembled trusted declarations. No runtime MCP
   text is executed. Each branch starts from the same immutable command state. -/
unsafe def main (args : List String) : IO Unit := do
  let [file] := args | throw <| IO.userError "expected Shapes.lean"
  initSearchPath (← findSysroot)
  enableInitializersExecution
  let opts := ({} : Options).setBool `Elab.async false
  let env ← importModules #[{module := `Mathlib}] opts (loadExts := true)
  let s := Command.mkState (env.setMainModule `FocusTrial) {} opts
  let text ← IO.FS.readFile file
  let base ← run s (text.replace "import Mathlib" "")
  if base.messages.hasErrors then
    for msg in base.messages.toList do
      if msg.severity == .error then IO.eprintln (← msg.data.toString)
    throw <| IO.userError "inspection failed to load"
  let input ← IO.getStdin
  let output ← IO.getStdout
  output.putStrLn (Json.mkObj [("lean",toJson Lean.versionString)]).compress
  output.flush
  repeat
    let line ← input.getLine
    if line.trimAscii.isEmpty then break
    let req : String ← IO.ofExcept ((Json.parse line).bind fromJson?)
    let reply ← inspectBranch base req
    output.putStrLn reply.compress
    output.flush
