import Dispatch
open Lean Reprove

private def evaluate (env : Environment) (p : Problem) (a : Array Action)
    (verbose : Bool) : IO Json := do
  if env.contains p.target || (env.getModuleIdx? p.origin).isSome then
    return Json.mkObj [("status",toJson "blocked"),("collision",toJson (env.contains p.target)),
      ("moduleLoaded",toJson (env.getModuleIdx? p.origin).isSome)]
  let specialist := a[0]?.any (fun x => x.lemmaName == `dispatch)
  let limit : Nat := if specialist then 2500 else 120000
  let opts := (({} : Options).setBool `Elab.async false).set `maxHeartbeats limit
  try
    let ctx : Core.Context := {fileName := "<reprove>", fileMap := default, options := opts, initHeartbeats := ← IO.getNumHeartbeats, maxRecDepth := 2048}
    let (reply,state,_) ← (Dispatch.run p a `ReprovedGoal).toIO ctx {env := env}
    if state.messages.hasErrors then
      return Json.mkObj [("status",toJson "failed"),("error",toJson "elaboration error")]
    return reply
  catch e =>
    return Json.mkObj [("status",toJson "failed"),("error", toJson (if verbose then (e.toString.take 320).toString else ""))]

private def process (env : Environment) (line : String) : IO Unit := do
  let (p,paths,verbose) : Problem × Array (Array Action) × Bool ←
    IO.ofExcept ((Json.parse line).bind fromJson?)
  let out ← paths.mapM fun path => do
    let before ← IO.getNumHeartbeats
    let t ← IO.monoNanosNow
    let r ← evaluate env p path verbose
    let ns := (← IO.monoNanosNow) - t
    let beats := (← IO.getNumHeartbeats) - before
    return (r.setObjVal! "beats" (toJson beats)).setObjVal! "ns" (toJson ns)
  let stdout ← IO.getStdout
  stdout.putStrLn (toJson out).compress
  stdout.flush

unsafe def main (_ : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  enableInitializersExecution
  let opts := ({} : Options).setBool `Elab.async false
  let env ← importModules #[{module := `BaseLibrary}] opts (trustLevel := 0) (loadExts := true)
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  stdout.putStrLn (Json.mkObj [("lean",toJson Lean.versionString),("modules",toJson env.header.modules.size)]).compress
  stdout.flush
  repeat
    let line ← stdin.getLine
    if line.trimAscii.isEmpty then break
    process (env.setMainModule `ReproveIsolated) line
