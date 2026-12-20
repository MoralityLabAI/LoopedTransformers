import Engine
open Lean Reprove

private def evaluate (env : Environment) (p : Problem) (a : Array Action)
    (verbose : Bool) : IO Json := do
  let opts := (({} : Options).setBool `Elab.async false).set `maxHeartbeats (120000 : Nat)
  try
    let ctx : Core.Context := {fileName := "<reprove>", fileMap := default, options := opts, initHeartbeats := ← IO.getNumHeartbeats, maxRecDepth := 2048}
    let (reply,_,_) ← (build p a `ReprovedGoal).toIO ctx {env := env}
    return reply
  catch e =>
    return Json.mkObj [("status",toJson "failed"),("error", toJson (if verbose then (e.toString.take 320).toString else ""))]

private def process (env : Environment) (line : String) : IO Unit := do
  let (p,paths,verbose) : Problem × Array (Array Action) × Bool ←
    IO.ofExcept ((Json.parse line).bind fromJson?)
  let out ← paths.mapM fun path => evaluate env p path verbose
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
