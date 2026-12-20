import BaseLibrary
import View

/-! Training supervision comes only from checked proofs in the base library. -/
open Lean Elab Command Reprove
set_option maxHeartbeats 200000000
set_option maxRecDepth 8192

private partial def direct (e : Expr) : Name :=
  match e with
  | .lam _ _ b _ | .mdata _ b | .letE _ _ _ b _ => direct b
  | _ => e.getAppFn.constName?.getD .anonymous

run_cmd do
  let root := System.FilePath.mk (← IO.getEnv "REPROVE_DIR").get!
  let env ← getEnv
  let f ← IO.FS.Handle.mk (root / "library.jsonl") .write
  let mut total : Nat := 0
  for i in [:env.header.modules.size] do
    let m := env.header.modules[i]!.module
    if !scopeName m then continue
    for c in env.header.moduleData[i]!.constants do
      let .thmInfo t := c | continue
      if !allowed env c.name then continue
      let .ok n := (fromJson? (α := Name) (toJson c.name)) | continue
      if c.name != n then continue
      let ds := t.value.getUsedConstants.filter (allowed env)
      let h := direct t.value
      let row := Json.arr #[toJson m, toJson n, summary c.type,
        toJson (if allowed env h then h.toString else ""), toJson ds]
      let line := row.compress
      if line.utf8ByteSize > 12000 then continue
      f.putStrLn line
      total := total+1
  f.flush
  logInfo m!"total {total}"
