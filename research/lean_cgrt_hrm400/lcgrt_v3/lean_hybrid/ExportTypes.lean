import Mathlib

open Lean Meta Elab Command

private def allowedFamily (s : String) : Bool :=
  ["Mathlib.RingTheory.", "Mathlib.LinearAlgebra.", "Mathlib.Topology.",
   "Mathlib.FieldTheory.", "Mathlib.Order.", "Mathlib.Analysis.Normed.",
   "Mathlib.GroupTheory.Subgroup.", "Mathlib.Data.Finset.", "Mathlib.Data.Set.",
   "Mathlib.CategoryTheory.Limits.", "Mathlib.Geometry."].any (s.startsWith ·)

/- Export printable statement types for a restricted set of development families.
    This never requests a theorem value or proof dependency. -/
set_option maxHeartbeats 0 in
run_cmd do
  let some dest ← IO.getEnv "LEAN_TYPE_INDEX" | throwError "Set LEAN_TYPE_INDEX"
  let out ← IO.FS.Handle.mk dest .writeNew
  let env ← getEnv
  let mut count : Nat := 0
  let mut failures : Nat := 0
  for (name, info) in env.constants do
    if name.isInternal || !info.isTheorem then continue
    let some i := env.getModuleIdxFor? name | continue
    let mod := toString env.header.moduleNames[i.toNat]!
    if !allowedFamily mod then continue
    let name := toString name
    if name.contains "«" || name.contains "_private" then continue
    try
      let ty ← liftTermElabM do
        return (← ppExpr info.type).pretty 240
      out.putStrLn (Json.compress (toJson (name, mod, ty)))
      count := count + 1
      if count % 500 == 0 then out.flush
    catch _ =>
      failures := failures + 1
  out.flush
  logInfo m!"Wrote {count} theorem types, skipped {failures} print errors"
