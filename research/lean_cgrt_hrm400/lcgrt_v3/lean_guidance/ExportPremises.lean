import Mathlib

open Lean Meta Elab Command

/-- Offline index for the geometry development project. Only names and type
    dependencies are exported. Proof terms and theorem statements stay in Lean. -/
private def permittedModule (s : String) : Bool :=
  ["Mathlib.RingTheory.", "Mathlib.LinearAlgebra.", "Mathlib.Topology.",
   "Mathlib.FieldTheory.", "Mathlib.Order.", "Mathlib.Analysis.Normed.",
   "Mathlib.GroupTheory.Subgroup.", "Mathlib.Data.Finset.", "Mathlib.Data.Set.",
   "Mathlib.CategoryTheory.Limits.", "Mathlib.Geometry."].any (s.startsWith ·)

run_cmd do
  let some dest ← IO.getEnv "LEAN_PREMISE_INDEX" | throwError "Set LEAN_PREMISE_INDEX"
  let out ← IO.FS.Handle.mk dest .write
  let env ← getEnv
  let mut count : Nat := 0
  for (name, info) in env.constants do
    if name.isInternal || !info.isTheorem then continue
    let some i := env.getModuleIdxFor? name | continue
    let mod := toString env.header.moduleNames[i.toNat]!
    if !permittedModule mod then continue
    let label := toString name
    if label.contains "«" || label.contains "_private" then continue
    let symbols := info.type.getUsedConstants.toList.filterMap (fun n =>
      if n.isInternal then none else some (toString n))
    out.putStrLn (Json.compress (toJson (label, mod, symbols)))
    count := count + 1
  out.flush
  logInfo m!"Wrote {count} library theorems"
