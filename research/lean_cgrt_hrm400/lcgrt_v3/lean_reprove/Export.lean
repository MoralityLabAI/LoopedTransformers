import BaseLibrary
import Wire
import Mathlib.Topology.Compactness.Compact
import Mathlib.Topology.Separation.Basic
import Mathlib.Topology.Connected.Basic
import Mathlib.Topology.Algebra.Group.Basic
import Mathlib.Topology.MetricSpace.Pseudo.Defs
import Mathlib.Data.Set.Sups
import Mathlib.Data.Finset.Sups
import Mathlib.Order.Filter.Pointwise
import Mathlib.Order.SuccPred.Basic
import Mathlib.Order.Hom.Basic
import Mathlib.Topology.Order.OrderClosed
import Mathlib.Topology.Semicontinuity.Defs
import Mathlib.Topology.Maps.Proper.Basic
import Mathlib.Topology.Maps.OpenQuotient
import Mathlib.Order.Filter.SmallSets
import Mathlib.Data.Set.Finite.Powerset
import Mathlib.Algebra.Group.Subgroup.Lattice
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Set.Pairwise.Basic
import Mathlib.Topology.PartialHomeomorph.Defs
import Mathlib.Topology.NoetherianSpace
import Mathlib.Topology.Algebra.Monoid
import Mathlib.Topology.Compactness.Lindelof

/-! Only this file imports the target modules. It exports types, never proofs. -/
open Lean Elab Command Reprove
set_option maxHeartbeats 200000000
set_option maxRecDepth 8192

private partial def reach (env : Environment) (m : Name) (s : Std.HashSet Name) :
    Std.HashSet Name := Id.run do
  if s.contains m then return s
  let some i := env.getModuleIdx? m | return s
  let mut out := s.insert m
  for d in env.header.moduleData[i.toNat]!.imports do
    out := reach env d.module out
  return out

private def visible (env : Environment) (names : Std.HashSet Name) (n : Name) : Bool := Id.run do
  let some i := env.getModuleIdxFor? n | return false
  return names.contains env.header.modules[i.toNat]!.module

run_cmd do
  let env ← getEnv
  let root := System.FilePath.mk (← IO.getEnv "REPROVE_DIR").get!
  let f ← IO.FS.Handle.mk (root / "types.jsonl") .write
  let scopes ← IO.FS.Handle.mk (root / "scopes.jsonl") .write
  let base := reach env `BaseLibrary {}
  let mut count : Nat := 0
  for i in [:env.header.modules.size] do
    let m := env.header.modules[i]!.module
    if base.contains m || !([`Mathlib.Topology,`Mathlib.Order,`Mathlib.Data.Set,
      `Mathlib.Data.Finset,`Mathlib.Algebra.Group].any (·.isPrefixOf m)) then continue
    let valid := reach env m {}
    let mut taken : Nat := 0
    let cs := env.header.moduleData[i]!.constants
    for c in cs do
      if !publicTheorem c || taken ≥ 220 then continue
      if !(c.type.getUsedConstants.all (visible env base)) then continue
      let some a := Ty.read c.type | continue
      let p : Problem := ⟨m,c.name,c.levelParams,a⟩
      let text := (toJson p).compress
      if text.utf8ByteSize > 10000 then continue
      let j := (Json.parse text).bind (fromJson? (α := Problem))
      if let .error e := j then
        if i < 3100 && taken == 0 then logInfo m!"Failed {m} {e.take 120}"
        continue
      let .ok r := j | continue
      if r.target != c.name || r.origin != m || r.params != c.levelParams ||
          r.statement.build != a.build then continue
      if !(← liftTermElabM (Meta.isDefEq r.statement.build c.type)) then
        throwError "statement reconstruction failed"
      f.putStrLn text
      taken := taken + 1
    if taken > 0 then
      let allowed := base.toArray.filter (fun n => valid.contains n && (`Mathlib).isPrefixOf n)
      writeLine scopes (toJson (m, allowed.qsort Name.lt))
      count := count + taken
      logInfo m!"{m} {taken}"
  f.flush
  scopes.flush
  logInfo m!"total {count}"
