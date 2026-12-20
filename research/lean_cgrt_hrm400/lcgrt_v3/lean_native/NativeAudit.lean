import Native
open Lean Meta Elab Command
namespace Race.Native

/-- Compare the entire type up to definitional equality, including all hypotheses.
    Read only the declaration dependency graph, never offer original proofs as facts. -/
private partial def mentions (env : Environment) (target : Name) (name : Name) :
    StateM NameSet Bool := do
  if target == name then return true
  if (← get).contains name then return false
  modify (·.insert name)
  let some ci := env.find? name | return false
  let deps := ci.type.getUsedConstants ++
    ((ci.value? (allowOpaque := true)).map (·.getUsedConstants)).getD #[]
  for dep in deps do
    if ← mentions env target dep then return true
  return false

elab "#mesh_check " a:ident " against " b:ident : command => liftTermElabM do
  let x ← getConstInfo (← realizeGlobalConstNoOverloadWithInfo a)
  let y ← getConstInfo (← realizeGlobalConstNoOverloadWithInfo b)
  let ty := if x.isTheorem then x.type else x.value?.getD x.type
  unless x.levelParams.length == y.levelParams.length &&
      (← isDefEq ty (y.instantiateTypeLevelParams (x.levelParams.map Level.param))) do
    throwError "type mismatch {ty} vs {y.type}"
  let deps := (mentions (← getEnv) y.name x.name).run {}
  logInfo m!"MATCH {x.name} {y.name} reused={deps.1}"

end Race.Native
