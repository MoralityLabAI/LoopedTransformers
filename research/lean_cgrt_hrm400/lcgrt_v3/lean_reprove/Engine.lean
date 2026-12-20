import View
open Lean Meta
namespace Reprove

structure Action where
  method : String
  lemmaName : Name
  deriving ToJson, FromJson, Inhabited

/-- Only already imported public results are eligible as explicit search actions. -/
def applyOne (g : MVarId) (a : Action) : MetaM (List MVarId) := g.withContext do
  let n := a.lemmaName
  if !allowed (← getEnv) n then throwError "unknown lemma"
  match a.method with
  | "apply" => g.applyConst n
  | "simp" | "back" =>
    let thms ← ({} : SimpTheorems).addConst n (inv := a.method == "back")
    let cfg ← Simp.mkContext {maxSteps := 400, decide := false, failIfUnchanged := true}
      #[thms] (← getSimpCongrTheorems)
    let (next,_) ← simpGoal g cfg
    return next.toList.map Prod.snd
  | _ => throwError "unknown method"

private def tryClose (g : MVarId) : MetaM Bool := do
  if ← g.isAssigned then return true
  let saved ← saveState
  try
    g.assumption
    return true
  catch _ => saved.restore
  try
    g.refl
    return true
  catch _ => saved.restore
  return false

def finish (goals : List MVarId) : MetaM (List MVarId) := do
  let mut out := #[]
  for g in goals do
    if ← tryClose g then continue
    let (_,g) ← g.intros
    if ← tryClose g then continue
    out := out.push g
  return out.toList

/-- Replay from the exact closed target type. Neither this environment nor any
    candidate action has access to the original proof or declaration. -/
def build (p : Problem) (actions : Array Action) (declName : Name)
    (dispatch : MVarId → Action → MetaM (List MVarId) := applyOne) : MetaM Json := do
  let env ← getEnv
  if env.contains p.target || (env.getModuleIdx? p.origin).isSome then
    throwError "target must be absent"
  let t := p.statement.build
  let root ← mkFreshExprSyntheticOpaqueMVar t
  let mut gs ← finish [root.mvarId!]
  for a in actions do
    let g::tail := gs | throwError "trailing action"
    let next ← dispatch g a
    gs ← finish (next ++ tail)
    if gs.length > 6 then throwError "too many subgoals"
    for x in gs do
      let u ← instantiateMVars (← x.getType)
      if u.hasExprMVar || !(← x.withContext (isProp u)) then throwError "unresolved argument"
  if !gs.isEmpty then
    return Json.mkObj [("status",toJson "open"),("goals",toJson (← gs.mapM inspectGoal))]
  let v ← instantiateMVars root
  if v.hasMVar || v.hasFVar || v.hasSorry then throwError "incomplete proof"
  check v
  addDecl <| .thmDecl {name := declName, type := t, levelParams := p.params, value := v}
  let ax ← Lean.collectAxioms declName
  if !ax.all (fun n => [`propext,`Classical.choice,`Quot.sound].contains n) then
    throwError "unexpected axioms"
  let ds := v.getUsedConstants.filter (allowed env)
  return Json.mkObj [("status",toJson "solved"),("axioms",toJson (ax.qsort Name.lt)),
    ("used",toJson (ds.qsort Name.lt))]

end Reprove
