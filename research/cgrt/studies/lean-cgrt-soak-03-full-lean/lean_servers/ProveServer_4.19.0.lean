/-
  ProveServer.lean — Persistent interactive multi-step Lean 4.19.0 proof server.
  Zero Mathlib dependencies. Reuses exact pre-theorem environment & scopes so no
  target theorem (or later theorem) can ever prove itself.

  Protocol (JSON lines over stdin/stdout):
    {"cmd":"list"}
    {"cmd":"start","thm":"<full_name>"}
    {"cmd":"step","sid":<nat>,"tactic":"<tac>","hb":50000}
    {"cmd":"quit"}
-/
import Lean
open Lean Elab Meta

structure Target where
  name : Name
  type : Expr
  levelParams : List Name
  env : Environment
  currNamespace : Name
  openDecls : List OpenDecl

structure Snap where
  env : Environment
  mctx : MetavarContext
  goals : List MVarId
  root : MVarId
  type : Expr
  levelParams : List Name
  currNamespace : Name
  openDecls : List OpenDecl

def truncStr (s : String) (n : Nat) : String :=
  if s.length > n then s.take n ++ "…" else s

def withBudget (limit : Nat) (x : MetaM α) : MetaM α := do
  let hb ← IO.getNumHeartbeats
  withTheReader Core.Context (fun c => { c with initHeartbeats := hb, maxHeartbeats := limit * 1000 }) x

def hasSubstr (s sub : String) : Bool := (s.splitOn sub).length > 1

def ppGoalList (env : Environment) (ns : Name) (od : List OpenDecl) (mctx : MetavarContext)
    (gs : List MVarId) (maxPP : Nat) : IO (Array Json) := do
  let cctx : Core.Context := { fileName := "<prove>", fileMap := default, currNamespace := ns, openDecls := od }
  let cst : Core.State := { env := env }
  let act : MetaM (Array Json) := withBudget 200000 do
    gs.toArray.mapM fun g => do
      return Json.str (truncStr (toString (← ppGoal g)) maxPP)
  try
    let (res, _) ← Core.CoreM.toIO (Meta.MetaM.run' act {} { mctx := mctx }) cctx cst
    return res
  catch _ =>
    return #[]

def certifyRoot (env : Environment) (ns : Name) (od : List OpenDecl) (mctx : MetavarContext)
    (name : Name) (levelParams : List Name) (ty : Expr) (root : MVarId) : IO Json := do
  let cctx : Core.Context := { fileName := "<cert>", fileMap := default, currNamespace := ns, openDecls := od }
  let cst : Core.State := { env := env }
  let act : MetaM Json := do
    let pf ← instantiateMVars (mkMVar root)
    if pf.hasSorry then
      return Json.mkObj [("kernel", Json.bool false), ("why", Json.str "sorry")]
    if pf.hasExprMVar then
      return Json.mkObj [("kernel", Json.bool false), ("why", Json.str "expr_mvar")]
    let ty' ← instantiateMVars ty
    if ty'.hasExprMVar then
      return Json.mkObj [("kernel", Json.bool false), ("why", Json.str "type_mvar")]
    let tmp := Name.mkSimple "_soak03_cert"
    try
      addDecl (.thmDecl { name := tmp, levelParams := levelParams, type := ty', value := pf })
    catch e =>
      return Json.mkObj [("kernel", Json.bool false), ("why", Json.str (truncStr (← e.toMessageData.toString) 200))]
    let ax ← collectAxioms tmp
    return Json.mkObj [("kernel", Json.bool true), ("axioms", toJson (ax.map toString))]
  try
    let (j, _) ← Core.CoreM.toIO (Meta.MetaM.run' act {} { mctx := mctx }) cctx cst
    return j
  catch e =>
    return Json.mkObj [("kernel", Json.bool false), ("why", Json.str (truncStr e.toString 200))]

unsafe def enableInitsUnsafe : IO Unit := enableInitializersExecution
@[implemented_by enableInitsUnsafe] opaque enableInits : IO Unit

partial def loadTargets (inputCtx : Parser.InputContext) (ps : Parser.ModuleParserState)
    (cs : Command.State) (acc : Array Target) : IO (Array Target × Bool) := do
  let prevEnv := cs.env
  let prevSc : Command.Scope := cs.scopes.headD { header := "" }
  let messages := cs.messages
  let (stx, ps', messages) := Parser.parseCommand inputCtx { env := prevEnv, options := prevSc.opts, currNamespace := prevSc.currNamespace, openDecls := prevSc.openDecls } ps messages
  if Parser.isTerminalCommand stx then
    let hasErr := cs.messages.toList.any (·.severity == .error)
    return (acc, !hasErr)
  let cs1 := { cs with messages := messages }
  let cctx : Command.Context := { fileName := inputCtx.fileName, fileMap := inputCtx.fileMap, snap? := none, cancelTk? := none }
  let r ← (((Command.elabCommandTopLevel stx).run cctx).run cs1).toIO'
  let cs2 := match r with | .ok (_, c') => c' | .error _ => cs1
  let mut acc' := acc
  for (n, ci) in cs2.env.constants.map₂.toList do
    if !prevEnv.contains n then
      match ci with
      | .thmInfo ti =>
        if !n.isInternal && !hasSubstr n.toString "._" then
          acc' := acc'.push {
            name := n, type := ti.type, levelParams := ti.levelParams,
            env := prevEnv, currNamespace := prevSc.currNamespace, openDecls := prevSc.openDecls
          }
      | _ => pure ()
  loadTargets inputCtx ps' cs2 acc'

partial def serve (targets : Std.HashMap String Target) (order : Array String)
    (snaps : IO.Ref (Std.HashMap Nat Snap)) (nextId : IO.Ref Nat) : IO Unit := do
  let stdin ← IO.getStdin
  let line ← stdin.getLine
  if line.isEmpty then return
  let j? := Json.parse line
  match j? with
  | .error e =>
    IO.println (Json.mkObj [("ok", Json.bool false), ("error", Json.str s!"json: {e}")]).compress
    (← IO.getStdout).flush
  | .ok j =>
    let cmd := (j.getObjValAs? String "cmd").toOption.getD ""
    if cmd == "quit" then
      return
    else if cmd == "list" then
      IO.println (Json.mkObj [("ok", Json.bool true), ("theorems", toJson order)]).compress
    else if cmd == "start" then
      let name := (j.getObjValAs? String "thm").toOption.getD ""
      match targets[name]? with
      | none =>
        IO.println (Json.mkObj [("ok", Json.bool false), ("error", Json.str s!"unknown theorem: {name}")]).compress
      | some tgt =>
        let cctx : Core.Context := { fileName := "<prove>", fileMap := default, currNamespace := tgt.currNamespace, openDecls := tgt.openDecls }
        let cst : Core.State := { env := tgt.env }
        let act : MetaM (MVarId × MetavarContext) := do
          let mv ← mkFreshExprMVar tgt.type
          return (mv.mvarId!, ← getMCtx)
        try
          let ((mv, mctx), _) ← Core.CoreM.toIO (Meta.MetaM.run' act {} {}) cctx cst
          let sid ← nextId.modifyGet fun k => (k, k + 1)
          let snap : Snap := {
            env := tgt.env, mctx := mctx, goals := [mv], root := mv, type := tgt.type,
            levelParams := tgt.levelParams, currNamespace := tgt.currNamespace, openDecls := tgt.openDecls
          }
          snaps.modify (·.insert sid snap)
          let gs ← ppGoalList tgt.env tgt.currNamespace tgt.openDecls mctx [mv] 1600
          IO.println (Json.mkObj [("ok", Json.bool true), ("sid", toJson sid), ("goals", Json.arr gs)]).compress
        catch e =>
          IO.println (Json.mkObj [("ok", Json.bool false), ("error", Json.str (truncStr e.toString 240))]).compress
    else if cmd == "step" then
      let sid := (j.getObjValAs? Nat "sid").toOption.getD 0
      let tac := (j.getObjValAs? String "tactic").toOption.getD ""
      let hb := (j.getObjValAs? Nat "hb").toOption.getD 50000
      match (← snaps.get)[sid]? with
      | none =>
        IO.println (Json.mkObj [("ok", Json.bool false), ("error", Json.str s!"unknown sid: {sid}")]).compress
      | some sn =>
        match sn.goals with
        | [] =>
          IO.println (Json.mkObj [("ok", Json.bool false), ("error", Json.str "no_goals")]).compress
        | g :: rest =>
          match Parser.runParserCategory sn.env `tactic tac with
          | .error e =>
            IO.println (Json.mkObj [("ok", Json.bool false), ("error", Json.str s!"parse: {truncStr e 200}")]).compress
          | .ok stx =>
            let cctx : Core.Context := { fileName := "<prove>", fileMap := default, currNamespace := sn.currNamespace, openDecls := sn.openDecls }
            let cst : Core.State := { env := sn.env }
            let act : MetaM (Except String (List MVarId × MetavarContext)) := do
              modifyThe Core.State fun st => { st with messages := {} }
              tryCatchRuntimeEx
                (do
                  let gs ← g.withContext <| withBudget hb <|
                    (Term.withLevelNames sn.levelParams <| Term.withoutErrToSorry (Tactic.run g (Tactic.evalTactic stx))).run'
                  let msgs := (← getThe Core.State).messages
                  if msgs.hasErrors then
                    let es ← msgs.toList.filterMapM fun m =>
                      if m.severity == .error then return some (← m.data.toString) else return none
                    return .error (truncStr (String.intercalate "; " es) 240)
                  let newGs := gs ++ rest
                  return .ok (newGs, ← getMCtx))
                (fun e => do return .error (truncStr (← e.toMessageData.toString) 240))
            try
              let (res, cst') ← Core.CoreM.toIO (Meta.MetaM.run' act {} { mctx := sn.mctx }) cctx cst
              match res with
              | .error msg =>
                IO.println (Json.mkObj [("ok", Json.bool false), ("error", Json.str msg)]).compress
              | .ok (newGs, mctx') =>
                let sid' ← nextId.modifyGet fun k => (k, k + 1)
                snaps.modify (·.insert sid' { sn with env := cst'.env, mctx := mctx', goals := newGs })
                let gpp ← ppGoalList cst'.env sn.currNamespace sn.openDecls mctx' newGs 1600
                if newGs.isEmpty then
                  let cert ← certifyRoot cst'.env sn.currNamespace sn.openDecls mctx' (Name.mkSimple "_soak03") sn.levelParams sn.type sn.root
                  IO.println (Json.mkObj [("ok", Json.bool true), ("sid", toJson sid'), ("goals", Json.arr gpp), ("closed", Json.bool true), ("cert", cert)]).compress
                else
                  IO.println (Json.mkObj [("ok", Json.bool true), ("sid", toJson sid'), ("goals", Json.arr gpp), ("closed", Json.bool false)]).compress
            catch e =>
              IO.println (Json.mkObj [("ok", Json.bool false), ("error", Json.str (truncStr e.toString 240))]).compress
    else
      IO.println (Json.mkObj [("ok", Json.bool false), ("error", Json.str s!"unknown cmd: {cmd}")]).compress
    (← IO.getStdout).flush
  serve targets order snaps nextId

def main (args : List String) : IO Unit := do
  match args with
  | [inPath] =>
    let raw ← IO.FS.readFile inPath
    let input := raw.replace "\r\n" "\n"
    let inputCtx := Parser.mkInputContext input inPath
    let (header, ps, messages) ← Parser.parseHeader inputCtx
    initSearchPath (← findSysroot)
    enableInits
    let (env, messages) ← processHeader header {} messages inputCtx (trustLevel := 1024)
    let cs := Command.mkState env messages {}
    let (arr, ok) ← loadTargets inputCtx ps cs #[]
    let mut map : Std.HashMap String Target := {}
    let mut order : Array String := #[]
    for t in arr do
      let k := t.name.toString
      if !map.contains k then
        map := map.insert k t
        order := order.push k
    let snaps ← IO.mkRef ({} : Std.HashMap Nat Snap)
    let nextId ← IO.mkRef 1
    IO.println (Json.mkObj [("ready", Json.bool true), ("ok", toJson ok), ("n_theorems", toJson order.size)]).compress
    (← IO.getStdout).flush
    serve map order snaps nextId
  | _ =>
    throw (IO.userError "usage: prove <input.lean>")
