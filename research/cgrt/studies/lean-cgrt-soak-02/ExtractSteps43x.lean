/-
  ExtractSteps43x.lean — Pure-Lean-4 InfoTree tactic-state extractor for
  Lean 4.28–4.36 (zero Mathlib deps). Uses `input.replace "\r\n" "\n"` and
  `collectAxioms` via `Core.CoreM` (or `collectAxioms` helper).
-/
import Lean
open Lean Elab Meta

def skipKinds : List SyntaxNodeKind :=
  [``Lean.Parser.Tactic.tacticSeq, ``Lean.Parser.Tactic.tacticSeq1Indented,
   ``Lean.Parser.Tactic.tacticSeqBracketed, ``Lean.Parser.Term.byTactic, nullKind,
   Name.mkSimple "by", `Lean.cdotTk]

def truncate (s : String) (n : Nat) : String :=
  if s.length > n then (s.take n).toString ++ "…" else s

def trimStr (s : String) : String :=
  let a := s.dropWhile (·.isWhitespace)
  (a.dropEndWhile (·.isWhitespace)).toString

def ppGoals (ctx : ContextInfo) (mctx : MetavarContext) (gs : List MVarId) (maxPP : Nat) : IO (Array Json) :=
  ({ ctx with mctx }).runMetaM {} do
    gs.toArray.mapM fun g => do
      let s ← ppGoal g
      return Json.str (truncate (toString s) maxPP)

def isAtomRow (k : String) (tac : String) : Bool :=
  k.startsWith "«" && k.endsWith "»" && ((k.drop 1).dropEnd 1).toString == trimStr tac

partial def visit (input : String) (h : IO.FS.Handle) (st : IO.Ref (Nat × Std.HashMap Name Nat))
    (ctx? : Option ContextInfo) : InfoTree → IO Unit
  | .context pci t => visit input h st (pci.mergeIntoOuter? ctx?) t
  | .hole _ => pure ()
  | .node i cs => do
    if let (some ctx, .ofTacticInfo ti) := (ctx?, i) then
      let stx := ti.stx
      let kindStr := stx.getKind.toString
      if !skipKinds.contains stx.getKind then
        if let (some p, some e) := (stx.getPos? (canonicalOnly := true), stx.getTailPos? (canonicalOnly := true)) then
          let tac := truncate (String.Pos.Raw.extract input p e) 1500
          if !isAtomRow kindStr tac && !(trimStr tac).isEmpty then
            let (n, decls) ← st.get
            let decl := ctx.parentDecl?.getD .anonymous
            st.set (n + 1, decls.insert decl (decls.getD decl 0 + 1))
            let pos := ctx.fileMap.toPosition p
            let before ← ppGoals ctx ti.mctxBefore ti.goalsBefore 1600
            let after ← ppGoals ctx ti.mctxAfter ti.goalsAfter 1600
            let row := Json.mkObj [
              ("decl", Json.str decl.toString),
              ("line", toJson pos.line),
              ("col", toJson pos.column),
              ("tactic", Json.str tac),
              ("kind", Json.str kindStr),
              ("goals_before", Json.arr before),
              ("goals_after", Json.arr after),
              ("terminal", Json.bool (after.size < before.size))
            ]
            h.putStrLn row.compress
    for c in cs do
      visit input h st ctx? c

def axiomsOf (env : Environment) (d : Name) : IO (Array String) := do
  if !env.contains d then return #[]
  let ctx : Core.Context := { fileName := "<extract>", fileMap := default }
  let st : Core.State := { env := env }
  try
    let (ax, _) ← Core.CoreM.toIO (Lean.collectAxioms d) ctx st
    return ax.map toString
  catch _ =>
    return #["__axiom_collect_error__"]

unsafe def enableInitsUnsafe : IO Unit := enableInitializersExecution
@[implemented_by enableInitsUnsafe] opaque enableInits : IO Unit

def main (args : List String) : IO Unit := do
  match args with
  | [inPath, outPath] =>
    let raw ← IO.FS.readFile inPath
    let input := raw.replace "\r\n" "\n"
    let inputCtx := Parser.mkInputContext input inPath
    let (header, parserState, messages) ← Parser.parseHeader inputCtx
    initSearchPath (← findSysroot)
    enableInits
    let (env, messages) ← processHeader header {} messages inputCtx (trustLevel := 1024)
    let cmdState := { Command.mkState env messages {} with infoState := { enabled := true } }
    let s ← IO.processCommands inputCtx parserState cmdState
    let h ← IO.FS.Handle.mk outPath .write
    let st ← IO.mkRef ((0 : Nat), ({} : Std.HashMap Name Nat))
    for t in s.commandState.infoState.trees do
      visit input h st none t
    h.flush
    let (steps, decls) ← st.get
    let finalEnv := s.commandState.env
    let mut errs := #[]
    for m in s.commandState.messages.toList do
      if m.severity == .error then
        errs := errs.push (Json.mkObj [("line", toJson m.pos.line), ("msg", Json.str (truncate (← m.data.toString) 200))])
    let mut declJ := #[]
    for (d, cnt) in decls.toList do
      if d == .anonymous then continue
      let inEnv := finalEnv.contains d
      let ax ← if inEnv then axiomsOf finalEnv d else pure #[]
      declJ := declJ.push (Json.mkObj [("decl", Json.str d.toString), ("steps", toJson cnt), ("in_env", toJson inEnv), ("axioms", toJson ax)])
    let summary := Json.mkObj [
      ("ok", toJson (errs.isEmpty)),
      ("file", Json.str inPath),
      ("steps", toJson steps),
      ("decls", Json.arr declJ),
      ("errors", Json.arr errs)
    ]
    IO.println summary.compress
  | _ =>
    throw (IO.userError "usage: extract <input.lean> <output.jsonl>")
