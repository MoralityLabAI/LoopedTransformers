import Lean.Environment
import Lean.Util.Path
import Lean.Data.Json
import Lean.Util.FoldConsts

/- Fill theorem-head holes in imported Mathlib proof terms, with the original
   universes and arguments. Only signature summaries and judgments leave Lean. -/
open Lean

def publicThm (c : ConstantInfo) : Bool :=
  c.isTheorem && !c.name.isInternal && !isPrivateName c.name

def family (n : Name) : String :=
  let parts := n.toString.splitOn "."
  if parts[1]? == some "Data" then parts[2]?.getD "" else parts[1]?.getD ""

def moduleOf (env : Environment) (n : Name) : Name := Id.run do
  let some i := env.getModuleIdxFor? n | return .anonymous
  return env.header.moduleNames[i.toNat]!

def theorems (env : Environment) (mod : Name) : Array ConstantInfo := Id.run do
  let some i := env.getModuleIdx? mod | return #[]
  return env.header.moduleData[i.toNat]!.constants.filter publicThm

/-- Shallow symbols, deliberately insensitive to universes and local names. -/
def symbol (e : Expr) : String :=
  match e.getAppFn with
  | .const n _ => n.toString
  | .fvar _ => "$local"
  | .forallE .. => "$forall"
  | .lam .. => "$lambda"
  | .sort .. => "$sort"
  | .letE .. => "$let"
  | .lit .. => "$lit"
  | .proj n i _ => s!"{n}.{i}"
  | _ => "$other"

def signature (e : Expr) : Array String :=
  #[symbol e] ++ e.getAppArgs.map symbol

def obligations (c : ConstantInfo) (args : Array Expr) : Array (Array String) := Id.run do
  let mut ty := c.type
  let mut slots := #[]
  for arg in args do
    ty := ty.consumeMData
    if !ty.isForall then return #[]
    slots := slots.push (signature ty.bindingDomain!)
    ty := ty.bindingBody!.instantiate1 arg
  return #[signature ty] ++ slots

structure Hole where
  app : Expr
  ctx : LocalContext
  scope : Name
  bucket : Array ConstantInfo
  position : Nat

structure Search where
  env : Environment
  source : Name
  scopes : Std.HashSet Name
  used : Std.HashSet Name
  -- Replay a frozen proof location without looking up the old module or bucket.
  atPosition : Option Nat := none
  fresh : Bool := false

def consider (s : Search) (ctx : LocalContext) (e : Expr) (position : Nat) : Option Hole := do
  let .const n us := e.getAppFn | none
  if let some wanted := s.atPosition then
    guard (position == wanted)
    return ⟨e, ctx, .anonymous, #[], position⟩
  let ar := e.getAppNumArgs
  guard (ar > 0 && ar ≤ 8 && !s.used.contains n)
  let scope := moduleOf s.env n
  if s.fresh then
    guard (scope != s.source && scope.toString.startsWith "Mathlib.")
    let some c := s.env.find? n | none
    guard (publicThm c && c.type.getForallArity == ar)
    guard (!e.getAppArgs.any fun a => a.getUsedConstants.contains n)
    return ⟨e, ctx, scope, #[], position⟩
  guard (s.scopes.contains scope && scope != s.source && family scope == family s.source)
  let some c := s.env.find? n | none
  guard (publicThm c && c.type.getForallArity == ar)
  let bucket := (theorems s.env scope).filter fun other =>
    other.levelParams.length == us.length && other.type.getForallArity == ar
  guard (bucket.size ≥ 2 && bucket.size ≤ 32 && bucket.any (·.name == n))
  guard (!e.getAppArgs.any fun a => a.getUsedConstants.contains n)
  return ⟨e, ctx, scope, bucket, position⟩

/-- Walk actual lambda and let binders. Skip binder types and partial heads.
    Bound work on unusually large generated proof terms. -/
partial def visit (s : Search) (ctx : LocalContext) (e : Expr)
    (pos : Nat) : Nat × Option Hole := Id.run do
  if pos ≥ 384 then return (pos, none)
  let next := pos + 1
  let fid : FVarId := ⟨.num `holeLocal ctx.numIndices⟩
  match e with
  | .lam n ty b bi =>
    return visit s (ctx.mkLocalDecl fid n ty bi) (b.instantiate1 (.fvar fid)) next
  | .letE n ty v b nd =>
    let (i, hit) := visit s ctx v next
    if hit.isSome then return (i, hit)
    return visit s (ctx.mkLetDecl fid n ty v nd) (b.instantiate1 (.fvar fid)) i
  | .app .. =>
    if let some h := consider s ctx e pos then return (next, some h)
    let mut i := next
    for a in e.getAppArgs do
      let (j, hit) := visit s ctx a i
      if hit.isSome then return (j, hit)
      i := j
    return (i, none)
  | .proj _ _ b | .mdata _ b => return visit s ctx b next
  | _ => return (next, none)

def checkedType (env : Environment) (ctx : LocalContext) (e : Expr) : IO Expr :=
  match Kernel.check env ctx e with
  | .ok ty => pure ty
  | .error _ => throw (IO.userError "original application or argument did not type-check")

def verifies (env : Environment) (h : Hole) (target : Expr) (e : Expr) : IO Bool := do
  match Kernel.check env h.ctx e with
  | .error (.appTypeMismatch ..) | .error (.funExpected ..) => return false
  | .error _ => throw (IO.userError "unexpected kernel failure in candidate")
  | .ok ty =>
    match Kernel.isDefEq env h.ctx ty target with
    | .ok ok => return ok
    | .error _ => throw (IO.userError "kernel failed during definitional equality")

def fits (packet : String) : Bool := decide (packet.utf8ByteSize + 512 ≤ 4096)

theorem bounded (packet : String) (ok : fits packet = true) :
    packet.utf8ByteSize + 512 ≤ 4096 := of_decide_eq_true ok

structure Plan where
  caller : String
  orders : Array (Array String)
  deriving FromJson

/-- Re-run the kernel on actual applications in proposed order. A plan is only
    allowed to permute an entire bucket. Never take a verdict from the plan. -/
def replay (env : Environment) (h : Hole) (target : Expr) (plan : Plan)
    (offset : Nat) (packets : Array Json) : IO Json := do
  let keys := h.bucket.map (·.name.toString)
  let .const _ levels := h.app.getAppFn | throw (IO.userError "missing head")
  let apps := h.bucket.map fun c => mkAppN (.const c.name levels) h.app.getAppArgs
  if plan.orders.size != 4 then throw (IO.userError "expected four rankings")
  let mut results := #[]
  for step in [:4] do
    let arm := (step + offset) % 4
    let names := plan.orders[arm]!
    if names.qsort (· < ·) != keys.qsort (· < ·) then
      throw (IO.userError s!"invalid ranking for {plan.caller}")
    let mut elapsed := 0
    let mut checks := 0
    let mut found := false
    for name in names do
      let some i := keys.idxOf? name | throw (IO.userError "unknown name")
      let start ← IO.monoNanosNow
      let ok ← verifies env h target apps[i]!
      elapsed := elapsed + ((← IO.monoNanosNow) - start)
      checks := checks + 1
      if ok then
        found := true
        results := results.push (Json.mkObj [("arm", toJson arm), ("checks", toJson checks),
          ("check_ns", toJson elapsed), ("packet", packets[i]!)])
        break
    if !found then throw (IO.userError "no valid application")
  return Json.mkObj [("caller", toJson plan.caller), ("results", Json.arr results)]

def record (env : Environment) (caller : Name) (h : Hole)
    (plan : Option Plan) (offset : Nat) (replaying : Bool) : IO (Option Json) := do
  let .const original levels := h.app.getAppFn | throw (IO.userError "missing head")
  let args := h.app.getAppArgs
  let target ← checkedType env h.ctx h.app
  let mut facts := #[signature target]
  for a in args do
    facts := facts.push (signature (← checkedType env h.ctx a))
  let query := Json.mkObj [("caller", toJson caller.toString),
    ("module", toJson (moduleOf env caller).toString), ("scope", toJson h.scope.toString),
    ("position", toJson h.position), ("universes", toJson levels.length),
    ("facts", toJson facts)]
  let mut candidates := #[]
  let mut packets := #[]
  for c in h.bucket do
    let required := obligations c args
    if required.size != facts.size then throw (IO.userError "invalid telescope")
    let packet := Json.mkObj [("query", query), ("name", toJson c.name.toString),
                              ("requires", toJson required)]
    let rendered := packet.compress
    if !fits rendered then return none
    if replaying then
      packets := packets.push packet
      continue
    let app := mkAppN (.const c.name levels) args
    let start ← IO.monoNanosNow
    let ok ← verifies env h target app
    let elapsed := (← IO.monoNanosNow) - start
    if c.name == original && !ok then throw (IO.userError "witness replay failed")
    candidates := candidates.push (Json.mkObj [("name", toJson c.name.toString),
      ("requires", toJson required), ("bytes", toJson rendered.utf8ByteSize),
      ("valid", toJson ok), ("check_ns", toJson elapsed)])
  if let some p := plan then return some (← replay env h target p offset packets)
  if replaying then return some Json.null
  return some (Json.mkObj [("query", query), ("witness", toJson original.toString),
                          ("candidates", Json.arr candidates)])

/- Cross-module replay. Candidate order is frozen by the global ranker.
   Module names load already chosen declarations, never generate a shortlist. -/
structure GlobalPlan where
  caller : String
  source : String
  position : Nat
  orders : Array (Array String)
  deriving FromJson

/-- No theorem may justify itself, even through an intermediate declaration.
    Imported modules are topologically ordered, so earlier ones cannot use caller. -/
def circular (env : Environment) (caller candidate : Name) : Bool := Id.run do
  let some src := env.getModuleIdxFor? caller | return true
  let mut stack := [candidate]
  let mut visited : Std.HashSet Name := ∅
  while !stack.isEmpty do
    let n := stack.head!
    stack := stack.tail!
    if n == caller then return true
    if visited.contains n then continue
    visited := visited.insert n
    let some idx := env.getModuleIdxFor? n | continue
    if idx.toNat < src.toNat then continue
    let some c := env.find? n | continue
    for dep in c.type.getUsedConstants do stack := dep :: stack
    if let some v := c.value? (allowOpaque := true) then
      for dep in v.getUsedConstants do stack := dep :: stack
  return false

def checkGlobal (env : Environment) (cards : Std.HashMap String Name) (p : GlobalPlan)
    (offset : Nat) : IO Json := do
  let some caller := cards[p.caller]? | throw (IO.userError s!"missing caller {p.caller}")
  let some (.thmInfo t) := env.find? caller | throw (IO.userError "invalid caller")
  if (moduleOf env caller).toString != p.source then throw (IO.userError "wrong caller module")
  let s : Search := ⟨env, p.source.toName, ∅, ∅, some p.position, false⟩
  let (_, some h) := visit s {} t.value 0 | throw (IO.userError "site missing")
  let .const original levels := h.app.getAppFn | throw (IO.userError "invalid head")
  let args := h.app.getAppArgs
  let target ← checkedType env h.ctx h.app
  let mut facts := #[signature target]
  for a in args do facts := facts.push (signature (← checkedType env h.ctx a))
  let query := Json.mkObj [("facts", toJson facts), ("args", toJson (args.map signature)),
                            ("universes", toJson levels.length)]
  let count := p.orders.size
  if count != 3 && count != 4 then throw (IO.userError "expected three or four methods")
  let mut results := #[]
  for j in [:count] do
    let arm := (offset + j) % count
    let names := p.orders[arm]!
    if names.back? != some original.toString || (Std.HashSet.ofArray names).size != names.size then
      throw (IO.userError "invalid verification bound")
    let mut checks := 0
    let mut cyclic := 0
    let mut spent := 0
    let mut solved := false
    for key in names do
      let some name := cards[key]? | throw (IO.userError s!"missing candidate {key}")
      let some c := env.find? name | throw (IO.userError "missing declaration")
      if name == caller || !publicThm c || c.levelParams.length != levels.length ||
          c.type.getForallArity != args.size then throw (IO.userError s!"ineligible {key}")
      let app := mkAppN (.const name levels) args
      let start ← IO.monoNanosNow
      let ok ← verifies env h target app
      spent := spent + ((← IO.monoNanosNow) - start)
      checks := checks + 1
      if !ok then continue
      if circular env caller name then
        cyclic := cyclic + 1
        continue
      let packet := Json.mkObj [("query", query), ("name", toJson key),
        ("module", toJson (moduleOf env name).toString), ("requires", toJson (obligations c args))]
      if !fits packet.compress then continue
      results := results.push (Json.mkObj [("packet", packet), ("checks", toJson checks),
        ("cyclic", toJson cyclic), ("arm", toJson arm), ("check_ns", toJson spent)])
      solved := true
      break
    unless solved do throw (IO.userError s!"no admissible solution for {p.caller}")
  return Json.mkObj [("caller", toJson p.caller), ("results", Json.arr results)]

def globalRun (manifest dest file mathlib : String) (fresh := false) : IO Unit := do
  initSearchPath (← findSysroot)
  let mut mods : Std.HashSet Name := ∅
  let mut plans := #[]
  for line in ← IO.FS.lines manifest do mods := mods.insert line.trimAscii.toString.toName
  for line in ← (if fresh then pure #[] else IO.FS.lines file) do
    let .ok p := Json.parse line >>= (fromJson? (α := GlobalPlan))
      | throw (IO.userError "invalid global plan")
    plans := plans.push p
    mods := mods.insert p.source.toName
  -- Supply explicit artifact paths for cached Mathlib modules. No interpreter IR is needed.
  let base := System.FilePath.mk mathlib
  let mut arts : NameMap ImportArtifacts := {}
  for line in ← IO.FS.lines (base / "Mathlib.lean") do
    if !line.startsWith "public import Mathlib." then continue
    let n := ((line.drop 14).toString.trimAscii).toString
    let f := base / ".lake" / "build" / "lib" / "lean" / ((n.replace "." "/") ++ ".olean")
    arts := arts.insert n.toName (.ofArrays #[#[f, f.addExtension "server", f.addExtension "private"], #[]])
  let order := mods.toArray.qsort (fun a b => a.toString < b.toString)
  let env ← importModules (order.map fun n => { module := n, importAll := true }) {}
    (leakEnv := true) (arts := arts)
  if fresh then
    let output ← IO.FS.Handle.mk dest .write
    for mod in order do
      let search : Search := ⟨env, mod, ∅, ∅, none, true⟩
      for c in theorems env mod do
        let .thmInfo t := c | continue
        let (_, some hole) := visit search {} t.value 0 | continue
        let .const n us := hole.app.getAppFn | throw (IO.userError "missing head")
        let mut facts := #[signature (← checkedType env hole.ctx hole.app)]
        for a in hole.app.getAppArgs do
          facts := facts.push (signature (← checkedType env hole.ctx a))
        let site := Json.mkObj [("caller", toJson t.name.toString), ("position", toJson hole.position),
          ("source", toJson mod.toString), ("universes", toJson us.length), ("facts", toJson facts),
          ("args", toJson (hole.app.getAppArgs.map signature)), ("label", toJson n.toString)]
        output.putStrLn site.compress
      output.flush
    return
  let mut cards : Std.HashMap String Name := ∅
  for mod in order do
    for c in theorems env mod do cards := cards.insert c.name.toString c.name
  let out ← IO.FS.Handle.mk dest .write
  for i in [:plans.size] do
    let some p := plans[i]? | throw (IO.userError "missing site")
    out.putStrLn (← checkGlobal env cards p i).compress
    out.flush
  IO.println s!"{plans.size} global sites verified"

def main (args : List String) : IO Unit := do
  let manifest :: dest :: rest := args | throw (IO.userError "expected modules.txt and output JSONL")
  if let ["--global", path, lib] := rest then return ← globalRun manifest dest path lib
  if let ["--fresh", lib] := rest then return ← globalRun manifest dest "" lib true
  let exportSites := rest == ["--sites"]
  let rest := if exportSites then [] else rest
  let mut plans : Std.HashMap String Plan := ∅
  if let [path] := rest then
    for line in ← IO.FS.lines path do
      let .ok p := Json.parse line >>= (fromJson? (α := Plan))
        | throw (IO.userError "invalid ranking")
      if plans.contains p.caller then throw (IO.userError "duplicate ranking")
      plans := plans.insert p.caller p
    if plans.isEmpty then throw (IO.userError "empty ranking file")
  else if !rest.isEmpty then throw (IO.userError "expected one optional ranking file")
  initSearchPath (← findSysroot)
  let mods := (← IO.FS.lines manifest).filterMap fun line =>
    if line.trimAscii.isEmpty then none else some line.trimAscii.toString.toName
  let scopes := Std.HashSet.ofArray mods
  let env ← importModules (mods.map fun n => { module := n, importAll := true }) {} (leakEnv := true)
  let out ← IO.FS.Handle.mk dest .write
  let mut used := (∅ : Std.HashSet Name)
  let mut seen := 0
  let mut done := 0
  let mut oversize := 0
  for mod in mods do
    let source := (theorems env mod).qsort (fun a b => a.name.toString < b.name.toString)
    for c in source do
      let .thmInfo t := c | continue
      seen := seen + 1
      let s : Search := ⟨env, mod, scopes, used, none, false⟩
      let (_, some hole) := visit s {} t.value 0 | continue
      let plan := plans[t.name.toString]?
      let some row ← record env t.name hole plan done (!plans.isEmpty) | do
        oversize := oversize + 1
        continue
      used := used.insert hole.app.getAppFn.constName!
      if !plans.isEmpty && plan.isNone then continue
      if exportSites then
        let .ok q := row.getObjVal? "query" | throw (IO.userError "missing query")
        let .ok facts := q.getObjVal? "facts" | throw (IO.userError "missing facts")
        let .const n us := hole.app.getAppFn | throw (IO.userError "missing head")
        let site := Json.mkObj [("caller", toJson t.name.toString), ("position", toJson hole.position),
          ("source", toJson mod.toString), ("universes", toJson us.length), ("facts", facts),
          ("args", toJson (hole.app.getAppArgs.map signature)), ("label", toJson n.toString)]
        out.putStrLn site.compress
      else
        out.putStrLn row.compress
      done := done + 1
    out.flush
  if !plans.isEmpty && done != plans.size then throw (IO.userError "incomplete replay")
  IO.println s!"{mods.size} modules, {seen} public theorems, {done} cases, {oversize} oversized"
