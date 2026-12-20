import Lean.Environment
import Lean.Data.Json

/- A compact telescope template for every eligible public theorem, built once.
   A binder index refers to an argument, never to a source or destination module. -/
open Lean

def token (depth : Nat) (e : Expr) : String :=
  match e.getAppFn with
  | .const n _ => n.toString
  | .bvar i => s!"@{depth - 1 - i}"
  | .forallE .. => "$forall"
  | .lam .. => "$lambda"
  | .sort .. => "$sort"
  | .letE .. => "$let"
  | .lit .. => "$lit"
  | .proj n i _ => s!"{n}.{i}"
  | _ => "$other"

def template (ty : Expr) : Array (Array String) := Id.run do
  let mut t := ty.consumeMData
  let mut slots := #[]
  while t.isForall do
    let d := t.bindingDomain!
    slots := slots.push (#[token slots.size d] ++ d.getAppArgs.map (token slots.size))
    t := t.bindingBody!.consumeMData
  return #[#[token slots.size t] ++ t.getAppArgs.map (token slots.size)] ++ slots

def main (args : List String) : IO Unit := do
  let [lib, manifest] := args | throw (IO.userError "expected library root and module list")
  let out ← IO.getStdout
  for line in ← IO.FS.lines manifest do
    let name := line.trimAscii.toString
    let file := System.FilePath.mk lib / ((name.replace "." "/") ++ ".olean")
    let parts ← readModuleDataParts #[file, file.addExtension "server", file.addExtension "private"]
    let some (data, _) := parts[2]? | throw (IO.userError "missing private part")
    let mut count := 0
    let mut cards := #[]
    for c in data.constants do
      if c.isTheorem && !c.name.isInternal && !isPrivateName c.name then
        count := count + 1
        let arity := c.type.getForallArity
        if arity > 0 && arity ≤ 8 then
          let slots := template c.type
          if slots.size != arity + 1 then throw (IO.userError "telescope mismatch")
          cards := cards.push (Json.arr #[toJson c.name.toString, toJson c.levelParams.length, toJson slots])
    out.putStrLn (Json.arr #[toJson name, toJson count, Json.arr cards]).compress
