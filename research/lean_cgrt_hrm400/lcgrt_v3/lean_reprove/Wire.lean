import Lean

/-! Exchange closed types with the search process. No source text or proof fields. -/
open Lean
namespace Reprove
inductive U where
  | z
  | p (n : Name)
  | s (l : U)
  | m (l r : U)
  | i (l r : U)
  deriving ToJson, FromJson, Inhabited

def U.read : Level → Option U
  | .zero => some .z
  | .param n => some (.p n)
  | .succ l => do return .s (← read l)
  | .max l r => do return .m (← read l) (← read r)
  | .imax l r => do return .i (← read l) (← read r)
  | .mvar _ => none

def U.build : U → Level
  | .z => .zero
  | .p n => .param n
  | .s l => .succ l.build
  | .m l r => .max l.build r.build
  | .i l r => .imax l.build r.build

inductive Ty where
  | mkB (i : Nat)
  | mkS (u : U)
  | mkC (n : Name) (us : List U)
  | mkA (f x : Ty)
  | mkL (n : Name) (d b : Ty) (k : Nat)
  | mkP (n : Name) (d b : Ty) (k : Nat)
  | mkT (n : Name) (d v b : Ty) (nd : Bool)
  | mkV (i : Nat)
  | mkW (s : String)
  | mkJ (n : Name) (i : Nat) (x : Ty)
  deriving ToJson, FromJson, Inhabited

def bindCode : BinderInfo → Nat
  | .default => 0
  | .implicit => 1
  | .strictImplicit => 2
  | .instImplicit => 3

def binder : Nat → BinderInfo
  | 0 => .default
  | 1 => .implicit
  | 2 => .strictImplicit
  | _ => .instImplicit

def Ty.read : Expr → Option Ty
  | .bvar i => some (.mkB i)
  | .sort l => do return .mkS (← U.read l)
  | .const n us => do return .mkC n (← us.mapM U.read)
  | .app f x => do return .mkA (← read f) (← read x)
  | .lam _ d b k => do return .mkL `arg (← read d) (← read b) (bindCode k)
  | .forallE _ d b k => do return .mkP `arg (← read d) (← read b) (bindCode k)
  | .letE _ d v b nd => do return .mkT `arg (← read d) (← read v) (← read b) nd
  | .lit (.natVal i) => some (.mkV i)
  | .lit (.strVal s) => some (.mkW s)
  | .proj n i x => do return .mkJ n i (← read x)
  | .mdata _ x => read x
  | _ => none

def Ty.build : Ty → Expr
  | .mkB i => .bvar i
  | .mkS l => .sort l.build
  | .mkC n us => .const n (us.map U.build)
  | .mkA f x => .app f.build x.build
  | .mkL n d b k => .lam n d.build b.build (binder k)
  | .mkP n d b k => .forallE n d.build b.build (binder k)
  | .mkT n d v b nd => .letE n d.build v.build b.build nd
  | .mkV i => .lit (.natVal i)
  | .mkW s => .lit (.strVal s)
  | .mkJ n i x => .proj n i x.build

structure Problem where
  origin : Name
  target : Name
  params : List Name
  statement : Ty
  deriving FromJson, ToJson, Inhabited

def writeLine (h : IO.FS.Handle) (j : Json) : IO Unit := h.putStrLn j.compress

partial def body : Expr → Expr
  | .forallE _ _ b _ | .mdata _ b => body b
  | e => e

def publicTheorem (c : ConstantInfo) : Bool :=
  match c with
  | .thmInfo t =>
    let s := t.name.toString
    !t.name.isInternal && !s.contains "._" && !s.contains ".eq_" &&
    !s.contains ".match_" && !s.contains ".proof_" && !s.contains ".hcongr_" && s.length ≤ 150
  | _ => false

end Reprove
