import Std

/-! EVALSA-12 independent finite integer replay.
No native_decide. The generated concrete theorems use kernel reduction. -/
namespace EVALSAReplay

structure Injection where
  input : Nat
  code : Nat
  deriving Repr

structure Node where
  id : Nat
  width : Nat
  basis : List Nat
  inject : List Injection
  deriving Repr

structure Send where
  round : Nat
  src : Nat
  dst : Nat
  edge : Nat
  width : Nat
  coords : List Nat
  deriving Repr

structure Program where
  vertices : Nat
  inputs : Nat
  root : Nat
  depth : Nat
  bits : Nat
  links : Nat
  shortcuts : Nat
  peak : Nat
  cost : Nat
  weights : List Nat
  owners : List Nat
  nodes : List Node
  sends : List Send
  targets : List (List Nat)
  deriving Repr

def regAt (xs : List Nat) (i : Nat) : Nat :=
  match xs, i with
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: xs, i+1 => regAt xs i

def xorAt : List Nat → Nat → Nat → List Nat
  | [], _, _ => []
  | x :: xs, 0, v => Nat.xor x v :: xs
  | x :: xs, i+1, v => x :: xorAt xs i v

def bit (x i : Nat) : Bool := (x / 2^i) % 2 == 1

def lin : List Nat → Nat → Nat
  | [], _ => 0
  | c :: cs, x =>
    Nat.xor (if x % 2 == 1 then c else 0) (lin cs (x / 2))

def localCode (n : Node) (x : Nat) : Nat :=
  n.inject.foldl (fun a i =>
    if bit x i.input then Nat.xor a i.code else a) 0

def replay (p : Program) (x : Nat) : Nat :=
  let initial := p.nodes.foldl
    (fun rs n => xorAt rs n.id (localCode n x)) (List.replicate p.vertices 0)
  let final := (List.range p.depth).foldl (fun old t =>
    p.sends.foldl (fun rs s =>
      if s.round == t+1 then
        xorAt rs s.dst (lin s.coords (regAt old s.src))
      else rs) old) initial
  match p.nodes.find? (fun n => n.id == p.root) with
  | none => 0
  | some n => lin n.basis (regAt final n.id)

def rowParity (row : List Nat) (x : Nat) : Bool :=
  row.foldl (fun a j => a != bit x j) false

/-- Direct target evaluation, independent of compressed transfer arithmetic. -/
def expected : List (List Nat) → Nat → Nat
  | [], _ => 0
  | row :: rows, x => (if rowParity row x then 1 else 0) + 2 * expected rows x

def sumNat (xs : List Nat) : Nat := xs.foldl (· + ·) 0

def findWidth (p : Program) (u : Nat) : Nat :=
  match p.nodes.find? (fun n => n.id == u) with
  | none => 0
  | some n => n.width

/-- Concrete accounting and dependency guards. The generator has a separate
    graph/ownership validator; this does not prove JSON parser correctness. -/
def resourceOK (p : Program) : Bool :=
  let ws := p.sends.map (fun s => s.width)
  let measuredBits := sumNat ws
  let measuredLinks := p.sends.length
  let measuredShortcuts := (p.sends.filter (fun s => decide (s.edge >= p.inputs))).length
  let measuredPeak := ws.foldl max 0
  let measuredDepth := p.sends.foldl (fun a s => max a s.round) 1
  let counts := [measuredDepth, measuredBits, measuredLinks, measuredShortcuts, measuredPeak]
  let measuredCost := sumNat ((counts.zip p.weights).map (fun z => z.1 * z.2))
  measuredBits == p.bits &&
    measuredLinks == p.links &&
    measuredShortcuts == p.shortcuts &&
    measuredPeak == p.peak &&
    measuredDepth == p.depth &&
    measuredCost == p.cost &&
    p.weights.length == 5 &&
    p.nodes.all (fun n =>
      decide (n.id < p.vertices) && n.basis.length == n.width &&
      n.inject.all (fun i => decide (i.input < p.inputs) && decide (i.code < 2^n.width))) &&
    p.sends.all (fun s =>
      decide (s.round >= 2) && decide (s.round <= p.depth) &&
      s.src != s.dst && s.src != p.root &&
      s.width == findWidth p s.src && s.coords.length == s.width &&
      s.coords.all (fun c => decide (c < 2^(findWidth p s.dst))) &&
      (p.sends.filter (fun t => t.dst == s.src)).all (fun t => decide (t.round < s.round)))

def outputOK (p : Program) : Bool :=
  (List.range (2^p.inputs)).all (fun x => replay p x == expected p.targets x)

def checkProgram (p : Program) : Bool := resourceOK p && outputOK p

end EVALSAReplay
