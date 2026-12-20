import Lean.Data.Json

/- The only accepted proof shape is a two-rule chain over Nat order.
   A query's entire fact list is pinned, including unused hypotheses. -/
namespace LibraryContext
open Lean

structure Edge where
  src : Nat
  dst : Nat
  strict : Bool
  deriving DecidableEq, FromJson, ToJson

structure Card where
  key : Nat
  scope : Nat
  rev : Nat
  head : Edge
  left : Edge
  right : Edge
  deriving FromJson

structure Query where
  scope : Nat
  rev : Nat
  goal : Edge
  facts : List Edge
  window : Nat
  reserve : Nat
  deriving FromJson

structure Packet where
  top : Card
  needs : Nat
  bridge : Card
  deriving FromJson

structure Request where
  query : Query
  packets : List Packet
  deriving FromJson

def Edge.render (e : Edge) : String :=
  s!"x{e.src}" ++ (if e.strict then "<" else "≤") ++ s!"x{e.dst}"

def Card.lemmaName (c : Card) : String :=
  match c.left.strict, c.right.strict with
  | false, false => "Nat.le_trans"
  | true, true => "Nat.lt_trans"
  | true, false => "Nat.lt_of_lt_of_le"
  | false, true => "Nat.lt_of_le_of_lt"

def Card.render (c : Card) : String :=
  s!"#{c.key} {c.lemmaName} {c.left.render} → {c.right.render} → {c.head.render}"

def pins (q : Query) : String :=
  s!"Nat {q.scope}@{q.rev} goal {q.goal.render}\nfacts " ++
    String.intercalate ", " (q.facts.map Edge.render) ++ "\n"

def render (q : Query) (p : Packet) : String :=
  pins q ++ p.bridge.render ++ "\n" ++ p.top.render ++ s!" using #{p.needs}\n"

def Valid (c : Card) : Prop :=
  c.left.dst = c.right.src ∧
  c.head = ⟨c.left.src, c.right.dst, c.left.strict || c.right.strict⟩

def Fits (q : Query) (p : Packet) : Prop :=
  p.top.scope = q.scope ∧ p.bridge.scope = q.scope ∧
  p.top.rev = q.rev ∧ p.bridge.rev = q.rev ∧
  p.top.key ≠ p.bridge.key ∧ p.needs = p.bridge.key ∧
  p.top.head = q.goal ∧ p.top.right = p.bridge.head ∧
  Valid p.top ∧ Valid p.bridge ∧
  (render q p).utf8ByteSize + q.reserve ≤ q.window

def Supports (q : Query) (p : Packet) : Prop :=
  p.top.left ∈ q.facts ∧ p.bridge.left ∈ q.facts ∧ p.bridge.right ∈ q.facts

instance (c : Card) : Decidable (Valid c) := by unfold Valid; infer_instance
instance (q : Query) (p : Packet) : Decidable (Fits q p) := by unfold Fits; infer_instance
instance (q : Query) (p : Packet) : Decidable (Supports q p) := by unfold Supports; infer_instance

def admit (q : Query) (p : Packet) : Bool := decide (Fits q p)
def closes (q : Query) (p : Packet) : Bool := decide (Fits q p ∧ Supports q p)

theorem admission (q : Query) (p : Packet) (h : admit q p = true) : Fits q p :=
  of_decide_eq_true h

theorem byteBound (q : Query) (p : Packet) (h : admit q p = true) :
    (render q p).utf8ByteSize + q.reserve ≤ q.window := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, size⟩ := admission q p h
  exact size

def Holds (v : Nat → Nat) (e : Edge) : Prop :=
  if e.strict then v e.src < v e.dst else v e.src ≤ v e.dst

theorem compose (v : Nat → Nat) (c : Card) (hc : Valid c)
    (hl : Holds v c.left) (hr : Holds v c.right) : Holds v c.head := by
  rw [hc.2]
  unfold Holds at *
  rw [hc.1] at hl
  cases a : c.left.strict <;> cases b : c.right.strict <;> simp [a, b] at hl hr ⊢
  · exact Nat.le_trans hl hr
  · exact Nat.lt_of_le_of_lt hl hr
  · exact Nat.lt_of_lt_of_le hl hr
  · exact Nat.lt_trans hl hr

theorem sound (q : Query) (p : Packet) (h : closes q p = true)
    (v : Nat → Nat) (facts : ∀ e ∈ q.facts, Holds v e) : Holds v q.goal := by
  have checked : Fits q p ∧ Supports q p := of_decide_eq_true h
  obtain ⟨⟨_, _, _, _, _, _, goal, link, top, bridge, _⟩, a, b, c⟩ := checked
  rw [← goal]
  apply compose v p.top top (facts _ a)
  rw [link]
  exact compose v p.bridge bridge (facts _ b) (facts _ c)

def checkPacket (q : Query) (p : Packet) (teach : Bool) : Json :=
  let ok := admit q p
  let base := [("key", toJson p.top.key), ("admit", toJson ok),
               ("bytes", toJson (render q p).utf8ByteSize),
               ("context", toJson (if ok then render q p else ""))]
  Json.mkObj (if teach then ("closes", toJson (closes q p)) :: base else base)

end LibraryContext

open Lean LibraryContext

def main (args : List String) : IO Unit := do
  unless args == ["admit"] || args == ["teach"] do
    throw (IO.userError "expected admit or teach")
  let stdin ← IO.getStdin
  repeat
    let line ← stdin.getLine
    if line.isEmpty then break
    match Json.parse line >>= (fromJson? (α := Request)) with
    | .error e => throw (IO.userError e)
    | .ok r =>
      let out := r.packets.map (fun p => checkPacket r.query p (args == ["teach"]))
      IO.println (toJson out).compress
