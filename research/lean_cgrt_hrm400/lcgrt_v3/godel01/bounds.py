"""Produce small checkable lower and upper bounds on stored acceptance tables."""
from itertools import combinations
from decision import receipts
from finite import observations
from replay import IDS
from study import OUT, write


def boolean(x):
    return str(x).lower()


def generate(rows):
    obs={i:observations(r["goal"]) for i,r in rows.items()}
    lo={i:{a for a,t in r["attempts"].items() if t["status"]=="certified"}
        for i,r in rows.items()}
    ids=sorted(i for i,k in lo.items() if k)
    hi={i:{a for a,t in rows[i]["attempts"].items() if t["status"]!="reject"} for i in ids}
    atoms=sorted(obs[ids[0]][1])
    assert len(ids)==8 and len(atoms)==12 and set(obs[i][0] for i in ids)=={"=","≤"}
    proof=["import Init","namespace Bounds","",
           "-- Action order "+", ".join(IDS),"-- Root order "+", ".join(ids),
           "-- Atom order "+", ".join(atoms),""]
    def emit(decl,switch,cases):
        proof.append("def "+decl+" :=")
        proof.append("  match "+switch+".val with")
        for n,case in enumerate(cases):
            label="_" if n==len(cases)-1 else str(n)
            proof.append(f"  | {label} => {case}")
        proof.append("")
    emit("leq (i : Fin 8) : Bool","i",[boolean(obs[i][0]=="≤") for i in ids])
    def disj(var,values):
        return " || ".join(f"({var}.val == {x})" for x in values) or "false"
    emit("bit (b : Fin 12) (i : Fin 8) : Bool","b",
         [disj("i",[j for j,i in enumerate(ids) if obs[i][1][b]]) for b in atoms])
    for tag,sets in [("known",lo),("possible",hi)]:
        emit(tag+" (i : Fin 8) (a : Fin 6) : Bool","i",
             [disj("a",[k for k,a in enumerate(IDS) if a in sets[i]]) for i in ids])
    witness=[]
    for b in atoms:
        x,y=next((i,j) for i,j in combinations(ids,2) if obs[i][0]==obs[j][0]
                 and obs[i][1][b]==obs[j][1][b] and hi[i].isdisjoint(hi[j]))
        witness.append(f"({ids.index(x)}, {ids.index(y)})")
    emit("pair (b : Fin 12) : Fin 8 × Fin 8","b",witness)
    proof.append("""theorem conflict : ∀ b : Fin 12,
    leq (pair b).1 = leq (pair b).2 ∧ bit b (pair b).1 = bit b (pair b).2 ∧
    ∀ a : Fin 6, ¬(possible (pair b).1 a = true ∧ possible (pair b).2 a = true) := by
  decide

theorem lower (ok : Fin 8 → Fin 6 → Prop)
    (bounded : ∀ i a, ok i a → possible i a = true)
    (b : Fin 12) (f : Bool → Bool → Fin 6) :
    ¬∀ i, ok i (f (leq i) (bit b i)) := by
  intro h
  obtain ⟨op, feature, disjoint⟩ := conflict b
  have left := bounded _ _ (h (pair b).1)
  rw [op, feature] at left
  exact disjoint _ ⟨left, bounded _ _ (h (pair b).2)⟩

def choose (isLe x : Bool) : Fin 6 :=
  if isLe then (if x then 4 else 1) else (if x then 3 else 5)

def extra (i : Fin 8) : Bool :=
  if leq i then bit ABS_INDEX i else bit DER_INDEX i

theorem covers : ∀ i, known i (choose (leq i) (extra i)) = true := by
  decide

theorem upper (ok : Fin 8 → Fin 6 → Prop)
    (certified : ∀ i a, known i a = true → ok i a) :
    ∀ i, ok i (choose (leq i) (extra i)) :=
  fun i => certified i _ (covers i)

theorem coarse (ok : Fin 8 → Fin 6 → Prop)
    (bounded : ∀ i a, ok i a → possible i a = true) (f : Bool → Fin 6) :
    ¬∀ i, ok i (f (leq i)) :=
  lower ok bounded 0 (fun op _ => f op)

#print axioms conflict
#print axioms lower
#print axioms covers
#print axioms upper
#print axioms coarse
end Bounds
""".replace("ABS_INDEX",str(atoms.index("abs"))).replace("DER_INDEX",str(atoms.index("derivative"))))
    return "\n".join(proof)


if __name__=="__main__":
    (OUT/"Bounds.lean").write_text(generate(receipts()),encoding="utf8",newline="\n")
