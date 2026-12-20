"""Turn the frozen worker selection into a kernel-checkable lower bound."""

import json
import sys
from pathlib import Path

from .base import slot, transition
from .order import DOWN, EDGES, FIX, GO, UP, WORDS, basis, entails
from .search import check, children, conflicts, roots, saturate
from .sharp import KINDS


def region(w):
    return f"region h k u {slot(w)}"


def transfer(x):
    t = KINDS[x]
    y = x.lower()
    return f"""theorem open{y} (i : Slot)
    (e : @interior Y {t} (region h k u i) = region h k u i) : @IsOpen Y {t} (region h k u i) :=
  e ▸ @isOpen_interior Y {t} (region h k u i)

theorem open{x} (i : Slot)
    (e : @closure Y {t} (region h k u i) = region h k u i) : @IsOpen Y {t} (region h k u i)ᶜ := by
  have cl : @IsClosed Y {t} (region h k u i) := e ▸ @isClosed_closure Y {t} (region h k u i)
  exact @IsClosed.isOpen_compl Y {t} _ cl

theorem via{x} (i j : Slot) (e : @closure Y {t} (region h k u i) = region h k u j)
    (o : Set Y) (ho : @IsOpen Y {t} o) {{x : Y}}
    (m : x ∈ region h k u j) (p : x ∈ o) : ∃ y, y ∈ o ∧ y ∈ region h k u i := by
  rw [← e] at m
  exact (@mem_closure_iff Y {t} _ _).mp m o ho p

theorem via{y} (i j : Slot) (e : @interior Y {t} (region h k u i) = region h k u j)
    (o : Set Y) (ho : @IsOpen Y {t} o) {{x : Y}}
    (m : x ∉ region h k u j) (p : x ∈ o) : ∃ y, y ∈ o ∧ y ∉ region h k u i := by
  have c : x ∈ @closure Y {t} (region h k u i)ᶜ := by
    rw [@closure_compl Y {t}, e]
    exact m
  exact (@mem_closure_iff Y {t} _ _).mp c o ho p"""


def literals(t):
    return [(k, w) for k, words in enumerate(basis(t)) for w in words]


def atom(k, w, x):
    return f"{x} " + ("∉" if k else "∈") + " " + region(w)


def tup(args):
    if len(args) == 1:
        return args[0]
    return "⟨" + ", ".join(args) + "⟩"


def meet(parts):
    if len(parts) == 1:
        return parts[0]
    return "(" + parts[0] + " ∩ " + meet(parts[1:]) + ")"


class Compiler:
    def __init__(self, proof):
        self.proof = proof
        self.edges = {}
        self.points = {}

        self.maps = {}
        self.seeds = roots()

    def action(self, x, i, args="s x"):
        name = f"map{x}_{i}"
        if (x, i) not in self.maps:
            self.maps[x, i] = (
                f"theorem {name} : s.{x} (state s {slot(i)} x) = state s {slot(GO[x][i])} x :=\n  "
                + transition(x, WORDS[i])
            )
        return f"{name} {args}"

    def edge(self, i, j, args="s x"):
        if not entails(i, j):
            raise ValueError("Inclusion not justified")
        if (i, j) not in self.edges:
            why = EDGES[i].get(j)
            if i == j:
                term = "le_rfl"
            elif why is None:
                z = min((v for v in EDGES[i] if entails(v, j)), key=lambda v: (UP[v] & DOWN[j]).bit_count())
                term = f"le_trans ({self.edge(i, z)}) ({self.edge(z, j)})"
            else:
                if len(why) == 2:
                    k, w = why
                    a, b = "abcICBA"[k : k + 2]
                    law = ("raisea", "raiseb", "dc", "dC", "raiseC", "raiseB")[k]
                    term = f"s.{law} (state s {slot(w)} x)"
                    u = v = w
                else:
                    a, u, v = why
                    b = a
                    term = f"s.m{a} ({self.edge(u, v)})"
                if b != "I":
                    term = f"le_trans ({term}) (le_of_eq ({self.action(b, v)}))"
                if a != "I":
                    term = f"le_trans (le_of_eq ({self.action(a, u)}).symm) ({term})"
            self.edges[i, j] = f"theorem le_{i}_{j} : state s {slot(i)} x ≤ state s {slot(j)} x :=\n  " + term
        return f"le_{i}_{j} {args}"

    def subset(self, i, j):
        return f"(show {region(i)} ⊆ {region(j)} from {self.edge(i, j, '(triple h k) u')})"

    def inherited(self, t, k, w):
        for i, (sign, v) in enumerate(literals(t)):
            if sign != k:
                continue
            if v == w:
                return f"h{i}"
            if k == 0 and entails(v, w):
                return f"({self.subset(v, w)} h{i})"
            if k == 1 and entails(w, v):
                return f"(fun e => h{i} ({self.subset(w, v)} e))"
        raise ValueError("Unsupported inference")

    def witness(self, t):
        if t in self.points:
            return self.points[t][0]
        before, (x, w) = self.proof[t]
        if t[0] & t[1]:
            raise ValueError("Invalid region")
        if before is None:
            if self.seeds.get(t) != self.proof[t]:
                raise ValueError("Missing cover")
            body = f"  exact gap h k u full {slot(x)} {slot(w)} (by decide) {self.subset(x, w)}"
        else:
            if (t, (x, w)) not in children(before, x.upper()):
                raise ValueError("Invalid transport")
            source = self.witness(before)
            old = tup(["x"] + [f"h{i}" for i in range(len(literals(before)))])
            sign = int(x.islower())
            kept = [a for a in literals(t) if a != (sign, w)]
            sets = []
            proofs = []
            terms = []
            for k, v in kept:
                op = x.upper() if k else x.lower()
                if not (FIX[op] >> v) & 1:
                    raise ValueError("Not an open neighborhood")
                sets.append("(" + region(v) + ")ᶜ" if k else region(v))
                proofs.append(f"(open{op} h k u {slot(v)} ({self.action(op, v, '(triple h k) u')}))")
                terms.append(self.inherited(before, k, v))
            o = meet(sets) if sets else "Set.univ"
            ho = proofs[-1] if proofs else "(@isOpen_univ Y " + KINDS[x.upper()] + ")"
            for p in reversed(proofs[:-1]):
                ho = f"(@IsOpen.inter Y {KINDS[x.upper()]} _ _ {p} {ho})"
            p = tup(terms) if terms else "(Set.mem_univ x)"
            m = self.inherited(before, sign, GO[x][w])
            names = [f"k{i}" for i in range(len(kept))]
            result = ["y"] + ["fresh" if a == (sign, w) else names[kept.index(a)] for a in literals(t)]
            out = tup(["y", tup(names) if names else "_", "fresh"])
            body = (
                f"  obtain {old} := {source} h k u full\n"
                f"  obtain {out} := via{x} h k u {slot(w)} {slot(GO[x][w])} ({self.action(x, w, '(triple h k) u')}) ({o})\n    {ho} {m} {p}\n  exact {tup(result)}"
            )
        name = f"point{len(self.points)}"
        statement = " ∧ ".join(atom(k, v, "x") for k, v in literals(t))
        self.points[t] = name, f"theorem {name} : ∃ x, {statement} := by\n{body}"
        return name

    def apart(self, a, b, i, j):
        if not conflicts(a, b):
            raise ValueError("Nonseparating pair")
        for k, (p, u) in enumerate(literals(a)):
            for l, (n, v) in enumerate(literals(b)):
                if not p and n and entails(u, v):
                    return f"away h k u {self.subset(u, v)} f{i}_{k} f{j}_{l}"
                if p and not n and entails(v, u):
                    return f"Ne.symm (away h k u {self.subset(v, u)} f{j}_{l} f{i}_{k})"
        raise ValueError("Missing separating literals")

    def render(self, chosen):
        if len(chosen) != 35:
            raise ValueError("Need 35 points")
        lines = []
        names = []
        for i, t in enumerate(chosen):
            names.append(f"x{i}")
            pat = tup([names[-1]] + [f"f{i}_{j}" for j in range(len(literals(t)))])
            lines.append(f"  obtain {pat} := {self.witness(t)} h k u full")
        lines.append("  refine ⟨[" + ", ".join(names) + "], ?_, rfl⟩")
        lines.append("  unfold List.Nodup")
        for i, t in enumerate(chosen):
            lines.append("  refine List.Pairwise.cons ?_ ?_")
            for j in range(i + 1, len(chosen)):
                lines.append("  refine List.forall_mem_cons.mpr ⟨" + self.apart(t, chosen[j], i, j) + ", ?_⟩")
            lines.append("  simp")
        lines.append("  exact List.Pairwise.nil")
        path = Path(__file__).with_name("Lower.lean.in")
        s = path.read_text(encoding="utf8")
        blocks = {
            "MAPS": self.maps.values(),
            "OPEN": [transfer(x) for x in KINDS],
            "ORDER": self.edges.values(),
            "WITNESSES": [p for _, p in self.points.values()],
            "POINTS": ["\n".join(lines)],
        }
        for name, block in blocks.items():
            s = s.replace("@" + name + "@", "\n\n".join(block))
        return s


def selected(attempt):
    top, proof, sizes = saturate(attempt["waves"])
    if sizes != attempt["sizes"]:
        raise ValueError("Graph generation changed")
    return check(top, attempt["choices"]["loop"]["ids"]), proof


def lower(attempt):
    chosen, proof = selected(attempt)
    return Compiler(proof).render(chosen)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    record = json.loads((folder / "attempt0.json").read_text())
    (folder / "TripleLower.lean").write_bytes(("import TripleBase\n\n" + lower(record)).encode())
