"""Compile a finite region derivation into ordinary Lean lemmas."""

from pathlib import Path

from lcgrt_v3 import lean_orbit

from .regions import (
    FIX,
    INDEX,
    OPS,
    ORDER,
    UP,
    basis,
    children,
    conflict,
    expand,
    go,
    seeds,
)


def slot(w):
    return f".q{INDEX[w]}"


def region(w):
    return f"region h u {slot(w)}"


def maps(x):
    return f"""theorem map{x} {{i j : Slot}} (e : state s i x ≤ state s j x) :
    state s (go{x} i) x ≤ state s (go{x} j) x := by
  rw [← closed{x}, ← closed{x}]
  exact s.m{x} e"""


def transfer(x):
    t = "coarse" if x == "A" else "fine"
    y = x.lower()
    return f"""theorem open{y} (i : Slot) (fix : go{y} i = i) : @IsOpen Y {t} (region h u i) := by
  have e : @interior Y {t} (region h u i) = region h u i :=
    (closed{y} (pair h) i u).trans (congrArg (region h u) fix)
  exact e ▸ @isOpen_interior Y {t} (region h u i)

theorem open{x} (i : Slot) (fix : go{x} i = i) : @IsOpen Y {t} (region h u i)ᶜ := by
  have e : @closure Y {t} (region h u i) = region h u i :=
    (closed{x} (pair h) i u).trans (congrArg (region h u) fix)
  have cl : @IsClosed Y {t} (region h u i) := e ▸ @isClosed_closure Y {t} (region h u i)
  exact @IsClosed.isOpen_compl Y {t} _ cl

theorem via{x} (i : Slot) (o : Set Y) (ho : @IsOpen Y {t} o) {{x : Y}}
    (m : x ∈ region h u (go{x} i)) (p : x ∈ o) : ∃ y, y ∈ o ∧ y ∈ region h u i := by
  have c : x ∈ @closure Y {t} (region h u i) := by
    change x ∈ (pair h).{x} (state (pair h) i u)
    rw [closed{x}]
    exact m
  exact (@mem_closure_iff Y {t} _ _).mp c o ho p

theorem via{y} (i : Slot) (o : Set Y) (ho : @IsOpen Y {t} o) {{x : Y}}
    (m : x ∉ region h u (go{y} i)) (p : x ∈ o) : ∃ y, y ∈ o ∧ y ∉ region h u i := by
  have c : x ∈ @closure Y {t} (region h u i)ᶜ := by
    rw [@closure_compl Y {t}]
    change x ∉ (pair h).{y} (state (pair h) i u)
    rw [closed{y}]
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

    def edge(self, i, j, args="s x"):
        if (i, j) not in self.edges:
            why = ORDER[i, j]
            if why[0] == "refl":
                term = "le_rfl"
            elif why[0] == "law":
                term = f"law{why[1]} s x {slot(why[2])}"
            elif why[0] == "mono":
                _, x, u, v = why
                term = f"map{x} s x ({self.edge(u, v)})"
            else:
                _, u, v, w = why
                term = f"le_trans ({self.edge(u, v)}) ({self.edge(v, w)})"
            self.edges[i, j] = (
                f"theorem {self.name(i, j)} : state s {slot(i)} x ≤ state s {slot(j)} x :=\n  " + term
            )
        return f"{self.name(i, j)} {args}"

    @staticmethod
    def name(i, j):
        return f"le_{INDEX[i]}_{INDEX[j]}"

    def subset(self, i, j):
        return f"(show {region(i)} ⊆ {region(j)} from {self.edge(i, j, '(pair h) u')})"

    def inherited(self, t, k, w):
        for i, (sign, v) in enumerate(literals(t)):
            if sign != k:
                continue
            if v == w:
                return f"h{i}"
            if k == 0 and w in UP[v]:
                return f"({self.subset(v, w)} h{i})"
            if k == 1 and v in UP[w]:
                return f"(fun e => h{i} ({self.subset(w, v)} e))"
        raise ValueError("Unsupported inference")

    def witness(self, t):
        if t in self.points:
            return self.points[t][0]
        before, (x, w) = self.proof[t]
        if t[0] & t[1] or expand(*basis(t)) != t:
            raise ValueError("Invalid region")
        if before is None:
            if seeds().get(t) != self.proof[t]:
                raise ValueError("Missing cover")
            body = f"  exact gap h u full {slot(x)} {slot(w)} (by decide) {self.subset(x, w)}"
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
                if v not in FIX[op]:
                    raise ValueError("Not an open neighborhood")
                sets.append("(" + region(v) + ")ᶜ" if k else region(v))
                proofs.append(f"(open{op} h u {slot(v)} rfl)")
                terms.append(self.inherited(before, k, v))
            o = meet(sets) if sets else "Set.univ"
            ho = (
                proofs[-1]
                if proofs
                else "(@isOpen_univ Y " + ("coarse" if x.upper() == "A" else "fine") + ")"
            )
            for p in reversed(proofs[:-1]):
                ho = f"(@IsOpen.inter Y {'coarse' if x.upper() == 'A' else 'fine'} _ _ {p} {ho})"
            p = tup(terms) if terms else "(Set.mem_univ x)"
            m = self.inherited(before, sign, go(x, w))
            names = [f"k{i}" for i in range(len(kept))]
            result = ["y"] + ["fresh" if a == (sign, w) else names[kept.index(a)] for a in literals(t)]
            out = tup(["y", tup(names) if names else "_", "fresh"])
            body = (
                f"  obtain {old} := {source} h u full\n"
                f"  obtain {out} := via{x} h u {slot(w)} ({o})\n    {ho} {m} {p}\n  exact {tup(result)}"
            )
        name = f"point{len(self.points)}"
        statement = " ∧ ".join(atom(k, v, "x") for k, v in literals(t))
        self.points[t] = name, f"theorem {name} : ∃ x, {statement} := by\n{body}"
        return name

    def apart(self, a, b, i, j):
        if not conflict(a, b):
            raise ValueError("Nonseparating pair")
        for k, (p, u) in enumerate(literals(a)):
            for l, (n, v) in enumerate(literals(b)):
                if not p and n and v in UP[u]:
                    return f"away h u {self.subset(u, v)} f{i}_{k} f{j}_{l}"
                if p and not n and u in UP[v]:
                    return f"Ne.symm (away h u {self.subset(v, u)} f{j}_{l} f{i}_{k})"
        raise ValueError("Missing separating literals")

    def render(self, chosen):
        if len(chosen) != 18:
            raise ValueError("Need 18 points")
        lines = []
        names = []
        for i, t in enumerate(chosen):
            names.append(f"x{i}")
            pat = tup([names[-1]] + [f"f{i}_{j}" for j in range(len(literals(t)))])
            lines.append(f"  obtain {pat} := {self.witness(t)} h u full")
        lines.append("  refine ⟨[" + ", ".join(names) + "], ?_, rfl⟩")
        lines.append("  unfold List.Nodup")
        for i, t in enumerate(chosen):
            lines.append("  refine List.Pairwise.cons ?_ ?_")
            for j in range(i + 1, len(chosen)):
                lines.append("  refine List.forall_mem_cons.mpr ⟨" + self.apart(t, chosen[j], i, j) + ", ?_⟩")
            lines.append("  simp")
        lines.append("  exact List.Pairwise.nil")
        path = Path(__file__).with_name("Minimum.lean.in")
        s = path.read_text(encoding="utf8")
        blocks = {
            "MAPS": [maps(x) for x in OPS],
            "OPEN": [transfer(x) for x in "AB"],
            "ORDER": self.edges.values(),
            "WITNESSES": [p for _, p in self.points.values()],
            "POINTS": ["\n".join(lines)],
        }
        for name, block in blocks.items():
            s = s.replace("@" + name + "@", "\n\n".join(block))
        base = Path(lean_orbit.__file__).with_name("LeanOrbit.lean").read_text(encoding="utf8")
        return base.rstrip() + "\n\n" + s
