"""Emit kernel-checkable positive proofs, countermodels and deletion tests."""

from lcgrt_v3.lean_order.emit import HEAD, TAIL, word
from lcgrt_v3.lean_order.graph import Task

from .solve import curate, solve

IMPORT = HEAD.replace("import LeanOrder", "import BitModel")


def expr(x, w):
    e = f"x{x}"
    for k in reversed(w):
        e = f"(D.op {'true' if k > 0 else 'false'} {abs(k)} {e})"
    return e


def positive(r, name):
    t = r.task
    variables = " ".join(f"x{i}" for i in sorted({x for x, _ in r.terms}))
    lines = [f"theorem {name} ({variables} : Y)"]
    for j, (x, u, y, v) in enumerate(t.facts):
        lines.append(f"    (h{j} : {expr(x, u)} ≤ {expr(y, v)})")
    lines.append(f"    : {expr(t.src, t.start)} ≤ {expr(t.dst, t.end)} := by")
    refs = {}
    for i, ((x, y), (rule, j, *deps)) in enumerate(r.trace().items()):
        a, b = expr(*r.terms[x]), expr(*r.terms[y])
        u, v = r.terms[x][1], r.terms[y][1]
        if rule == "fact":
            refs[x, y] = f"h{j}"
            continue
        if rule == "refl":
            p = "le_rfl"
        elif rule == "trans":
            p = f"le_trans {refs[deps[0]]} {refs[deps[1]]}"
        elif rule == "grow":
            p = f"D.expand {v[0]} {a}"
        elif rule == "drop":
            p = f"D.shrink {-u[0]} {b}"
        elif rule == "left":
            p = f"Named.closeLeft D {u[0]} {v[0]} (by decide) {refs[deps[0]]}"
        elif rule == "right":
            p = f"Named.openRight D {-v[0]} {-u[0]} (by decide) {refs[deps[0]]}"
        else:
            raise ValueError("Unknown rule")
        refs[x, y] = f"p{i}"
        lines.append(f"  have p{i} : {a} ≤ {b} := {p}")
    lines.append(f"  exact {refs[r.goal]}")
    return "\n".join(lines) + "\n"


def negative(r, name):
    t = r.task
    cap, cs, os, vs = r.model()
    model = f"⟨{cap},{cs},{os},{vs}⟩"
    facts = "[" + ",".join(f"(({word(u)},{x}),({word(v)},{y}))" for x, u, y, v in t.facts) + "]"
    a, b = f"({word(t.start)},{t.src})", f"({word(t.end)},{t.dst})"
    return (
        f"theorem {name} : let H := Block.facts {facts}\n"
        f"    Frame.Witness (Frame.space {t.n}) (Frame.label {t.n} (Route H {a})) H {a} {b} :=\n"
        f"  Named.Masks.witness {t.n} {facts} {a} {b} {model} (by decide +kernel)\n"
    )


def script(task, i):
    if type(i) is not int or i < 0:
        raise ValueError("Invalid theorem index")
    return render(solve(task), f"named{i}")


def render(r, name):
    if not name.isascii() or not name.isidentifier():
        raise ValueError("Invalid theorem name")
    body = positive(r, name) if r.proved else negative(r, name)
    return body + f"#print axioms {name}\n"


def rating(t):
    # A shortest-distance potential, capped at the target distance. Use 64 for unreachable.
    d = [64] * 64
    d[t.src] = 0
    for _ in range(63):
        dirty = False
        for x, _, y, _ in t.facts:
            if d[y] > d[x] + 1:
                d[y] = d[x] + 1
                dirty = True
        if not dirty:
            break
    return [min(k, d[t.dst]) for k in d]


def lower(t, index):
    if type(index) is not int or index < 0:
        raise ValueError("Invalid index")
    t = Task.read(t)
    distances = rating(t)
    facts = "[" + ",".join(f"(({word(u)},{x}),({word(v)},{y}))" for x, u, y, v in t.facts) + "]"
    a, b = f"({word(t.start)},{t.src})", f"({word(t.end)},{t.dst})"
    return (
        f"theorem lower{index} : Named.AtLeast {facts} {a} {b} {distances[t.dst]} :=\n"
        f"  Named.bound {t.n} {distances} _ _ _ _ (by decide +kernel)\n#print axioms lower{index}\n"
    )


def packet(task, proposal=None, index=0):
    if type(index) is not int or index < 0:
        raise ValueError("Invalid index")
    t = Task.read(task)
    ids, r, cuts = curate(t, proposal)
    body = render(r, f"core{index}") + "".join(
        render(c, f"drop{index}_{j}") for j, c in zip(ids if r.proved else [], cuts, strict=True)
    )
    bound = rating(t)[t.dst] if r.proved else None
    if r.proved:
        body += lower(t, index)
    return {
        "lower_bound": bound,
        "minimum_certified": bound == len(ids),
        "status": "proved" if r.proved else "refuted",
        "indices": ids,
        "task": r.task,
        "deletions": len(cuts),
        "lean": IMPORT.replace("import BitModel", "import PremiseBound") + body + TAIL,
    }
