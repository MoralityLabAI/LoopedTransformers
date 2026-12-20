"""Procedural development examples. No source proof is read by the ranker."""

import argparse
import itertools
import json
import random
import re
import subprocess
from hashlib import sha256
from pathlib import Path

from .logic import compile_prefix, plan, render

TRAIN = 256
N = 48
BUDGET = 8
MODES = ("fifo", "overlap", "linear", "mlp", "loop", "plan")
SEED = 74031


def save(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())


def digest(src):
    return sha256(src.encode()).hexdigest()


def statement(family, index):
    r = random.Random(f"{SEED}-{family}-{index}")
    count = r.randint(6, 8)
    pts = [f"v{i}" for i in range(count)]
    walk = r.sample(pts, r.randint(4, count - 1))
    if family == "fork":
        walk = r.sample(pts, r.randint(5, count - 1))
    start, end = walk[0], walk[-1]
    edges = set(itertools.pairwise(walk))
    clauses = ["(E : A → A → Prop)"]
    rules = []
    facts = []
    if family == "path":
        clauses += ["(R : A → A → Prop)"]
        rules += ["(liftE : ∀ x y, E x y → R x y)", "(extendR : ∀ x y z, R x y → E y z → R x z)"]
        goal = f"R {start} {end}"
    elif family == "mark":
        clauses += ["(P S : A → Prop)"]
        rules += ["(advanceP : ∀ x y, P x → E x y → P y)", "(advanceS : ∀ x y, S x → E x y → S y)"]
        facts = [f"P {start}", f"S {end}", f"S {r.choice(pts)}"]
        goal = "P " + end
    elif family == "fork":
        mid = r.randrange(2, len(walk) - 2)
        edges = set(itertools.pairwise(walk[: mid + 1])) | set(zip(walk[mid + 1 :], walk[mid:]))
        clauses += ["(P S M : A → Prop)"]
        rules += [
            "(advanceP : ∀ x y, P x → E x y → P y)",
            "(advanceS : ∀ x y, S x → E x y → S y)",
            "(joinPS : ∀ x, P x → S x → M x)",
        ]
        facts = [f"P {start}", f"S {end}"]
        goal = "M " + walk[mid]
    elif family == "reverse":
        clauses += ["(R : A → A → Prop)"]
        rules += ["(flipE : ∀ x y, E x y → R y x)", "(prependR : ∀ x y z, E y x → R y z → R x z)"]
        goal = f"R {end} {start}"
    else:
        raise ValueError(family)
    # Include distractors, alternative routes and cycles. Leave shortcuts intact.
    for _ in range(r.randint(count, 2 * count)):
        a, b = r.sample(pts, 2)
        if (a, b) != (start, end):
            edges.add((a, b))
    facts = sorted(set(facts) | {f"E {a} {b}" for a, b in edges})
    r.shuffle(facts)
    r.shuffle(rules)
    head = f"theorem {family}{index} (A : Type) ({' '.join(pts)} : A)"
    args = clauses + rules + [f"(h{i} : {f})" for i, f in enumerate(facts)]
    return head + "\n    " + "\n    ".join(args) + f" : {goal} := by"


def examples(train):
    for family in ("path", "mark") if train else ("path", "mark", "fork", "reverse"):
        for i in range(TRAIN // 2) if train else range(10000, 10000 + N):
            yield family, statement(family, i)


def block(src, proof):
    if not proof:
        raise ValueError("Empty proof")
    return (
        src + "\n" + "\n".join("  " + line for line in proof) + "\n#print axioms " + src.split()[1] + "\n\n"
    )


def teachers():
    for family, src in examples(True):
        g = compile_prefix(src)
        order = plan(g)
        if not order:
            raise ValueError(src)
        yield family, src, g, order


def training_source():
    return "import Init\nset_option linter.unusedVariables false\n\n" + "".join(
        block(src, render(g, order)) for _, src, g, order in teachers()
    )


def require_check(folder, stem, src):
    data = json.loads((folder / (stem + ".check.json")).read_bytes())
    names = re.findall(r"^theorem (\w+) ", src, re.MULTILINE)
    if (
        data.get("sha256") != digest(src)
        or not names
        or data.get("axiom_free") != names
        or len(names) != len(set(names))
        or (folder / (stem + ".lean")).read_bytes() != src.encode()
    ):
        raise ValueError("Missing or mismatched compiler receipt")
    return data


def check(folder, stem, lake):
    path = (folder / (stem + ".lean")).resolve()
    src = path.read_bytes().decode()
    if re.search(r"\b(?:admit|sorry|axiom|native_decide|unsafe|run_cmd)\b", src):
        raise ValueError("Unexpected declaration")

    def run(*args):
        p = subprocess.run(
            [str(lake), "env", "lean", *args], capture_output=True, check=False, encoding="utf8", timeout=360
        )
        if p.returncode or p.stderr:
            raise RuntimeError((p.stderr + p.stdout)[:1500])
        return p.stdout.strip()

    log = run(str(path))
    names = re.findall(r"^theorem (\w+) ", src, re.MULTILINE)
    if not names or sorted(log.splitlines()) != sorted(f"'{n}' does not depend on any axioms" for n in names):
        raise ValueError("Unexpected Lean diagnostics: " + log[:500])
    if path.read_bytes() != src.encode():
        raise ValueError("Source changed during compilation")
    out = {"lean": run("--version"), "sha256": digest(src), "axiom_free": names, "stdout": log}
    save(folder / (stem + ".check.json"), out)
    print(out["lean"], len(names), out["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate or check trusted local procedural data")
    p.add_argument("folder", type=Path)
    p.add_argument("stage", choices=["prepare", "train", "eval"])
    p.add_argument("--lake", type=Path, default=Path.home() / ".elan/bin/lake")
    a = p.parse_args()
    if a.stage == "prepare":
        a.folder.mkdir(exist_ok=False, parents=True)
        save(
            a.folder / "settings.json",
            {"seed": SEED, "train": TRAIN, "per_family": N, "budget": BUDGET, "modes": MODES},
        )
        (a.folder / "train.lean").write_bytes(training_source().encode())
        print("teacher programs", TRAIN)
    else:
        check(a.folder, a.stage, a.lake)
