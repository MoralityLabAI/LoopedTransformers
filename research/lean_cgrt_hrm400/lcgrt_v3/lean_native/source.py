"""Generate Lean from trusted local declarations and untrusted numeric paths."""

import json
import re

from lcgrt_v3.lean_order.graph import Task, replay

HEADER = """import NativeAudit

open Race.Native
namespace NativeTrial
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000
"""
FOOT = "end NativeTrial\n"


def probe(goals, refs):
    out = [HEADER, "set_option linter.unusedTactic false\n"]
    for i, g in enumerate(goals):
        if g.name in refs:
            out.append(
                f"def spec{i} : Prop := ∀ {g.binders}, {g.conclusion}\n#mesh_check spec{i} against {g.name}\n"
            )
        out.append(
            f"example {g.binders} : True := by\n  mesh_query ({g.system}) {g.levels} => {g.conclusion}\n  trivial\n"
        )
    return "\n".join(out) + FOOT


def parse(log, goals, refs):
    rows = log.splitlines()
    panel = []
    for i, g in enumerate(goals):
        if g.name in refs and (not rows or rows.pop(0) != f"MATCH NativeTrial.spec{i} {g.name} reused=false"):
            raise ValueError(f"Mismatch for {g.name}")
        if not rows or not rows[0].startswith("MESH "):
            raise ValueError(f"Missing query for {g.name}")
        panel.append([Task.read(t) for t in json.loads(rows.pop(0)[5:])])
    if rows:
        raise ValueError("Unexpected Lean output")
    return panel


def theorem(g, tasks, paths, tag, refs):
    if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", tag):
        raise ValueError("Invalid identifier")
    for t, path in zip(tasks, paths, strict=True):
        replay(t, path)
    data = json.dumps(paths, separators=(",", ":"))
    if not re.fullmatch(r"[\[\]0-9,\-]+", data):
        raise ValueError("Only numeric paths can be embedded")
    check = f"#mesh_check {tag} against {g.name}\n" if g.name in refs else ""
    return (
        f'theorem {tag} {g.binders} : {g.conclusion} := by\n  mesh_path ({g.system}) {g.levels} "{data}"\n#print axioms {tag}\n'
        + check
    )
