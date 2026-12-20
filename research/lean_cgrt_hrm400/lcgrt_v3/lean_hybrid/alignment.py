"""Propose instance applications and simplifying equalities from ranked premises."""

import re

from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

BINDING = re.compile(r"\[([\w.]+) ([\w().{}' ]+)\]")
DIRECT = re.compile(r"(?:^|, )([\w.]+)(?: [\w']+){1,5} → ([^→]+)$")
BLOCK = re.compile(
    r"\b(?:by|do|let|where|run_tac|run_cmd|elab|sorryAx|admit|unsafe|implemented_by|import|open|set_option|syntax|native_decide)\b"
)
OPERATORS = set("•⊤⊥*+^/∩∪∅∘⁻↑⇑↥")


def propose(header, items):
    text = " ".join(header.split())
    assumptions = {
        m[1]: m[0][1:-1]
        for m in BINDING.finditer(text)
        if len(m[0]) <= 192 and SAFE.fullmatch(m[1]) and not BLOCK.search(m[0])
    }
    roots = set(re.findall(r"\b([A-Za-z_][\w']*)\.", text))
    shortlist = [
        (i + 1, e)
        for i, e in enumerate(items[:32])
        if SAFE.fullmatch(e["name"]) and not BLOCK.search(e["name"])
    ]
    output = []
    for rank, e in shortlist:
        match = DIRECT.search(e["signature"])
        if not match or match[1] not in assumptions:
            continue
        source = assumptions[match[1]]
        extra = (set(match[2]) & OPERATORS) - set(text)
        rewrites = []
        for pos, rule in shortlist:
            if rule["name"].split(".")[0] not in roots or rule["name"] == e["name"]:
                continue
            lhs, sep, rhs = rule["signature"].rsplit(", ", 1)[-1].partition(" = ")
            if sep and (set(lhs) - set(rhs)) & extra:
                rewrites.append((pos, rule["name"]))
            if len(rewrites) >= 4:
                break
        suffix = f" using {e['name']} (inferInstance : {source})"
        step = "simpa" + (" only [" + ", ".join(n for _, n in rewrites) + "]" if rewrites else "") + suffix
        if len(step) <= 480 and not AntiCheatFilter.violation(step) and not BLOCK.search(step):
            output.append(
                {
                    "instance": source,
                    "theorem": e["name"],
                    "rank": rank,
                    "rewrites": [{"rank": i, "name": n} for i, n in rewrites],
                    "tactic": step,
                }
            )
        if len(output) >= 3:
            break
    return output
