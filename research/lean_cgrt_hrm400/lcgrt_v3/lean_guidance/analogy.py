"""Adapt bounded tactic sequences from strictly earlier sibling theorems."""

import re
from dataclasses import asdict, dataclass

from lcgrt_v3.lean_mesh.context import rs
from lcgrt_v3.lean_mesh.policy import size
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

PAIR = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
ATOM = re.compile(r"(?:\w[\w'.]*|[0-9]+)$")
DENY = re.compile(
    r"\b(?:by|do|where|unsafe|sorryAx|run_cmd|run_tac|run_elab|of_decide_true|implemented_by|macro|elab|attribute|import|set_option|open|command|syntax)\b"
)
ALLOWED = re.compile(
    r"(?:change|rw|rwa|simp|simp only|simp_all|have|exact|apply|unfold|ext|intro|refine|simpa|constructor|rfl|assumption|ring)(?: [\w' .,_:()[\]{}=←→⟨⟩?+*^≥≤<>∈-]+)?"
)


@dataclass(frozen=True)
class Sketch:
    predecessor: str
    line: int
    rule: str
    replacements: dict
    tactics: list


def allowed(t):
    return bool(
        len(t) <= 480
        and ALLOWED.fullmatch(t)
        and "--" not in t
        and not DENY.search(t)
        and not AntiCheatFilter.violation(t)
    )


def parts(s):
    """Split a flat equality application without breaking bracketed terms."""
    stack = []
    tokens = []
    buf = ""
    for c in s:
        if c in PAIR:
            stack.append(PAIR[c])
        elif c in PAIR.values() and (not stack or stack.pop() != c):
            return []
        if c.isspace() and not stack:
            if buf:
                tokens.append(buf)
            buf = ""
        else:
            buf += c
    if stack:
        return []
    if buf:
        tokens.append(buf)
    return tokens


def conclusion(header):
    tokens = parts(header.removesuffix(":= by").strip())
    if ":" not in tokens:
        return []
    return tokens[len(tokens) - tokens[::-1].index(":") :]


def align(source, target):
    """Simultaneous substitution of simple arguments in equalities with matching heads."""
    a = conclusion(source.strip())
    b = conclusion(target.strip())
    if len(a) != len(b) or "=" not in a or "=" not in b or a.index("=") != b.index("=") or a[0] != b[0]:
        return {}
    eq = a.index("=")
    if eq < 2 or len(a) <= eq + 1 or a[eq + 1] != b[eq + 1]:
        return {}
    names = {}
    for i, (x, y) in enumerate(zip(a, b)):
        if i in (0, eq, eq + 1):
            continue
        if x in names and names[x] != y:
            return {}
        if x != y and not all(ATOM.fullmatch(v) or (v.startswith("(") and v.endswith(")")) for v in (x, y)):
            return {}
        names[x] = y
    return {x: y for x, y in names.items() if x != y}


def replace_args(tac, mapping):
    # Replace longer composites before variables, preserving named argument labels.
    rules = dict(mapping)
    for k, v in mapping.items():
        if k.startswith("(") and k.endswith(")") and len(parts(k[1:-1])) > 1:
            rules[k[1:-1]] = v
    pattern = (
        r"(?<![\w'.])(?:"
        + "|".join(map(re.escape, sorted(rules, key=len, reverse=True)))
        + r")(?![\w'.]|\s*:=)"
    )
    return re.sub(pattern, lambda m: rules[m[0]], tac)


def linearize(blocks):
    """For a typed intermediate fact try direct elaboration of its final evidence."""
    result = []
    for block in blocks:
        lines = [s.strip() for s in block.splitlines() if s.strip()]
        if not lines:
            return []
        if (
            len(lines) > 1
            and lines[0].startswith("have ")
            and lines[0].endswith(":= by")
            and lines[-1].startswith("exact ")
        ):
            t = lines[0][:-2] + lines[-1][6:]
        elif len(lines) == 1:
            t = lines[0]
        else:
            return []
        if not allowed(t):
            return []
        result.append(t)
    return result


def propose(problem, limit=3, byte_limit=3000):
    before = "\n".join(problem.prefix.splitlines()[: problem.line - 1])
    targets = rs.extract_tactic_theorems_from_source(problem.path, before)
    output = []
    seen = set()
    name = problem.name.split(".")[-1]
    stem, _, new = name.rpartition("_")
    for item in reversed(targets):
        if item.line >= problem.line:
            continue
        previous = item.decl_name.split(".")[-1]
        old_stem, _, old = previous.rpartition("_")
        steps = linearize(item.ground_truth_tactics)
        if not steps or len(steps) > 6:
            continue
        options = []
        if old_stem and old_stem == stem and new and old != new:
            pattern = "_" + re.escape(old) + r"\b"
            options.append(("suffix", {"_" + old: "_" + new}, [re.sub(pattern, "_" + new, t) for t in steps]))
        header = "\n".join(item.prefix_code.splitlines()[item.line - 1 :])
        mapping = align(header, problem.header)
        if mapping:
            options.append(("arguments", mapping, [replace_args(t, mapping) for t in steps]))
        for rule, substitutions, tactics in options:
            if tuple(tactics) in seen or tactics == steps or not all(allowed(t) for t in tactics):
                continue
            candidate = asdict(Sketch(item.decl_name, item.line, rule, substitutions, tactics))
            if size([*output, candidate]) <= byte_limit:
                seen.add(tuple(tactics))
                output.append(candidate)
                if len(output) == limit:
                    return output
    return output
