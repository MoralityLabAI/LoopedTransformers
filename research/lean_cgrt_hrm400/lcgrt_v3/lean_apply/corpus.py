"""Extract argument supervision at direct applications in unsealed Lean development files."""

import re
from types import SimpleNamespace

from lcgrt_v3.lean_guidance.split import digest
from lcgrt_v3.lean_hybrid.corpus import path
from lcgrt_v3.lean_mesh.context import Problem, rs
from lcgrt_v3.lean_router.split import SIMPLE, assemble
from lcgrt_v3.lean_transfer.data import query
from lcgrt_v3.lean_transfer.specialize import IDENT, binders

DECL = re.compile(r"^(?:theorem|lemma) (\S+)\s.+?(?=^\S|\Z)", re.MULTILINE | re.DOTALL)
TOKEN = re.compile(r"[\w']+(?:\.[\w']+)*")
MAX_ARGS = 8


def boundary(text):
    """Conservatively keep only the first assignment outside brackets."""
    stack = []
    pairs = {"(": ")", "{": "}", "[": "]", "⦃": "⦄"}
    for i, char in enumerate(text[:1500]):
        if char in pairs:
            stack.append(pairs[char])
        elif char in pairs.values():
            if not stack or char != stack.pop():
                return None
        elif char == ":" and not stack and text[i : i + 2] == ":=":
            if re.search(r'--|/-|\b(?:where|let|by|have|do)\b|"|\x60', text[:i]):
                return None
            return i
    return None


def statements(files, modules, train, graph=None):
    for module in sorted(modules):
        code = files[path(module)]
        for match in DECL.finditer(code):
            chunk = match[0]
            n = boundary(chunk)
            if n is None or not SIMPLE.match(chunk):
                continue
            rhs = chunk[n + 2 :].strip()
            if not rhs:
                continue
            name = match[1]
            before = code[: match.start()]
            if before.rstrip().split("\n")[-1].startswith("@["):
                continue
            namespace = []
            for line in before.splitlines():
                if m := rs._NS_RE.match(line):
                    namespace.append(m[1])
                elif (m := rs._END_RE.match(line)) and namespace and m[1] == namespace[-1]:
                    namespace.pop()
            full = ".".join([*namespace, name]) if not name.startswith("_root_.") else name
            t = SimpleNamespace(
                task_id=digest(f"binding/{module}/{match.start()}/{full}")[:16],
                module=module,
                rel_path=path(module),
                decl_name=name,
                namespace=".".join(namespace),
                full_name=full,
                line=before.count("\n") + 1,
                imports=tuple(rs._IMP_RE.findall(code)),
                split="dev_train" if train else "dev_val",
                prefix_code=before + chunk[:n] + ":= by",
            )
            p = Problem.from_task(t)
            row = query(p)
            if not target_args(row) or len(target_args(row)) > 12 or not row["candidates"]:
                continue
            if graph is not None:
                p = assemble(t, graph[module], files)
                if row != query(p):
                    raise ValueError("Causal local context changed in reconstruction")
            yield p, row, rhs


def target_args(row):
    return binders(row["header"].split(row["name"], 1)[1])


def applications(row, body):
    """Mine identifier-only argument prefixes. Skip named arguments and projections."""
    variables = dict(target_args(row))
    local = {c["name"]: c for c in row["candidates"] if c["kind"] in ("lemma", "theorem")}
    seen = set()
    for m in TOKEN.finditer(body):
        name = m[0]
        if name not in local or name in seen or name in variables:
            continue
        c = local[name]
        expected = binders(c["signature"])
        if not 1 <= len(expected) <= MAX_ARGS:
            continue
        actual = []
        rest = body[m.end() :]
        for _ in expected:
            stripped = rest.lstrip()
            t = IDENT.match(stripped)
            if stripped == rest or not t or t[0] not in variables or stripped[t.end() :].startswith("."):
                break
            actual.append(t[0])
            rest = stripped[t.end() :]
        if len(actual) == len(expected):
            seen.add(name)
            yield c, actual
