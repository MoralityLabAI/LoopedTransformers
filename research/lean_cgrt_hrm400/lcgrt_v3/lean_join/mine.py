"""Construct existential goals from Mathlib statement types with shared argument expressions."""

import argparse
import itertools
import re
from collections import defaultdict
from pathlib import Path

from lcgrt_v3.lean_focus.kernel import digest, write
from lcgrt_v3.lean_hybrid.retrieve import rows


def split(sig):
    if not sig.startswith("∀ "):
        return None
    depth = 0
    for i, c in enumerate(sig):
        if c in "({[⟨":
            depth += 1
        if c in ")}]⟩":
            depth -= 1
        if depth < 0:
            return None
        if c == "," and depth == 0:
            return sig[2:i].strip(), sig[i + 1 :].strip()
    return None


def parts(body):
    stack = []
    for i, c in enumerate(body):
        if c == "(":
            stack.append(i)
        elif c == ")" and stack:
            term = body[stack.pop() : i + 1]
            if (
                4 < len(term) <= 64
                and " " in term
                and not any(
                    x in term
                    for x in [
                        "↔",
                        "→",
                        "=",
                        "∀",
                        "∃",
                        "≤",
                        "∈",
                        "⊆",
                        ":",
                        ",",
                        "fun ",
                        "≠",
                        "<",
                        ">",
                        "∧",
                        "∨",
                    ]
                )
            ):
                yield term


def safe(s):
    return not any(
        x in s
        for x in [
            "#",
            ";",
            chr(96),
            "--",
            "/-",
            "-/",
            '"',
            "\\",
            "«",
            "»",
            "✝",
            "?",
            "⊢",
            ":=",
            "\n",
            "taskWitness",
        ]
    ) and not re.search(
        r"\b(by|do|run_cmd|example|where|end|theorem|axiom|sorry|admit|exact|unsafe|import|set_option|let|macro|open|namespace|def)\b",
        s,
    )


def generate(types):
    pool = defaultdict(list)
    for n, m, sig in rows(types):
        if len(sig) > 430 or not safe(sig):
            continue
        pair = split(sig)
        if pair is None:
            continue
        pre, body = pair
        if (
            any(s in body for s in ["∀", "∃", "↔", "→", "∧", "∨", "fun ", "⨆", "⨅", "∑", "∏", "| "])
            or len(body) > 130
        ):
            continue
        for t in sorted(set(parts(body))):
            if t in pre:
                continue
            pool[(m, pre, t)].append((n, body))
    seen = set()
    for (m, pre, t), entries in pool.items():
        for (n, a), (k, b) in itertools.combinations(entries, 2):
            if a == b or a in b or b in a:
                continue
            fields = [v.replace(t, "taskWitness") for v in (a, b)]
            if digest([m, n, k])[0] in "01234567":
                fields.reverse()
            header = pre + " : ∃ taskWitness, (" + fields[0] + ") ∧ (" + fields[1] + ")"
            if header in seen:
                continue
            seen.add(header)
            yield {"key": digest(header)[:16], "module": m, "header": header, "parents": [n, k], "hidden": t}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    root = ap.parse_args().root
    data = list(generate(root / "printable.jsonl"))
    print(len(data), len({x["module"] for x in data}))
    write(root / "join" / "pool.json", data)
