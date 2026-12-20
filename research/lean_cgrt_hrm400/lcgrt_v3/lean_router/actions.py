"""Fixed proof templates for trusted files. All hint identifiers are reconstructed locally."""

import argparse
import json
import re
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest
from lcgrt_v3.lean_hybrid.recover import sliced
from lcgrt_v3.lean_hybrid.retrieve import terms
from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .collect import load

BASIC = {
    "simp": "simp_all",
    "grind": "grind",
    "aesop": "aesop",
    "rfl": "rfl",
    "elim": "solve_by_elim",
    "ext": "ext <;> simp_all",
    "ring": "ring",
    "omega": "omega",
    "continuity": "fun_prop",
}
MODES = (*BASIC, "unfold", "local", "local_grind", "typed", "typed_elim", "blend")
LOCAL = re.compile(r"^(?:noncomputable\s+)?(abbrev|def|theorem|lemma)\s+([\w'.]+)\s+([^\n]*)", re.MULTILINE)
WORD = re.compile(r"[\w.']+")


def context(p):
    if not p.prefix.startswith("import Mathlib\n") or not p.prefix.rstrip().endswith(p.header.rstrip()):
        raise ValueError("Unexpected import or header")
    return p.prefix.rstrip()[: -len(p.header.rstrip())].removeprefix("import Mathlib\n")


def locals_for(p):
    header = p.header.split(p.name, 1)[-1]
    tokens = set(WORD.findall(header))
    goal = terms(header)
    defs = []
    priors = []
    for i, m in enumerate(LOCAL.finditer(context(p))):
        kind, name, statement = m.groups()
        if not SAFE.fullmatch(name) or name == p.name or name.startswith("_root_."):
            continue
        if kind in ("abbrev", "def"):
            if name in tokens:
                defs.append(name)
        else:
            words = terms(name + " " + statement.split(":=")[0])
            similarity = len(words & goal) / max(1, len(words | goal))
            if similarity > 0:
                priors.append((similarity, i, name))
    return list(dict.fromkeys(reversed(defs)))[:3], [n for _, _, n in sorted(priors, reverse=True)[:3]]


def scripts(p, packet):
    defs, local = locals_for(p)
    external = [i["name"] for i in packet if SAFE.fullmatch(i["name"]) and i["name"] != p.name][:3]
    actions = dict(BASIC)
    for key, verb, hints in [
        ("unfold", "simp_all", defs),
        ("local", "simp_all", local),
        ("local_grind", "grind", local),
        ("typed", "simp_all", external),
        ("typed_elim", "solve_by_elim", external),
        ("blend", "simp_all", defs + local[:1] + external[:2]),
    ]:
        if hints:
            cmd = f"{verb} [{', '.join(dict.fromkeys(hints))}]"
            if cmd not in actions.values() and len(cmd) <= 320 and not AntiCheatFilter.violation(cmd):
                actions[key] = cmd
    return actions


def bind(row, key):
    payload = {k: v for k, v in row.items() if k != "key"}
    payload["key"] = key + "-" + digest(json.dumps(payload, sort_keys=True, ensure_ascii=False))
    return payload


def fix_scope(original):
    """A one-command modifier belongs to the upcoming theorem, including multiline binders."""
    source = original["context"]
    match = re.search(r"^(?:include|omit) [^\n]*(?:\n[ \t]+[^\n]*)*?\bin[ \t]*\n*\Z", source, re.MULTILINE)
    if not match:
        return original
    command = match[0]
    reduced = original["reduced"]
    if reduced and not reduced.endswith(command):
        raise ValueError("Context reduction lost a theorem modifier")
    revised = {
        "context": source[: match.start()],
        "reduced": reduced[: -len(command)] if reduced else None,
        "attempts": [command + t for t in original["attempts"]],
    }
    return bind(revised, original["key"].split("-")[0])


def request(p, packet, selected=None):
    actions = scripts(p, packet)
    if selected is not None:
        actions = {name: actions[name] for name in selected}
    reduced, _ = sliced(p)
    if context(p) == context(reduced):
        reduced = None
    attempts = []
    for script in actions.values():
        full = source_for(p, [script])
        before = "import Mathlib\n" + context(p)
        if not full.startswith(before):
            raise ValueError("Wrong compilation boundary")
        attempts.append(full[len(before) :])
    row = {"context": context(p), "reduced": context(reduced) if reduced else None, "attempts": attempts}
    return fix_scope(bind(row, p.key)), actions, reduced


def prepare(root, folder):
    with (folder / "cases.jsonl").open("x", encoding="utf8", newline="\n") as dest:
        for tag in ("train", "dev"):
            tasks = load(root, folder, tag)
            count = 0
            for p, packet in tasks:
                row, actions, _ = request(p, packet)
                print(json.dumps(row, ensure_ascii=False), file=dest)
                count += len(actions)
            print(tag, len(tasks), count, flush=True)
    split_jobs(folder)


def split_jobs(folder):
    n = len(json.loads((folder / "train.json").read_bytes()))
    entries = (folder / "cases.jsonl").read_bytes().splitlines(keepends=True)
    middle = (n + 1) // 2
    for i, part in enumerate([entries[:middle], entries[middle:n], entries[n:]]):
        with (folder / f"jobs{i}.jsonl").open("xb") as f:
            f.write(b"".join(part))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "folder"):
        parser.add_argument(key, type=Path)
    prepare(**vars(parser.parse_args()))
