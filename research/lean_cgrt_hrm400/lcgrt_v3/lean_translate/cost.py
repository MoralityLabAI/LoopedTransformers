"""Retrospective matched-prompt cost controls on the explicit-order questions."""

import json
import sys
from pathlib import Path
from time import perf_counter

from .audit import emit, outcome
from .diagnostic import chosen, isolated, key, longest
from .explicit import fingerprint, stage, tasks
from .fit import Rankers
from .proofs import statements, typed
from .routing import admissible, interpret, slots


def inventory():
    return {
        key(text, k): sorted(admissible(k)) for t in tasks() for text, k in slots(t["input"]) if k is not None
    }


def load(root, name):
    return [json.loads(t) for t in (root / (name + ".jsonl")).read_text(encoding="utf8").splitlines()]


def supplement(root, exe, model):
    from lcgrt_v3.lean_mesh.director import local_model

    prior = {r["slot"] for r in load(root, "explicit")}
    extra = sorted(set(inventory()) - prior)
    with (
        (root / "extra.jsonl").open("x", encoding="utf8") as out,
        local_model(exe, model, root / "extra.log") as generate,
    ):
        for i, s in enumerate(extra):
            opts = inventory()[s]
            for j in (i % 2, 1 - i % 2):
                msg = isolated(s, opts[::-1] if j else opts)
                start = perf_counter()
                r = generate(msg)
                print(
                    json.dumps(
                        {
                            "slot": s,
                            "index": j,
                            "seconds": perf_counter() - start,
                            "model": model.name,
                            "prompt": msg,
                            "usage": r["usage"],
                            "raw": r["choices"][0]["message"]["content"],
                            "manifest": fingerprint(),
                        }
                    ),
                    file=out,
                    flush=True,
                )
    print(len(extra), "additional slot pairs")


def resolve_all(root):
    records = load(root, "explicit") + load(root, "extra")
    data = {(r["slot"], r["index"]): r for r in records}
    if (
        len(records) != 2 * len(inventory())
        or len(data) != len(records)
        or len({r["model"] for r in records}) != 1
    ):
        raise ValueError("Inconsistent coverage")
    major = {}
    for slot, opts in inventory().items():
        picks = []
        for j, order in enumerate((opts, opts[::-1])):
            r = data[slot, j]
            if r["prompt"] != isolated(slot, order) or r["manifest"] != fingerprint():
                raise ValueError("Wrong options")
            picks.append(chosen(r["raw"], order))
        major[slot] = picks[0] if picks[0] == picks[1] else None
    return major, records


def controls(root):
    major, records = resolve_all(root)
    models = Rankers(root)
    result = {}
    previous = load(root, "explicit_cases")
    requests = []
    bindings = set()
    for name in ("double", "single", "nearest", "linear", "literal", "all"):
        invoked = set()
        rows = []
        for t, old in zip(tasks(), previous, strict=True):
            labels = stage(t["input"], name if name not in ("all", "literal") else "double", models)
            flags = []
            for i, (text, k) in enumerate(slots(t["input"])):
                if k is None:
                    continue
                hit = longest(text, k)
                if name == "literal" and hit:
                    labels[i] = hit
                if name != "all" and hit == labels[i]:
                    continue
                slot = key(text, k)
                invoked.add(slot)
                if major[slot] is None:
                    flags.append(slot)
                else:
                    labels[i] = major[slot]
            q = interpret(t["input"], labels)
            if q not in requests:
                requests.append(q)
            bindings.update(typed(t["input"], labels))
            t["truth"] = old["truth"]
            o = outcome(q, t)
            if name == "double" and (o != old["runs"]["isolated"] or flags != old["flags"]):
                raise ValueError("Cannot reproduce the live route")
            rows.append({"id": t["id"], "flags": flags, **o})
        usage = [r for r in records if r["slot"] in invoked]
        result[name] = {
            "calls": len(usage),
            "tokens": sum(r["usage"]["total_tokens"] for r in usage),
            "exact": sum(r["exact"] for r in rows),
            "flagged": sum(bool(r["flags"]) for r in rows),
            "unflagged_exact": sum(r["exact"] and not r["flags"] for r in rows),
            "cases": rows,
        }
    emit(root / "Costs.lean", statements(requests, sorted(bindings)))
    emit(root / "costs.json", json.dumps(result, indent=2) + "\n")
    print(len(requests), len(bindings))
    print({k: {f: v for f, v in d.items() if f != "cases"} for k, d in result.items()})


if __name__ == "__main__":
    if len(sys.argv) == 2:
        controls(Path(sys.argv[1]))
    else:
        supplement(*map(Path, sys.argv[1:]))
