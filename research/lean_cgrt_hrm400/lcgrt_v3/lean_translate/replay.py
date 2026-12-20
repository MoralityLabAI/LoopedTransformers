"""Separate, post-hoc option sensitivity and isolated-phrase experiments."""

import json
import sys
from pathlib import Path

from .audit import audit, check_data, emit, outcome
from .diagnostic import longest, plan, resolve, unresolved
from .proofs import statements, typed
from .routing import interpret, select, slots
from .trial import protocol


def load(root, stem):
    return [json.loads(s) for s in (root / (stem + ".jsonl")).read_text(encoding="utf8").splitlines()]


def replay(root):
    audit(root)
    original = {r["id"]: r for r in load(root, "trial") if r["arm"] == "double"}
    experiment = load(root, "diagnostic")
    p = protocol()
    raw = {}
    for r, (item, arm, msg) in zip(experiment, plan(root), strict=True):
        if (r["id"], r["arm"], r["prompt"], r["protocol"]) != (item, arm, msg, p):
            raise ValueError("Changed diagnostic")
        raw[item, arm] = r["raw"]
    rows = []
    requests = []
    bindings = set()
    offered = stable = first = second = missing = 0
    seen = set()
    rejected = set()
    for t in check_data():
        q = t["input"]
        identifier = t["id"]
        pairs = original[identifier]["pairs"]
        swapped = [p[::-1] for p in pairs]
        forward = "".join(original[identifier]["raw"].split())
        reverse = "".join(raw[identifier, "reverse"].split())
        rev = select(q, swapped, reverse)
        offered += len(pairs)
        first += forward.count("1")
        if rev:
            second += reverse.count("1")
            stable += sum(a != b for a, b in zip(forward, reverse, strict=True))
        else:
            missing += len(pairs)
        pending = dict(unresolved(q, pairs))
        seen.update(pending)
        responses = {s: [raw[s, "forward"], raw[s, "backward"]] for s in pending}
        picked, flags = resolve(q, pairs, responses)
        rejected.update(flags)
        literal = [longest(text, k) or pair[0] for (text, k), pair in zip(slots(q), pairs, strict=True)]
        choices = {
            "literal_else_double": literal,
            "isolated": picked,
            "reverse": [pair[int(i) - 1] for pair, i in zip(swapped, reverse, strict=True)] if rev else None,
        }
        results = {}
        for name, labels in choices.items():
            pred = None
            if labels:
                pred = interpret(q, labels)
                bindings.update(typed(q, labels))
                if pred not in requests:
                    requests.append(pred)
            results[name] = outcome(pred, t) | {"labels": labels}
        rows.append({"id": identifier, "flags": flags, "results": results})
    report = {
        "slots": offered,
        "original_first": first,
        "reversed_first": second,
        "order_stable": stable,
        "unparsed_reversed_slots": missing,
        "unresolved_unique": len(seen),
        "unstable_unique": len(rejected),
        "signed": len(requests),
        "typed_sides": len(bindings),
    }
    for group in ("reverse", "isolated"):
        subset = [r for r in experiment if (r["arm"] == "reverse") == (group == "reverse")]
        report[group + "_usage"] = {
            "calls": len(subset),
            "seconds": round(sum(r["seconds"] for r in subset), 5),
            **{k: sum(r["usage"][k] for r in subset) for k in ("prompt_tokens", "completion_tokens")},
        }
    for name in rows[0]["results"]:
        res = [r["results"][name] for r in rows]
        report[name] = {k: sum(x[k] for x in res) for k in ("exact", "valid", "same")}
        report[name]["both"] = sum(
            a["exact"] and b["exact"] for a, b in zip(res[::2], res[1::2], strict=True)
        )
    kept = [t for t in rows if not t["flags"]]
    report["unflagged"] = {"n": len(kept), "exact": sum(t["results"]["isolated"]["exact"] for t in kept)}
    emit(root / "Diagnostic.lean", statements(requests, sorted(bindings)))
    emit(root / "retry_cases.jsonl", "".join(json.dumps(t) + "\n" for t in rows))
    emit(root / "sensitivity.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
