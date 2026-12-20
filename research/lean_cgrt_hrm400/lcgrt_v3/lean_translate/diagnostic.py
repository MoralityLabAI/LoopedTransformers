"""Post-readout diagnostics. Reverse the controls and isolate unresolved slots."""

import json
import sys
from pathlib import Path
from time import perf_counter

from .lexicon import ORDERS, PHRASES
from .routing import TITLES, admissible, slots
from .trial import prompt, protocol, questions

RESOLVE = (
    "Choose the precise meaning of one phrase about set operations. Reply only with the single "
    "capital letter of the correct choice. Preserve all operators, even if two actions are "
    "mathematically equivalent. An exterior is the interior of the complement. An open core "
    "means interior. A closed hull means closure. Regular open means interior of closure. "
    "Regular closed means closure of interior. Negate means complement."
)


def longest(text, k):
    """Longest unique training alias appearing literally, restricted to the type."""
    options = ORDERS if k is None else PHRASES
    matches = [
        (len(a.split()), name)
        for name in admissible(k)
        for a in options[name].split("|")
        if f" {a} " in f" {text} "
    ]
    winners = {name for length, name in matches if length == max(matches)[0]}
    return next(iter(winners)) if len(winners) == 1 else None


def key(text, k):
    return ("order" if k is None else "level" if k else "set") + ":" + text


def unresolved(q, pairs, *, exhaustive=False):
    for (text, k), pair in zip(slots(q), pairs, strict=True):
        if k is None and text in ORDERS:
            continue
        if exhaustive or longest(text, k) != pair[0]:
            yield key(text, k), sorted(admissible(k))


def isolated(slot, options):
    group, text = slot.split(":", 1)
    kind = {
        "order": "Reading order of a list",
        "level": "Operation at a fixed level",
        "set": "Operation on a set",
    }[group]
    content = f'{kind}: "{text}"\n' + "\n".join(f"{chr(65 + i)}) {TITLES[a]}" for i, a in enumerate(options))
    return [{"role": "system", "content": RESOLVE}, {"role": "user", "content": content}]


def chosen(raw, options):
    if not isinstance(raw, str) or len(raw.strip()) != 1:
        return None
    i = ord(raw.strip()) - 65
    return options[i] if 0 <= i < len(options) else None


def prompts_for(q, pairs, *, exhaustive=False):
    """Ask both orientations when selectors disagree or an exhaustive review was requested."""
    return {
        slot: [isolated(slot, options), isolated(slot, options[::-1])]
        for slot, options in unresolved(q, pairs, exhaustive=exhaustive)
    }


def resolve(q, pairs, responses, *, exhaustive=False):
    """Use stable isolated choices, flag every unstable choice and retain the soft rank as fallback."""
    proposed = []
    disputed = []
    for (text, k), pair in zip(slots(q), pairs, strict=True):
        if k is None and text in ORDERS:
            proposed.append(text)
            continue
        slot = key(text, k)
        label = pair[0]
        if exhaustive or longest(text, k) != label:
            options = sorted(admissible(k))
            raw = responses.get(slot)
            if not isinstance(raw, list) or len(raw) != 2:
                raise ValueError("Expected two replies per unresolved slot")
            a, b = chosen(raw[0], options), chosen(raw[1], options[::-1])
            if a is not None and a == b:
                label = a
            else:
                disputed.append(slot)
        proposed.append(label)
    return proposed, disputed


def plan(root):
    records = [json.loads(s) for s in (root / "trial.jsonl").read_text(encoding="utf8").splitlines()]
    original = {r["id"]: r["pairs"] for r in records if r["arm"] == "double"}
    pending = {}
    for t in questions():
        pairs = original[t["id"]]
        yield t["id"], "reverse", prompt(t["input"], [p[::-1] for p in pairs])
        pending.update(unresolved(t["input"], pairs))
    for i, (slot, options) in enumerate(sorted(pending.items())):
        for invert in (i % 2, 1 - i % 2):
            yield (
                slot,
                "backward" if invert else "forward",
                isolated(slot, options[::-1] if invert else options),
            )


def run(root, exe, model):
    from lcgrt_v3.lean_mesh.director import local_model

    prompts = list(plan(root))
    print("New diagnostic calls", len(prompts), flush=True)
    p = protocol()
    with (
        (root / "diagnostic.jsonl").open("x", encoding="utf8") as out,
        local_model(exe, model, root / "diagnostic.log") as generate,
    ):
        for i, (item, arm, msg) in enumerate(prompts):
            start = perf_counter()
            r = generate(msg)
            elapsed = perf_counter() - start
            print(
                json.dumps(
                    {
                        "model": model.name,
                        "protocol": p,
                        "id": item,
                        "arm": arm,
                        "prompt": msg,
                        "raw": r["choices"][0]["message"]["content"],
                        "usage": r["usage"],
                        "seconds": elapsed,
                    }
                ),
                file=out,
                flush=True,
            )
            if (i + 1) % 20 == 0:
                print(i + 1, flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
