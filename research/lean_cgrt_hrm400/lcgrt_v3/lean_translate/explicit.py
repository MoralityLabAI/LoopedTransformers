"""Additional development check of typed directions on different wording."""

import asyncio
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_profile.api import identity

from .audit import check_data, emit, outcome
from .diagnostic import prompts_for, resolve
from .fit import Rankers
from .lexicon import BASE, ORDERS, samples
from .proofs import statements, typed
from .routing import cards, interpret, rank, slots
from .service import client


def tasks():
    prior = {text for r in check_data() for text, _ in slots(r["input"])} | set(dict(samples(False)))
    rows = [json.loads(s) for s in (BASE / "explicit.jsonl").read_text().splitlines()]
    if len(rows) != 16 or len({r["id"] for r in rows}) != 16:
        raise ValueError("Manifest changed")
    for r in rows:
        q = r["input"]
        if any(t in prior if k is not None else t not in ORDERS for t, k in slots(q)):
            raise ValueError("Repeated phrase or missing explicit order")
    return rows


def stage(q, kind, models):
    labels = [
        text if k is None else choices[0]
        for (text, k), choices in zip(slots(q), rank(q, models, kind), strict=True)
    ]
    return labels


async def collect(root):
    prompts = {}
    async with client(root) as session:
        for t in tasks():
            r = await session.call_tool("isolate", arguments={"question": t["input"]})
            if r.isError:
                raise ValueError(r.content)
            prompts.update(r.structuredContent["prompts"])
    return prompts


def fingerprint():
    return sha256((BASE / "explicit.jsonl").read_bytes()).hexdigest()


def run(root, exe, model):
    from lcgrt_v3.lean_mesh.director import local_model

    pending = asyncio.run(collect(root))
    print(fingerprint(), len(pending), "slots", flush=True)
    with (
        (root / "explicit.jsonl").open("x", encoding="utf8") as out,
        local_model(exe, model, root / "explicit.log") as generate,
    ):
        for i, (slot, pair) in enumerate(sorted(pending.items())):
            for index in (i % 2, 1 - i % 2):
                start = perf_counter()
                r = generate(pair[index])
                print(
                    json.dumps(
                        {
                            "slot": slot,
                            "index": index,
                            "seconds": perf_counter() - start,
                            "model": model.name,
                            "prompt": pair[index],
                            "usage": r["usage"],
                            "raw": r["choices"][0]["message"]["content"],
                            "manifest": fingerprint(),
                        }
                    ),
                    file=out,
                    flush=True,
                )


def replay(root):
    models = Rankers(root)
    transcript = [json.loads(s) for s in (root / "explicit.jsonl").read_text(encoding="utf8").splitlines()]
    prompt_map = {}
    for t in tasks():
        q = t["input"]
        prompt_map.update(prompts_for(q, cards(q, models)))
    plan = [
        (slot, j, pair[j])
        for i, (slot, pair) in enumerate(sorted(prompt_map.items()))
        for j in (i % 2, 1 - i % 2)
    ]
    if [(r["slot"], r["index"], r["prompt"]) for r in transcript] != plan or any(
        r["manifest"] != fingerprint() for r in transcript
    ):
        raise ValueError("Invalid explicit-order transcript")
    replies = {(r["slot"], r["index"]): r["raw"] for r in transcript}
    responses = {s: [replies[s, 0], replies[s, 1]] for s in prompt_map}
    rows = []
    requests = []
    bindings = set()
    for t in tasks():
        q = t["input"]
        labels = {name: stage(q, name, models) for name in ("nearest", "linear", "single", "double")}
        labels["isolated"], flags = resolve(q, cards(q, models), responses)
        t["truth"] = identity(*t["expected"])["equal"]
        results = {name: outcome(interpret(q, b), t) for name, b in labels.items()}
        for b in labels.values():
            bindings.update(typed(q, b))
        for request in [t["expected"], *(z["request"] for z in results.values())]:
            if request not in requests:
                requests.append(request)
        rows.append(t | {"flags": flags, "runs": results})
    totals = {}
    for name in rows[0]["runs"]:
        res = [r["runs"][name] for r in rows]
        totals[name] = {
            "exact": sum(z["exact"] for z in res),
            "same": sum(z["same"] for z in res),
            "both": sum(a["exact"] and b["exact"] for a, b in zip(res[::2], res[1::2], strict=True)),
        }
    kept = [t for t in rows if not t["flags"]]
    totals["unflagged"] = {"n": len(kept), "exact": sum(t["runs"]["isolated"]["exact"] for t in kept)}
    totals["signed"] = len(requests)
    totals["typed_sides"] = len(bindings)
    totals["calls"] = len(transcript)
    totals["seconds"] = round(sum(r["seconds"] for r in transcript), 5)
    for key in ("prompt_tokens", "completion_tokens"):
        totals[key] = sum(r["usage"][key] for r in transcript)
    emit(root / "Explicit.lean", statements(requests, sorted(bindings)))
    emit(root / "explicit_cases.jsonl", "".join(json.dumps(t) + "\n" for t in rows))
    emit(root / "explicit_report.json", json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        replay(Path(sys.argv[1]))
    else:
        run(*map(Path, sys.argv[1:]))
