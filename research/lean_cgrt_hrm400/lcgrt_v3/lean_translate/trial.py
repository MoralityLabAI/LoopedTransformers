"""Run one local model on three counterbalanced conditions. Do not import targets into prompts."""

import asyncio
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_profile.tasks import INSTRUCTION

from .lexicon import BASE
from .routing import TITLES

ARMS = ("direct", "nearest", "double")
DIRECT = INSTRUCTION + (
    " Both sides list a reading direction and then chunks. Direction affects chunk order only. "
    "Interior of complement is exterior. Regular open means interior of closure, regular closed "
    "means closure of interior. Closed hull means closure. Open core, open kernel and open part mean interior. "
    "A level applies to every operation in its chunk. Negate means complement."
)
RERANK = (
    "Translate segmented set operations. You choose between two readings per line. "
    "Read each SIDE independently. The order line governs whole chunks only. "
    "Closed hull is closure. Open core, open part and open kernel mean interior. "
    "Exterior is interior of complement. Regular open is interior of closure. "
    "Regular closed is closure of interior. Negate means complement. "
    "Output one digit per numbered line, 1 for the first option or 2 for the second. "
    "Do not reorder lines. If unsure choose 1. Output only the digit string, no other text."
)


def questions():
    return [json.loads(line) for line in (BASE / "questions.jsonl").read_text().splitlines()]


def protocol():
    return sha256(
        json.dumps(
            [
                ARMS,
                DIRECT,
                RERANK,
                TITLES,
                questions(),
                (BASE / "PLAN.md").read_text(encoding="utf8"),
                json.loads((BASE / "registration.json").read_text()),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()


def prompt(question, pairs):
    lines = [f"Levels: {question[0]}"]
    i = 0
    for side, parts in zip(("LEFT", "RIGHT"), question[1:], strict=True):
        lines.append(side)
        for j, phrase in enumerate(parts):
            line = f"{i + 1}. {'Order' if j == 0 else 'Chunk'}: {phrase}"
            if pairs is not None:
                a, b = pairs[i]
                line += f"  [1] {TITLES[a]}  [2] {TITLES[b]}"
            lines.append(line)
            i += 1
    if pairs is not None:
        lines.append(f"Return exactly {i} digits.")
    return [
        {"role": "system", "content": DIRECT if pairs is None else RERANK},
        {"role": "user", "content": "\n".join(lines)},
    ]


async def collect(root):
    from .service import client

    out = {}
    async with client(root) as session:
        for row in questions():
            for kind in ARMS[1:]:
                start = perf_counter()
                r = await session.call_tool("shortlist", arguments={"question": row["input"], "kind": kind})
                elapsed = perf_counter() - start
                if r.isError:
                    raise ValueError(r.content)
                out[row["id"], kind] = r.structuredContent["pairs"], elapsed
    return out


def run(root, exe, model):
    from lcgrt_v3.lean_mesh.director import local_model

    p = protocol()
    print("Protocol", p, flush=True)
    evidence = asyncio.run(collect(root))
    print(len(evidence), "MCP shortlists", flush=True)
    start = perf_counter()
    with (
        (root / "trial.jsonl").open("x", encoding="utf8") as stream,
        local_model(exe, model, root / "director.log") as generate,
    ):
        startup = perf_counter() - start
        for i, row in enumerate(questions()):
            shift = i % len(ARMS)
            for kind in ARMS[shift:] + ARMS[:shift]:
                pairs, seconds = evidence.get((row["id"], kind), (None, 0))
                msg = prompt(row["input"], pairs)
                start = perf_counter()
                r = generate(msg)
                elapsed = perf_counter() - start
                record = {
                    "id": row["id"],
                    "protocol": p,
                    "model": model.name,
                    "arm": kind,
                    "pairs": pairs,
                    "prompt": msg,
                    "usage": r["usage"],
                    "raw": r["choices"][0]["message"]["content"],
                    "startup": startup,
                    "seconds": elapsed,
                    "retrieval_seconds": seconds,
                }
                print(json.dumps(record), file=stream, flush=True)
            print(row["id"], "complete", flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
