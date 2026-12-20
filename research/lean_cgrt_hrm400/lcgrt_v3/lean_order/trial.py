"""Freeze generated development goals. Let the planner allocate a fixed expansion budget."""

import asyncio
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .emit import dump, save
from .graph import Task, corpus
from .service import call, client

BASE = Path(__file__).parent
SYSTEM = (
    "Schedule two small Lean proof workers. They each expanded once. They meet when bounds match. "
    "Each next expansion can cross at most one layer. A lower strength number means an easier residual "
    "in that worker's orientation. A wide frontier has more ways forward but more distracting branches. "
    "Choose a direction likely to advance without backtracking. F keeps expanding forward, B backward, "
    "A alternates, starting forward. Return exactly one letter A, B or F."
)


def freeze(root):
    tasks = [t for n, d in ((4, 5), (6, 7)) for t in corpus(31100 + n, n, d, 6, 24)]
    if len(set(tasks)) != 48:
        raise ValueError("Duplicate trial")
    save(root / "panel.jsonl", dump(tasks))
    print("Frozen protocol", protocol(root))


def protocol(root):
    h = sha256(SYSTEM.encode())
    for p in (BASE / "PLAN.md", BASE / "registration.json", root / "panel.jsonl", root / "weights.json"):
        h.update(p.read_bytes())
    return h.hexdigest()


def read(root, name):
    return [json.loads(r) for r in (root / name).read_text(encoding="utf8").splitlines()]


def targets(root):
    return list(map(Task.read, read(root, "panel.jsonl")))


def prompts(t, ctx):
    data = {"remaining_layers": t.dst - 2, **ctx}
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(data, separators=(",", ":"))},
    ]


def interpret(raw):
    return {"A": "alternate", "F": "forward", "B": "backward"}.get(raw.strip())


async def run(root, exe, model):
    from lcgrt_v3.lean_mesh.director import local_model

    p = protocol(root)
    async with client(root) as session:
        with (
            (root / "controller.jsonl").open("x", encoding="utf8") as out,
            local_model(exe, model, root / "director.log") as generate,
        ):
            for i, t in enumerate(targets(root)):
                start = perf_counter()
                ctx = await call(session, "fronts", task=t)
                prep = perf_counter() - start
                if ctx["done"]:
                    raise ArithmeticError("Short response outside the study")
                msg = prompts(t, ctx["context"])
                start = perf_counter()
                r = generate(msg)
                generation = perf_counter() - start
                raw = r["choices"][0]["message"]["content"]
                mode = interpret(raw) or "alternate"
                start = perf_counter()
                ans = await call(session, "prove", task=t, budget=t.dst + 2, mode=mode)
                response = perf_counter() - start
                rec = {
                    "model": model.name,
                    "i": i,
                    "protocol": p,
                    "prompt": msg,
                    "usage": r["usage"],
                    "raw": raw,
                    "reply": ans,
                    "context_s": prep,
                    "generate_s": generation,
                    "proof_s": response,
                }
                print(json.dumps(rec), file=out, flush=True)
                if i % 8 == 7:
                    print(i + 1, flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) == 2:
        freeze(root)
    else:
        asyncio.run(run(root, *map(Path, sys.argv[2:])))
