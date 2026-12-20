"""Escalation test on deterministic stalls. Never execute generated text."""

import json
import sys
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_mesh.director import local_model

from .graph import moves, valid


def prompt(u, v, path):
    cap = max(len(u), len(v)) + 1
    return [
        {
            "role": "system",
            "content": (
                "Repair a stalled proof. Find a chain of strings from start to goal, case sensitive. "
                "Each step is exactly one of the following, anywhere: delete lowercase a or b, insert uppercase A or B, "
                "change a to b or B to A, duplicate any character adjacently or collapse an identical adjacent pair. "
                "Example: AbBa ABa AAa Aa. These edits are directed. "
                "Return ONLY one whitespace-separated line of words including start and goal, at most 8 steps. "
                "Avoid repeated states. Look for pairs you can collapse after deleting a lowercase letter."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "start": u,
                    "goal": v,
                    "max_word_length": cap,
                    "possible_first_steps": list(moves(u, cap)),
                    "failed_attempt": path,
                }
            ),
        },
    ]


def stalls(rows):
    return [r for r in rows if not r["plans"]["loop"]["ok"]][:16]


def run(root, server, model):
    rows = [json.loads(s) for s in (root / "routes.jsonl").read_text().splitlines()]
    t0 = perf_counter()
    with (
        local_model(server, model, root / "local.log") as generate,
        (root / "director.jsonl").open("x", encoding="utf8") as f,
    ):
        startup = perf_counter() - t0
        for r in stalls(rows):
            u, v = r["start"], r["goal"]
            messages = prompt(u, v, r["plans"]["loop"]["path"])
            t = perf_counter()
            reply = generate(messages)
            elapsed = perf_counter() - t
            content = reply["choices"][0]["message"]["content"] or ""
            path = content.split()
            ok = valid(u, v, path)
            print(u, v, ok, round(elapsed, 2))
            print(
                json.dumps(
                    {
                        "start": u,
                        "goal": v,
                        "model": model.name,
                        "startup": startup,
                        "seconds": elapsed,
                        "usage": reply["usage"],
                        "content": content,
                        "messages": messages,
                        "ok": ok,
                    }
                ),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
