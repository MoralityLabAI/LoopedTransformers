"""Optional local controller. Propose library namespaces rather than executable text."""

import argparse
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .kernel import digest, write


def load_task(path):
    header = path.read_text(encoding="utf8").strip()
    if (
        not header
        or len(header) > 4096
        or any(x in header for x in ("\n", "\r", ":=", "--", "/-", "#", ";"))
        or AntiCheatFilter.violation(header)
    ):
        raise ValueError("Expected a trusted single-line theorem signature without its name or proof")
    return {"key": digest(header)[:12], "header": header}


def prompt(task):
    return [
        {
            "role": "system",
            "content": "You are a Lean 4 Mathlib proof planner. Direct a small search worker to the most useful Mathlib namespaces for proving the goal. Return up to four Lean identifiers, most useful first, one per line, with no extra text. Use namespace prefixes for the library lemmas that would drive the proof. Do not give any tactics or prose.",
        },
        {"role": "user", "content": task["header"]},
    ]


def parse(text):
    names = []
    for line in text.splitlines():
        n = line.strip().strip(chr(96))
        if SAFE.fullmatch(n) and len(n) <= 120 and not AntiCheatFilter.violation(n) and n not in names:
            names.append(n)
    return names[:4]


def plan(task, generate):
    messages = prompt(task)
    started = perf_counter()
    response = generate(messages)
    output = response["choices"][0]["message"].get("content") or ""
    return {
        "key": task["key"],
        "query": digest(messages),
        "seconds": perf_counter() - started,
        "output": output,
        "lanes": parse(output),
        "usage": response["usage"],
    }


def validate(task, record):
    if (
        record["key"] != task["key"]
        or record["query"] != digest(prompt(task))
        or parse(record["output"]) != record["lanes"]
    ):
        raise ValueError("Unbound controller choice")
    return record["lanes"]


def run(server, gguf, log, out, inputs):
    tasks = [load_task(p) for p in inputs]
    meta = {
        "model": gguf.name,
        "weights": sha(gguf),
        "server": sha(server),
        "gpu_layers": 99,
        "temperature": 0,
        "seed": 17,
        "limit": 112,
    }
    t = perf_counter()
    with local_model(server, gguf, log) as generate:
        ready = perf_counter() - t
        replies = []
        for task in tasks:
            rec = plan(task, generate)
            print(task["key"], validate(task, rec), flush=True)
            replies.append(rec)
    write(out, {"config": meta, "seconds": perf_counter() - t, "startup": ready, "replies": replies})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for f in ("server", "gguf", "log", "out"):
        ap.add_argument(f, type=Path)
    ap.add_argument("inputs", nargs="+", type=Path)
    run(**vars(ap.parse_args()))
