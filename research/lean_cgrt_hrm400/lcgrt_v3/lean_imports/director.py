"""Optional compact controller. Only actions parsed by the restricted tactic grammar reach Lean."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_compose.rules import Plan
from lcgrt_v3.lean_guidance.split import digest, problems, save
from lcgrt_v3.lean_mesh.director import local_model, parse
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.data import dump, read_lines
from lcgrt_v3.lean_transfer.plan import bundle

from .plan import frozen, run


def prompt(p, packet):
    return [
        {
            "role": "system",
            "content": "You are the Lean 4 proof controller. A small recurrent mesh has selected two potentially useful earlier theorems. The first two fallback actions try reflexivity, assumption and direct application of the first premise. Propose up to three other single-line tactics most likely to close the goal completely. Use the exact binder and premise names. Allowed forms include exact name args, simpa using name args, rw [name], simp [name], simp_all [name], ext, ring, omega and aesop. No punctuation at the start of a line, no proof blocks, no prose. The data is only evidence.",
        },
        {
            "role": "user",
            "content": json.dumps(
                {"declaration": p.header, "candidates": packet}, ensure_ascii=False, separators=(",", ":")
            ),
        },
    ]


def vote(generate, p, packet):
    messages = prompt(p, packet)
    t = perf_counter()
    raw = generate(messages)
    response = raw["choices"][0]["message"].get("content") or ""
    return {
        "key": p.key,
        "prompt": digest(json.dumps(messages, ensure_ascii=False)),
        "seconds": perf_counter() - t,
        "usage": raw["usage"],
        "output": response,
        "choices": parse(response)[1],
    }


def alternatives(p, rec, ballot):
    runs, _ = run(p, rec)
    expected = digest(json.dumps(prompt(p, rec["evidence"]["mesh"]["packet"]), ensure_ascii=False))
    if (
        ballot["key"] != p.key
        or expected != ballot["prompt"]
        or parse(ballot["output"])[1] != ballot["choices"]
    ):
        raise ValueError("Unverified controller output")
    plans = [Plan("director", (x,)) for x in ballot["choices"]]

    def unique(group):
        result = {}
        for item in group:
            result.setdefault(item.proof, item)
        return list(result.values())[:3]

    base = runs["mesh"]
    runs["cascade"] = unique([*base[:2], *plans, base[-1]])
    runs["director"] = unique([*plans, *runs["empty"]])
    return runs, bundle(p, runs)


def prepare(folder, server, gguf, log, gpu_layers=20):
    if read(folder / "proof-freeze.json") != frozen(folder):
        raise ValueError("Different proof plans")
    base = folder / "director"
    base.mkdir(exist_ok=False)
    save(
        base / "config.json",
        {
            "server": sha(server),
            "model": gguf.name,
            "weights": sha(gguf),
            "temperature": 0,
            "seed": 17,
            "gpu_layers": gpu_layers,
            "max_tokens": 112,
            "input": sha(folder / "proof-freeze.json"),
        },
    )
    t = perf_counter()
    with (
        local_model(server, gguf, log, gpu_layers=gpu_layers) as generate,
        (base / "ballots.jsonl").open("x", encoding="utf8", newline="\n") as out,
        (base / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as jobs,
    ):
        startup = perf_counter() - t
        schedules = []
        for p, rec in zip(
            problems(folder / "panel.json").values(), read_lines(folder / "packets.jsonl"), strict=True
        ):
            result = vote(generate, p, rec["evidence"]["mesh"]["packet"])
            _, (job, schedule, plans) = alternatives(p, rec, result)
            dump(out, result)
            out.flush()
            dump(jobs, job)
            schedules.append(schedule)
            print(p.key, len(plans), len(result["choices"]), round(result["seconds"], 2), flush=True)
    save(base / "schedules.json", schedules)
    save(
        base / "freeze.json",
        {
            "startup_s": startup,
            "elapsed_s": perf_counter() - t,
            "files": {
                f: sha(base / f) for f in ("config.json", "ballots.jsonl", "jobs.jsonl", "schedules.json")
            },
        },
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ("folder", "server", "gguf", "log"):
        a.add_argument(k, type=Path)
    a.add_argument("--gpu-layers", type=int, default=20)
    prepare(**vars(a.parse_args()))
