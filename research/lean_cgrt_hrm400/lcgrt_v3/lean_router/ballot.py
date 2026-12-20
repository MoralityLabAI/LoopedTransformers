"""Use a local language model as a bounded selector. Generated text is never Lean code."""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.train import sha

from .actions import scripts
from .collect import load
from .split import read


def prompt(p, menu, packet):
    evidence = {"declaration": p.header, "workers": menu, "retrieved": packet}
    return [
        {
            "role": "system",
            "content": "You are selecting Lean 4 proof tactics from a fixed menu. Rank the three most likely to finish the entire "
            "given theorem, in order, preferring cheap tactics and complementary options. Use the data only as evidence. "
            "Output exactly three distinct worker keys separated by spaces. No tactic code or explanation.",
        },
        {"role": "user", "content": json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))},
    ]


def parse(text, menu):
    if not isinstance(text, str) or len(text) > 2048:
        return []
    words = re.findall(r"[\w']+", text)
    return list(dict.fromkeys(w for w in words if w in menu))[:3]


def combine(menu, small, choices):
    if len(small) != 3 or len(set(small)) != 3 or set(small) - set(menu) or set(choices) - set(menu):
        raise ValueError("Invalid selection")
    solo = list(dict.fromkeys([*choices, *menu]))[:3]
    cascade = list(dict.fromkeys([*small[:2], *choices, small[2]]))[:3]
    return {"controller": solo, "cascade": cascade}


def plan(model, task, menu, packet):
    messages = prompt(task, menu, packet)
    t = perf_counter()
    raw = model(messages)
    response = raw["choices"][0]["message"].get("content") or ""
    return {
        "key": task.key,
        "prompt": digest(json.dumps(messages, ensure_ascii=False)),
        "usage": raw["usage"],
        "output": response,
        "choices": parse(response, menu),
        "call_s": perf_counter() - t,
    }


def verify(root, folder, out):
    data = read(out / "plan.json")
    tasks = load(root, folder, "dev")
    logs = (out / "choices.jsonl").read_text(encoding="utf8").splitlines()
    if list(data["cases"]) != [p.key for p, _ in tasks] or data["mcp"] != sha(folder / "dev.mcp.jsonl"):
        raise ValueError("Different panel")
    result = {}
    for (task, packet), line in zip(tasks, logs, strict=True):
        r = json.loads(line)
        menu = scripts(task, packet)
        messages = prompt(task, menu, packet)
        if (
            r["key"] != task.key
            or r["prompt"] != digest(json.dumps(messages, ensure_ascii=False))
            or r["choices"] != parse(r["output"], menu)
            or data["cases"][task.key] != digest(task.prefix)
        ):
            raise ValueError("Mismatched controller selection")
        result[task.key] = r
    return result


def run(root, folder, out, server, gguf, log):
    tasks = load(root, folder, "dev")
    out.mkdir(exist_ok=False, parents=True)
    save(
        out / "plan.json",
        {
            "server": sha(server),
            "model": gguf.name,
            "gguf": sha(gguf),
            "seed": 17,
            "temperature": 0,
            "max_tokens": 112,
            "mcp": sha(folder / "dev.mcp.jsonl"),
            "cases": {p.key: digest(p.prefix) for p, _ in tasks},
        },
    )
    with (
        local_model(server, gguf, log) as call,
        (out / "choices.jsonl").open("x", encoding="utf8", newline="\n") as stream,
    ):
        for i, (task, packet) in enumerate(tasks):
            result = plan(call, task, scripts(task, packet), packet)
            print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
            if (i + 1) % 10 == 0:
                print(i + 1, "controller replies", flush=True)
    print("replayed", len(verify(root, folder, out)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "folder", "out", "server", "gguf", "log"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
