"""Offer only a high-level choice to the large model. Preserve every response and timing."""

import asyncio
import json
import sys
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_orbit.batch import validate as check_order

from .expert import STRATEGIES
from .service import SCHEDULES, client, validate

TRIALS = (("basic", "AB"), ("expert", "BA"), ("expert", "AB"), ("basic", "BA"))


def prompt(mode, key, evidence):
    letters = dict(zip(key, "XY", strict=True))
    tools = {letters[t]: {"topology": name} for t, name in (("A", "coarser"), ("B", "finer"))}
    if mode == "expert":
        for t in key:
            tools[letters[t]]["one_wave"] = evidence[t]
    system = (
        "Choose two waves of proof search. The target is 18 mutually disjoint nonempty regions. "
        "For two comparable topologies, we assume a set with 126 distinct closure/complement images. "
        "Start with every strict inclusion gap. A wave in one topology uses closure hits and interior misses "
        "to produce witnesses, keeping the currently known open conditions for that topology. "
        "A coarser topology has larger closures and fewer open sets. A finer one has smaller closures "
        "and more open sets. The two waves may use the same topology. "
        "If given one-wave observations, incompatible pairs can be counted as different points, "
        "and greedy_points and loop_points estimate how many distinct points can be certified. "
        "Maximize the final count. Return exactly XX, XY, YX or YY, without explanation."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(tools, sort_keys=True)},
    ]


def parse(text, key):
    if key not in ("AB", "BA") or not isinstance(text, str) or text.strip() not in ("XX", "XY", "YX", "YY"):
        return None
    return "".join(key["XY".index(x)] for x in text.strip())


async def trial(root, exe, model):
    data = {}
    start = perf_counter()
    async with client(root) as ask:
        data["server_startup"] = perf_counter() - start
        start = perf_counter()
        data["identities"] = await ask("identities")
        check_order(data["identities"], "dual")
        data["order_seconds"] = perf_counter() - start
        start = perf_counter()
        evidence = data["context"] = await ask("context")
        data["context_seconds"] = perf_counter() - start
        votes = data["votes"] = []
        controlled = data["controlled"] = []
        start = perf_counter()
        with local_model(exe, model, root / "planner.log") as generate:
            data["model_startup"] = perf_counter() - start
            for mode, key in TRIALS:
                messages = prompt(mode, key, evidence)
                t = perf_counter()
                response = generate(messages)
                elapsed = perf_counter() - t
                text = response["choices"][0]["message"]["content"]
                plan = parse(text, key)
                votes.append(
                    {
                        "mode": mode,
                        "key": key,
                        "messages": messages,
                        "content": text,
                        "schedule": plan,
                        "seconds": elapsed,
                        "usage": response["usage"],
                    }
                )
                if plan:
                    t = perf_counter()
                    item = await ask("witnesses", schedule=plan, policy="loop")
                    validate(plan, "loop", item)
                    item["end_to_end"] = perf_counter() - t
                    controlled.append(item)
                else:
                    controlled.append(None)
                print(
                    mode,
                    key,
                    plan,
                    len(controlled[-1]["selected"]) if controlled[-1] else "invalid",
                    flush=True,
                )
        data["runs"] = []
        for i in range(4):
            for j, schedule in enumerate(SCHEDULES):
                policy = STRATEGIES[(i + j) % 4]
                t = perf_counter()
                row = await ask("witnesses", schedule=schedule, policy=policy)
                row["rpc_seconds"] = perf_counter() - t
                validate(schedule, policy, row)
                row["end_to_end"] = perf_counter() - t
                data["runs"].append(row)
                print(schedule, policy, len(row["selected"]), round(row["seconds"], 4), flush=True)
    with (root / "record.json").open("x", encoding="utf8") as out:
        json.dump(data, out, indent=2)


if __name__ == "__main__":
    asyncio.run(trial(*map(Path, sys.argv[1:])))
