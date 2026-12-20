"""Collect actual Lean responses at training states. Trusted local development source only."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_mesh.context import Problem, SealGuard, rs
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym, PantographConfig
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .split import digest, problems, save

PROBES = ("rfl", "assumption", "intro", "constructor", "ext", "simp", "simp_all", "congr", "ring", "omega")


def config():
    return PantographConfig(
        imports=("Mathlib",),
        project_path="~/lcgrt-leandojo-gym/Resolution",
        core_options=("autoImplicit=false", "maxSynthPendingDepth=3"),
        timeout_s=150,
    )


def training_set(folder):
    manifest = json.loads((folder / "split.json").read_bytes())
    if (
        sha(folder / "training.json") != manifest["train_sha256"]
        or sha(folder / "queries.json") != manifest["query_sha256"]
    ):
        raise ValueError("Data changed after split")
    excluded = {p.module for p in problems(folder / "queries.json").values()}
    for item in json.loads((folder / "training.json").read_bytes()):
        p = Problem(**{**item["problem"], "imports": tuple(item["problem"]["imports"])})
        SealGuard().assert_allowed_task(p.name, p.path, "dev_train")
        if p.module in excluded:
            raise ValueError("Overlapping modules")
        yield p, item["actions"]


def selected(folder):
    groups = {}
    for p, actions in training_set(folder):
        groups.setdefault(p.module, []).append((p, actions))
    for module in sorted(groups, key=digest):
        yield min(groups[module], key=lambda r: (len(r[1]) < 2, r[0].line))


def mine(folder, out):
    tasks = list(selected(folder))
    out.mkdir(exist_ok=True, parents=True)
    started = perf_counter()
    with LeanDojoPantographGym(config()) as gym:
        plan = {
            "keys": [p.key for p, _ in tasks],
            "training": sha(folder / "training.json"),
            "probes": list(PROBES),
            "versions": {k: v for k, v in gym.ping().items() if k.endswith("version")},
        }
        if (out / "plan.json").exists():
            if json.loads((out / "plan.json").read_bytes()) != plan:
                raise ValueError("Different collection plan")
        else:
            save(out / "plan.json", plan)
        for index, (p, actions) in enumerate(tasks, 1):
            if (out / (p.key + ".json")).exists():
                continue
            gym.drop_states()
            rows = []
            entry = {"task": p.key, "module": p.module, "steps": rows}
            try:
                units = gym.load_sorry(p.prefix + "  sorry\n", file_path=p.path)
                if len(units) != 1 or not units[0].goals:
                    raise ValueError("No unique root")
                state = units[0]
                opens = rs._extract_open_namespaces(p.prefix, p.namespace)
                for j, tac in enumerate(actions[:3]):
                    if AntiCheatFilter.violation(tac):
                        break
                    goal = state.goals[0]
                    record = {
                        "state": state.state_hash,
                        "target": goal.target,
                        "variables": goal.variables,
                        "n_goals": state.n_goals,
                        "history": actions[:j],
                        "teacher": tac,
                        "results": {},
                    }
                    for action in dict.fromkeys([*PROBES, tac]):
                        s = gym.step(state.state_id, rs._wrap_tactic_with_opens(action, *opens))
                        status = s.status if s.next_state_hash != state.state_hash else "same"
                        record["results"][action] = {
                            "status": status,
                            "goals": s.next_raw_state.n_goals if s.next_raw_state else None,
                        }
                        if action == tac:
                            teacher = s
                    rows.append(record)
                    if teacher.status != "ok":
                        break
                    state = teacher.next_raw_state
            except (ValueError, RuntimeError, TimeoutError) as err:
                entry["failure"] = type(err).__name__
            save(out / (p.key + ".json"), entry)
            if index % 4 == 0 or index == 1:
                print(
                    index,
                    len(tasks),
                    round(perf_counter() - started, 1),
                    "s",
                    len(rows),
                    entry.get("failure", ""),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    mine(**vars(parser.parse_args()))
