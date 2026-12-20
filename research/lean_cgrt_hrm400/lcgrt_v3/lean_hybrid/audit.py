"""Audit the paired run, including the source hash of every successful proof."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from lcgrt_v3.lean_guidance.planner import parse_script, permitted
from lcgrt_v3.lean_guidance.trial import freeze
from lcgrt_v3.lean_mesh.audit import check, check_row, read
from lcgrt_v3.lean_mesh.policy import size

from .service import Experts
from .trial import LIMITS, MODES, SCOPE_NEW, inputs


def packet_check(q, p, mode, limits, experts=None):
    check(q["policy"] == mode and q["projection"]["budget"] == limits["byte_limit"], "Wrong policy or budget")
    check(
        len(q["packet"]) <= 10 and len({e["name"] for e in q["packet"]}) == len(q["packet"]),
        "Too many or duplicate entries",
    )
    check(size(q["packet"]) == q["evidence_bytes"] <= limits["byte_limit"], "Evidence accounting")
    check(
        all(
            e["source"].startswith("Mathlib.")
            or (e["source"].startswith("line ") and 1 <= int(e["source"][5:]) < p.line)
            for e in q["packet"]
        ),
        "Invalid premise provenance",
    )
    if experts is None:
        return
    replay = experts.context(
        p.key, q["target"], q["variables"], q["history"], q["n_goals"], mode, limits["byte_limit"]
    )
    for field in ("packet", "projection", "shortlist", "policy", "evidence_bytes"):
        check(q[field] == replay[field], f"Retrieval mismatch {p.key} {field}")
    check(
        q["scores"].keys() == replay["scores"].keys()
        and all(np.isclose(v, replay["scores"][k], rtol=1e-5, atol=1e-6) for k, v in q["scores"].items()),
        "Action scores mismatch",
    )


def audit(folder, run, *, replay=False, custom=None):
    tasks, expected = inputs(folder, custom)
    modes = ("loop",) if custom else MODES
    plan = read(run / "plan.json")
    controller = plan["controller"]
    limits = {**LIMITS, "model_limit": int(controller is not None)}
    check(
        plan
        == dict(
            **expected,
            modes=list(modes),
            controller=controller,
            limits=limits,
            global_search=False,
            custom=bool(custom),
        ),
        "Trial plan changed",
    )
    if controller:
        check(
            controller["max_tokens"] == 112 and controller["seed"] == 17 and controller["temperature"] == 0,
            "Controller configuration",
        )
    if not custom:
        check(read(run / "scope.json") == SCOPE_NEW, "Changed target population")
    rows = read(run / "summary.json")
    order = [
        (p.key, m)
        for i, p in enumerate(tasks.values())
        for m in modes[i % len(modes) :] + modes[: i % len(modes)]
    ]
    check([(r["task"], r["mode"]) for r in rows] == order, "Missing, reordered or duplicated task")
    verify = Experts(folder, custom) if replay else None
    counts = {m: Counter() for m in modes}
    pairs = []
    data = {(r["task"], r["mode"]): r for r in rows}
    for p in tasks.values():
        roots = set()
        for m in modes:
            r = data[p.key, m]
            path = run / f"{p.key}-{m}.json"
            stat = check_row(path, p, limits, r)
            stat.update(tasks=1, accepted=int(r["accepted"]))
            if "load_failure" not in r:
                roots.add(r["root"])
                stat.update(
                    {
                        k: r[k]
                        for k in (
                            "kernel_calls",
                            "mcp_calls",
                            "model_calls",
                            "model_tokens",
                            "evidence_bytes",
                            "elapsed_s",
                        )
                    }
                )
                stat[r["stop"] + "_stops"] += 1
                record = read(path)
                check(
                    record["queries"] and record["queries"][0]["state"] == r["root"],
                    "Different initial state",
                )
                check(r["model_calls"] <= limits["model_limit"], "Model budget exceeded")
                for q in record["queries"]:
                    if "usage" in q:
                        check(
                            controller
                            and q["usage"]["completion_tokens"] <= 112
                            and q["script"] == parse_script(q["model_text"]),
                            "Invalid generation",
                        )
                    else:
                        packet_check(q, p, m, limits, verify)
                        stat["signatures"] += len(q["projection"]["upgraded"])
                for s in record["steps"]:
                    check(permitted(s["tactic"]) and s["tactic"] != "exact?", "Tactic outside policy")
                    stat["changed"] += int(s["status"] == "ok" and s["state"] != s["next"])
                check(
                    all(
                        c["trace"] == s["path"] + [s["tactic"]]
                        for c, s in zip(
                            record["certificates"], [s for s in record["steps"] if s["status"] == "solved"]
                        )
                    ),
                    "Certificate mismatch",
                )
            counts[m].update(stat)
        check(len(roots) <= 1, "Different root states")
        if not custom:
            pairs.append(
                {
                    "case_id": p.key,
                    "root_id": p.module,
                    "candidate_correct": int(data[p.key, "loop"]["accepted"]),
                    "control_correct": int(data[p.key, "name"]["accepted"]),
                }
            )
    freeze(run / "totals.json", counts)
    if pairs:
        path = run / "paired.jsonl"
        if path.exists():
            check(pairs == [json.loads(line) for line in path.read_bytes().splitlines()], "Different pairs")
        else:
            with path.open("x", encoding="utf8", newline="\n") as f:
                for row in pairs:
                    print(json.dumps(row), file=f)
    print(json.dumps(counts, indent=2))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--custom", type=Path)
    audit(**vars(parser.parse_args()))
