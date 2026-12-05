"""CPU-only paired audit of the archived TG-01 held-out capture."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

from . import tail_gym as gym
from .proposer import FREE_MODEL, _decode

SOURCE_COMMIT = "a1509cde4e1343df4e17a0f7f39a3d1f8c9dbd13"
ARCHIVE_SHA256 = "674e9bfaac3b4deade73f610468a4871fcc9dcbc99d13e2cb1ee32e1fba70c5b"
RECEIPT_SHA256 = "6452001539f08aeb44e80931ff043b6c0a4611284129aeaccc8fa06afb6ac943"
CHECKLIST = "mechanism_check"
DIRECT = "direct"
REPAIR = "repair"
POLICY = "direct_plus_repair"
ARMS = (CHECKLIST, DIRECT, REPAIR)
POLICIES = (CHECKLIST, DIRECT, POLICY)
MISSING = "missing_provider_response"
CAPPED = "length_no_final_content"
PARTIAL = "length_unparseable_final_content"
PASS = "verified"
INVALID = "final_action_rejected"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def member(archive, name):
    entry = archive.getmember(name)
    require(entry.isfile(), f"expected an archive file at {name}")
    with archive.extractfile(entry) as stream:
        return stream.read()


def load_inputs(path):
    archive_bytes = path.read_bytes()
    require(sha256(archive_bytes) == ARCHIVE_SHA256, "archive SHA-256 mismatch")
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
        receipt = member(archive, "report/receipt.json")
        freeze = member(archive, "live/freeze.json")
        plan = member(archive, "live/test/plan.json")
        raw = member(archive, "live/test/trajectories.jsonl")
    pinned = Path(__file__).with_name("results") / "tg01"
    require(sha256(receipt) == RECEIPT_SHA256 and receipt == (pinned / "receipt.json").read_bytes(),
            "published receipt mismatch")
    require(freeze == (pinned / "freeze.json").read_bytes(), "published freeze mismatch")
    capture = json.loads(receipt)["capture"]["test"]
    settings = json.loads(plan)
    require(sha256(raw) == capture["trajectory_sha256"], "test trajectory SHA-256 mismatch")
    require(sha256(freeze) == settings["freeze_sha256"], "freeze SHA-256 mismatch")
    require(settings["source_sha256"]["verifier"] == gym.source_sha256(), "verifier SHA-256 mismatch")
    require(settings["model"] == FREE_MODEL and settings["max_repairs_per_root"] == 1, "unexpected plan")
    hashes = {"archive_sha256": sha256(archive_bytes), "published_receipt_sha256": sha256(receipt),
              "test_trajectories_sha256": sha256(raw), "freeze_sha256": sha256(freeze),
              "test_plan_sha256": sha256(plan), "verifier_sha256": gym.source_sha256(),
              "test_root_manifest_sha256": capture["panel_manifest_sha256"]}
    return raw, settings, hashes


def classify(row, task, plan):
    key = f'{row["root_id"]}/{row["arm"]}'
    unsigned = {k: v for k, v in row.items() if k != "record_sha256"}
    capture = row["capture"]
    request = capture["request"]
    require(row["record_sha256"] == gym.digest(unsigned), f"record SHA-256 mismatch for {key}")
    require(row["task"] == task and row["family"] == task["family"] and row["split"] == "test",
            f"task custody mismatch for {key}")
    require(row["verifier_source_sha256"] == gym.source_sha256(), f"verifier pin mismatch for {key}")
    require(capture["request_sha256"] == gym.digest(request) and request["model"] == FREE_MODEL and
            all(request[k] == v for k, v in plan["settings"].items()), f"request mismatch for {key}")
    require(json.loads(request["messages"][0]["content"])["task"] == task, f"request task mismatch for {key}")
    actual = gym.verify(task, row["proposal"])
    require(actual == row["verification"], f"verifier disagreement for {key}")
    if capture["status"] != 200:
        require(capture["status"] is None and capture.get("transport_error") == "ReadTimeout" and
                "response" not in capture and not actual["passed"], f"unexpected missing payload for {key}")
        return MISSING
    require(sha256(capture["response"].encode()) == capture["response_sha256"],
            f"provider response SHA-256 mismatch for {key}")
    response = json.loads(capture["response"])
    choice = response["choices"][0]
    require(response["model"] == capture["returned_model"] == FREE_MODEL and
            choice["finish_reason"] == capture["finish_reason"], f"provider metadata mismatch for {key}")
    content = choice["message"]["content"]
    if capture.get("parse_error"):
        require(choice["finish_reason"] == "length" and not actual["passed"] and
                capture["usage"]["completion_tokens"] == plan["settings"]["max_completion_tokens"],
                f"unexpected parse category for {key}")
        if content is None:
            require(capture["parse_error"] == "no final content", f"unexpected absent content reason for {key}")
            return CAPPED
        try:
            _decode(content)
        except (ValueError, TypeError) as exc:
            require(str(exc)[:160] == capture["parse_error"], f"parse error replay mismatch for {key}")
            return PARTIAL
        raise ValueError(f"archived parse failure decoded on replay for {key}")
    require(gym.canonical(_decode(content)) == gym.canonical(row["proposal"]),
            f"proposal replay mismatch for {key}")
    return PASS if actual["passed"] else INVALID


def paired(roots, by_root, comparator, eligibility):
    tally = dict.fromkeys(("checklist_only", "comparator_only", "both_solve", "neither_solves"), 0)
    for root in roots:
        status = by_root[root]
        a, b = status[CHECKLIST], status[comparator]
        if a not in eligibility or b not in eligibility:
            continue
        key = {(True, False): "checklist_only", (False, True): "comparator_only",
               (True, True): "both_solve", (False, False): "neither_solves"}[a == PASS, b == PASS]
        tally[key] += 1
    return {"roots": sum(tally.values()), **tally}


def comparisons(roots, by_root):
    parsed = {PASS, INVALID}
    usable = parsed | {CAPPED, PARTIAL}
    return {
        "roots": len(roots),
        "missing_by_policy": {arm: sum(by_root[r][arm] == MISSING for r in roots) for arm in POLICIES},
        "repair_attempts": sum(REPAIR in by_root[r] for r in roots),
        "repair_missing_provider_response": sum(by_root[r].get(REPAIR) == MISSING for r in roots),
        "paired": {
            arm: {"all": paired(roots, by_root, arm, usable | {MISSING}),
                  "both_usable": paired(roots, by_root, arm, usable),
                  "both_final_actions": paired(roots, by_root, arm, parsed)}
            for arm in (DIRECT, POLICY)
        },
    }


def category_counts(roots, by_root):
    return {arm: dict(Counter(by_root[root][arm] for root in roots)) for arm in POLICIES}


def goal_analysis(tasks, by_root, records):
    goals = [task for task in tasks if task["family"] == "goal_budget"]
    strata = {"budget": {}, "budget_band": {}, "optimal_subset_size": {}}
    solves, parsed_rejections = [], []
    for task in goals:
        root = task["root_id"]
        budget = task["problem"]["budget"]
        gold = gym.choose_goal(task["problem"], gym.enumerated_score)
        size = len(gold["selected"])
        band = "2–4" if budget <= 4 else "5–8" if budget <= 8 else "9–12"
        for name, value in (("budget", budget), ("budget_band", band), ("optimal_subset_size", size)):
            strata[name].setdefault(str(value), []).append(root)
        statuses = by_root[root]
        case = {"root_id": root, "task_index": task["index"], "budget": budget, "optimal_subset_size": size,
                "categories": statuses,
                "record_sha256": {arm: row["record_sha256"] for arm, row in records[root].items()},
                "saved_verifier_reasons": {arm: row["verification"]["reason"]
                                           for arm, row in records[root].items()}}
        if statuses[CHECKLIST] == PASS:
            solves.append(case)
        if statuses[CHECKLIST] == INVALID:
            proposal = records[root][CHECKLIST]["proposal"]
            case["wrong_fields"] = sorted(key for key in set(proposal) | set(gold)
                                          if gym.canonical(proposal.get(key)) != gym.canonical(gold.get(key)))
            parsed_rejections.append(case)
    return {
        "widths": sorted({task["problem"]["width"] for task in goals}),
        "categories": category_counts([task["root_id"] for task in goals], by_root),
        "strata": {name: {key: {"categories": category_counts(roots, by_root), **comparisons(roots, by_root)}
                           for key, roots in values.items()} for name, values in strata.items()},
        "checklist_solves": solves,
        "checklist_parsed_rejections": parsed_rejections,
    }


def audit(path):
    raw, plan, hashes = load_inputs(path)
    tasks = gym.make_tasks("test", 384)
    task_by_root = {task["root_id"]: task for task in tasks}
    require(plan["root_manifest_sha256"] == hashes["test_root_manifest_sha256"] ==
            gym.digest(sorted((r, task["task_sha256"]) for r, task in task_by_root.items())), "root manifest mismatch")
    records = {root: {} for root in task_by_root}
    categories = {root: {} for root in task_by_root}
    for line in raw.splitlines():
        row = json.loads(line)
        root, arm = row["root_id"], row["arm"]
        require(root in records and arm in ARMS and arm not in records[root], "unexpected or duplicate task/arm")
        records[root][arm] = row
        categories[root][arm] = classify(row, task_by_root[root], plan)
    for root, status in categories.items():
        require(CHECKLIST in status and DIRECT in status, f"absent initial attempt for {root}")
        require((REPAIR in status) == (status[DIRECT] in (CAPPED, PARTIAL, INVALID)),
                f"missing or ineligible repair attempt for {root}")
        status[POLICY] = status.get(REPAIR, status[DIRECT])
    groups = {"all": list(task_by_root)}
    groups["non_goal_budget"] = [root for root, task in task_by_root.items() if task["family"] != "goal_budget"]
    groups.update({family: [root for root, task in task_by_root.items() if task["family"] == family]
                   for family in gym.FAMILIES})
    return {
        "source_commit": SOURCE_COMMIT, "hashes": hashes, "attempts": len(raw.splitlines()),
        "zero_api_calls": True, "cohort": "exposed_held_out_384",
        "attempt_categories": {
            arm: dict(Counter(status[arm] for status in categories.values() if arm in status)) for arm in ARMS
        },
        "groups": {name: comparisons(roots, categories) for name, roots in groups.items()},
        "goal_budget": goal_analysis(tasks, categories, records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
