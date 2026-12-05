"""Offline verification of completed or interrupted provider ledgers."""

from __future__ import annotations

import re
from collections import defaultdict

from .curriculum import verified
from .run import ARMS, rows
from .training import read_bank


def replay(roots, credit, training, lcd, lean):
    by_id = {root.id: root for root in roots}
    all_events = []
    report = {}
    if credit:
        records = rows(credit / "events.jsonl")
        for row in records:
            if row["event"] != "intervention":
                continue
            root = by_id[row["root"]]
            checked = re.findall(r"(?m)^CHECK: ([0-9]{1,3})[ \t]*$", row["text"])
            correct = len(checked) == 1 and int(checked[0]) == root.states[row["phase"]]
            if ((row["final_correct"], row["state_observed"], row["state_correct"])
                    != (verified(root, row["text"], lcd, lean), len(checked) == 1, correct)):
                raise ValueError("intervention verifier replay mismatch")
        if (credit / "credit-bank.json").exists():
            read_bank(credit, roots)
        report["credit_bank_complete"] = (credit / "credit-bank.json").is_file()
        all_events.extend(records)
    if training:
        records = rows(training / "events.jsonl")
        per_step = defaultdict(dict)
        scheduled = set()
        planned = set()
        for row in records:
            if row["event"] == "arm_planned":
                planned.add((row["seed"], row["revision"], row["arm"]))
            if row["event"] == "operation_started" and row["operation"] == "optimizer_update":
                allowed = "revision_train" if row["revision"] == "revision2" else "train"
                if any(by_id[root].split != allowed for root in row["root_ids"]):
                    raise ValueError("training batch contains a different split")
                key = (row["seed"], row["revision"], row["step"], row["arm"])
                if key in scheduled:
                    raise ValueError("repeated optimizer attempt")
                scheduled.add(key)
            if row["event"] == "optimizer_update":
                key = (row["seed"], row["revision"], row["step"])
                if (*key, row["arm"]) not in scheduled or row["arm"] in per_step[key]:
                    raise ValueError("optimizer update first must have one unique declared attempt")
                per_step[key][row["arm"]] = (row["train_tokens"], row["response_tokens"], row["loss_mass"])
            if row["event"] == "evaluation":
                root = by_id[row["root"]]
                if (root.split != row["split"] or root.split.endswith("train")
                        or verified(root, row["text"], lcd, lean) != row["correct"]):
                    raise ValueError("development verifier or split replay mismatch")
        for updates in per_step.values():
            if len({updates[arm] for arm in ARMS[:4] if arm in updates}) > 1:
                raise ValueError("completed trajectory arms do not match token and loss budgets")
        counts = {(seed, revision, arm): sum(arm in updates for (s, rev, _), updates in per_step.items()
                                             if (s, rev) == (seed, revision))
                  for seed, revision, arm in planned}
        report["arm_updates"] = {f"{seed}/{revision}/{arm}": count
                                 for (seed, revision, arm), count in sorted(counts.items())}
        all_events.extend(records)
    for event, field in (("intervention", "causal_measurement"), ("evaluation", "evaluation")):
        subset = [row for row in all_events if row["event"] == event]
        report[field] = {"requests": len(subset),
                         "prompt_tokens": sum(r["prompt_tokens"] for r in subset),
                         "completion_tokens": sum(r["completion_tokens"] for r in subset)}
    report["optimizer_updates"] = sum(row["event"] == "optimizer_update" for row in all_events)
    report["reference_scored_tokens"] = sum(row.get("reference_scored_tokens", 0) for row in all_events)
    return report
