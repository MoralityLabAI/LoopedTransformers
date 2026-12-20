"""Post hoc paired reports. Do not add these rows to the original development panel."""

import argparse
from pathlib import Path

from research_gym.scripts.evalmath_fsi_gate import score

from lcgrt_v3.lean_focus.kernel import encode
from lcgrt_v3.lean_focus.trial import same
from lcgrt_v3.lean_router.split import read

from .audit import output
from .trial import lines


def run(root, verify=False):
    out = root / "join"
    tasks = read(out / "tasks.json")[120:]
    rows = lines(out / "repair" / "paired.jsonl")
    comparisons = {"binding-reused": [], "binding-additional": [], "operator-reused": []}
    for i, (t, r) in enumerate(zip(tasks, rows, strict=True)):
        if t["key"] != r["key"]:
            raise ValueError("Wrong task")
        res = r["results"]
        comparisons["binding-reused" if i < 60 else "binding-additional"].append(
            {
                "case_id": t["key"],
                "root_id": t["module"],
                "candidate_correct": int(res["corrected"]["proof"] is not None),
                "control_correct": int(res["original"]["proof"] is not None),
            }
        )
    topics = [
        "topology",
        "topology",
        "order",
        "order",
        "sets",
        "sets",
        "homeomorphism",
        "linear",
        "ideal",
        "group",
        "order",
        "order",
    ]
    initial = read(out / "examples" / "record.json")["cases"]
    operators = read(out / "operators" / "operator.json")
    for a, b, group in zip(initial, operators, topics, strict=True):
        if a["task"] != b["task"]:
            raise ValueError("Changed input")
        comparisons["operator-reused"].append(
            {
                "case_id": a["task"]["key"],
                "root_id": group,
                "candidate_correct": int(b["program"] is not None),
                "control_correct": int(a["proof"] is not None),
            }
        )
    for name, pairs in comparisons.items():
        dest = out / "exploratory" / name
        if not verify:
            dest.mkdir(parents=True)
        scope = {
            "schema_version": 1,
            "experiment_id": "lean-join-" + name,
            "target_population": "Exploratory follow-up. Generated statements by module or chosen examples by topic",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.10",
            "planned_comparisons": len(comparisons),
            "hypothesis_preregistered": False,
            "sealed_readout": False,
            "clusters_independent": False,
            "exchangeable_pair_labels": False,
        }
        same(dest / "scope.json", scope, verify)
        output(dest / "pairs.jsonl", "".join(encode(p) + "\n" for p in pairs).encode(), verify)
        r = score(dest / "pairs.jsonl", dest / "scope.json")
        same(dest / "report.json", r, verify)
        print(name, r["candidate_only"], r["baseline_only"], r["verdict"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--verify", action="store_true")
    run(**vars(ap.parse_args()))
