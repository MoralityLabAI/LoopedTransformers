"""Direct-answer receipts for native BPD gyms with symbolic task heads.

These receipts measure their registered native tasks. Official NoCoT-Bench
placement requires the language-model and benchmark-data contract separately.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import statistics

try:
    from .lbf21_stats import paired_summary
except ImportError:
    from lbf21_stats import paired_summary


class ReceiptError(ValueError):
    pass


def object_hash(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def tensor_state_hash(model):
    """Hash named state tensors, binding dtype, dimensions and native bytes."""
    import torch

    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        header = json.dumps(
            {"name": name, "shape": list(value.shape), "dtype": str(value.dtype)},
            sort_keys=True,
        ).encode()
        payload = (
            value.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ReceiptError(message)


def is_digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def validate_native_rows(
    rows,
    *,
    planned_depths,
    planned_arms=None,
    planned_case_count=None,
    visit_rule="depth",
    visit_unit=None,
):
    """Verify a complete registered matrix; case count is required per seed."""
    require(bool(rows), "native model produced zero receipts")
    depth_list = list(planned_depths)
    require(
        depth_list and all(type(v) is int and v > 0 for v in depth_list),
        "invalid planned depths",
    )
    depths = set(depth_list)
    require(len(depths) == len(depth_list), "duplicate planned depth")
    require(
        isinstance(planned_arms, (list, tuple, set)) and bool(planned_arms),
        "planned arms must be declared",
    )
    require(
        all(isinstance(arm, str) and arm.strip() for arm in planned_arms),
        "invalid planned arm",
    )
    arms = set(planned_arms)
    require(len(arms) == len(planned_arms), "duplicate planned arm")
    require(
        type(planned_case_count) is int and planned_case_count > 0,
        "planned case count must be declared",
    )
    require(
        visit_rule in {"depth", "twice_depth", "aleph_schedule", "depth_plus_two"},
        "unregistered visit rule",
    )
    if visit_unit is not None:
        require(
            isinstance(visit_unit, str) and bool(visit_unit.strip()),
            "invalid registered visit unit",
        )
    identities, prompt_targets, root_domains, seen = {}, {}, {}, set()
    cells = defaultdict(set)
    seed_cases = defaultdict(set)
    for row in rows:
        for key in ("root_id", "domain", "arm"):
            require(
                isinstance(row.get(key), str) and bool(row[key].strip()),
                "missing " + key,
            )
        require(type(row.get("seed")) is int, "seed must be an integer")
        require(
            type(row.get("depth")) is int and row["depth"] in depths,
            "unregistered depth",
        )
        require(row["arm"] in arms, "unregistered arm")
        require(
            row.get("answer_kind") == "terminal_class", "unsupported answer interface"
        )
        require(
            type(row.get("text_cot_tokens")) is int and row["text_cot_tokens"] == 0,
            "text CoT detected or unwitnessed",
        )
        expected = row["depth"]
        if visit_rule == "twice_depth":
            expected *= 2
        elif visit_rule == "depth_plus_two":
            expected += 2
        if "expected_visits" in row:
            require(
                type(row["expected_visits"]) is int
                and row["expected_visits"] == expected,
                "receipt expected visits contradict registration",
            )
        require(
            type(row.get("observed_visits")) is int
            and row["observed_visits"] == expected,
            "executed native visits differ",
        )
        if visit_unit is not None:
            require(
                row.get("visit_unit") == visit_unit,
                "native visit unit contradicts registration",
            )
        if visit_rule == "aleph_schedule":
            physical = row.get("physical_block_visits")
            require(
                isinstance(physical, (list, tuple))
                and len(physical) == 14
                and all(type(value) is int for value in physical),
                "missing Aleph physical hook vector",
            )
            expected_physical = [
                row["depth"] if 1 <= index <= 10 else 1 for index in range(14)
            ]
            require(
                list(physical) == expected_physical,
                "Aleph physical schedule contradicts registration",
            )
        for key in ("checkpoint_sha256", "parameter_hash_after", "prompt_sha256"):
            require(is_digest(row.get(key)), "missing digest: " + key)
        require(
            row["checkpoint_sha256"] == row["parameter_hash_after"],
            "parameters changed during evaluation",
        )
        require(type(row.get("correct")) is bool, "correctness must be boolean")
        require(
            row["correct"] == (row.get("prediction") == row.get("target")),
            "correctness contradicts terminal prediction",
        )
        require(
            "target" in row and "prediction" in row,
            "terminal prediction or target absent",
        )
        require(
            isinstance(row.get("latency_ms"), (float, int))
            and not isinstance(row["latency_ms"], bool)
            and math.isfinite(row["latency_ms"])
            and row["latency_ms"] >= 0,
            "invalid latency",
        )
        identity = (row["seed"], row["arm"])
        require(
            identity not in identities
            or identities[identity] == row["checkpoint_sha256"],
            "checkpoint changed across depths",
        )
        identities[identity] = row["checkpoint_sha256"]
        case = (row["seed"], row["root_id"], row["prompt_sha256"])
        prompt_identity = (row["root_id"], row["prompt_sha256"])
        target_key = (row["domain"], object_hash(row["target"]))
        require(
            prompt_identity not in prompt_targets
            or prompt_targets[prompt_identity] == target_key,
            "paired task identity changed across arms, depths or seeds",
        )
        prompt_targets[prompt_identity] = target_key
        require(
            row["root_id"] not in root_domains
            or root_domains[row["root_id"]] == row["domain"],
            "task root spans multiple domains",
        )
        root_domains[row["root_id"]] = row["domain"]
        key = (*case, row["arm"], row["depth"])
        require(key not in seen, "duplicate native receipt")
        seen.add(key)
        cells[(row["arm"], row["depth"])].add(case)
        seed_cases[row["seed"]].add(case)
    for seed, cases in seed_cases.items():
        require(
            len(cases) == planned_case_count,
            f"planned case count mismatch for seed {seed}: {len(cases)} != {planned_case_count}",
        )
    reference = set().union(*seed_cases.values())
    for arm in sorted(arms):
        for depth in sorted(depths):
            require(
                cells[(arm, depth)] == reference,
                f"incomplete paired matrix at {arm}/R={depth}",
            )
    return {
        "rows": len(rows),
        "paired_cases": len(reference),
        "arms": sorted(arms),
        "depths": sorted(depths),
        "checkpoint_identities": len(set(identities.values())),
        "arm_seed_groups": len(identities),
        "unique_task_roots": len(root_domains),
        "planned_case_count_per_seed": planned_case_count,
        "per_seed_case_counts": {
            str(seed): len(cases) for seed, cases in sorted(seed_cases.items())
        },
        "visit_rule": visit_rule,
        "visit_unit": visit_unit,
        "no_text_cot": True,
        "parameter_hashes_stable": True,
        "observed_visit_counts_match": True,
    }


def summarize_native(result, config):
    rows = result["rows"]
    spec = config.get("registration_spec", {})
    require(isinstance(spec, dict), "registration_spec must be a mapping")
    planned_seeds = spec.get("seeds", config.get("planned_seeds", config.get("seeds")))
    if planned_seeds is None and "seed" in config:
        planned_seeds = [config["seed"]]
    if planned_seeds is not None:
        require(
            isinstance(planned_seeds, (list, tuple, set))
            and bool(planned_seeds)
            and all(type(seed) is int for seed in planned_seeds),
            "invalid registered seeds",
        )
        require(
            {row.get("seed") for row in rows} == set(planned_seeds),
            "receipt seeds differ from registered seeds",
        )
    arms = spec.get("arms", config.get("planned_arms", config.get("arms")))
    case_count = spec.get("eval_case_count")
    if case_count is None:
        case_count = next(
            (
                config[key]
                for key in (
                    "eval_case_count",
                    "planned_case_count",
                    "eval_cases",
                    "dev_roots",
                    "eval_roots",
                )
                if key in config
            ),
            None,
        )
    rule = spec.get("visit_rule", config.get("visit_rule"))
    unit = spec.get("visit_unit", config.get("visit_unit"))
    require(
        isinstance(unit, str) and bool(unit.strip()),
        "registered visit unit must be declared",
    )
    validation = validate_native_rows(
        rows,
        planned_depths=config["depths"],
        planned_arms=arms,
        planned_case_count=case_count,
        visit_rule=rule,
        visit_unit=unit,
    )
    if planned_seeds is not None:
        validation["registered_seeds"] = sorted(planned_seeds)
    grouped = defaultdict(list)
    index = {}
    for row in rows:
        grouped[(row["arm"], row["depth"])].append(row)
        index[
            (
                row["seed"],
                row["root_id"],
                row["prompt_sha256"],
                row["arm"],
                row["depth"],
            )
        ] = row
    cells = []
    for (arm, depth), cell in sorted(grouped.items()):
        root_scores = defaultdict(list)
        for row in cell:
            root_scores[(row["domain"], row["root_id"])].append(int(row["correct"]))
        domain_scores = defaultdict(list)
        for (domain, root), scores in root_scores.items():
            domain_scores[domain].append(statistics.mean(scores))
        accuracy = statistics.mean(
            statistics.mean(scores) for scores in domain_scores.values()
        )
        times = sorted(row["latency_ms"] for row in cell)
        cells.append(
            {
                "arm": arm,
                "depth": depth,
                "rows": len(cell),
                "roots": len(root_scores),
                "correct": sum(row["correct"] for row in cell),
                "accuracy": accuracy,
                "p50_latency_ms": statistics.median(times),
                "p95_latency_ms": times[math.ceil(0.95 * len(times)) - 1],
                "observed_visit_counts": sorted(
                    {row["observed_visits"] for row in cell}
                ),
            }
        )
    baseline_depth = min(config["depths"])
    comparisons = max(1, len(validation["arms"]) * (len(config["depths"]) - 1))
    effects = []
    for arm in validation["arms"]:
        for depth in sorted(config["depths"]):
            if depth == baseline_depth:
                continue
            pairs = []
            for row in grouped[(arm, depth)]:
                baseline = index[
                    (
                        row["seed"],
                        row["root_id"],
                        row["prompt_sha256"],
                        arm,
                        baseline_depth,
                    )
                ]
                pairs.append(
                    {
                        "cluster_id": row["root_id"],
                        "domain": row["domain"],
                        "baseline": int(baseline["correct"]),
                        "treatment": int(row["correct"]),
                    }
                )
            summary = paired_summary(
                pairs,
                comparisons=comparisons,
                bootstrap_reps=config.get("bootstrap_reps", 400),
                seed=149,
            )
            effects.append(
                {
                    "arm": arm,
                    "baseline_depth": baseline_depth,
                    "treatment_depth": depth,
                    "delta": summary["macro_delta"],
                    "roots": summary["cluster_count"],
                    "descriptive_interval": summary["bootstrap"]["interval"],
                    "conservative_interval": summary["hoeffding"]["two_sided_interval"],
                }
            )
    return {
        "schema": "bpd-nocot-ci/v1",
        "gym": config["gym"],
        "metadata": result.get("metadata", {}),
        "diagnostics": result.get("diagnostics", {}),
        "validation": validation,
        "cells": cells,
        "depth_effects": effects,
        "evidence_class": "native_task_engineering_measurement",
        "official_ncri": None,
        "official_ncki": None,
        "official_benchmark_eligibility": {
            "eligible": False,
            "reason": "Task-specific terminal head or tiny symbolic vocabulary; language checkpoint and official benchmark capture required.",
        },
        "independent_readout": "fresh engineering tasks; public CI development evidence",
        "scientific_confirmation": False,
    }


def render_markdown(report):
    lines = [
        f"## {report['gym']}",
        "",
        "Native direct-answer engineering measurement.",
        "",
        "| Arm | Depth | Correct / rows | Accuracy | Observed visits |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for cell in report["cells"]:
        lines.append(
            f"| {cell['arm']} | {cell['depth']} | {cell['correct']}/{cell['rows']} | "
            f"{100 * cell['accuracy']:.2f}% | {cell['observed_visit_counts']} |"
        )
    lines += [
        "",
        "Official NCRI and NCKI: pending a qualified language-model capture.",
        "",
    ]
    return "\n".join(lines)
