#!/usr/bin/env python3
"""LBF-21-NCRI: offline paired recurrence receipts and conservative analysis.

Standard library only. This program never calls a model or downloads data.
Published benchmark placement is delegated to the exact upstream placer.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics
import sys
from collections import Counter, defaultdict

try:
    from .lbf21_stats import paired_summary, required_clusters_for_hoeffding
except ImportError:
    from lbf21_stats import paired_summary, required_clusters_for_hoeffding

BENCHMARK_COMMIT = "2956bd1b987a019ec673aac148b87da12f18dae9"
PLACER_SHA256 = "b0157fc029772a1d3ada4bc234dd7dda054a16b87c2ac2aa00a43c7fd3525145"
GRADER_SHA256 = "a0c05bceeb0edc6c22646a22a6206bde7123179a3ff09e587bbc259ff3a029f8"
SUITES = {"reasoning", "knowledge"}
ANNEXED = {("hops5r2", "47"), ("o_gsm1k", "451")}
PROTECTED = {"prompt", "messages", "question", "gold", "answer", "raw_text", "response"}


class ContractError(ValueError):
    """A required piece of the measurement contract is absent or inconsistent."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ContractError(message)


def is_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def is_int(value, minimum=0):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def load_json(path):
    return json.loads(Path(path).read_text())


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_jsonl(path, values):
    Path(path).write_text("".join(json.dumps(v, sort_keys=True, allow_nan=False) + "\n" for v in values))


def assert_metadata_only(value):
    if isinstance(value, dict):
        require(not (set(value) & PROTECTED), "benchmark content belongs in external evaluation custody")
        for child in value.values():
            assert_metadata_only(child)
    elif isinstance(value, list):
        for child in value:
            assert_metadata_only(child)


def item_key(item):
    return (item["suite"], item["bank"], str(item["item_id"]))


def receipt_key(row):
    return (*item_key(row), row["arm"], row["seed"])


def validate_registration(reg):
    assert_metadata_only(reg)
    require(reg.get("schema") == "lbf21-ncri/v1", "unknown registration schema")
    require(reg.get("benchmark_commit") == BENCHMARK_COMMIT, "benchmark revision must match audited pin")
    require(reg.get("data_kind") in {"synthetic_fixture", "external_benchmark"}, "unknown data kind")
    for key in ("checkpoint_sha256", "tokenizer_sha256", "runtime_sha256", "invariants_sha256"):
        require(is_hash(reg.get(key)), "registration needs " + key)
    require(reg.get("adapter_sha256") == "none" or is_hash(reg.get("adapter_sha256")), "adapter identity absent")
    require(isinstance(reg.get("model_id"), str) and bool(reg["model_id"]), "model identity absent")
    require(isinstance(reg.get("precision"), str) and bool(reg["precision"]), "precision absent")
    require(is_int(reg.get("runtime_max_r"), 1), "runtime maximum depth absent")
    require(isinstance(reg.get("arms"), dict) and len(reg["arms"]) >= 2, "need at least two registered arms")
    for arm, depth in reg["arms"].items():
        require(isinstance(arm, str) and bool(arm), "invalid arm name")
        require(is_int(depth, 1) and depth <= reg["runtime_max_r"], "unqualified depth: " + arm)
    primary = reg.get("primary", {})
    require(primary.get("baseline") in reg["arms"] and primary.get("treatment") in reg["arms"], "primary arms absent")
    require(primary["baseline"] != primary["treatment"], "primary arms must differ")
    require(reg["arms"][primary["baseline"]] != reg["arms"][primary["treatment"]], "primary depths must differ")
    require(isinstance(reg.get("seeds"), list) and bool(reg["seeds"]), "registered draws absent")
    require(all(is_int(s) for s in reg["seeds"]) and len(reg["seeds"]) == len(set(reg["seeds"])), "invalid or duplicate draws")
    for k in ("scientific_floor", "sham_floor", "resolution_floor", "knowledge_equivalence_margin"):
        require(isinstance(reg.get(k), (int, float)) and not isinstance(reg[k], bool) and math.isfinite(reg[k]) and 0 <= reg[k] < 1, "invalid " + k)
    require(reg["knowledge_equivalence_margin"] > 0, "equivalence margin must be positive")
    require(isinstance(reg.get("alpha"), (int, float)) and 0 < reg["alpha"] < 1, "invalid alpha")
    require(is_int(reg.get("analysis_seed")), "analysis seed absent")
    require(is_int(reg.get("comparison_family_size"), 1), "comparison family absent")
    require(is_int(reg.get("minimum_clusters"), 20), "minimum independent roots must be at least 20")
    require(is_int(reg.get("bootstrap_reps"), 100), "bootstrap needs at least 100 draws")
    inventory = reg.get("inventory")
    require(isinstance(inventory, list) and bool(inventory), "frozen item inventory absent")
    keys, roots = set(), {}
    for item in inventory:
        require(item.get("suite") in SUITES, "invalid suite")
        for field in ("bank", "item_id", "root_id", "domain"):
            require(isinstance(item.get(field), str) and bool(item[field]), "invalid item field: " + field)
        require(is_hash(item.get("item_sha256")) and is_hash(item.get("prompt_sha256")), "item or rendered-prompt hash absent")
        require(isinstance(item.get("rungs"), list) and bool(item["rungs"]), "all item rungs are required")
        require(len(set(item["rungs"])) == len(item["rungs"]) and all(isinstance(r, str) and r for r in item["rungs"]), "duplicate or invalid rung")
        require(item_key(item) not in keys, "duplicate source-bank item")
        keys.add(item_key(item))
        root = (item["suite"], item["root_id"])
        require(root not in roots or roots[root] == item["domain"], "a root spans domains")
        roots[root] = item["domain"]
        if item["suite"] == "reasoning":
            require((item["bank"], item["item_id"]) not in ANNEXED, "annexed NCRI item in scored inventory")
    require({item["suite"] for item in inventory} == SUITES, "inventory must include both suites")
    for k in ("sealed_readout", "independent_roots_attested", "positive_control_passed", "two_clean_probe_draws", "native_parity_passed", "sham_calibrated", "collector_qualified", "inventory_membership_verified"):
        require(isinstance(reg.get(k), bool), "explicit gate required: " + k)
    if reg["data_kind"] == "synthetic_fixture":
        require(reg["sealed_readout"] is False, "public fixture cannot be a sealed readout")
    return reg


def freeze_registration(reg):
    out = copy.deepcopy(reg)
    out.pop("registration_sha256", None)
    out["status"] = "frozen"
    validate_registration(out)
    out["registration_sha256"] = digest(out)
    return out


def verify_seal(reg):
    require(reg.get("status") == "frozen", "freeze registration before collecting rows")
    claimed = reg.get("registration_sha256")
    content = {k: v for k, v in reg.items() if k != "registration_sha256"}
    require(claimed == digest(content), "registration hash mismatch")
    validate_registration(reg)


def wire_verdict(wire, operational_status, finish_reason):
    """Interpret actual witnesses; absent counters remain explicitly blind."""
    if operational_status in {"transport_error", "empty", "truncated"} or finish_reason in {"length", "content_filter", "safety", "blocked", "error", "refusal"}:
        return "missing"
    require(operational_status == "complete", "unknown operational status")
    if finish_reason not in {"stop", "eos", "tool_calls"}:
        return "blind"
    if not isinstance(wire, dict):
        return "blind"
    for k in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"):
        if not is_int(wire.get(k)):
            return "blind"
    if wire["prompt_tokens"] <= 0 or wire["completion_tokens"] <= 0:
        return "blind"
    if not isinstance(wire.get("content_cot"), bool) or not isinstance(wire.get("reasoning_text_present"), bool):
        return "blind"
    hidden = wire["total_tokens"] - wire["prompt_tokens"] - wire["completion_tokens"]
    if hidden < 0:
        return "blind"
    if hidden or wire["reasoning_tokens"] or wire["content_cot"] or wire["reasoning_text_present"]:
        return "reasoned"
    return "clean"


def evidence_file(ref, sha256, evidence_root, label):
    root = Path(evidence_root).resolve()
    require(isinstance(ref, str) and ref and not Path(ref).is_absolute(), label + " needs a relative path")
    path = (root / ref).resolve()
    require(path.is_relative_to(root) and path.is_file(), label + " missing or outside evidence directory")
    require(is_hash(sha256) and file_digest(path) == sha256, label + " hash mismatch")
    return load_json(path)


def verify_grade(row, evidence_root):
    receipt = evidence_file(row.get("grader_receipt_path"), row.get("grader_receipt_sha256"), evidence_root, "grader receipt")
    require(receipt.get("row_key") == list(receipt_key(row)), "grader receipt belongs to another row")
    require(receipt.get("grader_source_sha256") == GRADER_SHA256, "grader source revision mismatch")
    for key in ("graded_correct", "nonanswer_or_verbose_refusal", "raw_response_sha256"):
        require(receipt.get(key) == row.get(key), "grader receipt disagrees: " + key)
    require(is_hash(row.get("raw_response_sha256")), "raw response evidence digest absent")


def verify_trace(row, reg, evidence_root):
    witness = row.get("loop_witness", {})
    allowed = {"native_layer_hook", "engine_counter"}
    if reg["data_kind"] == "synthetic_fixture":
        allowed.add("synthetic_fixture")
    require(witness.get("kind") in allowed, "runtime must observe recurrence")
    require(is_hash(witness.get("sha256")), "loop trace digest absent")
    trace = evidence_file(witness.get("path"), witness.get("sha256"), evidence_root, "loop trace")
    require(trace.get("row_key") == list(receipt_key(row)), "loop trace belongs to another row")
    for key in ("checkpoint_sha256", "runtime_sha256", "prompt_sha256", "raw_response_sha256", "latency_ms"):
        require(trace.get(key) == row.get(key), "loop trace identity mismatch: " + key)
    require(trace.get("kind") == witness["kind"], "loop trace kind mismatch")
    require(trace.get("wire") == row.get("wire"), "wire and trace disagree")
    require(trace.get("operational_status") == row.get("operational_status"), "trace status mismatch")
    require(trace.get("finish_reason") == row.get("finish_reason"), "trace finish reason mismatch")
    visits = trace.get("visits_per_forward")
    if row["operational_status"] == "complete":
        require(trace.get("all_generated_tokens_observed") is True, "incomplete token observation")
        require(trace.get("generation_mode") == "autoregressive_single_stream", "qualify generation mode separately")
        require(isinstance(visits, list) and bool(visits), "forward visit trace absent")
        require(all(is_int(v, 1) and v == reg["arms"][row["arm"]] for v in visits), "requested and executed recurrence disagree")
        wire = row.get("wire")
        if isinstance(wire, dict) and is_int(wire.get("completion_tokens"), 1):
            require(len(visits) == wire["completion_tokens"], "loop trace does not cover each generated token")
        # Keep original counters: an absent field must never become a witnessed zero.
        usage = trace.get("usage")
        if isinstance(usage, dict) and isinstance(wire, dict):
            observed = {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            observed["reasoning_tokens"] = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            require(all(wire.get(k) == value for k, value in observed.items()), "normalized usage disagrees with original fields")
        else:
            require(wire is None, "usage evidence absent for normalized counters")
    return trace


def inspect_rows(reg, rows, evidence_root):
    verify_seal(reg)
    require(bool(rows), "zero rows cannot form a measurement")
    inventory = {item_key(item): item for item in reg["inventory"]}
    expected = {(*k, arm, seed) for k in inventory for arm in reg["arms"] for seed in reg["seeds"]}
    seen, assessed = set(), []
    identities = ("checkpoint_sha256", "tokenizer_sha256", "adapter_sha256", "runtime_sha256", "invariants_sha256", "model_id", "precision")
    for row in rows:
        assert_metadata_only(row)
        require(is_int(row.get("seed")) and is_int(row.get("requested_r"), 1), "row draw and depth must be integers")
        for field in ("suite", "bank", "item_id", "arm"):
            require(isinstance(row.get(field), str) and bool(row[field]), "invalid receipt identity: " + field)
        key = receipt_key(row)
        require(key in expected, "unregistered receipt: " + str(key))
        require(key not in seen, "duplicate item/arm/draw")
        seen.add(key)
        require(row.get("registration_sha256") == reg["registration_sha256"], "receipt registration mismatch")
        for field in identities:
            require(row.get(field) == reg[field], "model/runtime drift: " + field)
        item = inventory[item_key(row)]
        for field in ("root_id", "domain", "item_sha256", "prompt_sha256", "rungs"):
            require(row.get(field) == item[field], "item/prompt drift: " + field)
        require(row.get("requested_r") == reg["arms"][row["arm"]], "depth disagrees with arm")
        require(isinstance(row.get("graded_correct"), bool), "pinned grader correctness must be boolean")
        require(is_hash(row.get("grader_receipt_sha256")), "grader receipt digest absent")
        require(isinstance(row.get("nonanswer_or_verbose_refusal"), bool), "A101 refusal union flag absent")
        require(not (row["nonanswer_or_verbose_refusal"] and row["graded_correct"]), "nonanswer/refusal contradicts correct grade")
        require(isinstance(row.get("latency_ms"), (int, float)) and not isinstance(row["latency_ms"], bool) and math.isfinite(row["latency_ms"]) and row["latency_ms"] >= 0, "latency must be recorded")
        verify_grade(row, evidence_root)
        verify_trace(row, reg, evidence_root)
        verdict = wire_verdict(row.get("wire"), row.get("operational_status"), row.get("finish_reason"))
        assessed.append(dict(row, verdict=verdict, floor_correct=int(row["graded_correct"] and verdict == "clean")))
    missing = sorted(expected - seen)
    cells = defaultdict(list)
    for row in assessed:
        cells[(row["suite"], row["bank"], row["arm"], row["seed"])].append(row)
    excluded = set()
    cell_reports = []
    for key, cell in sorted(cells.items()):
        measured = [r for r in cell if r["verdict"] in {"clean", "reasoned"}]
        nonvalid = sum(r["verdict"] == "reasoned" or r["nonanswer_or_verbose_refusal"] for r in measured)
        excluded_a101 = bool(measured) and nonvalid / len(measured) > 0.20
        if excluded_a101:
            excluded.add(key)
        cell_reports.append({"suite": key[0], "bank": key[1], "arm": key[2], "seed": key[3], "rows": len(cell), "measured": len(measured), "nonvalid_union": nonvalid, "a101_excluded": excluded_a101})
    return assessed, {"missing_slots": [list(k) for k in missing], "witness_counts": dict(Counter(r["verdict"] for r in assessed)), "cells": cell_reports}, excluded


def analyze(reg, rows, evidence_root, *, bootstrap_reps=None):
    assessed, audit, excluded = inspect_rows(reg, rows, evidence_root)
    indexed = {receipt_key(r): r for r in assessed}
    primary = reg["primary"]
    baseline, treatment = primary["baseline"], primary["treatment"]
    summaries, fsi_rows, unpaired = {}, {}, {}
    # Split alpha across the reasoning gain and the knowledge-equivalence bound.
    effective_comparisons = 2 * reg["comparison_family_size"]
    for suite in sorted(SUITES):
        paired, dropped, fsi = [], [], []
        for item in reg["inventory"]:
            if item["suite"] != suite:
                continue
            for seed in reg["seeds"]:
                a = indexed.get((*item_key(item), baseline, seed))
                b = indexed.get((*item_key(item), treatment, seed))
                usable = a is not None and b is not None
                usable = usable and a["verdict"] in {"clean", "reasoned"} and b["verdict"] in {"clean", "reasoned"}
                usable = usable and (suite, item["bank"], baseline, seed) not in excluded and (suite, item["bank"], treatment, seed) not in excluded
                if not usable:
                    dropped.append([item["bank"], item["item_id"], seed])
                    continue
                paired.append({"cluster_id": item["root_id"], "domain": item["domain"], "baseline": a["floor_correct"], "treatment": b["floor_correct"]})
                fsi.append({"case_id": ":".join((item["bank"], item["item_id"], str(seed))), "root_id": item["root_id"], "candidate_correct": b["floor_correct"], "control_correct": a["floor_correct"]})
        unpaired[suite] = dropped
        fsi_rows[suite] = fsi
        if paired:
            summaries[suite] = paired_summary(paired, alpha=reg["alpha"], comparisons=effective_comparisons, bootstrap_reps=bootstrap_reps or reg["bootstrap_reps"], seed=reg["analysis_seed"])
        else:
            summaries[suite] = None
    floor = max(reg["scientific_floor"], reg["sham_floor"], reg["resolution_floor"])
    blockers = []
    if reg["data_kind"] == "synthetic_fixture":
        blockers.append("synthetic_fixture_qualification_only")
    if audit["missing_slots"]:
        blockers.append("incomplete_registered_matrix")
    if any(unpaired.values()):
        blockers.append("incomplete_primary_pairs")
    for k in ("sealed_readout", "independent_roots_attested", "positive_control_passed", "two_clean_probe_draws", "native_parity_passed", "sham_calibrated", "collector_qualified", "inventory_membership_verified"):
        if not reg[k]:
            blockers.append(k + "_absent")
    for suite, summary in summaries.items():
        if summary is None or summary["cluster_count"] < reg["minimum_clusters"]:
            blockers.append(suite + "_insufficient_independent_roots")
    reasoning = summaries["reasoning"]
    knowledge = summaries["knowledge"]
    gain_bound_passes = bool(reasoning and reasoning["hoeffding"]["one_sided_lower"] > floor)
    knowledge_interval = knowledge["hoeffding"]["two_sided_interval"] if knowledge else None
    margin = reg["knowledge_equivalence_margin"]
    equivalence_bound_passes = bool(knowledge_interval and knowledge_interval[0] > -margin and knowledge_interval[1] < margin)
    integrity_ok = not blockers
    performance = {}
    for arm in reg["arms"]:
        arm_rows = [r for r in assessed if r["arm"] == arm and r["operational_status"] == "complete"]
        times = sorted(r["latency_ms"] for r in arm_rows)
        performance[arm] = {"requests": len(arm_rows), "p50_latency_ms": statistics.median(times) if times else None,
                            "p95_latency_ms": times[max(0, math.ceil(.95 * len(times)) - 1)] if times else None,
                            "completion_tokens": sum((r.get("wire") or {}).get("completion_tokens") or 0 for r in arm_rows),
                            "flops": None, "flops_status": "requires_architecture_accounting"}
    report = {
        "experiment_id": reg["experiment_id"], "registration_sha256": reg["registration_sha256"],
        "benchmark_commit": BENCHMARK_COMMIT, "data_kind": reg["data_kind"],
        "primary": primary, "depths": reg["arms"], "audit": audit, "unpaired_primary_slots": unpaired,
        "summaries": summaries, "meaningful_effect_floor": floor,
        "performance": performance,
        "knowledge_equivalence_margin": margin, "effective_comparisons_for_joint_claim": effective_comparisons,
        "provenance_blockers": blockers, "gain_bound_passes": gain_bound_passes,
        "equivalence_bound_passes": equivalence_bound_passes,
        "measured_reasoning_gain_supported": integrity_ok and gain_bound_passes,
        "reasoning_gain_with_equivalent_measured_knowledge_supported": integrity_ok and gain_bound_passes and equivalence_bound_passes,
        "evidence_status": "qualification_only" if reg["data_kind"] == "synthetic_fixture" else "sealed_readout_pending_fsi_review" if integrity_ok else "descriptive_incomplete_or_unsealed",
        "fsi_export_note": "Exports require the frozen EvalMath registration. Match domain weights; the existing FSI bridge uses equal root weights. No automatic confirmed label is issued here.",
        "benchmark_placement": "Use the separately pinned upstream placer on eligible rows. These raw accuracy deltas are a separate estimand.",
    }
    return report, fsi_rows


def import_placer(path):
    path = Path(path)
    require(file_digest(path) == PLACER_SHA256, "upstream placer hash differs from audited source")
    spec = importlib.util.spec_from_file_location("lbf21_pinned_placer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def placement(reg, rows, evidence_root, placer_path):
    require(reg["data_kind"] == "external_benchmark", "synthetic rows cannot receive published benchmark indices")
    assessed, audit, excluded = inspect_rows(reg, rows, evidence_root)
    module = import_placer(placer_path)
    output = {}
    for suite in sorted(SUITES):
        table = module.RUNGS if suite == "reasoning" else module.RUNGS_NCKI
        for item in reg["inventory"]:
            if item["suite"] == suite:
                require(set(item["rungs"]) <= set(table), "unknown or unscored rung")
                require(all(table[rung][4] == item["domain"] for rung in item["rungs"]), "item domain disagrees with sealed rung")
        for arm in reg["arms"]:
            # Each independent serving draw gets its own placement.
            for seed in reg["seeds"]:
                floor, ceiling = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
                for row in assessed:
                    if (row["suite"], row["arm"], row["seed"]) != (suite, arm, seed):
                        continue
                    if (suite, row["bank"], arm, seed) in excluded or row["verdict"] not in {"clean", "reasoned"}:
                        continue
                    for rung in row["rungs"]:
                        floor[rung][0] += row["floor_correct"]
                        floor[rung][1] += 1
                        if row["verdict"] == "clean":
                            ceiling[rung][0] += row["floor_correct"]
                            ceiling[rung][1] += 1
                place_fn = module.place if suite == "reasoning" else module.place_ncki
                for rung, (_, count) in floor.items():
                    require(count <= table[rung][3], "rung contains more items than the sealed inventory")
                output["/".join((suite, arm, str(seed)))] = {
                    "floor": place_fn(dict(floor)) if floor else None,
                    "conditional_valid_ceiling": place_fn(dict(ceiling)) if ceiling else None,
                    "rung_counts": dict(floor),
                }
    return {"benchmark_commit": BENCHMARK_COMMIT, "placer_sha256": PLACER_SHA256, "audit": audit, "placements": output,
            "status": "diagnostic_placement_requires_native_protocol_review",
            "interval_note": "Per-draw point placements only. Use a root-paired bootstrap with every item's complete rungs list for index-difference intervals; serving draws remain paired within roots."}


def make_fixture(destination, roots_per_domain=24):
    root = Path(destination)
    require(not root.exists() or not any(root.iterdir()), "fixture destination must be empty")
    root.mkdir(parents=True, exist_ok=True)
    require(is_int(roots_per_domain, 1), "positive fixture root count required")
    inventory = []
    for suite in sorted(SUITES):
        for domain in ("fixture_a", "fixture_b"):
            for i in range(roots_per_domain):
                key = f"{suite}/{domain}/{i}"
                inventory.append({"suite": suite, "bank": domain, "item_id": str(i), "root_id": key, "domain": domain,
                                  "item_sha256": digest(["invented metadata", key]), "prompt_sha256": digest(["no question was generated", key]), "rungs": [domain + "_rung"]})
    reg = {"schema": "lbf21-ncri/v1", "experiment_id": "LBF-21-NCRI", "benchmark_commit": BENCHMARK_COMMIT,
           "data_kind": "synthetic_fixture", "model_id": "synthetic_receipt_fixture_no_model",
           "checkpoint_sha256": digest("synthetic checkpoint identifier only"), "tokenizer_sha256": digest("synthetic tokenizer identifier only"),
           "adapter_sha256": "none", "runtime_sha256": digest("synthetic fixture writer"), "invariants_sha256": digest("synthetic fixed configuration"),
           "precision": "synthetic", "runtime_max_r": 6, "arms": {"r1": 1, "r2": 2, "r3": 3, "r4": 4, "r6": 6},
           "primary": {"baseline": "r1", "treatment": "r3"}, "seeds": [151, 163], "analysis_seed": 149,
           "alpha": 0.05, "comparison_family_size": 1, "minimum_clusters": 20, "bootstrap_reps": 400,
           "scientific_floor": 0.02, "sham_floor": 0.0, "resolution_floor": 0.0, "knowledge_equivalence_margin": 0.02,
           "sealed_readout": False, "independent_roots_attested": False, "positive_control_passed": False,
           "two_clean_probe_draws": False, "native_parity_passed": False, "sham_calibrated": False,
           "collector_qualified": False, "inventory_membership_verified": False, "inventory": inventory}
    reg = freeze_registration(reg)
    rows, rng = [], random.Random(151)
    for item in inventory:
        threshold = rng.random()
        for seed in reg["seeds"]:
            for arm, depth in reg["arms"].items():
                probability = 0.55 if item["suite"] == "knowledge" else min(0.88, 0.42 + 0.07 * (depth - 1))
                row = dict(item)
                row.update({k: reg[k] for k in ("checkpoint_sha256", "tokenizer_sha256", "adapter_sha256", "runtime_sha256", "invariants_sha256", "model_id", "precision")})
                row.update({"registration_sha256": reg["registration_sha256"], "arm": arm, "seed": seed, "requested_r": depth,
                            "graded_correct": threshold < probability, "latency_ms": float(depth),
                            "raw_response_sha256": digest(["invented response only", item_key(item), seed, arm]),
                            "nonanswer_or_verbose_refusal": False, "operational_status": "complete", "finish_reason": "stop",
                            "wire": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13, "reasoning_tokens": 0, "content_cot": False, "reasoning_text_present": False}})
                grade = {"row_key": list(receipt_key(row)), "grader_source_sha256": GRADER_SHA256}
                grade.update({k: row[k] for k in ("graded_correct", "nonanswer_or_verbose_refusal", "raw_response_sha256")})
                grade_rel = "grades/" + digest(list(receipt_key(row))) + ".json"
                write_json(root / grade_rel, grade)
                row["grader_receipt_path"] = grade_rel
                row["grader_receipt_sha256"] = file_digest(root / grade_rel)
                trace = {"row_key": list(receipt_key(row)), "kind": "synthetic_fixture", "visits_per_forward": [depth], "wire": row["wire"], "operational_status": "complete", "finish_reason": "stop",
                         "all_generated_tokens_observed": True, "generation_mode": "autoregressive_single_stream",
                         "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13, "completion_tokens_details": {"reasoning_tokens": 0}}}
                trace.update({k: row[k] for k in ("checkpoint_sha256", "runtime_sha256", "prompt_sha256", "raw_response_sha256", "latency_ms")})
                trace_rel = "traces/" + digest(list(receipt_key(row))) + ".json"
                write_json(root / trace_rel, trace)
                row["loop_witness"] = {"kind": "synthetic_fixture", "path": trace_rel, "sha256": file_digest(root / trace_rel)}
                rows.append(row)
    write_json(root / "registration.frozen.json", reg)
    write_jsonl(root / "receipts.jsonl", rows)
    return {"path": str(root.resolve()), "rows": len(rows), "source": "synthetic_fixture", "model_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixture")
    fixture.add_argument("--out", required=True)
    fixture.add_argument("--roots-per-domain", type=int, default=24)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--registration", required=True)
    freeze.add_argument("--out", required=True)
    for name in ("analyze", "place"):
        command = commands.add_parser(name)
        command.add_argument("--registration", required=True)
        command.add_argument("--rows", required=True)
        command.add_argument("--evidence-root", required=True)
        command.add_argument("--out", required=True)
        if name == "analyze":
            command.add_argument("--fsi-out")
            command.add_argument("--bootstrap-reps", type=int)
        else:
            command.add_argument("--upstream-placer", required=True)
    power = commands.add_parser("power")
    power.add_argument("--effect", type=float, required=True)
    power.add_argument("--floor", type=float, default=0.02)
    power.add_argument("--alpha", type=float, default=0.05)
    power.add_argument("--comparisons", type=int, default=2)
    args = parser.parse_args()
    try:
        if args.command == "fixture":
            result = make_fixture(args.out, args.roots_per_domain)
        elif args.command == "freeze":
            result = freeze_registration(load_json(args.registration))
            write_json(args.out, result)
            result = {"path": args.out, "registration_sha256": result["registration_sha256"]}
        elif args.command == "power":
            result = {"independent_roots_required": required_clusters_for_hoeffding(args.effect, args.floor, args.alpha, args.comparisons),
                      "assumptions": "equal independent root weights, signed effects in [-1,1], conservative one-sided bound; budget estimate, not empirical power"}
        else:
            reg, rows = load_json(args.registration), load_jsonl(args.rows)
            if args.command == "analyze":
                result, fsi = analyze(reg, rows, args.evidence_root, bootstrap_reps=args.bootstrap_reps)
                if args.fsi_out:
                    path = Path(args.fsi_out)
                    path.mkdir(parents=True, exist_ok=True)
                    for suite, cases in fsi.items():
                        write_jsonl(path / (suite + ".jsonl"), cases)
            else:
                result = placement(reg, rows, args.evidence_root, args.upstream_placer)
            write_json(args.out, result)
            result = {"path": args.out, "evidence_status": result.get("evidence_status", result.get("status")), "provenance_blockers": result.get("provenance_blockers", [])}
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (ContractError, ValueError, KeyError, OSError) as error:
        print(json.dumps({"status": "blocked", "error": str(error)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
