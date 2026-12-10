"""Prepare truthful BC01 evidence inputs and preserve the strict gate outcome.

The paired JSONL uses the existing LoopedTransformers FSI bridge contract:
case_id, root_id, candidate_correct, control_correct. Each input contains one
named contrast. Keep every repeated noise/state case under its source root.

Optional sham JSONL rows have root_id, sham_id, contrast_id, paired_effect (a rational
string), dose_match_verified=true, and a nonempty evidence_ref. A zero-dose
same-state parity check does not qualify as a matched donor-patch sham.

Missing observations or shams produce an explicit input blocker. This script
never substitutes zero observations, manufactures a sham floor, or approves
confirmation. It also never sets independence/exchangeability assertions.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def primary_pairs(raw: list[dict]) -> list[dict]:
    """Extract the frozen k=3 versus k=7 contrast without selecting by outcome."""
    indexed: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in raw:
        if row.get("arm") != "prefix" or row.get("stage") not in (3, 7):
            continue
        case, stage = row.get("case_id"), row["stage"]
        if not isinstance(case, str) or not case or stage in indexed[case]:
            raise ValueError("Unique case_id/stage required for prefix readouts")
        indexed[case][stage] = row
    pairs = []
    for case, by_stage in sorted(indexed.items()):
        if set(by_stage) != {3, 7}:
            raise ValueError(f"Incomplete primary pair for {case}")
        candidate, control = by_stage[3], by_stage[7]
        for key in ("root_id", "family", "side", "answer", "noise_id", "alpha"):
            if candidate.get(key) != control.get(key):
                raise ValueError(f"Unmatched {key} for {case}")
        pairs.append({
            "case_id": case,
            "root_id": candidate["root_id"],
            "candidate_correct": candidate["correct"],
            "control_correct": control["correct"],
            "contrast_id": "coda3_vs_coda7",
            **{key: candidate[key] for key in ("family", "side", "noise_id", "alpha") if key in candidate},
        })
    return pairs


def prepare(pairs: list[dict], shams: list[dict], template: dict) -> tuple[dict, dict]:
    effects: dict[str, list[Fraction]] = defaultdict(list)
    sham_effects: dict[str, list[Fraction]] = defaultdict(list)
    seen_cases: set[str] = set()
    seen_shams: set[tuple[str, str]] = set()
    for row in pairs:
        case, root = row.get("case_id"), row.get("root_id")
        if not isinstance(case, str) or not case or case in seen_cases:
            raise ValueError("Unique nonempty case_id required")
        if not isinstance(root, str) or not root:
            raise ValueError("Nonempty root_id required")
        candidate, control = row.get("candidate_correct"), row.get("control_correct")
        if type(candidate) is not int or candidate not in (0, 1):
            raise ValueError("candidate_correct must be integer 0 or 1")
        if type(control) is not int or control not in (0, 1):
            raise ValueError("control_correct must be integer 0 or 1")
        seen_cases.add(case)
        effects[root].append(Fraction(candidate - control))
    for row in shams:
        root, sham_id = row.get("root_id"), row.get("sham_id")
        if root not in effects:
            raise ValueError("Sham root must have a measured paired outcome")
        if not isinstance(sham_id, str) or not sham_id or (root, sham_id) in seen_shams:
            raise ValueError("Unique nonempty sham_id required within each root")
        if row.get("dose_match_verified") is not True or not str(row.get("evidence_ref", "")).strip():
            raise ValueError("Matched-dose verification and evidence_ref required for shams")
        if row.get("contrast_id") != template.get("contrast_id"):
            raise ValueError("Sham contrast_id must match the declared primary contrast")
        raw = row.get("paired_effect")
        if not isinstance(raw, str):
            raise ValueError("Sham paired_effect must be a rational/decimal string")
        effect = Fraction(raw)
        if not -1 <= effect <= 1:
            raise ValueError("Sham paired_effect must lie in [-1, 1]")
        seen_shams.add((root, sham_id))
        sham_effects[root].append(effect)
    pilot = json.loads(json.dumps(template))
    pilot["pilot"] = [
        {
            "unit_id": root,
            "paired_effect": str(sum(values, Fraction(0)) / len(values)),
            "sham_effects": [str(x) for x in sham_effects[root]],
        }
        for root, values in sorted(effects.items())
    ]
    complete = bool(effects) and all(sham_effects[root] for root in effects)
    pilot["status"] = "MEASURED_INPUTS_AVAILABLE" if complete else "MATCHED_SHAM_CALIBRATION_MISSING"
    audit = {
        "n_units": len(effects),
        "n_cases": len(pairs),
        "cases_per_root": {root: len(values) for root, values in sorted(effects.items())},
        "roots_missing_matched_shams": sorted(root for root in effects if not sham_effects[root]),
        "sham_rows": len(shams),
        "root_effects": {root: str(sum(values, Fraction(0)) / len(values))
                         for root, values in sorted(effects.items())},
        "observed_equal_root_mean": (str(sum((sum(values, Fraction(0)) / len(values)
                                             for values in effects.values()), Fraction(0)) / len(effects))
                                     if effects else None),
        "units_independent": pilot["units_independent"],
        "readout_sealed": False,
        "checkpoint_replications": 1,
        "scope": "Development; repeated cases contribute one root mean per source puzzle.",
    }
    return pilot, audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--paired", type=Path)
    input_group.add_argument("--raw", type=Path, help="BC01 run_pilot.py raw.jsonl")
    parser.add_argument("--shams", type=Path)
    parser.add_argument("--pilot-template", type=Path, default=HERE / "pilot.json")
    parser.add_argument("--registration", type=Path, default=HERE / "evalmath_registration.json")
    parser.add_argument("--evalmath-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paired_path = args.paired
    if args.raw:
        pairs = primary_pairs(read_jsonl(args.raw))
        paired_path = args.out / "primary_pairs.jsonl"
        paired_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in pairs))
    else:
        pairs = read_jsonl(args.paired) if args.paired else []
    shams = read_jsonl(args.shams) if args.shams else []
    template = json.loads(args.pilot_template.read_text())
    pilot, audit = prepare(pairs, shams, template)
    if not pairs:
        pilot["status"] = "AWAITING_MEASURED_ROOT_EFFECTS_AND_MATCHED_SHAMS"
    pilot_path = args.out / "pilot_measured.json"
    dump(pilot_path, pilot)
    provenance = {
        "pilot_template_sha256": digest(args.pilot_template),
        "registration_sha256": digest(args.registration),
        "paired_sha256": digest(paired_path) if paired_path else None,
        "raw_sha256": digest(args.raw) if args.raw else None,
        "shams_sha256": digest(args.shams) if args.shams else None,
        "prepare_evidence_sha256": digest(Path(__file__)),
        "root_audit": audit,
    }
    preflight = args.evalmath_root / "skills/evalmath-mechinterp-power/scripts/preflight.py"
    provenance["preflight_source_sha256"] = digest(preflight)
    command = [sys.executable, str(preflight), "--pilot", str(pilot_path),
               "--out", str(args.out / "preflight_report.json"), "--strict", "--report"]
    process = subprocess.run(command, text=True, capture_output=True, check=False)
    (args.out / "preflight_stdout.txt").write_text(process.stdout)
    (args.out / "preflight_stderr.txt").write_text(process.stderr)
    provenance["preflight_command"] = command
    provenance["preflight_exit_code"] = process.returncode
    provenance["preflight_result_status"] = (
        "EVALMATH_REPORT_WRITTEN" if process.returncode in (0, 2)
        else "INPUTS_INCOMPLETE_OR_GATE_ERROR"
    )
    if process.returncode not in (0, 2):
        dump(args.out / "preflight_input_blocker.json", {
            "schema": "BASIL-CODA-BC01/preflight-input-blocker/v1",
            "status": "INPUTS_INCOMPLETE_OR_GATE_ERROR",
            "evalmath_exit_code": process.returncode,
            "evalmath_verdict": None,
            "observed_equal_root_mean": audit["observed_equal_root_mean"],
            "matched_sham_floor": None,
            "confirmation_authorized": False,
            "reason": "The strict planner requires actual paired root outcomes and measured matched shams; see archived stderr.",
        })
    if pairs:
        repo = HERE.parents[1]
        bridge = repo / "research_gym/scripts/evalmath_fsi_gate.py"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(args.evalmath_root / "src") + os.pathsep + str(repo)
        fsi_command = [sys.executable, str(bridge), "--cases", str(paired_path),
                       "--registration", str(args.registration), "--report",
                       str(args.out / "fsi_report.json"), "--require-confirmed"]
        fsi = subprocess.run(fsi_command, text=True, capture_output=True, env=env, check=False)
        (args.out / "fsi_stdout.txt").write_text(fsi.stdout)
        (args.out / "fsi_stderr.txt").write_text(fsi.stderr)
        provenance["fsi_command"] = fsi_command
        provenance["fsi_exit_code"] = fsi.returncode
    else:
        provenance["fsi_status"] = "NEVER_RUN_NO_PAIRED_OUTCOMES"
    dump(args.out / "evidence_run.json", provenance)
    print(json.dumps({"preflight_exit_code": process.returncode, "root_audit": audit}))
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
