"""Evaluate preregistered Cipher remediation subsets against the frozen compiler."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows,
    split_is_verified,
    split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter,
    SolverError,
    load_raw_info,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_20 import (
    _official_cipher_verifier,
    solve_cipher,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_hash(path: Path, expected: str) -> None:
    actual = _sha256(path)
    if actual != expected:
        raise SolverError(f"frozen hash mismatch for {path}: {actual} != {expected}")


def _select_source_indices(
    subset: str,
    remediation: dict[str, object],
    evaluation_rows: list[object],
    original_evaluation_receipt: Path,
) -> tuple[list[int], str]:
    if subset == "validation":
        split = remediation["split"]
        assert isinstance(split, dict)
        indices = [int(value) for value in split["validation_source_indices"]]
        expected_rows = int(split["validation_rows"])
        if len(indices) != expected_rows or len(set(indices)) != expected_rows:
            raise SolverError("invalid preregistered remediation validation indices")
        return indices, str(split["validation_source_indices_sha256"])

    original = json.loads(original_evaluation_receipt.read_text(encoding="utf-8"))
    failed = {int(item["source_index"]) for item in original["failures"]}
    indices = [int(row.source_index) for row in evaluation_rows if int(row.source_index) not in failed]
    if len(indices) != int(original["correct"]):
        raise SolverError("could not reconstruct the initially-correct evaluation subset")
    encoded = json.dumps(indices, separators=(",", ":")).encode("utf-8")
    return indices, hashlib.sha256(encoded).hexdigest()


def evaluate_remediation_subset(
    *,
    subset: str,
    remediation_path: Path,
    freeze_path: Path,
    curriculum_path: Path,
    parquet_path: Path,
    environment_root: Path,
    original_evaluation_receipt: Path,
    freeze_commit: str,
) -> dict[str, object]:
    remediation = json.loads(remediation_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))

    _assert_hash(Path(freeze["implementation"]["path"]), str(freeze["implementation"]["sha256"]))
    _assert_hash(Path(freeze["tests"]["path"]), str(freeze["tests"]["sha256"]))
    _assert_hash(Path(freeze["router_checkpoint"]["path"]), str(freeze["router_checkpoint"]["sha256"]))
    _assert_hash(Path(freeze["registration"]["path"]), str(freeze["registration"]["sha256"]))
    _assert_hash(remediation_path, str(freeze["remediation_registration_sha256"]))
    _assert_hash(
        Path(freeze["training_evidence"]["official_receipt"]),
        str(freeze["training_evidence"]["official_receipt_sha256"]),
    )
    _assert_hash(
        Path(freeze["development_evidence"]["official_receipt"]),
        str(freeze["development_evidence"]["official_receipt_sha256"]),
    )

    registration = json.loads(Path(freeze["registration"]["path"]).read_text(encoding="utf-8"))
    curriculum = json.loads(curriculum_path.read_text(encoding="utf-8"))
    rows = load_official_rows(parquet_path, expected_sha256=str(freeze["dataset"]["sha256"]))
    training, evaluation = split_rows(rows, float(registration["split"]["evaluation_fraction"]))
    if not split_is_verified(training, evaluation):
        raise SolverError("registered split failed")
    cipher_evaluation = [row for row in evaluation if row.task_name == "cipher"]
    indices, indices_sha256 = _select_source_indices(
        subset, remediation, cipher_evaluation, original_evaluation_receipt
    )
    selected_by_index = {int(row.source_index): row for row in cipher_evaluation}
    missing = [index for index in indices if index not in selected_by_index]
    if missing:
        raise SolverError(f"registered subset indices missing from Cipher evaluation split: {missing}")
    selected = [selected_by_index[index] for index in indices]

    router = FrozenQuestionRouter(Path(freeze["router_checkpoint"]["path"]), curriculum)
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_cipher_verifier(environment_root)
    correct = route_correct = unsafe = 0
    row_rewards: dict[str, float] = {}
    failures: list[dict[str, object]] = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_cipher(row.question) if route == "cipher" else ""
            route_correct += route == row.task_name
            if route != row.task_name:
                row_reward = 0.0
                failures.append({"source_index": row.source_index, "failure": "router"})
            else:
                data = Data.from_json_str(json.loads(raw_info[row.source_index])["game_data_str"])
                row_reward = float(verifier.verify(data, response))
                if row_reward != 1.0:
                    failures.append({"source_index": row.source_index, "failure": "verifier"})
        except Exception as exc:
            row_reward = 0.0
            unsafe += 1
            failures.append(
                {
                    "source_index": row.source_index,
                    "failure": "unsafe_or_unparseable",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        row_rewards[str(row.source_index)] = row_reward
        correct += row_reward == 1.0

    total = len(selected)
    reward = correct / total
    router_accuracy = route_correct / total
    checks = {
        "frozen_artifact_hashes": True,
        "exact_preregistered_subset": True,
        "task_reward": reward == 1.0,
        "router_accuracy": router_accuracy == 1.0,
        "unsafe_or_unparseable_output_rate": unsafe == 0,
        "evaluation_targets_recorded": False,
    }
    return {
        "schema": "intellect3-logic-cipher-remediation-subset-result-v0.1",
        "remediation_registration": remediation_path.as_posix(),
        "freeze_manifest": freeze_path.as_posix(),
        "freeze_commit": freeze_commit,
        "subset": subset,
        "source_indices": indices,
        "source_indices_sha256": indices_sha256,
        "rows": total,
        "correct": correct,
        "reward": reward,
        "router_accuracy": router_accuracy,
        "unsafe_or_unparseable_outputs": unsafe,
        "row_rewards": row_rewards,
        "failures": failures,
        "checks": checks,
        "passed": all(checks.values()),
        "claim_boundary": [
            "The original frozen heldout result is not retroactively changed.",
            "No evaluation target text is stored in this receipt.",
            "Full 29-task environment mastery requires separate evidence for every official task.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=("validation", "initially-correct-regression"), required=True)
    parser.add_argument(
        "--remediation", type=Path,
        default=Path("configs/intellect3_logic_solver_tranche_v0_20_remediation_v0_1.json"),
    )
    parser.add_argument(
        "--freeze", type=Path,
        default=Path("configs/intellect3_logic_solver_tranche_v0_20_remediation_freeze_v0_1.json"),
    )
    parser.add_argument(
        "--curriculum", type=Path, default=Path("configs/intellect3_logic_curriculum_v0_1.json")
    )
    parser.add_argument("--parquet", type=Path, default=Path(".venv/intellect3-cache/logic-train.parquet"))
    parser.add_argument(
        "--environment-root", type=Path, default=Path(".venv/intellect3-cache/logic-env-36de2d0")
    )
    parser.add_argument(
        "--original-evaluation-receipt", type=Path,
        default=Path("data/benchmarks/intellect3_logic_solver_tranche_v0_20_evaluation_frozen_e959cf7.json"),
    )
    parser.add_argument("--freeze-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite one-time result: {args.output}")
    result = evaluate_remediation_subset(
        subset=args.subset,
        remediation_path=args.remediation,
        freeze_path=args.freeze,
        curriculum_path=args.curriculum,
        parquet_path=args.parquet,
        environment_root=args.environment_root,
        original_evaluation_receipt=args.original_evaluation_receipt,
        freeze_commit=args.freeze_commit,
    )
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
