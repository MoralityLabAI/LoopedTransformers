"""One-time, explicitly authorized extraction of allowlisted ARC training questions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as parquet

from research_gym.benchmarks.intellect3_logic_router_v0_1 import question_hash
from research_gym.benchmarks.intellect3_reasoning_shaper_v0_1 import (
    ReasoningShaperSealError,
)


ACKNOWLEDGMENT = "I_AUTHORIZED_ONE_TIME_MONOLITHIC_READ"
EXPECTED_PARQUET_SHA256 = "91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41"
EXPECTED_PROFILE_SHA256 = "0fa5e10c7f1020019671bb45a12aa50ed3a62c158d05499e376b52e1acbedde5"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _profile_indices(profile: dict[str, object]) -> list[int]:
    if profile.get("schema") != "intellect3-logic-arc-agi-training-profile-v0.1":
        raise ReasoningShaperSealError("training profile schema mismatch")
    if profile.get("split") != "training" or profile.get("rows") != 313:
        raise ReasoningShaperSealError("training profile boundary mismatch")
    if profile.get("evaluation_rows_inspected") != 0:
        raise ReasoningShaperSealError("training profile evaluation seal failed")
    checks = profile.get("checks")
    if not isinstance(checks, dict) or not checks.get("all_training_rows_profiled"):
        raise ReasoningShaperSealError("training profile completeness check failed")
    if not checks.get("evaluation_rows_inspected_zero"):
        raise ReasoningShaperSealError("training profile evaluation check failed")

    supported = profile.get("supported_source_indices")
    unsupported = profile.get("unsupported")
    if not isinstance(supported, list) or not isinstance(unsupported, list):
        raise ReasoningShaperSealError("training profile index records are missing")
    indices = {int(source_index) for source_index in supported}
    for record in unsupported:
        if not isinstance(record, dict) or "source_index" not in record:
            raise ReasoningShaperSealError("training profile unsupported record is invalid")
        indices.add(int(record["source_index"]))
    if len(indices) != 313:
        raise ReasoningShaperSealError("training profile does not authorize exactly 313 rows")
    return sorted(indices)


def extract(
    *,
    parquet_path: Path,
    profile_path: Path,
    output_path: Path,
    receipt_path: Path,
    acknowledgment: str,
) -> dict[str, object]:
    if acknowledgment != ACKNOWLEDGMENT:
        raise ReasoningShaperSealError("explicit monolithic-read acknowledgment is required")
    if output_path.exists():
        raise ReasoningShaperSealError("sanitized output already exists; one-time extraction refused")

    profile_payload = profile_path.read_bytes()
    profile_sha256 = _sha256(profile_payload)
    if profile_sha256 != EXPECTED_PROFILE_SHA256:
        raise ReasoningShaperSealError("training profile hash mismatch")
    profile = json.loads(profile_payload)
    source_indices = _profile_indices(profile)

    parquet_payload_sha256 = _sha256(parquet_path.read_bytes())
    if parquet_payload_sha256 != EXPECTED_PARQUET_SHA256:
        raise ReasoningShaperSealError("official parquet hash mismatch")
    parquet_file = parquet.ParquetFile(parquet_path)
    metadata = parquet_file.metadata
    if metadata.num_row_groups != 1 or metadata.row_group(0).num_rows != 11647:
        raise ReasoningShaperSealError("parquet storage geometry changed")
    if source_indices[-1] >= metadata.num_rows:
        raise ReasoningShaperSealError("training allowlist exceeds parquet rows")

    # User-authorized boundary: Arrow must decode the single physical row group.
    # Selection happens before conversion to Python objects, so protected neighbors
    # are never parsed, inspected, serialized, logged, or persisted by this script.
    table = parquet.read_table(parquet_path, columns=["question", "info"])
    selected = table.take(pa.array(source_indices, type=pa.int64()))
    del table
    questions = selected.column("question").to_pylist()
    infos = selected.column("info").to_pylist()

    records: list[dict[str, object]] = []
    for source_index, raw_question, raw_info in zip(source_indices, questions, infos):
        info = json.loads(raw_info)
        task_name = str(info.get("task_name") or info.get("task") or "")
        if task_name != "arc_agi":
            raise ReasoningShaperSealError(
                f"allowlisted source {source_index} is not arc_agi"
            )
        question = str(raw_question)
        records.append(
            {
                "source_index": source_index,
                "task_name": task_name,
                "question": question,
                "question_hash": question_hash(task_name, question),
            }
        )
    if len(records) != 313:
        raise ReasoningShaperSealError("sanitized extraction row count mismatch")

    output_payload = b"".join(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        for record in records
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(output_payload)

    indices_sha256 = _sha256(
        json.dumps(source_indices, separators=(",", ":")).encode("utf-8")
    )
    script_path = Path(__file__)
    receipt = {
        "schema": "intellect3-arc-training-question-extraction-receipt-v0.1",
        "authorization": {
            "source": "explicit user message",
            "date": "2026-09-01",
            "message": "authorized",
            "acknowledgment": ACKNOWLEDGMENT,
        },
        "input": {
            "parquet_path": str(parquet_path.as_posix()),
            "parquet_bytes": parquet_path.stat().st_size,
            "parquet_sha256": parquet_payload_sha256,
            "parquet_rows": metadata.num_rows,
            "parquet_row_groups": metadata.num_row_groups,
            "decoded_columns": ["question", "info"],
            "training_profile_path": str(profile_path.as_posix()),
            "training_profile_bytes": len(profile_payload),
            "training_profile_sha256": profile_sha256,
            "allowlisted_source_indices": len(source_indices),
            "allowlisted_source_indices_sha256": indices_sha256,
        },
        "boundary": {
            "evaluation_neighbor_arrow_buffers_decoded_due_single_row_group": True,
            "evaluation_rows_converted_to_python_objects": False,
            "evaluation_rows_parsed_or_inspected": False,
            "evaluation_rows_logged": False,
            "evaluation_rows_persisted": False,
            "official_held_outputs_used": False,
            "selection_before_python_conversion": True,
        },
        "output": {
            "path": str(output_path.as_posix()),
            "format": "canonical-jsonl",
            "fields": ["source_index", "task_name", "question", "question_hash"],
            "rows": len(records),
            "bytes": len(output_payload),
            "sha256": _sha256(output_payload),
        },
        "extractor": {
            "path": script_path.as_posix(),
            "sha256": _sha256(script_path.read_bytes()),
            "one_time_output_guard": True,
        },
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path(".venv/intellect3-cache/logic-train.parquet"),
    )
    parser.add_argument(
        "--training-profile",
        type=Path,
        default=Path("data/benchmarks/intellect3_logic_arc_agi_training_profile_v0_1.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(".venv/intellect3-cache/arc-agi-training-questions-v0_1.jsonl"),
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=Path(
            "experiments/intellect3_reasoning_shaper_v0_1/phase2_extraction_receipt.json"
        ),
    )
    parser.add_argument("--acknowledgment", required=True)
    args = parser.parse_args()
    receipt = extract(
        parquet_path=args.parquet,
        profile_path=args.training_profile,
        output_path=args.out,
        receipt_path=args.receipt,
        acknowledgment=args.acknowledgment,
    )
    print(
        f"extracted {receipt['output']['rows']} allowlisted training rows; "
        f"sha256={receipt['output']['sha256']}"
    )


if __name__ == "__main__":
    main()
