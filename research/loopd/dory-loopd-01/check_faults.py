import json
from pathlib import Path
p = Path(__file__).parent
inputs = list(map(json.loads, (p / "faults.jsonl").read_text().splitlines()))
outputs = list(map(json.loads, (p / "fault-results.jsonl").read_text().splitlines()))
assert len(inputs) == len(outputs) == 16
assert all(a["id"] == b["id"] for a, b in zip(inputs, outputs, strict=True))
mismatches = [a["id"] for a, b in zip(inputs, outputs, strict=True) if a["oracle"] != b["generated_ids"]]
unrejected = [a["id"] for a, b in zip(inputs, outputs, strict=True) if a["fault"] >= 0 and b["rejected_rounds"] == 0]
oracle_rejections = [a["id"] for a, b in zip(inputs, outputs, strict=True) if a["fault"] < 0 and b["rejected_rounds"]]
report = {"cases": len(inputs), "mismatches": mismatches, "fault_cases_with_no_rejection": unrejected,
          "oracle_cases_with_rejection": oracle_rejections}
(p / "fault-summary.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
if mismatches or unrejected or oracle_rejections:
    raise SystemExit("FAIL: block verification does not reproduce all greedy continuations")
