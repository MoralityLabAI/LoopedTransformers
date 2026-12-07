import json
from pathlib import Path
p = Path(__file__).parent
prompts = {r["id"]: r for r in map(json.loads, (p / "development.jsonl").read_text().splitlines()) if not r["spec"]}
baseline = [r for r in map(json.loads, (p / "development-results.jsonl").read_text().splitlines()) if not r["spec"] and len(r["generated_ids"]) == 16][:4]
assert len(baseline) == 4
rows = []
for base in baseline:
    for fault in (-1, 0, 1, 2):
        row = dict(prompts[base["id"]], spec=True, oracle=base["generated_ids"], fault=fault)
        row["id"] += f"-fault-{fault}"
        rows.append(row)
(p / "faults.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
