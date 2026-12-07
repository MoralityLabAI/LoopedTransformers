import json
import statistics
from pathlib import Path

rows = [json.loads(x) for x in Path(__file__).with_name("development-results.jsonl").read_text().splitlines()]
groups = {}
for row in rows:
    groups.setdefault(row["id"], {})[row["spec"]] = row
assert len(groups) == 32 and all(set(g) == {False, True} for g in groups.values())
mismatch = [k for k, g in groups.items() if g[False]["generated_ids"] != g[True]["generated_ids"]]
baseline = [g[False] for g in groups.values()]
spec = [g[True] for g in groups.values()]
def summary(rs):
    total = sum(x["decode_s"] for x in rs)
    return {"tokens": sum(len(x["generated_ids"]) for x in rs), "decode_s": total,
            "post_first_tokens": sum(max(0, len(x["generated_ids"]) - 1) for x in rs),
            "tokens_per_s": sum(max(0, len(x["generated_ids"]) - 1) for x in rs) / total,
            "median_prefill_s": statistics.median(x["prefill_s"] for x in rs),
            "calls": sum(x["calls"] for x in rs), "proposed": sum(x["proposed"] for x in rs),
            "accepted": sum(x["accepted"] for x in rs),
            "reach": [sum(x["reach"][i] for x in rs) for i in range(3)],
            "hits": [sum(x["hits"][i] for x in rs) for i in range(3)],
            "draft_s": sum(x["draft_s"] for x in rs), "verify_call_s": sum(x["verify_s"] for x in rs),
            "rollback_s": sum(x["rollback_s"] for x in rs)}
b, s = summary(baseline), summary(spec)
report = {"prompts": len(groups), "mismatched_ids": mismatch, "baseline": b, "lookup": s,
          "aggregate_speedup": s["tokens_per_s"] / b["tokens_per_s"],
          "note": "Single paired sweep, alternating order. Throughput counts tokens after the first, which is returned by prefill. Decode includes host argmax synchronization. Individual call timings can exclude asynchronous GPU work. Speculative path materializes the final token; greedy does not."}
Path(__file__).with_name("development-summary.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
if mismatch:
    raise SystemExit("Greedy parity failure")
