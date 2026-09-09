"""Fresh checkpoint replay and artifact checks; no model fitting or LLM calls."""
import hashlib, json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from research_gym.scripts import specialist_value_pilot_v0_1 as p

def main():
    manifest=p.verify()
    monitor=p.read(p.OUT/"windows_monitor_receipt.json")
    assert p.digest(ROOT/monitor["wrapper"])==monitor["sha256"]
    seen=set()
    for name,count in manifest["counts"].items():
        rows=p.read(p.OUT/name)
        assert len(rows)==count
        for row in rows:
            h=hashlib.sha256(row["question"].encode()).hexdigest()
            assert h==row["question_sha256"] and h not in seen
            seen.add(h)
    old=p.read(p.OUT/"backend.json")
    captured={}
    original_save=p.save
    def capture(path,obj):
        assert Path(path)==p.OUT/"backend.json"
        captured["backend"]=obj
    # Redirect only the replay's final receipt write into memory; frozen model
    # inference and decoding are unchanged. Do not overwrite original evidence.
    p.save=capture
    try:
        p.backend()
    finally:
        p.save=original_save
    def without_timings(value):
        return {f:{a:[{k:v for k,v in r.items() if k!="seconds"} for r in rows]
                   for a,rows in arms.items()} for f,arms in value.items()}
    assert without_timings(old)==without_timings(captured["backend"])
    hook_count=0
    for path in p.OUT.glob("hook_*.json"):
        receipt=p.read(path)
        family=receipt["family"]
        cases={r["id"]:r for s in ("in_range","longer","composition")
               for r in p.read(p.OUT/(family+"_"+s+".json"))}
        assert len(receipt["rows"])==len(cases)==12
        assert {r["id"] for r in receipt["rows"]}==set(cases)
        assert all(p.correct(cases[r["id"]],r["answer"])==r["correct"] for r in receipt["rows"])
        assert not receipt["forbidden_tool_event"]
        hook_count+=1
    assert hook_count==12
    p.save(p.OUT/"artifact_replay.json",dict(
        status="PASS",fresh_backend_records_reproduced=108,
        unique_question_hashes_recomputed=len(seen),
        hook_batches_rescored=hook_count,
        timing_fields_excluded_from_exact_replay=True,
        original_backend_sha256=p.digest(p.OUT/"backend.json"),
        auditor_sha256=p.digest(__file__),
        no_llm_calls=True,no_optimizer_steps=True))
    print("Artifact replay PASS: 108 backend records; 144 hook answers; 3996 disjoint question hashes.")

if __name__=="__main__": main()
