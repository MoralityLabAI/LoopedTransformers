"""BC01 follow-up: prefix-coda interventions propagated through denoising.

All arms reuse the same puzzle, initial token noise, and step-indexed RNG.
Only first-answer-token correctness is aggregated. Complete generated blocks
are retained so formatting and termination remain inspectable.
"""
from __future__ import annotations

import argparse
import json
import resource
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch

from basil_cpu import BasilCPU
from rollout import rollout, sampler_self_check
from run_pilot import dump, sha256


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--fixtures", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=1172610)
    p.add_argument("--keep", type=int, nargs="+", default=[3, 6, 7])
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    m = BasilCPU(args.checkpoint, args.upstream, threads=8)
    tok = m.tokenizer
    fixtures = json.loads(args.fixtures.read_text())[:args.n]
    dump(args.output / "fixtures.json", fixtures)
    check = sampler_self_check(args.upstream)
    dump(args.output / "sampler_check.json", check)
    manifest = {"experiment_id": "BASIL-CODA-BC01-ROLLOUT",
                "evidence": "adaptive_development_followup",
                "selection_reason": "Six-block coda matched seven-block first-token accuracy on the elementary pilot; three blocks provide a shorter comparison.",
                "fixtures_sha256": sha256(args.fixtures),
                "n_pair_ids": len(fixtures), "n_prompt_cases": 2*len(fixtures),
                "steps": args.steps, "coda_prefixes": args.keep, "seed": args.seed,
                "answer_prefix": "The answer is ", "temperature": 0.0,
                "endpoint": "first answer token, full vocabulary top one at final denoising step",
                "complete_answer_correctness_scored": False,
                "source_sha256": {q.name: sha256(q) for q in Path(__file__).parent.glob("*.py")},
                "cuda": False, "torch": torch.__version__,
                "shortened_latency_measured": False,
                "cache_note": "Unchanged earlier coda prefix KV entries are identical to a shortened prefix decoder; later unused KV slots remain allocated.",
                "compute_note": "Instrumentation executes all blocks but uses only the selected boundary for readout and future loophole feedback."}
    dump(args.output / "manifest.json", manifest)
    (args.output / "sources").mkdir()
    for name in manifest["source_sha256"]:
        shutil.copyfile(Path(__file__).parent / name, args.output / "sources" / name)
    rows = []
    with (args.output / "raw.jsonl").open("w") as f:
        for i, fixture in enumerate(fixtures):
            for side in ("clean", "corrupt"):
                answer = fixture[f"{side}_answer"]
                prompt = m.prompt_ids(fixture[f"{side}_prompt"], answer_prefix="The answer is ")
                first_noise = None
                for keep in args.keep:
                    begun = time.time()
                    result = rollout(m, prompt, seed=args.seed + i*1000,
                                     steps=args.steps, coda_keep=keep)
                    if first_noise is None:
                        first_noise = result.initial_token_ids
                    assert result.initial_token_ids == first_noise
                    ids = result.token_ids
                    stop = ids.index(tok.ids["im_end"]) if tok.ids["im_end"] in ids else len(ids)
                    row = {"root_id": fixture["root_id"], "case_id": fixture["root_id"] + "/" + side,
                           "side": side, "family": fixture["family"], "operation": fixture["operation"],
                           "answer": answer, "keep": keep, "steps": args.steps,
                           "seed": args.seed+i*1000, "token_ids": ids,
                           "correct": int(ids[0] == tok.encode_text(answer)[0]),
                           "first_token": tok.decode([ids[0]]),
                           "generated_until_stop": tok.decode(ids[:stop]),
                           "initial_token_ids": result.initial_token_ids,
                           "step_records": result.step_records,
                           "sampler_provenance": result.sampler_provenance,
                           "elapsed_seconds": time.time()-begun}
                    rows.append(row)
                    f.write(json.dumps(row, sort_keys=True) + "\n")
                    f.flush()
                    print(json.dumps({k: row[k] for k in ("case_id", "keep", "correct", "first_token", "elapsed_seconds")}), flush=True)
            summary = {}
            for keep in args.keep:
                for family in ["all"] + sorted({r["family"] for r in rows}):
                    rr = [r for r in rows if r["keep"] == keep and (family == "all" or r["family"] == family)]
                    summary[f"k{keep}/{family}"] = {"correct": sum(r["correct"] for r in rr), "n_cases": len(rr),
                                                   "n_pair_ids": len({r["root_id"] for r in rr})}
            dump(args.output / "summary.json", summary)
    dump(args.output / "runtime.json", {"elapsed_seconds": time.time()-start,
         "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         "n_rows": len(rows), "finished": True})


if __name__ == "__main__":
    with torch.inference_mode():
        main()
