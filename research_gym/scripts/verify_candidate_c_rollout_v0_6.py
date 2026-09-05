"""Replay committed Candidate C v0.6 checkpoints; never train or read official data."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from research_gym.benchmarks.verified_reasoning_rollout_v0_6 import (
    Cell, evaluate, local_examples, semantic_target, aggregate,
)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg_path = Path("configs/verified_reasoning_rollout_v0_6.json")
    source = Path("research_gym/benchmarks/verified_reasoning_rollout_v0_6.py")
    cfg = json.loads(cfg_path.read_text())
    base = Path("experiments/verified_reasoning_rollout_v0_6")
    runs, hashes = [], {}
    for policy in cfg["policies"]:
        for seed in cfg["training"]["seeds"]:
            path = base / f"{policy}_seed{seed}.json"
            result = json.loads(path.read_text())
            checkpoint = path.with_suffix(".pt")
            assert sha(checkpoint) == result["checkpoint_sha256"]
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
            assert ckpt["config_sha256"] == result["config_sha256"] == sha(cfg_path)
            assert ckpt["source_sha256"] == result["source_sha256"] == sha(source)
            assert ckpt["policy"] == result["policy"] == policy
            assert ckpt["seed"] == result["seed"] == seed
            model = Cell(cfg["model"], policy)
            model.load_state_dict(ckpt["state_dict"], strict=True)
            measured = evaluate(model, cfg)
            assert json.loads(json.dumps(measured)) == result["evaluation"], (policy, seed)
            rows = local_examples()
            acc = sum(a == semantic_target(s, i) for a, (s, i) in
                      zip(model.predict(rows), rows)) / len(rows)
            assert acc == result["local_exactness"]
            assert sum(p.numel() for p in model.parameters()) == result["parameters"]
            runs.append(result)
            hashes[path.name] = sha(path)
    result_path = base / "matched_result.json"
    stored = json.loads(result_path.read_text())
    recomputed = aggregate(cfg, runs)
    assert all(stored[k] == value for k, value in recomputed.items())
    assert hashes == stored["artifacts"]
    receipt = {"schema": "candidate-c-v06-checkpoint-replay",
               "status": "passed", "checkpoints_replayed": len(runs),
               "full_rollout_and_intervention_results_identical": True,
               "aggregate_reproduced": True, "config_sha256": sha(cfg_path),
               "source_sha256": sha(source), "aggregate_sha256": sha(result_path),
               "metrics_sha256": hashes}
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(receipt, out, indent=2, sort_keys=True)
            out.write("\n")
    print(json.dumps(receipt, sort_keys=True))

if __name__ == "__main__":
    main()
