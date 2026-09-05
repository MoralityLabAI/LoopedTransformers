"""Run one frozen Candidate C v0.6 cell or aggregate the complete matrix."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import torch
from research_gym.benchmarks.verified_reasoning_rollout_v0_6 import train_run, aggregate

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/verified_reasoning_rollout_v0_6.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/verified_reasoning_rollout_v0_6"))
    parser.add_argument("--policy")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg_sha = digest(args.config)
    source = Path("research_gym/benchmarks/verified_reasoning_rollout_v0_6.py")
    source_sha = digest(source)
    if args.aggregate:
        runs = []
        artifacts = {}
        for policy in config["policies"]:
            for seed in config["training"]["seeds"]:
                path = args.out_dir / f"{policy}_seed{seed}.json"
                run = json.loads(path.read_text())
                if run["config_sha256"] != cfg_sha or run["source_sha256"] != source_sha:
                    raise RuntimeError("Lineage mismatch")
                checkpoint = path.with_suffix(".pt")
                if digest(checkpoint) != run["checkpoint_sha256"]:
                    raise RuntimeError("Checkpoint hash mismatch")
                runs.append(run)
                artifacts[path.name] = digest(path)
        result = aggregate(config, runs)
        result.update(config_sha256=cfg_sha, source_sha256=source_sha, artifacts=artifacts)
        path = args.out_dir / "matched_result.json"
        with path.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2, sort_keys=True)
            out.write("\n")
        print(json.dumps({"status":result["status"], "checks":result["checks"],
                          "means":result["policy_mean_whole_trace_exactness"]}), flush=True)
    else:
        if args.policy not in config["policies"] or args.seed not in config["training"]["seeds"]:
            raise ValueError("Unregistered run")
        path = args.out_dir / f"{args.policy}_seed{args.seed}.json"
        checkpoint = path.with_suffix(".pt")
        if path.exists() or checkpoint.exists(): raise RuntimeError("Refusing overwrite")
        result, model = train_run(config, args.policy, args.seed)
        result.update(config_sha256=cfg_sha, source_sha256=source_sha,
                      source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
        with checkpoint.open("xb") as out:
            torch.save({"state_dict":model.state_dict(), "policy":args.policy, "seed":args.seed,
                        "config_sha256":cfg_sha, "source_sha256":source_sha}, out)
        result["checkpoint_sha256"] = digest(checkpoint)
        with path.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2, sort_keys=True)
            out.write("\n")
        print(json.dumps({"policy":args.policy,"seed":args.seed,"local":result["local_exactness"],
                          "trace":result["evaluation"]["whole_trace_exactness"],
                          "rss":result["peak_rss_bytes"],"seconds":result["wall_seconds"]}), flush=True)

if __name__ == "__main__":
    main()
