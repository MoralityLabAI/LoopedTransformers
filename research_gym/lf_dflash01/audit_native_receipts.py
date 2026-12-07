"""Verify the public development archive and replay the pinned EvalMath gate."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys


BASE = Path(__file__).parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit(out):
    registration = read_json(BASE / "native_registration.json")
    parity = read_json(out / "gsf10-parity.json")
    pilot = read_json(out / "gsf10-pilot.json")
    manifest = read_json(out / "gsf10-split-manifest.json")
    gate = read_json(out / "gsf10-evalmath-input.json")
    assert parity["status"] == "passed" and pilot["status"] == "development_complete"
    assert pilot["parity_receipt_sha256"] == sha256(out / "gsf10-parity.json")
    assert parity["registration_sha256"] == sha256(BASE / "native_registration.json")
    assert parity["implementation_sha256"] == sha256(BASE / "native_gsf.py")
    assert pilot["weights_unchanged"] and set(manifest["worlds"]) == {"fit", "development"}
    assert not pilot["confirmation_created"] and not manifest["confirmation_created"] and not gate["heldout_sealed"]
    assert manifest["manifest_sha256"] == hashlib.sha256(json.dumps(
        manifest["worlds"], separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    fit_roots = {row["root"] for row in manifest["worlds"]["fit"]}
    dev_roots = {row["root"] for row in manifest["worlds"]["development"]}
    assert not (fit_roots & dev_roots)
    assert len(fit_roots) == registration["roots"]["fit"] and len(dev_roots) == registration["roots"]["development"]
    assert {row["unit_id"] for row in gate["pilot"]} == dev_roots and len(gate["pilot"]) == len(dev_roots)
    for phase in ("parity", "pilot"):
        resources = read_json(out / f"gsf10-{phase}-resources.json")
        assert resources["worker_started"] and resources["exit_code"] == 0 and not resources["timed_out"]
        assert resources["compute_threads"] == len(resources["affinity_cpus"]) == 2
        assert resources["process_limit"] == 1 and resources["hard_working_set_flags"] & 4
        limit = 6 * 1024**3
        assert resources["commit_limit_bytes"] == limit and resources["working_set_limit_bytes"] <= limit
        assert resources["peak_working_set_bytes"] <= limit and resources["peak_job_commit_bytes"] <= limit
    fits = pilot["fits"]
    assert len({fit["parameters"] for fit in fits}) == len({fit["tokens"] for fit in fits}) == 1
    assert abs(fits[0]["parameters"] - 1_000_000) <= 10_000
    assert len({p["projected_width"] for p in pilot["projections"].values()}) == 1
    assert len({p["active_rank"] for p in pilot["projections"].values()}) == 1

    matched, paired, trajectories = {}, Counter(), set()
    primary = registration["primary_block_length"]
    with gzip.open(out / "gsf10-development.jsonl.gz", "rt", encoding="utf-8") as raw:
        for line in raw:
            row = json.loads(line)
            root, arm, seed = (row[key] for key in ("root", "arm", "seed"))
            assert root in dev_roots
            if row["kind"] == "matched_anchors":
                key = root, arm, seed
                assert key not in matched
                lengths = []
                for actual, draft in zip(row["target_tokens"], row["drafts"], strict=True):
                    lengths.append(next((j for j, (a, d) in enumerate(zip(actual, draft, strict=True)) if a != d), len(actual)))
                assert lengths == row["acceptance"]
                matched[key] = Fraction(sum(min(n, primary) for n in lengths), primary * len(lengths))
                continue
            assert row["kind"] == "paired" and row["parity"]
            assert row["trajectory"] not in trajectories
            trajectories.add(row["trajectory"])
            assert row["ordinary"]["ids"] == row["speculative"]["ids"]
            proposed = row["speculative"]["rounds"]
            emitted = [token for r in proposed for token in [r["anchor"], *r["emitted"]]]
            actual = row["ordinary"]["ids"]
            assert emitted == actual[:len(emitted)] and len(actual) - len(emitted) in (0, 1)
            for r in proposed:
                assert len(r["proposal"]) <= row["k"]
                assert r["proposal"][:r["accepted"]] == r["predictions"][:r["accepted"]] == r["emitted"][:r["accepted"]]
            paired[arm, row["k"], seed] += 1
    seeds = registration["fit_seeds"]
    assert len(matched) == len(fits) * len(dev_roots)
    assert paired == {(arm, k, seed): len(dev_roots) for arm in ("first", "final", "ordered")
                      for k in registration["block_lengths"] for seed in seeds}
    for row in gate["pilot"]:
        root = row["unit_id"]
        final = [matched[root, "final", seed] for seed in seeds]
        expected = sum(matched[root, "ordered", seed] - value for seed, value in zip(seeds, final, strict=True)) / len(seeds)
        assert Fraction(row["paired_effect"]) == expected
        shams = [a - b for idx, a in enumerate(final) for b in final[idx + 1:]]
        shams += [matched[root, arm, seed] - value for arm in ("rank_random", "shuffled")
                  for seed, value in zip(seeds, final, strict=True)]
        assert list(map(Fraction, row["sham_effects"])) == shams

    features = Counter()
    with gzip.open(out / "gsf10-features.jsonl.gz", "rt", encoding="utf-8") as raw:
        for line in raw:
            row = json.loads(line)
            assert row["physical_layer"] == 0 and row["visit"] in range(4)
            assert row["shape"] == [32] and row["dtype"] == "torch.float32"
            if row["stage"] == "measured":
                assert row["trajectory"] in trajectories
            else:
                assert row["trajectory"] == row["root"] and row["root"] in fit_roots | dev_roots
            features[row["stage"], row["visit"]] += 1
    assert len({features["measured", visit] for visit in range(4)}) == 1
    assert features["measured", 0] == sum(row["proposal_rounds"] for row in pilot["measurements"])
    assert all(features["on_policy", visit] == 20 * (len(fit_roots) + len(dev_roots)) for visit in range(4))
    effects = {row["unit_id"]: float(Fraction(row["paired_effect"])) for row in gate["pilot"]}
    families = {}
    for world in manifest["worlds"]["development"]:
        families.setdefault(world["family"], []).append(effects[world["root"]])
    generator = random.Random(60233)
    bootstrap = sorted(sum(sum(generator.choices(group, k=len(group))) for group in families.values()) / len(dev_roots)
                       for _ in range(10000))
    return {"greedy_parity_cases": len(parity["rounds"]), "paired_native_episodes": sum(paired.values()),
            "development_anchor_records": len(matched), "capture_rows": features.total(),
            "development_only_family_stratified_root_bootstrap_95pct": [bootstrap[250], bootstrap[9749]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, default=BASE / "native_receipts")
    parser.add_argument("--evalmath", type=Path, required=True)
    args = parser.parse_args()
    registration = read_json(BASE / "native_registration.json")
    if sha256(args.evalmath) != registration["evalmath"]["preflight_sha256"]:
        raise ValueError("EvalMath source differs from the registered commit")
    report = args.receipts / "gsf10-evalmath-strict.json"
    result = subprocess.run([sys.executable, str(args.evalmath), "--strict", "--pilot",
                             str(args.receipts / "gsf10-evalmath-input.json"), "--out", str(report)], check=False)
    gate = read_json(report)
    assert result.returncode == 2 and gate["decision"] == "REDESIGN_OR_PILOT_ONLY"
    print(json.dumps({**audit(args.receipts), "evalmath": gate["decision"], "evalmath_exit_code": result.returncode}))


if __name__ == "__main__":
    main()
