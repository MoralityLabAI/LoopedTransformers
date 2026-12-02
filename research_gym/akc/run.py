"""Run the registered CPU qualification. Install the cap before importing torch or BLAS."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from .fixtures import REG_DIR, canonical, digest, manifest, registration, split_worlds


def cap_memory(limit):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if sys.platform == "win32":
        from research_gym.ink_fp_audit_02.resources import JobObject
        job = JobObject(limit, below_normal=False)
        job.assign_current()
        return "Windows Job Object committed bytes", job.peak_job_memory
    if not sys.platform.startswith("linux"):
        raise RuntimeError("qualification requires Windows Job Object or Linux RLIMIT_AS")
    import resource
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    bound = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (bound, bound))
    return "Linux RLIMIT_AS (peak RSS reported)", lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024


def write_json(path, value):
    path.write_bytes(canonical(value)+b"\n")


def write_rows(path, rows):
    with path.open("wb") as f:
        for row in rows:
            f.write(canonical(row)+b"\n")


def campaign(out, pilot=False):
    spec = registration()
    limit_kind, peak = cap_memory(spec["cap_bytes"])
    import numpy as np
    import torch
    from .capsules import Store, training_records
    from .evaluation import causal, export_route, migration
    from .learning import batch, learning_scores, train

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    worlds = split_worlds(spec)
    splits = manifest(worlds)
    if splits != json.loads((REG_DIR / "splits.json").read_bytes()):
        raise ValueError("split commitment mismatch")
    repo = REG_DIR.parents[1]
    sources = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for p in sorted(Path(__file__).parent.glob("*.py"))}
    provenance = dict(registration_sha256=digest(spec), splits_sha256=digest(splits),
                      implementation=subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                                             text=True).strip(),
                      module_hashes=sources,
                      python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                      device="cpu", fit_split="anchor")
    store = Store(out / "objects")
    stage_a, stage_b, stage_c, raw_b, raw_c = [], [], [], [], []
    validation_rows, paired, capsules, cairn = [], [], [], []
    for f_idx, family in enumerate(spec["families"]):
        parts = worlds[family]
        data = {k: batch(v) for k, v in parts.items() if not pilot or k in ("train", "anchor", "validation")}
        for seed in spec["seeds"]:
            ctx = dict(family=family, seed=seed)
            receive, halfway, curve = train(seed, family, "ordinary", data["train"], data["validation"], spec)
            other, _, _ = train(seed+spec["source_seed_offset"], family, "ordinary", data["train"], data["validation"], spec)
            rng = np.random.default_rng(seed+f_idx)
            if pilot:
                validation_rows.extend(dict(**ctx, **r) for r in causal(
                    other, receive, data["anchor"], data["validation"], spec, rng)[0])
                continue
            test = data["retrieval"]
            stage_a.extend(dict(**ctx, **r) for r in migration(other, receive, data["anchor"], test, spec, rng))
            for route, source in (("iteration", receive), ("checkpoint", halfway), ("independent", other)):
                where = dict(**ctx, route=route)
                rows, raw, codec, wire = causal(source, receive, data["anchor"], test, spec, rng)
                stage_b.extend(dict(**where, **r) for r in rows)
                raw_b.append(dict(**where, **raw))
                cid, request = export_route(store, source, receive, test, codec, wire, raw, where, provenance)
                capsules.append(dict(**where, id=cid))
                cairn.append(request)
                if route == "independent":
                    for i, w in enumerate(test.worlds):
                        if raw["discord"][i]:
                            gold = raw["oracle"][i]
                            paired.append(dict(case_id=f"{seed}/{w.root}", root_id=str(seed),
                                               candidate_correct=int(raw["predictions"]["pca"][i] == gold),
                                               control_correct=int(raw["predictions"]["shuffled"][i] == gold)))
            for arm in spec["arms"]:
                net, trajectory = receive, curve
                if arm != "ordinary":
                    net, _, trajectory = train(seed, family, arm, data["train"], data["validation"], spec)
                metrics, raw = learning_scores(net, test, data["composition"], trajectory, spec)
                stage_c.append(dict(**ctx, arm=arm, **metrics))
                raw_c.append(dict(**ctx, arm=arm, **raw))
        print(f"Completed {family}", flush=True)
    if pilot:
        write_json(out / "development.json", validation_rows)
    else:
        for name, rows in (("migration", stage_a), ("causal", stage_b), ("learning", stage_c),
                           ("causal_raw", raw_b), ("learning_raw", raw_c), ("capsules", capsules)):
            write_json(out / f"{name}.json", rows)
        write_rows(out / "fsi_cases.jsonl", paired)
        write_rows(out / "cairn.jsonl", cairn)
        write_rows(out / "datagoblin_train.jsonl", (r for p in worlds.values() for r in training_records(p["train"])))
    write_json(out / "run.json", dict(**provenance, cap_bytes=spec["cap_bytes"], cap=limit_kind,
                                      peak_bytes=int(peak()), teacher_requests=0, pilot=pilot))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true", help="score only independent development shams")
    args = p.parse_args()
    out = args.out.resolve()
    if out.exists():
        p.error("output directory already exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "campaign"
        staged.mkdir()
        campaign(staged, args.pilot)
        staged.rename(out)


if __name__ == "__main__":
    main()
