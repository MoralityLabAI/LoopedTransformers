"""Replay every bounded search and emit standalone programs for every distinct accepted proof."""

import argparse
from collections import Counter
from pathlib import Path

from research_gym.scripts.evalmath_fsi_gate import score

from lcgrt_v3.lean_focus.kernel import digest, encode
from lcgrt_v3.lean_focus.trial import same
from lcgrt_v3.lean_router.ledger import axiom_check
from lcgrt_v3.lean_router.split import read

from .mine import generate
from .snapshot import snapshot
from .trial import lines, packets, policy, search


def output(path, data, verify):
    if not verify:
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes() != data:
        raise ValueError("Changed " + path.name)


def gate(out, dev, details, verify):
    reports = {}
    for a, b in policy.CONTRASTS:
        name = a + "-vs-" + b
        dest = out / "evidence" / name
        if not verify:
            dest.mkdir(parents=True)
        scope = {
            "schema_version": 1,
            "experiment_id": "lean-join-" + name,
            "target_population": "Composed pairs from distinct Mathlib modules, unsealed development only",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.10",
            "planned_comparisons": len(policy.CONTRASTS),
            "hypothesis_preregistered": False,
            "sealed_readout": False,
            "clusters_independent": False,
            "exchangeable_pair_labels": False,
        }
        same(dest / "scope.json", scope, verify)
        pairs = [
            {
                "case_id": t["key"],
                "root_id": t["module"],
                "candidate_correct": int(t["key"] in details[a]["closed"]),
                "control_correct": int(t["key"] in details[b]["closed"]),
            }
            for t in dev
        ]
        output(dest / "pairs.jsonl", "".join(encode(p) + "\n" for p in pairs).encode(), verify)
        r = score(dest / "pairs.jsonl", dest / "scope.json")
        same(dest / "report.json", r, verify)
        reports[name] = [
            r[k] for k in ("candidate_only", "baseline_only", "verdict", "cluster_bootstrap_interval")
        ]
        print(name, reports[name][:3])
    return reports


def certify(out, manifest):
    raw = (out / "axioms.txt").read_text(encoding="utf8").splitlines()
    if any(": error" in line or "sorryAx" in line for line in raw):
        raise ValueError("Compiler reported errors")
    reports = [line for line in raw if line.startswith("'")]
    if len(reports) != len(manifest):
        raise ValueError("Unexpected number of reports")
    for name, rec in zip(manifest, reports, strict=True):
        if axiom_check("_root_." + name, rec) is None:
            raise ValueError("Invalid standalone proof")
    print(len(manifest), "named compiler reports verified")


def run(root, verify=False, rerank=False, check_lean=False):
    out = root / "join"
    if list(generate(root / "printable.jsonl")) != read(out / "pool.json"):
        raise ValueError("Wrong type pool")
    snapshot(root, 120, True)
    snapshot(root, 180, True)
    data = packets(root, recompute=rerank)
    dev = [x[0] for x in data]
    traces = lines(out / "traces.jsonl")
    votes = lines(out / "votes.jsonl")
    entries = lines(out / "packets.jsonl")
    manifest = {}
    sources = ["import Mathlib\n"]
    choices = []
    extra = 0
    for (t, plans), vote, r in zip(data, votes, traces, strict=True):

        def replay(src, record=r):
            return record["trials"][digest(src)]

        check, scripts = search(t, plans, vote, replay)
        if check != r or set(scripts) != set(r["trials"]):
            raise ValueError("Changed record")
        idx = policy.choice(t, plans, vote)
        choices.append(idx)
        extra += int(idx is not None and idx >= 4)
        for sid, s in scripts.items():
            if not policy.verdict(t, r["trials"][sid]):
                continue
            namespace = "Proof_" + sid[:16]
            name = namespace + ".join_" + t["key"]
            if name in manifest:
                raise ValueError("Repeated proof")
            manifest[name] = {
                "source": sid,
                "task": t["key"],
                "modes": [k for k, v in r["modes"].items() if v["success"] == sid],
            }
            sources.append("namespace " + namespace + "\n" + s + "end " + namespace + "\n")
    output(out / "JoinProofs.lean", "\n".join(sources).encode(), verify)
    same(out / "proofs.json", manifest, verify)
    if check_lean:
        certify(out, manifest)
    if not manifest:
        raise ValueError("No proof")
    details = {}
    for mode in policy.ALL:
        runs = [r["modes"][mode] for r in traces]
        wins = [len(v["calls"]) for v in runs if v["success"]]
        closed = [r["key"] for r, v in zip(traces, runs) if v["success"]]
        details[mode] = {
            "closed": closed,
            "by_budget": [sum(w <= i for w in wins) for i in range(1, 5)],
            "scripts": sum(len(v["calls"]) for v in runs),
            "compiler_ns": sum(v["work_ns"] for v in runs),
        }
        print(
            mode,
            details[mode]["by_budget"],
            details[mode]["scripts"],
            round(details[mode]["compiler_ns"] / 1e9, 2),
        )
    answered = {key for d in details.values() for key in d["closed"]}
    totals = {
        "stats": details,
        "distinct_solved": len(answered),
        "proofs": len(manifest),
        "unique_scripts": sum(len(r["trials"]) for r in traces),
        "distinct_compiler_ns": sum(v["ns"] for r in traces for v in r["trials"].values()),
        "packet_bytes": sum(len(encode(p["response"]).encode()) for p in entries),
        "mcp_seconds": sum(p["seconds"] for p in entries),
        "director": {
            "choices": dict(Counter(str(v) for v in choices)),
            "outside_four": extra,
            "tokens": sum(v["usage"]["total_tokens"] for v in votes),
            "seconds": sum(v["seconds"] for v in votes),
        },
        "reports": gate(out, dev, details, verify),
    }
    same(out / "summary.json", totals, verify)
    print("solved", len(answered), "proofs", len(manifest), "director", totals["director"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--check-lean", action="store_true")
    run(**vars(ap.parse_args()))
