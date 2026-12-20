"""Replay the actual closed-loop schedules from the checked attempt ledger."""

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from .host import digest, line, save
from .proofs import create
from .search import Ledger, panel, require, search
from .service import MODES, Adviser


async def audit(root):
    manifest = json.loads((root / "manifest.json").read_text())
    tasks = panel(root)
    require(manifest["names"] == [t["target"] for t in tasks])
    for k in ("types.jsonl", "workers.json", "scopes.jsonl", "signatures.jsonl"):
        require(digest(root / k) == manifest[k])
    for k in ("PLAN.md", "registration.json"):
        require(digest(Path(__file__).with_name(k)) == manifest[k])
    tutor = json.loads((root / "workers.json").read_text())
    for k in ("teachers.jsonl", "labels.jsonl"):
        require(tutor[k] == digest(root / k))
    create(root, True)
    adviser = Adviser(root)
    require(all(p["target"] not in adviser.index.items for p in tasks))
    hits = {
        k: Counter(
            {"solved": 0, "by4": 0, "by8": 0, "actions": 0, "nonempty_bytes": 0, "nontrivial": 0, "multi": 0}
        )
        for k in MODES
    }
    pairs = []
    successes = []
    fingerprints = []
    total = Counter()
    for i, p in enumerate(tasks):
        source = root / "cases" / f"{i:03d}.json"
        fingerprints.append(digest(source))
        r = json.loads(source.read_text(encoding="utf8"))
        old = {line(k): v for k, v in r["checked"]}
        ledger = Ledger(p, lambda _, paths, old=old: [old[line(path)] for path in paths])
        winning = {}
        for k in MODES:
            run = await search(ledger, k, adviser)
            require(line(run) == line(r["policies"][k]))
            path = run["winner"]
            tried = sum(len(g["actions"]) for g in run["rounds"])
            require(tried <= 12)
            hits[k]["actions"] += tried
            hits[k]["nonempty_bytes"] += sum(g["bytes"] for g in run["rounds"])
            if path is not None:
                hits[k].update(
                    solved=1,
                    by4=int(tried <= 4),
                    by8=int(tried <= 8),
                    nontrivial=int(bool(path)),
                    multi=int(len(path) > 1),
                )
                winning[k] = path
        require(line(list(ledger.data.items())) == line(r["checked"]))
        for path, proof in ledger.data.items():
            total[proof["status"]] += 1
            require(
                all(
                    adviser.index.items[lemma].module in adviser.index.scopes[p["origin"]]
                    for _, lemma in path
                )
            )
            if proof["status"] == "solved":
                require(p["target"] not in proof["used"])
        if winning:
            successes.append({"id": i, "target": p["target"], "module": p["origin"], "wins": winning})
        pairs.append(
            {
                "case_id": p["target"],
                "root_id": p["origin"],
                "candidate_correct": int("mesh" in winning),
                "control_correct": int("shape" in winning),
            }
        )
    save(root / "hashes.json", line(fingerprints) + "\n")
    save(root / "paired.jsonl", "".join(line(p) + "\n" for p in pairs))
    save(root / "proofs.jsonl", "".join(line(p) + "\n" for p in successes))
    report = {
        "sources": len({p["origin"] for p in tasks}),
        "total": len(tasks),
        "ledger": dict(total),
        "any": len(successes),
        "policies": hits,
        "discordance": Counter(str(p["candidate_correct"]) + str(p["control_correct"]) for p in pairs),
        "ledger_sha256": digest(root / "hashes.json"),
        "pair_sha256": digest(root / "paired.jsonl"),
    }
    save(root / "report.json", json.dumps(report, indent=2) + "\n")
    print(line(report))


if __name__ == "__main__":
    asyncio.run(audit(Path(sys.argv[1])))
