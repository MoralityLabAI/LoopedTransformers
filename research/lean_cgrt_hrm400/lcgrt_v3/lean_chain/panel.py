"""Audit coverage on unsealed statement prefixes and replay host-bound MCP receipts."""

import argparse
import json
from pathlib import Path

from lcgrt_v3.lean_guidance.split import problems
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_mesh.service import custom_problem

from .corpus import MODES, digest, save
from .logic import Unsupported, compile_prefix
from .rank import TRAINED, load
from .search import solve
from .service import reconstruct


def certify_record(folder, p, mode, expected):
    base = folder / (mode + "-mcp")
    r = json.loads((base / "chain.json").read_bytes())
    cert = r["cert"]
    data = r["packet"]
    budget = data["budget"]
    spine, proof = reconstruct(p.prefix, mode, budget, data)
    source = source_for(p, proof)
    if (
        not proof
        or expected["steps"] != data["steps"]
        or expected["proof"] != proof
        or spine != r["spine"]
        or proof != r["proof"]
        or r["model_calls"]
        or r["name"] != p.name
        or not r["accepted"]
        or not cert["passed"]
        or set(cert["axioms"]) - {"propext", "Classical.choice", "Quot.sound"}
        or digest(source) != cert["source_sha256"]
        or (base / "proof.lean").read_bytes() != source.encode()
    ):
        raise ValueError("Certificate or replay mismatch")
    return digest(source)


def audit(root, folder, custom):
    p = custom_problem(custom)
    models = {mode: load(folder, mode) for mode in TRAINED}
    records = []
    matched = 0
    for src in ["fresh/queries.json", "branch24/search.json"]:
        for task in problems(root / src).values():
            row = {"key": task.key, "source": digest(task.prefix), "group": src}
            records.append(row)
            try:
                g = compile_prefix(task.prefix)
            except Unsupported as err:
                row.update(status="unsupported", reason=str(err))
                continue
            runs = {mode: solve(g, mode, 24, models.get(mode)) for mode in MODES}
            row.update(status="compiled", runs=runs, edges=len(g.edges))
            if task.prefix.replace("\r\n", "\n").rstrip() != p.prefix.rstrip():
                continue
            matched += 1
            hashes = {mode: certify_record(folder, p, mode, runs[mode]) for mode in ("loop", "plan")}
            row["verified_sources"] = hashes
            row["dependency_checks"] = {}
            for name in g.facts.values():
                pruned = compile_prefix(task.prefix, omit_facts={name})
                row["dependency_checks"][name] = bool(solve(pruned, "plan", 24)["proof"])
            row["earlier"] = {}
            for mode in ("loop", "name"):
                data = json.loads((root / "paired-typed" / f"{task.key}-{mode}.json").read_bytes())
                row["earlier"][mode] = {
                    k: data[k] for k in ["accepted", "kernel_calls", "model_calls", "model_tokens", "stop"]
                }
                row["earlier"][mode]["outputs"] = [
                    q["model_text"] for q in data["queries"] if "model_text" in q
                ]
            print(task.name, {mode: len(r["steps"]) for mode, r in runs.items()}, hashes)
    if matched != 1 or len(records) != 48 or len({r["key"] for r in records}) != 48:
        raise ValueError("Wrong development panel")
    save(folder / "panel.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "folder", "custom"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
