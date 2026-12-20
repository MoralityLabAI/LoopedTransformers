"""Post-selection evidence, clustered by source module, through the repository FSI-01 bridge."""

import argparse
import json
from pathlib import Path

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_router.split import read

from .additional import compare
from .assess import retrieval
from .data import read_lines

COMPARISONS = (
    ("retrieval", "graph", "trm"),
    ("retrieval", "graph", "single"),
    ("retrieval", "graph", "linear"),
    ("retrieval", "graph", "lexical"),
    ("proof", "local_graph", "local_trm"),
    ("proof", "local_graph", "compose_mesh"),
    ("proof", "compose_mesh", "mesh"),
    ("additional", "graph", "trm"),
    ("additional", "graph", "lexical"),
    ("additional", "graph", "single"),
    ("additional", "hybrid", "trm"),
    ("additional", "hybrid", "lexical"),
    ("additional", "graph", "original_graph"),
)


def cases(panel, kind, a, b):
    def hit(row, mode):
        if kind != "proof":
            return row["scores"][mode]["first"]
        return int(bool(row["runs"][mode]["winner"]))

    return [
        {
            "case_id": r["key"],
            "root_id": r["module"],
            "candidate_correct": hit(r, a),
            "control_correct": hit(r, b),
        }
        for r in panel
    ]


def run(folder, check=False, verify_fsi=True):
    _, panels = retrieval(folder)
    trials = read(folder / "proofs.json")["panel"]
    _, extra = compare(folder, read_lines(folder / "hybrid.jsonl"))
    for item, raw in zip(extra, panels["novel"], strict=True):
        if item["key"] != raw["key"]:
            raise ValueError("Unpaired analysis")
        item["scores"]["original_graph"] = raw["scores"]["graph"]
    sets = {"retrieval": panels["novel"], "additional": extra, "proof": trials}
    for kind, a, b in COMPARISONS:
        name = kind + "-" + a + "-vs-" + b
        rows = cases(sets[kind], kind, a, b)
        scope = {
            "schema_version": 1,
            "experiment_id": name,
            "target_population": "Unsealed local references with 4+ choices"
            if kind != "proof"
            else "Two unsealed development strata, up to 3 attempts per theorem",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.05",
            "planned_comparisons": len(COMPARISONS),
            "hypothesis_preregistered": False,
            "sealed_readout": False,
            "clusters_independent": False,
            "exchangeable_pair_labels": False,
        }
        dest = folder / "evidence" / name
        blob = "".join(json.dumps(r) + "\n" for r in rows).encode()
        if check:
            if read(dest / "scope.json") != scope or (dest / "paired.jsonl").read_bytes() != blob:
                raise ValueError("Paired outcomes changed")
        else:
            dest.mkdir(parents=True, exist_ok=False)
            save(dest / "scope.json", scope)
            (dest / "paired.jsonl").write_bytes(blob)
        if verify_fsi:
            from research_gym.scripts.evalmath_fsi_gate import score

            result = score(dest / "paired.jsonl", dest / "scope.json")
            if check:
                if read(dest / "report.json") != result:
                    raise ValueError("Changed FSI-01 evidence")
            else:
                save(dest / "report.json", result)
            print(name, result["candidate_only"], result["baseline_only"], result["verdict"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
