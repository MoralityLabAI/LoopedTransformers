"""Select a fixed, deterministic, human-authored stratified Lean 4 v4.35.0 theorem
suite from `mathcan_v435_suite.json` (filtering out compiler-generated helper decls).

Writes `D:\lean_math_scale_01\data\mathcan_v435_eval_120.json` and records exact
source decl lines so standalone `lean.exe` + `#print axioms` verification works
identically to `soak03`.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

SUITE_IN = Path(r"D:\lean_math_scale_01\data\mathcan_v435_suite.json")
OUT_PATH = Path(r"D:\lean_math_scale_01\data\mathcan_v435_eval_120.json")

THM_DEF_PAT = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([A-Za-z_][\w']*)\b",
    re.M,
)


def parse_source_theorems(lean_file: Path) -> dict[str, int]:
    """Map short theorem name -> 1-indexed line number for genuine source theorems."""
    lines = lean_file.read_text(encoding="utf-8", errors="replace").splitlines()
    out: dict[str, int] = {}
    for idx, ln in enumerate(lines, 1):
        m = re.match(r"^\s*(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([A-Za-z_][\w']*)\b", ln)
        if m:
            name = m.group(1)
            if name not in out:
                out[name] = idx
    return out


def match_genuine_theorems(vf: dict) -> list[tuple[str, int]]:
    src = Path(vf["file"])
    src_map = parse_source_theorems(src)
    matched: list[tuple[str, int]] = []
    seen_short: set[str] = set()
    for full in vf["theorems"]:
        if "._" in full or ".eq_" in full or ".match_" in full or ".proof_" in full or "._sunfold" in full or "._unsafe" in full:
            continue
        short = full.split(".")[-1]
        if short in src_map and short not in seen_short:
            seen_short.add(short)
            matched.append((full, src_map[short]))
    return matched


def main() -> None:
    rng = random.Random(2027)
    data = json.loads(SUITE_IN.read_text(encoding="utf-8"))
    by_subset: dict[str, list[dict]] = {}
    for vf in data["verified_files"]:
        matched = match_genuine_theorems(vf)
        if not matched:
            continue
        sub = vf["subset"]
        for thm, ln in matched:
            by_subset.setdefault(sub, []).append({
                "subset": sub,
                "repo_tag": vf["repo_tag"],
                "rel": vf["rel"],
                "file": vf["file"],
                "tc": "4.35.0",
                "thm": thm,
                "decl_line": ln,
            })

    print("Genuine source-matched v4.35.0 theorems available:")
    for k, v in sorted(by_subset.items()):
        print(f"  {k:20s}: {len(v)}")

    # Stratified sample totaling ~120 theorems (deterministic seed=2027)
    quotas = {
        "gln_shtukas": 30,
        "gln_extrap": 30,
        "hodge": 15,         # take all available
        "rh_window": 20,
        "mathcan_core": 25,
    }
    selected: list[dict] = []
    for sub, q in quotas.items():
        pool = list(by_subset.get(sub, []))
        rng.shuffle(pool)
        selected.extend(pool[:q])

    # Group by file for fast persistent prove.exe sessions
    grouped: dict[str, dict] = {}
    for item in selected:
        f = item["file"]
        g = grouped.setdefault(f, {
            "cohort": "mathcan_v435",
            "family": item["subset"],
            "repo_tag": item["repo_tag"],
            "rel": item["rel"],
            "tc": "4.35.0",
            "file": f,
            "decl_lines": {},
        })
        g["decl_lines"][item["thm"]] = item["decl_line"]

    out_files = sorted(grouped.values(), key=lambda x: (x["family"], x["rel"]))
    counts_by_sub: dict[str, int] = {}
    for item in selected:
        counts_by_sub[item["subset"]] = counts_by_sub.get(item["subset"], 0) + 1

    OUT_PATH.write_text(json.dumps({
        "schema": "lean_math_scale_01.mathcan_v435_eval.v1",
        "toolchain": "4.35.0",
        "total_available_genuine": sum(len(v) for v in by_subset.values()),
        "available_by_subset": {k: len(v) for k, v in sorted(by_subset.items())},
        "total_selected": len(selected),
        "selected_by_subset": dict(sorted(counts_by_sub.items())),
        "files": out_files,
    }, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}: {len(selected)} theorems across {len(out_files)} files")
    print("Selected by subset:", counts_by_sub)


if __name__ == "__main__":
    main()
