"""Build a clean, deduplicated, zero-Mathlib Lean 4 v4.35.0 holdout suite from
MathCan, gln-wt-mathcan (research/gln-math-extrapolations-01), and
gln-wt-mathcan-shtukas (research/gln-ecc-assurance-01), verified live via prove.exe.

Also builds an anti-contamination index (basenames + normalized theorem headers +
SHA-256 hashes) spanning MathCan, both gln worktrees, TwinGoldFqt, and soak03 fresh_suite.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROVE_EXE = Path(r"D:\lean_math_scale_01\prove_4.35.0\.lake\build\bin\prove.exe")
TC_ROOT = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.35.0"
OUT_DIR = Path(r"D:\lean_math_scale_01\data")

REPOS = [
    ("mathcan_main", Path.home() / "OneDrive" / "Documents" / "GitHub" / "MathCan"),
    ("gln_extrap", Path.home() / ".gemini" / "antigravity" / "scratch" / "gln-wt-mathcan"),
    ("gln_shtukas", Path.home() / ".gemini" / "antigravity" / "scratch" / "gln-wt-mathcan-shtukas"),
]
TWINGOLD_ROOT = Path.home() / ".gemini" / "antigravity" / "scratch" / "TwinGoldFqt"
SOAK03_SUITE = Path(r"D:\lean_cgrt_soak03\fresh_suite.json")

IMP_PAT = re.compile(r"^\s*(?:public\s+)?import\s+(\S+)", re.M)
THM_HEADER_PAT = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:private\s+|protected\s+|noncomputable\s+)*(?:theorem|lemma)\s+([A-Za-z_][\w']*)",
    re.M,
)


def norm_stmt(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def classify_subset(rel: str, tag: str) -> str:
    low = rel.lower()
    if "shtuka" in low or "eccassurance" in low:
        return "gln_shtukas"
    if any(k in low for k in ["glnasymptotic", "glngates", "glntensor", "glncodes", "spectralgeometry", "hadwiger"]):
        return "gln_extrap"
    if "hodge" in low:
        return "hodge"
    if any(k in low for k in ["rh", "riemann", "zeta", "weil", "alpoge", "prime", "siegel", "mertens", "explicit"]):
        return "rh_window"
    if tag == "gln_shtukas":
        return "gln_shtukas_other"
    if tag == "gln_extrap":
        return "gln_extrap_other"
    return "mathcan_core"


def test_prove_file(lean_file: Path, timeout_s: int = 45) -> dict[str, Any]:
    env = dict(os.environ)
    env["LEAN_SYSROOT"] = str(TC_ROOT)
    env["PATH"] = str(TC_ROOT / "bin") + os.pathsep + env.get("PATH", "")
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            [str(PROVE_EXE), str(lean_file)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.stdout is not None and proc.stdin is not None
        line = proc.stdout.readline()
        if not line:
            proc.kill()
            err = proc.stderr.read() if proc.stderr else ""
            return {"ok": False, "error": err.strip()[:200], "theorems": [], "wall_s": round(time.perf_counter() - t0, 2)}
        ready = json.loads(line)
        proc.stdin.write('{"cmd":"list"}\n')
        proc.stdin.flush()
        l2 = proc.stdout.readline()
        proc.stdin.write('{"cmd":"quit"}\n')
        proc.stdin.flush()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        if not l2:
            return {"ok": False, "error": "list_eof", "theorems": [], "wall_s": round(time.perf_counter() - t0, 2)}
        thms = json.loads(l2).get("theorems", [])
        return {"ok": True, "ready": ready, "theorems": thms, "wall_s": round(time.perf_counter() - t0, 2)}
    except Exception as e:
        return {"ok": False, "error": str(e)[:200], "theorems": [], "wall_s": round(time.perf_counter() - t0, 2)}


def extract_theorem_names_for_decontam(text: str) -> list[str]:
    out = []
    for m in re.finditer(
        r"(?:theorem|lemma)\s+([A-Za-z_][\w']*)(.*?)(?::=\s*by\b|:=)",
        text,
        re.S,
    ):
        sig = m.group(1) + " " + m.group(2)[:300]
        out.append(hashlib.sha256(norm_stmt(sig).encode("utf-8")).hexdigest()[:16])
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen_sha: set[str] = set()
    decontam_basenames: set[str] = set()
    decontam_file_sha: set[str] = set()
    decontam_thm_hashes: set[str] = set()
    decontam_thm_names: set[str] = set()

    # 1. Index ALL holdout repos (including Mathlib-dep and TwinGoldFqt) for strict decontamination
    candidates: list[dict[str, Any]] = []
    repo_stats: dict[str, Any] = {}
    for tag, root in REPOS + [("twingold_fqt", TWINGOLD_ROOT)]:
        files = sorted(p for p in root.rglob("*.lean") if ".lake" not in p.parts)
        n_init_only = 0
        n_added = 0
        for f in files:
            raw = f.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            txt = raw.decode("utf-8", errors="replace")
            decontam_basenames.add(f.name.lower())
            decontam_file_sha.add(sha)
            for m in THM_HEADER_PAT.finditer(txt):
                if len(m.group(1)) >= 8:
                    decontam_thm_names.add(m.group(1).lower())
            for h in extract_theorem_names_for_decontam(txt):
                decontam_thm_hashes.add(h)

            if tag == "twingold_fqt":
                continue
            imps = IMP_PAT.findall(txt)
            is_init_only = all(i.startswith(("Init", "Std")) for i in imps)
            if is_init_only:
                n_init_only += 1
                if sha not in seen_sha:
                    seen_sha.add(sha)
                    rel = str(f.relative_to(root)).replace("\\", "/")
                    candidates.append({
                        "repo_tag": tag,
                        "rel": rel,
                        "file": str(f),
                        "sha256": sha,
                        "subset": classify_subset(rel, tag),
                        "bytes": len(raw),
                        "imports": imps,
                    })
                    n_added += 1
        repo_stats[tag] = {"total_files": len(files), "init_only_files": n_init_only, "dedup_added": n_added}

    # Add soak03 fresh_suite files to decontamination index
    if SOAK03_SUITE.exists():
        fs = json.loads(SOAK03_SUITE.read_text(encoding="utf-8"))
        for item in fs:
            p = Path(item["file"])
            decontam_basenames.add(p.name.lower())
            if p.exists():
                raw = p.read_bytes()
                decontam_file_sha.add(hashlib.sha256(raw).hexdigest())
                txt = raw.decode("utf-8", errors="replace")
                for m in THM_HEADER_PAT.finditer(txt):
                    if len(m.group(1)) >= 8:
                        decontam_thm_names.add(m.group(1).lower())
                for h in extract_theorem_names_for_decontam(txt):
                    decontam_thm_hashes.add(h)

    decontam_out = OUT_DIR / "holdout_decontam_index.json"
    decontam_out.write_text(json.dumps({
        "n_basenames": len(decontam_basenames),
        "n_file_sha": len(decontam_file_sha),
        "n_thm_hashes": len(decontam_thm_hashes),
        "n_thm_names_ge8": len(decontam_thm_names),
        "basenames": sorted(decontam_basenames),
        "file_sha": sorted(decontam_file_sha),
        "thm_hashes": sorted(decontam_thm_hashes),
    }, indent=2), encoding="utf-8")
    print(f"Wrote decontam index: {len(decontam_basenames)} basenames, {len(decontam_file_sha)} files, {len(decontam_thm_hashes)} thm hashes", flush=True)
    print(f"Unique Init/Std-only MathCan/GLN/Shtukas candidate files to probe with prove.exe: {len(candidates)}", flush=True)

    # 2. Verify each candidate Init/Std-only file live with prove_4.35.0/prove.exe
    verified_files = []
    failed_files = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(test_prove_file, Path(c["file"])): c for c in candidates}
        for i, fut in enumerate(as_completed(futs), 1):
            c = futs[fut]
            res = fut.result()
            if res["ok"] and res["theorems"]:
                c["n_theorems"] = len(res["theorems"])
                c["theorems"] = res["theorems"]
                c["probe_wall_s"] = res["wall_s"]
                verified_files.append(c)
            else:
                failed_files.append({"repo_tag": c["repo_tag"], "rel": c["rel"], "error": res.get("error", "no_theorems"), "wall_s": res["wall_s"]})
            if i % 25 == 0 or i == len(candidates):
                print(f"  probed {i}/{len(candidates)} | ok={len(verified_files)} fail={len(failed_files)}", flush=True)

    verified_files.sort(key=lambda x: (x["subset"], x["rel"]))
    by_subset: dict[str, dict[str, int]] = {}
    for vf in verified_files:
        s = by_subset.setdefault(vf["subset"], {"files": 0, "theorems": 0})
        s["files"] += 1
        s["theorems"] += vf["n_theorems"]

    suite_out = OUT_DIR / "mathcan_v435_suite.json"
    suite_out.write_text(json.dumps({
        "toolchain": "4.35.0",
        "repo_stats": repo_stats,
        "verified_files_count": len(verified_files),
        "verified_theorems_total": sum(v["n_theorems"] for v in verified_files),
        "failed_files_count": len(failed_files),
        "by_subset": by_subset,
        "verified_files": verified_files,
        "failed_files": failed_files,
    }, indent=2), encoding="utf-8")
    print("DONE! Verified v4.35.0 suite:", len(verified_files), "files,", sum(v["n_theorems"] for v in verified_files), "theorems")
    print("By subset:", json.dumps(by_subset, indent=2))


if __name__ == "__main__":
    main()
