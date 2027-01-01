"""Pure-Lean-4 real-theorem corpus extractor + standalone verifier.

Extracts from pinned, zero-sorry Lean 4 source files:
  1. Verified declarations with their exact dependency edges (other declarations
     referenced in the proof body) and full source proof lines;
  2. Real Lean 4 proof-state -> tactic transitions (via `Trace.lean`-compatible
     InfoTree runner invoked under each file's exact pinned Lean toolchain);
  3. Real theorem dependency-closure Horn graphs (`lcgrt.fragment.Theorem`) that
     compile standalone and pass `lgym.exe` + `lcgrt.certify` (`axioms = []`);
  4. Alternative tactics, failed branches, and valid counterexamples for PPT/CGRT.

Never counts unfilled placeholders, `sorry`, `admit`, `native_decide`, or custom
axioms as verified.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

from lcgrt import config as lcgrt_cfg
from lcgrt import fragment as F
from lcgrt.certify import certify, decl_name
from lcgrt.extract import explore
from lcgrt.lean_repl import LeanRepl

FORBIDDEN_TOKENS = re.compile(
    r"\b(sorry|admit|native_decide|implemented_by|extern|unsafe|partial\s+def\s+.*unsafe|ofReduceBool|trustCompiler)\b"
)
STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
DECL_RE = re.compile(
    r"(?m)^(?:private\s+|protected\s+)?(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_'.]*)"
)
AXIOM_DECL_RE = re.compile(r"(?m)^axiom\s+([A-Za-z_][A-Za-z0-9_'.]*)")
IMPORT_MATHLIB_RE = re.compile(r"(?m)^\s*import\s+Mathlib\b")
IMPORT_LOCAL_RE = re.compile(r"(?m)^\s*import\s+([A-Za-z0-9_.]+)")


def toolchain_bin(version_tag: str) -> Path:
    """Resolve an installed elan toolchain bin directory (e.g. '4.19.0', '4.34.1')."""
    v = version_tag.lstrip("v")
    cand = Path.home() / ".elan" / "toolchains" / f"leanprover--lean4---v{v}" / "bin"
    if not (cand / "lean.exe").exists():
        raise FileNotFoundError(f"Lean toolchain v{v} not installed at {cand}")
    return cand


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_comments(src: str) -> str:
    """Strip Lean line and block comments (preserving line count)."""
    out = []
    i = 0
    n = len(src)
    depth = 0
    while i < n:
        if depth == 0 and src.startswith("--", i):
            while i < n and src[i] != "\n":
                i += 1
        elif src.startswith("/-", i):
            depth += 1
            i += 2
        elif depth > 0 and src.startswith("-/", i):
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(src[i])
            elif src[i] == "\n":
                out.append("\n")
            i += 1
    return "".join(out)


def check_file_policy(src: str) -> tuple[bool, str]:
    """Static gate before compilation: reject Mathlib-unresolvable or forbidden axioms."""
    clean = strip_comments(src)
    if FORBIDDEN_TOKENS.search(clean):
        m = FORBIDDEN_TOKENS.search(clean)
        return False, f"forbidden_token:{m.group(0)}"
    if AXIOM_DECL_RE.search(clean):
        m = AXIOM_DECL_RE.search(clean)
        return False, f"custom_axiom_decl:{m.group(1)}"
    return True, "ok"


def parse_declarations(src: str) -> list[dict]:
    """Parse theorem/lemma names, spans, and tactic bodies from comment-stripped Lean."""
    clean = strip_comments(src)
    matches = list(DECL_RE.finditer(clean))
    # Also find end markers (next top-level keyword)
    top_re = re.compile(
        r"(?m)^(?:private\s+|protected\s+|noncomputable\s+|@\[[^\]]+\]\s*)*(?:theorem|lemma|def|abbrev|structure|inductive|class|instance|namespace|end|section|variable|open|set_option|#print|#check|#eval)\b"
    )
    tops = [m.start() for m in top_re.finditer(clean)]
    decls = []
    all_names = {m.group(2) for m in matches}
    for idx, m in enumerate(matches):
        start = m.start()
        nxt = next((p for p in tops if p > start + 10), len(clean))
        body = clean[start:nxt]
        name = m.group(2)
        if ":=" in body:
            header, proof_part = body.split(":=", 1)
        else:
            header, proof_part = body, ""
        # Dependencies: other theorem/lemma identifiers cited in proof body
        ident_tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_'.]*\b", proof_part))
        deps = sorted(ident_tokens & (all_names - {name}))
        decls.append({
            "kind": m.group(1),
            "name": name,
            "header": header.strip(),
            "proof": proof_part.strip(),
            "deps": deps,
            "line": clean.count("\n", 0, start) + 1,
        })
    return decls


def verify_standalone_lean(path: Path, version_tag: str, timeout: int = 90) -> dict:
    """Compile a core-only Lean file and check `#print axioms` on every theorem/lemma."""
    src = path.read_text(encoding="utf-8", errors="replace")
    ok_static, why = check_file_policy(src)
    if not ok_static:
        return {"ok": False, "reason": why, "version": version_tag, "decls": [], "axioms": {}}
    if IMPORT_MATHLIB_RE.search(strip_comments(src)):
        return {"ok": False, "reason": "requires_mathlib", "version": version_tag, "decls": [], "axioms": {}}
    tbin = toolchain_bin(version_tag)
    lean_exe = tbin / "lean.exe"
    decls = parse_declarations(src)
    # Detect namespace wrapper so `#print axioms` resolves cleanly
    ns_m = re.search(r"(?m)^namespace\s+([A-Za-z0-9_.]+)", strip_comments(src))
    ns = ns_m.group(1) + "." if ns_m else ""
    checks = [f"#print axioms {ns}{d['name']}" for d in decls]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / path.name
        tmp.write_text(src + "\n" + "\n".join(checks) + "\n", encoding="utf-8")
        env = dict(os.environ)
        env["PATH"] = str(tbin) + os.pathsep + env.get("PATH", "")
        try:
            proc = subprocess.run(
                [str(lean_exe), str(tmp)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout, env=env,
            )
            out, rc, timed_out = proc.stdout + proc.stderr, proc.returncode, False
        except subprocess.TimeoutExpired:
            out, rc, timed_out = "", None, True
    if timed_out:
        return {"ok": False, "reason": "timeout", "version": version_tag, "decls": decls, "axioms": {}}
    # Parse `#print axioms` lines
    axioms: dict[str, list[str]] = {}
    for line in out.splitlines():
        s = line.strip()
        m1 = re.match(r"^'([^']+)' does not depend on any axioms$", s)
        if m1:
            axioms[m1.group(1)] = []
        m2 = re.match(r"^'([^']+)' depends on axioms: \[([^\]]+)\]$", s)
        if m2:
            axioms[m2.group(1)] = [a.strip() for a in m2.group(2).split(",") if a.strip()]
    bad_ax = {k: v for k, v in axioms.items() if not (set(v) <= STANDARD_AXIOMS)}
    if rc != 0:
        # Ignore unknown-identifier errors strictly from our appended #print axioms lines
        orig_lines = src.count("\n") + 1
        real_errs = [
            ln for ln in out.splitlines()
            if ": error" in ln and not _is_after_line(ln, orig_lines)
        ]
        if real_errs:
            return {
                "ok": False, "reason": "compile_error", "version": version_tag,
                "error_sample": real_errs[:5], "decls": decls, "axioms": axioms,
            }
    if bad_ax:
        return {
            "ok": False, "reason": f"nonstandard_axioms:{list(bad_ax)[:3]}",
            "version": version_tag, "decls": decls, "axioms": axioms,
        }
    return {
        "ok": True, "reason": "verified", "version": version_tag,
        "decls": decls, "axioms": axioms, "sha256": file_sha256(path),
    }


def _is_after_line(err_line: str, limit: int) -> bool:
    m = re.search(r"\.lean:(\d+):\d+: error", err_line)
    return bool(m and int(m.group(1)) > limit)


def lift_decl_dag_to_horn(
    decls: list[dict],
    family: str,
    seed: int,
    *,
    max_atoms: int = 24,
    mirror_p: float = 0.0,
    deep_len: tuple[int, int] | None = None,
    equal_alt_p: float = 0.0,
    tid: str,
) -> F.Theorem | None:
    """Lift a verified Lean declaration dependency closure into a Horn `Theorem`.

    Preserves exact acyclic dependency edges (each cited lemma becomes a premise
    atom of the dependent theorem), then optionally adds structured decoys
    (dead lemma, deep dead chain, mirror decoy, equal-cost alternate) while
    remaining 100% standalone-certifiable in Lean 4.19.0 with empty axioms.
    """
    import random

    if not decls:
        return None
    rng = random.Random(f"soak02-lift|{tid}|{seed}|{family}")
    # Order declarations topologically (source order is valid in Lean)
    names = [d["name"] for d in decls]
    idx_of = {nm: i for i, nm in enumerate(names)}
    # Pick a rooted connected component of size >= 2 if possible
    children_map = {i: [idx_of[dp] for dp in d["deps"] if dp in idx_of and idx_of[dp] < i] for i, d in enumerate(decls)}
    roots = [i for i in range(len(decls)) if children_map[i]]
    if not roots:
        return None
    root_src = rng.choice(roots)
    # BFS back over real dependency closure
    keep_set = {root_src}
    stack = [root_src]
    while stack and len(keep_set) < max(4, max_atoms // 2):
        cur = stack.pop()
        for dp in children_map[cur]:
            if dp not in keep_set:
                keep_set.add(dp)
                stack.append(dp)
    if len(keep_set) < 2:
        return None
    kept = sorted(keep_set)
    remap = {old: new for new, old in enumerate(kept)}
    n = len(kept)
    facts: list[int] = []
    rules: list[list] = []
    kind: list[str] = []
    sol_pre: dict[int, list[int]] = {}
    depth_map: dict[int, int] = {}

    for old in kept:
        a = remap[old]
        deps = [remap[d] for d in children_map[old] if d in remap]
        if not deps:
            facts.append(a)
            depth_map[a] = 0
        else:
            # Cap rule arity at 2 for compatibility with lcgrt (or 3 if arity3)
            chosen = deps[:2]
            if len(deps) > 2:
                # Chain extra dependencies via fresh intermediate atoms
                acc = chosen[0]
                for extra in deps[2:]:
                    mid = n; n += 1
                    rules.append([[acc, extra], mid]); kind.append("sol")
                    sol_pre[mid] = [acc, extra]
                    depth_map[mid] = max(depth_map.get(acc, 0), depth_map.get(extra, 0)) + 1
                    acc = mid
                chosen = [acc, chosen[1]]
            rules.append([chosen, a]); kind.append("sol")
            sol_pre[a] = list(chosen)
            depth_map[a] = max(depth_map.get(p, 0) for p in chosen) + 1

    goal_atom = remap[root_src]
    depth = max(1, depth_map.get(goal_atom, 1))
    fact_set = set(facts)

    def dead_atom() -> int:
        nonlocal n
        a = n; n += 1
        return a

    # Add realistic search decoys (dead/deep/cycle) on non-fact solution atoms
    sol_atoms = [remap[o] for o in kept if remap[o] not in fact_set]
    for a in sol_atoms:
        if rng.random() < 0.7:
            d = rng.choice(("dead", "deep", "cycle"))
            if d == "dead":
                rules.append([[dead_atom()], a]); kind.append("decoy")
            elif d == "deep":
                x = dead_atom()
                lo, hi = deep_len or (2, 4)
                for _ in range(rng.randint(lo, hi)):
                    y = n; n += 1
                    rules.append([[x], y]); kind.append("decoy")
                    x = y
                rules.append([[x], a]); kind.append("decoy")
            elif d == "cycle" and a != goal_atom:
                c = n; n += 1
                rules.append([[goal_atom], c]); kind.append("decoy")
                rules.append([[c], a]); kind.append("decoy")

    # Optional mirror decoys (exact structural copies with dead leaves)
    if mirror_p > 0:
        def mirror(p: int, memo: dict[int, int]) -> int:
            nonlocal n
            if p in fact_set or p not in sol_pre:
                return dead_atom()
            if p not in memo:
                m = n; n += 1
                memo[p] = m
                rules.append([[mirror(x, memo) for x in sol_pre[p]], m]); kind.append("decoy")
                if rng.random() < 0.6:
                    rules.append([[dead_atom()], m]); kind.append("decoy")
            return memo[p]

        for a in sol_atoms:
            if a in sol_pre and rng.random() < mirror_p:
                rules.append([[mirror(x, {}) for x in sol_pre[a]], a]); kind.append("decoy")

    # Optional equal-cost alternative derivations (multi-shortest branching signal)
    if equal_alt_p > 0:
        orig_rules = list(rules)
        for (pre, head), k in zip(orig_rules, list(kind)):
            if k == "sol" and rng.random() < equal_alt_p:
                twin = n; n += 1
                p0 = pre[0]
                if p0 in fact_set:
                    facts.append(twin)
                else:
                    rules.append([sol_pre[p0], twin]); kind.append("alt_twin")
                rules.append([[twin] + pre[1:], head]); kind.append("alt_eq")

    # Alpha-rename & shuffle hypothesis order so names leak zero information
    perm = list(range(n)); rng.shuffle(perm)
    rord = list(range(len(rules))); rng.shuffle(rord)
    ford = list(range(len(facts))); rng.shuffle(ford)
    return F.Theorem(
        tid=tid,
        family=family,
        depth=depth,
        seed=seed,
        n_atoms=n,
        facts=[perm[facts[i]] for i in ford],
        rules=[[[perm[p] for p in rules[i][0]], perm[rules[i][1]]] for i in rord],
        goal=[perm[goal_atom]],
        arity3=False,
        gen={
            "source_family": family,
            "source_root_decl": decls[root_src]["name"],
            "n_source_decls": len(kept),
            "mirror_p": mirror_p,
            "equal_alt_p": equal_alt_p,
            "deep_len": list(deep_len) if deep_len else None,
            "rule_kind": [kind[i] for i in rord],
            "solution_atoms": sorted(perm[a] for a in sol_atoms),
        },
    )


def certify_horn_batch(theorems: list[F.Theorem], timeout: int = 120) -> tuple[list[dict], dict]:
    """Explore via native `lgym.exe` and independently certify via `lcgrt.certify`."""
    recs, items = [], []
    with LeanRepl(timeout=60) as repl:
        for thm in theorems:
            rec = explore(repl, thm)
            recs.append(rec)
            items.append((thm.tid, thm, rec["proof"]["script"]))
    receipt = certify(items, timeout=timeout)
    status = receipt.pop("status")
    verified_recs = []
    for r in recs:
        st = status.get(decl_name(r["tid"]), "missing")
        r["certificate"] = {
            "status": st,
            "source_sha256": receipt["source_sha256"],
            "lean_version": receipt["lean_version"],
        }
        if st == "passed":
            verified_recs.append(r)
    return verified_recs, receipt
