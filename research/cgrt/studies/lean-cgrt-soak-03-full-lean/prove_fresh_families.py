"""Full multi-step Lean 4 proof evaluation on fresh, disjoint theorem families.

Strictly zero synthetic graphs, zero sorry/admit/native_decide, zero theorem
self-reference (pre-theorem Environment in `prove.exe`). Every claimed proof is
additionally re-verified standalone via the pinned `lean.exe` with `#print axioms`.

Policies compared at matched per-theorem Lean tactic-evaluation budget (`--budget`):
  - auto              : Init-only tactic pool ordered by train-split frequency
  - <name>            : TacticLM beam (k=8) conditioned on real Lean `goals_before`
  - <name>+auto       : strictly interleaved (model_1, auto_1, model_2, auto_2, ...)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

STD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN = re.compile(
    r"\b(sorry|admit|native_decide|unsafe|implemented_by|extern|run_tac|run_cmd|"
    r"run_meta|by_elab|set_option|ofReduceBool|trustCompiler)\b|#|IO\."
)
GENERIC_FALLBACK = [
    "decide", "omega", "rfl", "simp", "trivial", "assumption",
    "constructor", "intro h", "intro n", "intro a", "intro x",
    "cases h", "left", "right", "exact rfl", "exact absurd h (by decide)",
    "intro h; exact h", "simp; decide", "simp; omega", "intros; decide",
    "intros; omega", "intros; rfl", "intros; simp", "intros; assumption",
    "intros; constructor", "apply And.intro", "exact And.intro rfl rfl",
    "ext; decide", "ext; omega", "funext; rfl", "by_contra h",
]


def load_auto_pool(real_tlm_manifest: Path | None) -> list[str]:
    """Generic safe Init-only tactics ordered by train-split frequency (zero test peeking)."""
    pool: list[str] = []
    # Only keep context-free tactics (no leaked project-specific hypothesis/lemma names)
    safe_head = {
        "rfl", "decide", "omega", "simp", "trivial", "assumption", "constructor",
        "intro", "intros", "cases", "left", "right", "contradiction", "exfalso",
        "ext", "funext", "by_contra", "exact", "apply",
    }
    generic_ok = set(GENERIC_FALLBACK)
    if real_tlm_manifest and real_tlm_manifest.exists():
        m = json.loads(real_tlm_manifest.read_text(encoding="utf-8"))
        for tac, _cnt in m.get("top_30_train_tactics", []):
            t = re.sub(r"\s+", " ", tac.strip())
            if t in generic_ok and t not in pool:
                pool.append(t)
            elif t.split()[0] in {"rfl", "decide", "omega", "grind", "split", "simp", "trivial", "assumption", "constructor", "contradiction", "exfalso"} and len(t) <= 16 and t not in pool and not FORBIDDEN.search(t):
                pool.append(t)
    for t in GENERIC_FALLBACK:
        if t not in pool:
            pool.append(t)
    return pool


class ProveClient:
    """Persistent JSON-lines client to native `prove.exe` for one Lean file."""

    def __init__(self, prove_root: Path, tc: str, lean_file: Path):
        self.tc = tc
        self.lean_file = lean_file
        self.exe = prove_root / f"prove_{tc}" / ".lake" / "build" / "bin" / "prove.exe"
        self.tc_root = Path.home() / ".elan" / "toolchains" / f"leanprover--lean4---v{tc}"
        self.proc: subprocess.Popen[str] | None = None
        self.ready: dict[str, Any] = {}
        self.calls = 0

    def __enter__(self) -> "ProveClient":
        env = dict(os.environ)
        env["LEAN_SYSROOT"] = str(self.tc_root)
        env["PATH"] = str(self.tc_root / "bin") + os.pathsep + env.get("PATH", "")
        self.proc = subprocess.Popen(
            [str(self.exe), str(self.lean_file)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"prove.exe died on startup ({self.tc}, {self.lean_file.name}): {err[:400]}")
        self.ready = json.loads(line)
        return self

    def __exit__(self, *exc) -> None:
        if self.proc is not None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write('{"cmd":"quit"}\n')
                self.proc.stdin.flush()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            self.proc = None

    def restart(self) -> None:
        self.__exit__()
        self.__enter__()

    def req(self, obj: dict[str, Any]) -> dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        try:
            self.proc.stdin.write(json.dumps(obj) + "\n")
            self.proc.stdin.flush()
            ln = self.proc.stdout.readline()
        except Exception:
            ln = ""
        if not ln:
            return {"ok": False, "error": "prove_eof", "crashed": True}
        return json.loads(ln)

    def list_theorems(self) -> list[str]:
        return self.req({"cmd": "list"}).get("theorems", [])

    def start(self, thm: str) -> dict[str, Any]:
        return self.req({"cmd": "start", "thm": thm})

    def step(self, sid: int, tactic: str, hb: int = 50000) -> dict[str, Any]:
        self.calls += 1
        return self.req({"cmd": "step", "sid": sid, "tactic": tactic, "hb": hb})


def to_forall_header(hdr: str) -> str | None:
    """Move top-level binders before `:` to `∀` after `:`; identical kernel Expr type."""
    m = re.match(r"^(\s*(?:@\[.*?\]\s*)?(?:private\s+|protected\s+)?(?:theorem|lemma)\s+\S+)(.*)$", hdr, re.S)
    if not m:
        return None
    head, rest = m.group(1), m.group(2)
    depth = 0
    binders_end = None
    for i, ch in enumerate(rest):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            binders_end = i
            break
    if binders_end is None:
        return None
    bstr = rest[:binders_end].strip()
    ret = rest[binders_end + 1:].strip()
    if not bstr:
        return hdr
    return f"{head} : ∀ {bstr}, {ret}"


def _run_lean_check(tc: str, check_src: str, short: str) -> dict[str, Any]:
    tc_root = Path.home() / ".elan" / "toolchains" / f"leanprover--lean4---v{tc}"
    lean_exe = tc_root / "bin" / "lean.exe"
    env = dict(os.environ)
    env["LEAN_SYSROOT"] = str(tc_root)
    env["PATH"] = str(tc_root / "bin") + os.pathsep + env.get("PATH", "")
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(check_src)
        tp = Path(tf.name)
    try:
        r = subprocess.run([str(lean_exe), str(tp)], capture_output=True, text=True, timeout=60, env=env, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"verified": False, "reason": "lean_timeout"}
    finally:
        tp.unlink(missing_ok=True)
    out = r.stdout + "\n" + r.stderr
    if r.returncode != 0:
        return {"verified": False, "reason": f"lean_rc_{r.returncode}", "msg": out.strip()[:240]}
    axioms: list[str] = []
    for ln in out.splitlines():
        if "depends on axioms:" in ln:
            rhs = ln.split("depends on axioms:", 1)[1].strip().strip("[]")
            axioms = [a.strip() for a in rhs.split(",") if a.strip()]
    bad_ax = sorted(set(axioms) - STD_AXIOMS)
    if bad_ax:
        return {"verified": False, "reason": f"non_standard_axioms:{bad_ax}", "axioms": axioms}
    return {"verified": True, "axioms": axioms}


def standalone_lean_verify(tc: str, src_file: Path, thm_name: str, tactics: list[str], decl_line: int | None) -> dict[str, Any]:
    """Independent standalone `lean.exe` check with `#print axioms` (zero sorry/admit)."""
    script_joined = "\n  ".join(tactics)
    if FORBIDDEN.search(script_joined):
        return {"verified": False, "reason": "forbidden_tactic"}
    raw = src_file.read_text(encoding="utf-8").replace("\r\n", "\n")
    lines = raw.splitlines()
    short = thm_name.split(".")[-1]
    pat = re.compile(rf"^\s*(?:@\[.*?\]\s*)?(?:private\s+|protected\s+)?(?:theorem|lemma)\s+{re.escape(short)}\b")
    start_idx = None
    if decl_line is not None and 1 <= decl_line <= len(lines):
        for i in range(max(0, decl_line - 6), min(len(lines), decl_line + 2)):
            if pat.search(lines[i]):
                start_idx = i
                break
    if start_idx is None:
        for i, ln in enumerate(lines):
            if pat.search(ln):
                start_idx = i
                break
    if start_idx is None:
        return {"verified": False, "reason": "theorem_header_not_found"}
    hdr_end = None
    header_chunk = ""
    for i in range(start_idx, min(len(lines), start_idx + 25)):
        m_by = re.search(r":=\s*by\b", lines[i])
        if m_by:
            pos = m_by.start()
            header_chunk = "\n".join(lines[start_idx:i] + [lines[i][:pos]])
            hdr_end = i
            break
    if hdr_end is None:
        for i in range(start_idx, min(len(lines), start_idx + 25)):
            if ":=" in lines[i] and not lines[i].lstrip().startswith(("let ", "have ")):
                pos = lines[i].index(":=")
                header_chunk = "\n".join(lines[start_idx:i] + [lines[i][:pos]])
                hdr_end = i
                break
    if hdr_end is None:
        return {"verified": False, "reason": "assign_not_found"}
    prefix = "\n".join(lines[:start_idx])
    # Try exact original header first; if tactic relies on pre-intro ∀ type (matching `prove.exe`),
    # verify the definitionally identical ∀-binder form.
    v1 = _run_lean_check(tc, f"{prefix}\n{header_chunk} := by\n  {script_joined}\n\n#print axioms {short}\n", short)
    if v1.get("verified"):
        return v1
    fhdr = to_forall_header(header_chunk)
    if fhdr and fhdr != header_chunk:
        v2 = _run_lean_check(tc, f"{prefix}\n{fhdr} := by\n  {script_joined}\n\n#print axioms {short}\n", short)
        if v2.get("verified"):
            v2["form"] = "forall_equivalent"
            return v2
    return v1


def model_proposals(model, lcgrt_tlm, goal: str, k: int = 8) -> list[tuple[str, float]]:
    g = goal.encode("utf-8")[-lcgrt_tlm.CTX:]
    enc = np.zeros((1, lcgrt_tlm.CTX), np.uint8)
    enc[0, :len(g)] = np.frombuffer(g, np.uint8)
    el = np.array([len(g)], np.int16)
    b = lcgrt_tlm.make_batch(enc, el, "cpu")
    beams = model.beam(b["enc"], b["enc_mask"], k=k)[0]
    seen, out = set(), []
    for text, lp in beams:
        t = lcgrt_tlm.norm_tactic(text)
        if t and t not in seen and not FORBIDDEN.search(t):
            seen.add(t)
            out.append((t, float(lp)))
    return out


def interleave(a: list[str], b: list[str]) -> list[str]:
    out, seen = [], set()
    for i in range(max(len(a), len(b))):
        for src in (a, b):
            if i < len(src) and src[i] not in seen:
                seen.add(src[i])
                out.append(src[i])
    return out


STRONG_AUTO_HEAD = ["intros", "omega", "grind", "decide", "simp", "rfl", "split", "constructor", "trivial", "assumption", "left", "right", "cases h"]


def prove_one(
    client: ProveClient,
    thm: str,
    policy: str,
    auto_pool: list[str],
    model=None,
    lcgrt_tlm=None,
    budget: int = 32,
    max_depth: int = 5,
    beam_k: int = 8,
    auto_k: int = 8,
    hb: int = 50000,
) -> dict[str, Any]:
    """Multi-step best-first proof search using real Lean 4 goal feedback."""
    t0 = time.perf_counter()
    st = client.start(thm)
    if not st.get("ok"):
        return {"thm": thm, "solved": False, "reason": st.get("error", "start_failed"), "lean_calls": 0, "wall_s": 0.0, "tactics": []}
    init_goals = st["goals"]
    import heapq
    frontier = [(len(init_goals), 0, 0.0, st["sid"], tuple(init_goals), ())]
    seen_states: set[tuple[str, ...]] = {tuple(init_goals)}
    calls_used = 0
    model_forwards = 0

    strong_pool = STRONG_AUTO_HEAD + [t for t in auto_pool if t not in STRONG_AUTO_HEAD]

    while frontier and calls_used < budget:
        ng, depth, neg_lp, sid, goals, tacs = heapq.heappop(frontier)
        if depth >= max_depth:
            continue
        main_goal = goals[0]
        if policy == "auto":
            cands = [(t, 0.0) for t in auto_pool[:auto_k]]
        elif policy == "strong_auto":
            cands = [(t, 0.0) for t in strong_pool[:auto_k]]
        elif policy == "model":
            assert model is not None and lcgrt_tlm is not None
            model_forwards += 1
            cands = model_proposals(model, lcgrt_tlm, main_goal, k=beam_k)
        elif policy == "model+auto":
            assert model is not None and lcgrt_tlm is not None
            model_forwards += 1
            m_cands = model_proposals(model, lcgrt_tlm, main_goal, k=beam_k)
            m_map = dict(m_cands)
            merged = interleave([t for t, _ in m_cands], auto_pool[:auto_k])
            cands = [(t, m_map.get(t, -10.0)) for t in merged[:max(beam_k, auto_k)]]
        elif policy == "model+strong_auto":
            assert model is not None and lcgrt_tlm is not None
            model_forwards += 1
            m_cands = model_proposals(model, lcgrt_tlm, main_goal, k=beam_k)
            m_map = dict(m_cands)
            merged = interleave([t for t, _ in m_cands], strong_pool[:auto_k])
            cands = [(t, m_map.get(t, -10.0)) for t in merged[:max(beam_k, auto_k)]]
        else:
            raise ValueError(policy)

        for tac, lp in cands:
            if calls_used >= budget:
                break
            res = client.step(sid, tac, hb=hb)
            calls_used += 1
            if res.get("crashed"):
                # Restart prove.exe cleanly and abort this theorem safely (never hang/crash suite)
                client.restart()
                return {
                    "thm": thm,
                    "solved": False,
                    "reason": "prove_crash_recovered",
                    "lean_calls": calls_used,
                    "model_forwards": model_forwards,
                    "wall_s": round(time.perf_counter() - t0, 3),
                    "tactics": [],
                }
            if not res.get("ok"):
                continue
            new_tacs = tacs + (tac,)
            if res.get("closed"):
                cert = res.get("cert") or {}
                if cert.get("kernel") and set(cert.get("axioms", [])) <= STD_AXIOMS:
                    return {
                        "thm": thm,
                        "solved": True,
                        "internal_cert": cert,
                        "lean_calls": calls_used,
                        "model_forwards": model_forwards,
                        "wall_s": round(time.perf_counter() - t0, 3),
                        "depth": depth + 1,
                        "tactics": list(new_tacs),
                    }
                continue
            new_goals = tuple(res.get("goals") or [])
            if new_goals and new_goals not in seen_states and depth + 1 < max_depth:
                seen_states.add(new_goals)
                heapq.heappush(frontier, (len(new_goals), depth + 1, neg_lp - lp, res["sid"], new_goals, new_tacs))

    return {
        "thm": thm,
        "solved": False,
        "reason": "budget_exhausted",
        "lean_calls": calls_used,
        "model_forwards": model_forwards,
        "wall_s": round(time.perf_counter() - t0, 3),
        "tactics": [],
    }


def paired_boot(a: dict[str, float], b: dict[str, float], n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    keys = sorted(set(a) & set(b))
    va = np.array([a[k] for k in keys], dtype=np.float64)
    vb = np.array([b[k] for k in keys], dtype=np.float64)
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"n": len(keys), "mean_a": round(float(va.mean()), 4), "mean_b": round(float(vb.mean()), 4),
            "diff": round(float(diff.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, help="JSON list of {family, cohort, tc, file, decl_lines}")
    ap.add_argument("--prove-root", required=True)
    ap.add_argument("--real-manifest", default="")
    ap.add_argument("--arm", action="append", default=[], help="name=policy[:ckpt_path] e.g. auto=auto or tlm100k=model+auto:path/best.pt")
    ap.add_argument("--budget", type=int, default=32)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--auto-k", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    canon_dir = Path(__file__).resolve().parents[3] / "lean_cgrt_hrm400"
    sys.path.insert(0, str(canon_dir))
    from lcgrt import tactic_lm as lcgrt_tlm
    from lcgrt.ramcap import Job, parse_size

    torch.set_num_threads(a.threads)
    if sys.platform == "win32":
        Job(parse_size("5G"), priority="below_normal").assign_self()

    suite = json.loads(Path(a.suite).read_text(encoding="utf-8"))
    auto_pool = load_auto_pool(Path(a.real_manifest) if a.real_manifest else None)
    print(f"auto_pool ({len(auto_pool)}): {auto_pool[:12]}", flush=True)

    # Load all arms once
    arms = []
    for spec in a.arm:
        name, rhs = spec.split("=", 1)
        if ":" in rhs:
            pol, ck_path = rhs.split(":", 1)
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            cfg = lcgrt_tlm.TLMConfig(**ck["config"])
            m = lcgrt_tlm.TacticLM(cfg)
            m.load_state_dict(ck["model"])
            m.eval()
            n_params = lcgrt_tlm.count_parameters(m)["total"]
            arms.append({"name": name, "policy": pol, "model": m, "n_params": n_params, "ckpt_sha256": hashlib.sha256(Path(ck_path).read_bytes()).hexdigest()})
        else:
            arms.append({"name": name, "policy": rhs, "model": None, "n_params": 0, "ckpt_sha256": None})

    prove_root = Path(a.prove_root)
    results_by_arm: dict[str, list[dict[str, Any]]] = {ar["name"]: [] for ar in arms}

    for entry in suite:
        fp = Path(entry["file"])
        tc = entry["tc"]
        fam = entry["family"]
        cohort = entry["cohort"]
        decl_lines = entry.get("decl_lines", {})
        print(f"\n=== FILE [{cohort}/{fam}] {tc} {fp.name} ===", flush=True)
        with ProveClient(prove_root, tc, fp) as client:
            thms = client.list_theorems()
            # Filter to target tactic theorems if specified
            if decl_lines:
                thms = [t for t in thms if t in decl_lines] or thms
            print(f"  loaded {len(thms)} target theorems (ok={client.ready.get('ok')})", flush=True)
            for thm in thms:
                key = f"{fam}/{fp.stem}/{thm}"
                for ar in arms:
                    res = prove_one(
                        client, thm, ar["policy"], auto_pool,
                        model=ar["model"], lcgrt_tlm=lcgrt_tlm,
                        budget=a.budget, max_depth=a.max_depth, beam_k=a.beam, auto_k=a.auto_k,
                    )
                    ver = {"verified": False}
                    if res["solved"]:
                        ver = standalone_lean_verify(tc, fp, thm, res["tactics"], decl_lines.get(thm))
                    rec = {
                        "key": key,
                        "family": fam,
                        "cohort": cohort,
                        "file": fp.name,
                        "tc": tc,
                        "thm": thm,
                        "solved_internal": res["solved"],
                        "verified_standalone": bool(ver.get("verified")),
                        "axioms": ver.get("axioms", []),
                        "verify_reason": ver.get("reason", "ok" if ver.get("verified") else ""),
                        "lean_calls": res["lean_calls"],
                        "model_forwards": res.get("model_forwards", 0),
                        "wall_s": res["wall_s"],
                        "tactics": res["tactics"],
                    }
                    results_by_arm[ar["name"]].append(rec)
                # Print terse per-theorem status line across arms
                flags = " ".join(f"{ar['name']}={'OK' if results_by_arm[ar['name']][-1]['verified_standalone'] else '-'}" for ar in arms)
                print(f"  {thm}: {flags}", flush=True)

    # Aggregate metrics by cohort (unseen vs seen-repo-new-file) and family
    summary: dict[str, Any] = {}
    solved_maps: dict[str, dict[str, float]] = {}
    for ar in arms:
        rows = results_by_arm[ar["name"]]
        solved_maps[ar["name"]] = {r["key"]: 1.0 if r["verified_standalone"] else 0.0 for r in rows}
        unseen = [r for r in rows if r["cohort"] == "unseen_family"]
        by_fam = {}
        for fam in sorted({r["family"] for r in rows}):
            sub = [r for r in rows if r["family"] == fam]
            by_fam[fam] = {
                "n": len(sub),
                "verified": sum(1 for r in sub if r["verified_standalone"]),
                "rate": round(sum(1 for r in sub if r["verified_standalone"]) / max(1, len(sub)), 4),
                "mean_lean_calls": round(float(np.mean([r["lean_calls"] for r in sub])), 2),
                "mean_wall_s": round(float(np.mean([r["wall_s"] for r in sub])), 3),
            }
        summary[ar["name"]] = {
            "policy": ar["policy"],
            "n_params": ar["n_params"],
            "ckpt_sha256": ar["ckpt_sha256"],
            "all": {
                "n": len(rows),
                "verified": sum(1 for r in rows if r["verified_standalone"]),
                "rate": round(sum(1 for r in rows if r["verified_standalone"]) / max(1, len(rows)), 4),
                "mean_lean_calls": round(float(np.mean([r["lean_calls"] for r in rows])), 2) if rows else 0.0,
                "total_model_forwards": sum(r["model_forwards"] for r in rows),
                "total_wall_s": round(sum(r["wall_s"] for r in rows), 2),
            },
            "unseen_family": {
                "n": len(unseen),
                "verified": sum(1 for r in unseen if r["verified_standalone"]),
                "rate": round(sum(1 for r in unseen if r["verified_standalone"]) / max(1, len(unseen)), 4),
                "mean_lean_calls": round(float(np.mean([r["lean_calls"] for r in unseen])), 2) if unseen else 0.0,
            },
            "by_family": by_fam,
        }

    cis = {}
    if "auto" in solved_maps:
        for ar in arms:
            if ar["name"] != "auto":
                cis[f"{ar['name']}_minus_auto_all"] = paired_boot(solved_maps[ar["name"]], solved_maps["auto"])
                u_keys = {r["key"] for r in results_by_arm[ar["name"]] if r["cohort"] == "unseen_family"}
                cis[f"{ar['name']}_minus_auto_unseen"] = paired_boot(
                    {k: v for k, v in solved_maps[ar["name"]].items() if k in u_keys},
                    {k: v for k, v in solved_maps["auto"].items() if k in u_keys},
                )

    out_obj = {
        "schema": "lean_cgrt_soak_03.full_lean_eval.v1",
        "budget": a.budget,
        "max_depth": a.max_depth,
        "beam": a.beam,
        "auto_pool": auto_pool,
        "summary": summary,
        "paired_bootstrap_ci95": cis,
        "rows_by_arm": results_by_arm,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\n=== PAIRED BOOTSTRAP 95% CIs ===")
    print(json.dumps(cis, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
