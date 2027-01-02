"""LEAN-CGRT-SOAK-04 matched-budget, standalone `lean.exe --trust=0`-verified evaluator.

Evaluates:
  - random_search    : random tactic sampled from train-only generic Init pool
  - uniform_dfs      : unguided DFS over train-only generic Init pool
  - auto / strong_auto: train-freq symbolic Init solver (matching PR #516)
  - <tlm> / <tlm>+auto: canonical `lcgrt.tactic_lm` (`flat` / `loop` / `em1990` A/B)
Tracks exact: search nodes expanded, Lean kernel calls, model forwards, estimated
executed encoder+decoder FLOPs, wall seconds, failure taxonomy (`DECIDE_FAILED`,
`OMEGA_FAILED`, `GRIND_FAILED`, `SYNTAX/UTF8`, ...), and independent standalone
`lean.exe --trust=0` + `#print axioms` verification (`0` sorry/admit/native_decide).
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

STUDY_DIR = Path(__file__).resolve().parent
CANON_DIR = STUDY_DIR.parents[2] / "lean_cgrt_hrm400"
SOAK02_DIR = STUDY_DIR.parent / "lean-cgrt-soak-02"
for _p in (CANON_DIR, SOAK02_DIR, STUDY_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import soak04_presets as s04p  # noqa: E402
from lcgrt import tactic_lm as lcgrt_tlm  # noqa: E402
from lcgrt.ramcap import Job, parse_size  # noqa: E402

STD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN = re.compile(
    r"\b(sorry|admit|native_decide|unsafe|implemented_by|extern|run_tac|run_cmd|"
    r"run_meta|by_elab|set_option|ofReduceBool|trustCompiler)\b|#|IO\."
)
GENERIC_POOL = [
    "omega", "grind", "decide", "simp", "rfl", "split", "constructor", "intros",
    "intro h", "intro n", "split <;> omega", "trivial", "assumption", "left", "right",
    "cases h", "ext", "funext", "by_contra h", "simp; decide", "simp; omega",
    "intros; omega", "intros; decide", "intros; simp", "intros; rfl",
]


def _classify_err(err: str) -> str:
    low = err.lower()
    if "omega" in low:
        return "OMEGA_FAILED"
    if "decide" in low or "decidable" in low:
        return "DECIDE_FAILED"
    if "grind" in low:
        return "GRIND_FAILED"
    if "simp" in low:
        return "SIMP_NO_PROGRESS"
    if "unknown" in low:
        return "UNKNOWN_IDENT"
    if "timeout" in low or "heartbeat" in low:
        return "TIMEOUT"
    if "type mismatch" in low:
        return "TYPE_MISMATCH"
    if "expected token" in low or "unexpected token" in low:
        return "PARSE_ERR"
    return "OTHER_ERROR"


def _to_forall_header(hdr: str) -> Optional[str]:
    m = re.match(r"^(\s*(?:@\[.*?\]\s*)?(?:private\s+|protected\s+)?(?:theorem|lemma)\s+\S+)(.*)$", hdr, re.S)
    if not m:
        return None
    head, rest = m.group(1), m.group(2)
    depth = 0
    end = None
    for i, ch in enumerate(rest):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            end = i
            break
    if end is None:
        return None
    bstr, ret = rest[:end].strip(), rest[end + 1:].strip()
    return hdr if not bstr else f"{head} : ∀ {bstr}, {ret}"


def _run_lean_trust0(tc: str, src: str) -> Dict[str, Any]:
    tc_root = Path.home() / ".elan" / "toolchains" / f"leanprover--lean4---v{tc}"
    lean_exe = tc_root / "bin" / "lean.exe"
    env = dict(os.environ)
    env["LEAN_SYSROOT"] = str(tc_root)
    env["PATH"] = str(tc_root / "bin") + os.pathsep + env.get("PATH", "")
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(src)
        tp = Path(tf.name)
    try:
        r = subprocess.run([str(lean_exe), "--trust=0", str(tp)], capture_output=True, text=True, timeout=30, env=env, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"verified": False, "reason": "lean_timeout"}
    finally:
        tp.unlink(missing_ok=True)
    out = r.stdout + "\n" + r.stderr
    if r.returncode != 0:
        return {"verified": False, "reason": f"lean_rc_{r.returncode}", "msg": out.strip()[:200]}
    axioms: List[str] = []
    for ln in out.splitlines():
        if "depends on axioms:" in ln:
            rhs = ln.split("depends on axioms:", 1)[1].strip().strip("[]")
            axioms = [a.strip() for a in rhs.split(",") if a.strip()]
    bad = sorted(set(axioms) - STD_AXIOMS)
    if bad:
        return {"verified": False, "reason": f"non_standard_axioms:{bad}", "axioms": axioms}
    return {"verified": True, "axioms": axioms}


def standalone_verify(tc: str, src_file: Path, thm_name: str, tactics: List[str], decl_line: Optional[int]) -> Dict[str, Any]:
    script_joined = "\n  ".join(tactics)
    if FORBIDDEN.search(script_joined):
        return {"verified": False, "reason": "forbidden_tactic"}
    lines = src_file.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").splitlines()
    short = thm_name.split(".")[-1]
    pat = re.compile(rf"^\s*(?:@\[.*?\]\s*)?(?:private\s+|protected\s+)?(?:theorem|lemma)\s+{re.escape(short)}\b")
    start_idx = None
    if decl_line and 1 <= decl_line <= len(lines):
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
        return {"verified": False, "reason": "header_not_found"}
    hdr_end = None
    hdr = ""
    for i in range(start_idx, min(len(lines), start_idx + 25)):
        m_by = re.search(r":=\s*by\b", lines[i])
        if m_by:
            hdr = "\n".join(lines[start_idx:i] + [lines[i][:m_by.start()]])
            hdr_end = i
            break
    if hdr_end is None:
        for i in range(start_idx, min(len(lines), start_idx + 25)):
            if ":=" in lines[i] and not lines[i].lstrip().startswith(("let ", "have ")):
                hdr = "\n".join(lines[start_idx:i] + [lines[i][:lines[i].index(":=")]])
                hdr_end = i
                break
    if hdr_end is None:
        return {"verified": False, "reason": "assign_not_found"}
    # Keep surrounding namespace open if theorem is inside `namespace Foo`
    prefix = "\n".join(lines[:start_idx])
    chk = f"{prefix}\n{hdr} := by\n  {script_joined}\n\n#print axioms {short}\n"
    v1 = _run_lean_trust0(tc, chk)
    if v1.get("verified"):
        return v1
    fh = _to_forall_header(hdr)
    if fh and fh != hdr:
        v2 = _run_lean_trust0(tc, f"{prefix}\n{fh} := by\n  {script_joined}\n\n#print axioms {short}\n")
        if v2.get("verified"):
            v2["form"] = "forall_equivalent"
            return v2
    return v1


class ProveClient:
    def __init__(self, prove_root: Path, tc: str, lean_file: Path):
        self.tc = tc
        self.lean_file = lean_file
        self.exe = prove_root / f"prove_{tc}" / ".lake" / "build" / "bin" / "prove.exe"
        self.tc_root = Path.home() / ".elan" / "toolchains" / f"leanprover--lean4---v{tc}"
        self.proc: Optional[subprocess.Popen[str]] = None
        self.ready: Dict[str, Any] = {}

    def __enter__(self) -> "ProveClient":
        env = dict(os.environ)
        env["LEAN_SYSROOT"] = str(self.tc_root)
        env["PATH"] = str(self.tc_root / "bin") + os.pathsep + env.get("PATH", "")
        self.proc = subprocess.Popen(
            [str(self.exe), str(self.lean_file)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", env=env,
        )
        assert self.proc.stdout is not None
        ln = self.proc.stdout.readline()
        if not ln:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"prove.exe died ({self.tc}, {self.lean_file.name}): {err[:300]}")
        self.ready = json.loads(ln)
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

    def req(self, obj: Dict[str, Any], timeout_s: float = 20.0) -> Dict[str, Any]:
        import queue
        import threading
        assert self.proc and self.proc.stdin and self.proc.stdout
        try:
            self.proc.stdin.write(json.dumps(obj) + "\n")
            self.proc.stdin.flush()
        except Exception:
            return {"ok": False, "error": "prove_eof", "crashed": True}
        q: "queue.Queue[str]" = queue.Queue(maxsize=1)
        stdout = self.proc.stdout

        def _reader() -> None:
            try:
                q.put(stdout.readline())
            except Exception:
                q.put("")

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        try:
            ln = q.get(timeout=timeout_s)
        except queue.Empty:
            try:
                self.proc.kill()
            except Exception:
                pass
            self.proc = None
            return {"ok": False, "error": "prove_timeout", "crashed": True}
        if not ln:
            return {"ok": False, "error": "prove_eof", "crashed": True}
        try:
            return json.loads(ln)
        except Exception:
            return {"ok": False, "error": "prove_bad_json", "crashed": True}

    def list_theorems(self) -> List[str]:
        return self.req({"cmd": "list"}).get("theorems", [])

    def start(self, thm: str) -> Dict[str, Any]:
        return self.req({"cmd": "start", "thm": thm})

    def step(self, sid: int, tactic: str, hb: int = 50000) -> Dict[str, Any]:
        return self.req({"cmd": "step", "sid": sid, "tactic": tactic, "hb": hb})


def _model_beam_cached(model, goal: str, k: int, cache: Dict[Tuple[int, str, int], List[Tuple[str, float]]]) -> List[Tuple[str, float]]:
    key = (id(model), goal, k)
    if key in cache:
        return cache[key]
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
    cache[key] = out
    return out


def prove_one(
    client: ProveClient,
    thm: str,
    policy: str,
    model,
    flops_per_fwd: float,
    auto_pool: List[str],
    cache: Dict[Tuple[int, str, int], List[Tuple[str, float]]],
    *,
    budget: int = 64,
    max_depth: int = 6,
    k: int = 8,
    seed: int = 17,
    max_flops: float = 0.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    st = client.start(thm)
    if not st.get("ok"):
        return {"thm": thm, "solved": False, "reason": st.get("error", "start_failed"), "nodes": 0, "lean_calls": 0, "model_forwards": 0, "exec_gflops": 0.0, "wall_s": 0.0, "tactics": [], "fails": {}}
    init_goals = st["goals"]
    rng = random.Random(f"{seed}/{thm}")
    # DFS stack for uniform_dfs / random_search; min-heap best-first for model/auto
    use_dfs = policy in ("uniform_dfs", "random_search")
    frontier: List[Any] = [(len(init_goals), 0, 0.0, st["sid"], tuple(init_goals), ())]
    seen: set[Tuple[str, ...]] = {tuple(init_goals)}
    nodes = calls = fwds = 0
    fails: Counter[str] = Counter()
    strong_pool = ["intros", "omega", "grind", "decide", "simp", "rfl", "split", "constructor", "trivial", "assumption"] + [t for t in auto_pool if t not in {"intros","omega","grind","decide","simp","rfl","split","constructor","trivial","assumption"}]

    while frontier and calls < budget:
        if max_flops > 0 and (fwds + 1) * flops_per_fwd > max_flops and model is not None:
            break
        if use_dfs:
            ng, depth, neg_lp, sid, goals, tacs = frontier.pop()
        else:
            ng, depth, neg_lp, sid, goals, tacs = heapq.heappop(frontier)
        if depth >= max_depth:
            continue
        nodes += 1
        main_goal = goals[0]
        if policy == "auto":
            cands = [(t, 0.0) for t in auto_pool[:k]]
        elif policy == "strong_auto":
            cands = [(t, 0.0) for t in strong_pool[:k]]
        elif policy == "uniform_dfs":
            cands = [(t, 0.0) for t in GENERIC_POOL[:k]]
        elif policy == "random_search":
            pool = list(auto_pool)
            rng.shuffle(pool)
            cands = [(t, 0.0) for t in pool[:k]]
        elif policy == "model":
            fwds += 1
            cands = _model_beam_cached(model, main_goal, k, cache)
        elif policy == "model+auto":
            fwds += 1
            mc = _model_beam_cached(model, main_goal, k, cache)
            mm = dict(mc)
            merged, seen_t = [], set()
            a_sub = auto_pool[:k]
            for i in range(max(len(mc), len(a_sub))):
                if i < len(mc) and mc[i][0] not in seen_t:
                    seen_t.add(mc[i][0]); merged.append(mc[i])
                if i < len(a_sub) and a_sub[i] not in seen_t:
                    seen_t.add(a_sub[i]); merged.append((a_sub[i], mm.get(a_sub[i], -10.0)))
            cands = merged[:k]
        else:
            raise ValueError(policy)

        for tac, lp in cands:
            if calls >= budget:
                break
            res = client.step(sid, tac, hb=50000)
            calls += 1
            if res.get("crashed"):
                client.restart()
                return {"thm": thm, "solved": False, "reason": "prove_crash_recovered", "nodes": nodes, "lean_calls": calls, "model_forwards": fwds, "exec_gflops": round(fwds * flops_per_fwd / 1e9, 4), "wall_s": round(time.perf_counter() - t0, 3), "tactics": [], "fails": dict(fails)}
            if not res.get("ok"):
                fails[_classify_err(str(res.get("error", "")))] += 1
                continue
            new_tacs = tacs + (tac,)
            if res.get("closed"):
                cert = res.get("cert") or {}
                if cert.get("kernel") and set(cert.get("axioms", [])) <= STD_AXIOMS:
                    return {
                        "thm": thm, "solved": True, "nodes": nodes, "lean_calls": calls,
                        "model_forwards": fwds, "exec_gflops": round(fwds * flops_per_fwd / 1e9, 4),
                        "wall_s": round(time.perf_counter() - t0, 3), "depth": depth + 1,
                        "tactics": list(new_tacs), "fails": dict(fails),
                    }
                continue
            new_goals = tuple(res.get("goals") or [])
            if new_goals and new_goals not in seen and depth + 1 < max_depth:
                seen.add(new_goals)
                item = (len(new_goals), depth + 1, neg_lp - lp, res["sid"], new_goals, new_tacs)
                if use_dfs:
                    frontier.append(item)
                else:
                    heapq.heappush(frontier, item)

    return {"thm": thm, "solved": False, "reason": "budget_exhausted", "nodes": nodes, "lean_calls": calls, "model_forwards": fwds, "exec_gflops": round(fwds * flops_per_fwd / 1e9, 4), "wall_s": round(time.perf_counter() - t0, 3), "tactics": [], "fails": dict(fails)}


def paired_boot(a: Dict[str, float], b: Dict[str, float], n_boot: int = 2000, seed: int = 0) -> Dict[str, Any]:
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n": 0, "diff": 0.0, "ci95": [0.0, 0.0]}
    va = np.array([a[k] for k in keys], dtype=np.float64)
    vb = np.array([b[k] for k in keys], dtype=np.float64)
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    lo, hi = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
    return {"n": len(keys), "mean_a": round(float(va.mean()), 4), "mean_b": round(float(vb.mean()), 4), "diff": round(float(diff.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-json", action="append", required=True, help="label=path[:prove_root]")
    ap.add_argument("--arm", action="append", required=True, help="name=policy[:ckpt_path]")
    ap.add_argument("--auto-manifest", default="")
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-gflops", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(a.threads)
    if sys.platform == "win32":
        Job(parse_size("5G"), priority="below_normal").assign_self()
    s04p.register_soak04()

    # Load auto pool strictly from train-only manifest frequencies
    auto_pool: List[str] = []
    if a.auto_manifest and Path(a.auto_manifest).exists():
        m = json.loads(Path(a.auto_manifest).read_text(encoding="utf-8"))
        for tac, _c in m.get("top_15_train_tactics", []) + m.get("top_30_train_tactics", []):
            h = tac.strip()
            if h in GENERIC_POOL and h not in auto_pool:
                auto_pool.append(h)
    for t in GENERIC_POOL:
        if t not in auto_pool:
            auto_pool.append(t)

    def _split_path_suffix(rhs: str) -> Tuple[str, str]:
        """Split `lhs:path` safely on Windows (`D:\\...`) and POSIX."""
        m = re.match(r"^([^:]+):(.*)$", rhs)
        if not m:
            return rhs, ""
        # Handle `D:\foo.json:D:\bar` -> split before the second drive letter or `@`
        m2 = re.match(r"^(.*\.json):(.+)$", rhs, re.I)
        if m2:
            return m2.group(1), m2.group(2)
        return m.group(1), m.group(2)

    # Load arms
    arms = []
    for spec in a.arm:
        nm, rhs = spec.split("=", 1)
        if ":" in rhs:
            pol, ckp = rhs.split(":", 1)
            ck = torch.load(ckp, map_location="cpu", weights_only=False)
            cfg = lcgrt_tlm.TLMConfig(**ck["config"])
            m = lcgrt_tlm.TacticLM(cfg)
            m.load_state_dict(ck["model"])
            m.eval()
            np_tot = lcgrt_tlm.count_parameters(m)["total"]
            fl = s04p.approx_fwd_flops_per_ex(cfg)
            arms.append({"name": nm, "policy": pol, "model": m, "n_params": np_tot, "mflops_per_fwd": round(fl / 1e6, 2), "flops": fl, "sha256": hashlib.sha256(Path(ckp).read_bytes()).hexdigest()[:16]})
        else:
            arms.append({"name": nm, "policy": rhs, "model": None, "n_params": 0, "mflops_per_fwd": 0.0, "flops": 0.0, "sha256": None})

    # Load suites
    suite_entries = []
    for ss in a.suite_json:
        lab, rhs = ss.split("=", 1)
        jp, pr = _split_path_suffix(rhs)
        obj = json.loads(Path(jp).read_text(encoding="utf-8"))
        items = obj["files"] if isinstance(obj, dict) and "files" in obj else obj
        for e in items:
            suite_entries.append((lab, e, Path(pr) if pr else Path(e.get("prove_root", ""))))

    rows_by_arm: Dict[str, List[Dict[str, Any]]] = {ar["name"]: [] for ar in arms}
    cache: Dict[Tuple[int, str, int], List[Tuple[str, float]]] = {}
    mismatches = 0

    for fi, (lab, entry, pr) in enumerate(suite_entries, 1):
        fp = Path(entry["file"])
        tc = entry["tc"]
        dl = entry.get("decl_lines", {})
        print(f"[EVAL {fi}/{len(suite_entries)}] {lab}/{fp.name} (tc={tc})", flush=True)
        with ProveClient(pr, tc, fp) as cl:
            thms = cl.list_theorems()
            if dl:
                thms = [t for t in thms if t in dl] or thms
            for thm in thms:
                key = f"{lab}/{fp.stem}/{thm}"
                for ar in arms:
                    res = prove_one(
                        cl, thm, ar["policy"], ar["model"], ar["flops"], auto_pool, cache,
                        budget=a.budget, max_depth=a.max_depth, k=a.k, max_flops=a.max_gflops * 1e9,
                    )
                    ver = {"verified": False}
                    if res["solved"]:
                        ver = standalone_verify(tc, fp, thm, res["tactics"], dl.get(thm))
                        if not ver.get("verified"):
                            mismatches += 1
                    rows_by_arm[ar["name"]].append({
                        "key": key, "suite": lab, "cohort": entry.get("cohort", lab),
                        "tc": tc, "file": fp.name, "thm": thm,
                        "solved_internal": res["solved"], "verified_standalone": bool(ver.get("verified")),
                        "axioms": ver.get("axioms", []), "verify_reason": ver.get("reason", "ok" if ver.get("verified") else ""),
                        "nodes": res["nodes"], "lean_calls": res["lean_calls"],
                        "model_forwards": res["model_forwards"], "exec_gflops": res["exec_gflops"],
                        "wall_s": res["wall_s"], "tactics": res["tactics"], "fails": res["fails"],
                    })

    summary = {}
    for ar in arms:
        rows = rows_by_arm[ar["name"]]
        by_suite = {}
        fail_tot: Counter[str] = Counter()
        for r in rows:
            for fk, fv in r["fails"].items():
                fail_tot[fk] += fv
        for s_lab in sorted({r["suite"] for r in rows}):
            sub = [r for r in rows if r["suite"] == s_lab]
            by_suite[s_lab] = {
                "n": len(sub), "verified": sum(1 for r in sub if r["verified_standalone"]),
                "rate": round(sum(1 for r in sub if r["verified_standalone"]) / max(1, len(sub)), 4),
                "mean_nodes": round(float(np.mean([r["nodes"] for r in sub])), 2),
                "mean_calls": round(float(np.mean([r["lean_calls"] for r in sub])), 2),
                "total_gflops": round(sum(r["exec_gflops"] for r in sub), 3),
            }
        summary[ar["name"]] = {
            "policy": ar["policy"], "n_params": ar["n_params"], "mflops_per_fwd": ar["mflops_per_fwd"],
            "ckpt_sha16": ar["sha256"],
            "all": {
                "n": len(rows), "verified": sum(1 for r in rows if r["verified_standalone"]),
                "rate": round(sum(1 for r in rows if r["verified_standalone"]) / max(1, len(rows)), 4),
                "mean_nodes": round(float(np.mean([r["nodes"] for r in rows])), 2) if rows else 0.0,
                "mean_calls": round(float(np.mean([r["lean_calls"] for r in rows])), 2) if rows else 0.0,
                "total_gflops": round(sum(r["exec_gflops"] for r in rows), 3),
                "total_wall_s": round(sum(r["wall_s"] for r in rows), 2),
            },
            "by_suite": by_suite,
            "failure_taxonomy": dict(fail_tot.most_common()),
        }

    out_obj = {
        "schema": "lean_cgrt_soak_04.eval.v1",
        "budget": a.budget, "max_depth": a.max_depth, "k": a.k, "max_gflops": a.max_gflops,
        "mismatches": mismatches, "summary": summary, "rows_by_arm": rows_by_arm,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"=== SOAK-04 EVAL (mismatches={mismatches}) ===")
    for ar in arms:
        v = summary[ar["name"]]
        bs = " | ".join(f"{k}:{d['verified']}/{d['n']}" for k, d in v["by_suite"].items())
        print(f"  {ar['name']:26s} p={v['n_params']:8d} all={v['all']['verified']:3d}/{v['all']['n']:3d} ({v['all']['rate']*100:4.1f}%) gF={v['all']['total_gflops']:6.2f} calls={v['all']['mean_calls']:5.2f}  [{bs}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
