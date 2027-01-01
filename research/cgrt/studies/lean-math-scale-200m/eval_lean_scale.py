"""Unified evaluator for Track B Lean 4 Math scaling ladder (1M -> 200M).

Measures:
  1. Exact conditional bits-per-UTF-8-byte (`bpb`) across:
     - In-distribution held-out public val (`tactic`, `proof`, `file`)
     - Zero-shot `soak03-real-tlm` val (`763` states, PR #516 anchor!)
     - Zero-shot `TwinGoldFqt` (all 80 `.lean` files, F_q[T] Twin Primes/Goldbach!)
     - Zero-shot `MathCan`/`GLN`/`Shtukas` (`v4.35.0` held-out files!)
  2. Live multi-step Lean 4 tactic proving (`prove.exe` + standalone `lean.exe` + `#print axioms`)
     at matched `budget=64, max_depth=6, beam=8, auto_k=8` on:
     - `soak03` fresh 105-theorem suite (`88` unseen_family + `17` bpd_nc09)
     - `mathcan_v435_eval_120` (stratified `gln_shtukas`, `gln_extrap`, `hodge`, `rh_window`, `mathcan_core`)
  3. Whole-proof completion `pass@k` (`k=4`, standalone `lean.exe` + `#print axioms`)!
"""
from __future__ import annotations

import argparse
import gzip
import heapq
import json
import math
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
import torch.nn.functional as F
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_lean_lm import LeanDecoderLM, LeanLMConfig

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
STRONG_AUTO_HEAD = [
    "intros", "omega", "grind", "decide", "simp", "rfl", "split",
    "constructor", "trivial", "assumption", "left", "right", "cases h",
]


def load_auto_pool(real_tlm_manifest: Path | None) -> list[str]:
    pool: list[str] = []
    generic_ok = set(GENERIC_FALLBACK)
    if real_tlm_manifest and real_tlm_manifest.exists():
        m = json.loads(real_tlm_manifest.read_text(encoding="utf-8"))
        for tac, _cnt in m.get("top_30_train_tactics", []):
            t = re.sub(r"\s+", " ", tac.strip())
            if t in generic_ok and t not in pool:
                pool.append(t)
            elif (
                t.split()[0]
                in {"rfl", "decide", "omega", "grind", "split", "simp", "trivial", "assumption", "constructor", "contradiction", "exfalso"}
                and len(t) <= 16
                and t not in pool
                and not FORBIDDEN.search(t)
            ):
                pool.append(t)
    for t in GENERIC_FALLBACK:
        if t not in pool:
            pool.append(t)
    return pool


def load_model(ckpt_path: Path, device: torch.device) -> tuple[LeanDecoderLM, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = LeanLMConfig.from_dict(ckpt["cfg"])
    cfg.grad_ckpt = False
    model = LeanDecoderLM(cfg)
    model.load_state_dict(ckpt["model"])
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.float().to(device)
    model.eval()
    return model, ckpt


def prove_exe_path(tc: str) -> Path:
    if tc == "4.35.0":
        return Path(r"D:\lean_math_scale_01\prove_4.35.0\.lake\build\bin\prove.exe")
    return Path(rf"D:\lean_cgrt_soak03\prove_{tc}\.lake\build\bin\prove.exe")


class ProveClient:
    def __init__(self, tc: str, lean_file: Path):
        self.tc = tc
        self.lean_file = lean_file
        self.exe = prove_exe_path(tc)
        self.tc_root = Path.home() / ".elan" / "toolchains" / f"leanprover--lean4---v{tc}"
        self.proc: subprocess.Popen[str] | None = None
        self.ready: dict[str, Any] = {}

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
            raise RuntimeError(f"prove.exe died ({self.tc}, {self.lean_file.name}): {err[:300]}")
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

    def req(self, obj: dict[str, Any], timeout_s: float = 30.0) -> dict[str, Any]:
        import queue, threading
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        try:
            self.proc.stdin.write(json.dumps(obj) + "\n")
            self.proc.stdin.flush()
        except Exception:
            return {"ok": False, "error": "prove_eof", "crashed": True}
        q: queue.Queue[str] = queue.Queue(maxsize=1)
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
            return {"ok": False, "error": "prove_timeout", "crashed": True}
        if not ln:
            return {"ok": False, "error": "prove_eof", "crashed": True}
        return json.loads(ln)

    def start(self, thm: str) -> dict[str, Any]:
        return self.req({"cmd": "start", "thm": thm})

    def step(self, sid: int, tactic: str, hb: int = 50000) -> dict[str, Any]:
        return self.req({"cmd": "step", "sid": sid, "tactic": tactic, "hb": hb})


def to_forall_header(hdr: str) -> str | None:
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
    ret = rest[binders_end + 1 :].strip()
    if not bstr:
        return hdr
    return f"{head} : ∀ {bstr}, {ret}"


def extract_theorem_prefix_and_header(src_file: Path, thm_name: str, decl_line: int | None) -> tuple[str, str, str] | None:
    raw = src_file.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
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
        return None
    hdr_end = None
    header_chunk = ""
    for i in range(start_idx, min(len(lines), start_idx + 30)):
        if i > start_idx and re.match(r"^\s*(?:@\[|theorem\b|lemma\b|def\b|inductive\b|structure\b|/--)", lines[i]):
            break
        m_by = re.search(r":=\s*by\b", lines[i])
        if m_by:
            header_chunk = "\n".join(lines[start_idx:i] + [lines[i][: m_by.start()]])
            hdr_end = i
            break
        if ":=" in lines[i] and not lines[i].lstrip().startswith(("let ", "have ")):
            header_chunk = "\n".join(lines[start_idx:i] + [lines[i][: lines[i].index(":=")]])
            hdr_end = i
            break
    if hdr_end is None:
        return None
    return "\n".join(lines[:start_idx]), header_chunk, short


def _run_lean_check(tc: str, check_src: str, timeout_s: int = 60) -> dict[str, Any]:
    tc_root = Path.home() / ".elan" / "toolchains" / f"leanprover--lean4---v{tc}"
    lean_exe = tc_root / "bin" / "lean.exe"
    env = dict(os.environ)
    env["LEAN_SYSROOT"] = str(tc_root)
    env["PATH"] = str(tc_root / "bin") + os.pathsep + env.get("PATH", "")
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(check_src)
        tp = Path(tf.name)
    try:
        r = subprocess.run([str(lean_exe), str(tp)], capture_output=True, text=True, timeout=timeout_s, env=env, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"verified": False, "reason": "lean_timeout"}
    finally:
        tp.unlink(missing_ok=True)
    out = r.stdout + "\n" + r.stderr
    if r.returncode != 0:
        return {"verified": False, "reason": f"lean_rc_{r.returncode}", "msg": out.strip()[:220]}
    axioms: list[str] = []
    for ln in out.splitlines():
        if "depends on axioms:" in ln:
            rhs = ln.split("depends on axioms:", 1)[1].strip().strip("[]")
            axioms = [a.strip() for a in rhs.split(",") if a.strip()]
    bad_ax = sorted(set(axioms) - STD_AXIOMS)
    if bad_ax:
        return {"verified": False, "reason": f"non_standard_axioms:{bad_ax}", "axioms": axioms}
    return {"verified": True, "axioms": axioms}


def standalone_lean_verify(tc: str, src_file: Path, thm_name: str, tactics: list[str], decl_line: int | None, whole_proof: str | None = None, timeout_s: int = 60) -> dict[str, Any]:
    body = whole_proof if whole_proof is not None else "\n  ".join(tactics)
    if not body.strip() or FORBIDDEN.search(body):
        return {"verified": False, "reason": "forbidden_or_empty"}
    ex = extract_theorem_prefix_and_header(src_file, thm_name, decl_line)
    if ex is None:
        return {"verified": False, "reason": "theorem_header_not_found"}
    prefix, header_chunk, short = ex
    v1 = _run_lean_check(tc, f"{prefix}\n{header_chunk} := by\n  {body}\n\n#print axioms {short}\n", timeout_s=timeout_s)
    if v1.get("verified"):
        return v1
    if whole_proof is None:
        fhdr = to_forall_header(header_chunk)
        if fhdr and fhdr != header_chunk:
            v2 = _run_lean_check(tc, f"{prefix}\n{fhdr} := by\n  {body}\n\n#print axioms {short}\n", timeout_s=timeout_s)
            if v2.get("verified"):
                v2["form"] = "forall_equivalent"
                return v2
    return v1


@torch.no_grad()
def conditional_bpb(
    model: LeanDecoderLM,
    tok: Tokenizer,
    pairs: list[tuple[str, str]],
    device: torch.device,
    max_seq: int | None = None,
) -> dict[str, Any]:
    max_ctx = max_seq or model.cfg.max_seq_len
    eos_id = tok.token_to_id("<|eos|>")
    tot_nll = 0.0
    tot_bytes = 0
    tot_toks = 0
    used_rows = 0
    for prompt, target in pairs:
        if not target:
            continue
        p_ids = tok.encode(prompt).ids
        t_ids = tok.encode(target).ids
        if not t_ids:
            continue
        # Ensure target fits inside context window
        if len(t_ids) >= max_ctx - 8:
            t_ids = t_ids[: max_ctx - 8]
        keep_p = max_ctx - len(t_ids) - 1
        p_cut = p_ids[-keep_p:] if keep_p > 0 else []
        seq = p_cut + t_ids + [eos_id]
        inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor([seq[1:]], dtype=torch.long, device=device)
        # Mask everything except target tokens (exclude trailing eos? include eos so termination probability counts!)
        start_t = max(0, len(p_cut) - 1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inp)[0]
        # Compute NLL strictly over predicting target tokens t_ids (indices start_t .. start_t+len(t_ids)-1)
        # In seq: seq[len(p_cut)] is first target token, predicted from logits[len(p_cut)-1]
        if len(p_cut) == 0:
            # First target token has no context -> skip it for fair alignment
            t_start = 0
            t_end = len(t_ids) - 1
            pred_bytes = len(tok.decode(t_ids[1:], skip_special_tokens=False).encode("utf-8"))
        else:
            t_start = len(p_cut) - 1
            t_end = len(p_cut) + len(t_ids) - 1
            pred_bytes = len(tok.decode(t_ids, skip_special_tokens=False).encode("utf-8"))
        if t_end <= t_start or pred_bytes == 0:
            continue
        sel_logits = logits[0, t_start:t_end].float()
        sel_tgt = tgt[0, t_start:t_end]
        nll = float(F.cross_entropy(sel_logits, sel_tgt, reduction="sum").item())
        tot_nll += nll
        tot_bytes += pred_bytes
        tot_toks += int(sel_tgt.numel())
        used_rows += 1
    bpb = (tot_nll / (math.log(2.0) * max(1, tot_bytes))) if tot_bytes else float("nan")
    return {"bpb": round(bpb, 5), "n_rows": used_rows, "target_bytes": tot_bytes, "target_toks": tot_toks}


@torch.no_grad()
def file_bpb(model: LeanDecoderLM, tok: Tokenizer, files: list[Path], device: torch.device, max_chunks: int = 80) -> dict[str, Any]:
    max_ctx = model.cfg.max_seq_len
    tot_nll = 0.0
    tot_bytes = 0
    tot_toks = 0
    n_chunks = 0
    for f in files:
        if n_chunks >= max_chunks:
            break
        txt = f.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        ids = tok.encode("<|file|>\n" + txt).ids
        if len(ids) < 16:
            continue
        for pos in range(0, len(ids) - 16, max_ctx):
            if n_chunks >= max_chunks:
                break
            chunk = ids[pos : pos + max_ctx]
            if len(chunk) < 16:
                continue
            inp = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(inp)[0]
            nll = float(F.cross_entropy(logits[0].float(), tgt[0], reduction="sum").item())
            pb = len(tok.decode(chunk[1:], skip_special_tokens=False).encode("utf-8"))
            if pb > 0:
                tot_nll += nll
                tot_bytes += pb
                tot_toks += int(tgt.numel())
                n_chunks += 1
    bpb = (tot_nll / (math.log(2.0) * max(1, tot_bytes))) if tot_bytes else float("nan")
    return {"bpb": round(bpb, 5), "n_chunks": n_chunks, "target_bytes": tot_bytes, "target_toks": tot_toks}


def norm_tactic(s: str) -> str:
    s = s.replace("\r\n", "\n").strip()
    if "\n" in s:
        s = s.splitlines()[0].strip()
    s = s.rstrip(",").strip()
    return re.sub(r"\s+", " ", s)


def model_tactic_proposals(model: LeanDecoderLM, tok: Tokenizer, goal: str, k: int = 8) -> list[tuple[str, float]]:
    eos_id = tok.token_to_id("<|eos|>")
    prompt = f"<|goal|>\n{goal.strip()}\n<|tactic|>\n"
    p_ids = tok.encode(prompt).ids
    # Also stop on special tags so beam doesn't drift into a new doc
    stop_ids = {tok.token_to_id(t) for t in ("<|eos|>", "<|goal|>", "<|tactic|>", "<|thm|>", "<|proof|>", "<|file|>")}
    beams = model.beam_generate(p_ids, eos_id=eos_id, k=k, max_new_tokens=24, stop_ids=stop_ids)
    seen: set[str] = set()
    out: list[tuple[str, float]] = []
    for gen_ids, lp in beams:
        # Remove trailing stop token
        while gen_ids and gen_ids[-1] in stop_ids:
            gen_ids = gen_ids[:-1]
        txt = tok.decode(gen_ids, skip_special_tokens=True)
        t = norm_tactic(txt)
        if t and len(t) <= 120 and t not in seen and not FORBIDDEN.search(t):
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


def prove_one(
    client: ProveClient,
    thm: str,
    policy: str,
    auto_pool: list[str],
    model: LeanDecoderLM | None = None,
    tok: Tokenizer | None = None,
    budget: int = 64,
    max_depth: int = 6,
    beam_k: int = 8,
    auto_k: int = 8,
    hb: int = 50000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    st = client.start(thm)
    if not st.get("ok"):
        return {"thm": thm, "solved": False, "reason": st.get("error", "start_failed"), "lean_calls": 0, "model_forwards": 0, "wall_s": 0.0, "tactics": []}
    init_goals = st["goals"]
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
            assert model is not None and tok is not None
            model_forwards += 1
            cands = model_tactic_proposals(model, tok, main_goal, k=beam_k)
        elif policy == "model+auto":
            assert model is not None and tok is not None
            model_forwards += 1
            m_cands = model_tactic_proposals(model, tok, main_goal, k=beam_k)
            m_map = dict(m_cands)
            merged = interleave([t for t, _ in m_cands], auto_pool[:auto_k])
            cands = [(t, m_map.get(t, -10.0)) for t in merged[: max(beam_k, auto_k)]]
        else:
            raise ValueError(policy)

        for tac, lp in cands:
            if calls_used >= budget:
                break
            res = client.step(sid, tac, hb=hb)
            calls_used += 1
            if res.get("crashed"):
                client.restart()
                return {
                    "thm": thm, "solved": False, "reason": "prove_crash_recovered",
                    "lean_calls": calls_used, "model_forwards": model_forwards,
                    "wall_s": round(time.perf_counter() - t0, 3), "tactics": [],
                }
            if not res.get("ok"):
                continue
            new_tacs = tacs + (tac,)
            if res.get("closed"):
                cert = res.get("cert") or {}
                if cert.get("kernel") and set(cert.get("axioms", [])) <= STD_AXIOMS:
                    return {
                        "thm": thm, "solved": True, "internal_cert": cert,
                        "lean_calls": calls_used, "model_forwards": model_forwards,
                        "wall_s": round(time.perf_counter() - t0, 3),
                        "depth": depth + 1, "tactics": list(new_tacs),
                    }
                continue
            new_goals = tuple(res.get("goals") or [])
            if new_goals and new_goals not in seen_states and depth + 1 < max_depth:
                seen_states.add(new_goals)
                heapq.heappush(frontier, (len(new_goals), depth + 1, neg_lp - lp, res["sid"], new_goals, new_tacs))

    return {
        "thm": thm, "solved": False, "reason": "budget_exhausted",
        "lean_calls": calls_used, "model_forwards": model_forwards,
        "wall_s": round(time.perf_counter() - t0, 3), "tactics": [],
    }


def eval_prove_suite(
    suite_files: list[dict[str, Any]],
    policy: str,
    auto_pool: list[str],
    model: LeanDecoderLM | None = None,
    tok: Tokenizer | None = None,
    budget: int = 64,
    max_depth: int = 6,
    beam_k: int = 8,
    auto_k: int = 8,
    verify_standalone: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows = []
    mismatches = 0
    bad_axioms = 0
    for fitem in suite_files:
        fp = Path(fitem["file"])
        tc = fitem["tc"]
        with ProveClient(tc, fp) as client:
            for thm, dline in fitem["decl_lines"].items():
                r = prove_one(client, thm, policy, auto_pool, model=model, tok=tok, budget=budget, max_depth=max_depth, beam_k=beam_k, auto_k=auto_k)
                r["family"] = fitem.get("family", "")
                r["cohort"] = fitem.get("cohort", "")
                r["file_name"] = fp.name
                r["tc"] = tc
                if r["solved"] and verify_standalone:
                    vr = standalone_lean_verify(tc, fp, thm, r["tactics"], dline)
                    r["standalone"] = vr
                    if not vr.get("verified"):
                        mismatches += 1
                        r["verified_solved"] = False
                        if "non_standard_axioms" in str(vr.get("reason", "")):
                            bad_axioms += 1
                    else:
                        r["verified_solved"] = True
                else:
                    r["verified_solved"] = bool(r["solved"] and not verify_standalone)
                rows.append(r)

    n = len(rows)
    n_ok = sum(1 for r in rows if r["verified_solved"])
    by_fam: dict[str, dict[str, int]] = {}
    by_coh: dict[str, dict[str, int]] = {}
    tac_hist: Counter[str] = Counter()
    for r in rows:
        bf = by_fam.setdefault(r["family"], {"solved": 0, "total": 0})
        bf["total"] += 1
        bc = by_coh.setdefault(r["cohort"], {"solved": 0, "total": 0})
        bc["total"] += 1
        if r["verified_solved"]:
            bf["solved"] += 1
            bc["solved"] += 1
            tac_hist[" ; ".join(t.split()[0] for t in r["tactics"])] += 1

    return {
        "policy": policy,
        "budget": budget,
        "max_depth": max_depth,
        "beam_k": beam_k,
        "auto_k": auto_k,
        "n_total": n,
        "n_verified_solved": n_ok,
        "solve_rate": round(n_ok / max(1, n), 4),
        "internal_vs_standalone_mismatches": mismatches,
        "non_standard_axioms_count": bad_axioms,
        "mean_lean_calls": round(sum(r["lean_calls"] for r in rows) / max(1, n), 2),
        "total_model_forwards": sum(r["model_forwards"] for r in rows),
        "wall_s": round(time.perf_counter() - t0, 2),
        "by_cohort": by_coh,
        "by_family": by_fam,
        "top_tactic_patterns": tac_hist.most_common(12),
        "per_theorem": rows,
    }


def eval_whole_proof_passk(
    suite_files: list[dict[str, Any]],
    model: LeanDecoderLM,
    tok: Tokenizer,
    k: int = 4,
    max_new_tokens: int = 64,
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.perf_counter()
    eos_id = tok.token_to_id("<|eos|>")
    stop_ids = {tok.token_to_id(t) for t in ("<|eos|>", "<|goal|>", "<|tactic|>", "<|thm|>", "<|file|>")}
    # Phase 1: generate all candidate proofs on GPU/model device
    work_items: list[tuple[str, str, str, str, Path, int | None, list[str]]] = []
    rows = []
    for fitem in suite_files:
        fp = Path(fitem["file"])
        tc = fitem["tc"]
        for thm, dline in fitem["decl_lines"].items():
            ex = extract_theorem_prefix_and_header(fp, thm, dline)
            if ex is None:
                rows.append({"thm": thm, "family": fitem.get("family", ""), "cohort": fitem.get("cohort", ""), "verified_solved": False, "attempts": 0, "reason": "no_hdr"})
                continue
            _, hdr, _ = ex
            prompt = f"<|thm|>\n{hdr.strip()} := by\n<|proof|>\n"
            p_ids = tok.encode(prompt).ids
            beams = model.beam_generate(p_ids, eos_id=eos_id, k=k, max_new_tokens=max_new_tokens, stop_ids=stop_ids)
            cands: list[str] = []
            seen_c: set[str] = set()
            for gen_ids, _lp in beams:
                while gen_ids and gen_ids[-1] in stop_ids:
                    gen_ids = gen_ids[:-1]
                proof_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
                if proof_txt and proof_txt not in seen_c and not FORBIDDEN.search(proof_txt):
                    seen_c.add(proof_txt)
                    cands.append(proof_txt)
            work_items.append((thm, fitem.get("family", ""), fitem.get("cohort", ""), tc, fp, dline, cands))

    # Phase 2: verify standalone in parallel across 4 CPU workers (`timeout=30s`)
    def verify_one(item):
        thm, fam, coh, tc, fp, dline, cands = item
        solved = False
        win_proof = ""
        win_ax: list[str] = []
        attempts = 0
        for proof_txt in cands:
            attempts += 1
            vr = standalone_lean_verify(tc, fp, thm, [], dline, whole_proof=proof_txt, timeout_s=30)
            if vr.get("verified"):
                solved = True
                win_proof = proof_txt
                win_ax = vr.get("axioms", [])
                break
        return {
            "thm": thm, "family": fam, "cohort": coh,
            "verified_solved": solved, "attempts": attempts, "axioms": win_ax, "proof": win_proof[:200],
        }

    with ThreadPoolExecutor(max_workers=4) as ex_pool:
        rows.extend(ex_pool.map(verify_one, work_items))

    n = len(rows)
    n_ok = sum(1 for r in rows if r["verified_solved"])
    return {
        "k": k, "n_total": n, "n_verified_solved": n_ok,
        "pass_at_k": round(n_ok / max(1, n), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
        "per_theorem": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["auto_baselines", "eval_ckpt"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--corpus-dir", default=r"D:\lean_math_scale_01\data\corpus_v1")
    ap.add_argument("--soak03-suite", default=r"D:\lean_cgrt_soak03\fresh_suite.json")
    ap.add_argument("--soak03-tlm-manifest", default=r"D:\lean_cgrt_soak03\data\soak03-real-tlm\manifest.json")
    ap.add_argument("--soak03-val", default=r"D:\lean_cgrt_soak03\data\soak03-real-tlm\val.jsonl.gz")
    ap.add_argument("--mathcan-suite", default=r"D:\lean_math_scale_01\data\mathcan_v435_eval_120.json")
    ap.add_argument("--twingold-root", default=os.environ.get("TWINGOLD_ROOT", str(Path.home() / ".gemini" / "antigravity" / "scratch" / "TwinGoldFqt")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--auto-k", type=int, default=8)
    ap.add_argument("--skip-whole-proof", action="store_true")
    ap.add_argument("--skip-prove", action="store_true")
    args = ap.parse_args()

    soak03_files = json.loads(Path(args.soak03_suite).read_text(encoding="utf-8"))
    mathcan_data = json.loads(Path(args.mathcan_suite).read_text(encoding="utf-8"))
    mathcan_files = mathcan_data["files"]
    auto_pool = load_auto_pool(Path(args.soak03_tlm_manifest))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "auto_baselines":
        res = {
            "schema": "lean_math_scale_01.auto_baselines.v1",
            "auto_pool_top12": auto_pool[:12],
            "soak03": {
                "auto": eval_prove_suite(soak03_files, "auto", auto_pool, budget=args.budget, max_depth=args.max_depth, auto_k=args.auto_k),
                "strong_auto": eval_prove_suite(soak03_files, "strong_auto", auto_pool, budget=args.budget, max_depth=args.max_depth, auto_k=args.auto_k),
            },
            "mathcan_v435": {
                "auto": eval_prove_suite(mathcan_files, "auto", auto_pool, budget=args.budget, max_depth=args.max_depth, auto_k=args.auto_k),
                "strong_auto": eval_prove_suite(mathcan_files, "strong_auto", auto_pool, budget=args.budget, max_depth=args.max_depth, auto_k=args.auto_k),
            },
        }
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("AUTO soak03:", res["soak03"]["auto"]["n_verified_solved"], "/", res["soak03"]["auto"]["n_total"],
              "| strong:", res["soak03"]["strong_auto"]["n_verified_solved"])
        print("AUTO mathcan_v435:", res["mathcan_v435"]["auto"]["n_verified_solved"], "/", res["mathcan_v435"]["auto"]["n_total"],
              "| strong:", res["mathcan_v435"]["strong_auto"]["n_verified_solved"])
        return

    # eval_ckpt mode
    corpus_dir = Path(args.corpus_dir)
    tok = Tokenizer.from_file(str(corpus_dir / "tokenizer.json"))
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(Path(args.ckpt), device)

    print(f"[EVAL CKPT] {ckpt.get('preset')} params={ckpt.get('n_params'):,} step={ckpt.get('step')} seen={ckpt.get('seen_tokens',0)/1e6:.2f}M dev={device}", flush=True)

    # 1. Conditional BPB across ALL in-dist and OOD sets
    def load_pairs(jl: Path, cap: int = 300) -> list[tuple[str, str]]:
        rows = [json.loads(ln) for ln in jl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [(r["prompt"], r["target"]) for r in rows[:cap]]

    bpb_res: dict[str, Any] = {}
    bpb_res["in_dist_tactic"] = conditional_bpb(model, tok, load_pairs(corpus_dir / "val_tactic.jsonl", 400), device)
    bpb_res["in_dist_proof"] = conditional_bpb(model, tok, load_pairs(corpus_dir / "val_proof.jsonl", 400), device)
    bpb_res["in_dist_file"] = conditional_bpb(model, tok, load_pairs(corpus_dir / "val_file.jsonl", 250), device)

    # Zero-shot soak03-real-tlm val (763 states!)
    s03_pairs = []
    with gzip.open(args.soak03_val, "rt", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            gb = "\n".join(r.get("goals_before") or []).strip()
            tac = (r.get("tactic") or "").strip()
            if gb and tac:
                s03_pairs.append((f"<|goal|>\n{gb}\n<|tactic|>\n", tac))
    bpb_res["ood_soak03_tlm_val"] = conditional_bpb(model, tok, s03_pairs, device)

    # Zero-shot TwinGoldFqt (all 80 files)
    tg_files = sorted(p for p in Path(args.twingold_root).rglob("*.lean") if ".lake" not in p.parts)
    bpb_res["ood_twingold_fqt"] = file_bpb(model, tok, tg_files, device, max_chunks=120)

    # Zero-shot MathCan / GLN / Shtukas (v4.35.0 held-out files)
    mc_files = [Path(f["file"]) for f in mathcan_files]
    bpb_res["ood_mathcan_v435"] = file_bpb(model, tok, mc_files, device, max_chunks=120)

    print("BPB:", {k: v["bpb"] for k, v in bpb_res.items()}, flush=True)

    result: dict[str, Any] = {
        "schema": "lean_math_scale_01.eval_ckpt.v1",
        "ckpt": str(args.ckpt),
        "preset": ckpt.get("preset"),
        "n_params": ckpt.get("n_params"),
        "step": ckpt.get("step"),
        "seen_tokens": ckpt.get("seen_tokens"),
        "train_val_bpb": ckpt.get("val_bpb"),
        "bpb": bpb_res,
    }

    if not args.skip_prove:
        # Use CPU for lean proving beam calls? Keep on `device` (GPU inference is 10x faster for 50M/200M!)
        print("Running live prove_exe tactic search on soak03 (105 thms) ...", flush=True)
        result["soak03_model"] = eval_prove_suite(soak03_files, "model", auto_pool, model=model, tok=tok, budget=args.budget, max_depth=args.max_depth, beam_k=args.beam, auto_k=args.auto_k)
        result["soak03_model_plus_auto"] = eval_prove_suite(soak03_files, "model+auto", auto_pool, model=model, tok=tok, budget=args.budget, max_depth=args.max_depth, beam_k=args.beam, auto_k=args.auto_k)
        print(f"  soak03: model={result['soak03_model']['n_verified_solved']}/105 | +auto={result['soak03_model_plus_auto']['n_verified_solved']}/105", flush=True)

        print(f"Running live prove_exe tactic search on mathcan_v435 ({mathcan_data['total_selected']} thms) ...", flush=True)
        result["mathcan_v435_model"] = eval_prove_suite(mathcan_files, "model", auto_pool, model=model, tok=tok, budget=args.budget, max_depth=args.max_depth, beam_k=args.beam, auto_k=args.auto_k)
        result["mathcan_v435_model_plus_auto"] = eval_prove_suite(mathcan_files, "model+auto", auto_pool, model=model, tok=tok, budget=args.budget, max_depth=args.max_depth, beam_k=args.beam, auto_k=args.auto_k)
        print(f"  mathcan_v435: model={result['mathcan_v435_model']['n_verified_solved']}/{mathcan_data['total_selected']} | +auto={result['mathcan_v435_model_plus_auto']['n_verified_solved']}/{mathcan_data['total_selected']}", flush=True)

    if not args.skip_whole_proof:
        print("Running standalone whole-proof pass@4 ...", flush=True)
        result["whole_proof_soak03_p4"] = eval_whole_proof_passk(soak03_files, model, tok, k=4, max_new_tokens=64)
        result["whole_proof_mathcan_p4"] = eval_whole_proof_passk(mathcan_files, model, tok, k=4, max_new_tokens=64)
        print(f"  whole-proof pass@4: soak03={result['whole_proof_soak03_p4']['n_verified_solved']}/105 | mathcan={result['whole_proof_mathcan_p4']['n_verified_solved']}/{mathcan_data['total_selected']}", flush=True)

    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved eval to {out_path}", flush=True)


if __name__ == "__main__":
    main()
