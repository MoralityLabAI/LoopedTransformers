"""Arm 3D / Hybrid Prover: `LCGRT-v4` Looped Proof-DAG Retriever + Batched AMD XDNA2 NPU Tactic Generator.

Runs with **0 MiB discrete GPU VRAM** (`< 1` host CPU core for LLM inference):
  - `LCGRT-v4-Core` / `LCGRT-v4-Full (+PerNodeOrthogonalCarry)` (`210k–225k` params, CPU FP32):
      Ranks strictly causal in-file (`< line`) and upstream cross-module (`dag_layer < d`)
      premises with their exact Lean 4 signatures, predicts tactic families, tracks failed
      attempts per node via unitary `PerNodeOrthogonalCarry`, and scores states with
      unbounded Lyapunov potential `v_pred` + `bot_head` dead-end quarantine.
  - `Nanbeige-4.2-3B` (`n_loops=2`, 44 effective layers, Q4_1) on AMD Ryzen AI XDNA2 NPU
      via `NanbeigeNPURunner.generate_batched`: fills XDNA2's 64-row AIE2P tiles across
      all active frontier states simultaneously in wave-synchronous multi-step BFS!
  - Live WSL2 `PyPantograph 0.3.19` (`Lean v4.35.0` for `TwinGoldFqt`, `Lean v4.33.1` for
      Bhatt-Kollar `Resolutions`) with mandatory standalone `lake env lean` + `#print axioms`
      certification (`{propext, Classical.choice, Quot.sound}` only, zero `sorryAx`).

Zero hardcoded local paths; configure NPU paths via standard env vars (`NPU_DELI_MODELS_DIR`,
`NPU_DELI_FLM_DIR`, `NPU_DELI_ENGINE_DIR`).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.gleaned_kit import (
    OUTCOME_ERR,
    OUTCOME_OK,
    SoftQuarantineFrontier,
)
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter, LeanDojoPantographGym, PantographConfig, ProofState
from lcgrt_v3.leandojo_gym.resolutions_slice import (
    _extract_open_namespaces,
    _wrap_tactic_with_opens,
    load_resolutions_leaf_slice,
)
from lcgrt_v3.leandojo_gym.twingold_slice import (
    DEFAULT_TWINGOLD_WSL_PROJECT,
    DEFAULT_V435_WSL_PYTHON,
    load_twingold_dag_slice,
)
from .data_dag import (
    CAND_SRC_CROSS,
    CAND_SRC_HYP,
    CAND_SRC_INFILE,
    EVT_TRIED_ERR,
    EVT_USED_PREV,
    MAX_NODES,
    NODE_TYPE_PAD,
    TACTIC_FAMILIES,
    DeclRecord,
    build_live_pantograph_graph,
)
from .models import LCGRTv4DAGReasoner
from .run_arm3c import _index_corpus_decls, _instantiate_model, _upstream_decls_for_module
from .tactic_synth_v4 import synthesize_multistep_tactics


# Generic, corpus-independent Lean 4 few-shot examples (zero TwinGoldFqt or Resolutions leakage!)
_LEAN4_SYSTEM_FEWSHOT = (
    "You are a Lean 4 tactic prover. Given a Lean 4 goal state and retrieved lemmas, "
    "output ONLY 5 candidate single-line Lean 4 tactics (one per line). "
    "No numbering, no markdown, no commentary, no sorry.\n"
    "Examples of valid tactics:\n"
    "by_cases hx : x = 0\n"
    "rw [foo_eq, abs_neg]\n"
    "unfold myDef\n"
    "apply helper_bound\n"
    "exact Finset.sum_nonneg fun i _ => by positivity\n"
)

_TACTIC_HEAD_ALLOW = frozenset({
    "rw", "simp", "simp_rw", "simp_all", "simpa", "dsimp", "unfold", "change", "rwa",
    "exact", "apply", "refine", "convert", "assumption", "use", "exists", "show",
    "have", "let", "obtain", "rcases", "rintro", "intro", "intros", "ext", "funext",
    "constructor", "congr", "left", "right", "cases", "induction",
    "by_cases", "split_ifs", "by_contra", "push_neg", "contrapose", "exfalso",
    "ring", "ring_nf", "linarith", "nlinarith", "omega", "norm_num", "positivity",
    "gcongr", "field_simp", "abel", "rfl", "trivial", "decide", "tauto", "norm_cast", "push_cast",
})


def sanitize_npu_tactic_lines(raw_text: str, *, max_tactics: int = 6) -> List[str]:
    """Extract clean, anti-cheat-verified Lean 4 tactic lines from NPU LLM output."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    # Also drop unclosed <think> tail if truncated
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>")[0]

    out: List[str] = []
    seen: Set[str] = set()
    for line in cleaned.splitlines():
        s = line.strip()
        if not s or s.startswith("```") or s.startswith("--"):
            continue
        # Strip leading numbering / bullets (`1. `, `- `, `* `, `• `)
        s = re.sub(r"^(?:\d+[.)]\s+|[-*•·]\s+)", "", s).strip()
        s = s.strip("`").strip()
        if not s or len(s) > 160:
            continue
        # Skip prose lines
        low = s.lower()
        if any(low.startswith(p) for p in ("wait", "note", "here ", "the ", "let me", "tactics:", "goal:", "output")):
            continue
        # Normalize common LLM Lean 3 -> Lean 4 syntax slips
        s = re.sub(r"^simpl\b", "simp", s)
        s = re.sub(r"^rewrite\s+\[", "rw [", s)
        m_rw_bare = re.match(r"^rewrite\s+([A-Za-z_][A-Za-z0-9_.']*)$", s)
        if m_rw_bare:
            s = f"rw [{m_rw_bare.group(1)}]"
        if s.endswith(".") and not s.endswith(".."):
            s = s[:-1].strip()
        # Verify tactic head is a recognized Lean 4 tactic keyword (filters hallucinations/prose)
        head = re.split(r"[\s(\[\{,:;]+", s)[0]
        if head not in _TACTIC_HEAD_ALLOW:
            continue
        if AntiCheatFilter.violation(s) is not None:
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) >= max_tactics:
                break
    return out


def format_npu_tactic_prompt(
    *,
    goal_target: str,
    goal_vars: Sequence[Tuple[str, str]],
    retrieved_premises: Sequence[Tuple[str, str, str]],  # (source_tag, name, signature_snippet)
    top_families: Sequence[str],
    prev_tactics: Sequence[str],
    failed_tactics: Sequence[str],
    include_lcgrt_context: bool = True,
) -> str:
    """Build a compact, token-efficient prompt for Nanbeige-4.2-3B on AMD XDNA2 NPU."""
    parts = [_LEAN4_SYSTEM_FEWSHOT]
    # Compact local context (last 6 accessible variables)
    vis_vars = [(nm, ty) for nm, ty in goal_vars if nm and "✝" not in nm][-6:]
    parts.append("Goal state:")
    for nm, ty in vis_vars:
        parts.append(f"  {nm} : {ty[:60]}")
    parts.append(f"  |- {goal_target[:170]}")

    if prev_tactics:
        parts.append("Previous steps: " + " ; ".join(prev_tactics[-2:]))

    if include_lcgrt_context:
        if retrieved_premises:
            parts.append("LCGRT-v4 retrieved causal lemmas:")
            for src_tag, nm, sig in retrieved_premises[:4]:
                sig_one = " ".join(sig.splitlines())[:80]
                parts.append(f"  [{src_tag}] {nm}: {sig_one}")
        if top_families:
            parts.append("Suggested tactic families: " + ", ".join(top_families[:2]))
        if failed_tactics:
            parts.append("Avoid failed tactics: " + " ; ".join(list(failed_tactics)[-3:]))

    parts.append("5 candidate Lean 4 tactics (one per line):")
    return "\n".join(parts)


class BatchedXDNA2NPUGenerator:
    """Batched AMD Ryzen AI XDNA2 NPU wrapper around `NanbeigeNPURunner.generate_batched`.

    Uses `0 MiB` discrete GPU VRAM and `< 1` host CPU core (`configure_low_cpu_host(1)`).
    """

    def __init__(
        self,
        *,
        model_dir: Optional[str | Path] = None,
        engine_dir: Optional[str | Path] = None,
        n_loops: int = 2,
        max_new_tokens: int = 64,
        temperature: float = 0.22,
        batch_tile_max: int = 32,
        seed: int = 17,
    ) -> None:
        self.n_loops = int(n_loops)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.batch_tile_max = int(batch_tile_max)
        self.seed = int(seed)

        eng = engine_dir or os.environ.get("NPU_DELI_ENGINE_DIR", "")
        if eng and str(eng) not in sys.path:
            sys.path.insert(0, str(eng))

        models_root = Path(os.environ.get("NPU_DELI_MODELS_DIR", ""))
        self.model_dir = Path(model_dir) if model_dir else (models_root / "nanbeige-4.2-3b-npu")
        if not self.model_dir.exists():
            raise FileNotFoundError(f"NPU model checkpoint not found: {self.model_dir}")

        from transformers import AutoTokenizer
        from npu_deli.nanbeige_runner import NanbeigeNPURunner
        from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host

        configure_low_cpu_host(1)
        self.tok = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
        self.runner = NanbeigeNPURunner(self.model_dir, backend=self.backend, fast_mode=True)
        self.total_prompts = 0
        self.total_decode_tokens = 0
        self.total_wall_s = 0.0
        self.wave_stats: List[Dict[str, Any]] = []

    def _encode_prompt(self, prompt: str) -> List[int]:
        msgs = [{"role": "user", "content": prompt}]
        try:
            txt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.tok.encode(txt, add_special_tokens=False)

    def generate_batch(self, prompts: Sequence[str], *, wave_tag: str = "wave") -> List[List[str]]:
        """Run batched XDNA2 NPU inference across all prompts and return sanitized tactic lists."""
        if not prompts:
            return []
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        eos_ids = {self.tok.eos_token_id} if self.tok.eos_token_id is not None else None
        all_tactics: List[List[str]] = []

        for start in range(0, len(prompts), self.batch_tile_max):
            import gc
            gc.collect()
            chunk = prompts[start : start + self.batch_tile_max]
            pids = [self._encode_prompt(p) for p in chunk]
            t0 = time.perf_counter()
            outs, stats = self.runner.generate_batched(
                pids,
                max_new_tokens=self.max_new_tokens,
                n_loops=self.n_loops,
                temperature=self.temperature,
                top_k=32,
                top_p=0.92,
                pad_token_id=pad_id,
                eos_token_ids=eos_ids,
                seed=self.seed + start,
                prefix_shared=False,
            )
            dt = time.perf_counter() - t0
            self.total_prompts += len(chunk)
            self.total_decode_tokens += int(stats.get("decode_tokens_total", 0))
            self.total_wall_s += dt
            ws = {
                "wave": wave_tag,
                "batch_size": len(chunk),
                "wall_s": round(dt, 2),
                "prefill_tps": round(float(stats.get("prefill_tps", 0.0)), 2),
                "decode_tps_aggregate": round(float(stats.get("decode_tps_aggregate", 0.0)), 2),
                "decode_tokens_total": int(stats.get("decode_tokens_total", 0)),
            }
            self.wave_stats.append(ws)
            print(
                f"  [XDNA2-NPU {wave_tag}] B={ws['batch_size']} in {ws['wall_s']}s "
                f"(prefill={ws['prefill_tps']} tok/s, decode_agg={ws['decode_tps_aggregate']} tok/s, 0 MiB VRAM)",
                flush=True,
            )
            for ids in outs:
                decoded = self.tok.decode(ids, skip_special_tokens=True)
                all_tactics.append(sanitize_npu_tactic_lines(decoded, max_tactics=6))

        return all_tactics

    def close(self) -> None:
        try:
            self.runner.close()
        except Exception:
            pass
        try:
            self.backend.close()
        except Exception:
            pass


@dataclass
class FrontierNode:
    trace: Tuple[str, ...]
    state_hash: str
    goal_target: str
    goal_vars: Tuple[Tuple[str, str], ...]
    n_goals: int
    depth: int
    used_at_step: Dict[str, int] = field(default_factory=dict)
    tried_err_names: Set[str] = field(default_factory=set)
    failed_tactics: List[str] = field(default_factory=list)
    carry_state: Optional[torch.Tensor] = None
    bot_prob: float = 0.0
    v_pred: float = 2.0


@dataclass
class TaskSearchState:
    task: Any
    corpus: str
    policy_name: str
    in_arm3c_core15: bool
    infile_decls: List[DeclRecord]
    cross_decls: List[DeclRecord]
    decl_by_short: Dict[str, DeclRecord]
    plain_opens: List[str]
    scoped_opens: List[str]
    loaded: bool = False
    solved: bool = False
    certified: bool = False
    cert: Optional[Dict[str, Any]] = None
    solved_tactics: List[str] = field(default_factory=list)
    solved_wave: int = -1
    expansions: int = 0
    npu_calls: int = 0
    visited: Set[str] = field(default_factory=set)
    frontier: SoftQuarantineFrontier = field(default_factory=lambda: SoftQuarantineFrontier(bot_prune_thresh=0.78, allow_rescue=True))
    error: Optional[str] = None


def _score_and_build_prompt(
    ts: TaskSearchState,
    node: FrontierNode,
    model: Optional[LCGRTv4DAGReasoner],
    *,
    use_lcgrt_context: bool,
) -> Tuple[str, List[Tuple[str, float]], Optional[Dict[str, Any]], Optional[torch.Tensor], float, float]:
    """Run `LCGRT-v4` on `node`, return `(npu_prompt, template_proposals, gdict, loop_state, v_pred, bot_prob)`."""
    if not use_lcgrt_context or model is None:
        prompt = format_npu_tactic_prompt(
            goal_target=node.goal_target,
            goal_vars=node.goal_vars,
            retrieved_premises=[],
            top_families=[],
            prev_tactics=node.trace,
            failed_tactics=[],
            include_lcgrt_context=False,
        )
        # Minimal generic fallback closer list for blind NPU-Only arm
        fallback = [("simp", 0.5), ("rfl", 0.6), ("positivity", 0.7), ("ring", 0.8), ("omega", 0.9)]
        return prompt, fallback, None, None, 2.0, 0.0

    gdict = build_live_pantograph_graph(
        goal_target=node.goal_target,
        goal_vars=node.goal_vars,
        infile_decls=ts.infile_decls,
        cross_decls=ts.cross_decls,
        prev_tactics=node.trace,
        used_at_step=node.used_at_step,
        tried_err_names=node.tried_err_names,
        dag_layer=getattr(ts.task, "dag_layer", 0),
        line_num=ts.task.line,
        corpus_name=ts.corpus,
        step_idx=node.depth,
    )
    with torch.no_grad():
        nf = torch.from_numpy(gdict["node_feats"][None])
        nt = torch.from_numpy(gdict["node_types"][None])
        et = torch.from_numpy(gdict["edge_types"][None])
        out = model(nf, nt, et, K=6, carry_state=node.carry_state if model.use_carry else None)
        fam_p = F.softmax(out["fam_logits"][0], dim=-1).numpy()
        prem_p = torch.sigmoid(out["prem_logits"][0]).numpy()
        v_pred = float(out["v_pred"][0].item())
        bot_prob = float(torch.sigmoid(out["bot_logit"][0]).item())
        loop_state = out["loop_state"]

    # Gather top-5 causal premises (in-file + upstream cross-module) with exact Lean 4 signatures!
    ranked_prems: List[Tuple[float, str, str, str]] = []
    for idx_n in range(9, 29):
        if not gdict["cand_mask"][idx_n]:
            continue
        nm = gdict["cand_names"][idx_n]
        if not nm:
            continue
        src = int(gdict["cand_source"][idx_n])
        tag = "INFILE" if src == CAND_SRC_INFILE else "CROSS"
        dec = ts.decl_by_short.get(nm.split(".")[-1])
        sig = dec.header_text if dec is not None else nm
        ranked_prems.append((float(prem_p[idx_n]), tag, nm, sig))
    ranked_prems.sort(key=lambda x: -x[0])
    top_prems = [(tag, nm, sig) for _, tag, nm, sig in ranked_prems[:5]]

    fam_order = np.argsort(-fam_p)
    top_fams = [TACTIC_FAMILIES[int(i)] for i in fam_order[:2]]

    prompt = format_npu_tactic_prompt(
        goal_target=node.goal_target,
        goal_vars=node.goal_vars,
        retrieved_premises=top_prems,
        top_families=top_fams,
        prev_tactics=node.trace,
        failed_tactics=node.failed_tactics if model.use_carry else [],
        include_lcgrt_context=True,
    )
    tpl_props = synthesize_multistep_tactics(
        fam_p, prem_p, gdict["cand_mask"], gdict["cand_names"],
        gdict["cand_source"], gdict["cand_is_def"],
        goal_target=node.goal_target, beam=6,
        exclude_tactics=set(node.trace[-2:]),
    )
    return prompt, tpl_props, gdict, loop_state, v_pred, bot_prob


def _replay_to_node(
    gym: LeanDojoPantographGym,
    ts: TaskSearchState,
    trace: Tuple[str, ...],
) -> Optional[ProofState]:
    """Load task via `load_sorry` and replay its short prefix `trace` to reach exact `ProofState`."""
    gym.drop_states()
    try:
        units = gym.load_sorry(ts.task.sorry_snippet, file_path=ts.task.rel_path)
    except Exception:
        return None
    if not units or not units[-1].goals:
        return None
    st = units[-1]
    for tac in trace:
        wrapped = _wrap_tactic_with_opens(tac, ts.plain_opens, ts.scoped_opens)
        res = gym.step(st.state_id, wrapped, goal_id=0)
        if res.status == "err" and wrapped != tac:
            res = gym.step(st.state_id, tac, goal_id=0)
        if res.status == "ok" and isinstance(res.next_raw_state, ProofState):
            st = res.next_raw_state
        else:
            return None
    return st


def _try_certify(gym: LeanDojoPantographGym, ts: TaskSearchState, full_tacs: List[str]) -> Tuple[bool, Dict[str, Any]]:
    cert_tacs = (
        ["classical"] + full_tacs
        if ("Classical" in ts.scoped_opens and "Classical.propDecidable" not in ts.task.prefix_code)
        else full_tacs
    )
    cert = gym.certify_proof(
        statement="",
        prefix_code=ts.task.prefix_code,
        tactics=cert_tacs,
        theorem_name=ts.task.decl_name,
        imports=ts.task.imports,
        timeout_s=90.0,
    )
    info = {
        "passed": cert.passed,
        "reason": cert.reason,
        "axioms": list(cert.axioms),
        "source_sha256": cert.source_sha256[:16],
        "elapsed_s": cert.elapsed_s,
    }
    return cert.passed, info


def _select_unseen_dev_val_cohort(
    twingold_json: Path,
    resolutions_json: Path,
) -> Tuple[List[Tuple[Any, str, bool]], Dict[str, List[DeclRecord]], Dict[str, Tuple[str, ...]], Dict[str, List[DeclRecord]]]:
    """Return `(cohort_items, tg_decls, tg_deps, rs_decls)` where each item is `(task, corpus, in_arm3c_core15)`."""
    tg_val = load_twingold_dag_slice(twingold_json, split="dev_val")
    rs_val = load_resolutions_leaf_slice(resolutions_json, split="dev_val")
    tg_decls, tg_deps, _ = _index_corpus_decls(twingold_json)
    rs_decls, _, _ = _index_corpus_decls(resolutions_json)

    # 1. Exact Arm 3C 17-task (15-loaded) unseen dev_val cohort for strict apples-to-apples comparison
    tg_target_mods = [
        "TwinGoldFqt.LocalMeans",
        "TwinGoldFqt.ResidueCharacters",
        "TwinGoldFqt.ProgressionRange",
        "TwinGoldFqt.SingularConvergence",
        "TwinGoldFqt.GateDeletion",
        "TwinGoldFqt.OddSupport",
    ]
    cohort: List[Tuple[Any, str, bool]] = []
    seen_ids: Set[str] = set()
    for mod in tg_target_mods:
        cands = [t for t in tg_val if t.module == mod and len(t.ground_truth_tactics) <= 3]
        cands.sort(key=lambda t: (len(t.ground_truth_tactics), t.line))
        for t in cands[:2]:
            cohort.append((t, "twingold", True))
            seen_ids.add(t.task_id)

    # 2. Extended 5-theorem unseen TwinGoldFqt multi-step dev_val cohort (still 100% unseen dev_val modules!)
    ext_names = {
        "single_punctured_abs",
        "linear_family_wronskian",
        "familyLocalMean_abs",
        "tail_nonnegative",
        "auxiliary_cross",
    }
    for t in tg_val:
        if t.decl_name in ext_names and t.task_id not in seen_ids:
            cohort.append((t, "twingold", False))
            seen_ids.add(t.task_id)

    # 3. Exact Arm 3C unseen Resolutions dev_val cohort (Lean v4.33.1)
    rs_target_mods = [
        "Desingularization.FunctorialResolution.BigCellCharts.BigCellCharts",
        "Desingularization.FunctorialResolution.JetTubes.DilatedCoordinateChange.ChartIsomorphism",
    ]
    for mod in rs_target_mods:
        cands = [t for t in rs_val if t.module == mod and len(t.ground_truth_tactics) <= 2]
        cands.sort(key=lambda t: (len(t.ground_truth_tactics), t.line))
        for t in cands[:3]:
            cohort.append((t, "resolutions", True))
            seen_ids.add(t.task_id)

    return cohort, tg_decls, tg_deps, rs_decls


def run_wave_synchronous_hybrid_benchmark(
    *,
    ckpt_dir: Path,
    out_json: Path,
    n_waves: int = 3,
    npu_max_new: int = 64,
    npu_batch_tile: int = 32,
) -> Dict[str, Any]:
    """Run wave-synchronous batched XDNA2 NPU + LCGRT-v4 multi-step BFS across unseen `dev_val` modules."""
    t_start = time.perf_counter()
    pkg_dir = Path(__file__).resolve().parent
    gym_dir = pkg_dir.parent / "leandojo_gym"
    tg_json = gym_dir / "twingold_fqt_slice.json"
    rs_json = gym_dir / "resolutions_leaf_slice.json"

    cohort, tg_decls, tg_deps, rs_decls = _select_unseen_dev_val_cohort(tg_json, rs_json)
    print(f"Selected {len(cohort)} unseen dev_val theorems ({sum(1 for _,c,_ in cohort if c=='twingold')} TwinGoldFqt, {sum(1 for _,c,_ in cohort if c=='resolutions')} Resolutions)", flush=True)

    # Load trained Seed-17 LCGRT-v4 checkpoints (210k & 225k params -> < 3 MB RAM!)
    v4_core = _instantiate_model("LCGRT-v4-Core")
    v4_core.load_state_dict(torch.load(ckpt_dir / "LCGRT_v4_Core_s17.pt", map_location="cpu", weights_only=True))
    v4_core.eval()
    v4_full = _instantiate_model("LCGRT-v4-Full")
    v4_full.load_state_dict(torch.load(ckpt_dir / "LCGRT_v4_Full_s17.pt", map_location="cpu", weights_only=True))
    v4_full.eval()

    policy_specs: List[Tuple[str, Optional[LCGRTv4DAGReasoner], bool]] = [
        ("NPU-Only-Blind", None, False),
        ("LCGRT-v4-Core+NPU", v4_core, True),
        ("LCGRT-v4-Full+NPU", v4_full, True),
    ]

    # Build TaskSearchState objects for all (policy, task) pairs
    states_by_policy: Dict[str, List[TaskSearchState]] = {p: [] for p, _, _ in policy_specs}
    for task, corpus, in_core15 in cohort:
        inf_d = tg_decls.get(task.module, []) if corpus == "twingold" else rs_decls.get(task.module, [])
        crs_d = _upstream_decls_for_module(task.module, tg_decls, tg_deps) if corpus == "twingold" else []
        decl_map: Dict[str, DeclRecord] = {}
        for d in crs_d:
            decl_map[d.short_name] = d
        for d in inf_d:
            if d.line < task.line:
                decl_map[d.short_name] = d
        plain_o, scoped_o = _extract_open_namespaces(task.prefix_code, task.namespace)
        if "Classical.propDecidable" in task.prefix_code and "Classical" not in scoped_o:
            scoped_o = list(scoped_o) + ["Classical"]
        for pname, _, _ in policy_specs:
            states_by_policy[pname].append(
                TaskSearchState(
                    task=task,
                    corpus=corpus,
                    policy_name=pname,
                    in_arm3c_core15=in_core15,
                    infile_decls=inf_d,
                    cross_decls=crs_d,
                    decl_by_short=decl_map,
                    plain_opens=list(plain_o),
                    scoped_opens=list(scoped_o),
                )
            )

    # Helper to iterate tasks grouped by corpus & module so Pantograph Server resets minimally
    def _open_corpus_gyms():
        tg_tasks = [ts.task for ts in states_by_policy["NPU-Only-Blind"] if ts.corpus == "twingold"]
        cfg_tg = PantographConfig(
            wsl_python=DEFAULT_V435_WSL_PYTHON,
            imports=tg_tasks[0].imports or ("Mathlib",),
            project_path=DEFAULT_TWINGOLD_WSL_PROJECT,
            timeout_s=150,
        )
        cfg_rs = PantographConfig(
            imports=("Mathlib",),
            project_path="~/lcgrt-leandojo-gym/Resolution",
            core_options=("autoImplicit=false", "maxSynthPendingDepth=3"),
            timeout_s=150,
        )
        return cfg_tg, cfg_rs

    # Stage 0: Extract (or reload cached) root Pantograph ProofStates ONCE per unique theorem
    print("\n=== [Wave Init] Extracting root Pantograph ProofStates for all unseen dev_val theorems ===", flush=True)
    root_cache_file = ckpt_dir / "root_cache_dev_val.json"
    root_meta: Dict[str, Optional[Dict[str, Any]]] = {}
    cfg_tg, cfg_rs = _open_corpus_gyms()

    if root_cache_file.exists():
        root_meta = json.loads(root_cache_file.read_text(encoding="utf-8"))
        print(f"Loaded cached root ProofStates from {root_cache_file.name} ({sum(1 for v in root_meta.values() if v)}/{len(root_meta)} valid)", flush=True)
    else:
        tg_unique = [(t, c) for t, c, _ in cohort if c == "twingold"]
        tg_unique.sort(key=lambda x: (x[0].module, x[0].line))
        active_imp = cfg_tg.imports
        with LeanDojoPantographGym(cfg_tg) as gym_tg:
            for task, _ in tg_unique:
                needed = task.imports or ("Mathlib",)
                if needed != active_imp:
                    gym_tg.reset_server(imports=needed, project_path=DEFAULT_TWINGOLD_WSL_PROJECT, timeout_s=150)
                    active_imp = needed
                gym_tg.drop_states()
                try:
                    units = gym_tg.load_sorry(task.sorry_snippet, file_path=task.rel_path)
                    st = units[-1] if (units and units[-1].goals) else None
                    root_meta[task.task_id] = (
                        {
                            "state_hash": st.state_hash,
                            "target": st.goals[0].target,
                            "variables": [list(v) for v in st.goals[0].variables],
                            "n_goals": st.n_goals,
                        }
                        if st is not None
                        else None
                    )
                except Exception as e:
                    root_meta[task.task_id] = None
                    print(f"  [init skip TG] {task.decl_name}: {str(e)[:100]}", flush=True)

        rs_unique = [(t, c) for t, c, _ in cohort if c == "resolutions"]
        with LeanDojoPantographGym(cfg_rs) as gym_rs:
            for task, _ in rs_unique:
                gym_rs.drop_states()
                try:
                    units = gym_rs.load_sorry(task.sorry_snippet, file_path=task.rel_path)
                    st = units[-1] if (units and units[-1].goals) else None
                    root_meta[task.task_id] = (
                        {
                            "state_hash": st.state_hash,
                            "target": st.goals[0].target,
                            "variables": [list(v) for v in st.goals[0].variables],
                            "n_goals": st.n_goals,
                        }
                        if st is not None
                        else None
                    )
                except Exception as e:
                    root_meta[task.task_id] = None
                    print(f"  [init skip RS] {task.decl_name}: {str(e)[:100]}", flush=True)

        root_cache_file.write_text(json.dumps(root_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    n_loaded_uniq = sum(1 for v in root_meta.values() if v is not None)
    print(f"Loaded {n_loaded_uniq}/{len(cohort)} unseen dev_val theorems cleanly.", flush=True)

    # Seed each policy's SoftQuarantineFrontier with root ProofState
    for pname, mdl, _ in policy_specs:
        for ts in states_by_policy[pname]:
            rm = root_meta.get(ts.task.task_id)
            if rm is None:
                ts.loaded = False
                continue
            ts.loaded = True
            ts.visited.add(rm["state_hash"])
            init_m = mdl.init_carry(1, MAX_NODES, torch.device("cpu")) if (mdl is not None and mdl.use_carry) else None
            ts.frontier.push(
                0.0,
                FrontierNode(
                    trace=(),
                    state_hash=rm["state_hash"],
                    goal_target=rm["target"],
                    goal_vars=tuple((str(v[0]), str(v[1])) for v in rm["variables"]),
                    n_goals=int(rm["n_goals"]),
                    depth=0,
                    carry_state=init_m,
                ),
                bot_prob=0.0,
                depth=0,
            )

    policy_map = {p: (m, use_c) for p, m, use_c in policy_specs}
    npu_totals = {"total_prompts": 0, "total_decode_tokens": 0, "total_npu_wall_s": 0.0, "waves": []}

    for wave in range(n_waves):
        print(f"\n=== [Wave {wave}/{n_waves - 1}] Popping active frontier states & batch-querying XDNA2 NPU ===", flush=True)
        pending: List[Tuple[TaskSearchState, FrontierNode, List[Tuple[str, float]], Optional[Dict[str, Any]], Optional[torch.Tensor], float, float]] = []
        prompts: List[str] = []

        for pname, _, _ in policy_specs:
            mdl, use_c = policy_map[pname]
            for ts in states_by_policy[pname]:
                if not ts.loaded or ts.certified or len(ts.frontier) == 0:
                    continue
                batch = ts.frontier.pop_batch(1)
                if not batch:
                    continue
                node: FrontierNode = batch[0]
                prompt, tpl_props, gdict, lstate, v_pred, bot_p = _score_and_build_prompt(
                    ts, node, mdl, use_lcgrt_context=use_c
                )
                pending.append((ts, node, tpl_props, gdict, lstate, v_pred, bot_p))
                prompts.append(prompt)

        if not pending:
            print(f"  [Wave {wave}] No remaining active frontier states; stopping early.", flush=True)
            break

        # Cache each NPU wave to disk so we never lose NPU compute & release NPU RAM before Pantograph runs!
        wave_cache_file = ckpt_dir / f"npu_wave_W{wave}_n{len(prompts)}.json"
        if wave_cache_file.exists():
            cached_w = json.loads(wave_cache_file.read_text(encoding="utf-8"))
            npu_tactics_list = cached_w["tactics"]
            npu_totals["waves"].extend(cached_w.get("wave_stats", []))
            npu_totals["total_prompts"] += int(cached_w.get("total_prompts", len(prompts)))
            npu_totals["total_decode_tokens"] += int(cached_w.get("total_decode_tokens", 0))
            npu_totals["total_npu_wall_s"] += float(cached_w.get("total_npu_wall_s", 0.0))
            print(f"  [XDNA2-NPU W{wave}] Loaded cached tactics for {len(prompts)} prompts from {wave_cache_file.name}", flush=True)
        else:
            print(f"  [XDNA2-NPU W{wave}] Loading Nanbeige-4.2-3B (n_loops=2, fast_mode=True, 0 MiB GPU VRAM) for {len(prompts)} prompts...", flush=True)
            npu = BatchedXDNA2NPUGenerator(n_loops=2, max_new_tokens=npu_max_new, temperature=0.22, batch_tile_max=npu_batch_tile)
            try:
                npu_tactics_list = npu.generate_batch(prompts, wave_tag=f"W{wave}")
                wave_payload = {
                    "wave": wave,
                    "tactics": npu_tactics_list,
                    "wave_stats": npu.wave_stats,
                    "total_prompts": npu.total_prompts,
                    "total_decode_tokens": npu.total_decode_tokens,
                    "total_npu_wall_s": round(npu.total_wall_s, 2),
                }
                wave_cache_file.write_text(json.dumps(wave_payload, indent=2, ensure_ascii=False), encoding="utf-8")
                npu_totals["waves"].extend(npu.wave_stats)
                npu_totals["total_prompts"] += npu.total_prompts
                npu_totals["total_decode_tokens"] += npu.total_decode_tokens
                npu_totals["total_npu_wall_s"] += npu.total_wall_s
            finally:
                npu.close()
                import gc
                gc.collect()

        # Group pending expansions by corpus & module, execute live in Pantograph with hard timeouts!
        by_corpus_mod: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        for idx_p, (ts, *_rest) in enumerate(pending):
            by_corpus_mod[(ts.corpus, ts.task.module)].append(idx_p)

        for corpus_key, cfg_c in [("twingold", cfg_tg), ("resolutions", cfg_rs)]:
            mod_keys = sorted(k for k in by_corpus_mod if k[0] == corpus_key)
            if not mod_keys:
                continue
            first_ts = pending[by_corpus_mod[mod_keys[0]][0]][0]
            cur_imp = first_ts.task.imports or ("Mathlib",)
            if corpus_key == "twingold":
                cfg_run = PantographConfig(
                    wsl_python=DEFAULT_V435_WSL_PYTHON,
                    imports=cur_imp,
                    project_path=DEFAULT_TWINGOLD_WSL_PROJECT,
                    timeout_s=150,
                )
            else:
                cfg_run = cfg_c

            with LeanDojoPantographGym(cfg_run) as gym:
                for _, mod in mod_keys:
                    idxs = by_corpus_mod[(corpus_key, mod)]
                    needed = pending[idxs[0]][0].task.imports or ("Mathlib",)
                    if corpus_key == "twingold" and needed != cur_imp:
                        try:
                            gym.reset_server(imports=needed, project_path=DEFAULT_TWINGOLD_WSL_PROJECT, timeout_s=150)
                        except Exception:
                            gym.close()
                            gym.config = PantographConfig(
                                wsl_python=DEFAULT_V435_WSL_PYTHON,
                                imports=needed,
                                project_path=DEFAULT_TWINGOLD_WSL_PROJECT,
                                timeout_s=150,
                            )
                            gym.start()
                        cur_imp = needed

                    print(f"  [Pantograph W{wave}] Evaluating module {mod.split('.')[-1]} ({len(idxs)} policy-states)...", flush=True)
                    for idx_p in idxs:
                        ts, node, tpl_props, gdict, lstate, v_pred, bot_p = pending[idx_p]
                        mdl, use_c = policy_map[ts.policy_name]
                        ts.expansions += 1
                        ts.npu_calls += 1

                        try:
                            st = _replay_to_node(gym, ts, node.trace)
                        except Exception as e:
                            print(f"    [skip replay W{wave} {ts.policy_name}] {ts.task.decl_name}: {str(e)[:100]}", flush=True)
                            continue
                        if st is None or not st.goals:
                            continue

                        npu_tacs = npu_tactics_list[idx_p]
                        merged: List[Tuple[str, float]] = []
                        seen_t: Set[str] = set(node.trace[-2:])
                        for r_i, t_str in enumerate(npu_tacs):
                            if t_str not in seen_t:
                                seen_t.add(t_str)
                                merged.append((t_str, 0.15 * r_i))
                        for t_str, t_cost in tpl_props:
                            if t_str not in seen_t:
                                seen_t.add(t_str)
                                merged.append((t_str, 0.30 + t_cost))

                        cur_m = node.carry_state
                        cur_err_names = set(node.tried_err_names)
                        cur_failed_tacs = list(node.failed_tactics)

                        for raw_tac, step_cost in merged[:10]:
                            wrapped = _wrap_tactic_with_opens(raw_tac, ts.plain_opens, ts.scoped_opens)
                            try:
                                res = gym.step(st.state_id, wrapped, goal_id=0)
                                if res.status == "err" and wrapped != raw_tac:
                                    res = gym.step(st.state_id, raw_tac, goal_id=0)
                            except (TimeoutError, RuntimeError) as e:
                                print(f"    [timeout recover W{wave} {ts.policy_name}] {ts.task.decl_name} on {raw_tac[:40]!r}: {str(e)[:80]}", flush=True)
                                st = _replay_to_node(gym, ts, node.trace)
                                if st is None or not st.goals:
                                    break
                                continue

                            if res.status == "solved":
                                full_tacs = list(node.trace) + [raw_tac]
                                try:
                                    ok_cert, cinfo = _try_certify(gym, ts, full_tacs)
                                except Exception:
                                    ok_cert, cinfo = False, {"passed": False, "reason": "cert_timeout"}
                                if ok_cert:
                                    ts.solved = True
                                    ts.certified = True
                                    ts.cert = cinfo
                                    ts.solved_tactics = full_tacs
                                    ts.solved_wave = wave
                                    print(
                                        f"  [CERT W{wave} {ts.policy_name}] {ts.task.module.split('.')[-1]}.{ts.task.decl_name} "
                                        f"tactics={full_tacs} axioms={cinfo['axioms']} sha={cinfo['source_sha256']}",
                                        flush=True,
                                    )
                                    break
                            elif res.status == "ok" and isinstance(res.next_raw_state, ProofState):
                                nxt_st = res.next_raw_state
                                closed_in_1ply = False
                                quick_closers = ["positivity", "ring", "omega", "linarith", "norm_num", "simp", "rfl", "assumption"]
                                if use_c and gdict is not None:
                                    for t_tpl, _ in tpl_props[:4]:
                                        if t_tpl.startswith(("exact ", "apply ", "simp [", "split_ifs")):
                                            quick_closers.append(t_tpl)
                                for qc in quick_closers:
                                    w_qc = _wrap_tactic_with_opens(qc, ts.plain_opens, ts.scoped_opens)
                                    try:
                                        r_qc = gym.step(nxt_st.state_id, w_qc, goal_id=0)
                                        if r_qc.status == "err" and w_qc != qc:
                                            r_qc = gym.step(nxt_st.state_id, qc, goal_id=0)
                                    except (TimeoutError, RuntimeError):
                                        break
                                    if r_qc.status == "solved":
                                        full_tacs = list(node.trace) + [raw_tac, qc]
                                        try:
                                            ok_cert, cinfo = _try_certify(gym, ts, full_tacs)
                                        except Exception:
                                            ok_cert, cinfo = False, {"passed": False, "reason": "cert_timeout"}
                                        if ok_cert:
                                            ts.solved = True
                                            ts.certified = True
                                            ts.cert = cinfo
                                            ts.solved_tactics = full_tacs
                                            ts.solved_wave = wave
                                            closed_in_1ply = True
                                            print(
                                                f"  [CERT W{wave}+1ply {ts.policy_name}] {ts.task.module.split('.')[-1]}.{ts.task.decl_name} "
                                                f"tactics={full_tacs} axioms={cinfo['axioms']} sha={cinfo['source_sha256']}",
                                                flush=True,
                                            )
                                            break
                                if closed_in_1ply:
                                    break

                                if nxt_st.state_hash not in ts.visited and nxt_st.goals and (node.depth + 1) < n_waves:
                                    ts.visited.add(nxt_st.state_hash)
                                    nxt_used = dict(node.used_at_step)
                                    nxt_m = cur_m
                                    if gdict is not None:
                                        evt = torch.zeros((1, MAX_NODES), dtype=torch.long)
                                        for idx_n in range(1, 29):
                                            nm = gdict["cand_names"][idx_n]
                                            if nm and nm in raw_tac:
                                                nxt_used[nm] = node.depth
                                                evt[0, idx_n] = EVT_USED_PREV
                                        if mdl is not None and mdl.use_carry and cur_m is not None and lstate is not None:
                                            with torch.no_grad():
                                                nt_t = torch.from_numpy(gdict["node_types"][None])
                                                nxt_m = mdl.update_carry(
                                                    cur_m, lstate,
                                                    torch.tensor([OUTCOME_OK], dtype=torch.long),
                                                    evt, node_mask=(nt_t != NODE_TYPE_PAD),
                                                )
                                    prio = float(node.depth + 1) * 0.60 + float(step_cost) + 0.30 * float(nxt_st.n_goals) + 0.15 * v_pred
                                    ng0 = nxt_st.goals[0]
                                    ts.frontier.push(
                                        prio,
                                        FrontierNode(
                                            trace=tuple(list(node.trace) + [raw_tac]),
                                            state_hash=nxt_st.state_hash,
                                            goal_target=ng0.target,
                                            goal_vars=ng0.variables,
                                            n_goals=nxt_st.n_goals,
                                            depth=node.depth + 1,
                                            used_at_step=nxt_used,
                                            tried_err_names=set(cur_err_names),
                                            failed_tactics=list(cur_failed_tacs),
                                            carry_state=nxt_m,
                                            bot_prob=bot_p,
                                            v_pred=v_pred,
                                        ),
                                        bot_prob=bot_p,
                                        depth=node.depth + 1,
                                    )
                            else:
                                cur_failed_tacs.append(raw_tac)
                                if gdict is not None:
                                    evt_err = torch.zeros((1, MAX_NODES), dtype=torch.long)
                                    any_hit = False
                                    for idx_n in range(1, 29):
                                        nm = gdict["cand_names"][idx_n]
                                        if nm and nm in raw_tac:
                                            cur_err_names.add(nm)
                                            evt_err[0, idx_n] = EVT_TRIED_ERR
                                            any_hit = True
                                    if any_hit and mdl is not None and mdl.use_carry and cur_m is not None and lstate is not None:
                                        with torch.no_grad():
                                            nt_t = torch.from_numpy(gdict["node_types"][None])
                                            cur_m = mdl.update_carry(
                                                cur_m, lstate,
                                                torch.tensor([OUTCOME_ERR], dtype=torch.long),
                                                evt_err, node_mask=(nt_t != NODE_TYPE_PAD),
                                            )

    # Build comprehensive summary across BOTH exact Arm 3C 15-theorem cohort AND full 20-theorem cohort
    summary: Dict[str, Any] = {}
    receipts: Dict[str, List[Dict[str, Any]]] = {}
    for pname, _, _ in policy_specs:
        rows = states_by_policy[pname]
        loaded_all = [x for x in rows if x.loaded]
        loaded_c15 = [x for x in loaded_all if x.in_arm3c_core15]
        loaded_tg = [x for x in loaded_all if x.corpus == "twingold"]
        loaded_rs = [x for x in loaded_all if x.corpus == "resolutions"]

        cert_all = [x for x in loaded_all if x.certified]
        cert_c15 = [x for x in loaded_c15 if x.certified]
        cert_tg = [x for x in loaded_tg if x.certified]
        cert_rs = [x for x in loaded_rs if x.certified]

        summary[pname] = {
            "arm3c_core15_certified": f"{len(cert_c15)}/{len(loaded_c15)}",
            "arm3c_core15_rate": round(len(cert_c15) / max(1, len(loaded_c15)), 4),
            "full_unseen_certified": f"{len(cert_all)}/{len(loaded_all)}",
            "full_unseen_rate": round(len(cert_all) / max(1, len(loaded_all)), 4),
            "twingold_certified": f"{len(cert_tg)}/{len(loaded_tg)}",
            "resolutions_certified": f"{len(cert_rs)}/{len(loaded_rs)}",
            "mean_expansions_solved": round(float(np.mean([x.expansions for x in cert_all])) if cert_all else 0.0, 2),
            "certified_theorems": [x.task.decl_name for x in cert_all],
        }
        receipts[pname] = [
            {
                "corpus": x.corpus,
                "module": x.task.module,
                "dag_layer": getattr(x.task, "dag_layer", 0),
                "full_name": x.task.full_name,
                "decl_name": x.task.decl_name,
                "in_arm3c_core15": x.in_arm3c_core15,
                "loaded": x.loaded,
                "certified": x.certified,
                "tactics": x.solved_tactics,
                "solved_wave": x.solved_wave,
                "expansions": x.expansions,
                "npu_calls": x.npu_calls,
                "quarantined": x.frontier.pruned_count,
                "rescued": x.frontier.rescued_count,
                "cert": x.cert,
            }
            for x in rows
        ]

    payload = {
        "schema": "lcgrt_v3.arm3c_twingold_v4.npu_hybrid_benchmark.v1",
        "evidence_tier": "development_only",
        "hardware": "AMD_Ryzen_AI_XDNA2_NPU_0MiB_GPU_VRAM + CPU_FP32_LCGRTv4 + WSL2_Pantograph",
        "npu_model": "Nanbeige-4.2-3B (Q4_1, n_loops=2, fast_mode=True)",
        "n_waves": n_waves,
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "npu_stats": {
            "total_prompts": npu_totals["total_prompts"],
            "total_decode_tokens": npu_totals["total_decode_tokens"],
            "total_npu_wall_s": round(float(npu_totals["total_npu_wall_s"]), 2),
            "waves": npu_totals["waves"],
        },
        "summary": summary,
        "receipts": receipts,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== NPU HYBRID SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved {out_json} (total_elapsed={payload['total_elapsed_s']}s)", flush=True)
    return payload


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run LCGRT-v4 + Batched XDNA2 NPU hybrid multi-step prover.")
    ap.add_argument("--ckpt-dir", required=True, help="Directory containing trained LCGRT-v4 Seed-17 .pt checkpoints.")
    ap.add_argument("--out-json", default=str(Path(__file__).resolve().parent / "npu_hybrid_receipts.json"))
    ap.add_argument("--waves", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--batch-tile", type=int, default=32)
    args = ap.parse_args()

    run_wave_synchronous_hybrid_benchmark(
        ckpt_dir=Path(args.ckpt_dir),
        out_json=Path(args.out_json),
        n_waves=args.waves,
        npu_max_new=args.max_new,
        npu_batch_tile=args.batch_tile,
    )
