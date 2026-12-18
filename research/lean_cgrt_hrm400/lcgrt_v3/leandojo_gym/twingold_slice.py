"""Causal multi-module DAG slice extractor & live Pantograph v4.35.0 verifier
for `patrickdugan/TwinGoldFqt` (finite-field Twin Primes & Goldbach formalization).

Key properties:
  - Full 73-module / 49-layer proof DAG awareness (`Pole` at layer 0 -> `ExpansionAssembly`
    at layer 47), computing topological depth and transitive upstream closures.
  - Strict zero-leakage causal evaluation:
      * Environment imports ONLY the module's declared upstream imports (`task.imports`,
        strictly DAG layers < d; NEVER the target module or any downstream module).
      * `prefix_code` contains ONLY lines strictly preceding the target proof body
        (with any mid-file `#print axioms ...` commands scrubbed), ending at `:= by`.
  - Dual premise provenance for Arm 3B / looped premise-graph models:
      * `in_file_preceding_decls` / `used_in_file_decls`: earlier local decls in same file.
      * `used_cross_module_decls`: decls from strictly upstream `TwinGoldFqt.*` modules.
  - Supports both multi-line `:= by` blocks and inline `:= by <tactic>` theorems.
  - Stratified whole-module deterministic `dev_train` / `dev_val` split (0 module overlap)
    enforced by `SealGuard`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .bridge import LeanDojoPantographGym, PantographConfig, ProofState, SealGuard
from .resolutions_slice import (
    _extract_open_namespaces,
    _split_top_level_tactics,
    _wrap_tactic_with_opens,
)


_IMP_RE = re.compile(r"^\s*import\s+([A-Za-z0-9_.]+)", re.MULTILINE)
_NS_RE = re.compile(r"^\s*namespace\s+([A-Za-z0-9_.]+)")
_END_RE = re.compile(r"^\s*end(?:\s+([A-Za-z0-9_.]+))?\s*$")
_DECL_START_RE = re.compile(
    r"^(?:@\[[^\]]+\]\s*)*(?:(?:private|protected|noncomputable|local)\s+)*"
    r"(theorem|lemma|def|abbrev|structure|class|inductive|instance)\s+([A-Za-z0-9_'\.]+)"
)
_TOP_LEVEL_BOUNDARY_RE = re.compile(
    r"^(?:@\[|(?:private|protected|noncomputable|local|scoped)\s+|"
    r"(?:theorem|lemma|def|abbrev|structure|class|inductive|instance|section|end|namespace|variable|open|universe|set_option|attribute|#print|/-|/--))"
)
_INLINE_BY_RE = re.compile(r"^(.*?):=\s*by(?:\s+(.+))?\s*$")
_PRINT_AXIOMS_RE = re.compile(r"^\s*#print\s+axioms\b")
_STD_PREFIXES = ("Mathlib", "Init", "Std", "Lean", "Batteries", "Aesop", "Qq")

DEFAULT_V435_WSL_PYTHON = os.environ.get(
    "LCGRT_LEANDOJO_V435_PY", "$HOME/lcgrt-leandojo-gym/.venv-v435/bin/python"
)
DEFAULT_TWINGOLD_WSL_PROJECT = os.environ.get(
    "LCGRT_TWINGOLD_PROJECT", "~/lcgrt-leandojo-gym/TwinGoldFqt"
)


@dataclass(frozen=True)
class TwinGoldModuleInfo:
    module: str
    rel_path: str
    dag_layer: int
    n_lines: int
    n_tactic_theorems: int
    n_all_decls: int
    imports: Tuple[str, ...]
    local_imports: Tuple[str, ...]
    split: str


@dataclass(frozen=True)
class TwinGoldTheoremTask:
    task_id: str
    module: str
    rel_path: str
    dag_layer: int
    namespace: str
    decl_name: str
    full_name: str
    kind: str
    line: int
    imports: Tuple[str, ...]
    local_imports: Tuple[str, ...]
    in_file_preceding_decls: Tuple[str, ...]
    used_in_file_decls: Tuple[str, ...]
    used_cross_module_decls: Tuple[str, ...]
    ground_truth_tactics: Tuple[str, ...]
    prefix_code: str
    sorry_snippet: str
    split: str = "dev_val"


def _scrub_prefix_lines(lines: Sequence[str]) -> str:
    """Drop mid-file `#print axioms ...` lines from causal prefixes."""
    cleaned = [ln for ln in lines if not _PRINT_AXIOMS_RE.match(ln)]
    return "\n".join(cleaned) + "\n"


def _extract_decl_names(source_text: str) -> Tuple[str, ...]:
    """Collect all top-level declaration names defined in a module."""
    out: List[str] = []
    for ln in source_text.splitlines():
        if ln.startswith(" ") or ln.startswith("\t"):
            continue
        m = _DECL_START_RE.match(ln)
        if m:
            out.append(m.group(2))
    return tuple(out)


def _compute_dag_layers(local_deps: Dict[str, Tuple[str, ...]]) -> Dict[str, int]:
    """Compute longest-path topological depth for every module in the project DAG."""
    memo: Dict[str, int] = {}

    def depth(mod: str, stack: Set[str]) -> int:
        if mod in memo:
            return memo[mod]
        if mod in stack:
            return 0
        stack.add(mod)
        ds = [1 + depth(dep, stack) for dep in local_deps.get(mod, ()) if dep in local_deps]
        stack.remove(mod)
        memo[mod] = max(ds) if ds else 0
        return memo[mod]

    for m in local_deps:
        depth(m, set())
    return memo


def _transitive_closure(mod: str, local_deps: Dict[str, Tuple[str, ...]]) -> List[str]:
    visited: Set[str] = set()
    order: List[str] = []

    def dfs(cur: str) -> None:
        for dep in local_deps.get(cur, ()):
            if dep in local_deps and dep not in visited:
                visited.add(dep)
                dfs(dep)
                order.append(dep)

    dfs(mod)
    return order


def extract_twingold_module_tasks(
    rel_path: str,
    source_text: str,
    *,
    dag_layer: int = 0,
    upstream_decls_by_mod: Optional[Dict[str, Tuple[str, ...]]] = None,
    split: str = "dev_val",
    max_header_lines: int = 35,
    max_tactic_blocks: int = 64,
) -> Tuple[List[TwinGoldTheoremTask], List[dict[str, Any]]]:
    """Extract all top-level tactic theorems/lemmas (multi-line & inline `:= by`) from a module."""
    lines = source_text.splitlines()
    mod = rel_path[:-5].replace("/", ".") if rel_path.endswith(".lean") else rel_path
    imports = tuple(_IMP_RE.findall(source_text))
    local_imports = tuple(imp for imp in imports if not imp.startswith(_STD_PREFIXES))

    # Build quick lookup of upstream cross-module decl short names -> module.decl
    upstream_lookup: Dict[str, str] = {}
    if upstream_decls_by_mod:
        for umod, udecls in upstream_decls_by_mod.items():
            short_mod = umod.split(".")[-1]
            for d in udecls:
                short_d = d.split(".")[-1]
                # Keep nearest / latest definition if shadowed
                upstream_lookup[short_d] = f"{short_mod}.{short_d}"

    ns_stack: List[str] = []
    preceding_decls: List[str] = []
    tasks: List[TwinGoldTheoremTask] = []
    compact_rows: List[dict[str, Any]] = []

    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        m_ns = _NS_RE.match(ln)
        if m_ns:
            ns_stack.append(m_ns.group(1))
            i += 1
            continue
        m_end = _END_RE.match(ln)
        if m_end:
            end_name = m_end.group(1)
            if end_name and ns_stack and ns_stack[-1] == end_name:
                ns_stack.pop()
            i += 1
            continue

        if ln.startswith(" ") or ln.startswith("\t"):
            i += 1
            continue

        m_decl = _DECL_START_RE.match(ln)
        if not m_decl:
            i += 1
            continue

        kind, decl_name = m_decl.group(1), m_decl.group(2)
        decl_start_line = i

        header_end = i
        found_by = False
        inline_tactic: Optional[str] = None
        inline_header_prefix: Optional[str] = None
        while header_end < min(n, i + max_header_lines):
            cur_ln = lines[header_end]
            m_by = _INLINE_BY_RE.match(cur_ln)
            if m_by:
                found_by = True
                if m_by.group(2) and m_by.group(2).strip():
                    inline_tactic = m_by.group(2).strip()
                    inline_header_prefix = m_by.group(1).rstrip() + " := by"
                break
            if ":=" in cur_ln:
                break
            header_end += 1

        body_end = header_end + 1
        while body_end < n:
            b_ln = lines[body_end]
            if b_ln and not b_ln.startswith(" ") and not b_ln.startswith("\t") and _TOP_LEVEL_BOUNDARY_RE.match(b_ln):
                break
            body_end += 1

        if kind in ("theorem", "lemma") and found_by:
            if inline_tactic is not None:
                # Could still have continuation lines if indented below inline tactic, though rare
                extra_lines = lines[header_end + 1 : body_end]
                extra_blocks = _split_top_level_tactics(extra_lines)
                tactic_blocks = [inline_tactic] + extra_blocks
                joined_proof = inline_tactic + ("\n" + "\n".join(extra_lines) if extra_lines else "")
            else:
                proof_lines = lines[header_end + 1 : body_end]
                tactic_blocks = _split_top_level_tactics(proof_lines)
                joined_proof = "\n".join(proof_lines)

            if 1 <= len(tactic_blocks) <= max_tactic_blocks:
                has_shortcut = bool(re.search(r"\b(sorry|admit|axiom)\b", joined_proof))
                if not has_shortcut:
                    ns_str = ".".join(ns_stack)
                    full_name = f"{ns_str}.{decl_name}" if ns_str and not decl_name.startswith("_root_.") else decl_name
                    if inline_header_prefix is not None:
                        prefix_lines = list(lines[:header_end]) + [inline_header_prefix]
                    else:
                        prefix_lines = list(lines[: header_end + 1])
                    prefix_code = _scrub_prefix_lines(prefix_lines)
                    sorry_snippet = prefix_code + "  sorry\n"

                    used_local = tuple(
                        d for d in preceding_decls
                        if re.search(rf"(?<![A-Za-z0-9_']){re.escape(d.split('.')[-1])}(?![A-Za-z0-9_'])", joined_proof)
                    )
                    used_local_short = {d.split(".")[-1] for d in used_local}
                    used_cross = tuple(
                        sorted(
                            {
                                ref
                                for short_d, ref in upstream_lookup.items()
                                if short_d not in used_local_short
                                and re.search(rf"(?<![A-Za-z0-9_']){re.escape(short_d)}(?![A-Za-z0-9_'])", joined_proof)
                            }
                        )
                    )

                    tid = hashlib.sha256(f"{mod}:{decl_start_line}:{full_name}".encode("utf-8")).hexdigest()[:16]
                    task = TwinGoldTheoremTask(
                        task_id=tid,
                        module=mod,
                        rel_path=rel_path,
                        dag_layer=dag_layer,
                        namespace=ns_str,
                        decl_name=decl_name,
                        full_name=full_name,
                        kind=kind,
                        line=decl_start_line + 1,
                        imports=imports,
                        local_imports=local_imports,
                        in_file_preceding_decls=tuple(preceding_decls),
                        used_in_file_decls=used_local,
                        used_cross_module_decls=used_cross,
                        ground_truth_tactics=tuple(tactic_blocks),
                        prefix_code=prefix_code,
                        sorry_snippet=sorry_snippet,
                        split=split,
                    )
                    tasks.append(task)
                    row = asdict(task)
                    row.pop("prefix_code", None)
                    row.pop("sorry_snippet", None)
                    row["prefix_end_line"] = header_end if inline_header_prefix is not None else header_end + 1
                    if inline_header_prefix is not None:
                        row["inline_header_line"] = inline_header_prefix
                    compact_rows.append(row)

        preceding_decls.append(decl_name)
        i = body_end

    return tasks, compact_rows


def build_twingold_dag_slice(
    repo_root: str | Path,
    *,
    val_fraction: float = 0.25,
    seal_guard: Optional[SealGuard] = None,
) -> dict[str, Any]:
    """Build the complete deduplicated 73-module / 49-layer causal DAG slice for `TwinGoldFqt`."""
    root = Path(repo_root)
    guard = seal_guard or SealGuard()
    src_dir = root / "TwinGoldFqt"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Expected TwinGoldFqt/ directory under {root}")

    toolchain = (root / "lean-toolchain").read_text(encoding="utf-8").strip() if (root / "lean-toolchain").exists() else "leanprover/lean4:v4.35.0"
    mathlib_rev = ""
    if (root / "lakefile.toml").exists():
        m_rev = re.search(r'rev\s*=\s*"([0-9a-f]+)"', (root / "lakefile.toml").read_text(encoding="utf-8"))
        if m_rev:
            mathlib_rev = m_rev.group(1)

    # Pass 1: Read all modules, imports, and declarations
    module_sources: Dict[str, str] = {}
    mod_to_rel: Dict[str, str] = {}
    local_deps: Dict[str, Tuple[str, ...]] = {}
    all_imports: Dict[str, Tuple[str, ...]] = {}
    mod_decls: Dict[str, Tuple[str, ...]] = {}

    for p in sorted(src_dir.glob("*.lean")):
        rel = p.relative_to(root).as_posix()
        guard.assert_allowed_path(rel)
        txt = p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        mod = rel[:-5].replace("/", ".")
        imps = tuple(_IMP_RE.findall(txt))
        loc = tuple(i for i in imps if not i.startswith(_STD_PREFIXES))
        module_sources[rel] = txt
        mod_to_rel[mod] = rel
        all_imports[mod] = imps
        local_deps[mod] = loc
        mod_decls[mod] = _extract_decl_names(txt)

    layers = _compute_dag_layers(local_deps)

    # Stratified deterministic whole-module train/val split across DAG depth quartiles
    # Ensures dev_val spans shallow, mid, and deep layers with 0 module overlap.
    ordered_mods = sorted(mod_to_rel.keys(), key=lambda m: (layers[m], m))
    val_mods: Set[str] = set()
    # Bucket into 4 depth quartiles and take deterministic hash-selected val_fraction in each
    n_mods = len(ordered_mods)
    q_size = max(1, (n_mods + 3) // 4)
    for q in range(4):
        bucket = ordered_mods[q * q_size : (q + 1) * q_size]
        if not bucket:
            continue
        ranked = sorted(bucket, key=lambda m: hashlib.sha256(f"twingold_split_v1:{m}".encode("utf-8")).hexdigest())
        k_val = max(1, int(round(len(bucket) * val_fraction)))
        for m in ranked[:k_val]:
            val_mods.add(m)

    # Pass 2: Extract tasks per module with full upstream cross-module decl provenance
    module_infos: List[TwinGoldModuleInfo] = []
    all_tasks: List[TwinGoldTheoremTask] = []
    compact_tasks: List[dict[str, Any]] = []

    for mod in ordered_mods:
        rel = mod_to_rel[mod]
        txt = module_sources[rel]
        split = "dev_val" if mod in val_mods else "dev_train"
        upstream_mods = _transitive_closure(mod, local_deps)
        upstream_decls = {um: mod_decls[um] for um in upstream_mods}
        mod_tasks, mod_compact = extract_twingold_module_tasks(
            rel,
            txt,
            dag_layer=layers[mod],
            upstream_decls_by_mod=upstream_decls,
            split=split,
        )
        all_tasks.extend(mod_tasks)
        compact_tasks.extend(mod_compact)
        module_infos.append(
            TwinGoldModuleInfo(
                module=mod,
                rel_path=rel,
                dag_layer=layers[mod],
                n_lines=len(txt.splitlines()),
                n_tactic_theorems=len(mod_tasks),
                n_all_decls=len(mod_decls[mod]),
                imports=all_imports[mod],
                local_imports=local_deps[mod],
                split=split,
            )
        )

    n_tasks = len(all_tasks)
    n_infile = sum(1 for t in all_tasks if len(t.used_in_file_decls) > 0)
    n_cross = sum(1 for t in all_tasks if len(t.used_cross_module_decls) > 0)
    n_either = sum(1 for t in all_tasks if len(t.used_in_file_decls) > 0 or len(t.used_cross_module_decls) > 0)
    n_multistep = sum(1 for t in all_tasks if len(t.ground_truth_tactics) >= 2)
    max_layer = max(layers.values()) if layers else 0

    return {
        "schema": "lcgrt_v3.leandojo_gym.twingold_fqt_dag_slice.v1",
        "repo": "https://github.com/patrickdugan/TwinGoldFqt",
        "toolchain": toolchain,
        "mathlib_rev": mathlib_rev,
        "n_modules": len(module_infos),
        "n_dag_layers": max_layer + 1,
        "n_dev_train_modules": sum(1 for m in module_infos if m.split == "dev_train"),
        "n_dev_val_modules": sum(1 for m in module_infos if m.split == "dev_val"),
        "n_tasks": n_tasks,
        "n_dev_train": sum(1 for t in all_tasks if t.split == "dev_train"),
        "n_dev_val": sum(1 for t in all_tasks if t.split == "dev_val"),
        "n_tasks_using_infile_lemma": n_infile,
        "infile_usage_rate": round(n_infile / max(1, n_tasks), 4),
        "n_tasks_using_cross_module_lemma": n_cross,
        "cross_module_usage_rate": round(n_cross / max(1, n_tasks), 4),
        "n_tasks_using_project_lemma": n_either,
        "project_lemma_usage_rate": round(n_either / max(1, n_tasks), 4),
        "n_multistep_tasks": n_multistep,
        "multistep_rate": round(n_multistep / max(1, n_tasks), 4),
        "modules": [asdict(m) for m in module_infos],
        "module_sources": module_sources,
        "tasks": compact_tasks,
    }


def load_twingold_dag_slice(
    slice_json_path: str | Path,
    *,
    split: Optional[str] = None,
    min_layer: Optional[int] = None,
    max_layer: Optional[int] = None,
    seal_guard: Optional[SealGuard] = None,
) -> List[TwinGoldTheoremTask]:
    """Hydrate compact `twingold_fqt_slice.json` back into full `TwinGoldTheoremTask` objects."""
    path = Path(slice_json_path)
    guard = seal_guard or SealGuard()
    guard.assert_allowed_path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    mod_lines = {rel: txt.splitlines() for rel, txt in (data.get("module_sources") or {}).items()}
    out: List[TwinGoldTheoremTask] = []
    for rec in data.get("tasks", []):
        if split is not None and rec.get("split") != split:
            continue
        layer = int(rec.get("dag_layer", 0))
        if min_layer is not None and layer < min_layer:
            continue
        if max_layer is not None and layer > max_layer:
            continue
        guard.assert_allowed_task(
            full_name=rec.get("full_name", ""),
            file_path=rec.get("rel_path", ""),
            split=rec.get("split", ""),
        )
        lines = mod_lines[rec["rel_path"]]
        end_ln = int(rec["prefix_end_line"])
        prefix_lines = list(lines[:end_ln])
        if "inline_header_line" in rec:
            prefix_lines.append(rec["inline_header_line"])
        prefix_code = _scrub_prefix_lines(prefix_lines)
        sorry_snippet = prefix_code + "  sorry\n"
        out.append(
            TwinGoldTheoremTask(
                task_id=rec["task_id"],
                module=rec["module"],
                rel_path=rec["rel_path"],
                dag_layer=layer,
                namespace=rec["namespace"],
                decl_name=rec["decl_name"],
                full_name=rec["full_name"],
                kind=rec["kind"],
                line=int(rec["line"]),
                imports=tuple(rec["imports"]),
                local_imports=tuple(rec["local_imports"]),
                in_file_preceding_decls=tuple(rec["in_file_preceding_decls"]),
                used_in_file_decls=tuple(rec["used_in_file_decls"]),
                used_cross_module_decls=tuple(rec["used_cross_module_decls"]),
                ground_truth_tactics=tuple(rec["ground_truth_tactics"]),
                prefix_code=prefix_code,
                sorry_snippet=sorry_snippet,
                split=rec.get("split", "dev_val"),
            )
        )
    return out


def replay_and_certify_twingold_task(
    gym: LeanDojoPantographGym,
    task: TwinGoldTheoremTask,
    *,
    certify_standalone: bool = True,
) -> dict[str, Any]:
    """Replay a `TwinGoldTheoremTask` step-by-step in Pantograph (with strictly causal
    upstream imports already loaded in `gym`) and run standalone `#print axioms`."""
    # Strict causal safety check: never allow target module itself in active imports
    if task.module in gym._active_imports or "TwinGoldFqt" in gym._active_imports:
        raise PermissionError(
            f"Causal leakage guard: active imports {gym._active_imports} must not include target {task.module!r}"
        )

    gym.drop_states()
    try:
        units = gym.load_sorry(task.sorry_snippet, file_path=task.rel_path)
    except Exception as e:
        return {
            "task_id": task.task_id,
            "module": task.module,
            "dag_layer": task.dag_layer,
            "full_name": task.full_name,
            "imports": list(task.imports),
            "n_gt_steps": len(task.ground_truth_tactics),
            "n_infile_used": len(task.used_in_file_decls),
            "n_cross_used": len(task.used_cross_module_decls),
            "used_in_file_decls": list(task.used_in_file_decls),
            "used_cross_module_decls": list(task.used_cross_module_decls),
            "loaded": False,
            "n_init_goals": 0,
            "init_target": "",
            "steps_ok": 0,
            "replayed": False,
            "certified": False,
            "cert": None,
            "error": str(e)[:300],
        }
    if not units:
        return {
            "task_id": task.task_id,
            "module": task.module,
            "dag_layer": task.dag_layer,
            "full_name": task.full_name,
            "imports": list(task.imports),
            "n_gt_steps": len(task.ground_truth_tactics),
            "n_infile_used": len(task.used_in_file_decls),
            "n_cross_used": len(task.used_cross_module_decls),
            "used_in_file_decls": list(task.used_in_file_decls),
            "used_cross_module_decls": list(task.used_cross_module_decls),
            "loaded": False,
            "n_init_goals": 0,
            "init_target": "",
            "steps_ok": 0,
            "replayed": False,
            "certified": False,
            "cert": None,
            "error": "load_sorry returned no goal state",
        }

    st: ProofState = units[-1]
    n_init_goals = st.n_goals
    init_target = st.primary_target
    steps_ok = 0
    replayed = False
    err_msg = None
    plain_opens, scoped_opens = _extract_open_namespaces(task.prefix_code, task.namespace)
    if "Classical.propDecidable" in task.prefix_code and "Classical" not in scoped_opens:
        scoped_opens = list(scoped_opens) + ["Classical"]

    for tac in task.ground_truth_tactics:
        # In Lean 4, `classical` is a block-scoped combinator (`classical <tacticSeq>`),
        # not a standalone Pantograph tactic; activate `open scoped Classical` for subsequent steps.
        if tac.strip() == "classical":
            if "Classical" not in scoped_opens:
                scoped_opens = list(scoped_opens) + ["Classical"]
            steps_ok += 1
            continue
        wrapped_tac = _wrap_tactic_with_opens(tac, plain_opens, scoped_opens)
        out = gym.step(st.state_id, wrapped_tac, goal_id=0)
        if out.status == "err" and wrapped_tac != tac:
            out = gym.step(st.state_id, tac, goal_id=0)
        if out.status == "solved":
            steps_ok += 1
            replayed = True
            break
        elif out.status == "ok" and isinstance(out.next_raw_state, ProofState):
            steps_ok += 1
            st = out.next_raw_state
        else:
            err_msg = f"step {steps_ok} failed on tactic: {tac[:80]!r}"
            break

    cert_info = None
    certified = False
    if replayed and certify_standalone:
        cert = gym.certify_proof(
            statement="",
            prefix_code=task.prefix_code,
            tactics=task.ground_truth_tactics,
            theorem_name=task.decl_name,
            imports=task.imports,
            timeout_s=120.0,
        )
        certified = cert.passed
        cert_info = {
            "passed": cert.passed,
            "reason": cert.reason,
            "axioms": list(cert.axioms),
            "source_sha256": cert.source_sha256[:16],
            "elapsed_s": cert.elapsed_s,
        }

    return {
        "task_id": task.task_id,
        "module": task.module,
        "dag_layer": task.dag_layer,
        "full_name": task.full_name,
        "imports": list(task.imports),
        "n_gt_steps": len(task.ground_truth_tactics),
        "n_infile_used": len(task.used_in_file_decls),
        "n_cross_used": len(task.used_cross_module_decls),
        "used_in_file_decls": list(task.used_in_file_decls),
        "used_cross_module_decls": list(task.used_cross_module_decls),
        "loaded": True,
        "n_init_goals": n_init_goals,
        "init_target": init_target[:140],
        "steps_ok": steps_ok,
        "replayed": replayed,
        "certified": certified,
        "cert": cert_info,
        "error": err_msg,
    }


def verify_twingold_live(
    slice_json_path: str | Path,
    *,
    project_path: str = DEFAULT_TWINGOLD_WSL_PROJECT,
    wsl_python: str = DEFAULT_V435_WSL_PYTHON,
    modules: Optional[Sequence[str]] = None,
    max_per_module: int = 3,
    max_tasks: int = 12,
    certify_standalone: bool = True,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Run live WSL2 Pantograph v4.35.0 multi-step replay + `#print axioms` across DAG layers.

    Switches Pantograph Server imports cleanly per module (strictly causal upstream imports only).
    """
    all_tasks = load_twingold_dag_slice(slice_json_path)
    if modules:
        mod_order = list(modules)
        mod_set = set(mod_order)
        filtered = [t for t in all_tasks if t.module in mod_set]
    else:
        # Default stratified sample across shallow, mid, and deep TwinGoldFqt DAG layers
        default_mods = [
            "TwinGoldFqt.Pole",              # Layer 0 (pure leaf)
            "TwinGoldFqt.Bounds",            # Layer 1 (imports Pole)
            "TwinGoldFqt.CRTCounting",       # Layer 12 (mid DAG)
            "TwinGoldFqt.PrimePairs",        # Layer 20 (Twin Primes assembly)
            "TwinGoldFqt.GoldbachAssembly",  # Layer 31 (Goldbach assembly)
            "TwinGoldFqt.StatementAudit",    # Layer 36 (top-level statement audit)
        ]
        mod_order = default_mods
        mod_set = set(default_mods)
        filtered = [t for t in all_tasks if t.module in mod_set]

    by_mod: Dict[str, List[TwinGoldTheoremTask]] = defaultdict(list)
    for t in filtered:
        by_mod[t.module].append(t)

    picked: List[TwinGoldTheoremTask] = []
    for mod in mod_order:
        cands = by_mod.get(mod, [])
        # Prefer multi-step proofs (2..6 steps) using in-file or cross-module lemmas
        cands.sort(
            key=lambda t: (
                0 if (2 <= len(t.ground_truth_tactics) <= 6 and (t.used_in_file_decls or t.used_cross_module_decls)) else 1,
                0 if len(t.ground_truth_tactics) <= 8 else 1,
                len(t.ground_truth_tactics),
                t.line,
            )
        )
        for t in cands[:max_per_module]:
            if len(picked) < max_tasks:
                picked.append(t)

    if not picked:
        raise ValueError("No TwinGoldFqt tasks matched selection")

    first_imports = picked[0].imports or ("Mathlib",)
    cfg = PantographConfig(
        wsl_python=wsl_python,
        imports=first_imports,
        project_path=project_path,
        timeout_s=timeout_s,
    )
    results: List[dict[str, Any]] = []
    active_imports = first_imports
    with LeanDojoPantographGym(cfg) as gym:
        pong = gym.ping()
        for t in picked:
            needed = t.imports or ("Mathlib",)
            if needed != active_imports:
                gym.reset_server(imports=needed, project_path=project_path, timeout_s=timeout_s)
                active_imports = needed
            res = replay_and_certify_twingold_task(gym, t, certify_standalone=certify_standalone)
            results.append(res)

    n_loaded = sum(1 for r in results if r["loaded"])
    n_replayed = sum(1 for r in results if r["replayed"])
    n_certified = sum(1 for r in results if r["certified"])
    layers_verified = sorted({r["dag_layer"] for r in results if r["certified"]})
    return {
        "schema": "lcgrt_v3.leandojo_gym.twingold_live_verify.v1",
        "ping": pong,
        "n_tested": len(results),
        "n_loaded": n_loaded,
        "n_replayed": n_replayed,
        "n_certified": n_certified,
        "dag_layers_certified": layers_verified,
        "results": results,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build or live-verify TwinGoldFqt causal DAG slice.")
    ap.add_argument("--build-from", default=None, help="Path to local TwinGoldFqt clone to extract JSON slice.")
    ap.add_argument("--slice-json", default=str(Path(__file__).resolve().parent / "twingold_fqt_slice.json"))
    ap.add_argument("--project-path", default=DEFAULT_TWINGOLD_WSL_PROJECT)
    ap.add_argument("--wsl-python", default=DEFAULT_V435_WSL_PYTHON)
    ap.add_argument("--modules", nargs="*", default=None)
    ap.add_argument("--max-per-module", type=int, default=2)
    ap.add_argument("--max-tasks", type=int, default=12)
    ap.add_argument("--no-certify", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    if args.build_from:
        payload = build_twingold_dag_slice(args.build_from)
        out_p = Path(args.slice_json)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        summary = {k: v for k, v in payload.items() if k not in ("modules", "module_sources", "tasks")}
        print(json.dumps(summary, indent=2))
        print(f"Wrote {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")

    if args.live:
        report = verify_twingold_live(
            args.slice_json,
            project_path=args.project_path,
            wsl_python=args.wsl_python,
            modules=args.modules,
            max_per_module=args.max_per_module,
            max_tasks=args.max_tasks,
            certify_standalone=not args.no_certify,
        )
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
        for r in report["results"]:
            print(
                f"  [L{r['dag_layer']:02d} {r['module'].split('.')[-1]}.{r['full_name'].split('.')[-1]}] "
                f"steps={r['steps_ok']}/{r['n_gt_steps']} infile={r['n_infile_used']} cross={r['n_cross_used']} "
                f"replayed={r['replayed']} certified={r['certified']} "
                f"axioms={(r.get('cert') or {}).get('axioms')} err={r['error']}"
            )
