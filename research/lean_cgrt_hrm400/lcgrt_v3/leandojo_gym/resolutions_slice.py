"""Causal leaf-slice extractor & multi-step Pantograph harness for the
Bhatt & Kollar "Resolutions" Lean 4.33.1 corpus (or any Lean 4 Lake project).

Key properties:
  - Pure DAG leaf selection: identifies modules importing ONLY Mathlib/Std/Init
    (zero local project dependencies -> compiles in seconds using prebuilt
    Mathlib `.olean` cache).
  - Strict causal in-file context: for every `theorem`/`lemma ... := by` proof
    at line L, constructs:
      1. `prefix_code`: the exact file source up through `:= by` (all preceding
         imports, namespaces, variables, defs, and lemmas strictly `< L`; ZERO
         visibility of the target proof body or any later declaration).
      2. `sorry_snippet`: `prefix_code + "\\n  sorry\\n"` for Pantograph `load_sorry`,
         initializing the exact Lean 4.33.1 `GoalState` in context.
      3. `in_file_preceding_decls`: list of all earlier local decl names (`< L`),
         plus `used_in_file_decls`: subset referenced inside the ground-truth proof
         (directly enabling causal in-file retrieval benchmarking like Arm 3B!).
      4. `ground_truth_tactics`: structured tactic sequence extracted from the
         original `:= by` proof block (suitable for replay verification and SFT).
  - Whole-file deterministic train/val splitting (zero module overlap) + `SealGuard`.
"""
from __future__ import annotations

import hashlib
import json
import re
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple

from .bridge import LeanDojoPantographGym, ProofState, SealGuard


_IMP_RE = re.compile(r"^\s*import\s+([A-Za-z0-9_.]+)", re.MULTILINE)
_NS_RE = re.compile(r"^\s*namespace\s+([A-Za-z0-9_.]+)")
_END_RE = re.compile(r"^\s*end(?:\s+([A-Za-z0-9_.]+))?\s*$")
_DECL_START_RE = re.compile(
    r"^(?:@\[[^\]]+\]\s*)*(?:(?:private|protected|noncomputable|local)\s+)*"
    r"(theorem|lemma|def|abbrev|structure|class|inductive|instance)\s+([A-Za-z0-9_'\.]+)"
)
_TOP_LEVEL_BOUNDARY_RE = re.compile(
    r"^(?:@\[|(?:private|protected|noncomputable|local|scoped)\s+|"
    r"(?:theorem|lemma|def|abbrev|structure|class|inductive|instance|section|end|namespace|variable|open|universe|set_option|attribute|/-|/--))"
)
_STD_PREFIXES = ("Mathlib", "Init", "Std", "Lean", "Batteries", "Aesop", "Qq")


@dataclass(frozen=True)
class LeafModuleInfo:
    module: str
    rel_path: str
    n_lines: int
    n_tactic_theorems: int
    imports: Tuple[str, ...]
    local_imports: Tuple[str, ...]


@dataclass(frozen=True)
class ResolutionTheoremTask:
    task_id: str
    module: str
    rel_path: str
    namespace: str
    decl_name: str
    full_name: str
    kind: str  # "theorem" | "lemma"
    line: int
    imports: Tuple[str, ...]
    in_file_preceding_decls: Tuple[str, ...]
    used_in_file_decls: Tuple[str, ...]
    ground_truth_tactics: Tuple[str, ...]
    prefix_code: str
    sorry_snippet: str
    split: str = "dev_val"


def _iter_lean_sources(source_path: Path) -> Iterable[Tuple[str, str]]:
    """Yield `(rel_path_from_project_root, text)` from either a `.tar.gz` or extracted directory."""
    if source_path.is_file() and source_path.name.endswith(".tar.gz"):
        with tarfile.open(source_path, "r:gz") as tf:
            for m in tf.getmembers():
                if not (m.isfile() and m.name.endswith(".lean")):
                    continue
                parts = m.name.split("/")
                rel = "/".join(parts[1:]) if len(parts) > 1 and parts[0] == "Resolution" else m.name
                raw = tf.extractfile(m)
                if raw is not None:
                    yield rel, raw.read().decode("utf-8", errors="replace")
    elif source_path.is_dir():
        for p in sorted(source_path.rglob("*.lean")):
            if ".lake" in p.parts:
                continue
            rel = p.relative_to(source_path).as_posix()
            yield rel, p.read_text(encoding="utf-8", errors="replace")
    else:
        raise FileNotFoundError(f"Not a .tar.gz archive or directory: {source_path}")


def _split_top_level_tactics(proof_lines: List[str]) -> List[str]:
    """Group indented Lean `:= by` proof lines into executable tactic blocks.

    Keeps bullet blocks (`· ...`), `induction ... with | ...`, and multiline continuations
    attached to their parent tactic so each entry is a self-contained Pantograph step
    (or falls back cleanly to a single block when structured combinators span lines).
    """
    cleaned = []
    for ln in proof_lines:
        stripped = ln.rstrip()
        if not stripped or stripped.lstrip().startswith("--"):
            continue
        cleaned.append(stripped)
    if not cleaned:
        return []

    base_indent = min(len(ln) - len(ln.lstrip(" ")) for ln in cleaned)
    blocks: List[str] = []
    cur: List[str] = []
    for ln in cleaned:
        indent = len(ln) - len(ln.lstrip(" "))
        txt = ln[base_indent:] if indent >= base_indent else ln.lstrip(" ")
        is_bullet = txt.startswith("·") or txt.startswith("|") or txt.startswith("<;>")
        if indent == base_indent and not is_bullet and cur:
            blocks.append("\n".join(cur))
            cur = [txt]
        else:
            cur.append(txt)
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def extract_tactic_theorems_from_source(
    rel_path: str,
    source_text: str,
    *,
    split: str = "dev_val",
    max_tactic_blocks: int = 24,
) -> List[ResolutionTheoremTask]:
    """Parse all top-level `:= by` theorems/lemmas in a `.lean` file with strict causal prefixes."""
    lines = source_text.splitlines()
    mod = rel_path[:-5].replace("/", ".") if rel_path.endswith(".lean") else rel_path
    imports = tuple(_IMP_RE.findall(source_text))

    ns_stack: List[str] = []
    preceding_decls: List[str] = []
    tasks: List[ResolutionTheoremTask] = []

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

        # Only parse top-level declarations (0 leading spaces)
        if ln.startswith(" ") or ln.startswith("\t"):
            i += 1
            continue

        m_decl = _DECL_START_RE.match(ln)
        if not m_decl:
            i += 1
            continue

        kind, decl_name = m_decl.group(1), m_decl.group(2)
        decl_start_line = i

        # Find end of declaration header (`:= by` or `:=`)
        header_end = i
        found_by = False
        while header_end < min(n, i + 15):
            cur_ln = lines[header_end]
            if re.search(r":=\s*by\s*$", cur_ln):
                found_by = True
                break
            if ":=" in cur_ln and header_end > i:
                break
            if ":=" in cur_ln and header_end == i:
                break
            header_end += 1

        # Find end of declaration body
        body_end = header_end + 1
        while body_end < n:
            b_ln = lines[body_end]
            if b_ln and not b_ln.startswith(" ") and not b_ln.startswith("\t") and _TOP_LEVEL_BOUNDARY_RE.match(b_ln):
                break
            body_end += 1

        if kind in ("theorem", "lemma") and found_by:
            proof_lines = lines[header_end + 1 : body_end]
            tactic_blocks = _split_top_level_tactics(proof_lines)
            if 1 <= len(tactic_blocks) <= max_tactic_blocks:
                # Reject any block containing sorry/admit/axiom or multi-goal bullet scripts that can't replay cleanly line-by-line
                joined_proof = "\n".join(proof_lines)
                has_shortcut = bool(re.search(r"\b(sorry|admit|axiom)\b", joined_proof))
                if not has_shortcut:
                    ns_str = ".".join(ns_stack)
                    full_name = f"{ns_str}.{decl_name}" if ns_str and not decl_name.startswith("_root_.") else decl_name
                    # Strict causal prefix: every line strictly before proof body (ends with `:= by`)
                    prefix_lines = lines[: header_end + 1]
                    prefix_code = "\n".join(prefix_lines) + "\n"
                    sorry_snippet = prefix_code + "  sorry\n"
                    # Ground-truth in-file preceding decls referenced in proof body
                    used_local = tuple(
                        d for d in preceding_decls
                        if re.search(rf"(?<![A-Za-z0-9_']){re.escape(d.split('.')[-1])}(?![A-Za-z0-9_'])", joined_proof)
                    )
                    tid = hashlib.sha256(f"{mod}:{decl_start_line}:{full_name}".encode("utf-8")).hexdigest()[:16]
                    tasks.append(
                        ResolutionTheoremTask(
                            task_id=tid,
                            module=mod,
                            rel_path=rel_path,
                            namespace=ns_str,
                            decl_name=decl_name,
                            full_name=full_name,
                            kind=kind,
                            line=decl_start_line + 1,
                            imports=imports,
                            in_file_preceding_decls=tuple(preceding_decls),
                            used_in_file_decls=used_local,
                            ground_truth_tactics=tuple(tactic_blocks),
                            prefix_code=prefix_code,
                            sorry_snippet=sorry_snippet,
                            split=split,
                        )
                    )

        preceding_decls.append(decl_name)
        i = body_end

    return tasks


def scan_pure_mathlib_leaf_modules(
    source_path: Path,
    *,
    min_tactic_theorems: int = 5,
    seal_guard: Optional[SealGuard] = None,
) -> List[LeafModuleInfo]:
    """Discover pure Mathlib-only leaf modules (0 local project imports) in a Lean 4 archive/dir."""
    guard = seal_guard or SealGuard()
    leaves: List[LeafModuleInfo] = []
    for rel, txt in _iter_lean_sources(source_path):
        guard.assert_allowed_path(rel)
        imps = tuple(_IMP_RE.findall(txt))
        loc = tuple(i for i in imps if not i.startswith(_STD_PREFIXES))
        if loc:
            continue
        thms = extract_tactic_theorems_from_source(rel, txt)
        if len(thms) >= min_tactic_theorems:
            mod = rel[:-5].replace("/", ".")
            leaves.append(
                LeafModuleInfo(
                    module=mod,
                    rel_path=rel,
                    n_lines=len(txt.splitlines()),
                    n_tactic_theorems=len(thms),
                    imports=imps,
                    local_imports=loc,
                )
            )
    leaves.sort(key=lambda x: (-x.n_tactic_theorems, x.n_lines, x.module))
    return leaves


def build_resolutions_leaf_slice(
    source_path: Path,
    *,
    selected_modules: Optional[Sequence[str]] = None,
    max_modules: int = 12,
    val_fraction: float = 0.25,
    seal_guard: Optional[SealGuard] = None,
) -> dict[str, Any]:
    """Build a deterministic whole-file-split multi-step dev benchmark slice from pure leaf modules."""
    guard = seal_guard or SealGuard()
    all_leaves = scan_pure_mathlib_leaf_modules(source_path, min_tactic_theorems=5, seal_guard=guard)
    if selected_modules:
        wanted = set(selected_modules)
        chosen = [m for m in all_leaves if m.module in wanted]
    else:
        chosen = all_leaves[:max_modules]
    chosen_paths = {m.rel_path for m in chosen}

    # Deterministic whole-module split (no theorem/file overlap between dev_train and dev_val)
    sorted_chosen = sorted(chosen, key=lambda m: hashlib.sha256(m.module.encode("utf-8")).hexdigest())
    n_val = max(1, int(round(len(sorted_chosen) * val_fraction))) if len(sorted_chosen) >= 2 else 0
    val_mods = {m.module for m in sorted_chosen[:n_val]}

    module_sources: dict[str, str] = {}
    tasks: List[ResolutionTheoremTask] = []
    compact_tasks: List[dict[str, Any]] = []
    for rel, txt in _iter_lean_sources(source_path):
        if rel not in chosen_paths:
            continue
        module_sources[rel] = txt
        mod = rel[:-5].replace("/", ".")
        split = "dev_val" if mod in val_mods else "dev_train"
        mod_tasks = extract_tactic_theorems_from_source(rel, txt, split=split)
        for t in mod_tasks:
            tasks.append(t)
            prefix_end_line = len(t.prefix_code.splitlines())
            td = asdict(t)
            td.pop("prefix_code", None)
            td.pop("sorry_snippet", None)
            td["prefix_end_line"] = prefix_end_line
            compact_tasks.append(td)

    n_with_infile = sum(1 for t in tasks if len(t.used_in_file_decls) > 0)
    n_multistep = sum(1 for t in tasks if len(t.ground_truth_tactics) >= 2)
    return {
        "schema": "lcgrt_v3.leandojo_gym.resolutions_leaf_slice.v2",
        "toolchain": "leanprover/lean4:v4.33.1",
        "mathlib_rev": "0df444a360eaa60ab8c11dca51a86af692955474",
        "n_total_leaf_modules_found": len(all_leaves),
        "n_selected_modules": len(chosen),
        "selected_modules": [asdict(m) for m in chosen],
        "n_tasks": len(tasks),
        "n_dev_train": sum(1 for t in tasks if t.split == "dev_train"),
        "n_dev_val": sum(1 for t in tasks if t.split == "dev_val"),
        "n_tasks_using_infile_preceding_lemma": n_with_infile,
        "infile_usage_rate": round(n_with_infile / max(1, len(tasks)), 4),
        "n_multistep_tasks": n_multistep,
        "multistep_rate": round(n_multistep / max(1, len(tasks)), 4),
        "module_sources": module_sources,
        "tasks": compact_tasks,
    }


def load_resolutions_leaf_slice(
    slice_json_path: str | Path,
    *,
    split: Optional[str] = None,
    seal_guard: Optional[SealGuard] = None,
) -> List[ResolutionTheoremTask]:
    """Hydrate compact `resolutions_leaf_slice.json` back into full `ResolutionTheoremTask`s."""
    path = Path(slice_json_path)
    guard = seal_guard or SealGuard()
    guard.assert_allowed_path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    mod_lines = {rel: txt.splitlines() for rel, txt in (data.get("module_sources") or {}).items()}
    out: List[ResolutionTheoremTask] = []
    for rec in data.get("tasks", []):
        if split is not None and rec.get("split") != split:
            continue
        guard.assert_allowed_task(full_name=rec.get("full_name", ""), file_path=rec.get("rel_path", ""), split=rec.get("split", ""))
        if "prefix_code" in rec:
            prefix_code = rec["prefix_code"]
            sorry_snippet = rec["sorry_snippet"]
        else:
            lines = mod_lines[rec["rel_path"]]
            end_ln = int(rec["prefix_end_line"])
            prefix_code = "\n".join(lines[:end_ln]) + "\n"
            sorry_snippet = prefix_code + "  sorry\n"
        out.append(
            ResolutionTheoremTask(
                task_id=rec["task_id"],
                module=rec["module"],
                rel_path=rec["rel_path"],
                namespace=rec["namespace"],
                decl_name=rec["decl_name"],
                full_name=rec["full_name"],
                kind=rec["kind"],
                line=int(rec["line"]),
                imports=tuple(rec["imports"]),
                in_file_preceding_decls=tuple(rec["in_file_preceding_decls"]),
                used_in_file_decls=tuple(rec["used_in_file_decls"]),
                ground_truth_tactics=tuple(rec["ground_truth_tactics"]),
                prefix_code=prefix_code,
                sorry_snippet=sorry_snippet,
                split=rec.get("split", "dev_val"),
            )
        )
    return out


def _extract_open_namespaces(prefix_code: str, namespace: str) -> Tuple[List[str], List[str]]:
    """Extract active plain namespaces (`open X Y`) and `open scoped Z` directives from `prefix_code`."""
    plain: List[str] = []
    scoped: List[str] = []
    if namespace:
        plain.append(namespace)
    for ln in prefix_code.splitlines():
        s = ln.strip()
        if s.startswith("open scoped "):
            rest = s[len("open scoped ") :].split(" in")[0]
            for tok in rest.split():
                if tok not in scoped:
                    scoped.append(tok)
        elif s.startswith("open "):
            rest = s[len("open ") :].split(" in")[0]
            if "(" in rest or "hiding" in rest or "renaming" in rest:
                continue
            for tok in rest.split():
                if tok not in plain and tok not in ("Classical",):
                    plain.append(tok)
    return plain, scoped


def _wrap_tactic_with_opens(tactic: str, plain: Sequence[str], scoped: Sequence[str]) -> str:
    """Wrap a tactic with `open ... in` so short in-file lemma names resolve in Pantograph."""
    out = tactic
    if scoped:
        out = f"open scoped {' '.join(scoped)} in\n{out}"
    if plain:
        out = f"open {' '.join(plain)} in\n{out}"
    return out


def replay_and_certify_task(
    gym: LeanDojoPantographGym,
    task: ResolutionTheoremTask | dict[str, Any],
    *,
    certify_standalone: bool = True,
) -> dict[str, Any]:
    """Initialize a Resolution leaf theorem via Pantograph `load_sorry`, replay its
    multi-step ground-truth tactics interactively, and optionally run standalone `#print axioms`."""
    t = task if isinstance(task, ResolutionTheoremTask) else ResolutionTheoremTask(
        task_id=task["task_id"],
        module=task["module"],
        rel_path=task["rel_path"],
        namespace=task["namespace"],
        decl_name=task["decl_name"],
        full_name=task["full_name"],
        kind=task["kind"],
        line=int(task["line"]),
        imports=tuple(task["imports"]),
        in_file_preceding_decls=tuple(task["in_file_preceding_decls"]),
        used_in_file_decls=tuple(task["used_in_file_decls"]),
        ground_truth_tactics=tuple(task["ground_truth_tactics"]),
        prefix_code=task["prefix_code"],
        sorry_snippet=task["sorry_snippet"],
        split=task.get("split", "dev_val"),
    )

    gym.drop_states()
    try:
        units = gym.load_sorry(t.sorry_snippet, file_path=t.rel_path)
    except Exception as e:
        return {
            "task_id": t.task_id,
            "module": t.module,
            "full_name": t.full_name,
            "n_gt_steps": len(t.ground_truth_tactics),
            "n_infile_used": len(t.used_in_file_decls),
            "used_in_file_decls": list(t.used_in_file_decls),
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
            "task_id": t.task_id,
            "module": t.module,
            "full_name": t.full_name,
            "n_gt_steps": len(t.ground_truth_tactics),
            "n_infile_used": len(t.used_in_file_decls),
            "used_in_file_decls": list(t.used_in_file_decls),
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
    plain_opens, scoped_opens = _extract_open_namespaces(t.prefix_code, t.namespace)

    # Replay step-by-step interactively through Pantograph (with active file namespace/opens)
    for tac in t.ground_truth_tactics:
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
            prefix_code=t.prefix_code,
            tactics=t.ground_truth_tactics,
            theorem_name=t.decl_name,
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
        "task_id": t.task_id,
        "module": t.module,
        "full_name": t.full_name,
        "n_gt_steps": len(t.ground_truth_tactics),
        "n_infile_used": len(t.used_in_file_decls),
        "used_in_file_decls": list(t.used_in_file_decls),
        "loaded": True,
        "n_init_goals": n_init_goals,
        "init_target": init_target[:140],
        "steps_ok": steps_ok,
        "replayed": replayed,
        "certified": certified,
        "cert": cert_info,
        "error": err_msg,
    }


def verify_slice_live(
    slice_json_path: str | Path,
    *,
    project_path: str = "~/lcgrt-leandojo-gym/Resolution",
    modules: Optional[Sequence[str]] = None,
    max_tasks: int = 10,
    certify_standalone: bool = True,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Run live WSL2 Pantograph multi-step replay + `#print axioms` certification on leaf tasks."""
    from .bridge import PantographConfig

    all_tasks = load_resolutions_leaf_slice(slice_json_path)
    if modules:
        mod_set = set(modules)
        picked = [t for t in all_tasks if t.module in mod_set]
    else:
        picked = list(all_tasks)
    # Prefer clean multi-step tasks (2..5 steps) that exercise in-file preceding lemmas
    picked.sort(key=lambda t: (0 if (2 <= len(t.ground_truth_tactics) <= 5 and len(t.used_in_file_decls) >= 1) else 1, len(t.ground_truth_tactics), t.line))
    picked = picked[:max_tasks]

    cfg = PantographConfig(
        imports=("Mathlib",),
        project_path=project_path,
        core_options=("autoImplicit=false", "maxSynthPendingDepth=3"),
        timeout_s=timeout_s,
    )
    results = []
    with LeanDojoPantographGym(cfg) as gym:
        pong = gym.ping()
        for t in picked:
            res = replay_and_certify_task(gym, t, certify_standalone=certify_standalone)
            results.append(res)

    n_loaded = sum(1 for r in results if r["loaded"])
    n_replayed = sum(1 for r in results if r["replayed"])
    n_certified = sum(1 for r in results if r["certified"])
    return {
        "schema": "lcgrt_v3.leandojo_gym.resolutions_live_verify.v1",
        "ping": pong,
        "n_tested": len(results),
        "n_loaded": n_loaded,
        "n_replayed": n_replayed,
        "n_certified": n_certified,
        "results": results,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build or live-verify Bhatt-Kollar Resolutions pure-leaf slice.")
    ap.add_argument("--slice-json", default=str(Path(__file__).resolve().parent / "resolutions_leaf_slice.json"))
    ap.add_argument("--project-path", default="~/lcgrt-leandojo-gym/Resolution")
    ap.add_argument("--modules", nargs="*", default=None)
    ap.add_argument("--max-tasks", type=int, default=8)
    ap.add_argument("--no-certify", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    report = verify_slice_live(
        args.slice_json,
        project_path=args.project_path,
        modules=args.modules,
        max_tasks=args.max_tasks,
        certify_standalone=not args.no_certify,
    )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    for r in report["results"]:
        print(
            f"  [{r['module'].split('.')[-1]}.{r['full_name'].split('.')[-1]}] "
            f"steps={r['steps_ok']}/{r['n_gt_steps']} infile={r['n_infile_used']} "
            f"replayed={r['replayed']} certified={r['certified']} "
            f"axioms={(r.get('cert') or {}).get('axioms')} err={r['error']}"
        )
