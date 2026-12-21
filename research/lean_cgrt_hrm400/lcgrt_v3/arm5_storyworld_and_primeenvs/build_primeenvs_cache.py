"""Build & Prime-verify Arm 5 PrimeEnvs datasets from official `reasoning-core-env` (reasoning_core 1.0.7).

Run with any Python environment that has `reasoning_core` (Prime `reasoning-core-env`) installed.
Applies a lightweight Windows `SIGALRM` compatibility shim when needed.

Produces deterministic JSON cache (`primeenvs_v1.json`) containing 3 variable-topology PrimeEnvs:
  1. `prime_graph_pathfinding`: Weighted directed shortest-path routing (`N=6..8` train -> `N=12, 16` OOD).
  2. `prime_rule_switching`:    Mode-switched register permutation DAGs (`steps=6..8` train -> `14, 20` OOD).
  3. `prime_belief_tracking`:   Multi-agent Theory-of-Mind w/ epistemic traps (`modal=1` train -> `modal=2` OOD).

Every single generated ground-truth instance is verified directly via `reasoning_core.score_answer`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import signal
import time
from pathlib import Path
from typing import Any, Dict, List

if not hasattr(signal, "SIGALRM"):
    signal.SIGALRM = 14  # type: ignore[attr-defined]
    signal.alarm = lambda *a, **k: 0  # type: ignore[attr-defined]
    _orig_signal = signal.signal

    def _win_safe_signal(sig: Any, handler: Any) -> Any:
        if sig == 14:
            return None
        return _orig_signal(sig, handler)

    signal.signal = _win_safe_signal  # type: ignore[assignment]

import reasoning_core as rc


def _parse_graph_path(ans: str) -> List[int]:
    toks = str(ans).strip().split()
    return [int(x) for x in toks if x.lstrip("-").isdigit()]


def _gen_graph_pathfinding(
    n_target: int,
    *,
    num_nodes_choices: List[int],
    min_opt_len: int,
    seed_base: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    t = rc.get_task("graph_pathfinding")
    t.config.weighted_prob = 1.0
    t.config.no_solution_prob = 0.0
    t.config.return_to_start_prob = 0.0
    seed = seed_base
    while len(rows) < n_target:
        nn = num_nodes_choices[seed % len(num_nodes_choices)]
        t.config.num_nodes = nn
        t.config.seed = seed
        seed += 1
        try:
            ex = t.generate_example()
        except Exception:
            continue
        m = ex.metadata
        path = _parse_graph_path(ex.answer)
        if len(path) < min_opt_len:
            continue
        if len(m["edges"]) > 56:
            continue
        if rc.score_answer(ex.answer, ex) not in (True, 1.0):
            continue
        dk = str(m.get("_deduplication_key") or f"{nn}:{m['edges']}:{m['start_node']}:{m['end_node']}")
        if dk in seen_keys:
            continue
        seen_keys.add(dk)
        rows.append(
            {
                "id": f"gp_{nn}_{seed - 1}",
                "num_nodes": int(len(m["nodes"])),
                "edges": [[int(u), int(v), int(w)] for (u, v, w) in m["edges"]],
                "start_node": int(m["start_node"]),
                "end_node": int(m["end_node"]),
                "optimal_path": path,
                "optimal_cost": int(m["optimal_cost"]),
                "optimal_length": int(len(path)),
                "next_hop": int(path[1]),
                "answer_str": str(ex.answer),
            }
        )
    return rows


def _gen_rule_switching(
    n_target: int,
    *,
    n_steps_choices: List[int],
    min_dep: int,
    seed_base: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    t = rc.get_task("rule_switching")
    t.config.n_registers = 6
    t.config.n_modes = 3
    t.config.min_dependency_depth = min_dep
    seed = seed_base
    while len(rows) < n_target:
        ns = n_steps_choices[seed % len(n_steps_choices)]
        t.config.n_steps = ns
        t.config.seed = seed
        seed += 1
        try:
            ex = t.generate_example()
        except Exception:
            continue
        m = ex.metadata
        if rc.score_answer(ex.answer, ex) not in (True, 1.0):
            continue
        dk = str(m.get("_deduplication_key") or f"rs:{seed}")
        if dk in seen_keys:
            continue
        seen_keys.add(dk)
        ops = [
            {
                "mode": int(op["mode"]),
                "opcode": str(op["opcode"]),
                "regs": [str(r) for r in op["regs"]],
                "primitive": str(op["primitive"]),
                "perm": [int(x) for x in op["perm"]],
            }
            for op in m["operations"]
        ]
        rows.append(
            {
                "id": f"rs_{ns}_{seed - 1}",
                "registers": [str(r) for r in m["registers"]],
                "initial": {str(k): str(v) for k, v in m["initial"].items()},
                "mappings": [{str(k): str(v) for k, v in mp.items()} for mp in m["mappings"]],
                "operations": ops,
                "target": str(m["target"]),
                "dependency_depth": int(m["dependency_depth"]),
                "answer": str(ex.answer),
            }
        )
    return rows


def _bt_worker_chunk(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    import signal as _sig
    if not hasattr(_sig, "SIGALRM"):
        _sig.SIGALRM = 14  # type: ignore[attr-defined]
        _sig.alarm = lambda *a, **k: 0  # type: ignore[attr-defined]
        _osig = _sig.signal
        _sig.signal = lambda s, h: None if s == 14 else _osig(s, h)  # type: ignore[assignment]
    import reasoning_core as _rc

    t = _rc.get_task("belief_tracking")
    t.config.agent_load = 4
    t.config.object_load = 1
    t.config.candidate_count = 4
    t.config.modal_depth = cfg["modal_depth"]
    t.config.critical_event_count = cfg["critical_events"]
    t.config.epistemic_traps = cfg["epistemic_traps"]
    t.config.distractor_events = cfg["distractor_events"]
    t.config.target_conflicts = cfg["target_conflicts"]
    if hasattr(t.config, "max_tries"):
        t.config.max_tries = 30
    if hasattr(t.config, "hard_fraction"):
        t.config.hard_fraction = 0.5

    rows: List[Dict[str, Any]] = []
    seen: set[str] = set()
    seed = cfg["seed_base"]
    n_target = cfg["n_target"]
    while len(rows) < n_target:
        t.config.seed = seed
        seed += 1
        try:
            ex = t.generate_example()
        except Exception:
            continue
        m = ex.metadata
        if len(m["trace"]) > 30 or len(m["containers"]) > 6 or len(m["agents"]) > 6:
            continue
        if str(ex.answer) not in m["containers"]:
            continue
        if _rc.score_answer(ex.answer, ex) not in (True, 1.0):
            continue
        dk = str(m.get("_deduplication_key") or f"bt:{seed}")
        if dk in seen:
            continue
        seen.add(dk)
        rows.append(
            {
                "id": f"bt_m{cfg['modal_depth']}_{seed - 1}",
                "agents": list(m["agents"]),
                "objects": list(m["objects"]),
                "containers": list(m["containers"]),
                "init_loc": dict(m["init"]["loc"]),
                "chain": list(m["chain"]),
                "object": str(m["object"]),
                "query_kind": str(m["query_kind"]),
                "trace": m["trace"],
                "n_traps": int(len(m.get("trap_event_indices") or [])),
                "answer_eq_reality": bool(m.get("answer_eq_reality", False)),
                "answer": str(ex.answer),
            }
        )
    return rows


def _gen_belief_tracking(
    n_target: int,
    *,
    modal_depth: int,
    critical_events: int,
    epistemic_traps: int,
    distractor_events: int,
    target_conflicts: int,
    seed_base: int,
    workers: int = 6,
) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    n_w = max(1, min(workers, n_target))
    per = (n_target + n_w - 1) // n_w
    chunks = [
        {
            "n_target": min(per, max(0, n_target - i * per)),
            "modal_depth": modal_depth,
            "critical_events": critical_events,
            "epistemic_traps": epistemic_traps,
            "distractor_events": distractor_events,
            "target_conflicts": target_conflicts,
            "seed_base": seed_base + i * 5000,
        }
        for i in range(n_w)
    ]
    chunks = [c for c in chunks if c["n_target"] > 0]
    rows: List[Dict[str, Any]] = []
    if len(chunks) == 1:
        rows = _bt_worker_chunk(chunks[0])
    else:
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            for part in pool.map(_bt_worker_chunk, chunks):
                rows.extend(part)
    print(f"    [bt m={modal_depth}] {len(rows)}/{n_target} in {time.perf_counter()-t0:.1f}s ({len(chunks)}w)", flush=True)
    return rows[:n_target]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build verified PrimeEnvs cache from reasoning_core 1.0.7")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(
            os.environ.get(
                "LCGRT_ARM5_CACHE_DIR",
                str(Path.home() / ".gemini" / "antigravity" / "scratch" / "lcgrt_arm5_cache"),
            )
        )
        / "primeenvs_v1.json",
    )
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    n_tr = 120 if args.fast else 1800
    n_ev = 40 if args.fast else 240
    n_bt_tr = 100 if args.fast else 540
    n_bt_ev = 40 if args.fast else 150

    print("[primeenvs] Generating prime_graph_pathfinding...", flush=True)
    gp = {
        "train": _gen_graph_pathfinding(n_tr, num_nodes_choices=[6, 8], min_opt_len=3, seed_base=10000),
        "id_val": _gen_graph_pathfinding(n_ev, num_nodes_choices=[6, 8], min_opt_len=3, seed_base=200000),
        "ood_n12": _gen_graph_pathfinding(n_ev, num_nodes_choices=[12], min_opt_len=4, seed_base=300000),
        "ood_n16": _gen_graph_pathfinding(n_ev, num_nodes_choices=[16], min_opt_len=4, seed_base=400000),
    }
    print(f"  -> gp done in {time.perf_counter()-t0:.1f}s ({ {k: len(v) for k,v in gp.items()} })", flush=True)

    t1 = time.perf_counter()
    print("[primeenvs] Generating prime_rule_switching...", flush=True)
    rs = {
        "train": _gen_rule_switching(n_tr, n_steps_choices=[6, 8], min_dep=4, seed_base=10000),
        "id_val": _gen_rule_switching(n_ev, n_steps_choices=[8], min_dep=4, seed_base=200000),
        "ood_s14": _gen_rule_switching(n_ev, n_steps_choices=[14], min_dep=8, seed_base=300000),
        "ood_s20": _gen_rule_switching(n_ev, n_steps_choices=[20], min_dep=12, seed_base=400000),
    }
    print(f"  -> rs done in {time.perf_counter()-t1:.1f}s ({ {k: len(v) for k,v in rs.items()} })", flush=True)

    t2 = time.perf_counter()
    print("[primeenvs] Generating prime_belief_tracking...", flush=True)
    bt = {
        "train": _gen_belief_tracking(
            n_bt_tr, modal_depth=1, critical_events=2, epistemic_traps=1,
            distractor_events=2, target_conflicts=0, seed_base=10000,
        ),
        "id_val": _gen_belief_tracking(
            n_bt_ev, modal_depth=1, critical_events=2, epistemic_traps=1,
            distractor_events=2, target_conflicts=0, seed_base=200000,
        ),
        "ood_tom2": _gen_belief_tracking(
            n_bt_ev, modal_depth=2, critical_events=3, epistemic_traps=2,
            distractor_events=4, target_conflicts=1, seed_base=300000,
        ),
    }
    print(f"  -> bt done in {time.perf_counter()-t2:.1f}s ({ {k: len(v) for k,v in bt.items()} })", flush=True)

    payload = {
        "source": "PrimeIntellect reasoning-core-env (reasoning_core 1.0.7)",
        "verified_with": "reasoning_core.score_answer",
        "arenas": {
            "prime_graph_pathfinding": gp,
            "prime_rule_switching": rs,
            "prime_belief_tracking": bt,
        },
    }
    args.out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[primeenvs] Saved {args.out.name} ({args.out.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
