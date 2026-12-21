"""Arm 4C Brutal 9x9 Sudoku Monster Stress Suite (Norvig top95 + World-Record 5 + Mined Deep-BT).

Loads the verified public-domain published puzzle bank (`published_hard_puzzles.json`, 109 unique
0%-prop-solvable puzzles from Peter Norvig's `top95.txt`, `hardest.txt`, and 5 world-record
published monsters: Arto Inkala 2012, AI Escargot, Platinum Blonde, Golden Nugget, Easter Monster)
plus 30 freshly mined deep-backtracking minimal puzzles (0 overlap with Arm 4 / Arm 4B).

Strictly disjoint 4-tier stress suite (`139` puzzles total, ALL `0.0%` Lean-prop-solvable, `nsol == 1`):
  1. `tier1_mined_deep` (`N=30`):         Mined minimal deep-BT puzzles (`mean_bt ~ 16.8`, `max = 74`).
  2. `tier2_top95_hard` (`N=56`):         Norvig `top95` puzzles with `bt < 60` (`17-26` clues).
  3. `tier3_top95_extreme` (`N=39`):      Norvig `top95` monsters with `bt >= 60` (`17-24` clues, `max = 234`).
  4. `tier4_world5_and_hardest` (`N=14`): World-Record 5 (`bt = 71..422`, med `236`) + Norvig `hardest` (`9`).
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.sudoku_engine import (
    SudokuPuzzle,
    _generate_random_complete_grid,
    lean_propagate,
)


def solve_with_stats_capped(
    grid_in: Sequence[int],
    *,
    limit_solutions: int = 2,
    max_nodes: int = 4000,
) -> Tuple[int, Optional[List[int]], int, int, bool]:
    """Exact bitmask MRV solver with node cap for fast mining & monster verification."""
    stats = {"nodes": 0, "backtracks": 0, "sols": 0, "first": None, "capped": False}

    def _rec(cur: List[int]) -> None:
        if stats["sols"] >= limit_solutions or stats["capped"]:
            return
        g, dom, unsat, _ = lean_propagate(cur)
        if unsat:
            stats["backtracks"] += 1
            return
        best_c = -1
        best_cnt = 10
        for i in range(81):
            if g[i] == 0:
                cnt = dom[i].bit_count()
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_c = i
                    if cnt == 2:
                        break
        if best_c == -1:
            stats["sols"] += 1
            if stats["first"] is None:
                stats["first"] = g
            return
        if stats["nodes"] >= max_nodes:
            stats["capped"] = True
            return
        stats["nodes"] += 1
        m = dom[best_c]
        for d_idx in range(9):
            if m & (1 << d_idx):
                nxt = list(g)
                nxt[best_c] = d_idx + 1
                _rec(nxt)
                if stats["sols"] >= limit_solutions or stats["capped"]:
                    return

    _rec([int(x) for x in grid_in])
    return stats["sols"], stats["first"], stats["nodes"], stats["backtracks"], stats["capped"]


def load_published_tiers() -> Dict[str, List[SudokuPuzzle]]:
    pub_path = Path(__file__).resolve().parent / "published_hard_puzzles.json"
    rows = json.loads(pub_path.read_text(encoding="utf-8"))
    t2: List[SudokuPuzzle] = []
    t3: List[SudokuPuzzle] = []
    t4: List[SudokuPuzzle] = []
    for r in rows:
        src = r["src"]
        bt = int(r["backtracks"])
        if src == "top95":
            sp = "tier3_top95_extreme" if bt >= 60 else "tier2_top95_hard"
            target = t3 if bt >= 60 else t2
        else:
            sp = "tier4_world5_and_hardest"
            target = t4
        target.append(
            SudokuPuzzle(
                puzzle_id=f"{r['name']}_{r['hash'][:8]}",
                split=sp,
                clues=tuple(r["clues"]),
                solution=tuple(r["solution"]),
                n_clues=int(r["n_clues"]),
                prop_solvable=False,
                prop_remaining=int(r["prop_remaining"]),
                branch_nodes=int(r["branch_nodes"]),
                backtracks=bt,
            )
        )
    return {
        "tier2_top95_hard": t2,
        "tier3_top95_extreme": t3,
        "tier4_world5_and_hardest": t4,
    }


def _mine_minimal_candidate(rng: random.Random) -> Optional[Tuple[List[int], List[int], int, int, int, int]]:
    sol = _generate_random_complete_grid(rng)
    clues = list(sol)
    positions = list(range(81))
    rng.shuffle(positions)
    n_clues = 81
    for pos in positions:
        saved = clues[pos]
        clues[pos] = 0
        nsol, _, _, _, capped = solve_with_stats_capped(clues, limit_solutions=2, max_nodes=350)
        if (not capped) and nsol == 1:
            n_clues -= 1
        else:
            clues[pos] = saved

    pg, _, unsat, _ = lean_propagate(clues)
    if unsat:
        return None
    rem = sum(1 for x in pg if x == 0)
    if rem == 0:
        return None
    nsol, _, bnodes, btracks, capped = solve_with_stats_capped(clues, limit_solutions=2, max_nodes=3000)
    if capped or nsol != 1:
        return None
    return clues, sol, n_clues, rem, bnodes, btracks


def load_or_build_brutal_suite(
    cache_path: Path,
    *,
    exclude_caches: Sequence[Path] = (),
    seed: int = 20261221,
    n_mined_deep: int = 30,
) -> Dict[str, List[SudokuPuzzle]]:
    pub = load_published_tiers()
    # Reuse already-mined tier2_brutal_deep_bt if present in cache_path from v1 mining!
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_splits = raw.get("splits", {})
        mined_rows = cached_splits.get("tier1_mined_deep") or cached_splits.get("tier2_brutal_deep_bt")
        if mined_rows and len(mined_rows) >= n_mined_deep:
            tier1 = [
                SudokuPuzzle(
                    puzzle_id=r["puzzle_id"].replace("brutal_t2_", "mined_t1_"),
                    split="tier1_mined_deep",
                    clues=tuple(r["clues"]),
                    solution=tuple(r["solution"]),
                    n_clues=r["n_clues"],
                    prop_solvable=r["prop_solvable"],
                    prop_remaining=r["prop_remaining"],
                    branch_nodes=r["branch_nodes"],
                    backtracks=r["backtracks"],
                )
                for r in mined_rows[:n_mined_deep]
            ]
            return {"tier1_mined_deep": tier1, **pub}

    exclude: Set[str] = set()
    for plist in pub.values():
        for p in plist:
            exclude.add(hashlib.sha256(bytes(p.clues)).hexdigest()[:16])
    for cp in exclude_caches:
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            for rows in d.get("splits", {}).values():
                for r in rows:
                    exclude.add(hashlib.sha256(bytes(r["clues"])).hexdigest()[:16])

    t0 = time.perf_counter()
    rng = random.Random(seed)
    pool: List[Tuple[List[int], List[int], int, int, int, int, str]] = []
    for _ in range(500):
        res = _mine_minimal_candidate(rng)
        if res is None:
            continue
        clues, sol, nc, rem, bn, bt = res
        h = hashlib.sha256(bytes(clues)).hexdigest()[:16]
        if h in exclude:
            continue
        exclude.add(h)
        pool.append((clues, sol, nc, rem, bn, bt, h))
    pool.sort(key=lambda x: (x[5], x[3]), reverse=True)
    tier1 = [
        SudokuPuzzle(f"mined_t1_{i:03d}_{h[:8]}", "tier1_mined_deep", tuple(c), tuple(s), nc, False, rem, bn, bt)
        for i, (c, s, nc, rem, bn, bt, h) in enumerate(pool[:n_mined_deep])
    ]
    splits = {"tier1_mined_deep": tier1, **pub}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "meta": {"seed": seed, "gen_elapsed_s": round(time.perf_counter() - t0, 2)},
                "splits": {sp: [asdict(p) for p in plist] for sp, plist in splits.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return splits


def brutal_suite_stats(splits: Dict[str, List[SudokuPuzzle]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for sp, plist in splits.items():
        if not plist:
            continue
        bts = sorted(p.backtracks for p in plist)
        out[sp] = {
            "n": len(plist),
            "mean_clues": round(statistics.mean(p.n_clues for p in plist), 2),
            "min_clues": min(p.n_clues for p in plist),
            "max_clues": max(p.n_clues for p in plist),
            "prop_solvable_pct": round(100.0 * sum(1 for p in plist if p.prop_solvable) / len(plist), 2),
            "mean_prop_remaining": round(statistics.mean(p.prop_remaining for p in plist), 2),
            "mean_backtracks": round(statistics.mean(bts), 2),
            "median_backtracks": round(statistics.median(bts), 2),
            "max_backtracks": max(bts),
        }
    return out
