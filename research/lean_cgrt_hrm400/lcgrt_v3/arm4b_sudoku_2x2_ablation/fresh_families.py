"""Fresh Disjoint 9x9 Sudoku Puzzle Families for Arm 4B (Seed 20261220, Zero Overlap with Arm 4).

Builds 5 strictly disjoint splits:
  - `train_fresh` (`N=500`):        Mixed random-dig training puzzles (25..34 clues, ~35% branching)
  - `fam1_fresh_id` (`N=80`):       Fresh in-distribution puzzles (25..34 clues)
  - `fam2_fresh_hard` (`N=60`):     Fresh 0.0% Lean-prop-solvable hard branching (21..26 clues, nodes>=2, bt>=1)
  - `fam3_fresh_extreme` (`N=40`):  Fresh 0.0% Lean-prop-solvable minimal-clue backtracking (minimize=True, nodes>=4, bt>=2)
  - `fam4_centrosym_hard` (`N=40`): Structurally novel 180-degree rotationally symmetric (centrosymmetric)
                                    hard puzzles (clues dug strictly in antipodal `(r,c) <-> (8-r,8-c)` pairs,
                                    0.0% Lean-prop-solvable, nodes>=2, bt>=1 — clue topology unseen in training!)
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.sudoku_engine import (
    SudokuPuzzle,
    _dig_puzzle,
    _generate_random_complete_grid,
    lean_propagate,
    solve_with_stats,
)


def _dig_centrosymmetric_puzzle(
    rng: random.Random,
    *,
    target_clues: int,
    min_branch_nodes: int = 2,
    min_backtracks: int = 1,
) -> Optional[Tuple[List[int], List[int], int, int, int]]:
    """Dig clues strictly in 180-degree antipodal pairs `(p, 80 - p)` while maintaining unique solution."""
    sol = _generate_random_complete_grid(rng)
    clues = list(sol)
    # 40 antipodal pairs + center cell 40
    pairs: List[Tuple[int, ...]] = [(i, 80 - i) for i in range(40)] + [(40,)]
    rng.shuffle(pairs)
    n_clues = 81

    for grp in pairs:
        if n_clues <= target_clues:
            break
        saved = [clues[p] for p in grp]
        for p in grp:
            clues[p] = 0
        nsol, _, _, _ = solve_with_stats(clues, limit_solutions=2)
        if nsol == 1:
            n_clues -= len(grp)
        else:
            for p, val in zip(grp, saved):
                clues[p] = val

    # Verify strict 180-degree clue symmetry!
    for i in range(40):
        if (clues[i] == 0) != (clues[80 - i] == 0):
            return None

    pg, _, unsat, _ = lean_propagate(clues)
    if unsat:
        return None
    rem = sum(1 for x in pg if x == 0)
    if rem == 0:
        return None
    nsol, _, bnodes, btracks = solve_with_stats(clues, limit_solutions=2)
    if nsol != 1:
        return None
    if bnodes < min_branch_nodes or btracks < min_backtracks:
        return None
    return clues, sol, rem, bnodes, btracks


def generate_fresh_families(
    *,
    n_train: int = 500,
    n_fam1_id: int = 80,
    n_fam2_hard: int = 60,
    n_fam3_extreme: int = 40,
    n_fam4_centrosym: int = 40,
    seed: int = 20261220,
    exclude_hashes: Optional[Set[str]] = None,
) -> Dict[str, List[SudokuPuzzle]]:
    """Generate 5 strictly disjoint fresh Sudoku families (optionally excluding Arm 4 hashes)."""
    seen: Set[str] = set(exclude_hashes) if exclude_hashes else set()

    def _build_standard(
        name: str,
        count: int,
        sp_seed: int,
        *,
        clue_range: Tuple[int, int],
        req_branch_frac: float,
        min_nodes: int,
        min_bt: int,
        minimize: bool,
    ) -> List[SudokuPuzzle]:
        rng = random.Random(sp_seed)
        out: List[SudokuPuzzle] = []
        attempts = 0
        while len(out) < count and attempts < count * 50:
            attempts += 1
            req_b = rng.random() < req_branch_frac
            tgt = rng.randint(clue_range[0], clue_range[1])
            res = _dig_puzzle(
                rng,
                target_clues=tgt,
                require_branching=req_b,
                min_branch_nodes=(min_nodes if req_b else 0),
                min_backtracks=(min_bt if req_b else 0),
                minimize=minimize,
            )
            if res is None:
                continue
            clues, sol, rem, bn, bt = res
            h = hashlib.sha256(bytes(clues)).hexdigest()[:16]
            if h in seen:
                continue
            seen.add(h)
            out.append(
                SudokuPuzzle(
                    puzzle_id=f"{name}_{len(out):04d}_{h[:8]}",
                    split=name,
                    clues=tuple(clues),
                    solution=tuple(sol),
                    n_clues=sum(1 for x in clues if x != 0),
                    prop_solvable=(rem == 0),
                    prop_remaining=rem,
                    branch_nodes=bn,
                    backtracks=bt,
                )
            )
        return out

    def _build_centrosym(name: str, count: int, sp_seed: int) -> List[SudokuPuzzle]:
        rng = random.Random(sp_seed)
        out: List[SudokuPuzzle] = []
        attempts = 0
        while len(out) < count and attempts < count * 80:
            attempts += 1
            tgt = rng.randint(22, 26)
            res = _dig_centrosymmetric_puzzle(
                rng, target_clues=tgt, min_branch_nodes=2, min_backtracks=1
            )
            if res is None:
                continue
            clues, sol, rem, bn, bt = res
            h = hashlib.sha256(bytes(clues)).hexdigest()[:16]
            if h in seen:
                continue
            seen.add(h)
            out.append(
                SudokuPuzzle(
                    puzzle_id=f"{name}_{len(out):04d}_{h[:8]}",
                    split=name,
                    clues=tuple(clues),
                    solution=tuple(sol),
                    n_clues=sum(1 for x in clues if x != 0),
                    prop_solvable=(rem == 0),
                    prop_remaining=rem,
                    branch_nodes=bn,
                    backtracks=bt,
                )
            )
        return out

    return {
        "train_fresh": _build_standard(
            "train_fresh", n_train, seed + 11,
            clue_range=(25, 34), req_branch_frac=0.35, min_nodes=1, min_bt=0, minimize=False,
        ),
        "fam1_fresh_id": _build_standard(
            "fam1_fresh_id", n_fam1_id, seed + 22,
            clue_range=(25, 34), req_branch_frac=0.35, min_nodes=1, min_bt=0, minimize=False,
        ),
        "fam2_fresh_hard": _build_standard(
            "fam2_fresh_hard", n_fam2_hard, seed + 33,
            clue_range=(21, 26), req_branch_frac=1.0, min_nodes=2, min_bt=1, minimize=False,
        ),
        "fam3_fresh_extreme": _build_standard(
            "fam3_fresh_extreme", n_fam3_extreme, seed + 44,
            clue_range=(17, 23), req_branch_frac=1.0, min_nodes=4, min_bt=2, minimize=True,
        ),
        "fam4_centrosym_hard": _build_centrosym(
            "fam4_centrosym_hard", n_fam4_centrosym, seed + 55,
        ),
    }


def load_or_build_fresh_families(
    cache_path: Path,
    *,
    arm4_cache_path: Optional[Path] = None,
    n_train: int = 500,
    n_fam1_id: int = 80,
    n_fam2_hard: int = 60,
    n_fam3_extreme: int = 40,
    n_fam4_centrosym: int = 40,
    seed: int = 20261220,
) -> Dict[str, List[SudokuPuzzle]]:
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        meta = raw.get("meta", {})
        if (
            meta.get("n_train") == n_train
            and meta.get("n_fam1_id") == n_fam1_id
            and meta.get("n_fam2_hard") == n_fam2_hard
            and meta.get("n_fam3_extreme") == n_fam3_extreme
            and meta.get("n_fam4_centrosym") == n_fam4_centrosym
            and meta.get("seed") == seed
        ):
            out: Dict[str, List[SudokuPuzzle]] = {}
            for sp, rows in raw["splits"].items():
                out[sp] = [
                    SudokuPuzzle(
                        puzzle_id=r["puzzle_id"],
                        split=r["split"],
                        clues=tuple(r["clues"]),
                        solution=tuple(r["solution"]),
                        n_clues=r["n_clues"],
                        prop_solvable=r["prop_solvable"],
                        prop_remaining=r["prop_remaining"],
                        branch_nodes=r["branch_nodes"],
                        backtracks=r["backtracks"],
                    )
                    for r in rows
                ]
            return out

    exclude: Set[str] = set()
    if arm4_cache_path is not None and arm4_cache_path.exists():
        arm4_raw = json.loads(arm4_cache_path.read_text(encoding="utf-8"))
        for rows in arm4_raw.get("splits", {}).values():
            for r in rows:
                exclude.add(hashlib.sha256(bytes(r["clues"])).hexdigest()[:16])

    t0 = time.perf_counter()
    splits = generate_fresh_families(
        n_train=n_train,
        n_fam1_id=n_fam1_id,
        n_fam2_hard=n_fam2_hard,
        n_fam3_extreme=n_fam3_extreme,
        n_fam4_centrosym=n_fam4_centrosym,
        seed=seed,
        exclude_hashes=exclude,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "n_train": n_train,
            "n_fam1_id": n_fam1_id,
            "n_fam2_hard": n_fam2_hard,
            "n_fam3_extreme": n_fam3_extreme,
            "n_fam4_centrosym": n_fam4_centrosym,
            "seed": seed,
            "excluded_arm4_hashes": len(exclude),
            "gen_elapsed_s": elapsed,
        },
        "splits": {sp: [asdict(p) for p in plist] for sp, plist in splits.items()},
    }
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[arm4b] Generated & cached fresh families in {elapsed}s (excluded {len(exclude)} Arm 4 hashes)", flush=True)
    return splits


def family_stats(splits: Dict[str, List[SudokuPuzzle]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for sp, plist in splits.items():
        n = max(1, len(plist))
        sym_pct = round(
            100.0 * sum(
                1 for p in plist if all((p.clues[i] == 0) == (p.clues[80 - i] == 0) for i in range(40))
            ) / n,
            2,
        )
        out[sp] = {
            "n": len(plist),
            "mean_clues": round(statistics.mean(p.n_clues for p in plist), 2),
            "min_clues": min(p.n_clues for p in plist),
            "prop_solvable_pct": round(100.0 * sum(1 for p in plist if p.prop_solvable) / n, 2),
            "mean_prop_remaining": round(statistics.mean(p.prop_remaining for p in plist), 2),
            "mean_branch_nodes": round(statistics.mean(p.branch_nodes for p in plist), 2),
            "mean_backtracks": round(statistics.mean(p.backtracks for p in plist), 2),
            "centrosymmetric_pct": sym_pct,
        }
    return out
