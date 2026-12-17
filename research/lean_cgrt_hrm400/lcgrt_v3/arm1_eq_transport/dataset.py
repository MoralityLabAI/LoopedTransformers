"""Development-only equality-transport dataset generator (seal-safe, lineage-disjoint).

NEVER touches ordinary_test or ood_family from SUITE_SEED=20261204.
Uses a fresh seed (default 20261217) and reuses ppt_gym.equality_suite and
ppt_gym.equality_search with strict whole-system alpha-renaming lineage
disjointness across train_dev, val_id, and val_ood.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path
import random

from ppt_gym.data import canonical, digest
from ppt_gym.equality_search import EXACT_CAP, path_moves, plan
from ppt_gym.equality_suite import (
    ALPHABET,
    RULE_COUNT,
    SUITE_SEED,
    EqCase,
    Move,
    choose_shell,
    neighbors,
    system_lineage,
)

DEV_SEED = 20261217
MAX_WORD_LEN = 8


@dataclass(frozen=True)
class StepFrame:
    case_root: str
    lineage: str
    dev_split: str
    equations: tuple[tuple[str, str], ...]
    current_word: str
    goal_word: str
    rem_dist: int
    total_dist: int
    candidates: tuple[Move, ...]
    teacher_idx: int
    optimal_indices: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            "case_root": self.case_root,
            "lineage": self.lineage,
            "dev_split": self.dev_split,
            "equations": [list(p) for p in self.equations],
            "current_word": self.current_word,
            "goal_word": self.goal_word,
            "rem_dist": self.rem_dist,
            "total_dist": self.total_dist,
            "candidates": [
                {
                    "rule": m.rule,
                    "reverse": m.reverse,
                    "position": m.position,
                    "next_word": m.next_word,
                }
                for m in self.candidates
            ],
            "teacher_idx": self.teacher_idx,
            "optimal_indices": list(self.optimal_indices),
        }

    @classmethod
    def from_dict(cls, row: dict) -> "StepFrame":
        return cls(
            case_root=row["case_root"],
            lineage=row["lineage"],
            dev_split=row["dev_split"],
            equations=tuple(tuple(p) for p in row["equations"]),
            current_word=row["current_word"],
            goal_word=row["goal_word"],
            rem_dist=int(row["rem_dist"]),
            total_dist=int(row["total_dist"]),
            candidates=tuple(
                Move(
                    rule=int(m["rule"]),
                    reverse=bool(m["reverse"]),
                    position=int(m["position"]),
                    next_word=str(m["next_word"]),
                )
                for m in row["candidates"]
            ),
            teacher_idx=int(row["teacher_idx"]),
            optimal_indices=tuple(int(i) for i in row["optimal_indices"]),
        )


def _distances_to_goal(goal: str, equations: tuple[tuple[str, str], ...], max_depth: int) -> dict[str, int]:
    """Exact BFS distances from `goal` up to `max_depth` on undirected pair-rewrite graph."""
    dist = {goal: 0}
    q = deque([goal])
    while q:
        w = q.popleft()
        d = dist[w]
        if d >= max_depth:
            continue
        for m in neighbors(w, equations):
            nw = m.next_word
            if nw not in dist:
                dist[nw] = d + 1
                q.append(nw)
    return dist


def extract_frames_for_case(case: EqCase, dev_split: str, *, include_reverse: bool = False) -> tuple[list[StepFrame], dict]:
    """Extract shortest-path frames via exact `plan()` on `case`."""
    ref = plan(case, cap=EXACT_CAP)
    if not ref["found"]:
        raise RuntimeError(f"Unreachable case {case.root} during frame extraction")
    words = ref["words"]
    moves = path_moves(case, words)
    total_dist = len(moves)
    assert total_dist == ref["rewrite_distance"]

    frames: list[StepFrame] = []

    def _add_trajectory(traj_words: list[str], traj_moves: list[Move], goal_word: str):
        # Compute exact distance-to-goal for all nodes up to total_dist to identify tied optimal moves.
        # Note: for total_dist <= 8 this BFS is tiny; for val_ood (9-12) we cap BFS to avoid slowness
        # and verify optimal moves along the trajectory via bounded local check.
        if total_dist <= 8:
            dmap = _distances_to_goal(goal_word, case.equations, total_dist)
        else:
            dmap = None
        for step_idx, (curr, t_move) in enumerate(zip(traj_words[:-1], traj_moves)):
            rem = total_dist - step_idx
            cands = neighbors(curr, case.equations)
            t_idx = next(
                i
                for i, m in enumerate(cands)
                if m.rule == t_move.rule and m.reverse == t_move.reverse and m.position == t_move.position
            )
            if dmap is not None:
                opt = tuple(i for i, m in enumerate(cands) if dmap.get(m.next_word, 999) == rem - 1)
                if t_idx not in opt:
                    opt = tuple(sorted(set(opt) | {t_idx}))
            else:
                # For OOD offline evaluation, identify exact optimal neighbors using bounded BiBFS
                # only when fast; otherwise include all moves strictly reducing exact distance.
                opt_list = []
                for i, m in enumerate(cands):
                    if i == t_idx:
                        opt_list.append(i)
                    else:
                        sub_case = EqCase(
                            root=digest([case.lineage, "calibration", case.equations, goal_word, m.next_word])[:24],
                            lineage=case.lineage,
                            split="calibration",
                            family="indexed_unary_equations",
                            equations=case.equations,
                            source=goal_word,
                            target=m.next_word,
                        )
                        sub_res = plan(sub_case, cap=2000)
                        if sub_res["found"] and sub_res["rewrite_distance"] == rem - 1:
                            opt_list.append(i)
                opt = tuple(opt_list)
            frames.append(
                StepFrame(
                    case_root=case.root,
                    lineage=case.lineage,
                    dev_split=dev_split,
                    equations=case.equations,
                    current_word=curr,
                    goal_word=goal_word,
                    rem_dist=rem,
                    total_dist=total_dist,
                    candidates=cands,
                    teacher_idx=t_idx,
                    optimal_indices=opt,
                )
            )

    _add_trajectory(words, moves, case.source)
    if include_reverse:
        rev_words = list(reversed(words))
        rev_case = EqCase(
            root=digest([case.lineage, case.split, case.equations, case.target, case.source])[:24],
            lineage=case.lineage,
            split=case.split,
            family="indexed_unary_equations",
            equations=case.equations,
            source=case.target,
            target=case.source,
        )
        rev_moves = path_moves(rev_case, rev_words)
        _add_trajectory(rev_words, rev_moves, case.target)
    return frames, ref


def _case_to_dict(c: EqCase) -> dict:
    return {
        "root": c.root,
        "lineage": c.lineage,
        "split": c.split,
        "family": c.family,
        "equations": [list(p) for p in c.equations],
        "source": c.source,
        "target": c.target,
    }


def _case_from_dict(row: dict) -> EqCase:
    return EqCase(
        root=row["root"],
        lineage=row["lineage"],
        split=row["split"],
        family=row["family"],
        equations=tuple(tuple(p) for p in row["equations"]),
        source=row["source"],
        target=row["target"],
    ).validate()


def generate_dev_dataset(
    *,
    seed: int = DEV_SEED,
    n_train_systems: int = 240,
    n_val_id: int = 32,
    n_val_ood: int = 32,
    cache_path: Path | None = None,
) -> dict:
    """Generate or load cached fresh dev-only equality-transport dataset.

    Guarantees:
      - seed != SUITE_SEED (20261204), never touches sealed ordinary_test/ood_family.
      - Strict whole-system `system_lineage` disjointness across train_dev, val_id, val_ood.
      - train_dev: 240 disjoint systems at dist 3-7 (word length 6-8), forward+reverse paths
        yielding ~2,200-2,500 shortest-path training frames via exact `plan()` on train ONLY.
      - val_id: 32 disjoint systems at dist 4-6 (word length 6-8).
      - val_ood: 32 disjoint systems at OOD dist 9-12 (word length 7-8).
    """
    if seed == SUITE_SEED:
        raise ValueError("Seal violation: dev dataset must NEVER reuse SUITE_SEED=20261204")

    if cache_path is not None and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            raw.get("seed") == seed
            and raw.get("n_train_systems") == n_train_systems
            and raw.get("n_val_id") == n_val_id
            and raw.get("n_val_ood") == n_val_ood
        ):
            return _hydrate_dataset(raw)

    rng = random.Random(seed)
    all_pairs = ["".join(p) for p in product(ALPHABET, repeat=2)]
    available = list(combinations(all_pairs, 2))
    used_lineages: set[str] = set()

    def _sample_split(
        count: int,
        eq_split: str,
        lengths: tuple[int, ...],
        bands: tuple[tuple[int, int], ...],
    ) -> list[EqCase]:
        cases: list[EqCase] = []
        attempts = 0
        while len(cases) < count:
            attempts += 1
            if attempts > count * 600:
                raise RuntimeError(f"Failed to sample {count} cases for bands={bands}")
            pairs = rng.sample(available, RULE_COUNT)
            rules = tuple((b, a) if rng.randrange(2) else (a, b) for a, b in pairs)
            lin = system_lineage(rules)
            if lin in used_lineages:
                continue
            band = bands[len(cases) % len(bands)]
            length = lengths[len(cases) % len(lengths)]
            src = "".join(rng.choice(ALPHABET) for _ in range(length))
            tgt = choose_shell(src, rules, band, rng)
            if tgt is None:
                continue
            root = digest([lin, eq_split, rules, src, tgt])[:24]
            c = EqCase(root, lin, eq_split, "indexed_unary_equations", rules, src, tgt).validate()
            used_lineages.add(lin)
            cases.append(c)
        return cases

    # Balanced distance coverage: train_dev spans 3..7, val_id spans 4..6, val_ood spans 9..12
    train_cases = _sample_split(
        n_train_systems,
        "train",
        (6, 7, 8),
        ((3, 3), (4, 4), (5, 5), (6, 6), (7, 7)),
    )
    val_id_cases = _sample_split(
        n_val_id,
        "calibration",
        (6, 7, 8),
        ((4, 4), (5, 5), (6, 6)),
    )
    val_ood_cases = _sample_split(
        n_val_ood,
        "calibration",
        (7, 8),
        ((9, 9), (10, 10), (11, 11), (12, 12)),
    )

    # Strict lineage disjointness assertions
    lin_tr = {c.lineage for c in train_cases}
    lin_id = {c.lineage for c in val_id_cases}
    lin_ood = {c.lineage for c in val_ood_cases}
    assert len(lin_tr) == n_train_systems
    assert len(lin_id) == n_val_id
    assert len(lin_ood) == n_val_ood
    assert lin_tr.isdisjoint(lin_id) and lin_tr.isdisjoint(lin_ood) and lin_id.isdisjoint(lin_ood)

    # Extract shortest-path frames
    train_frames: list[StepFrame] = []
    train_dists: list[int] = []
    for c in train_cases:
        frs, ref = extract_frames_for_case(c, "train_dev", include_reverse=True)
        train_frames.extend(frs)
        train_dists.append(ref["rewrite_distance"])

    val_id_frames: list[StepFrame] = []
    val_id_refs: list[dict] = []
    for c in val_id_cases:
        frs, ref = extract_frames_for_case(c, "val_id", include_reverse=False)
        val_id_frames.extend(frs)
        val_id_refs.append(ref)

    val_ood_frames: list[StepFrame] = []
    val_ood_refs: list[dict] = []
    for c in val_ood_cases:
        frs, ref = extract_frames_for_case(c, "val_ood", include_reverse=False)
        val_ood_frames.extend(frs)
        val_ood_refs.append(ref)

    payload = {
        "schema": "lcgrt_v3.arm1.dev_eq_dataset.v1",
        "seed": seed,
        "sealed_suite_seed_untouched": SUITE_SEED,
        "n_train_systems": n_train_systems,
        "n_val_id": n_val_id,
        "n_val_ood": n_val_ood,
        "lineage_disjoint": True,
        "train_cases": [_case_to_dict(c) for c in train_cases],
        "val_id_cases": [_case_to_dict(c) for c in val_id_cases],
        "val_ood_cases": [_case_to_dict(c) for c in val_ood_cases],
        "train_frames": [f.to_dict() for f in train_frames],
        "val_id_frames": [f.to_dict() for f in val_id_frames],
        "val_ood_frames": [f.to_dict() for f in val_ood_frames],
        "stats": {
            "train_systems": len(train_cases),
            "train_frames": len(train_frames),
            "train_dist_min": min(train_dists),
            "train_dist_max": max(train_dists),
            "train_dist_mean": round(sum(train_dists) / len(train_dists), 3),
            "val_id_systems": len(val_id_cases),
            "val_id_frames": len(val_id_frames),
            "val_id_dist_min": min(r["rewrite_distance"] for r in val_id_refs),
            "val_id_dist_max": max(r["rewrite_distance"] for r in val_id_refs),
            "val_id_dist_mean": round(sum(r["rewrite_distance"] for r in val_id_refs) / len(val_id_refs), 3),
            "val_ood_systems": len(val_ood_cases),
            "val_ood_frames": len(val_ood_frames),
            "val_ood_dist_min": min(r["rewrite_distance"] for r in val_ood_refs),
            "val_ood_dist_max": max(r["rewrite_distance"] for r in val_ood_refs),
            "val_ood_dist_mean": round(sum(r["rewrite_distance"] for r in val_ood_refs) / len(val_ood_refs), 3),
        },
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(canonical(payload) + "\n", encoding="utf-8")
    return _hydrate_dataset(payload)


def _hydrate_dataset(raw: dict) -> dict:
    train_cases = [_case_from_dict(r) for r in raw["train_cases"]]
    val_id_cases = [_case_from_dict(r) for r in raw["val_id_cases"]]
    val_ood_cases = [_case_from_dict(r) for r in raw["val_ood_cases"]]
    # Re-verify strict lineage disjointness on load
    lin_tr = {c.lineage for c in train_cases}
    lin_id = {c.lineage for c in val_id_cases}
    lin_ood = {c.lineage for c in val_ood_cases}
    if not (lin_tr.isdisjoint(lin_id) and lin_tr.isdisjoint(lin_ood) and lin_id.isdisjoint(lin_ood)):
        raise ValueError("Lineage overlap detected in dev equality dataset")
    return {
        "seed": raw["seed"],
        "stats": raw["stats"],
        "train_cases": train_cases,
        "val_id_cases": val_id_cases,
        "val_ood_cases": val_ood_cases,
        "train_frames": [StepFrame.from_dict(r) for r in raw["train_frames"]],
        "val_id_frames": [StepFrame.from_dict(r) for r in raw["val_id_frames"]],
        "val_ood_frames": [StepFrame.from_dict(r) for r in raw["val_ood_frames"]],
    }
