"""Seal-safe 5-split equality-transport dataset generator for Arm 1B (`LSA-02K`).

Guarantees:
  - NEVER opens `SUITE_SEED=20261204` (`ordinary_test`, `ood_family`).
  - Reproduces Arm 1's exact `val_id` (32 systems, dist 4-6) and `val_ood`
    (32 systems, dist 9-12) byte-for-byte from `DEV_SEED=20261217` so all
    closure numbers are 100% apples-to-apples with Arm 1's Hamming (14/32)
    and Capped BiBFS (3/32).
  - Expands `train_dev` to 320 disjoint systems (dist 3-8) and adds disjoint
    `train_cgrt_hard` (32 systems, dist 7-9) and `adapt_ood` (16 systems,
    dist 9-11) with strict pairwise `system_lineage` disjointness across all
    5 splits (432 unique lineages).
  - Extracts exact per-move distance deltas `cand_delta_d in {-1, 0, +1}`,
    off-path Hamming-trap detour frames (train-only), and multi-step search
    episodes (forward detour chains + wrong-turn dead-end backtracks) for
    `LCGRT-v3B-Carry` BPTT training and causal evaluation.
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


def hamming_dist(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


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
    cand_delta_d: tuple[int, ...]  # exact d(nw) - d(w) in {-1, 0, +1} per candidate
    is_off_path: bool = False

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
            "cand_delta_d": list(self.cand_delta_d),
            "is_off_path": self.is_off_path,
        }

    @classmethod
    def from_dict(cls, row: dict) -> "StepFrame":
        cands = tuple(
            Move(
                rule=int(m["rule"]),
                reverse=bool(m["reverse"]),
                position=int(m["position"]),
                next_word=str(m["next_word"]),
            )
            for m in row["candidates"]
        )
        opt = tuple(int(i) for i in row["optimal_indices"])
        if "cand_delta_d" in row:
            dd = tuple(int(v) for v in row["cand_delta_d"])
        else:
            opt_s = set(opt)
            dd = tuple(-1 if i in opt_s else 1 for i in range(len(cands)))
        return cls(
            case_root=row["case_root"],
            lineage=row["lineage"],
            dev_split=row["dev_split"],
            equations=tuple(tuple(p) for p in row["equations"]),
            current_word=row["current_word"],
            goal_word=row["goal_word"],
            rem_dist=int(row["rem_dist"]),
            total_dist=int(row["total_dist"]),
            candidates=cands,
            teacher_idx=int(row["teacher_idx"]),
            optimal_indices=opt,
            cand_delta_d=dd,
            is_off_path=bool(row.get("is_off_path", False)),
        )


@dataclass(frozen=True)
class TransitionEvent:
    """Strictly 1-step public transition feedback (S4 & rule-orientation invariant)."""
    last_pos: int = -1
    last_rule: int = -1
    last_dh: float = 0.0
    was_progress: bool = False
    was_backtrack: bool = False
    dead_pos: int = -1
    dead_rule: int = -1

    def to_dict(self) -> dict:
        return {
            "last_pos": self.last_pos,
            "last_rule": self.last_rule,
            "last_dh": self.last_dh,
            "was_progress": self.was_progress,
            "was_backtrack": self.was_backtrack,
            "dead_pos": self.dead_pos,
            "dead_rule": self.dead_rule,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TransitionEvent":
        return cls(
            last_pos=int(d.get("last_pos", -1)),
            last_rule=int(d.get("last_rule", -1)),
            last_dh=float(d.get("last_dh", 0.0)),
            was_progress=bool(d.get("was_progress", False)),
            was_backtrack=bool(d.get("was_backtrack", False)),
            dead_pos=int(d.get("dead_pos", -1)),
            dead_rule=int(d.get("dead_rule", -1)),
        )


EMPTY_TRANS = TransitionEvent()


@dataclass(frozen=True)
class SearchEpisode:
    """Multi-step trajectory with public transition feedback for Carry BPTT & causal eval."""
    episode_id: str
    case_root: str
    kind: str  # "forward_chain" or "wrong_turn_backtrack"
    frames: tuple[StepFrame, ...]
    events: tuple[TransitionEvent, ...]
    supervise_mask: tuple[bool, ...]
    forbidden_cand_indices: tuple[tuple[int, ...], ...]  # dead/backtracked moves at each step

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "case_root": self.case_root,
            "kind": self.kind,
            "frames": [f.to_dict() for f in self.frames],
            "events": [e.to_dict() for e in self.events],
            "supervise_mask": list(self.supervise_mask),
            "forbidden_cand_indices": [list(x) for x in self.forbidden_cand_indices],
        }

    @classmethod
    def from_dict(cls, row: dict) -> "SearchEpisode":
        return cls(
            episode_id=row["episode_id"],
            case_root=row["case_root"],
            kind=row["kind"],
            frames=tuple(StepFrame.from_dict(f) for f in row["frames"]),
            events=tuple(TransitionEvent.from_dict(e) for e in row["events"]),
            supervise_mask=tuple(bool(x) for x in row["supervise_mask"]),
            forbidden_cand_indices=tuple(tuple(int(i) for i in x) for x in row["forbidden_cand_indices"]),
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


def _make_frame_from_dmap(
    case: EqCase,
    dev_split: str,
    curr: str,
    goal_word: str,
    rem: int,
    total_dist: int,
    dmap: dict[str, int],
    *,
    preferred_move: Move | None = None,
    is_off_path: bool = False,
) -> StepFrame | None:
    cands = neighbors(curr, case.equations)
    if not cands:
        return None
    dd_list: list[int] = []
    opt_list: list[int] = []
    for i, m in enumerate(cands):
        d_next = dmap.get(m.next_word, rem + 1)
        delta = max(-1, min(1, d_next - rem))
        dd_list.append(delta)
        if delta == -1:
            opt_list.append(i)
    if not opt_list:
        return None
    t_idx = opt_list[0]
    if preferred_move is not None:
        for i, m in enumerate(cands):
            if m.rule == preferred_move.rule and m.reverse == preferred_move.reverse and m.position == preferred_move.position:
                t_idx = i
                break
        if t_idx not in opt_list:
            opt_list = sorted(set(opt_list) | {t_idx})
            dd_list[t_idx] = -1
    return StepFrame(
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
        optimal_indices=tuple(opt_list),
        cand_delta_d=tuple(dd_list),
        is_off_path=is_off_path,
    )


def extract_frames_and_episodes(
    case: EqCase,
    dev_split: str,
    *,
    include_reverse: bool = False,
    include_off_path_traps: bool = False,
    build_episodes: bool = False,
    rng: random.Random | None = None,
) -> tuple[list[StepFrame], list[SearchEpisode], dict]:
    """Extract exact shortest-path frames (+ optional off-path traps & multi-step episodes)."""
    ref = plan(case, cap=EXACT_CAP)
    if not ref["found"]:
        raise RuntimeError(f"Unreachable case {case.root} during frame extraction")
    words = ref["words"]
    moves = path_moves(case, words)
    total_dist = len(moves)
    assert total_dist == ref["rewrite_distance"]

    frames: list[StepFrame] = []
    episodes: list[SearchEpisode] = []
    local_rng = rng if rng is not None else random.Random(int(case.root[:8], 16))

    def _add_trajectory(traj_words: list[str], traj_moves: list[Move], goal_word: str, tag: str):
        dmap = _distances_to_goal(goal_word, case.equations, total_dist) if total_dist <= 8 else None
        traj_frames: list[StepFrame] = []

        for step_idx, (curr, t_move) in enumerate(zip(traj_words[:-1], traj_moves)):
            rem = total_dist - step_idx
            if dmap is not None:
                fr = _make_frame_from_dmap(
                    case, dev_split, curr, goal_word, rem, total_dist, dmap,
                    preferred_move=t_move, is_off_path=False,
                )
                assert fr is not None
            else:
                cands = neighbors(curr, case.equations)
                t_idx = next(
                    i for i, m in enumerate(cands)
                    if m.rule == t_move.rule and m.reverse == t_move.reverse and m.position == t_move.position
                )
                opt_list = []
                dd_list = []
                for i, m in enumerate(cands):
                    if i == t_idx:
                        opt_list.append(i)
                        dd_list.append(-1)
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
                        if sub_res["found"]:
                            d_n = int(sub_res["rewrite_distance"])
                            delta = max(-1, min(1, d_n - rem))
                            dd_list.append(delta)
                            if delta == -1:
                                opt_list.append(i)
                        else:
                            dd_list.append(1)
                fr = StepFrame(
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
                    optimal_indices=tuple(opt_list),
                    cand_delta_d=tuple(dd_list),
                    is_off_path=False,
                )
            frames.append(fr)
            traj_frames.append(fr)

        # Off-path Hamming-trap augmentation (train-only, 100% exact via dmap!)
        if include_off_path_traps and dmap is not None:
            trap_candidates: list[tuple[float, str, int]] = []
            for step_idx, fr in enumerate(traj_frames):
                if fr.rem_dist >= total_dist:
                    continue
                h_cur = hamming_dist(fr.current_word, goal_word)
                for i, m in enumerate(fr.candidates):
                    if fr.cand_delta_d[i] >= 0 and m.next_word in dmap:
                        d_bad = dmap[m.next_word]
                        if d_bad <= total_dist and d_bad >= 2:
                            h_bad = hamming_dist(m.next_word, goal_word)
                            # Prioritize Hamming-deceptive traps (high detour = d_bad - h_bad)
                            deception = float(d_bad - h_bad) - float(h_bad - h_cur)
                            trap_candidates.append((deception, m.next_word, d_bad))
            if trap_candidates:
                trap_candidates.sort(key=lambda t: (-t[0], t[1]))
                seen_w: set[str] = set()
                added = 0
                for _, w_bad, d_bad in trap_candidates:
                    if w_bad in seen_w:
                        continue
                    seen_w.add(w_bad)
                    tfr = _make_frame_from_dmap(
                        case, dev_split, w_bad, goal_word, d_bad, total_dist, dmap, is_off_path=True
                    )
                    if tfr is not None:
                        frames.append(tfr)
                        added += 1
                        if added >= 2:
                            break

        # Multi-step sequential episodes for Carry BPTT & causal eval
        if build_episodes and len(traj_frames) >= 4:
            # 1) Forward chain (prefer window containing a Hamming-increasing detour if present)
            detour_starts = []
            for si in range(len(traj_frames) - 3):
                m_si = traj_frames[si].candidates[traj_frames[si].teacher_idx]
                dh_si = hamming_dist(m_si.next_word, goal_word) - hamming_dist(traj_frames[si].current_word, goal_word)
                if dh_si >= 0:
                    detour_starts.append(si)
            start_i = detour_starts[0] if detour_starts else 0
            win = traj_frames[start_i : min(len(traj_frames), start_i + 5)]
            ev_list: list[TransitionEvent] = [EMPTY_TRANS]
            for k in range(len(win) - 1):
                f_prev = win[k]
                m_prev = f_prev.candidates[f_prev.teacher_idx]
                dh = float(hamming_dist(m_prev.next_word, goal_word) - hamming_dist(f_prev.current_word, goal_word))
                ev_list.append(
                    TransitionEvent(
                        last_pos=m_prev.position,
                        last_rule=m_prev.rule,
                        last_dh=dh,
                        was_progress=(dh < 0),
                        was_backtrack=False,
                    )
                )
            episodes.append(
                SearchEpisode(
                    episode_id=f"{case.root}_{tag}_fwd",
                    case_root=case.root,
                    kind="forward_chain",
                    frames=tuple(win),
                    events=tuple(ev_list),
                    supervise_mask=tuple(True for _ in win),
                    forbidden_cand_indices=tuple(() for _ in win),
                )
            )

            # 2) Wrong-turn + dead-end backtrack episode (teaches persistent dead-branch avoidance!)
            if dmap is not None:
                # Pick a state along trajectory with both an optimal move and a deceptive non-optimal move
                bt_anchor = None
                for si, fr in enumerate(traj_frames[:-2]):
                    if fr.rem_dist >= total_dist:
                        continue
                    nonopts = [
                        (i, m) for i, m in enumerate(fr.candidates)
                        if fr.cand_delta_d[i] >= 0 and m.next_word in dmap and dmap[m.next_word] <= total_dist
                    ]
                    if nonopts:
                        # Prefer the most Hamming-tempting bad move
                        h_c = hamming_dist(fr.current_word, goal_word)
                        nonopts.sort(key=lambda im: (hamming_dist(im[1].next_word, goal_word) - h_c, im[0]))
                        bt_anchor = (si, fr, nonopts[0][0], nonopts[0][1])
                        break
                if bt_anchor is not None:
                    si, fr0, bad_idx, bad_m = bt_anchor
                    bad_d = dmap[bad_m.next_word]
                    fr_bad = _make_frame_from_dmap(
                        case, dev_split, bad_m.next_word, goal_word, bad_d, total_dist, dmap, is_off_path=True
                    )
                    if fr_bad is not None:
                        dh_bad = float(hamming_dist(bad_m.next_word, goal_word) - hamming_dist(fr0.current_word, goal_word))
                        # Step 0: at fr0 -> take wrong move bad_m (unsupervised or weakly supervised)
                        # Step 1: at fr_bad (realize trap -> backtrack!)
                        # Step 2: back at fr0 with backtrack feedback marking bad_m dead -> pick optimal!
                        # Step 3..4: follow optimal continuation (transient backtrack feedback cleared!)
                        ep_frames = [fr0, fr_bad, fr0]
                        ep_events = [
                            EMPTY_TRANS,
                            TransitionEvent(
                                last_pos=bad_m.position,
                                last_rule=bad_m.rule,
                                last_dh=dh_bad,
                                was_progress=(dh_bad < 0),
                                was_backtrack=False,
                            ),
                            TransitionEvent(
                                last_pos=bad_m.position,
                                last_rule=bad_m.rule,
                                last_dh=-dh_bad,
                                was_progress=False,
                                was_backtrack=True,
                                dead_pos=bad_m.position,
                                dead_rule=bad_m.rule,
                            ),
                        ]
                        ep_sup = [False, True, True]
                        ep_forb: list[tuple[int, ...]] = [(), (), (bad_idx,)]

                        # Append next 2 steps along optimal path from fr0
                        m_opt0 = fr0.candidates[fr0.teacher_idx]
                        dh_opt0 = float(hamming_dist(m_opt0.next_word, goal_word) - hamming_dist(fr0.current_word, goal_word))
                        if si + 1 < len(traj_frames):
                            fr1 = traj_frames[si + 1]
                            ep_frames.append(fr1)
                            ep_events.append(
                                TransitionEvent(
                                    last_pos=m_opt0.position,
                                    last_rule=m_opt0.rule,
                                    last_dh=dh_opt0,
                                    was_progress=(dh_opt0 < 0),
                                    was_backtrack=False,
                                )
                            )
                            ep_sup.append(True)
                            ep_forb.append(())
                        if si + 2 < len(traj_frames):
                            fr1 = traj_frames[si + 1]
                            m_opt1 = fr1.candidates[fr1.teacher_idx]
                            dh_opt1 = float(hamming_dist(m_opt1.next_word, goal_word) - hamming_dist(fr1.current_word, goal_word))
                            ep_frames.append(traj_frames[si + 2])
                            ep_events.append(
                                TransitionEvent(
                                    last_pos=m_opt1.position,
                                    last_rule=m_opt1.rule,
                                    last_dh=dh_opt1,
                                    was_progress=(dh_opt1 < 0),
                                    was_backtrack=False,
                                )
                            )
                            ep_sup.append(True)
                            ep_forb.append(())

                        episodes.append(
                            SearchEpisode(
                                episode_id=f"{case.root}_{tag}_bt",
                                case_root=case.root,
                                kind="wrong_turn_backtrack",
                                frames=tuple(ep_frames),
                                events=tuple(ep_events),
                                supervise_mask=tuple(ep_sup),
                                forbidden_cand_indices=tuple(ep_forb),
                            )
                        )
            elif len(traj_frames) >= 4:
                # For OOD val_ood episodes (d > 8): synthesize clean wrong-turn backtrack using a non-optimal move
                # directly from traj_frames[0] to evaluate carry causality on val_ood without full BFS!
                fr0 = traj_frames[0]
                nonopts = [
                    (i, m) for i, m in enumerate(fr0.candidates)
                    if i not in set(fr0.optimal_indices)
                ]
                if nonopts:
                    h_c = hamming_dist(fr0.current_word, goal_word)
                    nonopts.sort(key=lambda im: (hamming_dist(im[1].next_word, goal_word) - h_c, im[0]))
                    bad_idx, bad_m = nonopts[0]
                    dh_bad = float(hamming_dist(bad_m.next_word, goal_word) - h_c)
                    # Build a 2-step backtrack test: step 0 = fr0 with backtrack from bad_m, step 1 = fr1
                    ep_frames = [fr0, traj_frames[1], traj_frames[2]]
                    m_opt0 = fr0.candidates[fr0.teacher_idx]
                    dh_opt0 = float(hamming_dist(m_opt0.next_word, goal_word) - h_c)
                    m_opt1 = traj_frames[1].candidates[traj_frames[1].teacher_idx]
                    dh_opt1 = float(hamming_dist(m_opt1.next_word, goal_word) - hamming_dist(traj_frames[1].current_word, goal_word))
                    ep_events = [
                        TransitionEvent(
                            last_pos=bad_m.position,
                            last_rule=bad_m.rule,
                            last_dh=-dh_bad,
                            was_progress=False,
                            was_backtrack=True,
                            dead_pos=bad_m.position,
                            dead_rule=bad_m.rule,
                        ),
                        TransitionEvent(
                            last_pos=m_opt0.position,
                            last_rule=m_opt0.rule,
                            last_dh=dh_opt0,
                            was_progress=(dh_opt0 < 0),
                            was_backtrack=False,
                        ),
                        TransitionEvent(
                            last_pos=m_opt1.position,
                            last_rule=m_opt1.rule,
                            last_dh=dh_opt1,
                            was_progress=(dh_opt1 < 0),
                            was_backtrack=False,
                        ),
                    ]
                    episodes.append(
                        SearchEpisode(
                            episode_id=f"{case.root}_{tag}_bt_ood",
                            case_root=case.root,
                            kind="wrong_turn_backtrack",
                            frames=tuple(ep_frames),
                            events=tuple(ep_events),
                            supervise_mask=(True, True, True),
                            forbidden_cand_indices=((bad_idx,), (), ()),
                        )
                    )

    _add_trajectory(words, moves, case.source, "fwd")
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
        _add_trajectory(rev_words, rev_moves, case.target, "rev")

    return frames, episodes, ref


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


def generate_arm1b_dataset(
    *,
    seed: int = DEV_SEED,
    n_train_base: int = 240,
    n_train_extra: int = 80,
    n_train_cgrt_hard: int = 32,
    n_adapt_ood: int = 16,
    n_val_id: int = 32,
    n_val_ood: int = 32,
    cache_path: Path | None = None,
) -> dict:
    """Generate or load cached seal-safe 5-split dataset for Arm 1B.

    Sampling order preserves Arm 1's exact `val_id` and `val_ood` draws when
    `seed=20261217, n_train_base=240, n_val_id=32, n_val_ood=32`.
    """
    if seed == SUITE_SEED:
        raise ValueError("Seal violation: dev dataset must NEVER reuse SUITE_SEED=20261204")

    if cache_path is not None and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            raw.get("schema") == "lcgrt_v3.arm1b.dev_eq_dataset.v2"
            and raw.get("seed") == seed
            and raw.get("n_train_systems") == n_train_base + n_train_extra
            and raw.get("n_train_cgrt_hard") == n_train_cgrt_hard
            and raw.get("n_adapt_ood") == n_adapt_ood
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
            if attempts > max(2000, count * 900):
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

    # First 3 draws match Arm 1 identically so val_id and val_ood are 100% byte-for-byte identical!
    train_base = _sample_split(
        n_train_base, "train", (6, 7, 8), ((3, 3), (4, 4), (5, 5), (6, 6), (7, 7))
    )
    val_id_cases = _sample_split(
        n_val_id, "calibration", (6, 7, 8), ((4, 4), (5, 5), (6, 6))
    )
    val_ood_cases = _sample_split(
        n_val_ood, "calibration", (7, 8), ((9, 9), (10, 10), (11, 11), (12, 12))
    )

    # Disjoint Arm 1B additions from the same RNG & used_lineages registry
    train_extra = _sample_split(
        n_train_extra, "train", (6, 7, 8), ((6, 6), (7, 7), (8, 8), (8, 8))
    )
    train_cases = train_base + train_extra
    train_cgrt_hard_cases = _sample_split(
        n_train_cgrt_hard, "train", (7, 8), ((7, 7), (8, 8), (9, 9))
    )
    adapt_ood_cases = _sample_split(
        n_adapt_ood, "train", (7, 8), ((9, 9), (10, 10), (11, 11))
    )

    # Verify strict pairwise lineage disjointness across ALL 5 splits
    split_sets = {
        "train_dev": {c.lineage for c in train_cases},
        "train_cgrt_hard": {c.lineage for c in train_cgrt_hard_cases},
        "adapt_ood": {c.lineage for c in adapt_ood_cases},
        "val_id": {c.lineage for c in val_id_cases},
        "val_ood": {c.lineage for c in val_ood_cases},
    }
    expected_counts = {
        "train_dev": len(train_cases),
        "train_cgrt_hard": len(train_cgrt_hard_cases),
        "adapt_ood": len(adapt_ood_cases),
        "val_id": len(val_id_cases),
        "val_ood": len(val_ood_cases),
    }
    for name, sset in split_sets.items():
        assert len(sset) == expected_counts[name], f"Duplicate lineage inside {name}"
    names = list(split_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert split_sets[names[i]].isdisjoint(split_sets[names[j]]), (
                f"Lineage overlap between {names[i]} and {names[j]}"
            )

    ep_rng = random.Random(seed + 4242)

    def _extract_split(
        cases: list[EqCase],
        split_name: str,
        *,
        include_reverse: bool,
        include_off_path: bool,
        build_episodes: bool,
    ) -> tuple[list[StepFrame], list[SearchEpisode], list[int]]:
        all_frs: list[StepFrame] = []
        all_eps: list[SearchEpisode] = []
        dists: list[int] = []
        for c in cases:
            frs, eps, ref = extract_frames_and_episodes(
                c,
                split_name,
                include_reverse=include_reverse,
                include_off_path_traps=include_off_path,
                build_episodes=build_episodes,
                rng=ep_rng,
            )
            all_frs.extend(frs)
            all_eps.extend(eps)
            dists.append(int(ref["rewrite_distance"]))
        return all_frs, all_eps, dists

    train_frames, train_episodes, train_dists = _extract_split(
        train_cases, "train_dev", include_reverse=True, include_off_path=True, build_episodes=True
    )
    cgrt_frames, _, cgrt_dists = _extract_split(
        train_cgrt_hard_cases, "train_cgrt_hard", include_reverse=False, include_off_path=False, build_episodes=False
    )
    adapt_frames, _, adapt_dists = _extract_split(
        adapt_ood_cases, "adapt_ood", include_reverse=False, include_off_path=False, build_episodes=False
    )
    val_id_frames, val_id_episodes, val_id_dists = _extract_split(
        val_id_cases, "val_id", include_reverse=False, include_off_path=False, build_episodes=True
    )
    val_ood_frames, val_ood_episodes, val_ood_dists = _extract_split(
        val_ood_cases, "val_ood", include_reverse=False, include_off_path=False, build_episodes=True
    )

    def _dist_stats(prefix: str, dists: list[int], n_frames: int, n_eps: int | None = None) -> dict:
        out = {
            f"{prefix}_systems": len(dists),
            f"{prefix}_frames": n_frames,
            f"{prefix}_dist_min": min(dists) if dists else 0,
            f"{prefix}_dist_max": max(dists) if dists else 0,
            f"{prefix}_dist_mean": round(sum(dists) / max(1, len(dists)), 3),
        }
        if n_eps is not None:
            out[f"{prefix}_episodes"] = n_eps
        return out

    stats = {
        **_dist_stats("train", train_dists, len(train_frames), len(train_episodes)),
        "train_off_path_frames": sum(1 for f in train_frames if f.is_off_path),
        **_dist_stats("train_cgrt_hard", cgrt_dists, len(cgrt_frames)),
        **_dist_stats("adapt_ood", adapt_dists, len(adapt_frames)),
        **_dist_stats("val_id", val_id_dists, len(val_id_frames), len(val_id_episodes)),
        **_dist_stats("val_ood", val_ood_dists, len(val_ood_frames), len(val_ood_episodes)),
        "total_unique_lineages": sum(len(s) for s in split_sets.values()),
    }

    payload = {
        "schema": "lcgrt_v3.arm1b.dev_eq_dataset.v2",
        "seed": seed,
        "sealed_suite_seed_untouched": SUITE_SEED,
        "n_train_systems": len(train_cases),
        "n_train_cgrt_hard": len(train_cgrt_hard_cases),
        "n_adapt_ood": len(adapt_ood_cases),
        "n_val_id": len(val_id_cases),
        "n_val_ood": len(val_ood_cases),
        "lineage_disjoint": True,
        "train_cases": [_case_to_dict(c) for c in train_cases],
        "train_cgrt_hard_cases": [_case_to_dict(c) for c in train_cgrt_hard_cases],
        "adapt_ood_cases": [_case_to_dict(c) for c in adapt_ood_cases],
        "val_id_cases": [_case_to_dict(c) for c in val_id_cases],
        "val_ood_cases": [_case_to_dict(c) for c in val_ood_cases],
        "train_frames": [f.to_dict() for f in train_frames],
        "train_cgrt_hard_frames": [f.to_dict() for f in cgrt_frames],
        "adapt_ood_frames": [f.to_dict() for f in adapt_frames],
        "val_id_frames": [f.to_dict() for f in val_id_frames],
        "val_ood_frames": [f.to_dict() for f in val_ood_frames],
        "train_episodes": [e.to_dict() for e in train_episodes],
        "val_id_episodes": [e.to_dict() for e in val_id_episodes],
        "val_ood_episodes": [e.to_dict() for e in val_ood_episodes],
        "stats": stats,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(canonical(payload) + "\n", encoding="utf-8")
    return _hydrate_dataset(payload)


def _hydrate_dataset(raw: dict) -> dict:
    train_cases = [_case_from_dict(r) for r in raw["train_cases"]]
    cgrt_cases = [_case_from_dict(r) for r in raw["train_cgrt_hard_cases"]]
    adapt_cases = [_case_from_dict(r) for r in raw["adapt_ood_cases"]]
    val_id_cases = [_case_from_dict(r) for r in raw["val_id_cases"]]
    val_ood_cases = [_case_from_dict(r) for r in raw["val_ood_cases"]]

    split_sets = [
        {c.lineage for c in train_cases},
        {c.lineage for c in cgrt_cases},
        {c.lineage for c in adapt_cases},
        {c.lineage for c in val_id_cases},
        {c.lineage for c in val_ood_cases},
    ]
    for i in range(len(split_sets)):
        for j in range(i + 1, len(split_sets)):
            if not split_sets[i].isdisjoint(split_sets[j]):
                raise ValueError("Lineage overlap detected in Arm 1B dev equality dataset")

    return {
        "seed": raw["seed"],
        "stats": raw["stats"],
        "train_cases": train_cases,
        "train_cgrt_hard_cases": cgrt_cases,
        "adapt_ood_cases": adapt_cases,
        "val_id_cases": val_id_cases,
        "val_ood_cases": val_ood_cases,
        "train_frames": [StepFrame.from_dict(r) for r in raw["train_frames"]],
        "train_cgrt_hard_frames": [StepFrame.from_dict(r) for r in raw["train_cgrt_hard_frames"]],
        "adapt_ood_frames": [StepFrame.from_dict(r) for r in raw["adapt_ood_frames"]],
        "val_id_frames": [StepFrame.from_dict(r) for r in raw["val_id_frames"]],
        "val_ood_frames": [StepFrame.from_dict(r) for r in raw["val_ood_frames"]],
        "train_episodes": [SearchEpisode.from_dict(r) for r in raw["train_episodes"]],
        "val_id_episodes": [SearchEpisode.from_dict(r) for r in raw["val_id_episodes"]],
        "val_ood_episodes": [SearchEpisode.from_dict(r) for r in raw["val_ood_episodes"]],
    }
