"""Fresh development-only multi-step Lean proof-graph benchmark for Arm 2.

Seal discipline:
  - Uses fresh seed `20261217` and distinct generator namespace `arm2-dev-v3`.
  - Never loads or touches any sealed test split from `lcgrt-v1` or `lcgrt-mirror`.
  - Deduplicates strictly by canonical WL hypergraph hash (`fragment.canonical_hash`)
    across ALL splits (`train_dev`, `train_cgrt_hard`, `adapt_deep`, `val_id`,
    `val_deep_ood`, `val_backtrack`).

Benchmark families (all valid propositional Horn theorems in `lcgrt.fragment.Theorem`,
elaborated and verified by real Lean 4.19.0 `lgym.exe` + `lcgrt/certify.py`):
  1. `mirror_deep`: 1 provable spine of depth D + `n_mirrors` (1 or 2) exact
     root-level mirror decoys whose subtrees are 100% locally isomorphic to the
     provable spine down to depth D-1 (only replacing the leaf fact with a dead
     atom), plus optional mid-spine cycle/short-dead decoys.
     -> Mathematically impossible for a shallow 4-layer flat network (`Flat-4L`)
        to resolve at depths D in [10, 14] in one forward pass (receptive field = 4).
  2. `shared_dead_spine`: provable spine of depth D where multiple spine levels
     have decoy rules pointing into a shared pool of 2 dead-end chains (`D1`, `D2`,
     each of length 2-3, locally isomorphic to the spine within 2 hops).
     -> Under 2-hop local leaf visibility (`val_backtrack`) and NO oracle dead-set
        features, a stateless model re-enters `D1`/`D2` repeatedly at every spine
        level, whereas a model with protected cross-step persistent carry learns
        from the first dead-end backtrack and avoids `D1`/`D2` on all later steps.
  3. `cycle_mirror`: provable spine of depth D with both a mirror decoy and
     ancestor-cycle decoys.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Iterable

from lcgrt import extract as E
from lcgrt import fragment as F

INF = F.INF


def _finalize_theorem(
    *,
    rng: random.Random,
    tid: str,
    family: str,
    depth: int,
    seed: int,
    n_atoms: int,
    facts: list[int],
    rules: list[list],
    rule_kinds: list[str],
    goal: list[int],
    extra_meta: dict | None = None,
) -> F.Theorem:
    """Alpha-rename atoms and randomly permute fact/rule order so IDs leak nothing."""
    perm = list(range(n_atoms))
    rng.shuffle(perm)
    r_order = list(range(len(rules)))
    rng.shuffle(r_order)
    f_order = list(range(len(facts)))
    rng.shuffle(f_order)

    rn = lambda a: perm[a]
    renamed_facts = [rn(facts[i]) for i in f_order]
    renamed_rules = [[[rn(p) for p in rules[i][0]], rn(rules[i][1])] for i in r_order]
    renamed_kinds = [rule_kinds[i] for i in r_order]
    renamed_goal = [rn(g) for g in goal]

    gen = {"rule_kind": renamed_kinds, "conj": len(renamed_goal) > 1}
    if extra_meta:
        gen.update(extra_meta)

    thm = F.Theorem(
        tid=tid,
        family=family,
        depth=depth,
        seed=seed,
        n_atoms=n_atoms,
        facts=renamed_facts,
        rules=renamed_rules,
        goal=renamed_goal,
        arity3=False,
        gen=gen,
    )
    sizes = F.reference_sizes(thm)
    if any(sizes[g] >= INF for g in thm.goal):
        raise AssertionError(f"{tid}: goal not provable")
    return thm


def generate_mirror_theorem(
    seed: int,
    depth: int,
    *,
    n_mirrors: int = 2,
    mid_decoys: int = 2,
    branch_side: bool = False,
    tid: str | None = None,
) -> F.Theorem:
    """Construct a theorem with an exact full-depth root mirror decoy(s).

    Every root mirror copies the provable spine structure identically (including
    any side-branches and mid-spine decorations at matching heights) so that the
    true root rule and each mirror root rule have identical WL-(depth-1) local
    neighborhoods. Only propagating from the leaves (`FACT` vs dead leaf) at
    radius >= depth separates them!
    """
    rng = random.Random(f"arm2-dev-v3|mirror|{seed}|{depth}|{n_mirrors}|{mid_decoys}|{branch_side}")
    n = 0
    rules: list[list] = []
    kinds: list[str] = []

    def new() -> int:
        nonlocal n
        n += 1
        return n - 1

    def add(pre: list[int], head: int, kind: str):
        rules.append([list(pre), head])
        kinds.append(kind)

    # Create 2-4 fact atoms (use 1 for the main leaf, others for side branches & distractors)
    n_facts = rng.randint(2, 4)
    facts = [new() for _ in range(n_facts)]
    leaf_fact = facts[0]
    aux_fact = facts[1]

    # Choose which spine levels have a binary side branch (if branch_side)
    side_levels = set()
    if branch_side and depth >= 3:
        side_levels.add(rng.randint(1, depth - 1))

    # Choose per-level symmetric short dead-decoy decoration counts (0, 1, or 2)
    # Applied identically on BOTH the true spine AND every mirror (preserving exact WL-(depth-1) isomorphism!).
    dec_counts: dict[int, int] = {}
    cand_levels = list(range(1, max(2, depth)))
    rng.shuffle(cand_levels)
    for lv in cand_levels[: min(mid_decoys, len(cand_levels))]:
        dec_counts[lv] = rng.choice([1, 1, 2])
    # Also allow an optional 2-step symmetric dead decoration on 1 level for topology richness
    dec_two_step = {rng.choice(cand_levels)} if (cand_levels and rng.random() < 0.5) else set()

    # Build true spine bottom-up: spine[0] = leaf_fact, spine[depth] = root_goal
    spine = [leaf_fact]
    for lv in range(1, depth + 1):
        a = new()
        pre = [spine[-1]]
        if lv in side_levels:
            side_a = new()
            add([aux_fact], side_a, "sol")
            pre.append(side_a)
            rng.shuffle(pre)
        add(pre, a, "sol")
        spine.append(a)
        if lv < depth:
            for _ in range(dec_counts.get(lv, 0)):
                d1 = new()
                add([d1], a, "decoy")
            if lv in dec_two_step:
                d1, d2 = new(), new()
                add([d1], d2, "decoy")
                add([d2], a, "decoy")

    root = spine[-1]

    # Build `n_mirrors` exact isomorphic root mirror chains of depth `depth`
    for m_idx in range(n_mirrors):
        dead_leaf = new()
        m_spine = [dead_leaf]
        for lv in range(1, depth):
            m_a = new()
            pre = [m_spine[-1]]
            if lv in side_levels:
                side_m = new()
                add([aux_fact], side_m, "decoy")
                pre.append(side_m)
                rng.shuffle(pre)
            add(pre, m_a, "decoy")
            m_spine.append(m_a)
            for _ in range(dec_counts.get(lv, 0)):
                d_m = new()
                add([d_m], m_a, "decoy")
            if lv in dec_two_step:
                d1, d2 = new(), new()
                add([d1], d2, "decoy")
                add([d2], m_a, "decoy")
        top_pre = [m_spine[-1]]
        if depth in side_levels:
            side_m = new()
            add([aux_fact], side_m, "decoy")
            top_pre.append(side_m)
            rng.shuffle(top_pre)
        add(top_pre, root, "decoy")

    # Random distractor subgraph over extra atoms & aux facts (compact 1-3 atoms for fast CPU attention)
    n_extra = rng.randint(1, 3)
    extra = [new() for _ in range(n_extra)]
    pool = facts[1:] + extra
    for e in extra:
        cands = [p for p in pool if p != e]
        if cands and rng.random() < 0.75:
            k_pre = min(len(cands), rng.choice((1, 1, 2)))
            add(rng.sample(cands, k=k_pre), e, "distractor")
    if extra and rng.random() < 0.7:
        h_e = rng.choice(extra)
        cands = [p for p in pool if p != h_e]
        if cands:
            add([rng.choice(cands)], h_e, "distractor")

    return _finalize_theorem(
        rng=rng,
        tid=tid or f"mirror_d{depth}_m{n_mirrors}_s{seed}",
        family="mirror-deep",
        depth=depth,
        seed=seed,
        n_atoms=n,
        facts=facts,
        rules=rules,
        rule_kinds=kinds,
        goal=[root],
        extra_meta={"n_mirrors": n_mirrors, "mid_decoys": mid_decoys, "branch_side": branch_side},
    )


def generate_symmetric_hub_theorem(
    seed: int,
    n_stages: int = 4,
    *,
    n_hubs: int = 5,
    hub_depth: int = 1,
    tid: str | None = None,
) -> F.Theorem:
    """Construct an exact S_{n_hubs}-automorphic multi-stage backtrack theorem.

    Structure:
      - `n_hubs` structurally identical hub chains `H_j <- ... <- L_j` of length `hub_depth`.
        Exactly ONE hub `H_true` has a Lean fact `(h_0 : L_true)`; the other `n_hubs - 1`
        hubs terminate in dead atoms `L_dead` (zero producers, not facts).
      - `n_stages` sequential stage goals `S_1, ..., S_{n_stages}` (`goal = [S_{n_stages}]`):
          S_1 has `n_hubs` rules `[H_j] -> S_1`;
          S_k (k >= 2) has `n_hubs` rules `[H_j, S_{k-1}] -> S_k` (H_j is first premise so
          Lean immediately tests H_j before moving to S_{k-1}!).
      - Under `obs_radius = 0` (leaf fact only visible when visiting L_true), there is an
        EXACT graph automorphism permuting `{H_0, ..., H_{n_hubs-1}}`: ZERO degree leak and
        ZERO local structural leak! Any stateless model (`Flat-4L`, `Reset-Loop-v3`,
        `Carry-Zeroed`) gets identical logits on all `n_hubs` choices at EVERY stage,
        re-entering dead hubs on all stages (~40% b2 ceiling for n_hubs=5, n_stages=4),
        whereas a model with protected cross-step carry discovers H_dead / H_true once on
        Stage 1 and solves Stages 2..n_stages with zero wasted expansions (100% b2 ceiling!).
    """
    rng = random.Random(f"arm2-dev-v3|symhub|{seed}|{n_stages}|{n_hubs}|{hub_depth}")
    n = 0
    rules: list[list] = []
    kinds: list[str] = []

    def new() -> int:
        nonlocal n
        n += 1
        return n - 1

    def add(pre: list[int], head: int, kind: str):
        rules.append([list(pre), head])
        kinds.append(kind)

    # Create n_hubs identical chains; hub 0 is true (later alpha-renamed & rule-shuffled!)
    hub_tops: list[int] = []
    hub_leaves: list[int] = []
    for h_idx in range(n_hubs):
        leaf = new()
        hub_leaves.append(leaf)
        cur = leaf
        for _ in range(hub_depth):
            nxt = new()
            add([cur], nxt, "sol" if h_idx == 0 else "decoy")
            cur = nxt
        hub_tops.append(cur)

    # Fact for hub 0's leaf, plus 1-2 disconnected aux facts for distractor diversity
    n_aux_facts = rng.randint(1, 2)
    aux_facts = [new() for _ in range(n_aux_facts)]
    facts = [hub_leaves[0]] + aux_facts

    # Sequential stages S_1 .. S_{n_stages}
    stages: list[int] = []
    for st in range(n_stages):
        s_atom = new()
        for h_idx, h_top in enumerate(hub_tops):
            pre = [h_top] if st == 0 else [h_top, stages[-1]]
            add(pre, s_atom, "sol" if h_idx == 0 else "decoy")
        stages.append(s_atom)
    root = stages[-1]

    # Disconnected distractor subgraph over aux_facts + 2-5 extra atoms (never touches hubs or stages,
    # preserving EXACT S_{n_hubs} automorphism while ensuring 100% unique canonical WL hashes!)
    n_extra = rng.randint(2, 5)
    extra = [new() for _ in range(n_extra)]
    pool = aux_facts + extra
    for e in extra:
        cands = [p for p in pool if p != e]
        if cands and rng.random() < 0.8:
            k_pre = min(len(cands), rng.choice((1, 1, 2)))
            add(rng.sample(cands, k=k_pre), e, "distractor")
    for _ in range(rng.randint(1, 3)):
        h_e = rng.choice(extra)
        cands = [p for p in pool if p != h_e]
        if cands:
            add([rng.choice(cands)], h_e, "distractor")

    return _finalize_theorem(
        rng=rng,
        tid=tid or f"symhub_st{n_stages}_h{n_hubs}_s{seed}",
        family="sym-hub",
        depth=n_stages,
        seed=seed,
        n_atoms=n,
        facts=facts,
        rules=rules,
        rule_kinds=kinds,
        goal=[root],
        extra_meta={"n_stages": n_stages, "n_hubs": n_hubs, "hub_depth": hub_depth},
    )


def generate_shared_dead_theorem(
    seed: int,
    depth: int,
    *,
    n_shared_pools: int = 2,
    pool_chain_len: int = 2,
    add_cycle: bool = True,
    tid: str | None = None,
) -> F.Theorem:
    """Construct a multi-step backtrack theorem with shared dead-end subgraphs.

    Every spine atom at levels 2..depth gets:
      - 1 provable solution rule (`spine[lv-1] -> spine[lv]`), AND
      - `n_shared_pools` decoy rules leading via a 1-hop wrapper (or direct edge)
        into shared dead-end chains `D_0, D_1, ...` of length `pool_chain_len`.
    Optionally adds an ancestor-cycle decoy on lower spine nodes.

    Under partial observability (leaf facts hidden beyond 2 hops) and NO oracle
    `F_FAILED` feature, the agent cannot tell on Step 1 which branch is provable.
    Once it explores `D_j` and hits the dead leaf, a model with cross-step memory
    remembers `D_j` is dead and avoids `D_j` at ALL subsequent spine levels!
    """
    rng = random.Random(f"arm2-dev-v3|shared|{seed}|{depth}|{n_shared_pools}|{pool_chain_len}|{add_cycle}")
    n = 0
    rules: list[list] = []
    kinds: list[str] = []

    def new() -> int:
        nonlocal n
        n += 1
        return n - 1

    def add(pre: list[int], head: int, kind: str):
        rules.append([list(pre), head])
        kinds.append(kind)

    n_facts = rng.randint(2, 4)
    facts = [new() for _ in range(n_facts)]
    leaf_fact = facts[0]

    # Provable spine of depth `depth`
    spine = [leaf_fact]
    for _ in range(depth):
        a = new()
        add([spine[-1]], a, "sol")
        spine.append(a)
    root = spine[-1]

    # Shared dead-end chains D_0 .. D_{n_shared_pools - 1}, each of length pool_chain_len
    # (allow slight variation +/-1 on secondary pool for topology diversity while keeping >= 2 steps)
    pool_tops: list[int] = []
    pool_leaves: list[int] = []
    for p_idx in range(n_shared_pools):
        dead_leaf = new()
        pool_leaves.append(dead_leaf)
        cur = dead_leaf
        plen = pool_chain_len + (rng.randint(0, 1) if p_idx > 0 else 0)
        for _ in range(plen):
            nxt = new()
            add([cur], nxt, "decoy")
            cur = nxt
        pool_tops.append(cur)

    # Attach decoy rules from EVERY spine node lv >= 2 into each shared pool top
    for lv in range(2, depth + 1):
        a = spine[lv]
        for pt in pool_tops:
            add([pt], a, "decoy")
        if add_cycle and lv < depth and rng.random() < 0.4:
            anc = rng.choice(spine[lv + 1 :])
            cyc_mid = new()
            add([anc], cyc_mid, "decoy")
            add([cyc_mid], a, "decoy")

    # Optional decoy at lv=1
    if depth >= 2 and rng.random() < 0.6:
        add([rng.choice(pool_tops)], spine[1], "decoy")

    # Random distractor subgraph over extra atoms & aux facts (compact 1-3 atoms)
    n_extra = rng.randint(1, 3)
    extra = [new() for _ in range(n_extra)]
    pool = facts[1:] + extra
    for e in extra:
        cands = [p for p in pool if p != e]
        if cands and rng.random() < 0.75:
            k_pre = min(len(cands), rng.choice((1, 1, 2)))
            add(rng.sample(cands, k=k_pre), e, "distractor")
    if extra and rng.random() < 0.7:
        h_e = rng.choice(extra)
        cands = [p for p in pool if p != h_e]
        if cands:
            add([rng.choice(cands)], h_e, "distractor")

    return _finalize_theorem(
        rng=rng,
        tid=tid or f"shared_d{depth}_p{n_shared_pools}_s{seed}",
        family="shared-dead",
        depth=depth,
        seed=seed,
        n_atoms=n,
        facts=facts,
        rules=rules,
        rule_kinds=kinds,
        goal=[root],
        extra_meta={
            "n_shared_pools": n_shared_pools,
            "pool_chain_len": pool_chain_len,
            "add_cycle": add_cycle,
        },
    )


def theorem_to_exact_record(thm: F.Theorem) -> dict:
    """Build exact AND-OR transition record directly from a Theorem (matches `extract.explore`).

    Used for fast training data construction; all eval splits are additionally
    explored/verified by real Lean 4.19.0 `lgym.exe` (`explore_with_lean`).
    """
    atoms = [f"P{i}" for i in range(thm.n_atoms)]
    facts = [[f"h{i}", f"P{a}"] for i, a in enumerate(thm.facts)]
    rules = [[f"r{i}", [f"P{p}" for p in pre], f"P{h}"] for i, (pre, h) in enumerate(thm.rules)]
    ctx = {"atoms": atoms, "facts": facts, "rules": rules}
    root = f"P{thm.goal[0]}" if len(thm.goal) == 1 else "and(" + ",".join(f"P{g}" for g in thm.goal) + ")"

    table: dict[str, dict[str, list[str]]] = {}
    if len(thm.goal) > 1:
        table[root] = {"constructor": [f"P{g}" for g in thm.goal]}
    for a in range(thm.n_atoms):
        k = f"P{a}"
        row: dict[str, list[str]] = {}
        for i, fa in enumerate(thm.facts):
            if fa == a:
                row[f"apply h{i}"] = []
        for i, (pre, h) in enumerate(thm.rules):
            if h == a:
                row[f"apply r{i}"] = [f"P{p}" for p in pre]
        table[k] = row

    size = E.solve(table)
    script = E.optimal_script(table, size, root)

    # Replay shortest proof to construct path
    path = []
    goals = [root]
    for tac in script:
        path.append({"goals": list(goals), "tactic": tac})
        main = goals[0]
        goals = list(table[main][tac]) + goals[1:]
    assert not goals, f"{thm.tid}: exact replay left open goals"

    return {
        "tid": thm.tid,
        "family": thm.family,
        "depth": thm.depth,
        "seed": thm.seed,
        "arity3": thm.arity3,
        "conj": len(thm.goal) > 1,
        "statement": F.statement(thm),
        "stmt_sha256": F.stmt_sha(thm),
        "canonical_hash": F.canonical_hash(thm),
        "context": ctx,
        "root": root,
        "table": table,
        "size": {k: (v if v < INF else None) for k, v in size.items()},
        "proof": {"script": script, "size": len(script)},
        "path": path,
        "gen": thm.gen,
        "lean_verified": False,
    }


def verify_records_with_lean(repl, thms: list[F.Theorem], recs: list[dict], *, full_explore: bool = True) -> dict:
    """Verify theorem records against real Lean 4.19.0 `lgym.exe`.

    If `full_explore=True`, runs full `lcgrt.extract.explore(repl, thm)` and replaces
    each record's transition table & proof with Lean's authoritative output.
    If `full_explore=False`, runs `repl.init` + context check + replays shortest proof
    through `repl.run` + `repl.kernel` (axiom-free check).
    """
    n_ok = 0
    calls_before = repl.calls
    sec_before = repl.seconds
    out_recs = []
    for thm, rec in zip(thms, recs):
        if full_explore:
            lean_rec = E.explore(repl, thm, check_agreement=False)
            lean_rec["lean_verified"] = True
            out_recs.append(lean_rec)
            n_ok += 1
        else:
            repl.reset()
            root = repl.init(F.statement(thm))
            rg = root["goals"]
            ctx = E.parse_context(repl.contexts[rg[0]["ctx"]])
            E.check_context(thm, ctx)
            sid = root["sid"]
            for tac in rec["proof"]["script"]:
                r = repl.run(sid, tac)
                if not r["ok"]:
                    raise RuntimeError(f"Lean replay failed on {thm.tid} tac={tac}: {r}")
                sid = r["state"]["sid"]
            kern = repl.kernel(sid)
            if not kern["ok"] or kern["axioms"]:
                raise RuntimeError(f"Lean kernel rejected {thm.tid}: {kern}")
            rec["lean_verified"] = True
            out_recs.append(rec)
            n_ok += 1
    return {
        "records": out_recs,
        "verified": n_ok,
        "lean_version": repl.version,
        "lean_calls": repl.calls - calls_before,
        "lean_seconds": round(repl.seconds - sec_before, 3),
    }


@dataclass
class Arm2Benchmark:
    seed: int
    splits: dict[str, list[F.Theorem]]
    records: dict[str, list[dict]]
    hashes: dict[str, set[str]]

    def summary(self) -> dict:
        out = {"seed": self.seed, "splits": {}}
        all_h: set[str] = set()
        total = 0
        for name, thms in self.splits.items():
            recs = self.records[name]
            depths = sorted({t.depth for t in thms})
            fams: dict[str, int] = {}
            for t in thms:
                fams[t.family] = fams.get(t.family, 0) + 1
            mean_atoms = sum(t.n_atoms for t in thms) / max(1, len(thms))
            mean_rules = sum(len(t.rules) for t in thms) / max(1, len(thms))
            mean_proof = sum(r["proof"]["size"] for r in recs) / max(1, len(recs))
            out["splits"][name] = {
                "count": len(thms),
                "depths": depths,
                "families": fams,
                "mean_atoms": round(mean_atoms, 1),
                "mean_rules": round(mean_rules, 1),
                "mean_shortest_proof": round(mean_proof, 2),
                "unique_wl_hashes": len(self.hashes[name]),
                "lean_verified": sum(1 for r in recs if r.get("lean_verified")),
            }
            all_h |= self.hashes[name]
            total += len(thms)
        out["total_theorems"] = total
        out["total_unique_wl_hashes"] = len(all_h)
        out["strictly_disjoint"] = (len(all_h) == total)
        return out


def build_benchmark(base_seed: int = 20261217) -> Arm2Benchmark:
    """Generate all fresh dev-only splits with strict global WL-hash deduplication."""
    seen_hashes: set[str] = set()
    splits: dict[str, list[F.Theorem]] = {}
    records: dict[str, list[dict]] = {}
    hashes: dict[str, set[str]] = {}

    def collect(split_name: str, target_n: int, make_fn):
        thms: list[F.Theorem] = []
        recs: list[dict] = []
        hs: set[str] = set()
        attempt = 0
        while len(thms) < target_n:
            attempt += 1
            if attempt > target_n * 40:
                raise RuntimeError(f"Could not collect {target_n} unique theorems for {split_name} (got {len(thms)})")
            thm = make_fn(len(thms), attempt)
            h = F.canonical_hash(thm)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            hs.add(h)
            thms.append(thm)
            recs.append(theorem_to_exact_record(thm))
        splits[split_name] = thms
        records[split_name] = recs
        hashes[split_name] = hs

    # 1. train_dev: 160 theorems (96 mirror-deep depths 3-6 + 64 symmetric-hub backtrack theorems)
    def make_train(idx: int, att: int) -> F.Theorem:
        s = base_seed + 10_000 + att * 13 + idx
        if idx < 96:
            d = 3 + (idx % 4)  # depths 3, 4, 5, 6 (24 each)
            n_m = 2 if (att % 2 == 0) else 1
            return generate_mirror_theorem(
                s, d, n_mirrors=n_m, mid_decoys=1,
                branch_side=(att % 4 == 0), tid=f"trdev_m_{idx:03d}_d{d}"
            )
        else:
            st = 3 + (idx % 2)  # 3 or 4 stages
            nh = 4 + (att % 2)  # 4 or 5 symmetric hubs
            return generate_symmetric_hub_theorem(
                s, n_stages=st, n_hubs=nh, hub_depth=1, tid=f"trdev_h_{idx:03d}_st{st}"
            )

    collect("train_dev", 160, make_train)

    # 2. val_id: 32 disjoint theorems (20 mirror-deep depths 4-6 + 12 symmetric-hub full-obs)
    def make_val_id(idx: int, att: int) -> F.Theorem:
        s = base_seed + 20_000 + att * 17 + idx
        if idx < 20:
            d = 4 + (idx % 3)  # depths 4, 5, 6
            return generate_mirror_theorem(
                s, d, n_mirrors=2, mid_decoys=1 + (att % 2),
                branch_side=(att % 3 == 0), tid=f"valid_m_{idx:03d}_d{d}"
            )
        else:
            st = 3 + (idx % 2)
            return generate_symmetric_hub_theorem(
                s, n_stages=st, n_hubs=4, hub_depth=1, tid=f"valid_h_{idx:03d}_st{st}"
            )

    collect("val_id", 32, make_val_id)

    # 3. val_deep_ood: 40 disjoint DEEP mirror-decoy theorems at depths 10-14 (8 per depth)
    #    2 exact full-depth root mirrors -> Flat-4L (receptive field 4) is mathematically blind!
    def make_val_deep(idx: int, att: int) -> F.Theorem:
        s = base_seed + 30_000 + att * 19 + idx
        d = 10 + (idx % 5)  # depths 10, 11, 12, 13, 14 (8 each)
        return generate_mirror_theorem(
            s, d, n_mirrors=2, mid_decoys=1 + (att % 3),
            branch_side=(att % 4 == 0), tid=f"vdeep_m_{idx:03d}_d{d}"
        )

    collect("val_deep_ood", 40, make_val_deep)

    # 4. val_backtrack: 40 disjoint exact S_5-automorphic symmetric-hub theorems (4 stages, 5 hubs)
    #    Evaluated under `obs_radius = 0` (leaf fact only visible when visiting leaf) with NO oracle
    #    `F_FAILED`: stateless models are provably blind on Stages 2-4 (~40% b2 ceiling, 20% stage acc),
    #    whereas protected carry remembers dead/true hubs across stages (100% b2 ceiling!).
    def make_val_bt(idx: int, att: int) -> F.Theorem:
        s = base_seed + 40_000 + att * 23 + idx
        return generate_symmetric_hub_theorem(
            s, n_stages=4, n_hubs=5, hub_depth=1, tid=f"vbt_h_{idx:03d}_st4"
        )

    collect("val_backtrack", 40, make_val_bt)

    # 5. train_cgrt_hard: 36 disjoint harder dev-train theorems at depths 7-10
    #    Used ONLY to collect imperfect multi-context search traces for CGRT v3 branch scorer
    #    (guaranteeing non-trivial AUC < 1.0) and steering vector calibration!
    def make_cgrt_hard(idx: int, att: int) -> F.Theorem:
        s = base_seed + 50_000 + att * 29 + idx
        d = 7 + (idx % 4)  # depths 7, 8, 9, 10
        return generate_mirror_theorem(
            s, d, n_mirrors=2, mid_decoys=1 + (att % 3),
            branch_side=(att % 3 == 0), tid=f"cgrth_m_{idx:03d}_d{d}"
        )

    collect("train_cgrt_hard", 36, make_cgrt_hard)

    # 6. adapt_deep: 16 disjoint deep mirror theorems at depths 10-12
    #    Used ONLY to collect failed deep states `X_new` for BPD null-space & visit-decoupled edits,
    #    so `val_deep_ood` remains 100% unseen!
    def make_adapt_deep(idx: int, att: int) -> F.Theorem:
        s = base_seed + 60_000 + att * 31 + idx
        d = 10 + (idx % 3)  # depths 10, 11, 12
        return generate_mirror_theorem(
            s, d, n_mirrors=2, mid_decoys=1 + (att % 3),
            branch_side=(att % 3 == 0), tid=f"addeep_m_{idx:03d}_d{d}"
        )

    collect("adapt_deep", 16, make_adapt_deep)

    return Arm2Benchmark(seed=base_seed, splits=splits, records=records, hashes=hashes)
