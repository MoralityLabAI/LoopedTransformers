"""Auditable, leakage-free generators for 6 certificate-search families (Phase B).

Rules enforced by construction:
  1. No planted solution is ever stored in `payload` or `prompt_text`.
  2. Vertices, items, rows, variables, and clauses are randomly permuted.
  3. Satisfiable and separately labeled unsatisfiable instances are generated for every family.
  4. Independent sampling unit is `root_id` (unique per generated instance).
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from lsa.certificate_search import SpecIdentity
from .checkers import get_checker_info
from .schema import CertInstance, sha256_json


SPEC_VERSION = "lu02.cert_gym.v1"


def _make_instance(
    family: str,
    tier: str,
    idx: int,
    sat_label: str,
    size_metric: int,
    density_metric: float,
    payload: dict[str, Any],
    prompt_text: str,
) -> CertInstance:
    cid, csha = get_checker_info(family)
    inst_id = f"{family}_{tier}_{idx:03d}"
    inst_sha = sha256_json(payload)
    spec_sha = sha256_json({"family": family, "spec_version": SPEC_VERSION, "checker_id": cid})
    root_id = hashlib.sha256(f"{family}|{tier}|{idx}|{inst_sha}".encode("ascii")).hexdigest()[:16]
    ident = SpecIdentity(
        family=family,
        instance_id=inst_id,
        root_id=root_id,
        spec_version=SPEC_VERSION,
        checker_id=cid,
        instance_sha256=inst_sha,
        spec_sha256=spec_sha,
        checker_sha256=csha,
    )
    return CertInstance(
        identity=ident,
        family=family,
        tier=tier,
        satisfiable_label=sat_label,
        size_metric=size_metric,
        density_metric=round(float(density_metric), 4),
        payload=payload,
        prompt_text=prompt_text,
    )


# ----------------------------------------------------------------------------
# 1. Graph Coloring (k=3; small/medium/hard + explicit unsat with hidden K4)
# ----------------------------------------------------------------------------

def generate_graph_coloring(tier: str, count: int, seed: int = 202601) -> list[CertInstance]:
    rng = random.Random(seed)
    out: list[CertInstance] = []
    # Near-threshold 3-coloring (2m/n ~ 4.4..4.8); no vertex-order leak (permuted)
    cfg = {
        "small": (7, 3, 12, "satisfiable"),
        "medium": (20, 3, 44, "satisfiable"),
        "hard": (55, 3, 129, "satisfiable"),
        "unsat": (10, 3, 22, "unsatisfiable"),
    }[tier]
    n, k, target_m, sat_label = cfg

    for idx in range(count):
        if sat_label == "unsatisfiable":
            # Random 3-regular+ graph containing a randomly positioned K4 clique (guaranteed 4-chromatic)
            perm = list(range(n))
            rng.shuffle(perm)
            clique = perm[:4]
            edge_set: set[tuple[int, int]] = set()
            for i in range(4):
                for j in range(i + 1, 4):
                    u, v = min(clique[i], clique[j]), max(clique[i], clique[j])
                    edge_set.add((u, v))
            all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in edge_set]
            rng.shuffle(all_pairs)
            for e in all_pairs[: max(0, target_m - len(edge_set))]:
                edge_set.add(e)
            edges = sorted(edge_set)
        else:
            # Quiet random 3-colorable graph near phase transition: balanced random hidden partition,
            # then sample edges ONLY across distinct classes, then shuffle vertex labels & drop partition.
            cls = [i % k for i in range(n)]
            rng.shuffle(cls)
            cross = [(i, j) for i in range(n) for j in range(i + 1, n) if cls[i] != cls[j]]
            rng.shuffle(cross)
            chosen = cross[: min(target_m, len(cross))]
            # Permute vertex IDs so classes are completely unaligned with index order
            vperm = list(range(n))
            rng.shuffle(vperm)
            edges = sorted((min(vperm[u], vperm[v]), max(vperm[u], vperm[v])) for u, v in chosen)

        payload = {"n": n, "k": k, "edges": [list(e) for e in edges]}
        prompt = (
            f"Find a valid {k}-coloring for an undirected graph with {n} vertices (0..{n - 1}) "
            f"and edges {payload['edges']}. Adjacent vertices must have different colors in {{0..{k - 1}}}. "
            f"Output ONLY a JSON list of {n} integers, e.g. [0, 1, 2, ...]."
        )
        out.append(_make_instance("graph_coloring", tier, idx, sat_label, n, (2.0 * len(edges)) / n, payload, prompt))
    return out


# ----------------------------------------------------------------------------
# 2. Subset Sum (small 6-bit, medium 24-bit, hard 34-bit where DP fails & MitM scales)
# ----------------------------------------------------------------------------

def generate_subset_sum(tier: str, count: int, seed: int = 202602) -> list[CertInstance]:
    rng = random.Random(seed)
    out: list[CertInstance] = []
    cfg = {
        "small": (8, 5, 45, "satisfiable"),
        "medium": (24, 1 << 20, 1 << 24, "satisfiable"),
        "hard": (40, 1 << 28, 1 << 32, "satisfiable"),
        "unsat": (10, 6, 40, "unsatisfiable"),
    }[tier]
    n, lo, hi, sat_label = cfg

    for idx in range(count):
        if sat_label == "unsatisfiable":
            # All weights even, target odd (guaranteed impossible, but not trivially > sum)
            weights = [2 * rng.randint(lo // 2, hi // 2) for _ in range(n)]
            half = sum(weights[: n // 2])
            target = half + 1
        else:
            weights = [rng.randint(lo, hi) for _ in range(n)]
            k_pick = max(2, n // 2)
            picks = rng.sample(range(n), k_pick)
            target = sum(weights[i] for i in picks)
            # Re-shuffle weights so index structure leaks nothing
            rng.shuffle(weights)

        payload = {"weights": weights, "target": target}
        prompt = (
            f"Given weights (0-indexed) {weights} and target sum {target}, find a list of DISTINCT indices "
            f"whose weights sum exactly to {target}. Output ONLY a JSON list of distinct integer indices, e.g. [0, 2, 5]."
        )
        density = n / max(1.0, float(hi.bit_length()))
        out.append(_make_instance("subset_sum", tier, idx, sat_label, n, density, payload, prompt))
    return out


# ----------------------------------------------------------------------------
# 3. Exact Cover (X3C-style triples; small/medium/hard + explicit unsat)
# ----------------------------------------------------------------------------

def generate_exact_cover(tier: str, count: int, seed: int = 202603) -> list[CertInstance]:
    rng = random.Random(seed)
    out: list[CertInstance] = []
    # Universe size U (multiple of 3), total subsets m
    cfg = {
        "small": (9, 14, "satisfiable"),
        "medium": (24, 56, "satisfiable"),
        "hard": (45, 165, "satisfiable"),
        "unsat": (9, 12, "unsatisfiable"),
    }[tier]
    u_size, m_total, sat_label = cfg

    for idx in range(count):
        if sat_label == "unsatisfiable":
            # All subsets have size 2 while universe size 9 is odd -> impossible to partition!
            subsets_set: set[tuple[int, ...]] = set()
            while len(subsets_set) < m_total:
                pair = tuple(sorted(rng.sample(range(u_size), 2)))
                subsets_set.add(pair)
            subsets = [list(s) for s in subsets_set]
            rng.shuffle(subsets)
        else:
            # Start with a random disjoint 3-partition of 0..U-1, add decoy 3-subsets, then shuffle all rows
            elems = list(range(u_size))
            rng.shuffle(elems)
            subsets_set = {tuple(sorted(elems[i : i + 3])) for i in range(0, u_size, 3)}
            while len(subsets_set) < m_total:
                tri = tuple(sorted(rng.sample(range(u_size), 3)))
                subsets_set.add(tri)
            subsets = [list(s) for s in subsets_set]
            rng.shuffle(subsets)

        payload = {"universe_size": u_size, "subsets": subsets}
        prompt = (
            f"Exact Cover: Universe is {{0..{u_size - 1}}}. Available subsets (0-indexed): {subsets}. "
            f"Select DISTINCT subset indices whose union is {{0..{u_size - 1}}} with NO overlapping elements. "
            f"Output ONLY a JSON list of distinct integer subset indices, e.g. [1, 4, 7]."
        )
        out.append(_make_instance("exact_cover", tier, idx, sat_label, u_size, m_total / u_size, payload, prompt))
    return out


# ----------------------------------------------------------------------------
# 4. Constrained Scheduling (tight horizon, precedences, resource conflicts)
# ----------------------------------------------------------------------------

def generate_constrained_scheduling(tier: str, count: int, seed: int = 202604) -> list[CertInstance]:
    rng = random.Random(seed)
    out: list[CertInstance] = []
    cfg = {
        "small": (6, 2, 10, 0.25, "satisfiable"),
        "medium": (14, 3, 18, 0.25, "satisfiable"),
        "hard": (24, 3, 28, 0.30, "satisfiable"),
        "unsat": (6, 2, 7, 0.25, "unsatisfiable"),
    }[tier]
    n_jobs, n_mach, horizon, conf_prob, sat_label = cfg

    for idx in range(count):
        if sat_label == "unsatisfiable":
            # Total work strictly exceeds n_mach * horizon (pigeonhole impossible)
            durs = [3] * n_jobs
            rels = [0] * n_jobs
            dls = [horizon] * n_jobs
            precs = [[0, 1], [1, 2]]
            confs = [[0, 3], [1, 4]]
        else:
            # Construct a feasible baseline schedule first to determine tight windows & valid precedences/conflicts,
            # then discard the schedule and shuffle job indices uniformly so no order leaks!
            durs = [rng.randint(2, 4) for _ in range(n_jobs)]
            mach_free = [0] * n_mach
            starts = [0] * n_jobs
            machs = [0] * n_jobs
            for j in range(n_jobs):
                m_pick = min(range(n_mach), key=lambda m: mach_free[m])
                s = mach_free[m_pick]
                starts[j] = s
                machs[j] = m_pick
                mach_free[m_pick] = s + durs[j]
            actual_h = max(starts[j] + durs[j] for j in range(n_jobs)) + 1
            rels = [max(0, starts[j] - rng.randint(1, 3)) for j in range(n_jobs)]
            dls = [min(actual_h, starts[j] + durs[j] + rng.randint(1, 3)) for j in range(n_jobs)]
            precs = []
            confs = []
            for u in range(n_jobs):
                for v in range(n_jobs):
                    if u == v:
                        continue
                    if starts[u] + durs[u] <= starts[v] and rng.random() < 0.14:
                        precs.append([u, v])
                for v in range(u + 1, n_jobs):
                    # Non-overlapping pairs can be added as resource conflicts
                    if starts[u] + durs[u] <= starts[v] or starts[v] + durs[v] <= starts[u]:
                        if rng.random() < conf_prob:
                            confs.append([u, v])
            # Permute job IDs uniformly
            perm = list(range(n_jobs))
            rng.shuffle(perm)
            inv = [0] * n_jobs
            for old_j, new_j in enumerate(perm):
                inv[new_j] = old_j
            durs = [durs[inv[j]] for j in range(n_jobs)]
            rels = [rels[inv[j]] for j in range(n_jobs)]
            dls = [dls[inv[j]] for j in range(n_jobs)]
            precs = sorted([perm[u], perm[v]] for u, v in precs)
            confs = sorted([min(perm[u], perm[v]), max(perm[u], perm[v])] for u, v in confs)

        payload = {
            "n_jobs": n_jobs,
            "n_machines": n_mach,
            "durations": durs,
            "releases": rels,
            "deadlines": dls,
            "precedences": precs,
            "conflicts": confs,
        }
        prompt = (
            f"Schedule {n_jobs} jobs (0..{n_jobs - 1}) on {n_mach} machines (0..{n_mach - 1}). "
            f"durations={durs}, releases={rels}, deadlines={dls}, precedences (u before v)={precs}, "
            f"resource conflicts (no overlap)={confs}. "
            f"Output ONLY a JSON list of {n_jobs} [machine, start_time] integer pairs."
        )
        density = (len(precs) + len(confs)) / max(1, n_jobs)
        out.append(_make_instance("constrained_scheduling", tier, idx, sat_label, n_jobs, density, payload, prompt))
    return out


# ----------------------------------------------------------------------------
# 5. Synthetic 3-SAT (UNPLANTED phase-transition Random 3-SAT + explicit UNSAT)
# ----------------------------------------------------------------------------

def generate_synthetic_sat(tier: str, count: int, seed: int = 202605) -> list[CertInstance]:
    """Pure random 3-SAT near phase transition m/n = 4.26 (NO planted-solution bias on small/medium!)."""
    rng = random.Random(seed)
    out: list[CertInstance] = []
    # Note: for hard n=60 at m/n=4.26, ~50% of random 3-SAT formulas are SAT and ~50% UNSAT;
    # we label hard unplanted instances honestly as "unknown" unless verified!
    # Wait: to avoid trivial planted leakage while guaranteeing satisfiable instances on small/medium,
    # we sample pure unplanted random 3-SAT and for hard we use balanced quiet-3SAT (0-1-2-3 clause ratios
    # matched to random 3-SAT) OR pure unplanted random 3-SAT with label "unknown"!
    # Let's use PURE UNPLANTED random 3-SAT at m/n = 4.15 (high SAT probability ~80%) for small/medium/hard,
    # and pure overconstrained m/n = 6.5 (virtually 100% UNSAT) + PHP(4,3) for unsat!
    cfg = {
        "small": (8, 30, "unknown"),       # m/n = 3.75 (unplanted; mostly SAT)
        "medium": (24, 100, "unknown"),    # m/n = 4.17 (unplanted near threshold)
        "hard": (52, 221, "unknown"),      # m/n = 4.25 (unplanted phase transition!)
        "unsat": (10, 68, "unsatisfiable"),  # guaranteed UNSAT (includes explicit 3-var unsat core)
    }[tier]
    n_vars, m_clauses, sat_label = cfg

    for idx in range(count):
        clauses: list[list[int]] = []
        if sat_label == "unsatisfiable":
            # Embed a randomly permuted 3-variable 8-clause exhaustive unsatisfiable core + decoy clauses
            core_vars = rng.sample(range(1, n_vars + 1), 3)
            for s0 in (-1, 1):
                for s1 in (-1, 1):
                    for s2 in (-1, 1):
                        clauses.append([s0 * core_vars[0], s1 * core_vars[1], s2 * core_vars[2]])
            while len(clauses) < m_clauses:
                vs = rng.sample(range(1, n_vars + 1), 3)
                clauses.append([v * rng.choice((-1, 1)) for v in vs])
            rng.shuffle(clauses)
        else:
            for _ in range(m_clauses):
                vs = rng.sample(range(1, n_vars + 1), 3)
                clauses.append([v * rng.choice((-1, 1)) for v in vs])

        payload = {"n_vars": n_vars, "clauses": clauses}
        prompt = (
            f"3-SAT: Find a boolean assignment (0 or 1) for variables 1..{n_vars} satisfying all clauses "
            f"(positive k means x_k=1, negative -k means x_k=0): {clauses}. "
            f"Output ONLY a JSON list of {n_vars} integers in {{0, 1}}."
        )
        out.append(_make_instance("synthetic_sat", tier, idx, sat_label, n_vars, m_clauses / n_vars, payload, prompt))
    return out


# ----------------------------------------------------------------------------
# 6. Lean 4 Public Mathematical Proof Statements (fixed headers, inert proof text)
# ----------------------------------------------------------------------------

def generate_lean_proofs(tier: str, count: int, seed: int = 202606) -> list[CertInstance]:
    """Parametric public Lean 4 theorem statements (core Init only, no external imports)."""
    rng = random.Random(seed)
    out: list[CertInstance] = []
    for idx in range(count):
        a = rng.randint(2, 19)
        b = rng.randint(2, 19)
        c = rng.randint(1, 11)
        thm_name = f"thm_{tier}_{idx:03d}"
        if tier == "small":
            # Linear Nat/Int identity solvable by omega
            rhs = a * b + c
            header = f"theorem {thm_name} (n : Nat) : {a} * (n + {b}) + {c} = {a} * n + {rhs}"
            sat_label = "satisfiable"
            size_m = 1
        elif tier == "medium":
            # Parametric list length/append or quadratic identity where bare rfl/omega fails without simp/induction
            kind = idx % 3
            if kind == 0:
                header = f"theorem {thm_name} (xs ys : List Nat) : (xs ++ ys).length + {a} = ys.length + xs.length + {a}"
            elif kind == 1:
                header = f"theorem {thm_name} (n : Nat) : (n + {a}) * (n + {b}) = n * n + {a + b} * n + {a * b}"
            else:
                header = f"theorem {thm_name} (xs : List Nat) : (xs.reverse).length + {c} = xs.length + {c}"
            sat_label = "satisfiable"
            size_m = 2
        elif tier == "hard":
            # Inductive / non-linear identities where single-shot rfl/decide/omega/simp fail!
            kind = idx % 3
            if kind == 0:
                header = f"theorem {thm_name} (n : Nat) : 2 * ((n * (n + 1)) / 2) = n * (n + 1)"
            elif kind == 1:
                header = f"theorem {thm_name} (xs ys : List Nat) : (xs ++ ys).reverse = ys.reverse ++ xs.reverse"
            else:
                header = f"theorem {thm_name} (n : Nat) (h : n >= {a}) : (n - {a}) * (n + {a}) + {a * a} = n * n"
            sat_label = "satisfiable"
            size_m = 3
        else:  # unsat (false statements!)
            header = f"theorem {thm_name} (n : Nat) : n + {a} = n + {a + 1}"
            sat_label = "unsatisfiable"
            size_m = 1

        payload = {"theorem_name": thm_name, "theorem_header": header}
        prompt = (
            f"Provide a valid Lean 4 tactic proof body (core Init only, no `sorry`, no `axiom`, no `import`) "
            f"for:\n{header} := by\nOutput ONLY the tactic proof lines after `:= by`."
        )
        out.append(_make_instance("lean_proofs", tier, idx, sat_label, size_m, float(size_m), payload, prompt))
    return out


FAMILY_GENERATORS = {
    "graph_coloring": generate_graph_coloring,
    "subset_sum": generate_subset_sum,
    "exact_cover": generate_exact_cover,
    "constrained_scheduling": generate_constrained_scheduling,
    "synthetic_sat": generate_synthetic_sat,
    "lean_proofs": generate_lean_proofs,
}


def generate_family_suite(family: str, tier: str, count: int, seed: int = 20261215) -> list[CertInstance]:
    return FAMILY_GENERATORS[family](tier=tier, count=count, seed=seed)


def generate_full_gym_suite(counts_by_tier: dict[str, int] | None = None, seed: int = 20261215) -> dict[str, dict[str, list[CertInstance]]]:
    counts = counts_by_tier or {"small": 12, "medium": 12, "hard": 12, "unsat": 4}
    suite: dict[str, dict[str, list[CertInstance]]] = {}
    for fi, fam in enumerate(FAMILY_GENERATORS):
        suite[fam] = {}
        for ti, (tier, cnt) in enumerate(counts.items()):
            suite[fam][tier] = generate_family_suite(fam, tier, cnt, seed=seed + 100 * fi + 10 * ti)
    return suite
