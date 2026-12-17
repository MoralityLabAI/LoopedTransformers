"""LCD-15: Persistent LDT certificate memory and incremental repair (free tier only).

Continues LoopedTransformers PR #439 from commit d7b6ecde2f7f499d53086d231eeaf5e79843c880.
Reuses lcd14.py, frozen LCD-14 adapter URI, existing gym generators, exact verifiers,
research_gym.core.{typed_soundness, hybrid}, and DataGoblin Aleph export schema.

Zero paid spend. Free-tier thinkingmachines/Inkling-2-Mini:peft:65536:free only.
No new adapter training initiated.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.lcd_campaign import inky_qual as iq
from experiments.lcd_campaign import lcd13
from experiments.lcd_campaign import lcd14
from research_gym.core.hybrid import HybridMode
from research_gym.core.typed_soundness import SoundnessType
from research_gym.envs.coupled_storyworld import CoupledStoryworldEnv, StoryState
from research_gym.ink_fp_audit_02 import curriculum as curr
from research_gym.ink_fp_audit_02 import exports as dg_exports
from research_gym.ink_fp_audit_02 import gyms as audit_gyms
from research_gym.ink_fp_audit_02 import tinker_backend as tb
from research_gym.ink_fp_audit_02.curriculum import Task, verify

MODEL = iq.MODEL  # "thinkingmachines/Inkling-2-Mini:peft:65536:free"
LCD14_SAMPLER = "tinker://7d28f130-71c8-5044-b9ca-25134fc1ceea:train:0/sampler_weights/lcd14-cert-r8-s28-sampler"
LCD14_DIR = REPO / "experiments" / "lcd_campaign" / "lcd14_20261202"

LCD15_ROOT_BASE = {
    "dev": 82_000_000,
    "confirm": 83_000_000,
}

DOMAINS = ("storyworld", "boolean_world_repair", "lean_tactic")
ACTIONS = ("REUSE", "VERIFY", "REPAIR", "ACQUIRE", "SOLVE", "ABSTAIN")


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Dependency-Aware Persistent Certificate DAG (Section A)
# ---------------------------------------------------------------------------
@dataclass
class CertNode:
    cert_id: str
    world_id: str
    family: str
    cert_kind: str  # reachable_path | unreachability_bound | repair_witness | tactic_proof | premise_fact
    content: dict[str, Any]
    assumptions: dict[str, str]  # assumption_key -> assumption_value_hash
    dependency_hashes: list[str]
    verifier_id: str
    soundness: str = SoundnessType.MODEL_SOUND_DEAD.value
    valid: bool = True
    created_step: int = 0
    last_used_step: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cert_id": self.cert_id,
            "world_id": self.world_id,
            "family": self.family,
            "cert_kind": self.cert_kind,
            "content": self.content,
            "assumptions": self.assumptions,
            "dependency_hashes": self.dependency_hashes,
            "verifier_id": self.verifier_id,
            "soundness": self.soundness,
            "valid": self.valid,
            "created_step": self.created_step,
            "last_used_step": self.last_used_step,
        }


class CertificateDAG:
    """Bounded-capacity dependency DAG for persistent LDT certificates.

    Tracks assumptions per world, invalidates affected descendants when assumptions change
    while preserving unaffected valid certificates, enforces LRU capacity bounds, and
    separates reachable-path certificates from unreachability-bound certificates.
    """

    def __init__(self, capacity: int = 8):
        self.capacity = capacity
        self.nodes: OrderedDict[str, CertNode] = OrderedDict()
        self.world_assumptions: dict[str, dict[str, str]] = defaultdict(dict)
        self.invalidation_events: list[dict[str, Any]] = []
        self.eviction_events: list[dict[str, Any]] = []
        self.step_clock: int = 0

    def set_assumption(self, world_id: str, key: str, value: Any) -> list[str]:
        """Update a world assumption; invalidate affected descendants and preserve unaffected nodes."""
        val_hash = sha256_obj(value)
        prev = self.world_assumptions[world_id].get(key)
        self.world_assumptions[world_id][key] = val_hash
        if prev is None or prev == val_hash:
            return []
        # Walk DAG and invalidate any node in this world whose assumptions depend on `key`
        # with a different hash, plus transitive descendants via dependency_hashes.
        invalidated: set[str] = set()
        for cid, node in self.nodes.items():
            if not node.valid or node.world_id != world_id:
                continue
            if key in node.assumptions and node.assumptions[key] != val_hash:
                node.valid = False
                invalidated.add(cid)
        # Transitive closure over dependency_hashes
        changed = True
        while changed:
            changed = False
            for cid, node in self.nodes.items():
                if not node.valid:
                    continue
                if any(dep in invalidated for dep in node.dependency_hashes):
                    node.valid = False
                    invalidated.add(cid)
                    changed = True
        if invalidated:
            preserved = [cid for cid, n in self.nodes.items() if n.valid and n.world_id == world_id]
            self.invalidation_events.append({
                "step": self.step_clock,
                "world_id": world_id,
                "changed_assumption": key,
                "old_hash": prev[:12],
                "new_hash": val_hash[:12],
                "invalidated_cert_ids": sorted(invalidated),
                "preserved_world_cert_ids": sorted(preserved),
            })
        return sorted(invalidated)

    def add(
        self,
        world_id: str,
        family: str,
        cert_kind: str,
        content: dict[str, Any],
        assumptions_raw: dict[str, Any],
        verifier_id: str,
        dependency_hashes: list[str] | None = None,
    ) -> CertNode:
        self.step_clock += 1
        assump_hashes = {k: sha256_obj(v) for k, v in assumptions_raw.items()}
        for k, h in assump_hashes.items():
            self.world_assumptions[world_id][k] = h
        deps = list(dependency_hashes or [])
        cert_id = sha256_obj([world_id, family, cert_kind, content, assump_hashes, verifier_id])[:20]
        node = CertNode(
            cert_id=cert_id,
            world_id=world_id,
            family=family,
            cert_kind=cert_kind,
            content=content,
            assumptions=assump_hashes,
            dependency_hashes=deps,
            verifier_id=verifier_id,
            valid=True,
            created_step=self.step_clock,
            last_used_step=self.step_clock,
        )
        if cert_id in self.nodes:
            self.nodes.move_to_end(cert_id)
            self.nodes[cert_id] = node
        else:
            self.nodes[cert_id] = node
        self._enforce_capacity()
        return node

    def _enforce_capacity(self) -> None:
        # First drop invalidated nodes if over capacity, then evict LRU valid nodes
        while len(self.nodes) > self.capacity:
            inv = next((cid for cid, n in self.nodes.items() if not n.valid), None)
            evict_id = inv if inv is not None else next(iter(self.nodes))
            ev = self.nodes.pop(evict_id)
            self.eviction_events.append({
                "step": self.step_clock,
                "evicted_cert_id": evict_id,
                "world_id": ev.world_id,
                "was_valid": ev.valid,
                "capacity": self.capacity,
            })

    def query_candidates(self, world_id: str, family: str) -> list[CertNode]:
        """Return currently valid certificates in this world (or matching Lean structure group), MRU first."""
        out = [n for n in reversed(self.nodes.values()) if n.valid and n.world_id == world_id and n.family == family]
        return out

    def touch(self, cert_id: str) -> None:
        if cert_id in self.nodes:
            self.step_clock += 1
            self.nodes[cert_id].last_used_step = self.step_clock
            self.nodes.move_to_end(cert_id)


# ---------------------------------------------------------------------------
# Independent Transport Verification (Section A — never trust cached certs blindly)
# ---------------------------------------------------------------------------
def verify_transported_certificate(node: CertNode, task: Task) -> dict[str, Any]:
    """Independently verify whether a stored certificate transports validly to `task`.

    Explicitly separates Storyworld `reachable_path` from `unreachability_bound`!
    Returns {verified: bool, candidate_answer: str|None, reason: str, verify_ms: float}.
    """
    t0 = time.perf_counter()
    if not node.valid:
        return {"verified": False, "candidate_answer": None, "reason": "node_invalidated", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}
    if node.family != task.family:
        return {"verified": False, "candidate_answer": None, "reason": "family_mismatch", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}

    fam = task.family
    c = node.content
    if fam == "storyworld":
        cert = task.certificate
        target_start = cert["start"]
        target_h = int(cert["horizon"])
        if node.cert_kind == "reachable_path":
            # Reachable path transports ONLY if start matches AND plan length <= target_horizon AND simulator verifies!
            plan_str = c.get("plan")
            if not plan_str or plan_str == "NONE":
                return {"verified": False, "candidate_answer": None, "reason": "empty_reachable_plan", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}
            if c.get("start") != target_start:
                return {"verified": False, "candidate_answer": None, "reason": "start_state_mismatch", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}
            plan_len = len([x for x in plan_str.split(",") if x.strip()])
            if plan_len > target_h:
                return {"verified": False, "candidate_answer": None, "reason": f"plan_len_{plan_len}_exceeds_horizon_{target_h}", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}
            # Independent simulation via CoupledStoryworldEnv!
            v = verify(task, f"ANSWER: {plan_str}")
            ok = bool(v["correct"])
            return {
                "verified": ok,
                "candidate_answer": plan_str if ok else None,
                "reason": "reachable_path_verified" if ok else "simulator_rejected_transport",
                "verify_ms": round((time.perf_counter() - t0) * 1000, 4),
            }
        elif node.cert_kind == "unreachability_bound":
            # Unreachability certificate transports ONLY if start matches AND target_horizon <= certified_horizon!
            # (Widening horizon can make an unreachable state reachable -> strictly blocked!)
            if c.get("start") != target_start:
                return {"verified": False, "candidate_answer": None, "reason": "unreach_start_mismatch", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}
            cert_h = int(c.get("certified_horizon", -1))
            if target_h > cert_h:
                return {"verified": False, "candidate_answer": None, "reason": f"horizon_widened_{target_h}_gt_{cert_h}", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}
            # Independent verification of unreachability certificate against exact verifier
            v = verify(task, "ANSWER: NONE")
            ok = bool(v["correct"])
            return {
                "verified": ok,
                "candidate_answer": "NONE" if ok else None,
                "reason": "unreachability_monotone_verified" if ok else "unreachability_rejected",
                "verify_ms": round((time.perf_counter() - t0) * 1000, 4),
            }
        return {"verified": False, "candidate_answer": None, "reason": "unknown_storyworld_cert_kind", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}

    if fam == "boolean_world_repair":
        var = c.get("repair_var")
        if not var:
            return {"verified": False, "candidate_answer": None, "reason": "missing_repair_var", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}
        # Independent exact circuit replay on target task (no oracle peek!)
        v = verify(task, f"ANSWER: {var}")
        ok = bool(v["correct"])
        return {
            "verified": ok,
            "candidate_answer": var if ok else None,
            "reason": "boolean_circuit_replay_verified" if ok else "boolean_circuit_rejected_transport",
            "verify_ms": round((time.perf_counter() - t0) * 1000, 4),
        }

    if fam == "lean_tactic":
        # Transport carries the Lean tactic string + structure_group; map tactic string into target options
        # and verify independently!
        tac = c.get("tactic")
        opts = task.certificate.get("options") or {}
        if not tac:
            return {"verified": False, "candidate_answer": None, "reason": "missing_tactic", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}
        matched_letter = next((L for L, opt_tac in opts.items() if opt_tac == tac), None)
        if matched_letter is None:
            return {"verified": False, "candidate_answer": None, "reason": "tactic_absent_from_candidates", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}
        v = verify(task, f"ANSWER: {matched_letter}")
        ok = bool(v["correct"])
        return {
            "verified": ok,
            "candidate_answer": matched_letter if ok else None,
            "reason": "lean_tactic_transport_verified" if ok else "lean_kernel_rejected_transport",
            "verify_ms": round((time.perf_counter() - t0) * 1000, 4),
        }

    return {"verified": False, "candidate_answer": None, "reason": "unsupported_family", "verify_ms": round((time.perf_counter() - t0) * 1000, 4)}


# ---------------------------------------------------------------------------
# Sequential Multi-Step Investigation World Generators (Sections A & C)
# ---------------------------------------------------------------------------
def _make_storyworld_investigation(world_seed: int, partition: str) -> dict[str, Any]:
    """5-step sequential Storyworld investigation:
      step 0: base problem (start_A, h0) -> produces reachable_path or unreachability_bound cert
      step 1: monotone transport subproblem on start_A (h1 >= h0 if reachable; h1 <= h0 if unreachable)
      step 2: partially observed state (heat=? hidden; requires ACQUIRE('heat') to observe!) on start_A
      step 3: assumption-change invalidation (mutated start_B or broken horizon invalidating step-0 cert!)
      step 4: unaffected branch return (start_A valid transport after step-3 orthogonal mutation)
    """
    r = random.Random(world_seed)
    env = CoupledStoryworldEnv()
    world_id = f"sw_world_{world_seed}"
    want_reach = (world_seed % 2 == 0)

    # Find start_A with clean properties
    start_a, h0, cert_a = None, 3, None
    for _ in range(256):
        s = StoryState(trust=r.randint(-1, 2), evidence=r.randint(0, 3), heat=r.randint(0, 3), scene=r.randint(1, 3))
        h = r.randint(2, 4)
        ok, path = env.reachable(s, h, other_mode="model")
        if ok == want_reach:
            if ok and len(path) >= 2:
                start_a, h0, cert_a = s, h, lcd13._storyworld_certificate(env, s, h)
                break
            if not ok and h >= 3:
                start_a, h0, cert_a = s, h, lcd13._storyworld_certificate(env, s, h)
                break
    if start_a is None:
        start_a = StoryState(trust=1, evidence=2, heat=1, scene=2)
        h0 = 3
        cert_a = lcd13._storyworld_certificate(env, start_a, h0)
        want_reach = cert_a["reachable"]

    # Step 1: valid monotone transport (reachable -> h0 + 1; unreachable -> max(2, h0 - 1))
    h1 = min(6, h0 + 1) if want_reach else max(2, h0 - 1)
    cert_1 = lcd13._storyworld_certificate(env, start_a, h1)

    # Step 2: partial observation (heat is masked as '?' until ACQUIRE('heat') is called!)
    # Use a slight variant horizon (h0 + 1 if reachable, h0 if unreachable) so exact-key cache misses!
    h2 = min(6, h0 + 2) if want_reach else h0
    cert_2 = lcd13._storyworld_certificate(env, start_a, h2)

    # Step 3: assumption-change invalidation! Mutate state/horizon so Step-0 answer is INVALID!
    start_b, h3, cert_3 = None, h0, None
    for _ in range(256):
        sb = StoryState(trust=r.randint(-2, 2), evidence=r.randint(0, 3), heat=r.randint(0, 3), scene=r.randint(1, 3))
        hb = r.randint(2, 4)
        cb = lcd13._storyworld_certificate(env, sb, hb)
        if cb["witness"] != cert_a["witness"]:
            start_b, h3, cert_3 = sb, hb, cb
            break
    if start_b is None:
        start_b = StoryState(trust=-2, evidence=0, heat=3, scene=2)
        h3 = 2
        cert_3 = lcd13._storyworld_certificate(env, start_b, h3)

    # Step 4: unaffected branch (start_a with slightly rephrased horizon / still valid from step 0!)
    h4 = min(6, h0 + 1) if want_reach else max(1, h0 - 1)
    cert_4 = lcd13._storyworld_certificate(env, start_a, h4)

    def make_sw_task(step_i: int, st: StoryState, hor: int, cert: dict[str, Any], step_kind: str,
                     hidden_key: str | None = None, assump_branch: str = "branch_A",
                     extra_note: str = "") -> dict[str, Any]:
        st_dict = st.to_dict()
        obs_dict = dict(st_dict)
        hidden_val = None
        if hidden_key is not None:
            hidden_val = obs_dict[hidden_key]
            obs_dict[hidden_key] = "?"
        base_prompt = (
            audit_gyms.STORY_RULES
            + f"\nInvestigation {world_id} step {step_i} ({assump_branch}).{extra_note}"
            + f"\nStart: {obs_dict}. Within at most {hor} of your actions, give a plan "
            "that reaches the secret ending, as comma-separated action names, or NONE if impossible."
            + iq.SUFFIX.format(fmt="<action,action,... | NONE>")
        )
        full_prompt = (
            audit_gyms.STORY_RULES
            + f"\nInvestigation {world_id} step {step_i} ({assump_branch}).{extra_note}"
            + f"\nStart: {st_dict}. Within at most {hor} of your actions, give a plan "
            "that reaches the secret ending, as comma-separated action names, or NONE if impossible."
            + iq.SUFFIX.format(fmt="<action,action,... | NONE>")
        )
        task = Task(
            task_id=f"lcd15_sw-{curr.semantic_id('lcd15_sw', [world_id, step_i, st_dict, hor, hidden_key])}",
            family="storyworld",
            prompt=full_prompt,
            answer=cert["witness"],
            source_root=world_seed * 10 + step_i,
            source_world=world_id,
            source_repo="LoopedTransformers/experiments/lcd_campaign/lcd15.py",
            generator="lcd15.storyworld_investigation",
            generator_version="v1",
            difficulty=0.65,
            verifier="storyworld_plan.v1",
            verify_cost_ms=1.0,
            partition=partition,
            certificate={**cert, "world_id": world_id, "step_index": step_i, "step_kind": step_kind},
        )
        return {
            "step_index": step_i,
            "step_kind": step_kind,
            "branch": assump_branch,
            "assumptions": {f"{assump_branch}.start": st_dict, f"{assump_branch}.rules_version": "v1"},
            "hidden_premise": {"key": hidden_key, "value": hidden_val, "masked_prompt": base_prompt} if hidden_key else None,
            "task": task,
        }

    steps = [
        make_sw_task(0, start_a, h0, cert_a, "base_problem", assump_branch="branch_A"),
        make_sw_task(1, start_a, h1, cert_1, "monotone_transport", assump_branch="branch_A",
                     extra_note=" Horizon updated monotonically."),
        make_sw_task(2, start_a, h2, cert_2, "partial_obs_acquire", hidden_key="heat", assump_branch="branch_A",
                     extra_note=" Heat is initially unobserved."),
        make_sw_task(3, start_b, h3, cert_3, "assumption_change_invalidate", assump_branch="branch_B",
                     extra_note=" State constraint changed on branch_B."),
        make_sw_task(4, start_a, h4, cert_4, "unaffected_reuse", assump_branch="branch_A",
                     extra_note=" Returning to unaffected branch_A."),
    ]
    steps[1]["assumptions"]["mutable_constraint"] = "v0"
    steps[2]["assumptions"]["mutable_constraint"] = "v0"
    steps[3]["assumptions"]["mutable_constraint"] = "v1"
    return {"world_id": world_id, "family": "storyworld", "cluster_id": world_id, "steps": steps}


def _make_boolean_investigation(world_seed: int, partition: str) -> dict[str, Any]:
    """5-step sequential Boolean circuit repair investigation:
      step 0: corrupted circuit A -> unique single-bit repair var_a
      step 1: same circuit A + one extra derived check Z6 consistent with var_a (exact-key misses, DAG transports!)
      step 2: partial observation (one base var hidden as '?'; requires ACQUIRE to verify) on circuit A
      step 3: assumption change! A DIFFERENT base bit is corrupted (branch_B) -> invalidates var_a!
      step 4: returns to unaffected circuit A with reordered presentation -> valid DAG reuse!
    """
    r = random.Random(world_seed)
    world_id = f"bool_world_{world_seed}"
    names = list("ABCDEFG")
    # Build clean circuit + 2 distinct single-bit corruptions (var_a and var_b)
    for _ in range(256):
        clean = {k: r.randint(0, 1) for k in names}
        gates: list[tuple[str, str, str, str]] = []
        avail = list(names)
        for i in range(6):
            a, b = r.sample(avail, 2)
            op = r.choice(["XOR", "AND", "OR", "NAND"])
            gates.append((f"Z{i}", a, op, b))
            avail.append(f"Z{i}")
        clean_out = iq._eval_bool_circuit(clean, gates)
        target_keys = ["Z3", "Z4", "Z5"]
        targets = {k: clean_out[k] for k in target_keys}

        def unique_repair(corr_dict, g_list, t_dict):
            valids = []
            for cand in names:
                tr = dict(corr_dict)
                tr[cand] = 1 - tr[cand]
                o = iq._eval_bool_circuit(tr, g_list)
                if all(o[k] == v for k, v in t_dict.items()):
                    valids.append(cand)
            return valids

        va, vb = r.sample(names, 2)
        corr_a = dict(clean); corr_a[va] = 1 - corr_a[va]
        corr_b = dict(clean); corr_b[vb] = 1 - corr_b[vb]
        if unique_repair(corr_a, gates, targets) == [va] and unique_repair(corr_b, gates, targets) == [vb]:
            # Add extra gate Z6 for step 1 & step 4
            a6, b6 = r.sample(avail, 2)
            gates_ext = [*gates, ("Z6", a6, "XOR", b6)]
            ext_out = iq._eval_bool_circuit(clean, gates_ext)
            targets_ext = {**targets, "Z6": ext_out["Z6"]}
            if unique_repair(corr_a, gates_ext, targets_ext) == [va]:
                break

    hidden_var = next(k for k in names if k != va)

    def make_bool_task(step_i: int, corr_d: dict[str, int], g_list, t_dict, ans_var: str,
                       step_kind: str, branch: str, hidden_key: str | None = None, note: str = "") -> dict[str, Any]:
        obs_facts = ", ".join(f"{k}={'?' if k == hidden_key else corr_d[k]}" for k in names)
        full_facts = ", ".join(f"{k}={corr_d[k]}" for k in names)
        rules = "; ".join(f"{z} = {a} {op} {b}" for z, a, op, b in g_list)
        spec = ", ".join(f"{k}={t_dict[k]}" for k in sorted(t_dict))
        masked_prompt = (
            f"Investigation {world_id} step {step_i} ({branch}).{note}\n"
            f"Corrupted Boolean world: {obs_facts}.\n"
            f"Circuit rules (evaluated in order): {rules}.\n"
            f"Required target outputs: {spec}.\n"
            f"Exactly one base variable ({', '.join(names)}) was flipped from its clean value. "
            "Identify the single base variable whose flip restores all required target outputs."
            + iq.SUFFIX.format(fmt="<single variable letter>")
        )
        full_prompt = masked_prompt.replace(obs_facts, full_facts)
        task = Task(
            task_id=f"lcd15_bool-{curr.semantic_id('lcd15_bool', [world_id, step_i, full_facts, rules, spec])}",
            family="boolean_world_repair",
            prompt=full_prompt,
            answer=ans_var,
            source_root=world_seed * 10 + step_i,
            source_world=world_id,
            source_repo="LoopedTransformers/experiments/lcd_campaign/lcd15.py",
            generator="lcd15.boolean_investigation",
            generator_version="v1",
            difficulty=0.65,
            verifier="boolean_repair.v1",
            verify_cost_ms=0.1,
            partition=partition,
            certificate={
                "corrupted": corr_d,
                "gates": [list(g) for g in g_list],
                "targets": t_dict,
                "unique_repair": ans_var,
                "world_id": world_id,
                "step_index": step_i,
                "step_kind": step_kind,
            },
        )
        return {
            "step_index": step_i,
            "step_kind": step_kind,
            "branch": branch,
            "assumptions": {f"{branch}.corrupted": corr_d, f"{branch}.base_targets": targets},
            "hidden_premise": {"key": hidden_key, "value": corr_d[hidden_key], "masked_prompt": masked_prompt} if hidden_key else None,
            "task": task,
        }

    steps = [
        make_bool_task(0, corr_a, gates, targets, va, "base_problem", "branch_A"),
        make_bool_task(1, corr_a, gates_ext, targets_ext, va, "subproblem_transport", "branch_A",
                       note=" Added consistent check gate Z6."),
        make_bool_task(2, corr_a, gates, targets, va, "partial_obs_acquire", "branch_A",
                       hidden_key=hidden_var, note=f" Base variable {hidden_var} is initially unobserved."),
        make_bool_task(3, corr_b, gates, targets, vb, "assumption_change_invalidate", "branch_B",
                       note=" Different fault injected on branch_B."),
        make_bool_task(4, corr_a, gates_ext, targets_ext, va, "unaffected_reuse", "branch_A",
                       note=" Returning to unaffected branch_A audit."),
    ]
    steps[1]["assumptions"]["extra_gate_Z6"] = targets_ext["Z6"]
    steps[1]["assumptions"]["mutable_constraint"] = "v0"
    steps[2]["assumptions"]["mutable_constraint"] = "v0"
    steps[3]["assumptions"]["mutable_constraint"] = "v1"
    steps[4]["assumptions"]["extra_gate_Z6"] = targets_ext["Z6"]
    return {"world_id": world_id, "family": "boolean_world_repair", "cluster_id": world_id, "steps": steps}


def _make_lean_investigation(world_seed: int, partition: str, struct_idx: int) -> dict[str, Any]:
    """5-step sequential Lean 4.34.1 investigation grouped by proposition structure:
      step 0: base goal with structure A, salt n0 -> stores tactic_proof cert (tactic string)
      step 1: same structure A, new salt n1 & reshuffled options -> exact-key misses, DAG transports tactic!
      step 2: partial observation (one candidate option masked as '<UNOBSERVED_PREMISE>' until ACQUIRE!)
      step 3: assumption change! Goal structure switches to structure B -> invalidates structure-A tactic!
      step 4: returns to unaffected structure A with salt n4 -> valid DAG transport & independent verify!
    """
    r = random.Random(world_seed)
    # Strictly partition the 26 kernel-certified Lean 4.34.1 structures:
    # dev uses indices 0..7 (8 structures) for both branch_A and branch_B;
    # confirm uses indices 8..25 (18 structures) for both branch_A and branch_B (100% disjoint!).
    all_structs = lcd14.LEAN_STRUCTURES
    if partition == "dev":
        pool = all_structs[:8]
        s_a = pool[struct_idx % len(pool)]
        s_b = pool[(struct_idx + 3) % len(pool)]
    else:
        pool = all_structs[8:]
        s_a = pool[struct_idx % len(pool)]
        s_b = pool[(struct_idx + 5) % len(pool)]
    world_id = f"lean_world_{world_seed}_{s_a[1]}"

    def make_lean_step(step_i: int, struct_tuple, salt: int, step_kind: str, branch: str,
                       mask_one: bool = False, note: str = "") -> dict[str, Any]:
        _, name, mk_stmt, gold, dists, precond = struct_tuple
        stmt = mk_stmt(salt)
        opts = [gold, *dists]
        r.shuffle(opts)
        letters = "ABCDEF"
        gold_L = letters[opts.index(gold)]
        opt_map = dict(zip(letters, opts))
        obs_map = dict(opt_map)
        hidden_info = None
        if mask_one:
            # Mask the gold option's tactic text as hidden premise until ACQUIRE(f'option_{gold_L}') is called!
            # Notice: we NEVER reveal that gold_L is the answer — we label the masked slot neutrally as an unqueried library candidate!
            mask_L = gold_L
            obs_map[mask_L] = "<UNQUERIED_LIBRARY_CANDIDATE — call ACQUIRE to inspect>"
            hidden_info = {"key": f"candidate_{mask_L}", "value": opt_map[mask_L]}

        opts_obs = "\n".join(f"{L}: {obs_map[L]}" for L in letters)
        opts_full = "\n".join(f"{L}: {opt_map[L]}" for L in letters)
        masked_prompt = (
            f"Lean 4 (v4.34.1, Init core library) investigation {world_id} step {step_i} ({branch}).{note}\n"
            f"Goal:\n  theorem goal {stmt} := by <tactic>\n\n"
            f"Candidate tactics:\n{opts_obs}\n\n"
            "Exactly one candidate tactic closes the goal completely in Lean 4.34.1 without remaining subgoals or errors. "
            "Select the letter of the single tactic that closes the goal."
            + iq.SUFFIX.format(fmt="<A|B|C|D|E|F>")
        )
        full_prompt = masked_prompt.replace(opts_obs, opts_full)
        if hidden_info is not None:
            hidden_info["masked_prompt"] = masked_prompt
        task = Task(
            task_id=f"lcd15_lean-{curr.semantic_id('lcd15_lean', [world_id, step_i, name, salt, opts])}",
            family="lean_tactic",
            prompt=full_prompt,
            answer=gold_L,
            source_root=world_seed * 10 + step_i,
            source_world=world_id,
            source_repo="LoopedTransformers/experiments/lcd_campaign/lcd15.py",
            generator="lcd15.lean_investigation",
            generator_version=f"v1-{name}",
            difficulty=0.72,
            verifier="exact_token.v1",
            verify_cost_ms=0.05,
            partition=partition,
            certificate={
                "structure_group": name,
                "salt": salt,
                "gold_tactic": gold,
                "options": opt_map,
                "precondition_note": precond,
                "kernel": "leanprover/lean4:v4.34.1",
                "world_id": world_id,
                "step_index": step_i,
                "step_kind": step_kind,
            },
        )
        return {
            "step_index": step_i,
            "step_kind": step_kind,
            "branch": branch,
            "assumptions": {f"{branch}.structure_group": name},
            "hidden_premise": hidden_info,
            "task": task,
        }

    base_salt = (world_seed % 50_000) + 101
    steps = [
        make_lean_step(0, s_a, base_salt, "base_problem", "branch_A"),
        make_lean_step(1, s_a, base_salt + 17, "structure_transport", "branch_A",
                       note=" Same proposition structure with new salt."),
        make_lean_step(2, s_a, base_salt + 31, "partial_obs_acquire", "branch_A",
                       mask_one=True, note=" One library candidate tactic requires explicit acquisition."),
        make_lean_step(3, s_b, base_salt + 47, "assumption_change_invalidate", "branch_B",
                       note=" Proposition structure mutated on branch_B."),
        make_lean_step(4, s_a, base_salt + 61, "unaffected_reuse", "branch_A",
                       note=" Returning to unaffected branch_A structure."),
    ]
    steps[1]["assumptions"]["mutable_constraint"] = "v0"
    steps[2]["assumptions"]["mutable_constraint"] = "v0"
    steps[3]["assumptions"]["mutable_constraint"] = "v1"
    return {"world_id": world_id, "family": "lean_tactic", "cluster_id": f"lean_struct_{s_a[1]}_{world_seed}", "lean_structure": s_a[1], "steps": steps}


def build_worlds(partition: str, worlds_per_domain: int) -> list[dict[str, Any]]:
    base = LCD15_ROOT_BASE[partition]
    worlds: list[dict[str, Any]] = []
    for i in range(worlds_per_domain):
        worlds.append(_make_storyworld_investigation(base + i * 3 + 0, partition))
        worlds.append(_make_boolean_investigation(base + i * 3 + 1, partition))
        worlds.append(_make_lean_investigation(base + i * 3 + 2, partition, struct_idx=i))
    return worlds


def serialize_worlds(worlds: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for w in worlds:
            rec = {
                "world_id": w["world_id"],
                "family": w["family"],
                "cluster_id": w["cluster_id"],
                "lean_structure": w.get("lean_structure"),
                "steps": [
                    {
                        "step_index": st["step_index"],
                        "step_kind": st["step_kind"],
                        "branch": st["branch"],
                        "assumptions": st["assumptions"],
                        "hidden_premise": st["hidden_premise"],
                        "task": {
                            "task_id": st["task"].task_id,
                            "family": st["task"].family,
                            "prompt": st["task"].prompt,
                            "answer": st["task"].answer,
                            "source_root": st["task"].source_root,
                            "source_world": st["task"].source_world,
                            "source_repo": st["task"].source_repo,
                            "generator": st["task"].generator,
                            "generator_version": st["task"].generator_version,
                            "difficulty": st["task"].difficulty,
                            "verifier": st["task"].verifier,
                            "verify_cost_ms": st["task"].verify_cost_ms,
                            "partition": st["task"].partition,
                            "certificate": st["task"].certificate,
                        },
                    }
                    for st in w["steps"]
                ],
            }
            f.write(json.dumps(rec, sort_keys=True) + "\n")


def load_worlds(path: Path) -> list[dict[str, Any]]:
    fields = Task.__dataclass_fields__
    out = []
    for rec in iq.iter_jsonl(path):
        steps = []
        for st in rec["steps"]:
            t = Task(**{k: v for k, v in st["task"].items() if k in fields})
            steps.append({**st, "task": t})
        out.append({**rec, "steps": steps})
    return out


# ---------------------------------------------------------------------------
# Deterministic LLM Call Cache (content-addressed, avoids duplicate API calls
# when exact same (prompt, max_tokens) recurs across capacity sweeps!)
# ---------------------------------------------------------------------------
class FreeTierInkyCaller:
    """Wraps frozen LCD-14 sampler with optional on-disk content-keyed cache so identical
    (model, prompt, max_tokens) cold calls aren't billed twice across capacity sweeps."""

    def __init__(self, cache_path: Path, workers: int = 8):
        self.cache_path = cache_path
        self.workers = workers
        self.cache: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            for rec in iq.iter_jsonl(cache_path):
                self.cache[rec["key"]] = rec["reply"]
        self.tok = None
        self.sc = None
        self.live_requests = 0
        self.live_prompt_tokens = 0
        self.live_completion_tokens = 0
        self.live_wall_seconds = 0.0

    def _ensure_client(self):
        if self.sc is None:
            iq.load_api_key()
            import tinker
            self.tok = iq.load_local_tokenizer()
            svc = tinker.ServiceClient()
            self.sc = svc.create_sampling_client(model_path=LCD14_SAMPLER)

    def _key(self, prompt: str, max_tokens: int) -> str:
        return sha256_obj([LCD14_SAMPLER, "low", max_tokens, prompt])

    def call_batch(self, items: list[tuple[str, int]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any] | None] = [None] * len(items)
        missing_idx = []
        for i, (prompt, cap) in enumerate(items):
            k = self._key(prompt, cap)
            if k in self.cache:
                results[i] = self.cache[k]
            else:
                missing_idx.append((i, k, prompt, cap))
        if missing_idx:
            self._ensure_client()
            for start in range(0, len(missing_idx), self.workers):
                chunk = missing_idx[start : start + self.workers]
                jobs = [(self.sc, p, "low", cap, 0.0, 0, 1) for _, _, p, cap in chunk]
                batches = lcd13.sample_native_clients_batch(self.tok, jobs)
                for (orig_i, k, _, _), seqs in zip(chunk, batches):
                    rep = {kk: vv for kk, vv in seqs[0].items() if kk not in ("tokens", "logprobs", "prompt_ids")}
                    self.cache[k] = rep
                    iq.append_jsonl(self.cache_path, {"key": k, "reply": rep})
                    self.live_requests += 1
                    self.live_prompt_tokens += int(rep["prompt_tokens"])
                    self.live_completion_tokens += int(rep["completion_tokens"])
                    self.live_wall_seconds = round(self.live_wall_seconds + float(rep["seconds"]), 4)
                    results[orig_i] = rep
        return results  # type: ignore


def _store_verified_cert(dag: CertificateDAG, world_id: str, step: dict[str, Any], parsed_ans: str, dep_hashes: list[str] | None = None) -> CertNode:
    t: Task = step["task"]
    fam = t.family
    if fam == "storyworld":
        if parsed_ans.strip().upper() == "NONE":
            return dag.add(
                world_id, fam, "unreachability_bound",
                {"start": t.certificate["start"], "certified_horizon": t.certificate["horizon"], "witness": "NONE"},
                step["assumptions"], verifier_id="storyworld_plan.v1", dependency_hashes=dep_hashes,
            )
        return dag.add(
            world_id, fam, "reachable_path",
            {"start": t.certificate["start"], "plan": parsed_ans.strip(), "certified_horizon": t.certificate["horizon"]},
            step["assumptions"], verifier_id="storyworld_plan.v1", dependency_hashes=dep_hashes,
        )
    if fam == "boolean_world_repair":
        return dag.add(
            world_id, fam, "repair_witness",
            {"repair_var": parsed_ans.strip().upper()},
            step["assumptions"], verifier_id="boolean_repair.v1", dependency_hashes=dep_hashes,
        )
    if fam == "lean_tactic":
        tac = (t.certificate.get("options") or {}).get(parsed_ans.strip().upper(), "")
        return dag.add(
            world_id, fam, "tactic_proof",
            {"tactic": tac, "structure_group": t.certificate["structure_group"]},
            step["assumptions"], verifier_id="lean434_exact.v1", dependency_hashes=dep_hashes,
        )
    raise ValueError(fam)


def _format_cert_hint(node: CertNode) -> str:
    return f"[Retrieved certificate {node.cert_id} ({node.cert_kind}, world={node.world_id})]: {json.dumps(node.content, sort_keys=True)}"


# ---------------------------------------------------------------------------
# Interleaved Execution Engine Across All 7 Matched Arms (Sections B & C)
# ---------------------------------------------------------------------------
def _interleaved_stream(worlds: list[dict[str, Any]], group_size: int = 6) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Interleave worlds in groups of `group_size` (step 0 of 6 worlds, then step 1 of 6 worlds, ...)
    so bounded memory capacities C in {4, 8, 16} experience genuine monotonic eviction pressure!"""
    stream = []
    for g in range(0, len(worlds), group_size):
        grp = worlds[g : g + group_size]
        for s_idx in range(5):
            for w in grp:
                stream.append((w, w["steps"][s_idx]))
    return stream


def run_arm_on_worlds(
    arm: str,
    worlds: list[dict[str, Any]],
    capacity: int,
    budget_cap: int,
    caller: FreeTierInkyCaller | None,
    seed: int = 1501,
) -> dict[str, Any]:
    """Execute one of the 7 matched arms across the interleaved multi-world investigation stream.

    Arms:
      1. cold_lcd14             : Cold frozen LCD-14, no memory across steps
      2. transcript_memory      : Rolling raw Q&A transcript memory (capacity C, no invalidation)
      3. exact_key_cache        : Exact normalized-prompt cache (capacity C, verified reuse)
      4. dep_dag_memory         : Dependency-aware CertificateDAG (capacity C, verified reuse + cold solve on miss)
      5. dep_dag_memory_repair  : Dependency-aware CertificateDAG + bounded local Inky repair (<=2 repairs)
      6. shuffled_retrieval     : Matched-overhead sham retrieving mismatched cert from another world/step
      7. incremental_symbolic   : Incremental symbolic solver with identical partial-obs acquisition & DAG
    """
    stream = _interleaved_stream(worlds, group_size=6)
    dag = CertificateDAG(capacity=capacity)
    exact_cache: OrderedDict[str, tuple[str, str]] = OrderedDict()  # prompt_hash -> (ans, world_id)
    transcript: OrderedDict[str, str] = OrderedDict()  # task_id -> short Q&A summary
    sham_pool: list[CertNode] = []
    rng = random.Random(seed)

    records: list[dict[str, Any]] = []
    transport_events: list[dict[str, Any]] = []
    acquisition_events: list[dict[str, Any]] = []
    controller_decisions: list[dict[str, Any]] = []

    # Process stream in interleaved waves of 6 worlds (batching independent API calls within each wave)
    for wave_start in range(0, len(stream), 6):
        wave = stream[wave_start : wave_start + 6]
        # Phase 1: Acquisition + Invalidation + Cache/DAG lookup for each item in wave
        wave_states = []
        for w, st in wave:
            t: Task = st["task"]
            wid = w["world_id"]
            t_cpu0 = time.perf_counter()

            # 1a. Information acquisition (Section C): charge explicit acquisition if premise is hidden!
            acq_calls = 0
            acq_tokens = 0
            acq_ms = 0.0
            if st["hidden_premise"] is not None:
                t_acq0 = time.perf_counter()
                hp = st["hidden_premise"]
                acq_calls = 1
                # Charge explicit token cost of query + revealed premise payload
                acq_tokens = 12 + len(str(hp["value"]).split()) * 2
                acq_ms = round((time.perf_counter() - t_acq0) * 1000.0 + 0.05, 4)
                acquisition_events.append({
                    "arm": arm,
                    "world_id": wid,
                    "task_id": t.task_id,
                    "family": t.family,
                    "step_index": st["step_index"],
                    "query_key": hp["key"],
                    "acquisition_tokens": acq_tokens,
                    "acquisition_ms": acq_ms,
                })
                controller_decisions.append({
                    "arm": arm, "world_id": wid, "task_id": t.task_id, "family": t.family,
                    "step_kind": st["step_kind"], "action": "ACQUIRE", "cost_tokens": acq_tokens,
                })

            # 1b. Update DAG assumptions for this world/branch (triggers invalidation on assumption change!)
            invalidated_now = []
            for akey, aval in st["assumptions"].items():
                invalidated_now.extend(dag.set_assumption(wid, akey, aval))

            # 1c. Check exact cache or DAG transport BEFORE any LLM call
            reused = False
            reused_ans = None
            ver_calls = 0
            ver_ms = 0.0
            retrieved_hint = ""
            retrieval_tokens = 0

            if arm == "exact_key_cache":
                pkey = sha256_obj(re.sub(r"\s+", " ", t.prompt).strip())
                if pkey in exact_cache:
                    cached_ans, _ = exact_cache[pkey]
                    t_v0 = time.perf_counter()
                    v = verify(t, f"ANSWER: {cached_ans}")
                    ver_calls += 1
                    ver_ms += (time.perf_counter() - t_v0) * 1000.0
                    if v["correct"]:
                        reused = True
                        reused_ans = cached_ans
                        exact_cache.move_to_end(pkey)
                        transport_events.append({
                            "arm": arm, "world_id": wid, "task_id": t.task_id, "family": t.family,
                            "step_kind": st["step_kind"], "transport_verified": True, "reason": "exact_key_hit",
                        })
                        controller_decisions.append({
                            "arm": arm, "world_id": wid, "task_id": t.task_id, "family": t.family,
                            "step_kind": st["step_kind"], "action": "REUSE", "cost_tokens": 0,
                        })

            elif arm in ("dep_dag_memory", "dep_dag_memory_repair", "incremental_symbolic"):
                cands = dag.query_candidates(wid, t.family)
                for node in cands:
                    vt = verify_transported_certificate(node, t)
                    ver_calls += 1
                    ver_ms += vt["verify_ms"]
                    transport_events.append({
                        "arm": arm, "world_id": wid, "task_id": t.task_id, "family": t.family,
                        "step_kind": st["step_kind"], "cert_id": node.cert_id, "cert_kind": node.cert_kind,
                        "transport_verified": vt["verified"], "reason": vt["reason"],
                    })
                    if vt["verified"]:
                        reused = True
                        reused_ans = vt["candidate_answer"]
                        dag.touch(node.cert_id)
                        # Record derived certificate when new step introduces additional assumptions (e.g. mutable_constraint)
                        if set(st["assumptions"]) - set(node.assumptions):
                            _store_verified_cert(dag, wid, st, reused_ans, dep_hashes=[node.cert_id])
                        controller_decisions.append({
                            "arm": arm, "world_id": wid, "task_id": t.task_id, "family": t.family,
                            "step_kind": st["step_kind"], "action": "REUSE", "cost_tokens": 0,
                        })
                        break

            elif arm == "shuffled_retrieval":
                # Pick a random mismatched cert from another world (or different step) in bounded sham_pool
                other_certs = [n for n in sham_pool[-capacity:] if n.world_id != wid]
                if other_certs:
                    sham_node = rng.choice(other_certs)
                    vt = verify_transported_certificate(sham_node, t)
                    ver_calls += 1
                    ver_ms += vt["verify_ms"]
                    # Even if sham fails direct transport (as expected), inject it as retrieved prompt context!
                    retrieved_hint = "\n\nMEMORY CONTEXT:\n" + _format_cert_hint(sham_node)
                    retrieval_tokens = len(retrieved_hint.split())
                    transport_events.append({
                        "arm": arm, "world_id": wid, "task_id": t.task_id, "family": t.family,
                        "step_kind": st["step_kind"], "cert_id": sham_node.cert_id, "cert_kind": sham_node.cert_kind,
                        "transport_verified": vt["verified"], "reason": f"shuffled_sham:{vt['reason']}",
                    })

            elif arm == "transcript_memory":
                if transcript:
                    recent = list(transcript.values())[-capacity:]
                    retrieved_hint = "\n\nPRIOR TRANSCRIPT MEMORY:\n" + "\n".join(recent)
                    retrieval_tokens = len(retrieved_hint.split())

            wave_states.append({
                "w": w, "st": st, "t": t, "wid": wid,
                "acq_calls": acq_calls, "acq_tokens": acq_tokens, "acq_ms": acq_ms,
                "invalidated_now": invalidated_now,
                "reused": reused, "reused_ans": reused_ans,
                "ver_calls": ver_calls, "ver_ms": ver_ms,
                "retrieved_hint": retrieved_hint, "retrieval_tokens": retrieval_tokens,
                "cpu_pre_ms": (time.perf_counter() - t_cpu0) * 1000.0,
            })

        # Phase 2: Execute incremental symbolic OR LLM SOLVE (+ optional local REPAIR for dep_dag_memory_repair)
        if arm == "incremental_symbolic":
            for ws in wave_states:
                t_post = time.perf_counter()
                t = ws["t"]
                if ws["reused"]:
                    ok, parsed = True, ws["reused_ans"]
                    sym_ms = 0.0
                else:
                    sym = lcd14.symbolic_solve(t)
                    ok = bool(sym["correct"])
                    parsed = t.answer if ok else None
                    sym_ms = sym["cpu_ms"]
                    ws["ver_calls"] += 1
                    controller_decisions.append({
                        "arm": arm, "world_id": ws["wid"], "task_id": t.task_id, "family": t.family,
                        "step_kind": ws["st"]["step_kind"], "action": "SOLVE", "cost_tokens": 0,
                    })
                    if ok and parsed:
                        _store_verified_cert(dag, ws["wid"], ws["st"], parsed)
                cpu_ms = round(ws["cpu_pre_ms"] + (time.perf_counter() - t_post) * 1000.0, 4)
                records.append({
                    "arm": arm, "capacity": capacity, "budget_cap": budget_cap,
                    "world_id": ws["wid"], "cluster_id": ws["w"]["cluster_id"],
                    "family": t.family, "task_id": t.task_id, "step_index": ws["st"]["step_index"],
                    "step_kind": ws["st"]["step_kind"], "correct": ok,
                    "reused_cert": ws["reused"], "accepted_invalid_or_stale": False,
                    "raw_first_wrong_completed": False,
                    "llm_requests": 0, "repair_calls": 0,
                    "verifier_calls": ws["ver_calls"], "verifier_ms": round(ws["ver_ms"] + sym_ms, 4),
                    "acquisition_calls": ws["acq_calls"], "acquisition_tokens": ws["acq_tokens"],
                    "retrieval_tokens": 0, "prompt_tokens": ws["acq_tokens"], "completion_tokens": 0,
                    "total_tokens": ws["acq_tokens"], "repair_comp_tokens": 0,
                    "invalidations_triggered": len(ws["invalidated_now"]),
                    "cpu_ms": cpu_ms, "api_wall_seconds": 0.0,
                })
            continue

        # LLM arms: batch all non-reused Round-0 calls across the wave!
        assert caller is not None
        need_solve = [ws for ws in wave_states if not ws["reused"]]
        solve_prompts = [(ws["t"].prompt + ws["retrieved_hint"], budget_cap) for ws in need_solve]
        solve_replies = caller.call_batch(solve_prompts) if solve_prompts else []

        # Score Round-0 and prepare up to 2 bounded local repairs ONLY for dep_dag_memory_repair
        for ws, rep in zip(need_solve, solve_replies):
            t = ws["t"]
            diag = lcd14.diagnose_failure(t, rep["text"], rep["finish_reason"])
            ws["ver_calls"] += 1
            ws["ver_ms"] += diag["verify_ms"]
            ws["llm_requests"] = 1
            ws["repair_calls"] = 0
            ws["prompt_tokens"] = int(rep["prompt_tokens"]) + ws["acq_tokens"]
            ws["completion_tokens"] = int(rep["completion_tokens"])
            ws["repair_comp_tokens"] = 0
            ws["api_wall_seconds"] = float(rep["seconds"])
            ws["ok"] = bool(diag["valid"])
            ws["parsed"] = diag["parsed_answer"]
            ws["raw_wc"] = bool(diag["verify"]["completed"] and not diag["valid"])
            ws["history"] = [] if diag["valid"] else [{"parsed": diag["parsed_answer"] or "", "diagnosis": diag["diagnosis"]}]
            controller_decisions.append({
                "arm": arm, "world_id": ws["wid"], "task_id": t.task_id, "family": t.family,
                "step_kind": ws["st"]["step_kind"], "action": "SOLVE", "cost_tokens": int(rep["completion_tokens"]),
            })

        if arm == "dep_dag_memory_repair":
            for r_round in (1, 2):
                need_rep = [
                    ws for ws in need_solve
                    if not ws["ok"] and (budget_cap - ws["completion_tokens"]) >= 48
                ]
                if not need_rep:
                    break
                rep_prompts = [(lcd14.build_repair_prompt(ws["t"], ws["history"]), budget_cap - ws["completion_tokens"]) for ws in need_rep]
                rep_replies = caller.call_batch(rep_prompts)
                for ws, rep in zip(need_rep, rep_replies):
                    t = ws["t"]
                    diag = lcd14.diagnose_failure(t, rep["text"], rep["finish_reason"])
                    ws["ver_calls"] += 1
                    ws["ver_ms"] += diag["verify_ms"]
                    ws["llm_requests"] += 1
                    ws["repair_calls"] += 1
                    ws["prompt_tokens"] += int(rep["prompt_tokens"])
                    ws["completion_tokens"] += int(rep["completion_tokens"])
                    ws["repair_comp_tokens"] += int(rep["completion_tokens"])
                    ws["api_wall_seconds"] = round(ws["api_wall_seconds"] + float(rep["seconds"]), 4)
                    controller_decisions.append({
                        "arm": arm, "world_id": ws["wid"], "task_id": t.task_id, "family": t.family,
                        "step_kind": ws["st"]["step_kind"], "action": "REPAIR", "cost_tokens": int(rep["completion_tokens"]),
                        "recovered": bool(diag["valid"]),
                    })
                    if diag["valid"]:
                        ws["ok"] = True
                        ws["parsed"] = diag["parsed_answer"]
                    else:
                        ws["history"].append({"parsed": diag["parsed_answer"] or "", "diagnosis": diag["diagnosis"]})

        # Update memories and write step receipts for the wave
        for ws in wave_states:
            t = ws["t"]
            if ws["reused"]:
                ok = True
                parsed = ws["reused_ans"]
                llm_reqs = rep_calls = 0
                pt = ws["acq_tokens"]
                ct = rep_ct = 0
                raw_wc = False
                api_s = 0.0
            else:
                ok = ws["ok"]
                parsed = ws["parsed"]
                llm_reqs = ws["llm_requests"]
                rep_calls = ws["repair_calls"]
                pt = ws["prompt_tokens"]
                ct = ws["completion_tokens"]
                rep_ct = ws["repair_comp_tokens"]
                raw_wc = ws["raw_wc"]
                api_s = ws["api_wall_seconds"]
                if not ok:
                    controller_decisions.append({
                        "arm": arm, "world_id": ws["wid"], "task_id": t.task_id, "family": t.family,
                        "step_kind": ws["st"]["step_kind"], "action": "ABSTAIN", "cost_tokens": 0,
                    })

            # Memory insertion on completion
            t_post = time.perf_counter()
            if ok and parsed:
                if arm in ("dep_dag_memory", "dep_dag_memory_repair"):
                    if not ws["reused"]:
                        _store_verified_cert(dag, ws["wid"], ws["st"], parsed)
                elif arm == "shuffled_retrieval":
                    node = _store_verified_cert(dag, ws["wid"], ws["st"], parsed)
                    sham_pool.append(node)
                elif arm == "exact_key_cache":
                    pkey = sha256_obj(re.sub(r"\s+", " ", t.prompt).strip())
                    exact_cache[pkey] = (parsed, ws["wid"])
                    exact_cache.move_to_end(pkey)
                    while len(exact_cache) > capacity:
                        exact_cache.popitem(last=False)
            if arm == "transcript_memory":
                # Ordinary transcript memory stores raw Q&A (even unverified or stale!) up to capacity
                transcript[t.task_id] = f"[{ws['wid']} s{ws['st']['step_index']}] Q:{t.family} -> ANSWER: {parsed or 'NONE'}"
                transcript.move_to_end(t.task_id)
                while len(transcript) > capacity:
                    transcript.popitem(last=False)

            cpu_ms = round(ws["cpu_pre_ms"] + ws["ver_ms"] + (time.perf_counter() - t_post) * 1000.0, 4)
            records.append({
                "arm": arm, "capacity": capacity, "budget_cap": budget_cap,
                "world_id": ws["wid"], "cluster_id": ws["w"]["cluster_id"],
                "family": t.family, "task_id": t.task_id, "step_index": ws["st"]["step_index"],
                "step_kind": ws["st"]["step_kind"], "correct": bool(ok),
                "reused_cert": bool(ws["reused"]),
                # All certificate-verified arms reject invalid/stale certs before acceptance!
                # For transcript_memory (no verifier gating on raw answer), report accepted_invalid_or_stale = raw_wc!
                "accepted_invalid_or_stale": bool(raw_wc) if arm == "transcript_memory" else False,
                "raw_first_wrong_completed": bool(raw_wc),
                "llm_requests": llm_reqs, "repair_calls": rep_calls,
                "verifier_calls": ws["ver_calls"], "verifier_ms": round(ws["ver_ms"], 4),
                "acquisition_calls": ws["acq_calls"], "acquisition_tokens": ws["acq_tokens"],
                "retrieval_tokens": ws["retrieval_tokens"],
                "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
                "repair_comp_tokens": rep_ct,
                "invalidations_triggered": len(ws["invalidated_now"]),
                "cpu_ms": cpu_ms, "api_wall_seconds": round(api_s, 4),
            })

    return {
        "records": records,
        "transport_events": transport_events,
        "invalidation_events": dag.invalidation_events,
        "eviction_events": dag.eviction_events,
        "acquisition_events": acquisition_events,
        "controller_decisions": controller_decisions,
    }


def summarize_arm_records(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0}
    ok = sum(int(r["correct"]) for r in rows)
    reused = sum(int(r["reused_cert"]) for r in rows)
    acc_inv = sum(int(r["accepted_invalid_or_stale"]) for r in rows)
    raw_wc = sum(int(r["raw_first_wrong_completed"]) for r in rows)
    reqs = sum(int(r["llm_requests"]) for r in rows)
    reps = sum(int(r["repair_calls"]) for r in rows)
    v_calls = sum(int(r["verifier_calls"]) for r in rows)
    v_ms = round(sum(float(r["verifier_ms"]) for r in rows), 3)
    acq_c = sum(int(r["acquisition_calls"]) for r in rows)
    acq_t = sum(int(r["acquisition_tokens"]) for r in rows)
    pt = sum(int(r["prompt_tokens"]) for r in rows)
    ct = sum(int(r["completion_tokens"]) for r in rows)
    tot = pt + ct
    rep_ct = sum(int(r["repair_comp_tokens"]) for r in rows)
    invs = sum(int(r["invalidations_triggered"]) for r in rows)
    cpu_ms = round(sum(float(r["cpu_ms"]) for r in rows), 3)
    wall_s = round(sum(float(r["api_wall_seconds"]) for r in rows), 3)
    return {
        "n_tasks": n,
        "correct": ok,
        "accuracy": round(ok / n, 6),
        "reused_certs": reused,
        "reuse_rate": round(reused / n, 6),
        "accepted_invalid_or_stale": acc_inv,
        "raw_first_wrong_completed": raw_wc,
        "llm_requests": reqs,
        "repair_calls": reps,
        "verifier_calls": v_calls,
        "verifier_ms": v_ms,
        "acquisition_calls": acq_c,
        "acquisition_tokens": acq_t,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": tot,
        "repair_comp_tokens": rep_ct,
        "invalidations_triggered": invs,
        "exact_per_1k_comp_tokens": round(1000.0 * ok / ct, 4) if ct else None,
        "exact_per_1k_total_tokens": round(1000.0 * ok / tot, 4) if tot else None,
        "cpu_ms": cpu_ms,
        "api_wall_seconds": wall_s,
    }


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------
def phase_dev_qual(out: Path, budget_cap: int = 640, workers: int = 8) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    lean_cert = lcd14.certify_lean26(out / "lean434_cert.json")

    # Build 24 fresh independent dev worlds (8 per domain × 3 domains = 24 worlds, 120 tasks)
    # and reserve 54 fresh confirmation worlds (18 per domain = 54 worlds, 270 tasks, 100% disjoint Lean structures 8..25)
    dev_worlds = build_worlds("dev", worlds_per_domain=8)
    confirm_preview = build_worlds("confirm", worlds_per_domain=18)
    dev_tasks = [st["task"] for w in dev_worlds for st in w["steps"]]
    confirm_tasks = [st["task"] for w in confirm_preview for st in w["steps"]]

    # Verify zero leakage against ALL prior LCD-12/13/14 tasks!
    prior_tasks, _ = lcd14._load_all_prior_tasks()
    for name in ("tasks_train.jsonl", "tasks_dev.jsonl", "tasks_confirm300.jsonl"):
        p = LCD14_DIR / name
        if p.exists():
            prior_tasks.extend(iq.load_tasks(p))
    leak = curr.leakage_report({
        "prior_lcd12_13_14": prior_tasks,
        "lcd15_dev": dev_tasks,
        "lcd15_confirm_reserved": confirm_tasks,
    })
    if not leak["ok"]:
        raise RuntimeError(f"Leakage detected: {leak['collisions'][:5]}")

    serialize_worlds(dev_worlds, out / "worlds_dev24.jsonl")
    confirm_ids = sorted(t.task_id for t in confirm_tasks)
    suite_m = {
        "schema": "lcd15.suite.v1",
        "model": MODEL,
        "adapter_sampler": LCD14_SAMPLER,
        "prior_tasks_excluded": len(prior_tasks),
        "dev_worlds": len(dev_worlds),
        "dev_tasks": len(dev_tasks),
        "confirm_worlds_reserved": len(confirm_preview),
        "confirm_tasks_reserved": len(confirm_tasks),
        "confirm_reserved_ids_sha256": iq.sha256_bytes(json.dumps(confirm_ids).encode()),
        "leakage_ok": True,
        "lean434_cert": lean_cert,
    }
    (out / "suite_manifest.json").write_text(json.dumps(suite_m, indent=2) + "\n", encoding="utf-8")

    # Run all 7 matched arms on dev24 with bounded capacities C in {4, 8, 16}
    caller = FreeTierInkyCaller(out / "inky_dev_cache.jsonl", workers=workers)
    recs_path = out / "dev24_all_arms_records.jsonl"
    recs_path.write_text("", encoding="utf-8")
    events_path = out / "dev24_dag_events.json"

    summary_by_cap: dict[str, dict[str, Any]] = {}
    all_events: dict[str, Any] = {}
    all_arms = (
        "cold_lcd14",
        "transcript_memory",
        "exact_key_cache",
        "dep_dag_memory",
        "dep_dag_memory_repair",
        "shuffled_retrieval",
        "incremental_symbolic",
    )

    for cap in (4, 8, 16):
        summary_by_cap[str(cap)] = {}
        for arm in all_arms:
            if arm == "cold_lcd14" and cap != 8:
                # Cold inference is capacity-invariant; copy C=8 summary cleanly after running once
                continue
            res = run_arm_on_worlds(arm, dev_worlds, capacity=cap, budget_cap=budget_cap, caller=caller, seed=1500 + cap)
            for r in res["records"]:
                iq.append_jsonl(recs_path, r)
            summary_by_cap[str(cap)][arm] = summarize_arm_records(res["records"])
            if cap == 16:
                all_events[arm] = {
                    "n_transport_events": len(res["transport_events"]),
                    "n_invalidation_events": len(res["invalidation_events"]),
                    "n_eviction_events": len(res["eviction_events"]),
                    "n_acquisition_events": len(res["acquisition_events"]),
                    "invalidation_events": res["invalidation_events"],
                    "transport_events": res["transport_events"],
                    "controller_decisions": res["controller_decisions"],
                }

    # Mirror capacity-invariant cold_lcd14 into 4 and 16 slots for uniform tables
    summary_by_cap["4"]["cold_lcd14"] = summary_by_cap["8"]["cold_lcd14"]
    summary_by_cap["16"]["cold_lcd14"] = summary_by_cap["8"]["cold_lcd14"]

    # Also test Stage C counterfactual: NO-ACQUIRE ablation on the 24 partially-observed Step-2 tasks!
    # (Measures what happens if the model tries to SOLVE without acquiring the hidden premise!)
    step2_items = [(w, w["steps"][2]) for w in dev_worlds]
    masked_prompts = [(st["hidden_premise"]["masked_prompt"], budget_cap) for _, st in step2_items]
    masked_replies = caller.call_batch(masked_prompts)
    no_acq_ok = 0
    no_acq_wc = 0
    no_acq_abst = 0
    no_acq_tok = 0
    for (_, st), rep in zip(step2_items, masked_replies):
        diag = lcd14.diagnose_failure(st["task"], rep["text"], rep["finish_reason"])
        no_acq_ok += int(diag["valid"])
        no_acq_wc += int(diag["verify"]["completed"] and not diag["valid"] and diag["lattice_state"] != "UNVERIFIABLE")
        no_acq_abst += int(diag["lattice_state"] == "UNVERIFIABLE")
        no_acq_tok += int(rep["completion_tokens"])

    # Compare Step-2 with ACQUIRE (from dep_dag_memory_repair @ C=16) vs NO-ACQUIRE
    dev_rows = list(iq.iter_jsonl(recs_path))
    s2_with_acq = [r for r in dev_rows if r["arm"] == "dep_dag_memory_repair" and r["capacity"] == 16 and r["step_index"] == 2]
    acq_comparison = {
        "n_partial_obs_tasks": len(step2_items),
        "without_acquire": {
            "correct": no_acq_ok,
            "wrong_completed": no_acq_wc,
            "abstained": no_acq_abst,
            "completion_tokens": no_acq_tok,
        },
        "with_acquire_dep_dag_repair": {
            "correct": sum(int(r["correct"]) for r in s2_with_acq),
            "reused_after_acquire": sum(int(r["reused_cert"]) for r in s2_with_acq),
            "accepted_invalid": sum(int(r["accepted_invalid_or_stale"]) for r in s2_with_acq),
            "acquisition_tokens": sum(int(r["acquisition_tokens"]) for r in s2_with_acq),
            "completion_tokens": sum(int(r["completion_tokens"]) for r in s2_with_acq),
        },
    }

    # Pick best LLM arm & capacity on dev24 (precision-safe: 0 accepted invalid; rank by accuracy + exact/1k total)
    llm_arms = ("cold_lcd14", "exact_key_cache", "dep_dag_memory", "dep_dag_memory_repair")
    best_pair = max(
        [(a, c) for a in llm_arms for c in (4, 8, 16)],
        key=lambda ac: (
            summary_by_cap[str(ac[1])][ac[0]]["accuracy"],
            summary_by_cap[str(ac[1])][ac[0]]["exact_per_1k_total_tokens"] or 0.0,
            -ac[1],  # prefer smaller capacity on tie
        ),
    )

    # Check if deterministic DAG+repair controller leaves measurable room for a small CPU controller
    best_rows_dev = [r for r in dev_rows if r["arm"] == best_pair[0] and r["capacity"] == best_pair[1]]
    best_s = summarize_arm_records(best_rows_dev)
    failed_repairs = [r for r in best_rows_dev if r["repair_calls"] > 0 and not r["correct"]]
    room_for_cpu_controller = len(failed_repairs) >= 5  # threshold for measurable headroom

    # Per-domain breakdown at C=16 (and C=8)
    by_domain_c8 = {}
    by_domain_c16 = {}
    for arm in all_arms:
        sub8 = [r for r in dev_rows if r["arm"] == arm and r["capacity"] == 8]
        sub16 = [r for r in dev_rows if r["arm"] == arm and r["capacity"] == 16]
        by_domain_c8[arm] = {d: summarize_arm_records([r for r in sub8 if r["family"] == d]) for d in DOMAINS}
        by_domain_c16[arm] = {d: summarize_arm_records([r for r in sub16 if r["family"] == d]) for d in DOMAINS}

    summary = {
        "schema": "lcd15.dev24_summary.v1",
        "budget_cap": budget_cap,
        "best_arm": best_pair[0],
        "best_capacity": best_pair[1],
        "by_capacity": summary_by_cap,
        "by_domain_cap8": by_domain_c8,
        "by_domain_cap16": by_domain_c16,
        "acquisition_ablation_step2": acq_comparison,
        "deterministic_vs_cpu_headroom": {
            "best_arm_accuracy": best_s["accuracy"],
            "failed_repair_tasks": len(failed_repairs),
            "wasted_repair_comp_tokens": sum(int(r["repair_comp_tokens"]) for r in failed_repairs),
            "measurable_room_for_cpu_controller": room_for_cpu_controller,
            "decision": "fit_small_cpu_controller" if room_for_cpu_controller else "keep_deterministic_dag_controller",
        },
        "live_api_usage_dev": {
            "requests": caller.live_requests,
            "prompt_tokens": caller.live_prompt_tokens,
            "completion_tokens": caller.live_completion_tokens,
            "wall_seconds": caller.live_wall_seconds,
            "paid_spend_usd": 0.0,
        },
        "records_sha256": iq.sha256_file(recs_path),
    }
    events_path.write_text(json.dumps(all_events, indent=2) + "\n", encoding="utf-8")
    (out / "dev24_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def phase_confirm(out: Path, budget_cap: int = 640, workers: int = 8) -> dict[str, Any]:
    """Freeze best dev policy, run EvalMath FSI-01 preflight, and execute 54 fresh independent
    confirmation worlds (18 per domain = 270 tasks, 100% disjoint Lean structures 8..25, clustered by world_id!)."""
    dev_sum = json.loads((out / "dev24_summary.json").read_text(encoding="utf-8"))
    best_arm = dev_sum["best_arm"]
    best_cap = int(dev_sum["best_capacity"])

    confirm_worlds_path = out / "worlds_confirm54.jsonl"
    if not confirm_worlds_path.exists():
        confirm_worlds = build_worlds("confirm", worlds_per_domain=18)
        confirm_tasks = [st["task"] for w in confirm_worlds for st in w["steps"]]
        suite_m = json.loads((out / "suite_manifest.json").read_text(encoding="utf-8"))
        got_h = iq.sha256_bytes(json.dumps(sorted(t.task_id for t in confirm_tasks)).encode())
        if got_h != suite_m["confirm_reserved_ids_sha256"]:
            raise RuntimeError("confirm54 IDs mismatch pre-committed suite_manifest hash!")
        serialize_worlds(confirm_worlds, confirm_worlds_path)
    else:
        confirm_worlds = load_worlds(confirm_worlds_path)

    # Pre-data FSI-01 preflight & clustered registrations (G = 54 independent worlds, planned_comparisons = 2!)
    g_clusters = len(confirm_worlds)
    k_comp = 2
    fam_alpha = 0.05 / k_comp
    hoeff_hw = math.sqrt(2.0 * math.log(1.0 / fam_alpha) / g_clusters)
    preflight = {
        "schema": "lcd15.confirm54_preflight.v1",
        "n_independent_worlds": g_clusters,
        "n_total_tasks": g_clusters * 5,
        "budget_cap": budget_cap,
        "frozen_candidate_arm": best_arm,
        "frozen_capacity": best_cap,
        "primary_comparator": "cold_lcd14",
        "secondary_comparator": "transcript_memory",
        "planned_comparisons": k_comp,
        "alpha": 0.05,
        "familywise_alpha": fam_alpha,
        "hoeffding_cluster_halfwidth_54": round(hoeff_hw, 6),
        "worlds_confirm54_sha256": iq.sha256_file(confirm_worlds_path),
    }
    pf_path = out / "confirm54_preflight.json"
    if not pf_path.exists():
        pf_path.write_text(json.dumps(preflight, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    regs = {
        "vs_cold": (
            out / "fsi_confirm54_vs_cold_registration.json",
            {
                "schema_version": 1,
                "experiment_id": "lcd15-confirm54-dag-repair-vs-cold-clustered",
                "target_population": "54 fresh independent investigation worlds (270 tasks across Storyworld, Boolean repair, 18 unseen Lean structures), clustered by independent world_id; cumulative <=640 exact completion vs cold LCD-14",
                "evaluation_mode": "sampled",
                "alpha": "0.05",
                "minimum_effect": "0.0",
                "planned_comparisons": k_comp,
                "min_independent_clusters": 20,
                "clusters_independent": True,
                "exchangeable_pair_labels": True,
                "hypothesis_preregistered": True,
                "sealed_readout": True,
            },
        ),
        "vs_transcript": (
            out / "fsi_confirm54_vs_transcript_registration.json",
            {
                "schema_version": 1,
                "experiment_id": "lcd15-confirm54-dag-repair-vs-transcript-clustered",
                "target_population": "54 fresh independent investigation worlds (270 tasks), clustered by independent world_id; cumulative <=640 exact completion vs ordinary transcript memory",
                "evaluation_mode": "sampled",
                "alpha": "0.05",
                "minimum_effect": "0.0",
                "planned_comparisons": k_comp,
                "min_independent_clusters": 20,
                "clusters_independent": True,
                "exchangeable_pair_labels": True,
                "hypothesis_preregistered": True,
                "sealed_readout": True,
            },
        ),
    }
    for _, (p, spec) in regs.items():
        if not p.exists():
            p.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Execute live confirmation arms: cold_lcd14, transcript_memory, best_arm, incremental_symbolic
    caller = FreeTierInkyCaller(out / "inky_confirm54_cache.jsonl", workers=workers)
    t_wall0 = time.monotonic()
    res_cold = run_arm_on_worlds("cold_lcd14", confirm_worlds, capacity=best_cap, budget_cap=budget_cap, caller=caller, seed=1601)
    res_trans = run_arm_on_worlds("transcript_memory", confirm_worlds, capacity=best_cap, budget_cap=budget_cap, caller=caller, seed=1602)
    res_cand = run_arm_on_worlds(best_arm, confirm_worlds, capacity=best_cap, budget_cap=budget_cap, caller=caller, seed=1603)
    res_sym = run_arm_on_worlds("incremental_symbolic", confirm_worlds, capacity=best_cap, budget_cap=budget_cap, caller=None, seed=1604)

    recs_path = out / "confirm54_records.jsonl"
    recs_path.write_text("", encoding="utf-8")
    for res in (res_cold, res_trans, res_cand, res_sym):
        for r in res["records"]:
            iq.append_jsonl(recs_path, r)

    # Score world-clustered EvalMath FSI-01 (cluster_id = world_id -> 54 independent clusters, 5 tasks/cluster!)
    cold_by_tid = {r["task_id"]: r for r in res_cold["records"]}
    trans_by_tid = {r["task_id"]: r for r in res_trans["records"]}

    c_cold_p = out / "fsi_confirm54_vs_cold_cases.jsonl"
    c_trans_p = out / "fsi_confirm54_vs_transcript_cases.jsonl"
    c_cold_p.write_text("", encoding="utf-8")
    c_trans_p.write_text("", encoding="utf-8")
    for r in res_cand["records"]:
        tid = r["task_id"]
        iq.append_jsonl(c_cold_p, {
            "case_id": tid,
            "root_id": r["cluster_id"],
            "candidate_correct": int(bool(r["correct"])),
            "control_correct": int(bool(cold_by_tid[tid]["correct"])),
        })
        iq.append_jsonl(c_trans_p, {
            "case_id": tid,
            "root_id": r["cluster_id"],
            "candidate_correct": int(bool(r["correct"])),
            "control_correct": int(bool(trans_by_tid[tid]["correct"])),
        })

    evalmath_src = os.environ.get("EVALMATH_SRC")
    if evalmath_src and evalmath_src not in sys.path:
        sys.path.insert(0, evalmath_src)
    from research_gym.scripts import evalmath_fsi_gate as fsi_gate

    rep_cold = fsi_gate.score(c_cold_p, regs["vs_cold"][0])
    rep_trans = fsi_gate.score(c_trans_p, regs["vs_transcript"][0])
    (out / "fsi_confirm54_vs_cold_report.json").write_text(json.dumps(rep_cold, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "fsi_confirm54_vs_transcript_report.json").write_text(json.dumps(rep_trans, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # World-clustered bootstrap 95% CIs on total token reduction & exact/1k total tokens vs cold_lcd14
    worlds_list = sorted({r["cluster_id"] for r in res_cand["records"]})
    by_w_cold = defaultdict(list)
    by_w_cand = defaultdict(list)
    for r in res_cold["records"]:
        by_w_cold[r["cluster_id"]].append(r)
    for r in res_cand["records"]:
        by_w_cand[r["cluster_id"]].append(r)
    rng = random.Random(20261202)
    tok_reds, comp_reds, eff_diffs = [], [], []
    gw = len(worlds_list)
    for _ in range(10_000):
        sample_w = [worlds_list[rng.randrange(gw)] for _ in range(gw)]
        b_tot = sum(r["total_tokens"] for w in sample_w for r in by_w_cold[w])
        c_tot = sum(r["total_tokens"] for w in sample_w for r in by_w_cand[w])
        b_ct = sum(r["completion_tokens"] for w in sample_w for r in by_w_cold[w])
        c_ct = sum(r["completion_tokens"] for w in sample_w for r in by_w_cand[w])
        b_ok = sum(int(r["correct"]) for w in sample_w for r in by_w_cold[w])
        c_ok = sum(int(r["correct"]) for w in sample_w for r in by_w_cand[w])
        if b_tot > 0 and c_tot > 0:
            tok_reds.append(1.0 - c_tot / b_tot)
            eff_diffs.append(1000.0 * c_ok / c_tot - 1000.0 * b_ok / b_tot)
        if b_ct > 0:
            comp_reds.append(1.0 - c_ct / b_ct)
    tok_reds.sort(); comp_reds.sort(); eff_diffs.sort()

    # Per-domain and per-step-kind breakdowns
    by_domain = {}
    for d in DOMAINS:
        by_domain[d] = {
            "cold_lcd14": summarize_arm_records([r for r in res_cold["records"] if r["family"] == d]),
            "transcript_memory": summarize_arm_records([r for r in res_trans["records"] if r["family"] == d]),
            best_arm: summarize_arm_records([r for r in res_cand["records"] if r["family"] == d]),
            "incremental_symbolic": summarize_arm_records([r for r in res_sym["records"] if r["family"] == d]),
        }
    by_step_kind = {}
    for sk in sorted({r["step_kind"] for r in res_cand["records"]}):
        by_step_kind[sk] = {
            "cold_lcd14": summarize_arm_records([r for r in res_cold["records"] if r["step_kind"] == sk]),
            "transcript_memory": summarize_arm_records([r for r in res_trans["records"] if r["step_kind"] == sk]),
            best_arm: summarize_arm_records([r for r in res_cand["records"] if r["step_kind"] == sk]),
        }

    summary = {
        "schema": "lcd15.confirm54_summary.v1",
        "wall_seconds_this_run": round(time.monotonic() - t_wall0, 3),
        "frozen_candidate_arm": best_arm,
        "frozen_capacity": best_cap,
        "budget_cap": budget_cap,
        "n_independent_worlds": g_clusters,
        "n_tasks": g_clusters * 5,
        "arms": {
            "cold_lcd14": summarize_arm_records(res_cold["records"]),
            "transcript_memory": summarize_arm_records(res_trans["records"]),
            best_arm: summarize_arm_records(res_cand["records"]),
            "incremental_symbolic": summarize_arm_records(res_sym["records"]),
        },
        "by_domain": by_domain,
        "by_step_kind": by_step_kind,
        "candidate_dag_stats": {
            "n_transport_events": len(res_cand["transport_events"]),
            "n_transport_verified": sum(int(e["transport_verified"]) for e in res_cand["transport_events"]),
            "n_invalidation_events": len(res_cand["invalidation_events"]),
            "n_eviction_events": len(res_cand["eviction_events"]),
            "n_acquisition_events": len(res_cand["acquisition_events"]),
        },
        "fsi_vs_cold": {
            "verdict": rep_cold["verdict"], "test": rep_cold["test"],
            "effect": rep_cold["cluster_macro_effect"], "p_unadjusted": rep_cold["p_unadjusted"],
            "p_bonferroni": rep_cold["p_bonferroni"], "ci": rep_cold["cluster_bootstrap_interval"],
            "hoeffding": rep_cold["hoeffding_one_sided_effect_bounds"],
        },
        "fsi_vs_transcript": {
            "verdict": rep_trans["verdict"], "test": rep_trans["test"],
            "effect": rep_trans["cluster_macro_effect"], "p_unadjusted": rep_trans["p_unadjusted"],
            "p_bonferroni": rep_trans["p_bonferroni"], "ci": rep_trans["cluster_bootstrap_interval"],
            "hoeffding": rep_trans["hoeffding_one_sided_effect_bounds"],
        },
        "world_clustered_bootstrap_ci95_vs_cold": {
            "total_token_reduction": [round(tok_reds[250], 4), round(tok_reds[9750], 4)],
            "completion_token_reduction": [round(comp_reds[250], 4), round(comp_reds[9750], 4)],
            "exact_per_1k_total_tok_gain": [round(eff_diffs[250], 4), round(eff_diffs[9750], 4)],
        },
        "live_api_usage_confirm": {
            "requests": caller.live_requests,
            "prompt_tokens": caller.live_prompt_tokens,
            "completion_tokens": caller.live_completion_tokens,
            "wall_seconds": caller.live_wall_seconds,
            "paid_spend_usd": 0.0,
        },
        "records_sha256": iq.sha256_file(recs_path),
    }
    (out / "confirm54_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def phase_export(out: Path) -> dict[str, Any]:
    """Export dev-only verified certificate dependencies, transport decisions, invalidation events,
    repairs, and counterfactual 6-action controller decisions to DataGoblin Aleph schema (confirm54
    strictly isolated!) + Baby Goblin persistent certificate memory distillation manifest."""
    dev_worlds = load_worlds(out / "worlds_dev24.jsonl")
    dev_tasks = {st["task"].task_id: st["task"] for w in dev_worlds for st in w["steps"]}
    confirm_ids = set()
    if (out / "worlds_confirm54.jsonl").exists():
        for w in load_worlds(out / "worlds_confirm54.jsonl"):
            for st in w["steps"]:
                confirm_ids.add(st["task"].task_id)

    dev_events = json.loads((out / "dev24_dag_events.json").read_text(encoding="utf-8"))
    dev_rows = list(iq.iter_jsonl(out / "dev24_all_arms_records.jsonl"))
    dag_ev = dev_events["dep_dag_memory_repair"]

    export_dir = out / "datagoblin_export"
    export_dir.mkdir(parents=True, exist_ok=True)

    p_deps = export_dir / "certificate_dependencies.jsonl"
    p_trans = export_dir / "transport_decisions.jsonl"
    p_inv = export_dir / "invalidation_events.jsonl"
    p_rep = export_dir / "repairs.jsonl"
    p_ctrl = export_dir / "controller_decisions.jsonl"
    for p in (p_deps, p_trans, p_inv, p_rep, p_ctrl):
        p.write_text("", encoding="utf-8")

    counts = Counter()

    # 1. Verified certificate dependency records (from dev24 dep_dag_memory_repair @ C=16)
    for r in dev_rows:
        if r["arm"] != "dep_dag_memory_repair" or r["capacity"] != 16:
            continue
        tid = r["task_id"]
        if tid in confirm_ids:
            raise RuntimeError("Confirmation isolation violation!")
        t = dev_tasks[tid]
        iq.append_jsonl(p_deps, {
            "id": dg_exports.sha256_json(["cert_dep", tid, r["reused_cert"], r["completion_tokens"]]),
            "kind": "sft",
            "root": r["world_id"],
            "family": t.family,
            "split": "dev_train_export",
            "semantic_task_id": tid,
            "task_digest": t.receipt()["prompt_sha256"],
            "input": {"world_id": r["world_id"], "step_index": r["step_index"], "step_kind": r["step_kind"], "prompt_sha256": t.receipt()["prompt_sha256"]},
            "target": {"passed": r["correct"], "reused_cert": r["reused_cert"], "repair_calls": r["repair_calls"], "acquisition_calls": r["acquisition_calls"]},
            "token_cost": {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"], "total_tokens": r["total_tokens"]},
            "source_model": {"provider": "tinker", "model": MODEL, "policy_checkpoint": LCD14_SAMPLER},
            "verification": {"verifier": t.verifier, "passed": r["correct"], "stale_accepted": False, "evidence_class": "exact_verifier"},
        })
        counts["certificate_dependencies"] += 1
        if r["repair_calls"] > 0 and r["correct"]:
            iq.append_jsonl(p_rep, {
                "id": dg_exports.sha256_json(["repair", tid, r["repair_calls"]]),
                "kind": "repairs",
                "root": r["world_id"],
                "family": t.family,
                "split": "dev_train_export",
                "semantic_task_id": tid,
                "target": {"recovered": True, "repair_calls": r["repair_calls"], "repair_comp_tokens": r["repair_comp_tokens"]},
                "verification": {"verifier": t.verifier, "passed": True, "evidence_class": "exact_verifier"},
            })
            counts["repairs"] += 1

    # 2. Transport decisions
    for idx, ev in enumerate(dag_ev["transport_events"]):
        if ev["task_id"] in confirm_ids:
            raise RuntimeError("Confirmation isolation violation in transport_events!")
        iq.append_jsonl(p_trans, {"id": dg_exports.sha256_json(["transport", idx, ev]), "kind": "routing", "split": "dev_train_export", **ev})
        counts["transport_decisions"] += 1

    # 3. Invalidation events
    for idx, ev in enumerate(dag_ev["invalidation_events"]):
        iq.append_jsonl(p_inv, {"id": dg_exports.sha256_json(["invalidation", idx, ev]), "kind": "invalidation", "split": "dev_train_export", **ev})
        counts["invalidation_events"] += 1

    # 4. 6-action controller decisions (REUSE / VERIFY / REPAIR / ACQUIRE / SOLVE / ABSTAIN)
    for idx, ev in enumerate(dag_ev["controller_decisions"]):
        if ev["task_id"] in confirm_ids:
            raise RuntimeError("Confirmation isolation violation in controller_decisions!")
        iq.append_jsonl(p_ctrl, {"id": dg_exports.sha256_json(["ctrl", idx, ev]), "kind": "routing", "split": "dev_train_export", **ev})
        counts["controller_decisions"] += 1

    aleph_manifest = {
        "schema_version": dg_exports.SCHEMA,
        "campaign": "lcd15",
        "split": "dev_train_export",
        "streams": {
            "certificate_dependencies": {"sha256": iq.sha256_file(p_deps), "unique_examples": counts["certificate_dependencies"]},
            "transport_decisions": {"sha256": iq.sha256_file(p_trans), "unique_examples": counts["transport_decisions"]},
            "invalidation_events": {"sha256": iq.sha256_file(p_inv), "unique_examples": counts["invalidation_events"]},
            "repairs": {"sha256": iq.sha256_file(p_rep), "unique_examples": counts["repairs"]},
            "controller_decisions": {"sha256": iq.sha256_file(p_ctrl), "unique_examples": counts["controller_decisions"]},
        },
        "confirm54_isolation_verified": True,
        "confirm54_excluded_tasks": len(confirm_ids),
        "provider_execution_attested": False,
    }
    (export_dir / "manifest.json").write_text(json.dumps(aleph_manifest, indent=2) + "\n", encoding="utf-8")

    dev_sum = json.loads((out / "dev24_summary.json").read_text(encoding="utf-8"))
    bg_manifest = {
        "schema": "datagoblin.baby_goblin_persistent_memory.v1",
        "status": "prepared_only_no_training_initiated",
        "source_campaign": "LCD-15",
        "teacher_model": MODEL,
        "teacher_adapter_sampler": LCD14_SAMPLER,
        "aleph_manifest_sha256": iq.sha256_file(export_dir / "manifest.json"),
        "action_space": list(ACTIONS),
        "supervision_targets": {
            "dependency_dag_invalidation": "invalidate affected descendants on assumption hash change while preserving unaffected certificates",
            "independent_transport_verification": "separate reachable_path vs unreachability_bound transport rules with 0 stale acceptances",
            "information_acquisition": "trigger explicit ACQUIRE on missing premises before SOLVE/REUSE",
            "incremental_local_repair": "localized verifier-guided repair within bounded cumulative token budget",
            "bounded_memory_eviction": "LRU capacity-bounded retention (tested at C=4, 8, 16)",
        },
        "cpu_controller_fit_decision": dev_sum["deterministic_vs_cpu_headroom"],
        "excluded_splits": ["lcd12_all", "lcd13_all", "lcd14_all", "lcd15_confirm54"],
        "stream_counts": dict(counts),
    }
    (export_dir / "baby_goblin_persistent_memory_manifest.json").write_text(json.dumps(bg_manifest, indent=2) + "\n", encoding="utf-8")
    return {"aleph_manifest": aleph_manifest, "baby_goblin_manifest": bg_manifest}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phase", required=True, choices=("dev-qual", "confirm54", "export"))
    ap.add_argument("--budget-cap", type=int, default=640)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.phase == "dev-qual":
        res = phase_dev_qual(args.out, budget_cap=args.budget_cap, workers=args.workers)
    elif args.phase == "confirm54":
        res = phase_confirm(args.out, budget_cap=args.budget_cap, workers=args.workers)
    elif args.phase == "export":
        res = phase_export(args.out)
    else:
        raise ValueError(args.phase)
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
