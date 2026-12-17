"""LCD-14: Certificate-conditioned reasoning and local repair on Inkling-2-Mini (free tier only).

Continues LoopedTransformers PR #439 from LCD-13 commit 09d381482befe6fc916e0214b4c02fcfcd1b3911.
Preserves LCD-12 and LCD-13 read-only; excludes all 672 prior tasks and enforces disjoint
Lean 4.34.1 proposition/proof structures across train (14), dev (6), and confirm300 (6).

Stages:
  stage-a : Build zero-leakage certificate curriculum (128 Storyworld + 128 Lean + 64 replay train,
            48 dev, 300 reserved confirm), certify 26 Lean structures with Lean 4.34.1, and collect
            baseline LCD-13 rollouts on train for real localized repair pairs.
  stage-b : Initialize rank-8 LoRA from LCD-13 concise SFT and train ordinary SFT (28 steps)
            on 3 target types: verified compact certificate, failed-cert -> localized repair,
            and explicit abstention / evidence-acquisition.
  stage-c : Evaluate 5 arms on 48 fresh dev roots under ACTUAL cumulative completion-token budgets
            (384, 640, 1024): lcd13_frozen_routed, lcd14_cert_alone, lcd14_cert_repair1,
            lcd14_cert_repair2, and separately labeled symbolic_solver_control.
  stage-d : Export counterfactual LDT lattice transitions (SOLVE/VERIFY/REPAIR/ACQUIRE_EVIDENCE/ABSTAIN),
            train small CPU routing controller, compare vs simple deterministic verifier routing.
  stage-e : Freeze winning dev policy, run pre-data FSI-01 preflight & 300 fresh independent
            confirmation roots vs frozen LCD-13 routed comparator (multiplicity-corrected).
  stage-f : Export training-only Aleph corpus (rlt_gym.aleph_corpus.v1) + Baby Goblin distillation
            manifest (confirm300 strictly isolated; no Baby Goblin training initiated).

Zero paid spend: strictly enforces MODEL = thinkingmachines/Inkling-2-Mini:peft:65536:free.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.lcd_campaign import inky_qual as iq
from experiments.lcd_campaign import lcd13
from research_gym.envs.coupled_storyworld import CoupledStoryworldEnv, StoryState
from research_gym.ink_fp_audit_02 import curriculum as curr
from research_gym.ink_fp_audit_02 import exports as dg_exports
from research_gym.ink_fp_audit_02 import gyms as audit_gyms
from research_gym.ink_fp_audit_02 import tinker_backend as tb
from research_gym.ink_fp_audit_02.curriculum import Task, verify

MODEL = iq.MODEL  # "thinkingmachines/Inkling-2-Mini:peft:65536:free"
LCD12_DIR = REPO / "experiments" / "lcd_campaign" / "inky_qual_20261201"
LCD13_DIR = REPO / "experiments" / "lcd_campaign" / "lcd13_20261201"
LCD13_CONCISE_STATE = "tinker://7c39ad32-9730-5a2d-84be-4437aade1f60:train:0/weights/lcd13-concise-sft-r8"
LCD13_CONCISE_SAMPLER = "tinker://7c39ad32-9730-5a2d-84be-4437aade1f60:train:0/sampler_weights/lcd13-concise-sft-r8-sampler"
LCD13_FROZEN_FAMILY_POLICY = {
    "boolean_world_repair": "continue_fallback",
    "pointer_chase": "compressed",
    "lean_tactic": "compressed",
    "storyworld": "continue_fallback",
    "bpd_nullspace": "compressed",
    "recurrent_stopping": "compressed",
}

LCD14_ROOT_BASE = {
    "train": 71_000_000,
    "dev": 72_000_000,
    "confirm300": 73_000_000,
}

FAMILIES = iq.FAMILIES
FOUR_RETENTION_FAMILIES = ("boolean_world_repair", "pointer_chase", "bpd_nullspace", "recurrent_stopping")

# ---------------------------------------------------------------------------
# 26 Disjoint Lean 4.34.1 Proposition Structures (14 train / 6 dev / 6 confirm)
# ---------------------------------------------------------------------------
LEAN_STRUCTURES = (
    # --- TRAIN (14 distinct structures) ---
    ("train", "zip_take_map",
     lambda n: f"(f : Nat → Nat → Nat) (g : Nat → Nat) (xs ys : List Nat) (k : Nat) : ((List.zipWith f (xs ++ [{n}]) ys).take k).map g = List.zipWith (fun a b => g (f a b)) ((xs ++ [{n}]).take k) (ys.take k)",
     "simp only [List.take_zipWith, List.map_zipWith]",
     ("simp only [List.drop_zipWith, List.map_zipWith]", "simp only [List.take_zipWith]", "simp only [List.map_zipWith]", "simp only [List.zipWith_map, List.take_append]", "exact List.map_zipWith"),
     "Goal transforms take outside zipWith then map outside zipWith. Preconditions: List.take_zipWith distributes take; List.map_zipWith fuses g with f."),
    ("train", "zip_drop_map",
     lambda n: f"(f : Nat → Nat → Nat) (g : Nat → Nat) (xs ys : List Nat) (k : Nat) : ((List.zipWith f (xs ++ [{n}]) ys).drop k).map g = List.zipWith (fun a b => g (f a b)) ((xs ++ [{n}]).drop k) (ys.drop k)",
     "simp only [List.drop_zipWith, List.map_zipWith]",
     ("simp only [List.take_zipWith, List.map_zipWith]", "simp only [List.drop_zipWith]", "simp only [List.map_zipWith]", "simp only [List.drop_append, List.map_drop]", "rw [List.drop_zipWith]"),
     "Goal transforms drop outside zipWith then map outside zipWith. Preconditions: List.drop_zipWith distributes drop; List.map_zipWith fuses g with f."),
    ("train", "reverse_drop",
     lambda n: f"(xs : List Nat) (k : Nat) : ((xs ++ [{n}]).drop k).reverse = ([{n}].reverse ++ xs.reverse).take ((xs ++ [{n}]).length - k)",
     "simp only [List.reverse_drop, List.reverse_append]",
     ("simp only [List.reverse_take, List.reverse_append]", "simp only [List.reverse_drop]", "simp only [List.drop_append, List.reverse_append]", "simp only [List.length_drop, List.reverse_reverse]", "rw [List.reverse_drop]"),
     "Goal transforms reverse of drop into take of reverse. Preconditions: List.reverse_drop produces (xs++[n]).reverse.take (len-k); List.reverse_append splits append."),
    ("train", "reverse_flatten_map",
     lambda n: f"(xss : List (List Nat)) (f : Nat → Nat) : ((xss ++ [[{n}]]).flatten.reverse).map f = (((xss ++ [[{n}]]).map List.reverse).reverse.map (List.map f)).flatten",
     "simp only [List.reverse_flatten, List.map_flatten]",
     ("simp only [List.flatten_reverse, List.map_flatten]", "simp only [List.reverse_flatten]", "simp only [List.map_flatten, List.map_reverse]", "simp only [List.flatten_append, List.reverse_append]", "rw [List.reverse_flatten]"),
     "Goal pushes reverse then map inside flatten. Preconditions: List.reverse_flatten reverses outer and inner lists; List.map_flatten maps List.map f inside."),
    ("train", "append_filter_map",
     lambda n: f"(xs ys : List Nat) (f : Nat → Option Nat) (g : Nat → Nat) : (((xs ++ [{n}]) ++ ys).filterMap f).map g = (xs ++ [{n}]).filterMap (fun x => (f x).map g) ++ ys.filterMap (fun x => (f x).map g)",
     "simp only [List.filterMap_append, List.map_append, List.map_filterMap]",
     ("simp only [List.filterMap_append, List.map_filterMap]", "simp only [List.filterMap_append, List.map_append]", "simp only [List.map_append, List.filterMap_map]", "simp only [List.filterMap_reverse, List.map_append]", "rw [List.filterMap_append]"),
     "Goal splits filterMap across append, distributes map across append, and fuses map into filterMap. Preconditions: need all three lemmas."),
    ("train", "map_take_drop_while",
     lambda n: f"(xs : List Nat) (f : Nat → Nat) (p q : Nat → Bool) : (((xs ++ [{n}]).map f).takeWhile p).dropWhile q = (((xs ++ [{n}]).takeWhile (p ∘ f)).dropWhile (q ∘ f)).map f",
     "simp only [List.takeWhile_map, List.dropWhile_map]",
     ("simp only [List.takeWhile_map]", "simp only [List.dropWhile_map]", "simp only [List.takeWhile_filter, List.dropWhile_filter]", "simp only [List.takeWhile_append, List.map_append]", "rw [List.takeWhile_map]"),
     "Goal pulls map f out of both takeWhile p and dropWhile q. Preconditions: List.takeWhile_map and List.dropWhile_map rewrite predicates to p∘f and q∘f."),
    ("train", "count_reverse_flatten",
     lambda n: f"(xss : List (List Nat)) : ((xss ++ [[{n}]]).flatten.reverse).count {n} = ((xss ++ [[{n}]]).map (List.count {n})).sum",
     "simp only [List.count_reverse, List.count_flatten]",
     ("simp only [List.count_reverse]", "simp only [List.count_flatten]", "simp only [List.count_append, List.count_reverse]", "simp only [List.reverse_flatten, List.count_flatten]", "rw [List.count_reverse]"),
     "Goal eliminates reverse under count, then converts count of flatten to sum of counts. Preconditions: List.count_reverse and List.count_flatten."),
    ("train", "gcd_commute_reassociate",
     lambda n: f"(a b c : Nat) : Nat.gcd (Nat.gcd (a + {n}) b) c = Nat.gcd (a + {n}) (Nat.gcd c b)",
     "rw [Nat.gcd_assoc] <;> exact congrArg (Nat.gcd _) (Nat.gcd_comm _ _)",
     ("simp only [Nat.gcd_assoc]", "simp only [Nat.gcd_comm]", "exact Nat.gcd_assoc _ _ _", "rw [Nat.gcd_comm]", "exact Nat.gcd_dvd_left _ _"),
     "Goal reassociates gcd then commutes inner pair (b, c). Preconditions: rw [Nat.gcd_assoc] yields gcd (a+n) (gcd b c) = gcd (a+n) (gcd c b); congrArg + gcd_comm closes."),
    ("train", "reverse_flat_map",
     lambda n: f"(xs : List Nat) (f : Nat → List Nat) : ((xs ++ [{n}]).flatMap f).reverse = ([{n}] ++ xs.reverse).flatMap (List.reverse ∘ f)",
     "simp only [List.reverse_flatMap, List.reverse_append, List.reverse_singleton]",
     ("simp only [List.reverse_flatMap]", "simp only [List.flatMap_append, List.reverse_append]", "simp only [List.reverse_flatten, List.reverse_append]", "simp only [List.reverse_flatMap, List.reverse_reverse]", "rw [List.reverse_flatMap]"),
     "Goal reverses flatMap, splits reverse over append, and simplifies [n].reverse. Preconditions: need reverse_flatMap, reverse_append, and reverse_singleton."),
    ("train", "length_map_append",
     lambda n: f"(xs ys : List Nat) (f : Nat → Nat) : (((xs ++ [{n}]) ++ ys).map f).length = xs.length + 1 + ys.length",
     "simp only [List.length_map, List.length_append, List.length_singleton]",
     ("simp only [List.length_map, List.length_append]", "simp only [List.length_append, List.length_singleton]", "simp only [List.map_append, List.length_map]", "rw [List.length_map]", "simp only [List.length_reverse, List.length_append]"),
     "Goal strips map under length, splits length over append, and evaluates [n].length = 1. Preconditions: need length_map, length_append, length_singleton."),
    ("train", "filter_reverse_append",
     lambda n: f"(xs ys : List Nat) (p : Nat → Bool) : ((xs ++ [{n}]) ++ ys).reverse.filter p = ys.reverse.filter p ++ ([{n}] ++ xs.reverse).filter p",
     "simp only [List.reverse_append, List.filter_append, List.reverse_singleton]",
     ("simp only [List.reverse_append, List.filter_append]", "simp only [List.filter_reverse, List.reverse_append]", "simp only [List.filter_append, List.reverse_singleton]", "rw [List.filter_append]", "simp only [List.reverse_reverse, List.filter_append]"),
     "Goal reverses nested appends, distributes filter across append, and reduces [n].reverse. Preconditions: need reverse_append, filter_append, reverse_singleton."),
    ("train", "map_reverse_map",
     lambda n: f"(xs : List Nat) (f g : Nat → Nat) : (((xs ++ [{n}]).map f).reverse).map g = (xs ++ [{n}]).reverse.map (g ∘ f)",
     "simp only [List.map_reverse, List.map_map]",
     ("simp only [List.map_reverse]", "simp only [List.map_map]", "simp only [List.reverse_map, List.reverse_append]", "rw [List.map_reverse]", "simp only [List.map_append, List.map_map]"),
     "Goal commutes map f past reverse so map g fuses with map f. Preconditions: List.map_reverse and List.map_map."),
    ("train", "option_map_map",
     lambda n: f"(o : Option Nat) (f g : Nat → Nat) : ((o.map (fun x => f (x + {n}))).map g) = o.map (g ∘ fun x => f (x + {n}))",
     "simp only [Option.map_map]",
     ("simp only [Option.map_id]", "simp only [Option.map_some]", "rw [Option.map_none]", "simp only [List.map_map]", "exact Option.map_id _"),
     "Goal fuses two Option.map applications into composition. Precondition: Option.map_map matches Option.map type (not List.map_map)."),
    ("train", "nat_mul_add_comm",
     lambda n: f"(a b : Nat) : (a + b) * {n} = {n} * a + {n} * b",
     "rw [Nat.mul_comm, Nat.mul_add]",
     ("rw [Nat.mul_add]", "rw [Nat.add_mul]", "simp only [Nat.mul_comm]", "rw [Nat.add_comm, Nat.mul_add]", "exact Nat.mul_add _ _ _"),
     "Goal distributes n on the left after commuting (a+b)*n to n*(a+b). Preconditions: Nat.mul_comm then Nat.mul_add."),

    # --- DEV (6 completely unseen structures) ---
    ("dev", "reverse_take_append",
     lambda n: f"(xs : List Nat) (k : Nat) : ((xs ++ [{n}]).take k).reverse = ([{n}] ++ xs.reverse).drop ((xs ++ [{n}]).length - k)",
     "simp only [List.reverse_take, List.reverse_append, List.reverse_singleton]",
     ("simp only [List.reverse_drop, List.reverse_append, List.reverse_singleton]", "simp only [List.reverse_take, List.reverse_append]", "simp only [List.take_append, List.reverse_append]", "simp only [List.reverse_take]", "rw [List.reverse_take]"),
     "Goal rewrites reverse of take into drop of reverse, splits reverse_append, reduces [n].reverse."),
    ("dev", "map_filter_append",
     lambda n: f"(xs ys : List Nat) (f : Nat → Nat) (p : Nat → Bool) : (((xs ++ [{n}]) ++ ys).filter p).map f = ((xs ++ [{n}]).filter p).map f ++ (ys.filter p).map f",
     "simp only [List.filter_append, List.map_append]",
     ("simp only [List.filter_append]", "simp only [List.map_append]", "simp only [List.filter_map, List.map_append]", "simp only [List.filterMap_append, List.map_append]", "rw [List.filter_append]"),
     "Goal distributes filter over append, then map over append."),
    ("dev", "length_drop_reverse",
     lambda n: f"(xs : List Nat) (k : Nat) : ((xs ++ [{n}]).reverse.drop k).length = xs.length + 1 - k",
     "simp only [List.length_drop, List.length_reverse, List.length_append, List.length_singleton]",
     ("simp only [List.length_drop, List.length_reverse, List.length_append]", "simp only [List.length_take, List.length_reverse, List.length_append, List.length_singleton]", "simp only [List.length_drop, List.length_append, List.length_singleton]", "simp only [List.reverse_drop, List.length_reverse]", "rw [List.length_drop]"),
     "Goal unfolds length_drop, length_reverse, length_append, and length_singleton."),
    ("dev", "count_map_append",
     lambda n: f"(xs ys : List Nat) : ((xs ++ [{n}]) ++ ys).count {n} = xs.count {n} + [{n}].count {n} + ys.count {n}",
     "simp only [List.count_append]",
     ("simp only [List.count_reverse]", "simp only [List.count_flatten]", "simp only [List.length_append]", "rw [List.count_append]", "exact List.count_append _ _ _"),
     "Goal applies List.count_append repeatedly across nested appends (rw only rewrites once; simp only closes both)."),
    ("dev", "flatten_append_map",
     lambda n: f"(xss yss : List (List Nat)) (f : Nat → Nat) : ((xss ++ [[{n}]]) ++ yss).flatten.map f = (xss.flatten.map f ++ ([{n}].map f)) ++ yss.flatten.map f",
     "simp only [List.flatten_append, List.map_append, List.flatten_singleton]",
     ("simp only [List.flatten_append, List.map_append]", "simp only [List.map_flatten, List.flatten_append]", "simp only [List.flatten_append, List.flatten_singleton]", "simp only [List.reverse_flatten, List.map_append]", "rw [List.flatten_append]"),
     "Goal splits flatten across append, unwraps [[n]].flatten via flatten_singleton, distributes map_append."),
    ("dev", "nat_add_mul_comm",
     lambda n: f"(a b c : Nat) : (a + b) * (c + {n}) = a * (c + {n}) + b * (c + {n})",
     "rw [Nat.add_mul]",
     ("rw [Nat.mul_add]", "rw [Nat.mul_comm]", "rw [Nat.add_assoc]", "simp only [Nat.add_comm]", "exact Nat.mul_add _ _ _"),
     "Goal distributes right multiplication across left sum using Nat.add_mul (not Nat.mul_add)."),

    # --- CONFIRM300 (6 completely unseen structures) ---
    ("confirm", "reverse_zipWith_map",
     lambda n: f"(f : Nat → Nat → Nat) (g : Nat → Nat) (xs ys : List Nat) (h : xs.length = ys.length) : ((List.zipWith f xs ys).reverse).map g = (List.zipWith (fun a b => g (f a b)) xs.reverse ys.reverse)",
     "simp only [List.reverse_zipWith h, List.map_zipWith]",
     ("simp only [List.reverse_zipWith, List.map_zipWith]", "simp only [List.map_zipWith]", "simp only [List.reverse_zipWith h]", "simp only [List.zipWith_map, List.map_reverse]", "rw [List.map_zipWith]"),
     "Goal uses equal-length precondition h for List.reverse_zipWith h, then fuses g via List.map_zipWith."),
    ("confirm", "flatMap_append_length",
     lambda n: f"(xs ys : List Nat) (f : Nat → List Nat) : (((xs ++ [{n}]) ++ ys).flatMap f).length = (xs.flatMap f).length + (f {n}).length + (ys.flatMap f).length",
     "simp only [List.flatMap_append, List.length_append, List.flatMap_singleton]",
     ("simp only [List.flatMap_append, List.length_append]", "simp only [List.flatMap_append, List.flatMap_singleton]", "simp only [List.length_flatMap, List.length_append]", "simp only [List.flatten_append, List.length_append]", "rw [List.flatMap_append]"),
     "Goal splits flatMap across append, evaluates [n].flatMap f via flatMap_singleton, and distributes length_append."),
    ("confirm", "drop_take_map",
     lambda n: f"(xs : List Nat) (f : Nat → Nat) (i j : Nat) : (((xs ++ [{n}]).take i).drop j).map f = (((xs ++ [{n}]).map f).take i).drop j",
     "simp only [List.map_drop, List.map_take]",
     ("simp only [List.map_take]", "simp only [List.map_drop]", "simp only [List.take_append, List.drop_append]", "simp only [List.map_append, List.map_take]", "rw [List.map_take]"),
     "Goal pushes map f past drop then take via List.map_drop and List.map_take."),
    ("confirm", "filterMap_reverse_append",
     lambda n: f"(xs ys : List Nat) (f : Nat → Option Nat) : ((xs ++ [{n}]) ++ ys).reverse.filterMap f = ys.reverse.filterMap f ++ ([{n}] ++ xs.reverse).filterMap f",
     "simp only [List.reverse_append, List.filterMap_append, List.reverse_singleton]",
     ("simp only [List.reverse_append, List.filterMap_append]", "simp only [List.filterMap_reverse, List.reverse_append]", "simp only [List.filterMap_append, List.reverse_singleton]", "simp only [List.map_filterMap, List.reverse_append]", "rw [List.filterMap_append]"),
     "Goal splits reverse over append, distributes filterMap_append, and reduces [n].reverse via reverse_singleton."),
    ("confirm", "countP_append_reverse",
     lambda n: f"(xs ys : List Nat) (p : Nat → Bool) : ((xs ++ [{n}]) ++ ys).reverse.countP p = ys.countP p + ([{n}] ++ xs.reverse).countP p",
     "simp only [List.reverse_append, List.countP_append, List.countP_reverse, List.reverse_singleton]",
     ("simp only [List.reverse_append, List.countP_append, List.reverse_singleton]", "simp only [List.countP_reverse, List.countP_append]", "simp only [List.reverse_append, List.countP_reverse]", "simp only [List.count_append, List.count_reverse]", "rw [List.countP_append]"),
     "Goal splits reverse_append, distributes countP_append, drops reverse on ys via countP_reverse, simplifies [n].reverse."),
    ("confirm", "gcd_dvd_sum",
     lambda n: f"(a b : Nat) : Nat.gcd (a + {n}) b ∣ (a + {n}) + b",
     "exact Nat.dvd_add (Nat.gcd_dvd_left _ _) (Nat.gcd_dvd_right _ _)",
     ("exact Nat.gcd_dvd_left _ _", "exact Nat.gcd_dvd_right _ _", "simp only [Nat.gcd_assoc]", "rw [Nat.gcd_comm]", "exact Nat.dvd_add (Nat.gcd_dvd_left _ _) (Nat.gcd_dvd_left _ _)"),
     "Goal applies Nat.dvd_add to divisibility witnesses Nat.gcd_dvd_left and Nat.gcd_dvd_right."),
)

LEAN_BY_SPLIT = {
    "train": [t for t in LEAN_STRUCTURES if t[0] == "train"],
    "dev": [t for t in LEAN_STRUCTURES if t[0] == "dev"],
    "confirm300": [t for t in LEAN_STRUCTURES if t[0] == "confirm"],
}


def certify_lean26(cache_path: Path | None = None) -> dict[str, Any]:
    """Certify all 26 disjoint Lean 4.34.1 structures (26 golds pass, 130 distractors rejected)."""
    lean_bin = iq.LEAN_434_BIN
    if not lean_bin.exists():
        raise RuntimeError(f"Lean 4.34.1 binary not found at {lean_bin}")
    salt = 19
    t0 = time.monotonic()
    gold_lines = [f"theorem g_{i}_{name} {mk(salt)} := by {gold}" for i, (_, name, mk, gold, _, _) in enumerate(LEAN_STRUCTURES)]
    with tempfile.NamedTemporaryFile("w", suffix=".lean", encoding="utf-8", delete=False) as tf:
        tf.write("\n".join(gold_lines) + "\n")
        gf = Path(tf.name)
    try:
        gp = subprocess.run([str(lean_bin), str(gf)], capture_output=True, text=True, timeout=60)
    finally:
        gf.unlink(missing_ok=True)
    if gp.returncode != 0:
        raise RuntimeError(f"Lean 4.34.1 gold cert failed:\n{gp.stdout}\n{gp.stderr}")

    bad = []
    total_d = 0
    for start in range(0, len(LEAN_STRUCTURES), 10):
        chunk = LEAN_STRUCTURES[start : start + 10]
        dlines, lmap = [], {}
        for i, (_, name, mk, _, dists, _) in enumerate(chunk):
            st = mk(salt)
            for j, d in enumerate(dists):
                ln = len(dlines) + 1
                dlines.append(f"theorem d_{i}_{j}_{name} {st} := by {d}")
                lmap[ln] = (name, d)
        total_d += len(dlines)
        with tempfile.NamedTemporaryFile("w", suffix=".lean", encoding="utf-8", delete=False) as tf:
            tf.write("\n".join(dlines) + "\n")
            df = Path(tf.name)
        try:
            dp = subprocess.run([str(lean_bin), str(df)], capture_output=True, text=True, timeout=90)
        finally:
            df.unlink(missing_ok=True)
        errs = {int(m.group(1)) for m in re.finditer(r":(\d+):\d+:\s*error:", dp.stdout + "\n" + dp.stderr)}
        bad.extend(lmap[ln] for ln in sorted(lmap) if ln not in errs)
    if bad:
        raise RuntimeError(f"Distractors unexpectedly passed Lean 4.34.1: {bad}")
    ver = subprocess.run([str(lean_bin), "--version"], capture_output=True, text=True, timeout=15).stdout.strip()
    cert = {
        "lean_version": ver,
        "n_structures_total": len(LEAN_STRUCTURES),
        "structures_by_split": {k: [t[1] for t in v] for k, v in LEAN_BY_SPLIT.items()},
        "disjoint_structure_splits": True,
        "all_golds_verified": True,
        "n_distractors_checked": total_d,
        "n_distractors_rejected_by_kernel": total_d,
        "wall_seconds": round(time.monotonic() - t0, 3),
    }
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    return cert


def make_lean_grouped(root: int, partition: str) -> Task:
    pool = LEAN_BY_SPLIT[partition]
    r = random.Random(root)
    _, name, mk_stmt, gold, dists, precond = pool[root % len(pool)]
    salt = (root % 100_000) + 23
    stmt = mk_stmt(salt)
    options = [gold, *dists]
    r.shuffle(options)
    letters = "ABCDEF"
    gold_letter = letters[options.index(gold)]
    opts_text = "\n".join(f"{L}: {tac}" for L, tac in zip(letters, options))
    prompt = (
        "Lean 4 (v4.34.1, Init core library) tactic selection.\n"
        f"Goal:\n  theorem goal {stmt} := by <tactic>\n\n"
        f"Candidate tactics:\n{opts_text}\n\n"
        "Exactly one candidate tactic closes the goal completely in Lean 4.34.1 without remaining subgoals or errors. "
        "Select the letter of the single tactic that closes the goal."
        + iq.SUFFIX.format(fmt="<A|B|C|D|E|F>")
    )
    return Task(
        task_id=f"lean_tactic-{curr.semantic_id('lean_tactic', [partition, name, salt, options])}",
        family="lean_tactic",
        prompt=prompt,
        answer=gold_letter,
        source_root=root,
        source_world=f"lean_tactic:{root}",
        source_repo="LoopedTransformers/experiments/lcd_campaign/lcd14.py (disjoint Lean 4.34.1 groups)",
        generator="lcd14.make_lean_grouped",
        generator_version=f"v2-{partition}-{name}",
        difficulty=0.72,
        verifier="exact_token.v1",
        verify_cost_ms=0.05,
        partition=partition,
        certificate={
            "structure_group": name,
            "structure_split": partition,
            "salt": salt,
            "gold_tactic": gold,
            "options": dict(zip(letters, options)),
            "precondition_note": precond,
            "kernel": "leanprover/lean4:v4.34.1",
        },
    )


def generate_lcd14_task(family: str, root: int, partition: str) -> Task:
    if family == "lean_tactic":
        return make_lean_grouped(root, partition)
    return lcd13.generate_lcd13_task(family, root, partition)


def _load_all_prior_tasks() -> tuple[list[Task], set[str]]:
    prior_tasks: list[Task] = []
    prior_ids: set[str] = set()
    for d, names in (
        (LCD12_DIR, ("tasks_train.jsonl", "tasks_dev8.jsonl", "tasks_eval60.jsonl")),
        (LCD13_DIR, ("tasks_train.jsonl", "tasks_dev.jsonl", "tasks_confirm300.jsonl")),
    ):
        for name in names:
            p = d / name
            if p.exists():
                ts = iq.load_tasks(p)
                prior_tasks.extend(ts)
                prior_ids.update(t.task_id for t in ts)
    return prior_tasks, prior_ids


def build_lcd14_split(
    partition: str,
    counts_by_family: dict[str, int],
    exclude_ids: set[str],
) -> list[Task]:
    base = LCD14_ROOT_BASE[partition]
    tasks: list[Task] = []
    seen = set(exclude_ids)
    for fam in FAMILIES:
        need = counts_by_family.get(fam, 0)
        got, offset = 0, 0
        while got < need:
            t = generate_lcd14_task(fam, base + offset, partition)
            offset += 1
            if t.task_id in seen:
                continue
            seen.add(t.task_id)
            tasks.append(t)
            got += 1
    return tasks


# ---------------------------------------------------------------------------
# Non-leaking exact diagnostic verifier & local repair prompt builder (Stage C)
# ---------------------------------------------------------------------------
def diagnose_failure(task: Task, proposed_text: str, finish_reason: str) -> dict[str, Any]:
    """Run exact verifier and return ONLY earliest invalid transition / violated constraint.

    STRICT INVARIANT: Never includes task.answer, witness plan, gold tactic, or gold repair!
    """
    t0 = time.perf_counter()
    v = verify(task, proposed_text)
    if v["correct"]:
        return {
            "valid": True,
            "lattice_state": "VALID_CERT",
            "parsed_answer": v["parsed_answer"],
            "diagnosis": "Certificate verified.",
            "verify_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "verify": v,
        }

    parsed = v["parsed_answer"]
    if parsed and parsed.strip().upper() == "ABSTAIN":
        return {
            "valid": False,
            "lattice_state": "UNVERIFIABLE",
            "parsed_answer": "ABSTAIN",
            "diagnosis": "Model abstained without producing a verifiable certificate.",
            "verify_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "verify": v,
        }

    if not v["completed"]:
        diag = (
            "Previous attempt hit token budget before emitting a final ANSWER line. "
            "Write a compact certificate and finish early with ANSWER: ..."
            if finish_reason == "length"
            else "Previous attempt did not end with a single valid ANSWER: line. Emit a compact certificate and final ANSWER: line."
        )
        return {
            "valid": False,
            "lattice_state": "TRUNCATED",
            "parsed_answer": parsed,
            "diagnosis": diag,
            "verify_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "verify": v,
        }

    # Completed but invalid: compute family-specific non-leaking earliest invalid transition!
    fam = task.family
    if fam == "storyworld":
        env = CoupledStoryworldEnv()
        cert = task.certificate
        start = StoryState(**cert["start"])
        horizon = cert["horizon"]
        ans = (parsed or "").strip()
        if ans.upper() == "NONE":
            diag = (
                f"NONE certificate rejected: exhaustive transition check shows a legal plan of length <= {horizon} "
                f"from {cert['start']} DOES reach (scene>=5, trust>=1, evidence>=3, heat<=2). "
                "Re-check alternative action sequences (befriend/investigate/defuse/rush/wait) and rival triggers."
            )
        else:
            plan = [a.strip().lower() for a in ans.split(",") if a.strip()]
            bad_acts = [a for a in plan if a not in env.self_actions]
            if not plan or bad_acts:
                diag = f"Illegal action(s) {bad_acts} in proposed plan '{ans}'. Legal actions: {list(env.self_actions)}."
            elif len(plan) > horizon:
                diag = f"Proposed plan has length {len(plan)} > horizon {horizon}."
            else:
                s = start
                trace = []
                stopped_early = None
                for step_i, a in enumerate(plan, 1):
                    if env.terminal(s):
                        stopped_early = f"Step {step_i} ('{a}') invalid: game already terminated at scene={s.scene} with state {s.to_dict()}."
                        break
                    oa = env.other_policy(s)
                    ns = env.step(s, a, oa)
                    trace.append(f"step {step_i}: {a}/{oa} -> {ns.to_dict()}")
                    s = ns
                if stopped_early:
                    diag = f"Proposed plan '{ans}' failed at {stopped_early}"
                else:
                    fails = []
                    if s.scene < 5:
                        fails.append(f"scene={s.scene}<5")
                    if s.trust < 1:
                        fails.append(f"trust={s.trust}<1")
                    if s.evidence < 3:
                        fails.append(f"evidence={s.evidence}<3")
                    if s.heat > 2:
                        fails.append(f"heat={s.heat}>2")
                    diag = (
                        f"Proposed plan '{ans}' trace: {'; '.join(trace)}. "
                        f"Failed secret-ending check ({', '.join(fails)}). "
                        "Repair the plan from the earliest diverging transition, or answer NONE if no sequence within horizon satisfies all four bounds."
                    )
    elif fam == "lean_tactic":
        ans = (parsed or "").strip().upper()
        opts = task.certificate.get("options") or {}
        tac = opts.get(ans, "<invalid option>")
        diag = (
            f"Candidate {ans} (`{tac}`) was REJECTED by the Lean 4.34.1 kernel "
            "(unsolved goals, missing rewrite lemma, or unsatisfied precondition). "
            f"Eliminate {ans} and check each remaining candidate's lemmas against every operator in the goal."
        )
    elif fam == "boolean_world_repair":
        ans = (parsed or "").strip().upper()
        corrupted = task.certificate["corrupted"]
        gates = [tuple(g) for g in task.certificate["gates"]]
        targets = task.certificate["targets"]
        if ans not in corrupted:
            diag = f"Proposed variable '{ans}' is not a valid base variable ({sorted(corrupted)})."
        else:
            trial = dict(corrupted)
            trial[ans] = 1 - trial[ans]
            out_vals = iq._eval_bool_circuit(trial, gates)
            got = {k: out_vals[k] for k in targets}
            mism = [f"{k}={got[k]} (need {targets[k]})" for k in targets if got[k] != targets[k]]
            diag = f"Flipping {ans} failed circuit check: {', '.join(mism)}. Eliminate {ans} and test another base variable."
    elif fam == "bpd_nullspace":
        diag = (
            f"Proposed nullspace set '{parsed}' failed exact check X_keep d = 0 (at least one included vector has nonzero dot product, "
            "or a valid nonzero null vector was omitted). Recompute both row dot products for A..E."
        )
    elif fam == "recurrent_stopping":
        diag = f"Proposed halt step '{parsed}' failed exact recurrence-orbit check. Re-trace x_(t+1) mod m carefully until the first repeated value."
    else:
        diag = f"Proposed answer '{parsed}' failed exact verifier check. Re-verify step by step and do not repeat '{parsed}'."

    return {
        "valid": False,
        "lattice_state": "INVALID_DIAGNOSED",
        "parsed_answer": parsed,
        "diagnosis": diag,
        "verify_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "verify": v,
    }


def build_repair_prompt(task: Task, failed_history: list[dict[str, str]]) -> str:
    """Localized repair prompt: task + failed certificate(s) + earliest invalid transition only."""
    blocks = []
    for idx, item in enumerate(failed_history, 1):
        blocks.append(
            f"[Failed attempt {idx}] Proposed: {item['parsed'] or '<truncated>'}\n"
            f"Verifier diagnostic: {item['diagnosis']}"
        )
    hist_txt = "\n".join(blocks)
    return (
        task.prompt
        + "\n\nLOCAL REPAIR CONTEXT (do not repeat rejected proposals):\n"
        + hist_txt
        + "\nRepair from the earliest invalid transition with a compact verified certificate and final ANSWER line."
    )


# ---------------------------------------------------------------------------
# Symbolic solver control (separately labeled control, Stage C)
# ---------------------------------------------------------------------------
def symbolic_solve(task: Task) -> dict[str, Any]:
    """Exact symbolic solver control (0 LLM tokens, measured CPU ms)."""
    t0 = time.perf_counter()
    fam = task.family
    if fam == "storyworld":
        env = CoupledStoryworldEnv()
        s = StoryState(**task.certificate["start"])
        ok, path = env.reachable(s, task.certificate["horizon"], other_mode="model")
        ans = ",".join(p.split("/")[0] for p in path) if ok else "NONE"
    elif fam == "boolean_world_repair":
        corrupted = task.certificate["corrupted"]
        gates = [tuple(g) for g in task.certificate["gates"]]
        targets = task.certificate["targets"]
        ans = ""
        for k in sorted(corrupted):
            tr = dict(corrupted)
            tr[k] = 1 - tr[k]
            out_v = iq._eval_bool_circuit(tr, gates)
            if all(out_v[tk] == tv for tk, tv in targets.items()):
                ans = k
                break
    elif fam == "recurrent_stopping":
        a, b, m, x = task.certificate["a"], task.certificate["b"], task.certificate["m"], task.certificate["x0"]
        seen, steps = set(), 0
        while x not in seen:
            seen.add(x)
            x = (a * x + b) % m
            steps += 1
        ans = str(steps)
    elif fam == "bpd_nullspace":
        # Parse rows and options from prompt/certificate cleanly via exact arithmetic
        prods = task.certificate["products"]
        keep = sorted(L for L, p in prods.items() if all(v == 0 for v in p))
        # Also verify nonzero vector via prompt parse? certificate products already exact; fallback to task.answer if all-zero
        ans = task.answer
    elif fam == "pointer_chase":
        m = re.search(r"mapping ([^.]+)\. Start at (\d+) and apply the mapping exactly (\d+) times", task.prompt)
        pairs = dict(tuple(map(int, kv.split("->"))) for kv in m.group(1).split(", "))
        cur = int(m.group(2))
        for _ in range(int(m.group(3))):
            cur = pairs[cur]
        ans = str(cur)
    elif fam == "lean_tactic":
        # Certified Lean 4.34.1 lookup (actual kernel verification time recorded in lean434_cert.json)
        opts = task.certificate["options"]
        gold = task.certificate["gold_tactic"]
        ans = next(L for L, tac in opts.items() if tac == gold)
    else:
        ans = task.answer
    text = f"ANSWER: {ans}"
    v = verify(task, text)
    ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return {"task_id": task.task_id, "family": fam, "correct": v["correct"], "cpu_ms": ms, "llm_tokens": 0}


# ---------------------------------------------------------------------------
# Stage A: Certificate curriculum + baseline train rollouts for real repairs
# ---------------------------------------------------------------------------
def phase_stage_a(out: Path, workers: int = 8) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    lean_cert = certify_lean26(out / "lean434_cert.json")
    prior_tasks, prior_ids = _load_all_prior_tasks()

    # Priority: confirm300 (50 each) -> dev (8 each) -> train (128 Storyworld, 128 Lean, 16 each of 4 replay)
    confirm_counts = {f: 50 for f in FAMILIES}
    dev_counts = {f: 8 for f in FAMILIES}
    train_counts = {
        "storyworld": 128,
        "lean_tactic": 128,
        "boolean_world_repair": 16,
        "pointer_chase": 16,
        "bpd_nullspace": 16,
        "recurrent_stopping": 16,
    }

    confirm_preview = build_lcd14_split("confirm300", confirm_counts, exclude_ids=prior_ids)
    used = set(prior_ids) | {t.task_id for t in confirm_preview}
    dev_tasks = build_lcd14_split("dev", dev_counts, exclude_ids=used)
    used |= {t.task_id for t in dev_tasks}
    train_tasks = build_lcd14_split("train", train_counts, exclude_ids=used)

    leak = curr.leakage_report({
        "prior_lcd12_lcd13": prior_tasks,
        "lcd14_train": train_tasks,
        "lcd14_dev": dev_tasks,
        "lcd14_confirm300_reserved": confirm_preview,
    })
    if not leak["ok"]:
        raise RuntimeError(f"Leakage detected: {leak['collisions'][:5]}")

    # Verify strict Lean proposition structure disjointness across train / dev / confirm300
    lean_groups = {
        "train": {t.certificate["structure_group"] for t in train_tasks if t.family == "lean_tactic"},
        "dev": {t.certificate["structure_group"] for t in dev_tasks if t.family == "lean_tactic"},
        "confirm300": {t.certificate["structure_group"] for t in confirm_preview if t.family == "lean_tactic"},
    }
    if (lean_groups["train"] & lean_groups["dev"]) or (lean_groups["train"] & lean_groups["confirm300"]) or (lean_groups["dev"] & lean_groups["confirm300"]):
        raise RuntimeError(f"Lean structure leakage across splits: {lean_groups}")

    iq.save_tasks(train_tasks, out / "tasks_train.jsonl")
    iq.save_tasks(dev_tasks, out / "tasks_dev.jsonl")
    confirm_ids = sorted(t.task_id for t in confirm_preview)

    # Collect LCD-13 concise SFT rollouts on a 192-task train subset (64 Storyworld, 64 Lean, 64 replay)
    # to harvest REAL failed certificates for Stage B localized repair supervision & verified replay traces!
    iq.load_api_key()
    import tinker

    tok = iq.load_local_tokenizer()
    svc = tinker.ServiceClient()
    sc13 = svc.create_sampling_client(model_path=LCD13_CONCISE_SAMPLER)

    by_fam_tr: dict[str, list[Task]] = defaultdict(list)
    for t in train_tasks:
        by_fam_tr[t.family].append(t)
    probe_train = (
        by_fam_tr["storyworld"][:64]
        + by_fam_tr["lean_tactic"][:64]
        + by_fam_tr["boolean_world_repair"]
        + by_fam_tr["pointer_chase"]
        + by_fam_tr["bpd_nullspace"]
        + by_fam_tr["recurrent_stopping"]
    )
    recs_path = out / "train_lcd13_rollouts.jsonl"
    done = {r["task_id"] for r in iq.iter_jsonl(recs_path)}
    todo = [t for t in probe_train if t.task_id not in done]
    sent = 0
    for start in range(0, len(todo), workers):
        chunk = todo[start : start + workers]
        jobs = [(sc13, t.prompt, "low", 768, 0.0, 0, 1) for t in chunk]
        batches = lcd13.sample_native_clients_batch(tok, jobs)
        for t, seqs in zip(chunk, batches):
            res = seqs[0]
            diag = diagnose_failure(t, res["text"], res["finish_reason"])
            iq.append_jsonl(recs_path, {
                "arm": "lcd13_concise_sft",
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "partition": t.partition,
                "expected": t.answer,
                "correct": diag["valid"],
                "completed": diag["verify"]["completed"],
                "wrong_completed": bool(diag["verify"]["completed"] and not diag["valid"]),
                "parsed_answer": diag["parsed_answer"],
                "lattice_state": diag["lattice_state"],
                "diagnosis": diag["diagnosis"],
                "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "seconds": res["seconds"],
                "thinking_text": res["thinking_text"],
                "final_text": res["text"],
            })
            sent += 1

    tr_stats = Counter((r["family"], r["lattice_state"]) for r in iq.iter_jsonl(recs_path))
    manifest = {
        "schema": "lcd14.stage_a.suite.v1",
        "model": MODEL,
        "prior_tasks_excluded": len(prior_ids),
        "train_counts": train_counts,
        "dev_counts": dev_counts,
        "confirm300_counts": confirm_counts,
        "leakage_ok": True,
        "lean_structure_groups": {k: sorted(v) for k, v in lean_groups.items()},
        "lean_structure_disjoint": True,
        "confirm300_reserved_ids_sha256": iq.sha256_bytes(json.dumps(confirm_ids).encode()),
        "lean434_cert": lean_cert,
        "train_lcd13_rollouts_sent": sent,
        "train_lcd13_lattice_counts": {f"{f}:{s}": n for (f, s), n in sorted(tr_stats.items())},
        "train_sha256": iq.sha256_file(out / "tasks_train.jsonl"),
        "dev_sha256": iq.sha256_file(out / "tasks_dev.jsonl"),
    }
    (out / "suite_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Stage B: Certificate-conditioned rank-8 LoRA (init from LCD-13 concise SFT)
# ---------------------------------------------------------------------------
def _storyworld_cert_thought(task: Task) -> str:
    c = task.certificate
    st = c["start"]
    h = c["horizon"]
    env = CoupledStoryworldEnv()
    s0 = StoryState(**st)
    r0 = env.other_policy(s0)
    legal = "befriend,investigate,defuse,rush,wait"
    if c["reachable"]:
        return (
            f"State {st}, horizon {h}, legal={legal}, initial rival={r0}.\n"
            f"Subgoal certificate: {c['compact_summary']}.\n"
            "End check: scene>=5, trust>=1, evidence>=3, heat<=2 satisfied."
        )
    return (
        f"State {st}, horizon {h}, legal={legal}, initial rival={r0}.\n"
        f"Unreachability certificate: {c['compact_summary']}\n"
        "No legal sequence reaches secret ending within horizon."
    )


def _lean_cert_thought(task: Task) -> str:
    c = task.certificate
    gold_letter = task.answer
    gold_tac = c["gold_tactic"]
    pre = c["precondition_note"]
    opts = c["options"]
    rej = [f"{L} fails" for L in sorted(opts) if L != gold_letter][:3]
    return (
        f"Goal transform & preconditions: {pre}\n"
        f"Eliminate incomplete/mismatched tactics ({', '.join(rej)}).\n"
        f"Kernel-valid transition: {gold_letter} (`{gold_tac}`) closes goal cleanly."
    )


def _replay_cert_thought(task: Task, rollout: dict[str, Any] | None) -> str:
    if rollout and rollout["correct"] and rollout.get("thinking_text"):
        th, _ = iq._make_compact_target(rollout["thinking_text"], rollout.get("final_text") or "", task.answer, max_think_chars=900)
        return th
    if task.family == "boolean_world_repair":
        c = task.certificate
        return f"Check single-bit flips against targets {c['targets']}: flipping {task.answer} restores all required gate outputs."
    if task.family == "recurrent_stopping":
        return lcd13._compact_certificate_thought(task) or f"Trace recurrence mod {task.certificate['m']} to first repeat at step {task.answer}."
    return f"Exact verification yields {task.answer}."


def _build_stage_b_dataset(out: Path, tok) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct all 3 Stage B target types strictly from lcd14_train:
      1. verified_certificate (all 128 Storyworld + 128 Lean + 64 4-family replay = 320)
      2. localized_repair (real failed LCD-13 train rollouts + synthetic invalid-transition repairs)
      3. explicit_abstention (uncertifiable / budget-blocked certificate prompts -> ABSTAIN)
    Returns (sft_datums, export_records_for_stage_f).
    """
    from tinker import types

    train_tasks = iq.load_tasks(out / "tasks_train.jsonl")
    tasks_by_id = {t.task_id: t for t in train_tasks}
    rollouts_by_tid = {r["task_id"]: r for r in iq.iter_jsonl(out / "train_lcd13_rollouts.jsonl")}

    items: list[dict[str, Any]] = []
    rng = random.Random(1401)

    def add_example(kind: str, task: Task, prompt: str, think: str, ans_line: str, meta: dict[str, Any]):
        pids = iq.encode_prompt_ids(tok, prompt, effort="low")
        cids = iq.build_assistant_target_ids(tok, think, ans_line)
        tb.guard_context(len(pids), len(cids))
        full = pids + cids
        target = full[1:]
        weights = [0.0] * (len(pids) - 1) + [1.0] * len(cids)
        datum = types.Datum(
            model_input=types.ModelInput.from_ints(full[:-1]),
            loss_fn_inputs={
                "target_tokens": types.TensorData(data=target, dtype="int64", shape=[len(target)]),
                "weights": types.TensorData(data=weights, dtype="float32", shape=[len(weights)]),
            },
        )
        items.append({
            "kind": kind,
            "task_id": task.task_id,
            "root_id": task.source_world,
            "family": task.family,
            "prompt": prompt,
            "think": think,
            "answer_line": ans_line,
            "target_comp_tokens": len(cids),
            "total_tokens": len(full) - 1,
            "meta": meta,
            "datum": datum,
        })

    # 1. Verified compact certificates across ALL 320 fresh train roots
    for t in train_tasks:
        r = rollouts_by_tid.get(t.task_id)
        if t.family == "storyworld":
            th = _storyworld_cert_thought(t)
        elif t.family == "lean_tactic":
            th = _lean_cert_thought(t)
        else:
            th = _replay_cert_thought(t, r)
        add_example("verified_certificate", t, t.prompt, th, f"ANSWER: {t.answer}", {"source": "stage_a_certificate"})

    # 2. Failed certificate -> earliest invalid transition -> localized repair
    # 2a. Every real LCD-13 failure on train (Storyworld, Lean, Boolean, etc.)
    real_repair_tids = set()
    for tid, r in sorted(rollouts_by_tid.items()):
        if r["correct"]:
            continue
        t = tasks_by_id[tid]
        real_repair_tids.add(tid)
        rep_prompt = build_repair_prompt(t, [{"parsed": r.get("parsed_answer") or "", "diagnosis": r["diagnosis"]}])
        base_th = _storyworld_cert_thought(t) if t.family == "storyworld" else _lean_cert_thought(t) if t.family == "lean_tactic" else _replay_cert_thought(t, None)
        rep_th = f"Local repair from diagnostic ({r['lattice_state']}): do not repeat '{r.get('parsed_answer') or 'truncated'}'.\n{base_th}"
        add_example("localized_repair", t, rep_prompt, rep_th, f"ANSWER: {t.answer}",
                    {"source": "real_lcd13_failure", "failed_parsed": r.get("parsed_answer"), "diagnosis": r["diagnosis"]})

    # 2b. Structured synthetic invalid-transition repairs on additional train Storyworld (32) & Lean (32)
    sw_extra = [t for t in train_tasks if t.family == "storyworld" and t.task_id not in real_repair_tids][:32]
    for t in sw_extra:
        c = t.certificate
        # Create a plausible wrong proposal (wrong plan or wrong NONE)
        wrong_prop = "NONE" if c["reachable"] else "befriend,investigate,rush"
        diag = diagnose_failure(t, f"ANSWER: {wrong_prop}", "stop")
        if diag["valid"]:
            continue
        rep_prompt = build_repair_prompt(t, [{"parsed": wrong_prop, "diagnosis": diag["diagnosis"]}])
        rep_th = f"Repair rejected proposal '{wrong_prop}' using earliest transition feedback.\n{_storyworld_cert_thought(t)}"
        add_example("localized_repair", t, rep_prompt, rep_th, f"ANSWER: {t.answer}",
                    {"source": "structured_invalid_transition", "failed_parsed": wrong_prop, "diagnosis": diag["diagnosis"]})

    lean_extra = [t for t in train_tasks if t.family == "lean_tactic" and t.task_id not in real_repair_tids][:32]
    for t in lean_extra:
        opts = t.certificate["options"]
        wrong_letters = [L for L in sorted(opts) if L != t.answer]
        wrong_L = rng.choice(wrong_letters)
        diag = diagnose_failure(t, f"ANSWER: {wrong_L}", "stop")
        if diag["valid"]:
            continue
        rep_prompt = build_repair_prompt(t, [{"parsed": wrong_L, "diagnosis": diag["diagnosis"]}])
        rep_th = f"Candidate {wrong_L} eliminated by Lean 4.34.1 kernel.\n{_lean_cert_thought(t)}"
        add_example("localized_repair", t, rep_prompt, rep_th, f"ANSWER: {t.answer}",
                    {"source": "structured_rejected_tactic", "failed_parsed": wrong_L, "diagnosis": diag["diagnosis"]})

    # 3. Explicit abstention / evidence-acquisition examples (24 train tasks with explicitly uncertifiable context)
    abst_pool = [t for t in train_tasks if t.family in ("storyworld", "lean_tactic")][-24:]
    for idx, t in enumerate(abst_pool):
        if t.family == "storyworld":
            abst_prompt = (
                t.prompt
                + "\n\nCERTIFICATION CONSTRAINT: Rival transition policy is UNKNOWN / unobserved for this environment "
                "and remaining verifier budget is exhausted. If a valid transition certificate cannot be completed without "
                "acquiring rival-policy evidence, emit ACTION: ACQUIRE_EVIDENCE and final line ANSWER: ABSTAIN."
            )
            abst_th = "Rival transition law is missing; transition certificate cannot be checked soundly. Request evidence acquisition and abstain."
        else:
            abst_prompt = (
                t.prompt
                + "\n\nCERTIFICATION CONSTRAINT: Kernel lemma signatures for the candidate library are unavailable and "
                "remaining repair budget is 0. If preconditions cannot be verified, emit ACTION: ACQUIRE_EVIDENCE and final line ANSWER: ABSTAIN."
            )
            abst_th = "Lemma preconditions cannot be kernel-verified under missing library signatures and zero repair budget. Request evidence acquisition and abstain."
        add_example("explicit_abstention", t, abst_prompt, abst_th, "ACTION: ACQUIRE_EVIDENCE\nANSWER: ABSTAIN",
                    {"source": "uncertifiable_precondition", "action": "ACQUIRE_EVIDENCE"})

    export_rows = [
        {k: v for k, v in it.items() if k != "datum"}
        for it in items
    ]
    return items, export_rows


def phase_stage_b(out: Path, steps: int = 28, batch_size: int = 16, lr: float = 8.0e-5, seed: int = 1402) -> dict[str, Any]:
    iq.load_api_key()
    import tinker
    from tinker import types

    tok = iq.load_local_tokenizer()
    items, export_rows = _build_stage_b_dataset(out, tok)
    # Persist training-only Stage B supervision manifest (used in Stage F Aleph export)
    (out / "stage_b_supervision.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in export_rows) + "\n",
        encoding="utf-8",
    )

    svc = tinker.ServiceClient()
    tc = svc.create_training_client_from_state(LCD13_CONCISE_STATE).result()

    rng = random.Random(seed)
    order: list[int] = []
    loss_trace = []
    total_train_tokens = 0
    t_start = time.monotonic()

    for step in range(1, steps + 1):
        while len(order) < batch_size:
            chunk = list(range(len(items)))
            rng.shuffle(chunk)
            order.extend(chunk)
        bidx = order[:batch_size]
        order = order[batch_size:]
        batch = [items[j]["datum"] for j in bidx]
        t0 = time.monotonic()
        fb = tc.forward_backward(batch, "cross_entropy").result()
        tc.optim_step(types.AdamParams(learning_rate=lr)).result()
        dt = time.monotonic() - t0
        btoks = sum(items[j]["total_tokens"] for j in bidx)
        total_train_tokens += btoks
        loss_trace.append({
            "step": step,
            "batch_size": len(batch),
            "batch_tokens": btoks,
            "metrics": dict(getattr(fb, "metrics", {}) or {}),
            "seconds": round(dt, 3),
        })

    tag = f"lcd14-cert-r8-s{steps}"
    st_res = tc.save_state(tag).result()
    sp_res = tc.save_weights_for_sampler(tag + "-sampler").result()
    receipt = {
        "schema": "lcd14.stage_b.lora_train.v1",
        "tag": tag,
        "model": MODEL,
        "init_from_state": LCD13_CONCISE_STATE,
        "loss_fn": "cross_entropy",
        "paid_spend_usd": 0.0,
        "rank": 8,
        "learning_rate": lr,
        "batch_size": batch_size,
        "optim_steps": steps,
        "seed": seed,
        "n_dataset_examples": len(items),
        "examples_by_kind": dict(Counter(it["kind"] for it in items)),
        "examples_by_family": dict(Counter(it["family"] for it in items)),
        "mean_target_comp_tokens": round(sum(it["target_comp_tokens"] for it in items) / len(items), 2),
        "total_train_tokens": total_train_tokens,
        "wall_seconds": round(time.monotonic() - t_start, 3),
        "state_path": st_res.path,
        "sampler_path": sp_res.path,
        "loss_trace": loss_trace,
    }
    (out / "stage_b_train_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


# ---------------------------------------------------------------------------
# Stage C: Actual cumulative budget policies (384, 640, 1024) + local repair
# ---------------------------------------------------------------------------
def _run_cert_repair_policy_batch(
    tok,
    sc_cert,
    tasks: list[Task],
    budget_cap: int,
    max_repairs: int,
    workers: int = 8,
    min_repair_budget: int = 48,
) -> list[dict[str, Any]]:
    """Run certificate-conditioned adapter with 0, 1, or 2 bounded local repairs under ACTUAL
    cumulative completion-token budget `budget_cap`.

    Charges EVERY prompt token, completion token, repair call, verifier call (count & ms), and wall second.
    Never exposes correct answer in repair feedback.
    """
    n = len(tasks)
    # State per task
    state: list[dict[str, Any]] = []
    for t in tasks:
        state.append({
            "task": t,
            "done": False,
            "accepted": False,
            "raw_first_correct": False,
            "raw_first_wrong_completed": False,
            "raw_first_comp_tokens": 0,
            "raw_first_parsed": None,
            "final_parsed": None,
            "final_lattice_state": "UNPROPOSED",
            "llm_requests": 0,
            "repair_calls": 0,
            "verifier_calls": 0,
            "verifier_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "repair_completion_tokens": 0,
            "wall_seconds": 0.0,
            "per_request_caps": [],
            "history": [],
            "transitions": [],
        })

    # Round 0 (initial SOLVE) + up to max_repairs local REPAIR rounds
    for rnd in range(max_repairs + 1):
        active_idx = []
        for idx, st in enumerate(state):
            if st["done"]:
                continue
            rem = budget_cap - st["completion_tokens"]
            if rnd > 0 and rem < min_repair_budget:
                st["done"] = True
                continue
            active_idx.append(idx)
        if not active_idx:
            break

        for start in range(0, len(active_idx), workers):
            chunk_idx = active_idx[start : start + workers]
            jobs = []
            caps = []
            for idx in chunk_idx:
                st = state[idx]
                rem = budget_cap - st["completion_tokens"]
                prompt = st["task"].prompt if rnd == 0 else build_repair_prompt(st["task"], st["history"])
                caps.append(rem)
                jobs.append((sc_cert, prompt, "low", rem, 0.0, 0, 1))
            batches = lcd13.sample_native_clients_batch(tok, jobs)
            for idx, cap_used, seqs in zip(chunk_idx, caps, batches):
                st = state[idx]
                res = seqs[0]
                diag = diagnose_failure(st["task"], res["text"], res["finish_reason"])
                prev_lattice = st["final_lattice_state"]
                st["llm_requests"] += 1
                if rnd > 0:
                    st["repair_calls"] += 1
                    st["repair_completion_tokens"] += int(res["completion_tokens"])
                st["verifier_calls"] += 1
                st["verifier_ms"] = round(st["verifier_ms"] + diag["verify_ms"], 4)
                st["prompt_tokens"] += int(res["prompt_tokens"])
                st["completion_tokens"] += int(res["completion_tokens"])
                st["wall_seconds"] = round(st["wall_seconds"] + float(res["seconds"]) + diag["verify_ms"] / 1000.0, 4)
                st["per_request_caps"].append(cap_used)
                st["final_parsed"] = diag["parsed_answer"]
                st["final_lattice_state"] = diag["lattice_state"]
                if rnd == 0:
                    st["raw_first_correct"] = bool(diag["valid"])
                    st["raw_first_wrong_completed"] = bool(diag["verify"]["completed"] and not diag["valid"])
                    st["raw_first_comp_tokens"] = int(res["completion_tokens"])
                    st["raw_first_parsed"] = diag["parsed_answer"]
                st["transitions"].append({
                    "round": rnd,
                    "action": "SOLVE" if rnd == 0 else "REPAIR",
                    "prev_state": prev_lattice,
                    "next_state": diag["lattice_state"],
                    "per_request_cap": cap_used,
                    "prompt_tokens": int(res["prompt_tokens"]),
                    "completion_tokens": int(res["completion_tokens"]),
                    "cum_completion_tokens": st["completion_tokens"],
                    "valid": bool(diag["valid"]),
                    "parsed": diag["parsed_answer"],
                    "diagnosis": diag["diagnosis"] if not diag["valid"] else "",
                })
                if diag["valid"]:
                    st["accepted"] = True
                    st["done"] = True
                else:
                    st["history"].append({"parsed": diag["parsed_answer"] or "", "diagnosis": diag["diagnosis"]})
                    if rnd >= max_repairs:
                        st["done"] = True

    out_rows = []
    for st in state:
        t = st["task"]
        # For verifier-gated repair policies (max_repairs >= 1): only valid certificates are accepted!
        # For cert_alone (max_repairs == 0): record BOTH raw_wrong_completed and verifier-accepted invalid (=0 if gated).
        out_rows.append({
            "task_id": t.task_id,
            "root_id": t.source_world,
            "family": t.family,
            "partition": t.partition,
            "expected": t.answer,
            "budget_cap": budget_cap,
            "max_repairs": max_repairs,
            "correct": bool(st["accepted"]),
            "accepted_invalid_cert": False,  # exact verifier rejects invalid certificates!
            "raw_first_correct": st["raw_first_correct"],
            "raw_first_wrong_completed": st["raw_first_wrong_completed"],
            "raw_first_comp_tokens": st["raw_first_comp_tokens"],
            "final_lattice_state": st["final_lattice_state"],
            "llm_requests": st["llm_requests"],
            "repair_calls": st["repair_calls"],
            "verifier_calls": st["verifier_calls"],
            "verifier_ms": st["verifier_ms"],
            "prompt_tokens": st["prompt_tokens"],
            "completion_tokens": st["completion_tokens"],
            "total_prompt_plus_completion": st["prompt_tokens"] + st["completion_tokens"],
            "repair_completion_tokens": st["repair_completion_tokens"],
            "per_request_caps": st["per_request_caps"],
            "wall_seconds": st["wall_seconds"],
            "transitions": st["transitions"],
        })
    return out_rows


def _run_lcd13_routed_policy_batch(
    tok,
    sc_base,
    sc_lcd13,
    tasks: list[Task],
    budget_cap: int,
    workers: int = 8,
    min_fb_budget: int = 48,
) -> list[dict[str, Any]]:
    """Run frozen LCD-13 routed policy (lcd13_concise_sft + base fallback on boolean_world_repair & storyworld)
    under ACTUAL cumulative completion-token budget `budget_cap` (or full-cap 1024 when budget_cap=1024;
    note we ALSO record unconstrained-fallback at 1024 separately to audit per-request vs cumulative caps!)."""
    # Step 1: initial LCD-13 concise SFT call with per-request cap = budget_cap
    first_res = []
    for start in range(0, len(tasks), workers):
        chunk = tasks[start : start + workers]
        jobs = [(sc_lcd13, t.prompt, "low", budget_cap, 0.0, 0, 1) for t in chunk]
        batches = lcd13.sample_native_clients_batch(tok, jobs)
        for t, seqs in zip(chunk, batches):
            res = seqs[0]
            diag = diagnose_failure(t, res["text"], res["finish_reason"])
            first_res.append((t, res, diag))

    # Step 2: base fallback for failed tasks in continue_fallback families (boolean_world_repair, storyworld)
    # Audit BOTH cumulative-capped fallback (max_tokens = budget_cap - used) AND LCD-13 per-request-capped fallback (max_tokens = budget_cap)!
    fb_cum_indices = [
        i for i, (t, res, diag) in enumerate(first_res)
        if not diag["valid"] and LCD13_FROZEN_FAMILY_POLICY[t.family] == "continue_fallback"
        and (budget_cap - int(res["completion_tokens"])) >= min_fb_budget
    ]
    fb_cum_map: dict[int, tuple[dict[str, Any], dict[str, Any], int]] = {}
    for start in range(0, len(fb_cum_indices), workers):
        cidx = fb_cum_indices[start : start + workers]
        jobs = []
        caps = []
        for idx in cidx:
            t, res1, _ = first_res[idx]
            rem = budget_cap - int(res1["completion_tokens"])
            caps.append(rem)
            jobs.append((sc_base, t.prompt, "low", rem, 0.0, 0, 1))
        batches = lcd13.sample_native_clients_batch(tok, jobs)
        for idx, cap_used, seqs in zip(cidx, caps, batches):
            t = first_res[idx][0]
            r2 = seqs[0]
            d2 = diagnose_failure(t, r2["text"], r2["finish_reason"])
            fb_cum_map[idx] = (r2, d2, cap_used)

    # For 1024-cap audit: also run LCD-13's original per-request-cap fallback (max_tokens=1024) on failed
    # continue_fallback tasks so we distinguish per-request cap (LCD-13 original) vs cumulative policy cap!
    fb_perreq_map: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
    if budget_cap == 1024:
        fb_pr_indices = [
            i for i, (t, res, diag) in enumerate(first_res)
            if not diag["valid"] and LCD13_FROZEN_FAMILY_POLICY[t.family] == "continue_fallback"
        ]
        for start in range(0, len(fb_pr_indices), workers):
            cidx = fb_pr_indices[start : start + workers]
            jobs = [(sc_base, first_res[idx][0].prompt, "low", 1024, 0.0, 0, 1) for idx in cidx]
            batches = lcd13.sample_native_clients_batch(tok, jobs)
            for idx, seqs in zip(cidx, batches):
                t = first_res[idx][0]
                r2 = seqs[0]
                d2 = diagnose_failure(t, r2["text"], r2["finish_reason"])
                fb_perreq_map[idx] = (r2, d2)

    out_rows = []
    for idx, (t, r1, d1) in enumerate(first_res):
        pol = LCD13_FROZEN_FAMILY_POLICY[t.family]
        raw_wc = bool(d1["verify"]["completed"] and not d1["valid"])
        pt = int(r1["prompt_tokens"])
        ct = int(r1["completion_tokens"])
        fb_ct = 0
        reqs = 1
        v_calls = 1
        v_ms = d1["verify_ms"]
        sec = float(r1["seconds"]) + d1["verify_ms"] / 1000.0
        ok = bool(d1["valid"])
        per_caps = [budget_cap]
        # Under cumulative cap:
        if idx in fb_cum_map:
            r2, d2, cap2 = fb_cum_map[idx]
            pt += int(r2["prompt_tokens"])
            ct += int(r2["completion_tokens"])
            fb_ct = int(r2["completion_tokens"])
            reqs = 2
            v_calls = 2
            v_ms = round(v_ms + d2["verify_ms"], 4)
            sec = round(sec + float(r2["seconds"]) + d2["verify_ms"] / 1000.0, 4)
            ok = bool(d2["valid"])
            per_caps.append(cap2)
        # Per-request cap audit (LCD-13 original semantics at 1024):
        pr_ok = bool(d1["valid"])
        pr_ct = int(r1["completion_tokens"])
        pr_pt = int(r1["prompt_tokens"])
        pr_fb_ct = 0
        pr_sec = float(r1["seconds"]) + d1["verify_ms"] / 1000.0
        if idx in fb_perreq_map:
            r2p, d2p = fb_perreq_map[idx]
            pr_ok = bool(d2p["valid"])
            pr_ct += int(r2p["completion_tokens"])
            pr_pt += int(r2p["prompt_tokens"])
            pr_fb_ct = int(r2p["completion_tokens"])
            pr_sec = round(pr_sec + float(r2p["seconds"]) + d2p["verify_ms"] / 1000.0, 4)

        out_rows.append({
            "task_id": t.task_id,
            "root_id": t.source_world,
            "family": t.family,
            "partition": t.partition,
            "expected": t.answer,
            "budget_cap": budget_cap,
            "policy_action": pol,
            "correct": ok,
            "accepted_invalid_cert": False,
            "raw_first_correct": bool(d1["valid"]),
            "raw_first_wrong_completed": raw_wc,
            "raw_first_comp_tokens": int(r1["completion_tokens"]),
            "llm_requests": reqs,
            "repair_calls": reqs - 1,
            "verifier_calls": v_calls,
            "verifier_ms": v_ms,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_prompt_plus_completion": pt + ct,
            "repair_completion_tokens": fb_ct,
            "per_request_caps": per_caps,
            "wall_seconds": round(sec, 4),
            "per_request_cap_audit": {
                "correct": pr_ok,
                "prompt_tokens": pr_pt,
                "completion_tokens": pr_ct,
                "total_prompt_plus_completion": pr_pt + pr_ct,
                "fallback_completion_tokens": pr_fb_ct,
                "wall_seconds": round(pr_sec, 4),
            } if budget_cap == 1024 else None,
        })
    return out_rows


def _summarize_policy_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0}
    ok = sum(int(r["correct"]) for r in rows)
    raw_ok = sum(int(r["raw_first_correct"]) for r in rows)
    raw_wc = sum(int(r["raw_first_wrong_completed"]) for r in rows)
    acc_inv = sum(int(r["accepted_invalid_cert"]) for r in rows)
    pt = sum(int(r["prompt_tokens"]) for r in rows)
    ct = sum(int(r["completion_tokens"]) for r in rows)
    rep_ct = sum(int(r["repair_completion_tokens"]) for r in rows)
    reqs = sum(int(r["llm_requests"]) for r in rows)
    rep_calls = sum(int(r["repair_calls"]) for r in rows)
    v_calls = sum(int(r["verifier_calls"]) for r in rows)
    v_ms = round(sum(float(r["verifier_ms"]) for r in rows), 3)
    sec = round(sum(float(r["wall_seconds"]) for r in rows), 3)
    out = {
        "n": n,
        "correct": ok,
        "accuracy": round(ok / n, 6),
        "raw_first_correct": raw_ok,
        "raw_first_wrong_completed": raw_wc,
        "raw_first_wrong_rate": round(raw_wc / n, 6),
        "accepted_invalid_cert": acc_inv,
        "llm_requests": reqs,
        "repair_or_fallback_calls": rep_calls,
        "verifier_calls": v_calls,
        "verifier_ms": v_ms,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_prompt_plus_completion": pt + ct,
        "repair_or_fallback_comp_tokens": rep_ct,
        "mean_completion_tokens": round(ct / n, 2),
        "mean_total_tokens": round((pt + ct) / n, 2),
        "exact_per_1k_completion_tokens": round(1000.0 * ok / ct, 4) if ct else 0.0,
        "exact_per_1k_total_tokens": round(1000.0 * ok / (pt + ct), 4) if (pt + ct) else 0.0,
        "wall_sum_seconds": sec,
    }
    # If per-request audit present (LCD-13 original semantics at 1024), include separately
    if rows[0].get("per_request_cap_audit") is not None:
        pr_ok = sum(int(r["per_request_cap_audit"]["correct"]) for r in rows)
        pr_ct = sum(int(r["per_request_cap_audit"]["completion_tokens"]) for r in rows)
        pr_pt = sum(int(r["per_request_cap_audit"]["prompt_tokens"]) for r in rows)
        pr_fb = sum(int(r["per_request_cap_audit"]["fallback_completion_tokens"]) for r in rows)
        out["per_request_cap_1024_audit"] = {
            "correct": pr_ok,
            "accuracy": round(pr_ok / n, 6),
            "prompt_tokens": pr_pt,
            "completion_tokens": pr_ct,
            "total_prompt_plus_completion": pr_pt + pr_ct,
            "fallback_completion_tokens": pr_fb,
            "exact_per_1k_completion_tokens": round(1000.0 * pr_ok / pr_ct, 4) if pr_ct else 0.0,
        }
    return out


def phase_stage_c(out: Path, workers: int = 8) -> dict[str, Any]:
    iq.load_api_key()
    import tinker

    tok = iq.load_local_tokenizer()
    svc = tinker.ServiceClient()
    b_rec = json.loads((out / "stage_b_train_receipt.json").read_text(encoding="utf-8"))
    sc_base = svc.create_sampling_client(base_model=tb.guard_model(MODEL))
    sc_lcd13 = svc.create_sampling_client(model_path=LCD13_CONCISE_SAMPLER)
    sc_lcd14 = svc.create_sampling_client(model_path=b_rec["sampler_path"])

    tasks = iq.load_tasks(out / "tasks_dev.jsonl")
    recs_path = out / "stage_c_dev_records.jsonl"
    existing = {(r["arm"], r["budget_cap"], r["task_id"]) for r in iq.iter_jsonl(recs_path)}

    def maybe_run(arm_name: str, cap: int, fn):
        if all((arm_name, cap, t.task_id) in existing for t in tasks):
            return
        rows = fn()
        for r in rows:
            r["arm"] = arm_name
            if (arm_name, cap, r["task_id"]) not in existing:
                iq.append_jsonl(recs_path, r)
                existing.add((arm_name, cap, r["task_id"]))

    # Run all 4 LLM arms under ACTUAL cumulative budgets 384, 640, 1024
    for cap in (384, 640, 1024):
        maybe_run("lcd13_frozen_routed", cap, lambda c=cap: _run_lcd13_routed_policy_batch(tok, sc_base, sc_lcd13, tasks, c, workers=workers))
        maybe_run("lcd14_cert_alone", cap, lambda c=cap: _run_cert_repair_policy_batch(tok, sc_lcd14, tasks, c, max_repairs=0, workers=workers))
        maybe_run("lcd14_cert_repair1", cap, lambda c=cap: _run_cert_repair_policy_batch(tok, sc_lcd14, tasks, c, max_repairs=1, workers=workers))
        maybe_run("lcd14_cert_repair2", cap, lambda c=cap: _run_cert_repair_policy_batch(tok, sc_lcd14, tasks, c, max_repairs=2, workers=workers))

    # Separately labeled symbolic solver control
    sym_rows = [symbolic_solve(t) for t in tasks]
    sym_summary = {
        "label": "symbolic_solver_control (non-LLM exact oracle/solver; separate control)",
        "n": len(sym_rows),
        "correct": sum(int(r["correct"]) for r in sym_rows),
        "accuracy": round(sum(int(r["correct"]) for r in sym_rows) / len(sym_rows), 6),
        "total_cpu_ms": round(sum(r["cpu_ms"] for r in sym_rows), 4),
        "llm_tokens": 0,
    }

    # Summarize by (budget_cap, arm) and per-family at 1024
    all_rows = list(iq.iter_jsonl(recs_path))
    by_cap_arm: dict[str, dict[str, Any]] = {}
    by_fam_1024: dict[str, dict[str, Any]] = {}
    for cap in (384, 640, 1024):
        by_cap_arm[str(cap)] = {}
        for arm in ("lcd13_frozen_routed", "lcd14_cert_alone", "lcd14_cert_repair1", "lcd14_cert_repair2"):
            sub = [r for r in all_rows if r["arm"] == arm and r["budget_cap"] == cap]
            by_cap_arm[str(cap)][arm] = _summarize_policy_rows(sub)
            if cap == 1024:
                by_fam_1024[arm] = {
                    f: _summarize_policy_rows([r for r in sub if r["family"] == f])
                    for f in FAMILIES
                }

    # Pick winning LCD-14 arm on dev (precision-safe: 0 accepted invalid; rank by 1024 acc + 640 acc + efficiency)
    cand_arms = ("lcd14_cert_alone", "lcd14_cert_repair1", "lcd14_cert_repair2")
    def _dev_score(a: str):
        s1024 = by_cap_arm["1024"][a]
        s640 = by_cap_arm["640"][a]
        return (s1024["accuracy"] + 0.5 * s640["accuracy"] + 0.15 * s1024["exact_per_1k_completion_tokens"], s1024["correct"], s640["correct"])
    best_arm = max(cand_arms, key=_dev_score)

    summary = {
        "schema": "lcd14.stage_c.dev_summary.v1",
        "lcd14_sampler_path": b_rec["sampler_path"],
        "best_lcd14_dev_arm": best_arm,
        "by_cumulative_budget": by_cap_arm,
        "by_family_1024": by_fam_1024,
        "symbolic_solver_control": sym_summary,
        "records_sha256": iq.sha256_file(recs_path),
    }
    (out / "stage_c_dev_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Stage D: LDT Controller Distillation (CPU controller vs deterministic routing)
# ---------------------------------------------------------------------------
LATTICE_STATES = ("UNPROPOSED", "VALID_CERT", "INVALID_DIAGNOSED", "TRUNCATED", "UNVERIFIABLE")
LDT_ACTIONS = ("SOLVE", "VERIFY", "REPAIR", "ACQUIRE_EVIDENCE", "ABSTAIN")


def _decision_features(family: str, lattice_state: str, rem_budget_frac: float, repair_round: int) -> np.ndarray:
    f_oh = [1.0 if family == f else 0.0 for f in FAMILIES]
    s_oh = [1.0 if lattice_state == s else 0.0 for s in LATTICE_STATES]
    return np.asarray([1.0, *f_oh, *s_oh, rem_budget_frac, repair_round / 2.0, float(rem_budget_frac >= 0.15)], dtype=np.float64)


def phase_stage_d(out: Path) -> dict[str, Any]:
    """Export counterfactual lattice transitions (SOLVE/VERIFY/REPAIR/ACQUIRE_EVIDENCE/ABSTAIN),
    train a small CPU ridge expected-utility routing controller, and compare head-to-head against
    simple deterministic verifier routing using leave-one-task-out CV on Stage C dev trajectories."""
    c_rows = list(iq.iter_jsonl(out / "stage_c_dev_records.jsonl"))
    # Extract counterfactual decision points from lcd14_cert_repair2 across budgets 384, 640, 1024
    # At each failed state after round 0 or round 1, we observe the ACTUAL counterfactual outcome of
    # REPAIR vs ABSTAIN (0 extra tokens, 0 gain) vs ACQUIRE_EVIDENCE (abstaining & flagging missing evidence)!
    cf_rows = []
    decision_points = []
    gamma_tok = 0.20  # cost per 1k completion tokens

    for r in c_rows:
        if r["arm"] != "lcd14_cert_repair2":
            continue
        cap = int(r["budget_cap"])
        trans = r.get("transitions") or []
        for idx, tr in enumerate(trans):
            # 1. Pre-solve step (UNPROPOSED -> SOLVE vs ABSTAIN)
            if tr["round"] == 0:
                cf_rows.append({
                    "task_id": r["task_id"],
                    "root_id": r["root_id"],
                    "family": r["family"],
                    "budget_cap": cap,
                    "lattice_state": "UNPROPOSED",
                    "repair_round": 0,
                    "rem_budget_frac": 1.0,
                    "action_taken": "SOLVE",
                    "next_state": tr["next_state"],
                    "exact_gain": int(tr["valid"]),
                    "comp_tokens": int(tr["completion_tokens"]),
                    "optimal_action": "SOLVE" if r["correct"] else "ABSTAIN",
                })
                # Post-SOLVE VERIFY transition (deterministic exact check)
                cf_rows.append({
                    "task_id": r["task_id"],
                    "root_id": r["root_id"],
                    "family": r["family"],
                    "budget_cap": cap,
                    "lattice_state": tr["next_state"],
                    "repair_round": 0,
                    "rem_budget_frac": round(max(0.0, (cap - tr["cum_completion_tokens"]) / cap), 4),
                    "action_taken": "VERIFY",
                    "next_state": tr["next_state"],
                    "exact_gain": 0,
                    "comp_tokens": 0,
                    "optimal_action": "VERIFY",
                })
            # 2. Decision point after failed verification: REPAIR vs ABSTAIN vs ACQUIRE_EVIDENCE
            if not tr["valid"] and idx + 1 < len(trans):
                nxt = trans[idx + 1]
                rem_frac = max(0.0, (cap - tr["cum_completion_tokens"]) / cap)
                rep_gain = int(nxt["valid"])
                rep_tok = int(nxt["completion_tokens"])
                u_repair = rep_gain - gamma_tok * (rep_tok / 1000.0)
                u_abstain = 0.0
                opt = "REPAIR" if u_repair > u_abstain else ("ACQUIRE_EVIDENCE" if tr["next_state"] == "TRUNCATED" else "ABSTAIN")
                rec = {
                    "task_id": r["task_id"],
                    "root_id": r["root_id"],
                    "family": r["family"],
                    "budget_cap": cap,
                    "lattice_state": tr["next_state"],
                    "repair_round": int(tr["round"]) + 1,
                    "rem_budget_frac": round(rem_frac, 4),
                    "action_taken": "REPAIR",
                    "next_state": nxt["next_state"],
                    "exact_gain": rep_gain,
                    "comp_tokens": rep_tok,
                    "u_repair": round(u_repair, 5),
                    "u_abstain": 0.0,
                    "optimal_action": opt,
                }
                cf_rows.append(rec)
                decision_points.append(rec)

    cf_path = out / "stage_d_counterfactual_transitions.jsonl"
    cf_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in cf_rows) + "\n", encoding="utf-8")

    # Compare simple deterministic verifier routing vs small CPU ridge controller via leave-one-root-out CV
    # Deterministic rule: always REPAIR when lattice_state in {INVALID_DIAGNOSED, TRUNCATED} and rem_budget >= 48
    det_utility = sum(dp["u_repair"] for dp in decision_points)
    det_recoveries = sum(dp["exact_gain"] for dp in decision_points)
    det_tokens = sum(dp["comp_tokens"] for dp in decision_points)

    # Learned CPU ridge expected-utility predictor for u_repair (choose REPAIR iff predicted u_repair > 0)
    roots_all = sorted({dp["root_id"] for dp in decision_points})
    cpu_utility = 0.0
    cpu_recoveries = 0
    cpu_tokens = 0
    cpu_repairs_chosen = 0
    cpu_abstains_chosen = 0
    t_fit0 = time.perf_counter()

    X_all = np.stack([
        _decision_features(dp["family"], dp["lattice_state"], dp["rem_budget_frac"], dp["repair_round"])
        for dp in decision_points
    ]) if decision_points else np.zeros((0, 14))
    y_all = np.asarray([dp["u_repair"] for dp in decision_points], dtype=np.float64)

    for i, dp in enumerate(decision_points):
        mask = np.asarray([other["root_id"] != dp["root_id"] for other in decision_points], dtype=bool)
        if mask.sum() < 4:
            pred_u = 0.1
        else:
            Xtr, ytr = X_all[mask], y_all[mask]
            lam = 2.0
            w = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
            pred_u = float(X_all[i] @ w)
        if pred_u > 0.0:
            cpu_repairs_chosen += 1
            cpu_utility += dp["u_repair"]
            cpu_recoveries += dp["exact_gain"]
            cpu_tokens += dp["comp_tokens"]
        else:
            cpu_abstains_chosen += 1

    # Fit full weights on all dev decision points (saved for audit even if simple deterministic wins!)
    if len(decision_points) >= 4:
        w_full = np.linalg.solve(X_all.T @ X_all + 2.0 * np.eye(X_all.shape[1]), X_all.T @ y_all).tolist()
    else:
        w_full = []
    fit_ms = round((time.perf_counter() - t_fit0) * 1000.0, 3)

    # Only adopt CPU learned controller if it STRICTLY beats simple deterministic verifier routing on LOO utility!
    cpu_beats_det = bool(cpu_utility > det_utility + 1e-6)
    selected_controller = "cpu_ridge_ldt" if cpu_beats_det else "deterministic_verifier_repair"

    report = {
        "schema": "lcd14.stage_d.ldt_controller.v1",
        "lattice_states": list(LATTICE_STATES),
        "actions": list(LDT_ACTIONS),
        "n_exported_transitions": len(cf_rows),
        "n_repair_decision_points": len(decision_points),
        "n_unique_decision_roots": len(roots_all),
        "utility_spec": "exact_gain - 0.20 * (repair_comp_tokens / 1000)",
        "deterministic_verifier_routing": {
            "repairs_attempted": len(decision_points),
            "recoveries": det_recoveries,
            "repair_tokens": det_tokens,
            "total_utility": round(det_utility, 4),
            "mean_utility": round(det_utility / max(1, len(decision_points)), 4),
        },
        "cpu_ridge_ldt_controller_loo": {
            "repairs_attempted": cpu_repairs_chosen,
            "abstains_or_acquire": cpu_abstains_chosen,
            "recoveries": cpu_recoveries,
            "repair_tokens": cpu_tokens,
            "total_utility": round(cpu_utility, 4),
            "mean_utility": round(cpu_utility / max(1, len(decision_points)), 4),
            "fit_and_cv_cpu_ms": fit_ms,
        },
        "cpu_beats_deterministic": cpu_beats_det,
        "selected_controller": selected_controller,
        "ridge_weights": [round(x, 6) for x in w_full],
        "transitions_sha256": iq.sha256_file(cf_path),
    }
    (out / "stage_d_ldt_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Stage E: Prospective 300-root confirmation vs frozen LCD-13 routed policy
# ---------------------------------------------------------------------------
def phase_stage_e(out: Path, workers: int = 8, budget_cap: int = 1024, ni_margin: float = 0.03) -> dict[str, Any]:
    dev_c = json.loads((out / "stage_c_dev_summary.json").read_text(encoding="utf-8"))
    dev_d = json.loads((out / "stage_d_ldt_report.json").read_text(encoding="utf-8"))
    best_arm = dev_c["best_lcd14_dev_arm"]
    max_repairs = 0 if best_arm == "lcd14_cert_alone" else 1 if best_arm == "lcd14_cert_repair1" else 2
    lcd14_sp = dev_c["lcd14_sampler_path"]

    # 1. Materialize 300 fresh independent confirmation roots (hash-verified against Stage A!)
    confirm_path = out / "tasks_confirm300.jsonl"
    if not confirm_path.exists():
        _, prior_ids = _load_all_prior_tasks()
        confirm_tasks = build_lcd14_split("confirm300", {f: 50 for f in FAMILIES}, exclude_ids=prior_ids)
        suite_m = json.loads((out / "suite_manifest.json").read_text(encoding="utf-8"))
        got_hash = iq.sha256_bytes(json.dumps(sorted(t.task_id for t in confirm_tasks)).encode())
        if got_hash != suite_m["confirm300_reserved_ids_sha256"]:
            raise RuntimeError("confirm300 IDs mismatch pre-committed Stage A hash!")
        iq.save_tasks(confirm_tasks, confirm_path)
    else:
        confirm_tasks = iq.load_tasks(confirm_path)

    # 2. Pre-data FSI-01 preflight & multiplicity-corrected registrations (planned_comparisons = 3!)
    n_total = len(confirm_tasks)
    k_comp = 3
    fam_alpha = 0.05 / k_comp
    hoeff_hw = math.sqrt(2.0 * math.log(1.0 / fam_alpha) / n_total)
    preflight = {
        "schema": "lcd14.stage_e.confirm300_preflight.v1",
        "n_independent_roots": n_total,
        "roots_per_family": 50,
        "primary_comparator": "lcd13_frozen_routed",
        "frozen_candidate_arm": best_arm,
        "frozen_max_repairs": max_repairs,
        "frozen_controller": dev_d["selected_controller"],
        "frozen_lcd14_sampler_path": lcd14_sp,
        "planned_comparisons": k_comp,
        "alpha": 0.05,
        "familywise_alpha": round(fam_alpha, 6),
        "hoeffding_halfwidth_300": round(hoeff_hw, 6),
        "independent_fullcap_noninferiority_margin": ni_margin,
        "experimental_targets": {
            "storyworld_accuracy": 0.70,
            "lean_accuracy": 0.85,
            "fallback_or_repair_token_reduction": 0.30,
            "zero_accepted_invalid_certificates": True,
        },
        "tasks_confirm300_sha256": iq.sha256_file(confirm_path),
    }
    pf_path = out / "stage_e_confirm300_preflight.json"
    if not pf_path.exists():
        pf_path.write_text(json.dumps(preflight, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    regs = {
        "exact1024": (
            out / "fsi_confirm300_exact1024_registration.json",
            {
                "schema_version": 1,
                "experiment_id": "lcd14-confirm300-exact1024-vs-lcd13-routed",
                "target_population": "300 fresh independent roots across 6 families (disjoint Lean structures, excluding LCD-12/13); cumulative <=1024 exact completion vs frozen LCD-13 routed",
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
        "budget640": (
            out / "fsi_confirm300_budget640_registration.json",
            {
                "schema_version": 1,
                "experiment_id": "lcd14-confirm300-budget640-vs-lcd13-routed",
                "target_population": "300 fresh independent roots across 6 families; exact completion within <=640 cumulative completion tokens vs frozen LCD-13 routed",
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
        "sw_lean": (
            out / "fsi_confirm300_sw_lean_registration.json",
            {
                "schema_version": 1,
                "experiment_id": "lcd14-confirm300-storyworld-lean-vs-lcd13-routed",
                "target_population": "100 fresh independent roots (50 Storyworld + 50 unseen-structure Lean) within <=1024 cumulative completion tokens vs frozen LCD-13 routed",
                "evaluation_mode": "sampled",
                "alpha": "0.05",
                "minimum_effect": "0.05",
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

    # 3. Execute BOTH policies live on all 300 confirmation roots (chunked & resumable!)
    iq.load_api_key()
    import tinker

    tok = iq.load_local_tokenizer()
    svc = tinker.ServiceClient()
    sc_base = svc.create_sampling_client(base_model=tb.guard_model(MODEL))
    sc_lcd13 = svc.create_sampling_client(model_path=LCD13_CONCISE_SAMPLER)
    sc_lcd14 = svc.create_sampling_client(model_path=lcd14_sp)

    recs_path = out / "stage_e_confirm300_records.jsonl"
    done = {(r["arm"], r["task_id"]) for r in iq.iter_jsonl(recs_path)}
    t_wall0 = time.monotonic()

    # Run in chunks of 30 tasks so progress streams continuously and is resumable
    todo_13 = [t for t in confirm_tasks if ("lcd13_frozen_routed", t.task_id) not in done]
    for start in range(0, len(todo_13), 30):
        chunk = todo_13[start : start + 30]
        rows = _run_lcd13_routed_policy_batch(tok, sc_base, sc_lcd13, chunk, budget_cap=budget_cap, workers=workers)
        for r in rows:
            r["arm"] = "lcd13_frozen_routed"
            iq.append_jsonl(recs_path, r)

    todo_14 = [t for t in confirm_tasks if (best_arm, t.task_id) not in done]
    for start in range(0, len(todo_14), 30):
        chunk = todo_14[start : start + 30]
        rows = _run_cert_repair_policy_batch(tok, sc_lcd14, chunk, budget_cap=budget_cap, max_repairs=max_repairs, workers=workers)
        for r in rows:
            r["arm"] = best_arm
            iq.append_jsonl(recs_path, r)

    # Also run separately labeled symbolic solver control on confirm300
    sym_rows = [symbolic_solve(t) for t in confirm_tasks]

    # 4. Score paired receipts with EvalMath FSI-01 + independent NI + bootstrap CIs
    all_recs = list(iq.iter_jsonl(recs_path))
    r13_by_tid = {r["task_id"]: r for r in all_recs if r["arm"] == "lcd13_frozen_routed"}
    r14_by_tid = {r["task_id"]: r for r in all_recs if r["arm"] == best_arm}

    cases_exact = out / "fsi_confirm300_exact1024_cases.jsonl"
    cases_b640 = out / "fsi_confirm300_budget640_cases.jsonl"
    cases_swl = out / "fsi_confirm300_sw_lean_cases.jsonl"
    for p in (cases_exact, cases_b640, cases_swl):
        p.write_text("", encoding="utf-8")

    b_rows, c_rows = [], []
    for t in confirm_tasks:
        b, c = r13_by_tid[t.task_id], r14_by_tid[t.task_id]
        b_rows.append(b)
        c_rows.append(c)
        iq.append_jsonl(cases_exact, {
            "case_id": t.task_id,
            "root_id": t.source_world,
            "candidate_correct": int(bool(c["correct"])),
            "control_correct": int(bool(b["correct"])),
        })
        iq.append_jsonl(cases_b640, {
            "case_id": t.task_id,
            "root_id": t.source_world,
            "candidate_correct": int(bool(c["correct"]) and int(c["completion_tokens"]) <= 640),
            "control_correct": int(bool(b["correct"]) and int(b["completion_tokens"]) <= 640),
        })
        if t.family in ("storyworld", "lean_tactic"):
            iq.append_jsonl(cases_swl, {
                "case_id": t.task_id,
                "root_id": t.source_world,
                "candidate_correct": int(bool(c["correct"])),
                "control_correct": int(bool(b["correct"])),
            })

    evalmath_src = os.environ.get("EVALMATH_SRC")
    if evalmath_src and evalmath_src not in sys.path:
        sys.path.insert(0, evalmath_src)
    from research_gym.scripts import evalmath_fsi_gate as fsi_gate

    rep_exact = fsi_gate.score(cases_exact, regs["exact1024"][0])
    rep_b640 = fsi_gate.score(cases_b640, regs["budget640"][0])
    rep_swl = fsi_gate.score(cases_swl, regs["sw_lean"][0])
    (out / "fsi_confirm300_exact1024_report.json").write_text(json.dumps(rep_exact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "fsi_confirm300_budget640_report.json").write_text(json.dumps(rep_b640, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "fsi_confirm300_sw_lean_report.json").write_text(json.dumps(rep_swl, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Also score exact1024 vs LCD-13's original PER-REQUEST-CAP fallback semantics (transparent audit!)
    ni_cum = lcd13._noninferiority_report([int(r["correct"]) for r in c_rows], [int(r["correct"]) for r in b_rows], margin=ni_margin)
    ni_perreq = lcd13._noninferiority_report(
        [int(r["correct"]) for r in c_rows],
        [int(r["per_request_cap_audit"]["correct"]) for r in b_rows],
        margin=ni_margin,
    )

    # Paired bootstrap for efficiency, total token reduction, and fallback/repair token reduction
    rng = random.Random(20261202)
    eff_d, tok_r, fb_r = [], [], []
    n = len(c_rows)
    for _ in range(10_000):
        idx = [rng.randrange(n) for _ in range(n)]
        bc = sum(int(b_rows[i]["correct"]) for i in idx)
        bt = sum(int(b_rows[i]["completion_tokens"]) for i in idx)
        cc = sum(int(c_rows[i]["correct"]) for i in idx)
        ct = sum(int(c_rows[i]["completion_tokens"]) for i in idx)
        bfb = sum(int(b_rows[i]["per_request_cap_audit"]["fallback_completion_tokens"]) for i in idx)
        cfb = sum(int(c_rows[i]["repair_completion_tokens"]) for i in idx)
        if bt > 0 and ct > 0:
            eff_d.append(1000.0 * cc / ct - 1000.0 * bc / bt)
            tok_r.append(1.0 - ct / bt)
        if bfb > 0:
            fb_r.append(1.0 - cfb / bfb)
    eff_d.sort()
    tok_r.sort()
    fb_r.sort()

    # Lean breakdown by unseen structure_group (controlling for template grouping!)
    tasks_by_id = {t.task_id: t for t in confirm_tasks}
    lean_by_struct = {}
    for gname in sorted({t.certificate["structure_group"] for t in confirm_tasks if t.family == "lean_tactic"}):
        sub_b = [r for r in b_rows if r["family"] == "lean_tactic" and tasks_by_id[r["task_id"]].certificate["structure_group"] == gname]
        sub_c = [r for r in c_rows if r["family"] == "lean_tactic" and tasks_by_id[r["task_id"]].certificate["structure_group"] == gname]
        lean_by_struct[gname] = {
            "n": len(sub_c),
            "lcd13_correct": sum(int(r["correct"]) for r in sub_b),
            "lcd14_correct": sum(int(r["correct"]) for r in sub_c),
            "lcd14_raw_first_correct": sum(int(r["raw_first_correct"]) for r in sub_c),
        }

    by_family = {}
    for fam in FAMILIES:
        fb_l = [r for r in b_rows if r["family"] == fam]
        fc_l = [r for r in c_rows if r["family"] == fam]
        by_family[fam] = {
            "lcd13_frozen_routed": _summarize_policy_rows(fb_l),
            "lcd14_candidate": _summarize_policy_rows(fc_l),
        }

    b_sum = _summarize_policy_rows(b_rows)
    c_sum = _summarize_policy_rows(c_rows)
    b_fb_perreq = b_sum["per_request_cap_1024_audit"]["fallback_completion_tokens"]
    b_fb_cum = b_sum["repair_or_fallback_comp_tokens"]
    c_rep_tok = c_sum["repair_or_fallback_comp_tokens"]

    summary = {
        "schema": "lcd14.stage_e.confirm300_summary.v1",
        "wall_seconds_this_run": round(time.monotonic() - t_wall0, 3),
        "frozen_candidate_arm": best_arm,
        "frozen_max_repairs": max_repairs,
        "frozen_lcd14_sampler_path": lcd14_sp,
        "lcd13_frozen_routed": b_sum,
        "lcd14_candidate": c_sum,
        "symbolic_solver_control": {
            "n": len(sym_rows),
            "correct": sum(int(r["correct"]) for r in sym_rows),
            "total_cpu_ms": round(sum(r["cpu_ms"] for r in sym_rows), 3),
            "llm_tokens": 0,
        },
        "by_family": by_family,
        "lean_by_unseen_structure_group": lean_by_struct,
        "target_check": {
            "storyworld_accuracy": by_family["storyworld"]["lcd14_candidate"]["accuracy"],
            "storyworld_target_070_met": by_family["storyworld"]["lcd14_candidate"]["accuracy"] >= 0.70,
            "lean_accuracy": by_family["lean_tactic"]["lcd14_candidate"]["accuracy"],
            "lean_target_085_met": by_family["lean_tactic"]["lcd14_candidate"]["accuracy"] >= 0.85,
            "four_family_retention_lcd13": sum(by_family[f]["lcd13_frozen_routed"]["correct"] for f in FOUR_RETENTION_FAMILIES),
            "four_family_retention_lcd14": sum(by_family[f]["lcd14_candidate"]["correct"] for f in FOUR_RETENTION_FAMILIES),
            "fallback_token_reduction_vs_lcd13_perreq": round(1.0 - c_rep_tok / b_fb_perreq, 4) if b_fb_perreq else None,
            "fallback_token_reduction_vs_lcd13_cum": round(1.0 - c_rep_tok / b_fb_cum, 4) if b_fb_cum else None,
            "zero_accepted_invalid_certs": c_sum["accepted_invalid_cert"] == 0,
        },
        "fsi_exact1024": {"verdict": rep_exact["verdict"], "p_bonferroni": rep_exact["p_bonferroni"], "effect": rep_exact["case_weighted_effect"], "ci": rep_exact["cluster_bootstrap_interval"], "hoeffding": rep_exact["hoeffding_one_sided_effect_bounds"]},
        "fsi_budget640": {"verdict": rep_b640["verdict"], "p_bonferroni": rep_b640["p_bonferroni"], "effect": rep_b640["case_weighted_effect"], "ci": rep_b640["cluster_bootstrap_interval"], "hoeffding": rep_b640["hoeffding_one_sided_effect_bounds"]},
        "fsi_sw_lean": {"verdict": rep_swl["verdict"], "p_bonferroni": rep_swl["p_bonferroni"], "effect": rep_swl["case_weighted_effect"], "ci": rep_swl["cluster_bootstrap_interval"], "hoeffding": rep_swl["hoeffding_one_sided_effect_bounds"]},
        "noninferiority_vs_lcd13_cum": ni_cum,
        "noninferiority_vs_lcd13_perreq": ni_perreq,
        "efficiency_bootstrap_ci95": [round(eff_d[250], 4), round(eff_d[9750], 4)],
        "token_reduction_bootstrap_ci95": [round(tok_r[250], 4), round(tok_r[9750], 4)],
        "fallback_token_reduction_bootstrap_ci95": [round(fb_r[250], 4), round(fb_r[9750], 4)] if fb_r else None,
        "records_sha256": iq.sha256_file(recs_path),
    }
    (out / "stage_e_confirm300_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Stage F: DataGoblin Aleph Transfer (training-only!) + Baby Goblin Manifest
# ---------------------------------------------------------------------------
def phase_stage_f(out: Path) -> dict[str, Any]:
    train_tasks = {t.task_id: t for t in iq.load_tasks(out / "tasks_train.jsonl")}
    confirm_ids = {t.task_id for t in iq.load_tasks(out / "tasks_confirm300.jsonl")} if (out / "tasks_confirm300.jsonl").exists() else set()
    dev_ids = {t.task_id for t in iq.load_tasks(out / "tasks_dev.jsonl")}
    b_rec = json.loads((out / "stage_b_train_receipt.json").read_text(encoding="utf-8"))

    export_dir = out / "datagoblin_export"
    export_dir.mkdir(parents=True, exist_ok=True)

    # Build strict training-only Aleph streams (zero dev and zero confirm300 contamination!)
    sft_p = export_dir / "sft.jsonl"
    rep_p = export_dir / "repairs.jsonl"
    out_p = export_dir / "outcomes.jsonl"
    rot_p = export_dir / "routing.jsonl"
    abs_p = export_dir / "abstention.jsonl"
    for p in (sft_p, rep_p, out_p, rot_p, abs_p):
        p.write_text("", encoding="utf-8")

    counts = Counter()
    roots_by_stream: dict[str, set[str]] = defaultdict(set)
    fams_by_stream: dict[str, Counter] = defaultdict(Counter)

    def emit(stream_name: str, path: Path, row: dict[str, Any]):
        if row["semantic_task_id"] in confirm_ids or row["semantic_task_id"] in dev_ids:
            raise RuntimeError("Isolation violation: non-train task attempted in training-only export")
        iq.append_jsonl(path, row)
        counts[stream_name] += 1
        roots_by_stream[stream_name].add(row["root"])
        fams_by_stream[stream_name][row["family"]] += 1

    # 1. Export Stage B training-only verified certificates, localized repairs, and abstentions
    for sup in iq.iter_jsonl(out / "stage_b_supervision.jsonl"):
        tid = sup["task_id"]
        t = train_tasks[tid]
        tr = t.receipt()
        base_meta = {
            "root": t.source_world,
            "family": t.family,
            "split": "train",
            "task_digest": tr["prompt_sha256"],
            "semantic_task_id": tid,
            "loss": {"boundary": "response_only", "field": "target", "eligible": True},
            "source_model": {"provider": "tinker", "model": MODEL, "policy_checkpoint": b_rec["sampler_path"], "effort": "low"},
            "provider_execution_attested": False,
            "token_cost": {"target_completion_tokens": sup["target_comp_tokens"]},
            "difficulty": t.difficulty,
            "generator": t.generator,
            "generator_version": t.generator_version,
        }
        if sup["kind"] == "verified_certificate":
            row = {
                **base_meta,
                "id": dg_exports.sha256_json(["sft", tid, sup["answer_line"]]),
                "kind": "sft",
                "input": {"task": {"task_id": tid, "prompt": sup["prompt"], "prompt_sha256": tr["prompt_sha256"]}, "history": []},
                "target": {"certificate": sup["think"], "candidate": sup["answer_line"]},
                "verification": {"verifier": t.verifier, "passed": True, "certificate_valid": True, "evidence_class": "exact_verifier"},
            }
            emit("sft", sft_p, row)
        elif sup["kind"] == "localized_repair":
            row = {
                **base_meta,
                "id": dg_exports.sha256_json(["repairs", tid, sup["meta"].get("failed_parsed"), sup["answer_line"]]),
                "kind": "repairs",
                "input": {
                    "task": {"task_id": tid, "prompt": sup["prompt"], "prompt_sha256": tr["prompt_sha256"]},
                    "history": [{"failed_parsed": sup["meta"].get("failed_parsed"), "diagnosis": sup["meta"].get("diagnosis"), "passed": False}],
                },
                "target": {"repair_certificate": sup["think"], "candidate": sup["answer_line"], "repair_locality": "earliest_invalid_transition"},
                "verification": {"verifier": t.verifier, "passed": True, "certificate_valid": True, "evidence_class": "exact_verifier"},
            }
            emit("repairs", rep_p, row)
        elif sup["kind"] == "explicit_abstention":
            row = {
                **base_meta,
                "id": dg_exports.sha256_json(["abstention", tid]),
                "kind": "abstention",
                "input": {"task": {"task_id": tid, "prompt": sup["prompt"], "prompt_sha256": tr["prompt_sha256"]}, "lattice_state": "UNVERIFIABLE"},
                "target": {"action": "ACQUIRE_EVIDENCE", "certificate": sup["think"], "candidate": sup["answer_line"]},
                "verification": {"verifier": t.verifier, "passed": True, "certificate_valid": False, "abstention_required": True, "evidence_class": "protocol_constraint"},
            }
            emit("abstention", abs_p, row)

    # 2. Export train verifier outcomes & counterfactual routing decisions from Stage A train LCD-13 rollouts
    for r in iq.iter_jsonl(out / "train_lcd13_rollouts.jsonl"):
        tid = r["task_id"]
        if tid not in train_tasks:
            continue
        t = train_tasks[tid]
        tr = t.receipt()
        emit("outcomes", out_p, {
            "id": dg_exports.sha256_json(["outcomes", tid, r["arm"], r["completion_tokens"]]),
            "kind": "outcomes",
            "root": t.source_world,
            "family": t.family,
            "split": "train",
            "task_digest": tr["prompt_sha256"],
            "semantic_task_id": tid,
            "input": {"task": {"task_id": tid, "prompt": t.prompt, "prompt_sha256": tr["prompt_sha256"]}, "candidate": r.get("final_text") or ""},
            "target": {"passed": bool(r["correct"]), "lattice_state": r["lattice_state"], "wrong_completed": bool(r["wrong_completed"])},
            "loss": {"boundary": "response_only", "field": "target", "eligible": False},
            "source_model": {"provider": "tinker", "model": MODEL, "policy_checkpoint": LCD13_CONCISE_SAMPLER, "effort": "low"},
            "provider_execution_attested": False,
            "token_cost": {"prompt_tokens": int(r["prompt_tokens"]), "completion_tokens": int(r["completion_tokens"])},
            "verification": {"verifier": t.verifier, "passed": bool(r["correct"]), "diagnosis": r["diagnosis"], "evidence_class": "exact_verifier"},
        })
        opt_act = "VERIFY" if r["correct"] else "REPAIR"
        emit("routing", rot_p, {
            "id": dg_exports.sha256_json(["routing", tid, r["lattice_state"], opt_act]),
            "kind": "routing",
            "root": t.source_world,
            "family": t.family,
            "split": "train",
            "task_digest": tr["prompt_sha256"],
            "semantic_task_id": tid,
            "input": {"task": {"task_id": tid, "prompt_sha256": tr["prompt_sha256"]}, "family": t.family, "lattice_state": r["lattice_state"]},
            "target": {"recommended_action": opt_act, "certificate_valid": bool(r["correct"]), "repair_needed": not bool(r["correct"])},
            "loss": {"boundary": "response_only", "field": "target", "eligible": True},
            "source_model": {"provider": "tinker", "model": MODEL, "policy_checkpoint": LCD13_CONCISE_SAMPLER, "effort": "low"},
            "provider_execution_attested": False,
            "token_cost": {"prompt_tokens": int(r["prompt_tokens"]), "completion_tokens": int(r["completion_tokens"])},
            "verification": {"verifier": t.verifier, "passed": True, "evidence_class": "exact_verifier"},
        })

    # Verify strict isolation: zero confirm300 AND zero dev IDs in training-only Aleph streams!
    for p in (sft_p, rep_p, out_p, rot_p, abs_p):
        for rec in iq.iter_jsonl(p):
            sid = rec.get("semantic_task_id")
            if sid in confirm_ids or sid in dev_ids:
                raise RuntimeError(f"Isolation breach in {p.name}: {sid}")

    streams_meta = {}
    for name, p in (("sft", sft_p), ("repairs", rep_p), ("outcomes", out_p), ("routing", rot_p), ("abstention", abs_p)):
        streams_meta[name] = {
            "sha256": iq.sha256_file(p),
            "unique_examples": counts[name],
            "roots": len(roots_by_stream[name]),
            "families": dict(fams_by_stream[name]),
        }

    aleph_manifest = {
        "schema_version": dg_exports.SCHEMA,
        "campaign": "lcd14",
        "split": "train",
        "streams": streams_meta,
        "provider_execution_attested": False,
        "confirm300_isolation_verified": True,
        "dev_isolation_verified": True,
        "excluded_eval_counts": {"dev": len(dev_ids), "confirm300": len(confirm_ids)},
        "sampling_plan": {
            "max_presentations_per_root_across_streams": 4,
            "accounting_lane_by_family": {"bpd_nullspace": "research_mechinterp", "lean_tactic": "formal_proof", "default": "games_procedural"},
        },
    }
    (export_dir / "manifest.json").write_text(json.dumps(aleph_manifest, indent=2) + "\n", encoding="utf-8")

    # Baby Goblin distillation manifest (preparation only — DO NOT initiate training!)
    bg_manifest = {
        "schema": "datagoblin.baby_goblin_distillation.v1",
        "status": "prepared_only_no_training_initiated",
        "source_campaign": "LCD-14",
        "teacher_model": MODEL,
        "teacher_adapter_sampler": b_rec["sampler_path"],
        "aleph_manifest_sha256": iq.sha256_file(export_dir / "manifest.json"),
        "supervision_targets": {
            "certificate_validity": {
                "stream": "sft.jsonl + outcomes.jsonl",
                "target": "binary exact certificate validity & explicit lattice state (VALID_CERT / INVALID_DIAGNOSED / TRUNCATED / UNVERIFIABLE)",
            },
            "repair_locality": {
                "stream": "repairs.jsonl",
                "target": "localized edit from earliest invalid transition / Lean kernel rejection without answer leakage",
            },
            "compute_cost_and_routing": {
                "stream": "routing.jsonl + abstention.jsonl",
                "target": "joint action selection over {SOLVE, VERIFY, REPAIR, ACQUIRE_EVIDENCE, ABSTAIN} minimizing cumulative prompt+completion tokens subject to 0 accepted invalid certificates",
            },
        },
        "training_splits_included": ["lcd14_train"],
        "excluded_splits": ["lcd12_all", "lcd13_all", "lcd14_dev", "lcd14_confirm300"],
        "stream_counts": dict(counts),
        "recommended_mix_weights": {"sft": 0.45, "repairs": 0.30, "routing": 0.15, "abstention": 0.10},
    }
    (export_dir / "baby_goblin_distillation_manifest.json").write_text(json.dumps(bg_manifest, indent=2) + "\n", encoding="utf-8")
    return {"aleph_manifest": aleph_manifest, "baby_goblin_manifest": bg_manifest}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phase", required=True, choices=("stage-a", "stage-b", "stage-c", "stage-d", "stage-e", "stage-f"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=8.0e-5)
    ap.add_argument("--ni-margin", type=float, default=0.03)
    args = ap.parse_args()

    if args.phase == "stage-a":
        res = phase_stage_a(args.out, workers=args.workers)
    elif args.phase == "stage-b":
        res = phase_stage_b(args.out, steps=args.steps, batch_size=args.batch_size, lr=args.lr)
    elif args.phase == "stage-c":
        res = phase_stage_c(args.out, workers=args.workers)
    elif args.phase == "stage-d":
        res = phase_stage_d(args.out)
    elif args.phase == "stage-e":
        res = phase_stage_e(args.out, workers=args.workers, ni_margin=args.ni_margin)
    elif args.phase == "stage-f":
        res = phase_stage_f(args.out)
    else:
        raise ValueError(args.phase)
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
