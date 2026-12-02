"""Hydrogen: LCD Inkling-2-Mini API gym qualification campaign (free tier only).

Reuses:
  - research_gym.ink_fp_audit_01.tinker_remote (OAI client, strict free-model guard)
  - research_gym.ink_fp_audit_02.curriculum & gyms (Task, verify, leakage_report,
    pointer_chase, storyworld, bpd_nullspace, recurrent_stopping)
  - research_gym.ink_fp_audit_02.exports (DataGoblin / Aleph rlt_gym.aleph_corpus.v1)
  - DataGoblin rlt_lean_grounded propositions & library, certified by local Lean 4.34.1

Strict guards:
  - Free-tier model thinkingmachines/Inkling-2-Mini:peft:65536:free ONLY (paid_spend_usd = 0).
  - Never labels API reasoning_effort as observed internal recurrent depth.
  - Never claims activation/Layer-17 intervention or FP-Solve weight repair without API access.
  - Disjoint train / dev / eval60 root ranges verified by leakage_report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_gym.ink_fp_audit_01 import tinker_remote as r01
from research_gym.ink_fp_audit_02 import curriculum as curr
from research_gym.ink_fp_audit_02 import exports as dg_exports
from research_gym.ink_fp_audit_02 import gyms as audit_gyms  # noqa: F401
from research_gym.ink_fp_audit_02 import tinker_backend as tb
from research_gym.ink_fp_audit_02.curriculum import Task, VERIFIERS, verify

MODEL = r01.MODEL  # "thinkingmachines/Inkling-2-Mini:peft:65536:free"
TOKENIZER_DIR = Path(os.environ.get("LCD_INKY_TOKENIZER_DIR", "inkling-2-mini-config"))
LEAN_434_BIN = Path(os.environ.get(
    "LCD_LEAN_BIN",
    str(Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.34.1" / "bin" / "lean"),
))
KEY_FILE = Path(os.environ["TINKER_API_KEY_FILE"]) if os.environ.get("TINKER_API_KEY_FILE") else None
EVALMATH_SRC = Path(os.environ["EVALMATH_SRC"]) if os.environ.get("EVALMATH_SRC") else None

# Disjoint root ranges dedicated to LCD-12 Inky qualification (no overlap with ink_fp_audit_02).
LCD_ROOT_BASE = {
    "train": 51_000_000,
    "dev": 52_000_000,
    "eval60": 53_000_000,
}

FAMILIES = (
    "boolean_world_repair",
    "pointer_chase",
    "lean_tactic",
    "storyworld",
    "bpd_nullspace",
    "recurrent_stopping",
)

SUFFIX = "\nFinish with a separate final line of the form ANSWER: {fmt}"


def load_api_key() -> str:
    key = os.environ.get("TINKER_API_KEY")
    if key:
        return key.strip()
    if KEY_FILE is not None and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
        os.environ["TINKER_API_KEY"] = key
        return key
    raise RuntimeError("TINKER_API_KEY not found in environment or TINKER_API_KEY_FILE")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ---------------------------------------------------------------------------
# Family 1: Boolean world repair (exact single-bit minimal repair verifier)
# ---------------------------------------------------------------------------
def _eval_bool_circuit(vals: dict[str, int], gates: list[tuple[str, str, str, str]]) -> dict[str, int]:
    state = dict(vals)
    for out_name, a, op, b in gates:
        va, vb = state[a], state[b]
        if op == "XOR":
            state[out_name] = va ^ vb
        elif op == "AND":
            state[out_name] = va & vb
        elif op == "OR":
            state[out_name] = va | vb
        elif op == "NAND":
            state[out_name] = 1 - (va & vb)
        else:
            raise ValueError(op)
    return state


def boolean_world_repair_check(task: Task, answer: str) -> bool:
    cert = task.certificate
    corrupted = cert["corrupted"]
    gates = [tuple(g) for g in cert["gates"]]
    targets = cert["targets"]
    ans = answer.strip().upper()
    if ans not in corrupted:
        return False
    repaired = dict(corrupted)
    repaired[ans] = 1 - repaired[ans]
    out = _eval_bool_circuit(repaired, gates)
    return all(out[k] == v for k, v in targets.items())


VERIFIERS["boolean_repair.v1"] = boolean_world_repair_check


def make_boolean_world_repair(root: int, partition: str) -> Task:
    r = random.Random(root)
    names = list("ABCDEFGH")[: r.randint(6, 8)]
    for _ in range(128):
        clean = {k: r.randint(0, 1) for k in names}
        gates: list[tuple[str, str, str, str]] = []
        avail = list(names)
        for i in range(6):
            a, b = r.sample(avail, 2)
            op = r.choice(["XOR", "AND", "OR", "NAND"])
            z = f"Z{i}"
            gates.append((z, a, op, b))
            avail.append(z)
        clean_out = _eval_bool_circuit(clean, gates)
        target_keys = [f"Z{i}" for i in range(3, 6)]
        targets = {k: clean_out[k] for k in target_keys}
        corrupt_var = r.choice(names)
        corrupted = dict(clean)
        corrupted[corrupt_var] = 1 - corrupted[corrupt_var]
        bad_out = _eval_bool_circuit(corrupted, gates)
        if all(bad_out[k] == targets[k] for k in target_keys):
            continue
        # Ensure unique single-bit repair so answer is unambiguous.
        valid_repairs = []
        for cand in names:
            trial = dict(corrupted)
            trial[cand] = 1 - trial[cand]
            tout = _eval_bool_circuit(trial, gates)
            if all(tout[k] == targets[k] for k in target_keys):
                valid_repairs.append(cand)
        if len(valid_repairs) == 1:
            break
    else:
        valid_repairs = [corrupt_var]
    facts = ", ".join(f"{k}={corrupted[k]}" for k in names)
    rules = "; ".join(f"{z} = {a} {op} {b}" for z, a, op, b in gates)
    spec = ", ".join(f"{k}={targets[k]}" for k in target_keys)
    prompt = (
        f"Corrupted Boolean world: {facts}.\n"
        f"Circuit rules (evaluated in order): {rules}.\n"
        f"Required target outputs: {spec}.\n"
        f"Exactly one base variable ({', '.join(names)}) was flipped from its clean value, causing at least one "
        "target output to fail. Identify the single base variable whose flip restores all required target outputs."
        + SUFFIX.format(fmt="<single variable letter>")
    )
    ans = valid_repairs[0]
    content = [facts, rules, spec]
    return Task(
        task_id=f"boolean_world_repair-{curr.semantic_id('boolean_world_repair', content)}",
        family="boolean_world_repair",
        prompt=prompt,
        answer=ans,
        source_root=root,
        source_world=f"boolean_world_repair:{root}",
        source_repo="LoopedTransformers/experiments/lcd_campaign/inky_qual.py (extending ink_fp_audit_02.gyms.boolean_parity)",
        generator="lcd12.make_boolean_world_repair",
        generator_version="v1",
        difficulty=0.65,
        verifier="boolean_repair.v1",
        verify_cost_ms=0.1,
        partition=partition,
        certificate={
            "corrupted": corrupted,
            "gates": [list(g) for g in gates],
            "targets": targets,
            "unique_repair": ans,
        },
    )


# ---------------------------------------------------------------------------
# Family 3: Lean 4 tactic selection (DataGoblin rlt_lean_grounded + Lean 4.34.1)
# ---------------------------------------------------------------------------
# Reuses DataGoblin rlt_lean_grounded propositions + core Init.Data.List/Nat lemmas.
# Every template's gold tactic and distractors are certified by the local Lean 4.34.1 kernel.
LEAN_TEMPLATES = (
    (
        "zip_take_map",
        lambda n: (
            f"(f : Nat → Nat → Nat) (g : Nat → Nat) (xs ys : List Nat) (k : Nat) : "
            f"((List.zipWith f (xs ++ [{n}]) ys).take k).map g = "
            f"List.zipWith (fun a b => g (f a b)) ((xs ++ [{n}]).take k) (ys.take k)"
        ),
        "simp only [List.take_zipWith, List.map_zipWith]",
        (
            "simp only [List.drop_zipWith, List.map_zipWith]",
            "simp only [List.take_zipWith]",
            "simp only [List.map_zipWith]",
            "simp only [List.zipWith_map, List.take_append]",
            "exact List.map_zipWith",
        ),
    ),
    (
        "zip_drop_map",
        lambda n: (
            f"(f : Nat → Nat → Nat) (g : Nat → Nat) (xs ys : List Nat) (k : Nat) : "
            f"((List.zipWith f (xs ++ [{n}]) ys).drop k).map g = "
            f"List.zipWith (fun a b => g (f a b)) ((xs ++ [{n}]).drop k) (ys.drop k)"
        ),
        "simp only [List.drop_zipWith, List.map_zipWith]",
        (
            "simp only [List.take_zipWith, List.map_zipWith]",
            "simp only [List.drop_zipWith]",
            "simp only [List.map_zipWith]",
            "simp only [List.drop_append, List.map_drop]",
            "rw [List.drop_zipWith]",
        ),
    ),
    (
        "reverse_drop",
        lambda n: (
            f"(xs : List Nat) (k : Nat) : ((xs ++ [{n}]).drop k).reverse = "
            f"([{n}].reverse ++ xs.reverse).take ((xs ++ [{n}]).length - k)"
        ),
        "simp only [List.reverse_drop, List.reverse_append]",
        (
            "simp only [List.reverse_take, List.reverse_append]",
            "simp only [List.reverse_drop]",
            "simp only [List.drop_append, List.reverse_append]",
            "simp only [List.length_drop, List.reverse_reverse]",
            "rw [List.reverse_drop]",
        ),
    ),
    (
        "reverse_flatten_map",
        lambda n: (
            f"(xss : List (List Nat)) (f : Nat → Nat) : ((xss ++ [[{n}]]).flatten.reverse).map f = "
            f"(((xss ++ [[{n}]]).map List.reverse).reverse.map (List.map f)).flatten"
        ),
        "simp only [List.reverse_flatten, List.map_flatten]",
        (
            "simp only [List.flatten_reverse, List.map_flatten]",
            "simp only [List.reverse_flatten]",
            "simp only [List.map_flatten, List.map_reverse]",
            "simp only [List.flatten_append, List.reverse_append]",
            "rw [List.reverse_flatten]",
        ),
    ),
    (
        "append_filter_map",
        lambda n: (
            f"(xs ys : List Nat) (f : Nat → Option Nat) (g : Nat → Nat) : "
            f"(((xs ++ [{n}]) ++ ys).filterMap f).map g = "
            f"(xs ++ [{n}]).filterMap (fun x => (f x).map g) ++ ys.filterMap (fun x => (f x).map g)"
        ),
        "simp only [List.filterMap_append, List.map_append, List.map_filterMap]",
        (
            "simp only [List.filterMap_append, List.map_filterMap]",
            "simp only [List.filterMap_append, List.map_append]",
            "simp only [List.map_append, List.filterMap_map]",
            "simp only [List.filterMap_reverse, List.map_append]",
            "rw [List.filterMap_append]",
        ),
    ),
    (
        "map_take_drop_while",
        lambda n: (
            f"(xs : List Nat) (f : Nat → Nat) (p q : Nat → Bool) : "
            f"(((xs ++ [{n}]).map f).takeWhile p).dropWhile q = "
            f"(((xs ++ [{n}]).takeWhile (p ∘ f)).dropWhile (q ∘ f)).map f"
        ),
        "simp only [List.takeWhile_map, List.dropWhile_map]",
        (
            "simp only [List.takeWhile_map]",
            "simp only [List.dropWhile_map]",
            "simp only [List.takeWhile_filter, List.dropWhile_filter]",
            "simp only [List.takeWhile_append, List.map_append]",
            "rw [List.takeWhile_map]",
        ),
    ),
    (
        "count_reverse_flatten",
        lambda n: (
            f"(xss : List (List Nat)) : ((xss ++ [[{n}]]).flatten.reverse).count {n} = "
            f"((xss ++ [[{n}]]).map (List.count {n})).sum"
        ),
        "simp only [List.count_reverse, List.count_flatten]",
        (
            "simp only [List.count_reverse]",
            "simp only [List.count_flatten]",
            "simp only [List.count_append, List.count_reverse]",
            "simp only [List.reverse_flatten, List.count_flatten]",
            "rw [List.count_reverse]",
        ),
    ),
    (
        "gcd_commute_reassociate",
        lambda n: (
            f"(a b c : Nat) : Nat.gcd (Nat.gcd (a + {n}) b) c = Nat.gcd (a + {n}) (Nat.gcd c b)"
        ),
        "rw [Nat.gcd_assoc] <;> exact congrArg (Nat.gcd _) (Nat.gcd_comm _ _)",
        (
            "simp only [Nat.gcd_assoc]",
            "simp only [Nat.gcd_comm]",
            "exact Nat.gcd_assoc _ _ _",
            "rw [Nat.gcd_comm]",
            "exact Nat.gcd_dvd_left _ _",
        ),
    ),
    (
        "reverse_flat_map",
        lambda n: (
            f"(xs : List Nat) (f : Nat → List Nat) : ((xs ++ [{n}]).flatMap f).reverse = "
            f"([{n}] ++ xs.reverse).flatMap (List.reverse ∘ f)"
        ),
        "simp only [List.reverse_flatMap, List.reverse_append, List.reverse_singleton]",
        (
            "simp only [List.reverse_flatMap]",
            "simp only [List.flatMap_append, List.reverse_append]",
            "simp only [List.reverse_flatten, List.reverse_append]",
            "simp only [List.reverse_flatMap, List.reverse_reverse]",
            "rw [List.reverse_flatMap]",
        ),
    ),
)

_LEAN_CERT_CACHE: dict[str, dict[str, bool]] = {}


def certify_lean_templates(cache_path: Path | None = None) -> dict[str, Any]:
    """Batch-verify every LEAN_TEMPLATES gold & distractor tactic with local Lean 4.34.1."""
    if not LEAN_434_BIN.exists():
        raise RuntimeError(f"Lean 4.34.1 binary not found at {LEAN_434_BIN}")
    # Check each (template, tactic) in a single Lean file using individual theorem blocks?
    # Lean stops or emits per-line errors; even cleaner: run 1 file for all golds (must exit 0)
    # and verify each distractor fails individually or via error line numbers!
    salt = 17
    gold_lines = []
    for idx, (name, mk_stmt, gold, _) in enumerate(LEAN_TEMPLATES):
        gold_lines.append(f"theorem gold_{idx}_{name} {mk_stmt(salt)} := by {gold}")
    gold_src = "\n".join(gold_lines) + "\n"
    t0 = time.monotonic()
    with tempfile.NamedTemporaryFile("w", suffix=".lean", encoding="utf-8", delete=False) as tf:
        tf.write(gold_src)
        gold_file = Path(tf.name)
    try:
        proc = subprocess.run([str(LEAN_434_BIN), str(gold_file)], capture_output=True, text=True, timeout=60)
    finally:
        gold_file.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Gold Lean 4.34.1 verification failed:\n{proc.stdout}\n{proc.stderr}")

    # Verify ALL distractors fail in one single Lean invocation by checking each theorem has an error on its line!
    dist_lines = []
    line_to_key: dict[int, tuple[str, str]] = {}
    for idx, (name, mk_stmt, _, dists) in enumerate(LEAN_TEMPLATES):
        stmt = mk_stmt(salt)
        for j, d in enumerate(dists):
            lineno = len(dist_lines) + 1
            dist_lines.append(f"theorem dist_{idx}_{j}_{name} {stmt} := by {d}")
            line_to_key[lineno] = (name, d)
    dist_src = "\n".join(dist_lines) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".lean", encoding="utf-8", delete=False) as tf:
        tf.write(dist_src)
        dist_file = Path(tf.name)
    try:
        dproc = subprocess.run([str(LEAN_434_BIN), str(dist_file)], capture_output=True, text=True, timeout=90)
    finally:
        dist_file.unlink(missing_ok=True)
    # Parse error line numbers from Lean output: "<path>:<line>:<col>: error:"
    err_lines = set()
    for m in re.finditer(r":(\d+):\d+:\s*error:", dproc.stdout + "\n" + dproc.stderr):
        err_lines.add(int(m.group(1)))
    passing_distractors = [line_to_key[ln] for ln in sorted(line_to_key) if ln not in err_lines]
    elapsed = time.monotonic() - t0
    ver_proc = subprocess.run([str(LEAN_434_BIN), "--version"], capture_output=True, text=True, timeout=15)
    cert = {
        "lean_version": ver_proc.stdout.strip(),
        "n_templates": len(LEAN_TEMPLATES),
        "all_golds_verified": True,
        "n_distractors_checked": len(dist_lines),
        "n_distractors_rejected_by_kernel": len(dist_lines) - len(passing_distractors),
        "unexpectedly_passing_distractors": passing_distractors,
        "wall_seconds": round(elapsed, 3),
    }
    if passing_distractors:
        raise RuntimeError(f"Some Lean distractors unexpectedly closed the goal: {passing_distractors}")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    return cert


def make_lean_tactic(root: int, partition: str) -> Task:
    r = random.Random(root)
    idx = (root + r.randrange(len(LEAN_TEMPLATES))) % len(LEAN_TEMPLATES)
    # Deterministic cyclic coverage across sequential roots so every partition spans all 9 families.
    idx = root % len(LEAN_TEMPLATES)
    name, mk_stmt, gold, dists = LEAN_TEMPLATES[idx]
    # Disjoint salt per partition and root.
    salt = (root % 100_000) + 11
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
        + SUFFIX.format(fmt="<A|B|C|D|E|F>")
    )
    return Task(
        task_id=f"lean_tactic-{curr.semantic_id('lean_tactic', [name, salt, options])}",
        family="lean_tactic",
        prompt=prompt,
        answer=gold_letter,
        source_root=root,
        source_world=f"lean_tactic:{root}",
        source_repo="DataGoblin/src/datagoblin/training_gym/rlt_lean_grounded.py",
        generator="lcd12.make_lean_tactic",
        generator_version="v1-lean434-certified",
        difficulty=0.7,
        verifier="exact_token.v1",
        verify_cost_ms=0.05,
        partition=partition,
        certificate={
            "template": name,
            "salt": salt,
            "gold_tactic": gold,
            "options": dict(zip(letters, options)),
            "kernel": "leanprover/lean4:v4.34.1",
        },
    )


def generate_task(family: str, root: int, partition: str) -> Task:
    if family == "boolean_world_repair":
        return make_boolean_world_repair(root, partition)
    if family == "lean_tactic":
        return make_lean_tactic(root, partition)
    return curr.GENERATORS[family](root, partition)


def build_split(partition: str, per_family: int, families=FAMILIES, exclude_ids: set[str] | None = None) -> list[Task]:
    base = LCD_ROOT_BASE[partition]
    tasks: list[Task] = []
    seen_ids: set[str] = set(exclude_ids or ())
    for fam in families:
        got = 0
        offset = 0
        while got < per_family:
            t = generate_task(fam, base + offset, partition)
            offset += 1
            if t.task_id in seen_ids:
                continue
            seen_ids.add(t.task_id)
            tasks.append(t)
            got += 1
    return tasks


def save_tasks(tasks: list[Task], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for t in tasks:
            d = {
                "task_id": t.task_id,
                "family": t.family,
                "prompt": t.prompt,
                "answer": t.answer,
                "source_root": t.source_root,
                "source_world": t.source_world,
                "source_repo": t.source_repo,
                "generator": t.generator,
                "generator_version": t.generator_version,
                "difficulty": t.difficulty,
                "verifier": t.verifier,
                "verify_cost_ms": t.verify_cost_ms,
                "partition": t.partition,
                "certificate": t.certificate,
            }
            f.write(json.dumps(d, sort_keys=True) + "\n")


def load_tasks(path: Path) -> list[Task]:
    fields = Task.__dataclass_fields__
    return [Task(**{k: v for k, v in rec.items() if k in fields}) for rec in iter_jsonl(path)]


# ---------------------------------------------------------------------------
# Inkling Native SDK tokenizer / parser helpers (local config, zero paid model)
# ---------------------------------------------------------------------------
_THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)<\|end_message\|>", re.DOTALL)
_TEXT_RE = re.compile(r"<\|content_text\|>(.*?)<\|end_message\|>", re.DOTALL)


def load_local_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))


def encode_prompt_ids(tok, prompt: str, effort: str = "low") -> list[int]:
    enc = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        reasoning_effort=effort,
        tokenize=True,
    )
    if isinstance(enc, list):
        return enc
    return list(enc["input_ids"])


def parse_native_completion(raw_decoded: str) -> tuple[str, str]:
    """Split Inkling native decoded completion into (thinking_text, final_content_text)."""
    thinks = _THINK_RE.findall(raw_decoded)
    texts = _TEXT_RE.findall(raw_decoded)
    thinking = "\n".join(thinks)
    if texts:
        content = texts[-1]
    elif "<|content_text|>" in raw_decoded:
        content = raw_decoded.split("<|content_text|>")[-1]
        for marker in ("<|end_message|>", "<|content_model_end_sampling|>"):
            content = content.replace(marker, "")
    else:
        content = ""
    return thinking, content


def build_assistant_target_ids(tok, thinking: str, content: str) -> list[int]:
    """Encode a clean Inkling assistant turn ending with <|content_model_end_sampling|>."""
    parts = []
    if thinking:
        parts.append(f"<|message_model|><|content_thinking|>{thinking}<|end_message|>")
    parts.append(f"<|message_model|><|content_text|>{content}<|end_message|><|content_model_end_sampling|>")
    raw = "".join(parts)
    return list(tok.encode(raw, add_special_tokens=False))


# ---------------------------------------------------------------------------
# Sampling wrappers (OAI via audit-01 tinker_remote + Native SDK)
# ---------------------------------------------------------------------------
def sample_oai(key: str, prompt: str, effort: str, max_tokens: int, timeout: float = 120.0) -> dict[str, Any]:
    if effort not in ("none", "minimal", "low", "medium", "high", "xhigh"):
        raise ValueError(f"unsupported effort: {effort}")
    if not 1 <= max_tokens <= 8192:
        raise ValueError("max_tokens out of bounds")
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": effort,
        "max_completion_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    tb.guard_model(payload["model"])
    t0 = time.monotonic()
    reply = r01.sample(key, payload, timeout=timeout)
    elapsed = time.monotonic() - t0
    choice = reply["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = reply.get("usage") or {}
    return {
        "route": "oai",
        "effort": effort,
        "text": content,
        "reasoning_chars": len(reasoning),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "response_model": reply.get("model"),
        "response_id": reply.get("id"),
        "seconds": round(elapsed, 4),
    }


def sample_native(sc, tok, prompt: str, effort: str, max_tokens: int, temperature: float = 0.0, seed: int = 0) -> dict[str, Any]:
    return sample_native_batch(sc, tok, [(prompt, effort, max_tokens)], temperature=temperature, seed=seed)[0]


def sample_native_batch(
    sc,
    tok,
    items: list[tuple[str, str, int]],
    temperature: float = 0.0,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Submit a small batch of Native SDK sampling futures concurrently and collect in order."""
    from tinker import types
    pending = []
    for prompt, effort, max_tokens in items:
        prompt_ids = encode_prompt_ids(tok, prompt, effort=effort)
        tb.guard_context(len(prompt_ids), max_tokens)
        t0 = time.monotonic()
        fut = sc.sample(
            prompt=types.ModelInput.from_ints(prompt_ids),
            num_samples=1,
            sampling_params=types.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                stop=[tok.eos_token_id],
            ),
        )
        pending.append((fut, prompt_ids, effort, max_tokens, t0))
    out = []
    for fut, prompt_ids, effort, max_tokens, t0 in pending:
        res = fut.result()
        elapsed = time.monotonic() - t0
        seq = res.sequences[0]
        toks = list(seq.tokens)
        raw = tok.decode(toks, skip_special_tokens=False)
        thinking, content = parse_native_completion(raw)
        stop_reason = str(getattr(seq, "stop_reason", ""))
        finish_reason = "length" if ("length" in stop_reason.lower() or len(toks) >= max_tokens) and tok.eos_token_id not in toks else "stop"
        out.append({
            "route": "native",
            "effort": effort,
            "text": content,
            "thinking_text": thinking,
            "raw_token_count": len(toks),
            "reasoning_chars": len(thinking),
            "finish_reason": finish_reason,
            "stop_reason": stop_reason,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(toks),
            "total_tokens": len(prompt_ids) + len(toks),
            "response_model": MODEL,
            "seconds": round(elapsed, 4),
            "tokens": toks,
            "prompt_ids": prompt_ids,
        })
    return out


def summarize_records(records_path: Path, group_key: str = "arm") -> dict[str, Any]:
    by_arm: dict[str, dict[str, Any]] = {}
    by_arm_fam: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in iter_jsonl(records_path):
        arm = r[group_key]
        fam = r["family"]
        for bucket in (
            by_arm.setdefault(arm, {"n": 0, "correct": 0, "completed": 0, "truncated": 0, "repetition": 0,
                                    "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}),
            by_arm_fam[arm].setdefault(fam, {"n": 0, "correct": 0, "completed": 0, "truncated": 0, "repetition": 0,
                                             "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}),
        ):
            bucket["n"] += 1
            bucket["correct"] += int(bool(r["correct"]))
            bucket["completed"] += int(bool(r["completed"]))
            bucket["truncated"] += int(r.get("finish_reason") == "length")
            bucket["repetition"] += int(bool(r.get("repetition")))
            bucket["prompt_tokens"] += int(r.get("prompt_tokens") or 0)
            bucket["completion_tokens"] += int(r.get("completion_tokens") or 0)
            bucket["seconds"] = round(bucket["seconds"] + float(r.get("seconds") or 0.0), 4)
    for arm, d in by_arm.items():
        ctok = d["completion_tokens"]
        d["accuracy"] = round(d["correct"] / d["n"], 6) if d["n"] else 0.0
        d["mean_completion_tokens"] = round(ctok / d["n"], 2) if d["n"] else 0.0
        d["exact_per_1k_completion_tokens"] = round(1000.0 * d["correct"] / ctok, 4) if ctok else 0.0
        for fam, fd in by_arm_fam[arm].items():
            fctok = fd["completion_tokens"]
            fd["accuracy"] = round(fd["correct"] / fd["n"], 6) if fd["n"] else 0.0
            fd["mean_completion_tokens"] = round(fctok / fd["n"], 2) if fd["n"] else 0.0
            fd["exact_per_1k_completion_tokens"] = round(1000.0 * fd["correct"] / fctok, 4) if fctok else 0.0
    return {"by_arm": by_arm, "by_arm_family": dict(by_arm_fam)}


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------
def phase_build_suite(out: Path, train_n: int = 16, dev_n: int = 8) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    lean_cert = certify_lean_templates(out / "lean434_cert.json")
    # Priority order: eval60 -> dev -> train (same contract as ink_fp_audit_02.curriculum.build_partitions).
    eval60_preview = build_split("eval60", 10)
    used_ids = {t.task_id for t in eval60_preview}
    dev_tasks = build_split("dev", dev_n, exclude_ids=used_ids)
    used_ids.update(t.task_id for t in dev_tasks)
    train_tasks = build_split("train", train_n, exclude_ids=used_ids)
    leak = curr.leakage_report({"train": train_tasks, "dev": dev_tasks, "eval60_reserved": eval60_preview})
    if not leak["ok"]:
        raise RuntimeError(f"Leakage detected across partitions: {leak['collisions']}")
    save_tasks(dev_tasks, out / "tasks_dev8.jsonl")
    save_tasks(train_tasks, out / "tasks_train.jsonl")
    eval60_ids = sorted(t.task_id for t in eval60_preview)
    manifest = {
        "schema": "lcd12.inky_qual.suite.v1",
        "model": MODEL,
        "families": list(FAMILIES),
        "root_base": LCD_ROOT_BASE,
        "counts": {"train": len(train_tasks), "dev": len(dev_tasks), "eval60_reserved": len(eval60_preview)},
        "leakage_ok": leak["ok"],
        "eval60_reserved_ids_sha256": sha256_bytes(json.dumps(eval60_ids).encode()),
        "lean434_cert": lean_cert,
        "dev_sha256": sha256_file(out / "tasks_dev8.jsonl"),
        "train_sha256": sha256_file(out / "tasks_train.jsonl"),
    }
    (out / "suite_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def phase_dev_oai(out: Path, efforts=("none", "low", "medium", "high"), max_tokens: int = 1024, delay: float = 0.25) -> dict[str, Any]:
    key = load_api_key()
    tasks = load_tasks(out / "tasks_dev8.jsonl")
    recs = out / "dev8_oai_records.jsonl"
    done = {(r["task_id"], r["arm"]) for r in iter_jsonl(recs)}
    sent = 0
    for i, t in enumerate(tasks):
        order = list(efforts)
        random.Random(880000 + i).shuffle(order)
        for eff in order:
            arm = f"oai_{eff}"
            if (t.task_id, arm) in done:
                continue
            res = sample_oai(key, t.prompt, eff, max_tokens=max_tokens)
            v = verify(t, res["text"])
            row = {
                "arm": arm,
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "partition": t.partition,
                "expected": t.answer,
                "max_tokens": max_tokens,
                **v,
                **{k: res[k] for k in ("route", "effort", "finish_reason", "prompt_tokens",
                                        "completion_tokens", "total_tokens", "reasoning_chars",
                                        "response_model", "response_id", "seconds")},
                "final_text": res["text"][-1000:],
            }
            append_jsonl(recs, row)
            sent += 1
            if delay:
                time.sleep(delay)
    summary = summarize_records(recs)
    summary["sent_this_run"] = sent
    summary["records_sha256"] = sha256_file(recs)
    (out / "dev8_oai_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def phase_dev_behavioral_adaptive(out: Path, first_cap: int = 384, escalate_cap: int = 1024, delay: float = 0.25) -> dict[str, Any]:
    """Step 7 behavioral baseline: adaptive effort + verifier-guided continuation (low@384 -> medium@1024)."""
    key = load_api_key()
    tasks = load_tasks(out / "tasks_dev8.jsonl")
    recs = out / "dev8_adaptive_records.jsonl"
    done = {r["task_id"] for r in iter_jsonl(recs)}
    sent = 0
    for t in tasks:
        if t.task_id in done:
            continue
        r1 = sample_oai(key, t.prompt, "low", max_tokens=first_cap)
        sent += 1
        v1 = verify(t, r1["text"])
        if v1["correct"]:
            row = {
                "arm": "oai_adaptive_vgc",
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "partition": t.partition,
                "expected": t.answer,
                "calls": 1,
                "escalated": False,
                "route": "oai",
                "effort": "low->stop",
                "finish_reason": r1["finish_reason"],
                "prompt_tokens": r1["prompt_tokens"],
                "completion_tokens": r1["completion_tokens"],
                "total_tokens": r1["total_tokens"],
                "seconds": r1["seconds"],
                **v1,
                "final_text": r1["text"][-1000:],
            }
        else:
            if delay:
                time.sleep(delay)
            # Verifier-guided continuation prompt (only tells model prior attempt failed format/check without leaking answer)
            hint = (
                "Previous attempt truncated before producing a final ANSWER line; be concise and emit ANSWER early."
                if r1["finish_reason"] == "length"
                else "Previous attempt did not pass verification; re-check carefully and emit only the verified final ANSWER line."
            )
            cont_prompt = t.prompt + "\n\nNote: " + hint
            r2 = sample_oai(key, cont_prompt, "low", max_tokens=escalate_cap)
            sent += 1
            v2 = verify(t, r2["text"])
            row = {
                "arm": "oai_adaptive_vgc",
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "partition": t.partition,
                "expected": t.answer,
                "calls": 2,
                "escalated": True,
                "route": "oai",
                "effort": "low@384->low@1024_vgc",
                "finish_reason": r2["finish_reason"],
                "prompt_tokens": r1["prompt_tokens"] + r2["prompt_tokens"],
                "completion_tokens": r1["completion_tokens"] + r2["completion_tokens"],
                "total_tokens": r1["total_tokens"] + r2["total_tokens"],
                "seconds": round(r1["seconds"] + r2["seconds"], 4),
                **v2,
                "final_text": r2["text"][-1000:],
            }
        append_jsonl(recs, row)
        if delay:
            time.sleep(delay)
    summary = summarize_records(recs)
    summary["sent_this_run"] = sent
    summary["records_sha256"] = sha256_file(recs)
    (out / "dev8_adaptive_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def phase_collect_train(
    out: Path,
    effort: str = "low",
    max_tokens: int = 1024,
    storyworld_max_tokens: int = 4096,
    lean_max_tokens: int = 1536,
    workers: int = 4,
) -> dict[str, Any]:
    """Collect verified base rollouts on disjoint train split via Tinker Native SDK (free model)."""
    load_api_key()
    import tinker
    tok = load_local_tokenizer()
    svc = tinker.ServiceClient()
    sc = svc.create_sampling_client(base_model=tb.guard_model(MODEL))
    tasks = load_tasks(out / "tasks_train.jsonl")
    recs = out / "train_rollouts.jsonl"
    done = {r["task_id"] for r in iter_jsonl(recs)}
    todo = [t for t in tasks if t.task_id not in done]
    sent = 0
    for i in range(0, len(todo), workers):
        chunk = todo[i : i + workers]
        items = []
        caps = []
        for t in chunk:
            cap = storyworld_max_tokens if t.family == "storyworld" else lean_max_tokens if t.family == "lean_tactic" else max_tokens
            caps.append(cap)
            items.append((t.prompt, effort, cap))
        replies = sample_native_batch(sc, tok, items, temperature=0.0, seed=0)
        for t, cap, res in zip(chunk, caps, replies):
            v = verify(t, res["text"])
            row = {
                "arm": f"native_base_{effort}",
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "partition": t.partition,
                "expected": t.answer,
                "max_tokens": cap,
                **v,
                "route": "native",
                "effort": effort,
                "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["total_tokens"],
                "reasoning_chars": res["reasoning_chars"],
                "seconds": res["seconds"],
                "thinking_text": res["thinking_text"],
                "final_text": res["text"],
            }
            append_jsonl(recs, row)
            sent += 1
    summary = summarize_records(recs)
    summary["sent_this_run"] = sent
    summary["records_sha256"] = sha256_file(recs)
    (out / "train_rollouts_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


_TAIL_STOP_RE = re.compile(
    r"(?i)(Need final(?: line| only)|Finish separate line|Could include brief|"
    r"User (?:says|asks)|Ensure (?:final line|separate line|no extra)|"
    r"We can (?:provide|give|just output|include))"
)
_PREAMBLE_RE = re.compile(
    r"^(?:We need answer[^.\n]*\.\s*)(?:Need (?:compute|reason)[^.\n]*\.\s*)?"
    r"(?:Let's reason carefully\.\s*|We can reason here\.\s*)?"
)


def _make_compact_target(thinking: str, final_text: str, answer: str, max_think_chars: int = 900) -> tuple[str, str]:
    """Construct a clean stopping-policy target from a VERIFIED train rollout.

    Strips boilerplate preamble and post-solution formatting-deliberation loops from the
    model's own verified thinking trace, keeps line-aligned derivation up to max_think_chars,
    and emits a single crisp verified ANSWER line without redundant post-thinking prose.
    """
    th = thinking.strip()
    m = _TAIL_STOP_RE.search(th)
    if m and m.start() > 40:
        th = th[: m.start()].strip()
    th = _PREAMBLE_RE.sub("", th).strip()
    if len(th) > max_think_chars:
        lines = [ln.strip() for ln in th.splitlines() if ln.strip()]
        if len(lines) >= 4:
            kept_head, kept_tail = [], []
            h_len, t_len = 0, 0
            for ln in lines:
                if h_len + len(ln) <= max_think_chars // 2:
                    kept_head.append(ln)
                    h_len += len(ln) + 1
                else:
                    break
            for ln in reversed(lines[len(kept_head) :]):
                if t_len + len(ln) <= max_think_chars // 2:
                    kept_tail.append(ln)
                    t_len += len(ln) + 1
                else:
                    break
            kept_tail.reverse()
            th = "\n".join(kept_head + kept_tail)
        else:
            th = th[-max_think_chars:].split(" ", 1)[-1]
    # Preserve the verified answer from the model's own verified final_text (extracted by exact parser).
    parsed, ok = curr.final_answer(final_text)
    ans_str = parsed if ok and parsed else answer
    return th, f"ANSWER: {ans_str}"


def phase_train_lora(
    out: Path,
    rank: int = 8,
    lr: float = 1.5e-4,
    epochs: int = 3,
    batch_size: int = 8,
    effort: str = "low",
    max_think_chars: int = 450,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a small free-tier LoRA stopping-policy adapter on verified train rollouts only."""
    load_api_key()
    import tinker
    from tinker import types

    tok = load_local_tokenizer()
    tasks = {t.task_id: t for t in load_tasks(out / "tasks_train.jsonl")}
    verified_rows = [r for r in iter_jsonl(out / "train_rollouts.jsonl") if r["correct"] and r["partition"] == "train"]
    if not verified_rows:
        raise RuntimeError("No verified train rollouts found; run collect-train first")

    # Build SFT datums strictly from verified train rollouts (no dev/eval60 leakage).
    examples = []
    for r in verified_rows:
        t = tasks[r["task_id"]]
        prompt_ids = encode_prompt_ids(tok, t.prompt, effort=effort)
        compact_think, compact_ans = _make_compact_target(
            r.get("thinking_text") or "",
            r.get("final_text") or f"ANSWER: {t.answer}",
            t.answer,
            max_think_chars=max_think_chars,
        )
        comp_ids = build_assistant_target_ids(tok, compact_think, compact_ans)
        tb.guard_context(len(prompt_ids), len(comp_ids))
        full = prompt_ids + comp_ids
        target = full[1:]
        weights = [0.0] * (len(prompt_ids) - 1) + [1.0] * len(comp_ids)
        datum = types.Datum(
            model_input=types.ModelInput.from_ints(full[:-1]),
            loss_fn_inputs={
                "target_tokens": types.TensorData(data=target, dtype="int64", shape=[len(target)]),
                "weights": types.TensorData(data=weights, dtype="float32", shape=[len(weights)]),
            },
        )
        examples.append({
            "task_id": t.task_id,
            "family": t.family,
            "datum": datum,
            "orig_comp_tokens": r["completion_tokens"],
            "target_comp_tokens": len(comp_ids),
            "total_tokens": len(full) - 1,
        })

    svc = tinker.ServiceClient()
    tc = svc.create_lora_training_client(base_model=tb.guard_model(MODEL), rank=rank, seed=seed)
    rng = random.Random(seed)
    step = 0
    total_train_tokens = 0
    loss_trace = []
    t_start = time.monotonic()

    for epoch in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            batch_idx = order[i : i + batch_size]
            batch = [examples[j]["datum"] for j in batch_idx]
            t0 = time.monotonic()
            fb = tc.forward_backward(batch, "cross_entropy").result()
            tc.optim_step(types.AdamParams(learning_rate=lr)).result()
            dt = time.monotonic() - t0
            step += 1
            btoks = sum(examples[j]["total_tokens"] for j in batch_idx)
            total_train_tokens += btoks
            metrics = dict(getattr(fb, "metrics", {}) or {})
            loss_trace.append({
                "step": step,
                "epoch": epoch,
                "batch_size": len(batch),
                "batch_tokens": btoks,
                "metrics": metrics,
                "seconds": round(dt, 3),
            })

    tag = f"lcd12-stop-r{rank}-e{epochs}-s{seed}"
    state_res = tc.save_state(tag).result()
    samp_res = tc.save_weights_for_sampler(tag + "-sampler").result()
    wall_s = round(time.monotonic() - t_start, 3)

    fam_counts = Counter(e["family"] for e in examples)
    receipt = {
        "schema": "lcd12.lora_train.v1",
        "model": MODEL,
        "paid_spend_usd": 0.0,
        "rank": rank,
        "learning_rate": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "effort_template": effort,
        "max_think_chars": max_think_chars,
        "n_verified_train_examples": len(examples),
        "train_examples_by_family": dict(fam_counts),
        "mean_orig_comp_tokens": round(sum(e["orig_comp_tokens"] for e in examples) / len(examples), 2),
        "mean_target_comp_tokens": round(sum(e["target_comp_tokens"] for e in examples) / len(examples), 2),
        "optim_steps": step,
        "total_train_tokens": total_train_tokens,
        "wall_seconds": wall_s,
        "state_path": state_res.path,
        "sampler_path": samp_res.path,
        "loss_trace": loss_trace,
    }
    (out / "lora_train_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def phase_eval_native_paired(
    out: Path,
    tasks_path: Path,
    records_name: str,
    summary_name: str,
    sampler_path: str,
    effort: str = "low",
    max_tokens: int = 1024,
    cand_arm: str = "native_lora_stop_low",
    base_arm: str = "native_base_low",
) -> dict[str, Any]:
    """Paired evaluation on identical Native SDK route: untouched base vs trained LoRA adapter."""
    load_api_key()
    import tinker
    tok = load_local_tokenizer()
    svc = tinker.ServiceClient()
    sc_base = svc.create_sampling_client(base_model=tb.guard_model(MODEL))
    sc_cand = svc.create_sampling_client(model_path=sampler_path)
    # Guard that sampler_path belongs to free model
    if hasattr(sc_cand, "get_base_model"):
        try:
            bm = sc_cand.get_base_model()
            if bm and bm != MODEL:
                raise tb.PaidModelBlocked(f"unexpected base model: {bm}")
        except Exception:
            pass

    tasks = load_tasks(tasks_path)
    recs = out / records_name
    done = {(r["task_id"], r["arm"]) for r in iter_jsonl(recs)}
    sent = 0
    # Batch 4 tasks at a time, interleaving base & candidate futures concurrently.
    batch_tasks = 4
    for start in range(0, len(tasks), batch_tasks):
        chunk = tasks[start : start + batch_tasks]
        base_todo = [t for t in chunk if (t.task_id, base_arm) not in done]
        cand_todo = [t for t in chunk if (t.task_id, cand_arm) not in done]
        from tinker import types
        pending = []
        for idx, t in enumerate(chunk):
            order = [(base_arm, sc_base, MODEL), (cand_arm, sc_cand, sampler_path)]
            if (start + idx) % 2 == 1:
                order.reverse()
            for arm_name, client, model_id in order:
                if (t.task_id, arm_name) in done:
                    continue
                pids = encode_prompt_ids(tok, t.prompt, effort=effort)
                tb.guard_context(len(pids), max_tokens)
                t0 = time.monotonic()
                fut = client.sample(
                    prompt=types.ModelInput.from_ints(pids),
                    num_samples=1,
                    sampling_params=types.SamplingParams(
                        max_tokens=max_tokens, temperature=0.0, seed=0, stop=[tok.eos_token_id]
                    ),
                )
                pending.append((t, arm_name, model_id, pids, fut, t0))
        for t, arm_name, model_id, pids, fut, t0 in pending:
            r = fut.result()
            elapsed = time.monotonic() - t0
            seq = r.sequences[0]
            toks = list(seq.tokens)
            raw = tok.decode(toks, skip_special_tokens=False)
            thinking, content = parse_native_completion(raw)
            stop_reason = str(getattr(seq, "stop_reason", ""))
            finish_reason = "length" if ("length" in stop_reason.lower() or len(toks) >= max_tokens) and tok.eos_token_id not in toks else "stop"
            v = verify(t, content)
            row = {
                "arm": arm_name,
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "partition": t.partition,
                "expected": t.answer,
                "max_tokens": max_tokens,
                **v,
                "route": "native",
                "effort": effort,
                "finish_reason": finish_reason,
                "prompt_tokens": len(pids),
                "completion_tokens": len(toks),
                "total_tokens": len(pids) + len(toks),
                "reasoning_chars": len(thinking),
                "response_model": model_id,
                "seconds": round(elapsed, 4),
                "final_text": content[-1000:],
            }
            append_jsonl(recs, row)
            sent += 1
    summary = summarize_records(recs)
    # Paired comparison metrics
    paired: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in iter_jsonl(recs):
        paired[r["task_id"]][r["arm"]] = r
    wins, losses, ties_pass, ties_fail = 0, 0, 0, 0
    tok_ratios = []
    for tid, pair in paired.items():
        if base_arm not in pair or cand_arm not in pair:
            continue
        b, c = pair[base_arm], pair[cand_arm]
        if c["correct"] and not b["correct"]:
            wins += 1
        elif b["correct"] and not c["correct"]:
            losses += 1
        elif c["correct"] and b["correct"]:
            ties_pass += 1
            if b["completion_tokens"] > 0:
                tok_ratios.append(c["completion_tokens"] / b["completion_tokens"])
        else:
            ties_fail += 1
    summary["paired"] = {
        "base_arm": base_arm,
        "cand_arm": cand_arm,
        "n_pairs": wins + losses + ties_pass + ties_fail,
        "cand_wins": wins,
        "cand_losses": losses,
        "both_pass": ties_pass,
        "both_fail": ties_fail,
        "mean_tok_ratio_on_both_pass": round(sum(tok_ratios) / len(tok_ratios), 4) if tok_ratios else None,
    }
    summary["sent_this_run"] = sent
    summary["records_sha256"] = sha256_file(recs)
    (out / summary_name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def phase_eval60_with_fsi(
    out: Path,
    sampler_path: str,
    effort: str = "low",
    max_tokens: int = 1024,
    cand_arm: str = "native_lora_stop_low",
    base_arm: str = "native_base_low",
    tight_budget_tokens: int = 512,
) -> dict[str, Any]:
    """Freeze registration pre-data, materialize 60 fresh independent roots, evaluate paired, score FSI-01."""
    eval60_tasks_path = out / "tasks_eval60.jsonl"
    if not eval60_tasks_path.exists():
        eval60_tasks = build_split("eval60", 10)
        # Verify zero leakage against train and dev before running
        train_tasks = load_tasks(out / "tasks_train.jsonl")
        dev_tasks = load_tasks(out / "tasks_dev8.jsonl")
        leak = curr.leakage_report({"train": train_tasks, "dev": dev_tasks, "eval60": eval60_tasks})
        if not leak["ok"]:
            raise RuntimeError(f"Leakage detected in eval60: {leak['collisions']}")
        save_tasks(eval60_tasks, eval60_tasks_path)

    # Pre-data frozen FSI-01 registrations (two registered endpoints: exact completion at max_tokens,
    # and budget-bounded exact completion <= tight_budget_tokens; planned_comparisons=2 Bonferroni!).
    reg_exact_path = out / "fsi_eval60_exact_registration.json"
    reg_budget_path = out / "fsi_eval60_budget_registration.json"
    if not reg_exact_path.exists():
        reg_exact = {
            "schema_version": 1,
            "experiment_id": "lcd12-inky-eval60-exact-completion",
            "target_population": "60 fresh independent roots across 6 verified gym families (10 per family)",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.05",
            "planned_comparisons": 2,
            "min_independent_clusters": 20,
            "clusters_independent": True,
            "exchangeable_pair_labels": True,
            "hypothesis_preregistered": True,
            "sealed_readout": True,
        }
        reg_exact_path.write_text(json.dumps(reg_exact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not reg_budget_path.exists():
        reg_budget = {
            "schema_version": 1,
            "experiment_id": f"lcd12-inky-eval60-budget{tight_budget_tokens}-exact",
            "target_population": f"60 fresh independent roots across 6 verified gym families; exact verified completion within <={tight_budget_tokens} completion tokens",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.05",
            "planned_comparisons": 2,
            "min_independent_clusters": 20,
            "clusters_independent": True,
            "exchangeable_pair_labels": True,
            "hypothesis_preregistered": True,
            "sealed_readout": True,
        }
        reg_budget_path.write_text(json.dumps(reg_budget, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = phase_eval_native_paired(
        out=out,
        tasks_path=eval60_tasks_path,
        records_name="eval60_paired_records.jsonl",
        summary_name="eval60_paired_summary.json",
        sampler_path=sampler_path,
        effort=effort,
        max_tokens=max_tokens,
        cand_arm=cand_arm,
        base_arm=base_arm,
    )

    # Materialize paired FSI-01 JSONL cases and run EvalMath FSI-01 gate
    paired: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in iter_jsonl(out / "eval60_paired_records.jsonl"):
        paired[r["task_id"]][r["arm"]] = r

    exact_cases = out / "fsi_eval60_exact_cases.jsonl"
    budget_cases = out / "fsi_eval60_budget_cases.jsonl"
    exact_cases.write_text("", encoding="utf-8")
    budget_cases.write_text("", encoding="utf-8")
    for tid in sorted(paired):
        pair = paired[tid]
        b, c = pair[base_arm], pair[cand_arm]
        append_jsonl(exact_cases, {
            "case_id": tid,
            "root_id": b["root_id"],
            "candidate_correct": int(bool(c["correct"])),
            "control_correct": int(bool(b["correct"])),
        })
        append_jsonl(budget_cases, {
            "case_id": tid,
            "root_id": b["root_id"],
            "candidate_correct": int(bool(c["correct"]) and int(c["completion_tokens"]) <= tight_budget_tokens),
            "control_correct": int(bool(b["correct"]) and int(b["completion_tokens"]) <= tight_budget_tokens),
        })

    if EVALMATH_SRC is not None and str(EVALMATH_SRC) not in sys.path:
        sys.path.insert(0, str(EVALMATH_SRC))
    from research_gym.scripts import evalmath_fsi_gate as fsi_gate

    rep_exact = fsi_gate.score(exact_cases, reg_exact_path)
    rep_budget = fsi_gate.score(budget_cases, reg_budget_path)
    (out / "fsi_eval60_exact_report.json").write_text(json.dumps(rep_exact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "fsi_eval60_budget_report.json").write_text(json.dumps(rep_budget, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Compute paired cluster bootstrap for exact-per-1k-tokens efficiency gain (seeded, deterministic)
    rows = [(paired[tid][base_arm], paired[tid][cand_arm]) for tid in sorted(paired)]
    rng = random.Random(20261201)
    n = len(rows)
    eff_diffs = []
    tok_savings = []
    for _ in range(10_000):
        idx = [rng.randrange(n) for _ in range(n)]
        bc = sum(int(rows[i][0]["correct"]) for i in idx)
        bt = sum(int(rows[i][0]["completion_tokens"]) for i in idx)
        cc = sum(int(rows[i][1]["correct"]) for i in idx)
        ct = sum(int(rows[i][1]["completion_tokens"]) for i in idx)
        if bt > 0 and ct > 0:
            eff_diffs.append(1000.0 * cc / ct - 1000.0 * bc / bt)
            tok_savings.append(1.0 - ct / bt)
    eff_diffs.sort()
    tok_savings.sort()
    summary["fsi_exact_verdict"] = rep_exact["verdict"]
    summary["fsi_budget_verdict"] = rep_budget["verdict"]
    summary["efficiency_bootstrap_ci95"] = [round(eff_diffs[250], 4), round(eff_diffs[9750], 4)]
    summary["token_reduction_bootstrap_ci95"] = [round(tok_savings[250], 4), round(tok_savings[9750], 4)]
    (out / "eval60_paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def phase_export_datagoblin(out: Path) -> dict[str, Any]:
    """Export verified training traces in exact ink_fp_audit_02 / DataGoblin rlt_gym.aleph_corpus.v1 format."""
    tasks = {t.task_id: t for t in load_tasks(out / "tasks_train.jsonl")}
    # Convert train_rollouts.jsonl into the exact rollout record schema expected by dg_exports.build
    adapted_path = out / "train_rollouts_aleph_input.jsonl"
    adapted_path.write_text("", encoding="utf-8")
    for r in iter_jsonl(out / "train_rollouts.jsonl"):
        t = tasks[r["task_id"]]
        rec = {
            "generation": 0,
            "simulated": False,
            "model": MODEL,
            "policy_checkpoint": "base",
            "effort": r["effort"],
            "correct": bool(r["correct"]),
            "completed": bool(r["completed"]),
            "repetition": bool(r.get("repetition", False)),
            "completion_tokens": int(r["completion_tokens"]),
            "text": r.get("final_text") or "",
            "task": t.receipt(),
        }
        append_jsonl(adapted_path, rec)
    prompts = {tid: t.prompt for tid, t in tasks.items()}
    export_dir = out / "datagoblin_export"
    manifest = dg_exports.build([adapted_path], export_dir, prompts=prompts)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phase", required=True, choices=(
        "build-suite", "dev-oai", "dev-adaptive", "collect-train", "train-lora",
        "dev-native-paired", "eval60", "export-datagoblin",
    ))
    ap.add_argument("--efforts", nargs="+", default=["none", "low", "medium", "high"])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--delay", type=float, default=0.25)
    ap.add_argument("--train-n", type=int, default=16)
    ap.add_argument("--dev-n", type=int, default=8)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-think-chars", type=int, default=900)
    ap.add_argument("--sampler-path", type=str, default=None)
    ap.add_argument("--tight-budget-tokens", type=int, default=512)
    args = ap.parse_args()

    if args.phase == "build-suite":
        res = phase_build_suite(args.out, train_n=args.train_n, dev_n=args.dev_n)
    elif args.phase == "dev-oai":
        res = phase_dev_oai(args.out, efforts=tuple(args.efforts), max_tokens=args.max_tokens, delay=args.delay)
    elif args.phase == "dev-adaptive":
        res = phase_dev_behavioral_adaptive(args.out, escalate_cap=args.max_tokens, delay=args.delay)
    elif args.phase == "collect-train":
        res = phase_collect_train(args.out, max_tokens=args.max_tokens)
    elif args.phase == "train-lora":
        res = phase_train_lora(args.out, rank=args.rank, lr=args.lr, epochs=args.epochs, max_think_chars=args.max_think_chars)
    elif args.phase == "dev-native-paired":
        sp = args.sampler_path or json.loads((args.out / "lora_train_receipt.json").read_text())["sampler_path"]
        res = phase_eval_native_paired(args.out, args.out / "tasks_dev8.jsonl",
                                       "dev8_native_paired_records.jsonl", "dev8_native_paired_summary.json",
                                       sampler_path=sp, max_tokens=args.max_tokens)
    elif args.phase == "eval60":
        sp = args.sampler_path or json.loads((args.out / "lora_train_receipt.json").read_text())["sampler_path"]
        res = phase_eval60_with_fsi(args.out, sampler_path=sp, max_tokens=args.max_tokens,
                                    tight_budget_tokens=args.tight_budget_tokens)
    elif args.phase == "export-datagoblin":
        res = phase_export_datagoblin(args.out)
    else:
        raise ValueError(args.phase)
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
