"""LCD-13: Precision-preserving stopping-policy distillation on Inkling-2-Mini (free tier only).

Continues PR #439 from LCD-12 (commit a2557f83c5cdf170d33f358fc537b52d4a83886c).
Preserves LCD-12 receipts read-only and excludes all LCD-12 roots from LCD-13 splits.

Reuses:
  - experiments.lcd_campaign.inky_qual (Native SDK helpers, Lean 4.34.1 cert, boolean_world_repair)
  - research_gym.ink_fp_audit_02.curriculum / gyms / exports / tinker_backend
  - research_gym.envs.coupled_storyworld (progressive Storyworld tiers + exact subgoal certificates)
  - EvalMath spiral_ln.evaluation_finite_sample (FSI-01 gate + independent noninferiority)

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
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.lcd_campaign import inky_qual as iq
from research_gym.envs.coupled_storyworld import CoupledStoryworldEnv, StoryState
from research_gym.ink_fp_audit_02 import curriculum as curr
from research_gym.ink_fp_audit_02 import exports as dg_exports
from research_gym.ink_fp_audit_02 import gyms as audit_gyms
from research_gym.ink_fp_audit_02 import tinker_backend as tb
from research_gym.ink_fp_audit_02.curriculum import Task, verify

MODEL = iq.MODEL  # "thinkingmachines/Inkling-2-Mini:peft:65536:free"
LCD12_DIR = REPO / "experiments" / "lcd_campaign" / "inky_qual_20261201"
LCD12_SAMPLER = "tinker://6853ef50-3920-53cd-9d3a-2e52ef581cc3:train:0/sampler_weights/lcd12-stop-r8-e3-s42-sampler"

# Completely disjoint root ranges from LCD-12 (51M/52M/53M) and audit-02 (10M..40M).
LCD13_ROOT_BASE = {
    "train": 61_000_000,
    "dev": 62_000_000,
    "confirm300": 63_000_000,
}

FAMILIES = iq.FAMILIES  # 6 verified families


# ---------------------------------------------------------------------------
# Expanded progressive Storyworld & Recurrent-Stopping curricula (Item 4)
# ---------------------------------------------------------------------------
def _storyworld_certificate(env: CoupledStoryworldEnv, start: StoryState, horizon: int) -> dict[str, Any]:
    """Exact BFS reachability with verified intermediate subgoals or compact unreachability certificate."""
    ok, path = env.reachable(start, horizon, other_mode="model")
    if ok:
        s = start
        steps = []
        actions = []
        for entry in path:
            sa = entry.split("/")[0]
            oa = env.other_policy(s)
            ns = env.step(s, sa, oa)
            actions.append(sa)
            steps.append({
                "self_action": sa,
                "rival_action": oa,
                "next_state": ns.to_dict(),
            })
            s = ns
        return {
            "reachable": True,
            "start": start.to_dict(),
            "horizon": horizon,
            "witness": ",".join(actions),
            "subgoal_trace": steps,
            "compact_summary": " -> ".join(
                f"{st['self_action']}(t={st['next_state']['trust']},e={st['next_state']['evidence']},"
                f"h={st['next_state']['heat']},s={st['next_state']['scene']})"
                for st in steps
            ),
        }
    # Compute compact BFS unreachability invariants
    frontier = {start}
    visited = {start}
    max_e, max_t_term, min_h_term = start.evidence, -9, 9
    term_count = 0
    for _ in range(horizon):
        nxt = set()
        for st in frontier:
            if env.terminal(st):
                continue
            oa = env.other_policy(st)
            for sa in env.self_actions:
                ns = env.step(st, sa, oa)
                visited.add(ns)
                nxt.add(ns)
                max_e = max(max_e, ns.evidence)
                if env.terminal(ns):
                    term_count += 1
                    max_t_term = max(max_t_term, ns.trust)
                    min_h_term = min(min_h_term, ns.heat)
        frontier = nxt
    if term_count == 0:
        reason = f"scene cannot reach 5 within {horizon} actions"
    elif max_e < 3:
        reason = f"maximum reachable evidence is {max_e} < 3"
    elif max_t_term < 1:
        reason = f"maximum reachable terminal trust is {max_t_term} < 1"
    elif min_h_term > 2:
        reason = f"minimum reachable terminal heat is {min_h_term} > 2"
    else:
        reason = "no reachable terminal state simultaneously satisfies trust>=1, evidence>=3, heat<=2"
    return {
        "reachable": False,
        "start": start.to_dict(),
        "horizon": horizon,
        "witness": "NONE",
        "n_reachable_states": len(visited),
        "max_reachable_evidence": max_e,
        "blocking_invariant": reason,
        "compact_summary": f"Exhaustive check ({len(visited)} states within {horizon} steps): {reason}.",
    }


def make_storyworld_progressive(root: int, partition: str) -> Task:
    """Progressive 3-tier Storyworld using exact CoupledStoryworldEnv + subgoal/unreachability certs."""
    r = random.Random(root)
    env = CoupledStoryworldEnv()
    tier = root % 3  # 0=compact(2-3), 1=medium(3-4), 2=hard(4-6)
    want = (root // 3) % 2 == 0  # balanced reachable / unreachable
    scene_ranges = {0: (2, 3), 1: (1, 2), 2: (0, 2)}
    horizon_ranges = {0: (2, 3), 1: (3, 4), 2: (4, 6)}
    s_lo, s_hi = scene_ranges[tier]
    h_lo, h_hi = horizon_ranges[tier]
    chosen_s, chosen_h = None, None
    for _ in range(128):
        s = StoryState(
            trust=r.randint(-2, 2),
            evidence=r.randint(0, 3),
            heat=r.randint(0, 3),
            scene=r.randint(s_lo, s_hi),
        )
        horizon = r.randint(h_lo, h_hi)
        ok, _ = env.reachable(s, horizon, other_mode="model")
        if ok == want:
            chosen_s, chosen_h = s, horizon
            break
    if chosen_s is None:
        chosen_s, chosen_h = s, horizon
    cert = _storyworld_certificate(env, chosen_s, chosen_h)
    cert["tier"] = tier
    prompt = (
        audit_gyms.STORY_RULES
        + f"\nStart: {chosen_s.to_dict()}. Within at most {chosen_h} of your actions, give a plan "
        "that reaches the secret ending, as comma-separated action names, or NONE if impossible."
        + iq.SUFFIX.format(fmt="<action,action,... | NONE>")
    )
    return Task(
        task_id=f"storyworld-{curr.semantic_id('storyworld', [chosen_s.to_dict(), chosen_h])}",
        family="storyworld",
        prompt=prompt,
        answer=cert["witness"],
        source_root=root,
        source_world=f"storyworld:{root}",
        source_repo="LoopedTransformers/research_gym/envs/coupled_storyworld.py",
        generator="lcd13.make_storyworld_progressive",
        generator_version=f"v2-tier{tier}",
        difficulty=round(0.4 + 0.25 * tier, 2),
        verifier="storyworld_plan.v1",
        verify_cost_ms=1.0,
        partition=partition,
        certificate=cert,
    )


def make_recurrent_stopping_progressive(root: int, partition: str) -> Task:
    """Progressive 3-tier iterated affine recurrence halting with exact orbit certificate."""
    r = random.Random(root)
    tier = root % 3  # 0=short(3..8), 1=medium(8..14), 2=hard(12..24)
    mod_choices = {0: [11, 13, 17], 1: [17, 19, 23], 2: [23, 29, 31]}
    step_bounds = {0: (3, 8), 1: (8, 14), 2: (12, 24)}
    lo, hi = step_bounds[tier]
    best = None
    for _ in range(96):
        m = r.choice(mod_choices[tier])
        a = r.randrange(2, m)
        b = r.randrange(0, m)
        x0 = r.randrange(0, m)
        seen: dict[int, int] = {}
        orbit = []
        x, steps = x0, 0
        while x not in seen:
            seen[x] = steps
            orbit.append(x)
            x = (a * x + b) % m
            steps += 1
        orbit.append(x)
        best = (m, a, b, x0, steps, seen[x], orbit)
        if lo <= steps <= hi:
            break
    m, a, b, x0, steps, entry, orbit = best
    prompt = (
        f"Start with x = {x0}. Repeatedly replace x by ({a}*x + {b}) mod {m}. Stop as soon "
        "as x takes a value it has taken before. How many replacements were applied when you stop?"
        + iq.SUFFIX.format(fmt="<integer>")
    )
    return Task(
        task_id=f"recurrent_stopping-{curr.semantic_id('recurrent_stopping', [a, b, m, x0])}",
        family="recurrent_stopping",
        prompt=prompt,
        answer=str(steps),
        source_root=root,
        source_world=f"recurrent_stopping:{root}",
        source_repo="LoopedTransformers/experiments/lcd_campaign/lcd13.py (extending ink_fp_audit_02.gyms.recurrent_stopping)",
        generator="lcd13.make_recurrent_stopping_progressive",
        generator_version=f"v2-tier{tier}",
        difficulty=round(min(1.0, steps / 22.0), 3),
        verifier="exact_int.v1",
        verify_cost_ms=0.05,
        partition=partition,
        certificate={
            "tier": tier,
            "a": a,
            "b": b,
            "m": m,
            "x0": x0,
            "cycle_entry_step": entry,
            "halt_step": steps,
            "orbit": orbit,
        },
    )


def generate_lcd13_task(family: str, root: int, partition: str) -> Task:
    if family == "storyworld":
        return make_storyworld_progressive(root, partition)
    if family == "recurrent_stopping":
        return make_recurrent_stopping_progressive(root, partition)
    return iq.generate_task(family, root, partition)


def _load_lcd12_ids() -> set[str]:
    ids: set[str] = set()
    for name in ("tasks_train.jsonl", "tasks_dev8.jsonl", "tasks_eval60.jsonl"):
        p = LCD12_DIR / name
        if p.exists():
            for rec in iq.iter_jsonl(p):
                ids.add(rec["task_id"])
    return ids


def build_lcd13_split(
    partition: str,
    per_family: int,
    exclude_ids: set[str],
    families=FAMILIES,
) -> list[Task]:
    base = LCD13_ROOT_BASE[partition]
    tasks: list[Task] = []
    seen = set(exclude_ids)
    for fam in families:
        got = 0
        offset = 0
        while got < per_family:
            t = generate_lcd13_task(fam, base + offset, partition)
            offset += 1
            if t.task_id in seen:
                continue
            seen.add(t.task_id)
            tasks.append(t)
            got += 1
    return tasks


def phase_build_suite(out: Path, train_n: int = 20, dev_n: int = 8, confirm_n: int = 50) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    lean_cert = iq.certify_lean_templates(out / "lean434_cert.json")
    lcd12_ids = _load_lcd12_ids()
    # Priority order: confirm300 -> dev -> train, excluding ALL LCD-12 task IDs.
    confirm_preview = build_lcd13_split("confirm300", confirm_n, exclude_ids=lcd12_ids)
    used = set(lcd12_ids) | {t.task_id for t in confirm_preview}
    dev_tasks = build_lcd13_split("dev", dev_n, exclude_ids=used)
    used |= {t.task_id for t in dev_tasks}
    train_tasks = build_lcd13_split("train", train_n, exclude_ids=used)

    # Full leakage audit including LCD-12 frozen splits
    lcd12_all = []
    for name in ("tasks_train.jsonl", "tasks_dev8.jsonl", "tasks_eval60.jsonl"):
        p = LCD12_DIR / name
        if p.exists():
            lcd12_all.extend(iq.load_tasks(p))
    leak = curr.leakage_report({
        "lcd12_frozen": lcd12_all,
        "lcd13_train": train_tasks,
        "lcd13_dev": dev_tasks,
        "lcd13_confirm300_reserved": confirm_preview,
    })
    if not leak["ok"]:
        raise RuntimeError(f"Cross-partition leakage detected: {leak['collisions'][:5]}")

    iq.save_tasks(train_tasks, out / "tasks_train.jsonl")
    iq.save_tasks(dev_tasks, out / "tasks_dev.jsonl")
    # Confirm300 prompts are NOT written yet; only hash their reserved IDs until candidate is frozen.
    confirm_ids = sorted(t.task_id for t in confirm_preview)
    sw_tiers = Counter(t.certificate.get("tier") for t in dev_tasks if t.family == "storyworld")
    rs_tiers = Counter(t.certificate.get("tier") for t in dev_tasks if t.family == "recurrent_stopping")
    manifest = {
        "schema": "lcd13.suite.v1",
        "model": MODEL,
        "lcd12_frozen_excluded_count": len(lcd12_ids),
        "families": list(FAMILIES),
        "root_base": LCD13_ROOT_BASE,
        "counts": {
            "train": len(train_tasks),
            "dev": len(dev_tasks),
            "confirm300_reserved": len(confirm_preview),
        },
        "dev_storyworld_tiers": dict(sw_tiers),
        "dev_recurrent_tiers": dict(rs_tiers),
        "leakage_ok": leak["ok"],
        "confirm300_reserved_ids_sha256": iq.sha256_bytes(json.dumps(confirm_ids).encode()),
        "lean434_cert": lean_cert,
        "train_sha256": iq.sha256_file(out / "tasks_train.jsonl"),
        "dev_sha256": iq.sha256_file(out / "tasks_dev.jsonl"),
    }
    (out / "suite_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Multi-sample / batched Native SDK sampling helper
# ---------------------------------------------------------------------------
def sample_native_clients_batch(
    tok,
    jobs: list[tuple[Any, str, str, int, float, int, int]],
) -> list[list[dict[str, Any]]]:
    """Run heterogeneous Native SDK sampling futures concurrently.

    Each job tuple: (client, prompt, effort, max_tokens, temperature, seed, num_samples).
    """
    from tinker import types

    pending = []
    for client, prompt, effort, max_tokens, temperature, seed, num_samples in jobs:
        pids = iq.encode_prompt_ids(tok, prompt, effort=effort)
        tb.guard_context(len(pids), max_tokens)
        t0 = time.monotonic()
        fut = client.sample(
            prompt=types.ModelInput.from_ints(pids),
            num_samples=num_samples,
            sampling_params=types.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                stop=[tok.eos_token_id],
            ),
        )
        pending.append((fut, pids, effort, max_tokens, t0))
    all_out = []
    for fut, pids, effort, max_tokens, t0 in pending:
        res = fut.result()
        elapsed = time.monotonic() - t0
        seqs_out = []
        for seq in res.sequences:
            toks = list(seq.tokens)
            lps = [float(x) for x in (seq.logprobs or [])]
            raw = tok.decode(toks, skip_special_tokens=False)
            thinking, content = iq.parse_native_completion(raw)
            stop_reason = str(getattr(seq, "stop_reason", ""))
            finish_reason = (
                "length"
                if ("length" in stop_reason.lower() or len(toks) >= max_tokens) and tok.eos_token_id not in toks
                else "stop"
            )
            seqs_out.append({
                "route": "native",
                "effort": effort,
                "text": content,
                "thinking_text": thinking,
                "reasoning_chars": len(thinking),
                "finish_reason": finish_reason,
                "stop_reason": stop_reason,
                "prompt_tokens": len(pids),
                "completion_tokens": len(toks),
                "total_tokens": len(pids) + len(toks),
                "seconds": round(elapsed, 4),
                "tokens": toks,
                "logprobs": lps,
                "prompt_ids": pids,
            })
        all_out.append(seqs_out)
    return all_out


# ---------------------------------------------------------------------------
# Phase: collect-train (new verified rollouts across all 6 families)
# ---------------------------------------------------------------------------
def phase_collect_train(out: Path, workers: int = 6) -> dict[str, Any]:
    iq.load_api_key()
    import tinker

    tok = iq.load_local_tokenizer()
    svc = tinker.ServiceClient()
    sc = svc.create_sampling_client(base_model=tb.guard_model(MODEL))
    tasks = iq.load_tasks(out / "tasks_train.jsonl")
    recs = out / "train_rollouts.jsonl"
    done = {r["task_id"] for r in iq.iter_jsonl(recs)}
    todo = [t for t in tasks if t.task_id not in done]
    sent = 0
    for i in range(0, len(todo), workers):
        chunk = todo[i : i + workers]
        jobs = []
        caps = []
        for t in chunk:
            cap = 3072 if t.family == "storyworld" else 1536 if t.family == "lean_tactic" else 1280 if t.family == "recurrent_stopping" else 1024
            caps.append(cap)
            jobs.append((sc, t.prompt, "low", cap, 0.0, 0, 1))
        batches = sample_native_clients_batch(tok, jobs)
        for t, cap, seqs in zip(chunk, caps, batches):
            res = seqs[0]
            v = verify(t, res["text"])
            iq.append_jsonl(recs, {
                "arm": "native_base_low",
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "partition": t.partition,
                "expected": t.answer,
                "max_tokens": cap,
                **v,
                "route": "native",
                "effort": "low",
                "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["total_tokens"],
                "reasoning_chars": res["reasoning_chars"],
                "seconds": res["seconds"],
                "thinking_text": res["thinking_text"],
                "final_text": res["text"],
            })
            sent += 1
    summary = iq.summarize_records(recs)
    summary["sent_this_run"] = sent
    summary["records_sha256"] = iq.sha256_file(recs)
    (out / "train_rollouts_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Precision-preserving vs concise target builders (Item 3 & Item 4)
# ---------------------------------------------------------------------------
def _strip_boilerplate_only(thinking: str) -> str:
    """Lossless derivation compression: strip ONLY preamble & formatting-deliberation tail.

    Never truncates or splices out intermediate derivation steps!
    """
    th = thinking.strip()
    m = iq._TAIL_STOP_RE.search(th)
    if m and m.start() > 40:
        th = th[: m.start()].strip()
    th = iq._PREAMBLE_RE.sub("", th).strip()
    return th


def _compact_certificate_thought(task: Task) -> str | None:
    """For hard Storyworld / recurrent_stopping train tasks where base truncated, build exact
    compact subgoal/orbit verification trace from the task's own exact certificate (train only)."""
    cert = task.certificate
    if task.family == "storyworld":
        if cert.get("reachable"):
            return (
                f"Start {cert['start']}, horizon {cert['horizon']}. "
                f"Verified subgoal trajectory: {cert['compact_summary']}. "
                f"Target reached (scene>=5, trust>=1, evidence>=3, heat<=2)."
            )
        return (
            f"Start {cert['start']}, horizon {cert['horizon']}. "
            f"{cert['compact_summary']} Therefore unreachable."
        )
    if task.family == "recurrent_stopping":
        orbit = cert.get("orbit") or []
        seq_str = " -> ".join(str(x) for x in orbit)
        return (
            f"Iterate x -> ({cert['a']}*x + {cert['b']}) mod {cert['m']} from x0={cert['x0']}: "
            f"{seq_str}. First repeat at step {cert['halt_step']} (revisits step {cert['cycle_entry_step']})."
        )
    return None


def _build_sft_examples(
    tok,
    tasks_by_id: dict[str, Task],
    rollouts: list[dict[str, Any]],
    mode: str,
    effort: str = "low",
) -> list[dict[str, Any]]:
    from tinker import types

    examples = []
    for r in rollouts:
        t = tasks_by_id[r["task_id"]]
        if t.partition != "train":
            continue
        if r["correct"]:
            th_raw = r.get("thinking_text") or ""
            ft_raw = r.get("final_text") or f"ANSWER: {t.answer}"
            parsed, ok = curr.final_answer(ft_raw)
            ans_str = parsed if ok and parsed else t.answer
            if mode == "concise_sft":
                th, ans_line = iq._make_compact_target(th_raw, ft_raw, t.answer, max_think_chars=900)
                source_kind = "verified_model_rollout_trimmed"
            elif mode == "precision_preserve_sft":
                # Lossless derivation: strip only boilerplate + formatting monologue; keep full reasoning!
                th = _strip_boilerplate_only(th_raw)
                # For extremely long verified storyworld traces (>2400 chars), substitute the exact
                # simulator-verified subgoal trajectory so it fits cleanly inside 640-1024 tokens.
                if t.family == "storyworld" and len(th) > 2400:
                    th = _compact_certificate_thought(t) or th
                    source_kind = "verified_rollout_plus_subgoal_cert"
                else:
                    source_kind = "verified_model_rollout_lossless"
                ans_line = f"ANSWER: {ans_str}"
            else:
                raise ValueError(mode)
        else:
            # Only in precision_preserve_sft (and concise_sft for fair expanded-curriculum comparison):
            # for hard storyworld / recurrent_stopping train tasks where base truncated, supply the
            # exact simulator/orbit subgoal certificate so both expanded curricula are trainable.
            if t.family not in ("storyworld", "recurrent_stopping"):
                continue
            cert_th = _compact_certificate_thought(t)
            if not cert_th:
                continue
            th = cert_th
            ans_line = f"ANSWER: {t.answer}"
            source_kind = "exact_subgoal_certificate"

        pids = iq.encode_prompt_ids(tok, t.prompt, effort=effort)
        cids = iq.build_assistant_target_ids(tok, th, ans_line)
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
        examples.append({
            "task_id": t.task_id,
            "family": t.family,
            "source_kind": source_kind,
            "orig_comp_tokens": int(r["completion_tokens"]),
            "target_comp_tokens": len(cids),
            "total_tokens": len(full) - 1,
            "datum": datum,
        })
    return examples


def _run_sft_train(
    svc,
    examples: list[dict[str, Any]],
    tag: str,
    rank: int = 8,
    lr: float = 1.5e-4,
    epochs: int = 3,
    batch_size: int = 8,
    seed: int = 1301,
) -> tuple[Any, dict[str, Any]]:
    from tinker import types

    tc = svc.create_lora_training_client(base_model=tb.guard_model(MODEL), rank=rank, seed=seed)
    rng = random.Random(seed)
    step = 0
    total_tokens = 0
    loss_trace = []
    t_start = time.monotonic()
    for epoch in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            bidx = order[i : i + batch_size]
            batch = [examples[j]["datum"] for j in bidx]
            t0 = time.monotonic()
            fb = tc.forward_backward(batch, "cross_entropy").result()
            tc.optim_step(types.AdamParams(learning_rate=lr)).result()
            dt = time.monotonic() - t0
            step += 1
            btoks = sum(examples[j]["total_tokens"] for j in bidx)
            total_tokens += btoks
            loss_trace.append({
                "step": step,
                "epoch": epoch,
                "batch_size": len(batch),
                "batch_tokens": btoks,
                "metrics": dict(getattr(fb, "metrics", {}) or {}),
                "seconds": round(dt, 3),
            })
    state_res = tc.save_state(tag).result()
    samp_res = tc.save_weights_for_sampler(tag + "-sampler").result()
    wall_s = round(time.monotonic() - t_start, 3)
    receipt = {
        "schema": "lcd13.lora_train.v1",
        "tag": tag,
        "model": MODEL,
        "paid_spend_usd": 0.0,
        "rank": rank,
        "learning_rate": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "n_examples": len(examples),
        "examples_by_family": dict(Counter(e["family"] for e in examples)),
        "examples_by_source": dict(Counter(e["source_kind"] for e in examples)),
        "mean_orig_comp_tokens": round(sum(e["orig_comp_tokens"] for e in examples) / len(examples), 2),
        "mean_target_comp_tokens": round(sum(e["target_comp_tokens"] for e in examples) / len(examples), 2),
        "optim_steps": step,
        "total_train_tokens": total_tokens,
        "wall_seconds": wall_s,
        "state_path": state_res.path,
        "sampler_path": samp_res.path,
        "loss_trace": loss_trace,
    }
    return tc, receipt


def phase_train_arms(out: Path, rank: int = 8, epochs: int = 2, rl_tasks_n: int = 48, rl_k: int = 4) -> dict[str, Any]:
    """Train all three LCD-13 rank-8 LoRA arms:
      1. lcd13_concise_sft (trimmed SFT)
      2. lcd13_prec_sft (correctness-preserving lossless-derivation SFT)
      3. lcd13_verifier_rl (verifier-rewarded importance_sampling RL initialized from prec_sft,
         with explicit -2.0 penalty on wrong completed answers!)
    """
    iq.load_api_key()
    import tinker
    from tinker import types

    tok = iq.load_local_tokenizer()
    svc = tinker.ServiceClient()
    tasks_list = iq.load_tasks(out / "tasks_train.jsonl")
    tasks_by_id = {t.task_id: t for t in tasks_list}
    rollouts = list(iq.iter_jsonl(out / "train_rollouts.jsonl"))
    receipts: dict[str, Any] = {}

    # 1. Concise SFT
    r1_path = out / "lora_concise_sft_receipt.json"
    if r1_path.exists():
        receipts["lcd13_concise_sft"] = json.loads(r1_path.read_text(encoding="utf-8"))
    else:
        ex1 = _build_sft_examples(tok, tasks_by_id, rollouts, mode="concise_sft")
        _, rec1 = _run_sft_train(svc, ex1, tag="lcd13-concise-sft-r8", rank=rank, lr=1.8e-4, epochs=epochs, batch_size=12, seed=1301)
        r1_path.write_text(json.dumps(rec1, indent=2) + "\n", encoding="utf-8")
        receipts["lcd13_concise_sft"] = rec1

    # 2. Correctness-preserving compression SFT
    r2_path = out / "lora_prec_sft_receipt.json"
    tc_prec = None
    if r2_path.exists():
        receipts["lcd13_prec_sft"] = json.loads(r2_path.read_text(encoding="utf-8"))
    else:
        ex2 = _build_sft_examples(tok, tasks_by_id, rollouts, mode="precision_preserve_sft")
        tc_prec, rec2 = _run_sft_train(svc, ex2, tag="lcd13-prec-sft-r8", rank=rank, lr=1.5e-4, epochs=epochs, batch_size=12, seed=1302)
        r2_path.write_text(json.dumps(rec2, indent=2) + "\n", encoding="utf-8")
        receipts["lcd13_prec_sft"] = rec2

    # 3. Verifier-rewarded RL (importance_sampling, explicit -2.0 penalty on wrong completed answers)
    r3_path = out / "lora_verifier_rl_receipt.json"
    if r3_path.exists():
        receipts["lcd13_verifier_rl"] = json.loads(r3_path.read_text(encoding="utf-8"))
    else:
        prec_rec = receipts["lcd13_prec_sft"]
        if tc_prec is None:
            tc_prec = svc.create_training_client_from_state_with_optimizer(prec_rec["state_path"]).result()
        sc_rl = svc.create_sampling_client(model_path=prec_rec["sampler_path"])

        # Select balanced subset of train tasks across all 6 families for on-policy RL rollouts
        by_fam: dict[str, list[Task]] = defaultdict(list)
        for t in tasks_list:
            by_fam[t.family].append(t)
        per_fam = max(1, rl_tasks_n // len(FAMILIES))
        rl_tasks = []
        for fam in FAMILIES:
            rl_tasks.extend(by_fam[fam][:per_fam])

        rl_recs_path = out / "train_rl_rollouts.jsonl"
        rl_recs_path.write_text("", encoding="utf-8")
        rl_datums = []
        rl_inf_prompt_tok = 0
        rl_inf_comp_tok = 0
        rl_stats = Counter()
        t_rl_start = time.monotonic()

        # Sample K=4 genuinely distinct rollouts per train task (distinct seeds; passing one seed
        # with num_samples=K in Tinker repeats the same trajectory!).
        for start in range(0, len(rl_tasks), 2):
            chunk = rl_tasks[start : start + 2]
            jobs = [
                (sc_rl, t.prompt, "low", 1024, 0.85, 70000 + (start + idx) * 10 + k_idx, 1)
                for idx, t in enumerate(chunk)
                for k_idx in range(rl_k)
            ]
            flat_batches = sample_native_clients_batch(tok, jobs)
            batches = [
                [flat_batches[idx * rl_k + k_idx][0] for k_idx in range(rl_k)]
                for idx in range(len(chunk))
            ]
            for t, seqs in zip(chunk, batches):
                scored = []
                for k_idx, seq in enumerate(seqs):
                    v = verify(t, seq["text"])
                    rl_inf_prompt_tok += seq["prompt_tokens"]
                    rl_inf_comp_tok += seq["completion_tokens"]
                    if v["correct"]:
                        reward = 1.0 - 0.35 * min(1.0, seq["completion_tokens"] / 1024.0)
                        outcome = "exact"
                    elif v["completed"]:
                        reward = -2.0  # EXPLICIT heavy penalty for wrong completed answer!
                        outcome = "wrong_completed"
                    else:
                        reward = -0.25  # Mild truncation penalty
                        outcome = "truncated"
                    rl_stats[outcome] += 1
                    scored.append((seq, v, reward, outcome, k_idx))
                mean_r = sum(x[2] for x in scored) / len(scored)
                for seq, v, reward, outcome, k_idx in scored:
                    adv = reward - mean_r
                    iq.append_jsonl(rl_recs_path, {
                        "task_id": t.task_id,
                        "root_id": t.source_world,
                        "family": t.family,
                        "partition": t.partition,
                        "expected": t.answer,
                        "sample_idx": k_idx,
                        "outcome": outcome,
                        "reward": round(reward, 5),
                        "advantage": round(adv, 5),
                        **v,
                        "finish_reason": seq["finish_reason"],
                        "prompt_tokens": seq["prompt_tokens"],
                        "completion_tokens": seq["completion_tokens"],
                        "seconds": seq["seconds"],
                        "final_text": seq["text"][-1000:],
                    })
                    if abs(adv) < 1e-4 or not seq["tokens"] or len(seq["logprobs"]) != len(seq["tokens"]):
                        continue
                    full = seq["prompt_ids"] + seq["tokens"]
                    target = full[1:]
                    n_p = len(seq["prompt_ids"])
                    lp_pad = [0.0] * (n_p - 1) + seq["logprobs"]
                    adv_pad = [0.0] * (n_p - 1) + [float(adv)] * len(seq["tokens"])
                    rl_datums.append({
                        "task_id": t.task_id,
                        "family": t.family,
                        "outcome": outcome,
                        "total_tokens": len(full) - 1,
                        "datum": types.Datum(
                            model_input=types.ModelInput.from_ints(full[:-1]),
                            loss_fn_inputs={
                                "target_tokens": types.TensorData(data=target, dtype="int64", shape=[len(target)]),
                                "logprobs": types.TensorData(data=lp_pad, dtype="float32", shape=[len(lp_pad)]),
                                "advantages": types.TensorData(data=adv_pad, dtype="float32", shape=[len(adv_pad)]),
                            },
                        ),
                    })

        # Run 1 conservative RL pass over informative groups with Tinker importance_sampling
        rng = random.Random(1303)
        order = list(range(len(rl_datums)))
        rng.shuffle(order)
        rl_step = 0
        rl_train_tokens = 0
        rl_trace = []
        rl_lr = 3.0e-5
        rl_bs = 12
        for i in range(0, len(order), rl_bs):
            bidx = order[i : i + rl_bs]
            batch = [rl_datums[j]["datum"] for j in bidx]
            if not batch:
                continue
            t0 = time.monotonic()
            fb = tc_prec.forward_backward(batch, "importance_sampling").result()
            tc_prec.optim_step(types.AdamParams(learning_rate=rl_lr)).result()
            dt = time.monotonic() - t0
            rl_step += 1
            btoks = sum(rl_datums[j]["total_tokens"] for j in bidx)
            rl_train_tokens += btoks
            rl_trace.append({
                "step": rl_step,
                "batch_size": len(batch),
                "batch_tokens": btoks,
                "metrics": dict(getattr(fb, "metrics", {}) or {}),
                "seconds": round(dt, 3),
            })

        tag = "lcd13-verifier-rl-r8"
        st_rl = tc_prec.save_state(tag).result()
        sp_rl = tc_prec.save_weights_for_sampler(tag + "-sampler").result()
        rec3 = {
            "schema": "lcd13.verifier_rl.v1",
            "tag": tag,
            "model": MODEL,
            "init_from_state": prec_rec["state_path"],
            "loss_fn": "importance_sampling",
            "reward_spec": {
                "exact": "1.0 - 0.35 * min(1.0, completion_tokens / 1024)",
                "truncated": -0.25,
                "wrong_completed": -2.0,
            },
            "paid_spend_usd": 0.0,
            "rank": rank,
            "learning_rate": rl_lr,
            "n_rl_tasks": len(rl_tasks),
            "k_per_task": rl_k,
            "rollout_outcomes": dict(rl_stats),
            "n_informative_datums": len(rl_datums),
            "optim_steps": rl_step,
            "rl_rollout_prompt_tokens": rl_inf_prompt_tok,
            "rl_rollout_completion_tokens": rl_inf_comp_tok,
            "rl_train_tokens": rl_train_tokens,
            "wall_seconds": round(time.monotonic() - t_rl_start, 3),
            "state_path": st_rl.path,
            "sampler_path": sp_rl.path,
            "loss_trace": rl_trace,
        }
        r3_path.write_text(json.dumps(rec3, indent=2) + "\n", encoding="utf-8")
        receipts["lcd13_verifier_rl"] = rec3

    return receipts


# ---------------------------------------------------------------------------
# Phase: dev-eval (all 5 arms at 1024 + ACTUAL 384/640 caps + prospective Item 2 + LDT router)
# ---------------------------------------------------------------------------
def _eval_arm_on_tasks(
    tok,
    client,
    model_id: str,
    arm_name: str,
    tasks: list[Task],
    recs_path: Path,
    max_tokens: int,
    workers: int = 6,
) -> int:
    done = {(r["task_id"], r["arm"], r["max_tokens"]) for r in iq.iter_jsonl(recs_path)}
    todo = [t for t in tasks if (t.task_id, arm_name, max_tokens) not in done]
    sent = 0
    for start in range(0, len(todo), workers):
        chunk = todo[start : start + workers]
        jobs = [(client, t.prompt, "low", max_tokens, 0.0, 0, 1) for t in chunk]
        batches = sample_native_clients_batch(tok, jobs)
        for t, seqs in zip(chunk, batches):
            res = seqs[0]
            v = verify(t, res["text"])
            iq.append_jsonl(recs_path, {
                "arm": arm_name,
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "partition": t.partition,
                "expected": t.answer,
                "max_tokens": max_tokens,
                **v,
                "wrong_completed": bool(v["completed"] and not v["correct"]),
                "route": "native",
                "effort": "low",
                "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["total_tokens"],
                "reasoning_chars": res["reasoning_chars"],
                "response_model": model_id,
                "seconds": res["seconds"],
                "final_text": res["text"][-1000:],
            })
            sent += 1
    return sent


def _arm_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0}
    ok = sum(int(r["correct"]) for r in rows)
    comp = sum(int(r["completed"]) for r in rows)
    wrong_comp = sum(int(r["completed"] and not r["correct"]) for r in rows)
    trunc = sum(int(r.get("finish_reason") == "length") for r in rows)
    pt = sum(int(r["prompt_tokens"]) for r in rows)
    ct = sum(int(r["completion_tokens"]) for r in rows)
    sec = round(sum(float(r["seconds"]) for r in rows), 3)
    ok_640 = sum(int(r["correct"] and int(r["completion_tokens"]) <= 640) for r in rows)
    ok_384 = sum(int(r["correct"] and int(r["completion_tokens"]) <= 384) for r in rows)
    return {
        "n": n,
        "correct": ok,
        "accuracy": round(ok / n, 6),
        "completed": comp,
        "wrong_completed": wrong_comp,
        "wrong_completed_rate": round(wrong_comp / n, 6),
        "truncated": trunc,
        "exact_le_640": ok_640,
        "acc_le_640": round(ok_640 / n, 6),
        "exact_le_384": ok_384,
        "acc_le_384": round(ok_384 / n, 6),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "mean_completion_tokens": round(ct / n, 2),
        "exact_per_1k_completion_tokens": round(1000.0 * ok / ct, 4) if ct else 0.0,
        "wall_sum_seconds": sec,
    }


def _evaluate_routed_policy(
    by_task: dict[str, dict[str, dict[str, Any]]],
    base_arm: str,
    comp_arm: str,
    route_fn,
) -> dict[str, Any]:
    """Simulate/replay a routing policy on paired real model calls, charging EVERY request including retries."""
    n = len(by_task)
    ok = comp = wrong_comp = ok_640 = ok_384 = 0
    total_reqs = total_pt = total_ct = 0
    total_sec = 0.0
    action_counts = Counter()
    fallbacks = 0
    rows = []
    for tid in sorted(by_task):
        pair = by_task[tid]
        b = pair[base_arm]
        c = pair[comp_arm]
        action = route_fn(b, c)
        action_counts[action] += 1
        if action == "abstain":
            r_ok, r_comp, r_wc = False, False, False
            r_reqs, r_pt, r_ct, r_sec = 0, 0, 0, 0.0
        elif action == "base":
            r_ok, r_comp = bool(b["correct"]), bool(b["completed"])
            r_wc = bool(r_comp and not r_ok)
            r_reqs, r_pt, r_ct, r_sec = 1, int(b["prompt_tokens"]), int(b["completion_tokens"]), float(b["seconds"])
        elif action == "compressed":
            r_ok, r_comp = bool(c["correct"]), bool(c["completed"])
            r_wc = bool(r_comp and not r_ok)
            r_reqs, r_pt, r_ct, r_sec = 1, int(c["prompt_tokens"]), int(c["completion_tokens"]), float(c["seconds"])
        elif action == "continue_fallback":
            # Run compressed first; check exact verifier; if failed, fall back to base and charge BOTH calls!
            if c["correct"]:
                r_ok, r_comp, r_wc = True, True, False
                r_reqs, r_pt, r_ct, r_sec = 1, int(c["prompt_tokens"]), int(c["completion_tokens"]), float(c["seconds"])
            else:
                fallbacks += 1
                r_ok, r_comp = bool(b["correct"]), bool(b["completed"])
                r_wc = bool(r_comp and not r_ok)
                r_reqs = 2
                r_pt = int(c["prompt_tokens"]) + int(b["prompt_tokens"])
                r_ct = int(c["completion_tokens"]) + int(b["completion_tokens"])
                r_sec = float(c["seconds"]) + float(b["seconds"])
        else:
            raise ValueError(action)
        ok += int(r_ok)
        comp += int(r_comp)
        wrong_comp += int(r_wc)
        ok_640 += int(r_ok and r_ct <= 640)
        ok_384 += int(r_ok and r_ct <= 384)
        total_reqs += r_reqs
        total_pt += r_pt
        total_ct += r_ct
        total_sec += r_sec
        rows.append({
            "task_id": tid,
            "root_id": b["root_id"],
            "family": b["family"],
            "action": action,
            "correct": r_ok,
            "completed": r_comp,
            "wrong_completed": r_wc,
            "requests": r_reqs,
            "prompt_tokens": r_pt,
            "completion_tokens": r_ct,
            "seconds": round(r_sec, 4),
        })
    return {
        "n": n,
        "correct": ok,
        "accuracy": round(ok / n, 6),
        "completed": comp,
        "wrong_completed": wrong_comp,
        "wrong_completed_rate": round(wrong_comp / n, 6),
        "exact_le_640": ok_640,
        "acc_le_640": round(ok_640 / n, 6),
        "exact_le_384": ok_384,
        "acc_le_384": round(ok_384 / n, 6),
        "total_requests": total_reqs,
        "fallbacks_triggered": fallbacks,
        "prompt_tokens": total_pt,
        "completion_tokens": total_ct,
        "mean_completion_tokens": round(total_ct / n, 2),
        "exact_per_1k_completion_tokens": round(1000.0 * ok / total_ct, 4) if total_ct else 0.0,
        "wall_sum_seconds": round(total_sec, 3),
        "actions": dict(action_counts),
        "rows": rows,
    }


def fit_ldt_router(
    by_task: dict[str, dict[str, dict[str, Any]]],
    base_arm: str,
    comp_arm: str,
    beta_wrong: float = 2.0,
    gamma_tok_per_1k: float = 0.20,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Fit a small interpretable LDT per-family expected-utility router.

    Utility(action) = exact - beta_wrong * wrong_completed - gamma_tok_per_1k * (completion_tokens / 1000).
    Actions: base, compressed, continue_fallback (when verifier available), abstain (utility = 0).
    Uses leave-one-out per-family cross-validation on dev to avoid in-sample optimism, and also outputs
    the frozen per-family decision table for prospective confirm300 execution.
    """
    actions = ("base", "compressed", "continue_fallback", "abstain") if allow_fallback else ("base", "compressed", "abstain")

    def cell_utility(b, c, act: str) -> float:
        if act == "abstain":
            return 0.0
        if act == "base":
            ok, wc, ct = int(b["correct"]), int(b["completed"] and not b["correct"]), int(b["completion_tokens"])
            return ok - beta_wrong * wc - gamma_tok_per_1k * (ct / 1000.0)
        if act == "compressed":
            ok, wc, ct = int(c["correct"]), int(c["completed"] and not c["correct"]), int(c["completion_tokens"])
            return ok - beta_wrong * wc - gamma_tok_per_1k * (ct / 1000.0)
        if act == "continue_fallback":
            if c["correct"]:
                return 1.0 - gamma_tok_per_1k * (int(c["completion_tokens"]) / 1000.0)
            ok = int(b["correct"])
            wc = int(b["completed"] and not b["correct"])
            ct = int(c["completion_tokens"]) + int(b["completion_tokens"])
            return ok - beta_wrong * wc - gamma_tok_per_1k * (ct / 1000.0)
        raise ValueError(act)

    by_fam: dict[str, list[str]] = defaultdict(list)
    for tid, pair in by_task.items():
        by_fam[pair[base_arm]["family"]].append(tid)

    # Frozen per-family decision table (fit on all dev tasks)
    family_policy: dict[str, str] = {}
    family_utilities: dict[str, dict[str, float]] = {}
    for fam in FAMILIES:
        tids = by_fam.get(fam, [])
        utils = {}
        for act in actions:
            utils[act] = round(sum(cell_utility(by_task[tid][base_arm], by_task[tid][comp_arm], act) for tid in tids) / max(1, len(tids)), 5)
        best_act = max(actions, key=lambda a: (utils[a], a == "compressed", a == "continue_fallback", a == "base"))
        family_policy[fam] = best_act
        family_utilities[fam] = utils

    # Leave-one-out cross-validated policy on dev (honest out-of-sample dev estimate)
    loo_choices: dict[str, str] = {}
    for fam, tids in by_fam.items():
        for held in tids:
            others = [t for t in tids if t != held]
            utils = {
                act: sum(cell_utility(by_task[t][base_arm], by_task[t][comp_arm], act) for t in others) / max(1, len(others))
                for act in actions
            }
            loo_choices[held] = max(actions, key=lambda a: (utils[a], a == "compressed", a == "continue_fallback", a == "base"))

    loo_eval = _evaluate_routed_policy(by_task, base_arm, comp_arm, lambda b, c: loo_choices[b["task_id"]])
    return {
        "base_arm": base_arm,
        "comp_arm": comp_arm,
        "beta_wrong": beta_wrong,
        "gamma_tok_per_1k": gamma_tok_per_1k,
        "allow_fallback": allow_fallback,
        "frozen_family_policy": family_policy,
        "family_expected_utilities": family_utilities,
        "dev_loo_eval": {k: v for k, v in loo_eval.items() if k != "rows"},
    }


def phase_dev_eval(out: Path, workers: int = 6) -> dict[str, Any]:
    """Run all 5 model arms on 48 fresh dev roots at 1024, plus ACTUAL 384 & 640 caps (Item 6),
    prospective Item 2 family-aware routing, and Item 5 LDT routing controller."""
    iq.load_api_key()
    import tinker

    tok = iq.load_local_tokenizer()
    svc = tinker.ServiceClient()
    tasks = iq.load_tasks(out / "tasks_dev.jsonl")
    recs_1024 = out / "dev_1024_records.jsonl"

    r_concise = json.loads((out / "lora_concise_sft_receipt.json").read_text(encoding="utf-8"))
    r_prec = json.loads((out / "lora_prec_sft_receipt.json").read_text(encoding="utf-8"))
    r_rl = json.loads((out / "lora_verifier_rl_receipt.json").read_text(encoding="utf-8"))

    arm_specs = [
        ("native_base_low", MODEL, svc.create_sampling_client(base_model=tb.guard_model(MODEL))),
        ("lcd12_lora_low", LCD12_SAMPLER, svc.create_sampling_client(model_path=LCD12_SAMPLER)),
        ("lcd13_concise_sft", r_concise["sampler_path"], svc.create_sampling_client(model_path=r_concise["sampler_path"])),
        ("lcd13_prec_sft", r_prec["sampler_path"], svc.create_sampling_client(model_path=r_prec["sampler_path"])),
        ("lcd13_verifier_rl", r_rl["sampler_path"], svc.create_sampling_client(model_path=r_rl["sampler_path"])),
    ]
    clients_by_arm = {name: (mid, cli) for name, mid, cli in arm_specs}

    sent_1024 = 0
    for arm_name, mid, cli in arm_specs:
        sent_1024 += _eval_arm_on_tasks(tok, cli, mid, arm_name, tasks, recs_1024, max_tokens=1024, workers=workers)

    # Summarize all 5 arms at 1024
    rows_1024 = list(iq.iter_jsonl(recs_1024))
    by_arm_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_arm_fam: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows_1024:
        if r["max_tokens"] != 1024:
            continue
        by_arm_rows[r["arm"]].append(r)
        by_task[r["task_id"]][r["arm"]] = r
        by_arm_fam[r["arm"]][r["family"]].append(r)

    arm_summaries = {a: _arm_stats(rs) for a, rs in by_arm_rows.items()}
    arm_fam_summaries = {a: {f: _arm_stats(frs) for f, frs in fdict.items()} for a, fdict in by_arm_fam.items()}

    # Choose best LCD-13 trained arm on dev using precision-preserving utility:
    # prioritize low wrong_completed_rate, high accuracy, high exact/1k tokens
    lcd13_arms = ["lcd13_concise_sft", "lcd13_prec_sft", "lcd13_verifier_rl"]
    def _rank_key(a: str):
        s = arm_summaries[a]
        # Precision-weighted utility: exact - 2*wrong_completed + 0.15 * exact_per_1k
        u = s["accuracy"] - 2.0 * s["wrong_completed_rate"] + 0.15 * s["exact_per_1k_completion_tokens"]
        return (u, -s["wrong_completed"], s["exact_le_640"], s["exact_per_1k_completion_tokens"])
    best_lcd13_arm = max(lcd13_arms, key=_rank_key)

    # Item 6: ACTUAL 384 and 640-token capped inference on dev for native_base_low and best_lcd13_arm!
    recs_caps = out / "dev_actual_caps_records.jsonl"
    sent_caps = 0
    for cap in (384, 640):
        for arm_name in ("native_base_low", best_lcd13_arm):
            mid, cli = clients_by_arm[arm_name]
            sent_caps += _eval_arm_on_tasks(tok, cli, mid, arm_name, tasks, recs_caps, max_tokens=cap, workers=workers)

    # Compare actual capped inference vs retrospective length slicing from 1024-token run
    cap_comparison = {}
    cap_rows = list(iq.iter_jsonl(recs_caps))
    for cap in (384, 640):
        cap_comparison[str(cap)] = {}
        for arm_name in ("native_base_low", best_lcd13_arm):
            actual = [r for r in cap_rows if r["arm"] == arm_name and r["max_tokens"] == cap]
            act_by_tid = {r["task_id"]: r for r in actual}
            retro_ok = 0
            actual_ok = 0
            matches = 0
            mismatches = []
            for tid, pair in by_task.items():
                r1024 = pair[arm_name]
                ract = act_by_tid[tid]
                is_retro = bool(r1024["correct"] and int(r1024["completion_tokens"]) <= cap)
                is_act = bool(ract["correct"])
                retro_ok += int(is_retro)
                actual_ok += int(is_act)
                if is_retro == is_act:
                    matches += 1
                else:
                    mismatches.append({
                        "task_id": tid,
                        "retro_ok": is_retro,
                        "actual_ok": is_act,
                        "tok_1024": r1024["completion_tokens"],
                        "tok_actual": ract["completion_tokens"],
                    })
            cap_comparison[str(cap)][arm_name] = {
                "n": len(actual),
                "actual_capped_correct": actual_ok,
                "retrospective_le_cap_correct": retro_ok,
                "exact_agreement": matches,
                "mismatches": mismatches,
                "actual_stats": _arm_stats(actual),
            }

    # Item 2: Prospective qualification of family-aware routing (base on storyworld & recurrent_stopping;
    # LCD-12 LoRA elsewhere, both direct and with verifier-triggered base fallback)
    item2_no_fb = _evaluate_routed_policy(
        by_task, "native_base_low", "lcd12_lora_low",
        lambda b, c: "base" if b["family"] in ("storyworld", "recurrent_stopping") else "compressed",
    )
    item2_with_fb = _evaluate_routed_policy(
        by_task, "native_base_low", "lcd12_lora_low",
        lambda b, c: "base" if b["family"] in ("storyworld", "recurrent_stopping") else "continue_fallback",
    )

    # Item 5: Fit small LDT routing controllers (both verifier-triggered fallback enabled AND verifier-blind)
    ldt_with_fb = fit_ldt_router(by_task, "native_base_low", best_lcd13_arm, beta_wrong=2.0, gamma_tok_per_1k=0.20, allow_fallback=True)
    ldt_blind = fit_ldt_router(by_task, "native_base_low", best_lcd13_arm, beta_wrong=2.0, gamma_tok_per_1k=0.20, allow_fallback=False)

    # Also test family-aware + fallback with best_lcd13_arm
    lcd13_with_fb = _evaluate_routed_policy(
        by_task, "native_base_low", best_lcd13_arm,
        lambda b, c: ldt_with_fb["frozen_family_policy"][b["family"]],
    )

    summary = {
        "schema": "lcd13.dev_eval.v1",
        "sent_1024": sent_1024,
        "sent_caps": sent_caps,
        "best_lcd13_arm": best_lcd13_arm,
        "best_lcd13_sampler_path": clients_by_arm[best_lcd13_arm][0],
        "arms_1024": arm_summaries,
        "arms_1024_by_family": arm_fam_summaries,
        "actual_vs_retrospective_caps": cap_comparison,
        "item2_prospective_lcd12_family_route_no_fallback": {k: v for k, v in item2_no_fb.items() if k != "rows"},
        "item2_prospective_lcd12_family_route_with_fallback": {k: v for k, v in item2_with_fb.items() if k != "rows"},
        "ldt_router_with_fallback": ldt_with_fb,
        "ldt_router_verifier_blind": ldt_blind,
        "lcd13_ldt_routed_dev_in_sample": {k: v for k, v in lcd13_with_fb.items() if k != "rows"},
        "records_1024_sha256": iq.sha256_file(recs_1024),
        "records_caps_sha256": iq.sha256_file(recs_caps),
    }
    (out / "dev_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Phase: confirm300 (300 fresh independent roots, preflight, FSI-01 + independent NI)
# ---------------------------------------------------------------------------
def _noninferiority_report(
    cand: list[int],
    base: list[int],
    margin: float = 0.03,
    alpha: float = 0.05,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Independent full-cap noninferiority test for H0: (p_cand - p_base) <= -margin vs H1: > -margin."""
    n = len(cand)
    diffs = [c - b for c, b in zip(cand, base)]
    mean_d = sum(diffs) / n
    wins = sum(1 for d in diffs if d == 1)
    losses = sum(1 for d in diffs if d == -1)
    # Normal-approx paired Wald SE + exact one-sided Hoeffding bound + cluster bootstrap 95% lower bound
    var = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)
    se = math.sqrt(var / n)
    z_crit = 1.6448536269514722  # one-sided alpha=0.05
    wald_lower = mean_d - z_crit * se
    hoeffding_hw = math.sqrt(2.0 * math.log(1.0 / alpha) / n)
    hoeffding_lower = mean_d - hoeffding_hw
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(10_000))
    boot_lower_95 = boots[500]   # one-sided 95% lower bound
    boot_ci_95 = [boots[250], boots[9750]]
    return {
        "n_clusters": n,
        "noninferiority_margin": margin,
        "alpha_one_sided": alpha,
        "candidate_correct": sum(cand),
        "baseline_correct": sum(base),
        "candidate_accuracy": round(sum(cand) / n, 6),
        "baseline_accuracy": round(sum(base) / n, 6),
        "paired_diff": round(mean_d, 6),
        "wins": wins,
        "losses": losses,
        "bootstrap_one_sided_95_lower": round(boot_lower_95, 6),
        "bootstrap_two_sided_95_ci": [round(boot_ci_95[0], 6), round(boot_ci_95[1], 6)],
        "wald_one_sided_95_lower": round(wald_lower, 6),
        "hoeffding_one_sided_95_lower": round(hoeffding_lower, 6),
        "noninferior_bootstrap_95": bool(boot_lower_95 > -margin),
        "noninferior_wald_95": bool(wald_lower > -margin),
        "noninferior_hoeffding_95": bool(hoeffding_lower > -margin),
    }


def phase_confirm300(
    out: Path,
    candidate_mode: str = "ldt_routed",
    sampler_path: str | None = None,
    cand_arm_label: str | None = None,
    family_policy: dict[str, str] | None = None,
    n_per_family: int = 50,
    workers: int = 8,
    ni_margin: float = 0.03,
) -> dict[str, Any]:
    """Freeze policy pre-data, materialize 300 fresh independent confirmation roots, run paired eval,
    score EvalMath FSI-01 efficiency endpoint + independent full-cap noninferiority margin."""
    dev_sum = json.loads((out / "dev_eval_summary.json").read_text(encoding="utf-8"))
    best_arm = cand_arm_label or dev_sum["best_lcd13_arm"]
    sp = sampler_path or dev_sum["best_lcd13_sampler_path"]
    if family_policy is None:
        if candidate_mode == "ldt_routed":
            family_policy = dev_sum["ldt_router_with_fallback"]["frozen_family_policy"]
        elif candidate_mode == "ldt_blind":
            family_policy = dev_sum["ldt_router_verifier_blind"]["frozen_family_policy"]
        elif candidate_mode == "always_lora":
            family_policy = {f: "compressed" for f in FAMILIES}
        else:
            raise ValueError(candidate_mode)

    # 1. Materialize 300 fresh independent confirmation roots (verifying zero overlap with LCD-12 & LCD-13 train/dev)
    confirm_tasks_path = out / "tasks_confirm300.jsonl"
    if not confirm_tasks_path.exists():
        lcd12_ids = _load_lcd12_ids()
        confirm_tasks = build_lcd13_split("confirm300", n_per_family, exclude_ids=lcd12_ids)
        train_t = iq.load_tasks(out / "tasks_train.jsonl")
        dev_t = iq.load_tasks(out / "tasks_dev.jsonl")
        leak = curr.leakage_report({"train": train_t, "dev": dev_t, "confirm300": confirm_tasks})
        if not leak["ok"]:
            raise RuntimeError(f"Leakage in confirm300: {leak['collisions']}")
        suite_m = json.loads((out / "suite_manifest.json").read_text(encoding="utf-8"))
        actual_hash = iq.sha256_bytes(json.dumps(sorted(t.task_id for t in confirm_tasks)).encode())
        if actual_hash != suite_m["confirm300_reserved_ids_sha256"]:
            raise RuntimeError("confirm300 ID hash mismatch against pre-committed suite_manifest!")
        iq.save_tasks(confirm_tasks, confirm_tasks_path)
    else:
        confirm_tasks = iq.load_tasks(confirm_tasks_path)

    # 2. Pre-data FSI-01 preflight & frozen registrations (BEFORE any confirm300 inference!)
    n_total = len(confirm_tasks)
    family_alpha = 0.05 / 2.0
    hoeffding_hw_eff = math.sqrt(2.0 * math.log(1.0 / family_alpha) / n_total)
    preflight = {
        "schema": "lcd13.confirm300_preflight.v1",
        "n_independent_roots": n_total,
        "roots_per_family": n_per_family,
        "frozen_candidate_mode": candidate_mode,
        "frozen_lora_arm": best_arm,
        "frozen_sampler_path": sp,
        "frozen_family_policy": family_policy,
        "efficiency_endpoint": "exact verified completion within <=640 completion tokens (charging all calls incl. fallbacks)",
        "efficiency_minimum_effect": 0.05,
        "efficiency_planned_comparisons": 2,
        "hoeffding_one_sided_halfwidth_at_family_alpha": round(hoeffding_hw_eff, 6),
        "min_point_effect_for_fsi_confirmed": round(0.05 + hoeffding_hw_eff, 6),
        "independent_fullcap_noninferiority_margin": ni_margin,
        "wrong_completed_rate_cap": 0.01,
        "tasks_confirm300_sha256": iq.sha256_file(confirm_tasks_path),
    }
    preflight_path = out / "confirm300_preflight_frozen.json"
    if not preflight_path.exists():
        preflight_path.write_text(json.dumps(preflight, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    reg_budget_path = out / "fsi_confirm300_budget640_registration.json"
    reg_exact_path = out / "fsi_confirm300_exact1024_registration.json"
    if not reg_budget_path.exists():
        reg_budget_path.write_text(json.dumps({
            "schema_version": 1,
            "experiment_id": "lcd13-confirm300-budget640-exact",
            "target_population": "300 fresh independent roots across 6 verified gym families (50 per family, excluding LCD-12); exact verified completion within <=640 total completion tokens",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.05",
            "planned_comparisons": 2,
            "min_independent_clusters": 20,
            "clusters_independent": True,
            "exchangeable_pair_labels": True,
            "hypothesis_preregistered": True,
            "sealed_readout": True,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not reg_exact_path.exists():
        reg_exact_path.write_text(json.dumps({
            "schema_version": 1,
            "experiment_id": "lcd13-confirm300-exact1024-parity",
            "target_population": "300 fresh independent roots across 6 verified gym families (50 per family, excluding LCD-12); full-cap <=1024 exact verified completion",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.0",
            "planned_comparisons": 2,
            "min_independent_clusters": 20,
            "clusters_independent": True,
            "exchangeable_pair_labels": True,
            "hypothesis_preregistered": True,
            "sealed_readout": True,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 3. Execute live paired confirmation on Tinker Native SDK (resumable, streams every record!)
    iq.load_api_key()
    import tinker

    tok = iq.load_local_tokenizer()
    svc = tinker.ServiceClient()
    sc_base = svc.create_sampling_client(base_model=tb.guard_model(MODEL))
    sc_cand = svc.create_sampling_client(model_path=sp)

    recs_path = out / "confirm300_paired_records.jsonl"
    done = {(r["task_id"], r["arm"]) for r in iq.iter_jsonl(recs_path)}

    # We need:
    #   - native_base_low on ALL 300 roots (for paired baseline AND for any family routed to base or fallback)
    #   - lora call ONLY on roots whose frozen policy is "compressed" or "continue_fallback"
    # Note: for roots routed to "base", candidate shares the exact same deterministic base execution (1 call,
    # recorded identically with 0 extra API calls or we can run it paired; running base once and also running
    # lora where policy != "base" saves unnecessary duplicate base calls when temperature=0 and keeps routing
    # accounting 100% exact!). Even cleaner: for roots routed to "base", we still record the candidate's
    # exact paired record from the base run and mark shared_deterministic_base=True!
    t_wall0 = time.monotonic()
    sent_base = 0
    sent_lora = 0

    # Step 3a: run base on all 300 roots (batched `workers` at a time)
    base_todo = [t for t in confirm_tasks if (t.task_id, "native_base_low") not in done]
    for start in range(0, len(base_todo), workers):
        chunk = base_todo[start : start + workers]
        jobs = [(sc_base, t.prompt, "low", 1024, 0.0, 0, 1) for t in chunk]
        batches = sample_native_clients_batch(tok, jobs)
        for t, seqs in zip(chunk, batches):
            res = seqs[0]
            v = verify(t, res["text"])
            iq.append_jsonl(recs_path, {
                "arm": "native_base_low",
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "partition": t.partition,
                "expected": t.answer,
                "max_tokens": 1024,
                "calls": 1,
                **v,
                "wrong_completed": bool(v["completed"] and not v["correct"]),
                "route": "native",
                "effort": "low",
                "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["total_tokens"],
                "reasoning_chars": res["reasoning_chars"],
                "response_model": MODEL,
                "seconds": res["seconds"],
                "final_text": res["text"][-1000:],
            })
            sent_base += 1

    # Step 3b: run LoRA on all roots where family_policy[fam] in ("compressed", "continue_fallback")
    lora_arm = "lcd13_cand_lora_raw"
    lora_todo = [
        t for t in confirm_tasks
        if family_policy[t.family] in ("compressed", "continue_fallback") and (t.task_id, lora_arm) not in done
    ]
    for start in range(0, len(lora_todo), workers):
        chunk = lora_todo[start : start + workers]
        jobs = [(sc_cand, t.prompt, "low", 1024, 0.0, 0, 1) for t in chunk]
        batches = sample_native_clients_batch(tok, jobs)
        for t, seqs in zip(chunk, batches):
            res = seqs[0]
            v = verify(t, res["text"])
            iq.append_jsonl(recs_path, {
                "arm": lora_arm,
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "partition": t.partition,
                "expected": t.answer,
                "max_tokens": 1024,
                "calls": 1,
                **v,
                "wrong_completed": bool(v["completed"] and not v["correct"]),
                "route": "native",
                "effort": "low",
                "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["total_tokens"],
                "reasoning_chars": res["reasoning_chars"],
                "response_model": sp,
                "seconds": res["seconds"],
                "final_text": res["text"][-1000:],
            })
            sent_lora += 1

    # Step 3c: Assemble frozen candidate routed policy records (charging EVERY call including fallbacks!)
    all_recs = list(iq.iter_jsonl(recs_path))
    base_by_tid = {r["task_id"]: r for r in all_recs if r["arm"] == "native_base_low"}
    lora_by_tid = {r["task_id"]: r for r in all_recs if r["arm"] == lora_arm}

    cand_rows = []
    base_rows = []
    budget_cases_path = out / "fsi_confirm300_budget640_cases.jsonl"
    exact_cases_path = out / "fsi_confirm300_exact1024_cases.jsonl"
    routed_recs_path = out / "confirm300_routed_candidate_records.jsonl"
    budget_cases_path.write_text("", encoding="utf-8")
    exact_cases_path.write_text("", encoding="utf-8")
    routed_recs_path.write_text("", encoding="utf-8")

    fallbacks = 0
    action_counts = Counter()
    for t in confirm_tasks:
        b = base_by_tid[t.task_id]
        base_rows.append(b)
        act = family_policy[t.family]
        action_counts[act] += 1
        if act == "abstain":
            c_rec = {
                "arm": "lcd13_frozen_candidate",
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "action": "abstain",
                "fallback_triggered": False,
                "calls": 0,
                "correct": False,
                "completed": False,
                "wrong_completed": False,
                "finish_reason": "abstain",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "seconds": 0.0,
            }
        elif act == "base":
            c_rec = {
                "arm": "lcd13_frozen_candidate",
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "action": "base",
                "fallback_triggered": False,
                "calls": 1,
                "correct": bool(b["correct"]),
                "completed": bool(b["completed"]),
                "wrong_completed": bool(b["wrong_completed"]),
                "finish_reason": b["finish_reason"],
                "prompt_tokens": int(b["prompt_tokens"]),
                "completion_tokens": int(b["completion_tokens"]),
                "total_tokens": int(b["total_tokens"]),
                "seconds": float(b["seconds"]),
            }
        elif act == "compressed":
            lr = lora_by_tid[t.task_id]
            c_rec = {
                "arm": "lcd13_frozen_candidate",
                "task_id": t.task_id,
                "root_id": t.source_world,
                "family": t.family,
                "action": "compressed",
                "fallback_triggered": False,
                "calls": 1,
                "correct": bool(lr["correct"]),
                "completed": bool(lr["completed"]),
                "wrong_completed": bool(lr["wrong_completed"]),
                "finish_reason": lr["finish_reason"],
                "prompt_tokens": int(lr["prompt_tokens"]),
                "completion_tokens": int(lr["completion_tokens"]),
                "total_tokens": int(lr["total_tokens"]),
                "seconds": float(lr["seconds"]),
            }
        elif act == "continue_fallback":
            lr = lora_by_tid[t.task_id]
            if lr["correct"]:
                c_rec = {
                    "arm": "lcd13_frozen_candidate",
                    "task_id": t.task_id,
                    "root_id": t.source_world,
                    "family": t.family,
                    "action": "continue_fallback",
                    "fallback_triggered": False,
                    "calls": 1,
                    "correct": True,
                    "completed": True,
                    "wrong_completed": False,
                    "finish_reason": lr["finish_reason"],
                    "prompt_tokens": int(lr["prompt_tokens"]),
                    "completion_tokens": int(lr["completion_tokens"]),
                    "total_tokens": int(lr["total_tokens"]),
                    "seconds": float(lr["seconds"]),
                }
            else:
                fallbacks += 1
                c_rec = {
                    "arm": "lcd13_frozen_candidate",
                    "task_id": t.task_id,
                    "root_id": t.source_world,
                    "family": t.family,
                    "action": "continue_fallback",
                    "fallback_triggered": True,
                    "calls": 2,
                    "correct": bool(b["correct"]),
                    "completed": bool(b["completed"]),
                    "wrong_completed": bool(b["wrong_completed"]),
                    "finish_reason": b["finish_reason"],
                    "prompt_tokens": int(lr["prompt_tokens"]) + int(b["prompt_tokens"]),
                    "completion_tokens": int(lr["completion_tokens"]) + int(b["completion_tokens"]),
                    "total_tokens": int(lr["total_tokens"]) + int(b["total_tokens"]),
                    "seconds": round(float(lr["seconds"]) + float(b["seconds"]), 4),
                }
        else:
            raise ValueError(act)
        cand_rows.append(c_rec)
        iq.append_jsonl(routed_recs_path, c_rec)
        iq.append_jsonl(budget_cases_path, {
            "case_id": t.task_id,
            "root_id": t.source_world,
            "candidate_correct": int(bool(c_rec["correct"]) and int(c_rec["completion_tokens"]) <= 640),
            "control_correct": int(bool(b["correct"]) and int(b["completion_tokens"]) <= 640),
        })
        iq.append_jsonl(exact_cases_path, {
            "case_id": t.task_id,
            "root_id": t.source_world,
            "candidate_correct": int(bool(c_rec["correct"])),
            "control_correct": int(bool(b["correct"])),
        })

    # 4. Run EvalMath FSI-01 gate + independent noninferiority + paired cluster bootstrap
    evalmath_src = os.environ.get("EVALMATH_SRC")
    if evalmath_src and evalmath_src not in sys.path:
        sys.path.insert(0, evalmath_src)
    from research_gym.scripts import evalmath_fsi_gate as fsi_gate

    rep_budget = fsi_gate.score(budget_cases_path, reg_budget_path)
    rep_exact = fsi_gate.score(exact_cases_path, reg_exact_path)
    (out / "fsi_confirm300_budget640_report.json").write_text(json.dumps(rep_budget, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "fsi_confirm300_exact1024_report.json").write_text(json.dumps(rep_exact, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    ni_report = _noninferiority_report(
        [int(bool(r["correct"])) for r in cand_rows],
        [int(bool(r["correct"])) for r in base_rows],
        margin=ni_margin,
        alpha=0.05,
    )

    # Paired bootstrap on exact/1k tokens and token reduction
    rng = random.Random(20261201)
    n = len(cand_rows)
    eff_diffs = []
    tok_reds = []
    for _ in range(10_000):
        idx = [rng.randrange(n) for _ in range(n)]
        bc = sum(int(base_rows[i]["correct"]) for i in idx)
        bt = sum(int(base_rows[i]["completion_tokens"]) for i in idx)
        cc = sum(int(cand_rows[i]["correct"]) for i in idx)
        ct = sum(int(cand_rows[i]["completion_tokens"]) for i in idx)
        if bt > 0 and ct > 0:
            eff_diffs.append(1000.0 * cc / ct - 1000.0 * bc / bt)
            tok_reds.append(1.0 - ct / bt)
    eff_diffs.sort()
    tok_reds.sort()

    # Per-family breakdown
    by_fam = {}
    for fam in FAMILIES:
        fb = [r for r in base_rows if r["family"] == fam]
        fc = [r for r in cand_rows if r["family"] == fam]
        by_fam[fam] = {
            "policy_action": family_policy[fam],
            "base": _arm_stats(fb),
            "candidate": _arm_stats(fc),
            "fallbacks": sum(int(r.get("fallback_triggered", False)) for r in fc),
        }

    # Also compute pure unrouted LoRA stats on families where LoRA ran (for transparent ablation)
    raw_lora_by_fam = {}
    for fam in FAMILIES:
        fl = [r for r in all_recs if r["arm"] == lora_arm and r["family"] == fam]
        if fl:
            raw_lora_by_fam[fam] = _arm_stats(fl)

    summary = {
        "schema": "lcd13.confirm300_summary.v1",
        "sent_base_this_run": sent_base,
        "sent_lora_this_run": sent_lora,
        "wall_seconds_this_run": round(time.monotonic() - t_wall0, 3),
        "frozen_candidate_mode": candidate_mode,
        "frozen_lora_arm": best_arm,
        "frozen_sampler_path": sp,
        "frozen_family_policy": family_policy,
        "actions": dict(action_counts),
        "fallbacks_triggered": fallbacks,
        "base": _arm_stats(base_rows),
        "candidate": _arm_stats(cand_rows),
        "by_family": by_fam,
        "raw_lora_on_routed_families": raw_lora_by_fam,
        "fsi_budget640_verdict": rep_budget["verdict"],
        "fsi_budget640_p_bonferroni": rep_budget["p_bonferroni"],
        "fsi_budget640_effect": rep_budget["case_weighted_effect"],
        "fsi_budget640_hoeffding": rep_budget["hoeffding_one_sided_effect_bounds"],
        "fsi_exact1024_verdict": rep_exact["verdict"],
        "fsi_exact1024_p_bonferroni": rep_exact["p_bonferroni"],
        "independent_fullcap_noninferiority": ni_report,
        "efficiency_bootstrap_ci95": [round(eff_diffs[250], 4), round(eff_diffs[9750], 4)],
        "token_reduction_bootstrap_ci95": [round(tok_reds[250], 4), round(tok_reds[9750], 4)],
        "records_sha256": iq.sha256_file(recs_path),
        "routed_records_sha256": iq.sha256_file(routed_recs_path),
    }
    (out / "confirm300_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Phase: export-datagoblin (verified train rollouts + RL repairs + counterfactual routing;
# confirm300 strictly excluded!)
# ---------------------------------------------------------------------------
def phase_export_datagoblin(out: Path) -> dict[str, Any]:
    train_tasks = {t.task_id: t for t in iq.load_tasks(out / "tasks_train.jsonl")}
    dev_tasks = {t.task_id: t for t in iq.load_tasks(out / "tasks_dev.jsonl")}
    confirm_ids = {t.task_id for t in iq.load_tasks(out / "tasks_confirm300.jsonl")} if (out / "tasks_confirm300.jsonl").exists() else set()

    # Build combined train rollout stream (base train rollouts + RL multi-sample rollouts)
    # Ordered by task_id so dg_exports._groups groups failed & verified attempts on the same train problem
    # to emit genuine `repairs.jsonl` rows!
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in iq.iter_jsonl(out / "train_rollouts.jsonl"):
        tid = r["task_id"]
        if tid in confirm_ids or tid not in train_tasks:
            continue
        t = train_tasks[tid]
        grouped_rows[tid].append({
            "generation": 0,
            "simulated": False,
            "model": MODEL,
            "policy_checkpoint": "base",
            "effort": "low",
            "correct": bool(r["correct"]),
            "completed": bool(r["completed"]),
            "repetition": bool(r.get("repetition", False)),
            "completion_tokens": int(r["completion_tokens"]),
            "text": r.get("final_text") or "",
            "task": t.receipt(),
        })
    rl_path = out / "train_rl_rollouts.jsonl"
    prec_rec = json.loads((out / "lora_prec_sft_receipt.json").read_text(encoding="utf-8"))
    if rl_path.exists():
        for r in iq.iter_jsonl(rl_path):
            tid = r["task_id"]
            if tid in confirm_ids or tid not in train_tasks:
                continue
            t = train_tasks[tid]
            grouped_rows[tid].append({
                "generation": 0,
                "simulated": False,
                "model": MODEL,
                "policy_checkpoint": prec_rec["sampler_path"],
                "effort": "low",
                "correct": bool(r["correct"]),
                "completed": bool(r["completed"]),
                "repetition": bool(r.get("repetition", False)),
                "completion_tokens": int(r["completion_tokens"]),
                "text": r.get("final_text") or "",
                "task": t.receipt(),
            })

    adapted_path = out / "train_aleph_input.jsonl"
    adapted_path.write_text("", encoding="utf-8")
    for tid in sorted(grouped_rows):
        # Put failed attempts BEFORE verified attempts in the same task group so dg_exports emits repairs!
        rows = sorted(grouped_rows[tid], key=lambda x: (int(x["correct"]), x["completion_tokens"]))
        for rec in rows:
            iq.append_jsonl(adapted_path, rec)

    export_dir = out / "datagoblin_export"
    prompts = {tid: t.prompt for tid, t in train_tasks.items()}
    manifest = dg_exports.build([adapted_path], export_dir, prompts=prompts)

    # Also emit explicit counterfactual routing decisions stream on dev (isolated from confirm300!)
    dev_sum = json.loads((out / "dev_eval_summary.json").read_text(encoding="utf-8"))
    best_arm = dev_sum["best_lcd13_arm"]
    dev_by_tid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in iq.iter_jsonl(out / "dev_1024_records.jsonl"):
        if r["max_tokens"] == 1024 and r["task_id"] not in confirm_ids:
            dev_by_tid[r["task_id"]][r["arm"]] = r

    cf_routing_path = export_dir / "counterfactual_routing_dev.jsonl"
    cf_routing_path.write_text("", encoding="utf-8")
    cf_count = 0
    for tid in sorted(dev_by_tid):
        pair = dev_by_tid[tid]
        if "native_base_low" not in pair or best_arm not in pair:
            continue
        t = dev_tasks[tid]
        b, c = pair["native_base_low"], pair[best_arm]
        fb_ok = bool(c["correct"] or b["correct"])
        fb_tok = int(c["completion_tokens"]) if c["correct"] else int(c["completion_tokens"]) + int(b["completion_tokens"])
        fb_wc = False if c["correct"] else bool(b["wrong_completed"])
        options = {
            "base": {"correct": bool(b["correct"]), "wrong_completed": bool(b["wrong_completed"]), "completion_tokens": int(b["completion_tokens"]), "calls": 1},
            "compressed": {"correct": bool(c["correct"]), "wrong_completed": bool(c["wrong_completed"]), "completion_tokens": int(c["completion_tokens"]), "calls": 1},
            "continue_fallback": {"correct": fb_ok, "wrong_completed": fb_wc, "completion_tokens": fb_tok, "calls": 1 if c["correct"] else 2},
            "abstain": {"correct": False, "wrong_completed": False, "completion_tokens": 0, "calls": 0},
        }
        best_action = max(
            options,
            key=lambda a: int(options[a]["correct"]) - 2.0 * int(options[a]["wrong_completed"]) - 0.20 * (options[a]["completion_tokens"] / 1000.0),
        )
        row = {
            "id": dg_exports.sha256_json(["counterfactual_routing", t.source_world, tid, best_arm]),
            "kind": "routing",
            "root": t.source_world,
            "family": t.family,
            "split": "dev",
            "task_digest": t.receipt()["prompt_sha256"],
            "semantic_task_id": tid,
            "input": {"task": {"task_id": tid, "prompt": t.prompt, "prompt_sha256": t.receipt()["prompt_sha256"]}, "family": t.family, "difficulty": t.difficulty},
            "target": {"optimal_action": best_action, "ldt_policy_action": dev_sum["ldt_router_with_fallback"]["frozen_family_policy"][t.family], "counterfactuals": options},
            "loss": {"boundary": "response_only", "field": "target", "eligible": True},
            "source_model": {"provider": "tinker", "model": MODEL, "candidate_arm": best_arm, "candidate_checkpoint": dev_sum["best_lcd13_sampler_path"]},
            "provider_execution_attested": False,
            "verification": {"verifier": t.verifier, "evidence_class": "exact_verifier"},
        }
        iq.append_jsonl(cf_routing_path, row)
        cf_count += 1

    # Verify strict isolation: zero confirm300 task_ids in any exported JSONL!
    leaked_confirm = []
    for p in export_dir.glob("*.jsonl"):
        for rec in iq.iter_jsonl(p):
            if rec.get("semantic_task_id") in confirm_ids:
                leaked_confirm.append((p.name, rec.get("semantic_task_id")))
    if leaked_confirm:
        raise RuntimeError(f"Confirmation isolation violated in exports: {leaked_confirm[:5]}")

    manifest["counterfactual_routing_dev"] = {
        "sha256": iq.sha256_file(cf_routing_path),
        "unique_examples": cf_count,
        "split": "dev",
    }
    manifest["confirm300_isolation_verified"] = True
    manifest["confirm300_excluded_count"] = len(confirm_ids)
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phase", required=True, choices=(
        "build-suite", "collect-train", "train-arms", "dev-eval", "confirm300", "export-datagoblin",
    ))
    ap.add_argument("--train-n", type=int, default=20)
    ap.add_argument("--dev-n", type=int, default=8)
    ap.add_argument("--confirm-n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--candidate-mode", choices=("ldt_routed", "ldt_blind", "always_lora"), default="ldt_routed")
    ap.add_argument("--ni-margin", type=float, default=0.03)
    args = ap.parse_args()

    if args.phase == "build-suite":
        res = phase_build_suite(args.out, train_n=args.train_n, dev_n=args.dev_n, confirm_n=args.confirm_n)
    elif args.phase == "collect-train":
        res = phase_collect_train(args.out, workers=args.workers)
    elif args.phase == "train-arms":
        res = phase_train_arms(args.out)
    elif args.phase == "dev-eval":
        res = phase_dev_eval(args.out, workers=args.workers)
    elif args.phase == "confirm300":
        res = phase_confirm300(args.out, candidate_mode=args.candidate_mode, n_per_family=args.confirm_n,
                               workers=args.workers, ni_margin=args.ni_margin)
    elif args.phase == "export-datagoblin":
        res = phase_export_datagoblin(args.out)
    else:
        raise ValueError(args.phase)
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
