"""Stage D: Nested Recurrence Tournament (R = 1, 2, 3, 4 x denoising schedules & loophole ablation).

Runs:
  1. Native default R=4 first, then R=3, 2, 1 across full-block decoding modes (stepwise, gated_of, prefix_eb)
     using matched roots and common initial block noise.
  2. Approximate compute-matched schedules (R1/T16, R2/T12, R3/T10, R4/T8) keeping incomplete blocks
     explicitly incomplete (never forcing completion) and comparing intermediate logit distributions
     at fixed computational budgets against the native R4/T32 reference.
  3. High-priority loophole self-conditioning ablation (loophole=True vs False across R=1..4) with
     3 seeds (42, 137, 2026) on shortlisted matched roots for paired root-level bootstrap 95% CIs.
  4. Exports compute_frontier.csv and appends atomic receipts to raw_results.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRATCH = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
LT_ROOT = SCRATCH / "LoopedTransformers"
DG_SRC = SCRATCH / "DataGoblin" / "src"
BPD_ROOT = SCRATCH / "BPD"
OUT_ROOT = SCRATCH / "BASIL-GAUNTLET-01"
DATA_DIR = OUT_ROOT / "data"

for p in (str(BPD_ROOT), str(DG_SRC), str(LT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from datagoblin.research.basil_gauntlet import build_gauntlet_suite, verify_task_output
from mechinterp.basil_loopscope.runtime import (
    BasilRuntimeConfig,
    PyTorchBlockEngine,
    estimate_basil_forward_flops,
    load_basil_native,
    reset_vram_peaks,
    run_budgeted_generation,
    run_mode_generation,
    snapshot_memory,
)
from research.bpd_foundations.basil_gauntlet_01.causal_transport import paired_bootstrap_ci

BASIL_1B_LOCAL = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
)
BASIL_1B_REV = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"


def append_atomic_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def load_done_d(path: Path) -> set[tuple[str, str, int, int, bool, int]]:
    keys: set[tuple[str, str, int, int, bool, int]] = set()
    if not path.exists():
        return keys
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            if r.get("stage") == "D":
                keys.add(
                    (
                        r["arm_id"],
                        r["task_id"],
                        int(r["loops"]),
                        int(r.get("steps_per_block", 32)),
                        bool(r.get("loophole_enabled", True)),
                        int(r["seed"]),
                    )
                )
        except Exception:
            continue
    return keys


def make_shared_noises(vocab_size: int, n_blocks: int, block_size: int, seed: int) -> list[torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [torch.randint(0, vocab_size, (1, block_size), generator=g, dtype=torch.long) for _ in range(n_blocks)]


@torch.no_grad()
def measure_intermediate_distribution_vs_reference(
    inf,
    prompts: list[tuple[str, str]],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare single-block intermediate distributions across R1/T16, R2/T12, R3/T10, R4/T8
    against native R4/T32 reference using identical initial block noise.
    """
    schedules = [
        ("R4_T32_ref", 4, 32),
        ("R1_T16", 1, 16),
        ("R2_T12", 2, 12),
        ("R3_T10", 3, 10),
        ("R4_T8", 4, 8),
    ]
    rows: list[dict[str, Any]] = []
    B_sz = inf.block_size

    for task_id, prompt in prompts:
        prompt_ids = inf.build_prompt(prompt, 64, think=False)
        p_len = len(prompt_ids)
        b_idx = p_len // B_sz
        lo = b_idx * B_sz
        x0 = torch.tensor([prompt_ids + [inf.pad_id] * B_sz], dtype=torch.long, device=inf.device)
        shared_xt0 = make_shared_noises(inf.vocab_size, 1, B_sz, seed + abs(hash(task_id)) % 10000)[0].to(inf.device)

        ref_probs: torch.Tensor | None = None
        ref_top1: torch.Tensor | None = None

        for label, r_depth, t_steps in schedules:
            eng = PyTorchBlockEngine(inf, max_seq=p_len + 64, dynamic_cache=True, dtype=torch.bfloat16, n_loops=r_depth)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            t0 = time.perf_counter()
            eng.extend_cache(x0, lo)

            xt = shared_xt0.clone()
            frozen = torch.zeros(B_sz, dtype=torch.bool, device=inf.device)
            ts = torch.linspace(1.0, 0.0, t_steps + 1, device=inf.device)
            alphas = inf.noise.alpha_t(ts)
            lat = None
            last_logits = None
            revisions = 0
            prev_pred = None
            active_sum = 0
            for step in range(t_steps):
                open_pos = ~frozen
                active_sum += int(open_pos.sum().item())
                drawn, scores, ent, lat, logits = eng.forward_block(
                    xt, b_idx, alphas[step : step + 1].reshape(1, 1), lat, return_logits=True
                )
                if prev_pred is not None:
                    revisions += int(((drawn[0] != prev_pred) & open_pos).sum().item())
                prev_pred = drawn[0].clone()
                last_logits = logits
                pick = scores[0].masked_fill(~open_pos, float("-inf")).argmax()
                xt[0, pick] = drawn[0, pick]
                frozen[pick] = True
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            assert last_logits is not None
            lf = last_logits[0].float()
            log_p = F.log_softmax(lf, dim=-1)
            probs = log_p.exp()
            top1 = probs.argmax(dim=-1)
            ent_mean = float((-(probs * log_p).sum(dim=-1)).clamp_min(0.0).mean().item())
            conf_mean = float(probs.max(dim=-1).values.mean().item())

            if label == "R4_T32_ref":
                ref_probs = probs.detach().clone()
                ref_top1 = top1.detach().clone()
                kl_to_ref = 0.0
                agree_ref = 1.0
            else:
                assert ref_probs is not None and ref_top1 is not None
                kl_vec = (ref_probs * (ref_probs.clamp_min(1e-12).log() - log_p)).sum(dim=-1)
                kl_to_ref = float(kl_vec.mean().item())
                agree_ref = float((top1 == ref_top1).float().mean().item())

            est_flops = t_steps * estimate_basil_forward_flops(
                n_loops=r_depth, query_len=B_sz, kv_len=lo + B_sz, dim=eng.hidden_size, vocab_size=eng.vocab_size
            )
            rows.append(
                {
                    "task_id": task_id,
                    "schedule": label,
                    "loops": r_depth,
                    "denoising_steps": t_steps,
                    "committed_tokens": int(frozen.sum().item()),
                    "block_complete": bool(frozen.all().item()),
                    "active_positions_total": active_sum,
                    "revisions_before_commit": revisions,
                    "mean_entropy": round(ent_mean, 4),
                    "mean_confidence": round(conf_mean, 4),
                    "kl_to_R4_T32_ref": round(kl_to_ref, 4),
                    "top1_agreement_with_R4_T32": round(agree_ref, 4),
                    "estimated_flops": est_flops,
                    "elapsed_s": round(dt, 4),
                }
            )
            del eng
            gc.collect()
            torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots-per-domain", type=int, default=4, help="Matched roots per domain for Stage D (4x8=32)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    args = ap.parse_args()

    raw_path = OUT_ROOT / "raw_results.jsonl"
    done = load_done_d(raw_path)

    all_tasks = build_gauntlet_suite(DATA_DIR, n_dev_per_domain=16, n_conf_per_domain=16)
    dev_by_dom: dict[str, list] = defaultdict(list)
    for t in all_tasks:
        if t.split == "gauntlet_dev":
            dev_by_dom[t.domain].append(t)

    # 32 matched roots (4 per domain) for primary grid; 16 shortlisted roots (2 per domain) for 3-seed replication
    matched_32 = [t for dom in sorted(dev_by_dom) for t in dev_by_dom[dom][: args.roots_per_domain]]
    shortlist_16 = [t for dom in sorted(dev_by_dom) for t in dev_by_dom[dom][:2]]

    cfg = BasilRuntimeConfig(
        ckpt_or_repo=str(BASIL_1B_LOCAL),
        revision=BASIL_1B_REV,
        device="cuda",
        dtype="bf16",
        max_seq=1024,
        dynamic_cache=True,
    )
    inf, load_s, load_meta = load_basil_native(cfg)
    print(f"=== Stage D: Nested Recurrence Tournament on {len(matched_32)} matched roots ===", flush=True)

    # 1. Depth sweep R = 4 (native default first!), 3, 2, 1 across gated_of (think=True) and stepwise (think=False)
    # Using shared initial block noises for exact matched-noise comparison on stepwise!
    depth_configs: list[tuple[str, int, str, bool, int, int, bool, list, list[int]]] = [
        # (arm_id, R, mode, think, steps_per_block, commit_k, loophole, tasks, seeds)
        # Native default R=4 first, then R=3, 2, 1 in gated_of (reasoning) on 32 roots
        ("D_R4_gated_think", 4, "gated_of", True, 32, 1, True, matched_32, [args.seeds[0]]),
        ("D_R3_gated_think", 3, "gated_of", True, 32, 1, True, matched_32, [args.seeds[0]]),
        ("D_R2_gated_think", 2, "gated_of", True, 32, 1, True, matched_32, [args.seeds[0]]),
        ("D_R1_gated_think", 1, "gated_of", True, 32, 1, True, matched_32, [args.seeds[0]]),
        # Native default R=4..1 in prefix_eb (reasoning) on shortlist_16 (decoder x depth cross!)
        ("D_R4_prefixeb_think", 4, "prefix_eb", True, 32, 1, True, shortlist_16, [args.seeds[0]]),
        ("D_R3_prefixeb_think", 3, "prefix_eb", True, 32, 1, True, shortlist_16, [args.seeds[0]]),
        ("D_R2_prefixeb_think", 2, "prefix_eb", True, 32, 1, True, shortlist_16, [args.seeds[0]]),
        ("D_R1_prefixeb_think", 1, "prefix_eb", True, 32, 1, True, shortlist_16, [args.seeds[0]]),
        # Budgeted stepwise R=4..1 WITH loophole vs WITHOUT loophole (3 seeds on shortlist_16!)
        ("D_R4_T32_lh1", 4, "budgeted", False, 32, 1, True, shortlist_16, args.seeds),
        ("D_R3_T32_lh1", 3, "budgeted", False, 32, 1, True, shortlist_16, args.seeds),
        ("D_R2_T32_lh1", 2, "budgeted", False, 32, 1, True, shortlist_16, args.seeds),
        ("D_R1_T32_lh1", 1, "budgeted", False, 32, 1, True, shortlist_16, args.seeds),
        ("D_R4_T32_lh0", 4, "budgeted", False, 32, 1, False, shortlist_16, args.seeds),
        ("D_R3_T32_lh0", 3, "budgeted", False, 32, 1, False, shortlist_16, args.seeds),
        ("D_R2_T32_lh0", 2, "budgeted", False, 32, 1, False, shortlist_16, args.seeds),
        ("D_R1_T32_lh0", 1, "budgeted", False, 32, 1, False, shortlist_16, args.seeds),
        # Compute-matched target budgets (R1/T16, R2/T12, R3/T10, R4/T8) -- STRICT commit_k=1 (incomplete stays incomplete!)
        ("D_CM_R1_T16_strict", 1, "budgeted", False, 16, 1, True, shortlist_16, [args.seeds[0]]),
        ("D_CM_R2_T12_strict", 2, "budgeted", False, 12, 1, True, shortlist_16, [args.seeds[0]]),
        ("D_CM_R3_T10_strict", 3, "budgeted", False, 10, 1, True, shortlist_16, [args.seeds[0]]),
        ("D_CM_R4_T8_strict", 4, "budgeted", False, 8, 1, True, shortlist_16, [args.seeds[0]]),
        # Compute-matched multi-commit (commit_k=ceil(32/T)) so complete blocks are ALSO measured separately
        ("D_CM_R1_T16_k2", 1, "budgeted", False, 16, 2, True, shortlist_16, [args.seeds[0]]),
        ("D_CM_R2_T12_k3", 2, "budgeted", False, 12, 3, True, shortlist_16, [args.seeds[0]]),
        ("D_CM_R3_T10_k4", 3, "budgeted", False, 10, 4, True, shortlist_16, [args.seeds[0]]),
        ("D_CM_R4_T8_k4", 4, "budgeted", False, 8, 4, True, shortlist_16, [args.seeds[0]]),
    ]

    for arm_id, r_depth, mode, think, t_steps, commit_k, lh_on, task_list, seeds in depth_configs:
        eng = PyTorchBlockEngine(inf, max_seq=1024, dynamic_cache=True, dtype=torch.bfloat16, n_loops=r_depth)
        for seed in seeds:
            pending = [t for t in task_list if (arm_id, t.task_id, r_depth, t_steps, lh_on, seed) not in done]
            if not pending:
                continue
            n_ok = 0
            for task in pending:
                max_toks = 256 if think else 64
                if mode in ("gated_of", "prefix_eb"):
                    text, tok_ids, prof = run_mode_generation(
                        eng,
                        task.prompt,
                        mode=mode,
                        max_new_tokens=max_toks,
                        think=think,
                        seed=seed + task.root_index,
                        load_time_s=load_s,
                        checkpoint="Rhine-AI/basil-1b",
                        revision=BASIL_1B_REV,
                    )
                    avg_kv = prof.prompt_tokens + max(prof.generated_tokens // 2, 16)
                    est_flops = prof.forward_passes * estimate_basil_forward_flops(
                        n_loops=r_depth, query_len=eng.B_sz, kv_len=avg_kv, dim=eng.hidden_size, vocab_size=eng.vocab_size
                    )
                    truncated = len(tok_ids) >= max_toks
                    ver = verify_task_output(task, text, truncated=truncated)
                    row = {
                        "stage": "D",
                        "arm_id": arm_id,
                        "checkpoint": "Rhine-AI/basil-1b",
                        "revision": BASIL_1B_REV,
                        "loops": r_depth,
                        "mode": mode,
                        "think": think,
                        "steps_per_block": t_steps,
                        "commit_k": commit_k,
                        "loophole_enabled": lh_on,
                        "seed": seed,
                        "task_id": task.task_id,
                        "domain": task.domain,
                        "root_index": task.root_index,
                        "prompt_tokens": prof.prompt_tokens,
                        "generated_tokens": prof.generated_tokens,
                        "committed_tokens": prof.generated_tokens,
                        "incomplete_blocks": 0,
                        "active_positions_total": prof.generated_tokens,
                        "forward_passes": prof.forward_passes,
                        "elapsed_s": prof.elapsed_s,
                        "estimated_flops": est_flops,
                        "peak_vram_allocated_mib": prof.memory.peak_vram_allocated_mib,
                        "mean_final_confidence": None,
                        "mean_final_entropy": None,
                        "revisions_before_commit": None,
                        "verified_pass": ver.verified_pass,
                        "status": ver.status,
                        "extracted": ver.extracted,
                        "expected": ver.expected,
                        "output_preview": text[:280],
                    }
                else:
                    reset_vram_peaks(inf.device)
                    shared_noises = make_shared_noises(inf.vocab_size, 4, eng.B_sz, seed * 1000 + task.root_index)
                    res = run_budgeted_generation(
                        eng,
                        task.prompt,
                        max_new_tokens=max_toks,
                        think=think,
                        steps_per_block=t_steps,
                        commit_k_per_step=commit_k,
                        seed=seed + task.root_index,
                        loophole_enabled=lh_on,
                        shared_block_noises=shared_noises,
                    )
                    mem = snapshot_memory(inf.device)
                    truncated = (len(res.token_ids) >= max_toks) or (res.incomplete_blocks > 0)
                    ver = verify_task_output(task, res.text, truncated=truncated)
                    bms = res.block_intermediate_metrics
                    mean_conf = float(np.mean([m["mean_final_confidence"] for m in bms])) if bms else 0.0
                    mean_ent = float(np.mean([m["mean_final_entropy"] for m in bms])) if bms else 0.0
                    tot_rev = int(sum(m["revisions_before_commit"] for m in bms))
                    row = {
                        "stage": "D",
                        "arm_id": arm_id,
                        "checkpoint": "Rhine-AI/basil-1b",
                        "revision": BASIL_1B_REV,
                        "loops": r_depth,
                        "mode": f"budgeted_T{t_steps}_k{commit_k}",
                        "think": think,
                        "steps_per_block": t_steps,
                        "commit_k": commit_k,
                        "loophole_enabled": lh_on,
                        "seed": seed,
                        "task_id": task.task_id,
                        "domain": task.domain,
                        "root_index": task.root_index,
                        "prompt_tokens": len(inf.build_prompt(task.prompt, max_toks, think=think)),
                        "generated_tokens": len(res.token_ids),
                        "committed_tokens": res.committed_tokens,
                        "incomplete_blocks": res.incomplete_blocks,
                        "active_positions_total": res.active_positions_total,
                        "forward_passes": res.forward_passes,
                        "elapsed_s": round(res.elapsed_s, 4),
                        "estimated_flops": res.estimated_flops,
                        "peak_vram_allocated_mib": mem.peak_vram_allocated_mib,
                        "mean_final_confidence": round(mean_conf, 4),
                        "mean_final_entropy": round(mean_ent, 4),
                        "revisions_before_commit": tot_rev,
                        "verified_pass": ver.verified_pass,
                        "status": ver.status,
                        "extracted": ver.extracted,
                        "expected": ver.expected,
                        "output_preview": res.text[:280],
                    }
                if row["verified_pass"]:
                    n_ok += 1
                append_atomic_jsonl(raw_path, row)
                done.add((arm_id, task.task_id, r_depth, t_steps, lh_on, seed))
            print(f"  [{arm_id} s={seed}] {n_ok}/{len(pending)} verified ({100*n_ok/max(len(pending),1):.1f}%)", flush=True)
        del eng
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Intermediate distribution comparison at fixed compute budgets (R1/T16, R2/T12, R3/T10, R4/T8 vs R4/T32)
    print("\n=== Stage D: Intermediate distribution comparison vs R4/T32 reference ===", flush=True)
    inter_prompts = [(t.task_id, t.prompt) for t in shortlist_16[:8]]
    inter_rows = measure_intermediate_distribution_vs_reference(inf, inter_prompts, seed=42)
    (OUT_ROOT / "stage_d_intermediate_distributions.json").write_text(json.dumps(inter_rows, indent=2) + "\n", encoding="utf-8")

    # 3. Aggregate compute_frontier.csv and paired loophole/depth effects
    d_rows = [json.loads(ln) for ln in raw_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    d_rows = [r for r in d_rows if r.get("stage") == "D"]
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in d_rows:
        by_arm[r["arm_id"]].append(r)

    frontier_path = OUT_ROOT / "compute_frontier.csv"
    fieldnames = [
        "arm_id", "loops", "mode", "think", "steps_per_block", "commit_k", "loophole_enabled",
        "n_evals", "verified_pass_count", "accuracy", "incomplete_block_rate",
        "mean_forward_passes", "mean_committed_tokens", "mean_active_positions",
        "mean_tflops", "mean_elapsed_s", "mean_peak_vram_mib",
        "mean_final_confidence", "mean_final_entropy", "mean_revisions_before_commit",
    ]
    with frontier_path.open("w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=fieldnames)
        w.writeheader()
        for arm_id in sorted(by_arm):
            items = by_arm[arm_id]
            s0 = items[0]
            confs = [x["mean_final_confidence"] for x in items if x.get("mean_final_confidence") is not None]
            ents = [x["mean_final_entropy"] for x in items if x.get("mean_final_entropy") is not None]
            revs = [x["revisions_before_commit"] for x in items if x.get("revisions_before_commit") is not None]
            w.writerow(
                {
                    "arm_id": arm_id,
                    "loops": s0["loops"],
                    "mode": s0["mode"],
                    "think": s0["think"],
                    "steps_per_block": s0["steps_per_block"],
                    "commit_k": s0["commit_k"],
                    "loophole_enabled": s0["loophole_enabled"],
                    "n_evals": len(items),
                    "verified_pass_count": sum(1 for x in items if x["verified_pass"]),
                    "accuracy": round(sum(1 for x in items if x["verified_pass"]) / len(items), 4),
                    "incomplete_block_rate": round(sum(1 for x in items if x["incomplete_blocks"] > 0) / len(items), 4),
                    "mean_forward_passes": round(float(np.mean([x["forward_passes"] for x in items])), 2),
                    "mean_committed_tokens": round(float(np.mean([x["committed_tokens"] for x in items])), 2),
                    "mean_active_positions": round(float(np.mean([x["active_positions_total"] for x in items])), 2),
                    "mean_tflops": round(float(np.mean([x["estimated_flops"] for x in items])) / 1e12, 5),
                    "mean_elapsed_s": round(float(np.mean([x["elapsed_s"] for x in items])), 4),
                    "mean_peak_vram_mib": round(float(np.mean([x["peak_vram_allocated_mib"] for x in items])), 2),
                    "mean_final_confidence": round(float(np.mean(confs)), 4) if confs else "",
                    "mean_final_entropy": round(float(np.mean(ents)), 4) if ents else "",
                    "mean_revisions_before_commit": round(float(np.mean(revs)), 2) if revs else "",
                }
            )

    # Paired root-level contrasts (R4 vs R1, loophole ON vs OFF at each R)
    def _root_means(arm: str) -> dict[str, float]:
        per_root: dict[str, list[float]] = defaultdict(list)
        for r in by_arm.get(arm, []):
            per_root[r["task_id"]].append(1.0 if r["verified_pass"] else 0.0)
        return {k: float(np.mean(v)) for k, v in per_root.items()}

    paired_effects: dict[str, Any] = {}
    for name, a_arm, b_arm in [
        ("R4_minus_R1_gated_think", "D_R4_gated_think", "D_R1_gated_think"),
        ("R4_minus_R2_gated_think", "D_R4_gated_think", "D_R2_gated_think"),
        ("R4_minus_R3_gated_think", "D_R4_gated_think", "D_R3_gated_think"),
        ("R4_minus_R1_stepwise_lh1", "D_R4_T32_lh1", "D_R1_T32_lh1"),
        ("loophole_on_minus_off_R4", "D_R4_T32_lh1", "D_R4_T32_lh0"),
        ("loophole_on_minus_off_R3", "D_R3_T32_lh1", "D_R3_T32_lh0"),
        ("loophole_on_minus_off_R2", "D_R2_T32_lh1", "D_R2_T32_lh0"),
        ("loophole_on_minus_off_R1", "D_R1_T32_lh1", "D_R1_T32_lh0"),
    ]:
        ma, mb = _root_means(a_arm), _root_means(b_arm)
        common = sorted(set(ma) & set(mb))
        diffs = [ma[k] - mb[k] for k in common]
        paired_effects[name] = paired_bootstrap_ci(diffs)

    (OUT_ROOT / "stage_d_paired_effects.json").write_text(json.dumps(paired_effects, indent=2) + "\n", encoding="utf-8")
    print("=== Stage D complete! Wrote compute_frontier.csv and stage_d_paired_effects.json ===", flush=True)


if __name__ == "__main__":
    main()
