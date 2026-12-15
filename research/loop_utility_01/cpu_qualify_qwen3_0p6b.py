"""CPU K=1 parity, double-replay, and KV-transaction qualification on real Qwen3-0.6B.

Must pass BEFORE running GPU experiments (Phase C gate).
Writes immutable receipt to research/loop_utility_01/receipts/cpu_qualification_qwen3_0p6b.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lsa.retrofit import RetrofitSpec
from research.loop_utility_01.benchmarks import CHOICE_LABELS, build_dev_suite
from research.loop_utility_01.wrapper import (
    FrozenRecurrenceWrapper,
    checkpoint_provenance,
    generate_with_kv_transactions,
)


def main() -> None:
    model_dir = Path(r"E:\Research_Engine\models\Qwen3-0.6B")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.float32,
        device_map=None,
    ).to("cpu").eval()
    load_s = time.perf_counter() - t0

    # Verify single-token candidate IDs for " A", " B", " C", " D" (and bare "A".."D")
    cand_tokens = [tokenizer.encode(" " + c, add_special_tokens=False) for c in CHOICE_LABELS]
    assert all(len(t) == 1 for t in cand_tokens), f"Non-single-token choices: {cand_tokens}"
    cand_ids = torch.tensor([t[0] for t in cand_tokens], dtype=torch.long, device="cpu")

    wrapper = FrozenRecurrenceWrapper(model)
    suite = build_dev_suite(n_per_family=2)
    sample_items = [suite[0], suite[2], suite[4]]  # 1 arithmetic, 1 symbolic, 1 knowledge

    parity_rows = []
    for it in sample_items:
        enc = tokenizer(it.prompt, return_tensors="pt")
        rec = wrapper.verify_k1_parity(enc["input_ids"], window_start=12, window_end=15, cand_ids=cand_ids, atol=1e-4)
        parity_rows.append({"case_id": it.case_id, "family": it.family, **rec})

    # Verify stage-0 anchor reuse equivalence on real Qwen3-0.6B CPU
    enc0 = tokenizer(sample_items[0].prompt, return_tensors="pt")
    r_reuse = wrapper.run_arm(
        enc0["input_ids"],
        RetrofitSpec(12, 15, 2, "window", "anchored_euler", anchor_beta=0.5, reuse_stage0_anchor=True),
        cand_ids,
    )
    r_noreuse = wrapper.run_arm(
        enc0["input_ids"],
        RetrofitSpec(12, 15, 2, "window", "anchored_euler", anchor_beta=0.5, reuse_stage0_anchor=False),
        cand_ids,
    )
    anchor_reuse_max_diff = float((r_reuse.cand_logits - r_noreuse.cand_logits).abs().max().item())

    # Independent KV-cache transaction qualification on real Qwen3-0.6B CPU (3 new tokens)
    native_gen = model.generate(
        input_ids=enc0["input_ids"],
        max_new_tokens=3,
        do_sample=False,
        use_cache=True,
    )
    native_new = native_gen[0, enc0["input_ids"].shape[1]:].tolist()
    kv_k1 = generate_with_kv_transactions(
        wrapper,
        enc0["input_ids"],
        RetrofitSpec(12, 15, 1, "window", "baseline", cache_semantics="kv_snapshot_restore"),
        max_new_tokens=3,
    )
    kv_k2 = generate_with_kv_transactions(
        wrapper,
        enc0["input_ids"],
        RetrofitSpec(12, 15, 2, "window", "euler", cache_semantics="kv_snapshot_restore"),
        max_new_tokens=3,
    )

    all_passed = (
        all(r["passed"] for r in parity_rows)
        and anchor_reuse_max_diff <= 1e-5
        and r_reuse.ledger.total_layer_visits == 28 + 4
        and r_noreuse.ledger.total_layer_visits == 28 + 8
        and kv_k1["generated_tokens"] == native_new
        and kv_k1["kv_length_exact"]
        and kv_k2["kv_length_exact"]
    )
    receipt = {
        "evidence_class": "native_cpu_qualification; no_population_claim",
        "verdict": "PASS" if all_passed else "FAIL",
        "load_seconds": round(load_s, 3),
        "provenance": checkpoint_provenance(model_dir, model, torch.float32, "cpu", quant_mode="none"),
        "candidate_token_ids": {c: int(t[0]) for c, t in zip(CHOICE_LABELS, cand_tokens)},
        "k1_parity_rows": parity_rows,
        "anchor_reuse_check": {
            "max_abs_diff": anchor_reuse_max_diff,
            "reuse_total_layers": r_reuse.ledger.total_layer_visits,
            "noreuse_total_layers": r_noreuse.ledger.total_layer_visits,
        },
        "kv_transaction_qualification": {
            "native_greedy_tokens": native_new,
            "wrapper_k1_tokens": kv_k1["generated_tokens"],
            "k1_exact_match": kv_k1["generated_tokens"] == native_new,
            "k1_kv_length_exact": kv_k1["kv_length_exact"],
            "k2_kv_length_exact": kv_k2["kv_length_exact"],
            "k2_generated_tokens": kv_k2["generated_tokens"],
            "k2_snapshots_taken": kv_k2["kv_snapshots_taken"],
        },
    }
    out = Path(__file__).resolve().parent / "receipts" / "cpu_qualification_qwen3_0p6b.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
