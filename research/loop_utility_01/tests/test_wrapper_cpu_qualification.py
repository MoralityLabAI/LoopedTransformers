"""CPU qualification & regression tests for Phase C wrapper, benchmarks, and KV transactions."""
from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from transformers import Qwen3Config, Qwen3ForCausalLM

from lsa.retrofit import RetrofitSpec
from research.loop_utility_01.benchmarks import build_dev_suite, suite_manifest, verify_item_choice
from research.loop_utility_01.wrapper import (
    FrozenRecurrenceWrapper,
    generate_with_kv_transactions,
    quantize_decoder_int8_wo,
)


def _tiny_qwen3_cpu(seed: int = 1234) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    return model


def test_benchmark_suite_root_independence_and_exact_verifiers():
    items = build_dev_suite(n_per_family=96)
    man = suite_manifest(items)
    assert man["n_cases"] == 288
    assert man["n_unique_roots"] == 288
    assert man["by_family"] == {"arithmetic_chain": 96, "symbolic_state": 96, "knowledge_mc": 96}
    for it in items:
        ok, _ = verify_item_choice(it, it.answer_idx)
        assert ok, f"ground truth failed verifier for {it.case_id}"
        wrong = (it.answer_idx + 1) % 4
        ok_w, _ = verify_item_choice(it, wrong)
        assert not ok_w, f"distractor passed verifier for {it.case_id}"


def test_cpu_k1_parity_and_double_replay_exact():
    model = _tiny_qwen3_cpu()
    wrapper = FrozenRecurrenceWrapper(model)
    input_ids = torch.tensor([[1, 5, 12, 7, 3, 19, 2]], dtype=torch.long)
    cand_ids = torch.tensor([2, 3, 4, 5], dtype=torch.long)

    rec = wrapper.verify_k1_parity(input_ids, window_start=2, window_end=3, cand_ids=cand_ids, atol=1e-5)
    assert rec["passed"] is True
    assert rec["max_native_abs_diff"] <= 1e-5
    assert rec["max_replay_abs_diff"] == 0.0
    assert rec["actual_total_layer_visits"] == 6


def test_all_integrators_stage0_anchor_reuse_and_visit_counts():
    model = _tiny_qwen3_cpu(seed=99)
    wrapper = FrozenRecurrenceWrapper(model)
    input_ids = torch.tensor([[3, 8, 15, 22, 4, 11]], dtype=torch.long)
    cand_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    # Window [2, 3] has width m=2; prelude=2, coda=2
    arms = [
        ("base", RetrofitSpec(2, 3, 1, "window", "baseline"), 6),
        ("naive_k2", RetrofitSpec(2, 3, 2, "window", "naive"), 8),
        ("euler_win_k3", RetrofitSpec(2, 3, 3, "window", "euler"), 10),
        ("euler_lay_k3", RetrofitSpec(2, 3, 3, "layer", "euler"), 10),
        ("anch_reuse_k2", RetrofitSpec(2, 3, 2, "window", "anchored_euler", anchor_beta=0.5, reuse_stage0_anchor=True), 8),
        ("anch_noreuse_k2", RetrofitSpec(2, 3, 2, "window", "anchored_euler", anchor_beta=0.5, reuse_stage0_anchor=False), 10),
        ("rk2_k2", RetrofitSpec(2, 3, 2, "window", "rk2_midpoint"), 12),
    ]
    results = {}
    for name, spec, exp_layers in arms:
        r = wrapper.run_arm(input_ids, spec, cand_ids)
        assert r.ledger.total_layer_visits == exp_layers, f"{name}: got {r.ledger.total_layer_visits}, want {exp_layers}"
        results[name] = r

    # Stage-0 anchor reuse must yield IDENTICAL logits to recomputing the anchor at 2 fewer layers!
    anchor_diff = float((results["anch_reuse_k2"].cand_logits - results["anch_noreuse_k2"].cand_logits).abs().max())
    assert anchor_diff <= 1e-6
    # Window-mode and layer-mode Euler K=3 must be distinct on non-commuting layers
    mode_diff = float((results["euler_win_k3"].cand_logits - results["euler_lay_k3"].cand_logits).abs().max())
    assert mode_diff > 1e-6


def test_adaptive_early_exit_and_costed_intermediate_readouts():
    model = _tiny_qwen3_cpu(seed=7)
    wrapper = FrozenRecurrenceWrapper(model)
    input_ids = torch.tensor([[2, 4, 6, 8, 10]], dtype=torch.long)
    cand_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    spec = RetrofitSpec(2, 3, 4, "window", "euler", exit_rule="adaptive")

    # Huge rel_step_tol guarantees exit after stage 1 (actual_stages=1)
    r_early = wrapper.run_arm(input_ids, spec, cand_ids, early_stop_rel_tol=1e6)
    assert r_early.early_stopped is True
    assert r_early.actual_stages == 1
    assert r_early.ledger.window_layers == 2

    # Costed intermediate coda readout must charge extra coda layers & head calls + t_obs
    r_obs = wrapper.run_arm(input_ids, spec, cand_ids, intermediate_coda=True)
    assert r_obs.clocks.t_obs == 3  # stages 1, 2, 3 before terminal stage 4
    assert r_obs.ledger.head_calls == 4  # 3 intermediate + 1 final
    assert r_obs.ledger.coda_layers == 2 * 4  # 2 coda layers x 4 calls
    assert len(r_obs.intermediate_readouts) == 3


def test_kv_cache_transaction_semantics_and_generation_k1_parity():
    model = _tiny_qwen3_cpu(seed=55)
    wrapper = FrozenRecurrenceWrapper(model)
    input_ids = torch.tensor([[1, 9, 14, 27]], dtype=torch.long)

    # Native greedy generation reference
    native_gen = model.generate(input_ids=input_ids, max_new_tokens=5, do_sample=False, use_cache=True)
    native_new = native_gen[0, input_ids.shape[1]:].tolist()

    # K=1 wrapper generation with KV transactions MUST match native greedy generation identically!
    spec_k1 = RetrofitSpec(2, 3, 1, "window", "baseline", cache_semantics="kv_snapshot_restore")
    gen_k1 = generate_with_kv_transactions(wrapper, input_ids, spec_k1, max_new_tokens=5)
    assert gen_k1["kv_length_exact"] is True
    assert gen_k1["generated_tokens"] == native_new

    # K=2 Euler generation must preserve exact KV sequence length (no duplicate token pollution!)
    spec_k2_snap = RetrofitSpec(2, 3, 2, "window", "euler", cache_semantics="kv_snapshot_restore")
    gen_k2_snap = generate_with_kv_transactions(wrapper, input_ids, spec_k2_snap, max_new_tokens=5)
    assert gen_k2_snap["kv_length_exact"] is True
    assert gen_k2_snap["actual_kv_seq_len"] == input_ids.shape[1] + 5 - 1

    spec_k2_first = RetrofitSpec(2, 3, 2, "window", "euler", cache_semantics="kv_first_commit")
    gen_k2_first = generate_with_kv_transactions(wrapper, input_ids, spec_k2_first, max_new_tokens=5)
    assert gen_k2_first["kv_length_exact"] is True
    assert gen_k2_first["actual_kv_seq_len"] == input_ids.shape[1] + 5 - 1


def test_int8_wo_quantization_wrapper_parity_on_cpu():
    model = _tiny_qwen3_cpu(seed=19)
    input_ids = torch.tensor([[2, 11, 21, 31]], dtype=torch.long)
    cand_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    ref_logits = model(input_ids=input_ids, use_cache=False).logits[0, -1, cand_ids].detach().float()

    n_rep = quantize_decoder_int8_wo(model, store_device="cpu", compute_device="cpu", compute_dtype=torch.float32)
    assert n_rep > 0
    wrapper = FrozenRecurrenceWrapper(model)
    rec = wrapper.verify_k1_parity(input_ids, 2, 3, cand_ids, atol=1e-5)
    assert rec["passed"] is True
    q_logits = wrapper.run_arm(input_ids, RetrofitSpec(2, 3, 1, "window", "baseline"), cand_ids).cand_logits
    # Quantization error vs FP32 reference is small and finite
    assert float((q_logits - ref_logits).abs().max()) < 0.25


def test_batched_coda_matches_single_coda_exactly_on_cpu():
    model = _tiny_qwen3_cpu(seed=73)
    wrapper = FrozenRecurrenceWrapper(model)
    input_ids = torch.tensor([[1, 6, 11, 16, 21]], dtype=torch.long)
    cand_ids = torch.tensor([2, 3, 4, 5], dtype=torch.long)
    ctx = wrapper.prepare_prefill(input_ids)
    h1, n_pre = wrapper.run_prelude(ctx, window_start=2)
    assert n_pre == 2
    h2 = h1 + 0.05 * torch.randn_like(h1)
    s1, n1 = wrapper.run_coda(h1, ctx, 3, cand_ids)
    s2, n2 = wrapper.run_coda(h2, ctx, 3, cand_ids)
    batched, visits = wrapper.run_coda_batched([h1, h2], ctx, 3, cand_ids)
    assert visits == n1 == n2 == 2
    assert float((batched[0] - s1).abs().max()) <= 1e-5
    assert float((batched[1] - s2).abs().max()) <= 1e-5
