"""Focused regression tests for Basil-1B runtime adapter and LoopScope parity."""

from __future__ import annotations

import torch

from mechinterp.basil_loopscope.loopscope import (
    ActivationAddress,
    InterventionHook,
    LoopScopeConfig,
    LoopScopeEngine,
    verify_parameter_sharing,
)
from mechinterp.basil_loopscope.runtime import (
    PyTorchBlockEngine,
    import_basil_core,
    quantize_weight_only_int8,
    run_budgeted_generation,
)


class _DummyTokenizer:
    def __init__(self, vocab_size: int = 256):
        self.ids = {"im_start": 2, "im_end": 3, "think": 4, "think_end": 5, "eos": 0, "pad": 1}
        self.sha256 = "dummy"
        self._vocab = vocab_size

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return " ".join(str(int(i)) for i in ids)

    def build_prompt(self, prompt: str, reserve: int, think: bool = True) -> list[int]:
        return [1] * 24 + [2, 10, 11, 12, 3, 2, 13, 14]


def _make_tiny_basil(device: str = "cpu", loops: int = 4):
    model_mod, _, _ = import_basil_core()
    cfg = model_mod.BasilConfig(
        vocab_size=128,
        dim=64,
        n_layers=14,
        n_heads=4,
        cond_dim=32,
        mlp_ratio=2,
        dropout=0.0,
        adaLN=True,
        max_seq_len=256,
        block_size=32,
        loophole=True,
        loop_layers=[2, 3, 4, 5, 6],
        loop_train_max_loops=4,
        loop_inference_loops=loops,
        loop_iter_conditioning=False,
        loop_input_injection="prelude",
        loop_state_init="noise",
    )
    torch.manual_seed(1234)
    model = model_mod.BasilModel(cfg)
    # Give output head and loophole_norm non-zero weights so logits & self-conditioning are non-trivial.
    with torch.no_grad():
        model.output.weight.normal_(0.0, 0.05)
        model.backbone.loophole_norm.weight.fill_(0.25)
        for blk in model.backbone.layers.values():
            blk.adaLN_modulation.weight.normal_(0.0, 0.02)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model.to(device=device, dtype=dtype)
    model.backbone.rotary_emb.inv_freq.data = model.backbone.rotary_emb.inv_freq.data.float()
    model.eval()
    tok = _DummyTokenizer(128)
    inf = model_mod.BasilInference(model, tok, device=device)
    return inf, dtype


def test_parameter_sharing_verified_on_basil_schedule() -> None:
    inf, _ = _make_tiny_basil("cpu", loops=4)
    report = verify_parameter_sharing(inf.model.backbone)
    assert report["n_physical_layers"] == 14
    assert report["loop_layers"] == [2, 3, 4, 5, 6]
    assert report["inference_loops"] == 4
    assert report["executed_schedule_steps"] == 29
    assert report["all_core_layers_shared"] is True
    assert report["tok_output_tied"] is False
    for layer_id in ("2", "3", "4", "5", "6"):
        assert report["per_core_layer"][layer_id]["visit_count"] == 4
        assert report["per_core_layer"][layer_id]["unique_qkv_ptrs"] == 1


def test_loopscope_preserves_exact_native_output_parity() -> None:
    """Instrumentation with zero active interventions must match native output bit-for-bit."""
    inf, dtype = _make_tiny_basil("cpu", loops=4)
    prompt_ids = [1] * 24 + [2, 10, 11, 12, 3, 2, 13, 14]  # exact 32-token aligned block

    # 1. Single-pass exact parity against uninstrumented PyTorchBlockEngine
    eng_native = PyTorchBlockEngine(inf, max_seq=128, dynamic_cache=True, dtype=dtype, n_loops=4)
    eng_scoped = PyTorchBlockEngine(inf, max_seq=128, dynamic_cache=True, dtype=dtype, n_loops=4)

    x0 = torch.tensor([prompt_ids + [1] * 32], dtype=torch.long)
    torch.manual_seed(777)
    eng_native.extend_cache(x0, 32)
    torch.manual_seed(777)
    eng_scoped.extend_cache(x0, 32)

    xt = torch.randint(0, 128, (1, 32))
    alpha = torch.tensor([[0.5]], dtype=torch.float32)
    lat0 = torch.randn(1, 32, 64, dtype=dtype)

    torch.manual_seed(999)
    d_nat, s_nat, e_nat, l_nat, logits_nat = eng_native.forward_block(xt, 1, alpha, lat0, return_logits=True)

    # IMPORTANT: disable coda readout lens so no extra RNG or side effects occur (actually coda has no RNG!)
    ls = LoopScopeEngine(eng_scoped, config=LoopScopeConfig(compute_visit_coda_readout=True, compute_effective_rank=True))
    torch.manual_seed(999)
    d_ls, s_ls, e_ls, l_ls, logits_ls, metrics = ls.instrumented_forward_block(xt, 1, 0, alpha, lat0)

    assert torch.equal(d_nat, d_ls)
    assert float((logits_nat - logits_ls).abs().max().item()) == 0.0
    assert float((l_nat - l_ls).abs().max().item()) == 0.0
    assert float((s_nat - s_ls).abs().max().item()) == 0.0
    assert float((e_nat - e_ls).abs().max().item()) == 0.0
    assert float(e_nat.mean().item()) > 1.0, f"entropy collapsed to {e_nat.mean().item()}"
    assert metrics.mean_logit_entropy > 1.0
    assert len(metrics.visit_metrics) == 4

    # 2. Multi-step generation exact token-ID parity
    res_nat = run_budgeted_generation(eng_native, prompt_ids, max_new_tokens=32, steps_per_block=8, seed=2026)
    ls2 = LoopScopeEngine(eng_scoped, config=LoopScopeConfig(compute_visit_coda_readout=False, compute_effective_rank=False))
    _, toks_ls, capture = ls2.generate_stepwise_traced(prompt_ids, max_new_tokens=32, steps_per_block=8, seed=2026)
    assert res_nat.token_ids == toks_ls
    assert len(capture.step_metrics) == 8
    # Verify all required registers appear in the activation address catalog
    regs = {addr[5] for addr in capture.address_catalog}
    for required in (
        "prefix_cache_boundary",
        "token_state",
        "loophole_in",
        "prelude_out",
        "core_in",
        "core_write_in",
        "core_out",
        "coda_in",
        "coda_out",
        "loophole_out",
        "token_logits",
    ):
        assert required in regs, f"missing register {required}"


def test_incomplete_blocks_never_forced_to_complete() -> None:
    inf, dtype = _make_tiny_basil("cpu", loops=2)
    prompt_ids = [1] * 24 + [2, 10, 11, 12, 3, 2, 13, 14]
    eng = PyTorchBlockEngine(inf, max_seq=128, dynamic_cache=True, dtype=dtype, n_loops=2)
    res = run_budgeted_generation(eng, prompt_ids, max_new_tokens=32, steps_per_block=8, commit_k_per_step=1, seed=42)
    assert res.incomplete_blocks == 1
    assert res.committed_tokens == 8
    assert res.block_intermediate_metrics[0]["complete"] is False


def test_intervention_hook_changes_loophole_state() -> None:
    inf, dtype = _make_tiny_basil("cpu", loops=2)
    prompt_ids = [1] * 24 + [2, 10, 11, 12, 3, 2, 13, 14]
    eng = PyTorchBlockEngine(inf, max_seq=128, dynamic_cache=True, dtype=dtype, n_loops=2)
    x0 = torch.tensor([prompt_ids + [1] * 32], dtype=torch.long)
    torch.manual_seed(11)
    eng.extend_cache(x0, 32)
    xt = torch.randint(0, 128, (1, 32))
    alpha = torch.tensor([[0.5]], dtype=torch.float32)
    lat0 = torch.randn(1, 32, 64, dtype=dtype) * 2.0

    ls_clean = LoopScopeEngine(eng, config=LoopScopeConfig(compute_visit_coda_readout=False, compute_effective_rank=False))
    torch.manual_seed(55)
    _, _, _, _, logits_clean, m_clean = ls_clean.instrumented_forward_block(xt, 1, 0, alpha, lat0)

    zero_hook = InterventionHook(
        name="zero_loophole",
        register="loophole_in",
        fn=lambda t, _addr: torch.zeros_like(t),
    )
    ls_zero = LoopScopeEngine(
        eng,
        config=LoopScopeConfig(compute_visit_coda_readout=False, compute_effective_rank=False),
        interventions=[zero_hook],
    )
    torch.manual_seed(55)
    _, _, _, _, logits_zero, m_zero = ls_zero.instrumented_forward_block(xt, 1, 0, alpha, lat0)

    assert m_clean.loophole_in_norm > 0.0
    assert m_zero.loophole_in_norm == 0.0
    assert float((logits_clean - logits_zero).abs().max().item()) > 1e-4


def test_weight_only_int8_quantization_runs() -> None:
    inf, _ = _make_tiny_basil("cpu", loops=2)
    n_rep = quantize_weight_only_int8(inf, include_lm_head=False)
    assert n_rep == 14 * 4
    eng = PyTorchBlockEngine(inf, max_seq=128, dynamic_cache=True, dtype=torch.float32, n_loops=2)
    prompt_ids = [1] * 24 + [2, 10, 11, 12, 3, 2, 13, 14]
    res = run_budgeted_generation(eng, prompt_ids, max_new_tokens=32, steps_per_block=4, seed=42)
    assert res.forward_passes == 5


def test_lsa_catalog_registers_basil_inkling_and_aleph() -> None:
    from lsa.instances import (
        aleph_architecture_instance,
        basil_architecture_instance,
        extraction_registry,
        inkling_architecture_instance,
    )

    names = {row.name for row in extraction_registry()}
    assert "Basil-1B (Rhine-AI/basil-1b)" in names
    assert "Inkling-2-Mini (P6 C12^3 D6)" in names
    assert "DG Aleph-1B (P1 (A5 B5)^r Y2^s D1)" in names

    b4 = basil_architecture_instance(loops=4)
    assert b4.metadata["executed_blocks"] == 29
    assert b4.metadata["physical_blocks"] == 14
    assert len(b4.word.expand()) == 6  # P2 + 4*C5 + D7

    ink = inkling_architecture_instance(loops=3)
    assert ink.metadata["executed_blocks"] == 48

    al = aleph_architecture_instance(r=2, s=1)
    assert al.metadata["executed_blocks"] == 24

