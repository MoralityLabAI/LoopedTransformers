"""Reusable frozen-checkpoint recurrence wrapper for LOOP-UTILITY-01 (Phase C).

Supports all LSA-02U / LSA-02U v1 inference-retrofit modes on HuggingFace
decoder-only checkpoints (Qwen3, Llama, SmolLM3, and synthetic HF-style decoders):
  1. baseline         : unmodified single pass (K=1)
  2. naive            : repeated window (a..b)^K or layer a^K..b^K (h=1)
  3. euler            : damped Euler R_K[U_I] (window) or R_K[U_b] o ... o R_K[U_a] (layer)
  4. anchored_euler   : H_{K,beta}[U] = beta U(z) + (1-beta) R_K[U](z) with Stage-0 anchor reuse
  5. rk2_midpoint     : 2nd-order midpoint integrator (Phase F adaptive integration study)
  6. adaptive_exit    : residual-step or costed-coda early termination recording actual visits
  7. kv_transactions  : separate autoregressive generation helper with explicit snapshot/restore
                        KV-cache transaction semantics, kept strictly separate from prefill.

Also includes weight-only per-row symmetric INT8 CPU-streamed Linear (`Int8WOLinear`)
for bounded 4B evaluation within 4 GiB VRAM, always paired with an explicit BF16 parity audit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
except Exception:  # pragma: no cover
    DynamicCache = None  # type: ignore[assignment]
    create_causal_mask = None  # type: ignore[assignment]
    create_sliding_window_causal_mask = None  # type: ignore[assignment]

from lsa.retrofit import ClockVector, InferenceResourceLedger, RetrofitSpec


def _unwrap_layer_out(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


def _sha256_file(path: Path, max_bytes: int | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        remaining = max_bytes
        while True:
            chunk = f.read(1 << 20 if remaining is None else min(1 << 20, remaining))
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
                if remaining <= 0:
                    break
    return h.hexdigest()


def checkpoint_provenance(model_dir: Path, model: nn.Module, dtype: torch.dtype, device: str, quant_mode: str = "none") -> dict[str, Any]:
    """Capture immutable checkpoint, tokenizer, and runtime provenance."""
    hashes: dict[str, Any] = {}
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "model.safetensors.index.json"):
        p = model_dir / fname
        if p.exists():
            hashes[fname] = _sha256_file(p)
    st_files = sorted(model_dir.glob("*.safetensors"))
    hashes["safetensors_files"] = [
        {"name": p.name, "bytes": p.stat().st_size, "head_4mb_sha256": _sha256_file(p, max_bytes=4 << 20)}
        for p in st_files
    ]
    import transformers
    return {
        "model_dir": str(model_dir),
        "model_class": type(model).__name__,
        "num_layers": len(model.model.layers),
        "hidden_size": int(model.config.hidden_size),
        "vocab_size": int(model.config.vocab_size),
        "dtype": str(dtype),
        "device": str(device),
        "quant_mode": quant_mode,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "files": hashes,
    }


class Int8WOLinear(nn.Module):
    """Frozen weight-only per-row symmetric INT8 Linear (CPU-streamed or GPU-resident)."""

    def __init__(self, lin: nn.Linear, store_device: str, compute_dtype: torch.dtype) -> None:
        super().__init__()
        w = lin.weight.detach().cpu().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        q_t = q.to(store_device)
        s_t = scale.to(dtype=compute_dtype, device=store_device)
        if store_device == "cpu" and torch.cuda.is_available():
            q_t = q_t.pin_memory()
            s_t = s_t.pin_memory()
        self.register_buffer("q_w", q_t)
        self.register_buffer("scale", s_t)
        if lin.bias is not None:
            self.register_buffer("bias_buf", lin.bias.detach().to(dtype=compute_dtype))
        else:
            self.bias_buf = None
        self.in_features = lin.in_features
        self.out_features = lin.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_deq = self.q_w.to(device=x.device, dtype=x.dtype, non_blocking=True) * self.scale.to(
            device=x.device, dtype=x.dtype, non_blocking=True
        )
        b = None if self.bias_buf is None else self.bias_buf.to(device=x.device, dtype=x.dtype)
        return F.linear(x, w_deq, b)


def quantize_decoder_int8_wo(
    model: nn.Module, store_device: str, compute_device: str, compute_dtype: torch.dtype
) -> int:
    """Quantize transformer block linears (+ lm_head if CPU-streamed) to per-row symmetric INT8."""
    n_replaced = 0
    for layer in model.model.layers:
        for parent, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for nm in names:
                if hasattr(parent, nm) and isinstance(getattr(parent, nm), nn.Linear):
                    setattr(
                        parent,
                        nm,
                        Int8WOLinear(getattr(parent, nm), store_device=store_device, compute_dtype=compute_dtype),
                    )
                    n_replaced += 1
    if store_device == "cpu" and isinstance(model.lm_head, nn.Linear):
        model.lm_head = Int8WOLinear(model.lm_head, store_device="cpu", compute_dtype=compute_dtype)
        n_replaced += 1
    model.model.embed_tokens.to(device=compute_device, dtype=compute_dtype)
    model.model.norm.to(device=compute_device, dtype=compute_dtype)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to(device=compute_device)
    if isinstance(model.lm_head, nn.Linear):
        model.lm_head.to(device=compute_device, dtype=compute_dtype)
    for layer in model.model.layers:
        layer.input_layernorm.to(device=compute_device, dtype=compute_dtype)
        layer.post_attention_layernorm.to(device=compute_device, dtype=compute_dtype)
        for qkn in ("q_norm", "k_norm"):
            if hasattr(layer.self_attn, qkn):
                getattr(layer.self_attn, qkn).to(device=compute_device, dtype=compute_dtype)
    gc.collect()
    if str(compute_device).startswith("cuda"):
        torch.cuda.empty_cache()
    return n_replaced


@dataclass
class PrefillContext:
    """Shared-prefix execution state prepared once per prompt (cache-disabled prefill)."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    cache_position: torch.Tensor
    causal_mask_mapping: dict[str, torch.Tensor | None]
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None
    embed_hidden: torch.Tensor


@dataclass
class RecurrenceRunResult:
    """Complete output, trajectory, clock, and resource receipt for one forward arm."""

    spec: RetrofitSpec
    cand_logits: torch.Tensor  # [C] float32 CPU
    pred_idx: int
    margin: float
    entropy: float
    actual_stages: int
    clocks: ClockVector
    ledger: InferenceResourceLedger
    stage_states_last: list[torch.Tensor] = field(default_factory=list)  # last-token [d] float32 CPU per stage
    base_endpoint_last: torch.Tensor | None = None  # U_I(z_pre) last-token [d] float32 CPU
    final_endpoint_last: torch.Tensor | None = None  # M(z_pre) last-token [d] float32 CPU
    intermediate_readouts: list[dict[str, Any]] = field(default_factory=list)
    early_stopped: bool = False


class FrozenRecurrenceWrapper:
    """Native LSA-02U wrapper over a frozen HF-style causal decoder."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.core = model.model
        self.layers = self.core.layers
        self.n_layers = len(self.layers)

    def _build_masks_and_rope(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        cache_position: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor] | None]:
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        seq_len = inputs_embeds.shape[1]
        if cache_position is None:
            cache_position = torch.arange(past_seen, past_seen + seq_len, device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if create_causal_mask is not None and hasattr(self.core, "config") and hasattr(self.core.config, "model_type"):
            mask_kwargs = {
                "config": self.core.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            causal_mask_mapping: dict[str, torch.Tensor | None] = {
                "full_attention": create_causal_mask(**mask_kwargs)
            }
            if getattr(self.core, "has_sliding_layers", False) and create_sliding_window_causal_mask is not None:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        else:
            causal_mask_mapping = {"full_attention": attention_mask}

        pos_emb = self.core.rotary_emb(inputs_embeds, position_ids) if hasattr(self.core, "rotary_emb") else None
        return position_ids, cache_position, causal_mask_mapping, pos_emb

    def _call_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        ctx: PrefillContext,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        layer = self.layers[layer_idx]
        attn_type = getattr(layer, "attention_type", "full_attention")
        mask = ctx.causal_mask_mapping.get(attn_type, ctx.causal_mask_mapping.get("full_attention"))
        kwargs: dict[str, Any] = {
            "attention_mask": mask,
            "position_ids": ctx.position_ids,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
            "cache_position": ctx.cache_position,
        }
        if ctx.position_embeddings is not None:
            kwargs["position_embeddings"] = ctx.position_embeddings
        return _unwrap_layer_out(layer(hidden, **kwargs))

    @torch.no_grad()
    def prepare_prefill(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> PrefillContext:
        inputs_embeds = self.core.embed_tokens(input_ids)
        pos_ids, cache_pos, mask_map, pos_emb = self._build_masks_and_rope(
            inputs_embeds, attention_mask=attention_mask, past_key_values=None
        )
        return PrefillContext(
            input_ids=input_ids,
            position_ids=pos_ids,
            cache_position=cache_pos,
            causal_mask_mapping=mask_map,
            position_embeddings=pos_emb,
            embed_hidden=inputs_embeds,
        )

    @torch.no_grad()
    def run_prelude(self, ctx: PrefillContext, window_start: int) -> tuple[torch.Tensor, int]:
        """Run layers 0 .. window_start-1 once (shared prefix P)."""
        h = ctx.embed_hidden
        for idx in range(window_start):
            h = self._call_layer(idx, h, ctx, past_key_values=None, use_cache=False)
        return h, window_start

    @torch.no_grad()
    def apply_window_once(self, h: torch.Tensor, ctx: PrefillContext, a: int, b: int) -> tuple[torch.Tensor, int]:
        cur = h
        for idx in range(a, b + 1):
            cur = self._call_layer(idx, cur, ctx, past_key_values=None, use_cache=False)
        return cur, (b - a + 1)

    @torch.no_grad()
    def apply_lm_head_candidates(
        self, h_last_normed: torch.Tensor, cand_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Project final-position normed hidden [B, d] to candidate logits [B, C] or full [B, V]."""
        head = self.model.lm_head
        if cand_ids is None:
            return head(h_last_normed).float()
        if isinstance(head, Int8WOLinear):
            idx = cand_ids.to(head.q_w.device)
            q_sub = head.q_w.index_select(0, idx)
            s_sub = head.scale.index_select(0, idx)
            w_deq = q_sub.to(device=h_last_normed.device, dtype=h_last_normed.dtype) * s_sub.to(
                device=h_last_normed.device, dtype=h_last_normed.dtype
            )
            b_sub = None if head.bias_buf is None else head.bias_buf.index_select(0, cand_ids.to(head.bias_buf.device)).to(device=h_last_normed.device, dtype=h_last_normed.dtype)
            return F.linear(h_last_normed, w_deq, b_sub).float()
        w_sub = head.weight.index_select(0, cand_ids.to(head.weight.device))
        b_sub = None if head.bias is None else head.bias.index_select(0, cand_ids.to(head.bias.device))
        return F.linear(h_last_normed, w_sub, b_sub).float()

    @torch.no_grad()
    def run_coda(
        self,
        h: torch.Tensor,
        ctx: PrefillContext,
        window_end: int,
        cand_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Run suffix layers window_end+1 .. L-1, final norm, and candidate LM head."""
        cur = h
        n_coda = 0
        for idx in range(window_end + 1, self.n_layers):
            cur = self._call_layer(idx, cur, ctx, past_key_values=None, use_cache=False)
            n_coda += 1
        normed_last = self.core.norm(cur[:, -1, :])  # [B, d]
        logits = self.apply_lm_head_candidates(normed_last, cand_ids)  # [B, C]
        return logits[0].detach().cpu().float(), n_coda

    @torch.no_grad()
    def run_coda_batched(
        self,
        h_list: Sequence[torch.Tensor],
        ctx: PrefillContext,
        window_end: int,
        cand_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Run suffix layers ONCE on a batch of M post-window states [M, S, d] for the same prompt."""
        cur = torch.cat(list(h_list), dim=0)  # [M, S, d]
        M = cur.shape[0]
        # Expand position_ids if needed (causal mask & RoPE broadcast across batch dim M)
        pos_ids = ctx.position_ids.expand(M, -1) if ctx.position_ids.shape[0] == 1 else ctx.position_ids
        pos_emb = ctx.position_embeddings
        b_ctx = PrefillContext(
            input_ids=ctx.input_ids,
            position_ids=pos_ids,
            cache_position=ctx.cache_position,
            causal_mask_mapping=ctx.causal_mask_mapping,
            position_embeddings=pos_emb,
            embed_hidden=ctx.embed_hidden,
        )
        n_coda = 0
        for idx in range(window_end + 1, self.n_layers):
            cur = self._call_layer(idx, cur, b_ctx, past_key_values=None, use_cache=False)
            n_coda += 1
        normed_last = self.core.norm(cur[:, -1, :])  # [M, d]
        logits = self.apply_lm_head_candidates(normed_last, cand_ids)  # [M, C]
        return logits.detach().cpu().float(), n_coda

    @staticmethod
    def _logits_stats(logits_1d: torch.Tensor) -> tuple[int, float, float]:
        probs = torch.softmax(logits_1d.double(), dim=-1)
        top2 = torch.topk(logits_1d.double(), k=min(2, logits_1d.numel()))
        pred = int(top2.indices[0].item())
        margin = float((top2.values[0] - top2.values[1]).item()) if logits_1d.numel() >= 2 else float(top2.values[0].item())
        ent = float((-(probs * probs.clamp_min(1e-12).log())).sum().item())
        return pred, margin, ent

    @torch.no_grad()
    def run_arm_from_prelude(
        self,
        ctx: PrefillContext,
        z_pre: torch.Tensor,
        prelude_layers: int,
        spec: RetrofitSpec,
        cand_ids: torch.Tensor | None = None,
        *,
        record_stages: bool = True,
        intermediate_coda: bool = False,
        early_stop_rel_tol: float | None = None,
        early_stop_margin_tol: float | None = None,
    ) -> RecurrenceRunResult:
        """Execute a declared LSA-02U arm starting from shared prelude state `z_pre`."""
        t0 = time.perf_counter()
        a, b = spec.window_start, spec.window_end
        K = spec.stage_budget_k
        m = spec.window_width
        clocks = ClockVector()
        window_layers = 0
        coda_layers_obs = 0
        head_calls_obs = 0
        probe_calls = 0
        scratch_bytes = 0
        stage_states: list[torch.Tensor] = []
        inter_readouts: list[dict[str, Any]] = []
        early_stopped = False
        actual_stages = 0

        if record_stages:
            stage_states.append(z_pre[0, -1, :].detach().cpu().float())

        base_endpoint: torch.Tensor | None = None
        h = z_pre

        if spec.integrator == "baseline" or K == 1:
            h, wv = self.apply_window_once(z_pre, ctx, a, b)
            window_layers += wv
            clocks = clocks.tick_rec(wv)
            actual_stages = 1
            base_endpoint = h
            if record_stages:
                stage_states.append(h[0, -1, :].detach().cpu().float())

        elif spec.granularity == "window":
            if spec.integrator == "naive":
                for j in range(K):
                    h_prev = h
                    h, wv = self.apply_window_once(h, ctx, a, b)
                    window_layers += wv
                    clocks = clocks.tick_rec(wv)
                    actual_stages = j + 1
                    if j == 0:
                        base_endpoint = h
                    if record_stages:
                        stage_states.append(h[0, -1, :].detach().cpu().float())
                    if early_stop_rel_tol is not None and j + 1 < K:
                        rel = float((h[0, -1].float() - h_prev[0, -1].float()).norm() / h_prev[0, -1].float().norm().clamp_min(1e-8))
                        if rel < early_stop_rel_tol:
                            early_stopped = True
                            break
                    if intermediate_coda and j + 1 < K:
                        lg, nc = self.run_coda(h, ctx, b, cand_ids)
                        coda_layers_obs += nc
                        head_calls_obs += 1
                        probe_calls += 1
                        clocks = clocks.tick_obs(1)
                        p_i, m_i, e_i = self._logits_stats(lg)
                        inter_readouts.append({"stage": j + 1, "pred_idx": p_i, "margin": m_i, "entropy": e_i})
                        if early_stop_margin_tol is not None and m_i >= early_stop_margin_tol:
                            early_stopped = True
                            break

            elif spec.integrator in ("euler", "anchored_euler"):
                step_h = 1.0 / float(K)
                for j in range(K):
                    h_prev = h
                    u_h, wv = self.apply_window_once(h, ctx, a, b)
                    window_layers += wv
                    clocks = clocks.tick_rec(wv)
                    if j == 0:
                        # Audit Finding A3: Stage-0 computes U_I(z_pre) for free!
                        base_endpoint = u_h
                        if spec.integrator == "anchored_euler" and spec.reuse_stage0_anchor:
                            scratch_bytes = max(scratch_bytes, int(u_h.numel() * u_h.element_size()))
                    # D_{1/K}[U](h) = h + (1/K)*(U(h) - h)
                    h = (h.float() + step_h * (u_h.float() - h.float())).to(z_pre.dtype)
                    actual_stages = j + 1
                    if record_stages:
                        stage_states.append(h[0, -1, :].detach().cpu().float())
                    if early_stop_rel_tol is not None and j + 1 < K:
                        rel = float((h[0, -1].float() - h_prev[0, -1].float()).norm() / h_prev[0, -1].float().norm().clamp_min(1e-8))
                        if rel < early_stop_rel_tol:
                            early_stopped = True
                            break
                    if intermediate_coda and j + 1 < K:
                        lg, nc = self.run_coda(h, ctx, b, cand_ids)
                        coda_layers_obs += nc
                        head_calls_obs += 1
                        probe_calls += 1
                        clocks = clocks.tick_obs(1)
                        p_i, m_i, e_i = self._logits_stats(lg)
                        inter_readouts.append({"stage": j + 1, "pred_idx": p_i, "margin": m_i, "entropy": e_i})
                        if early_stop_margin_tol is not None and m_i >= early_stop_margin_tol:
                            early_stopped = True
                            break

                if spec.integrator == "anchored_euler":
                    if not spec.reuse_stage0_anchor or base_endpoint is None:
                        base_endpoint, wv = self.apply_window_once(z_pre, ctx, a, b)
                        window_layers += wv
                        clocks = clocks.tick_rec(wv)
                    beta = float(spec.anchor_beta)
                    h = (beta * base_endpoint.float() + (1.0 - beta) * h.float()).to(z_pre.dtype)

            elif spec.integrator == "rk2_midpoint":
                step_h = 1.0 / float(K)
                for j in range(K):
                    u_h, wv1 = self.apply_window_once(h, ctx, a, b)
                    window_layers += wv1
                    clocks = clocks.tick_rec(wv1)
                    if j == 0:
                        base_endpoint = u_h
                    f0 = u_h.float() - h.float()
                    h_mid = (h.float() + 0.5 * step_h * f0).to(z_pre.dtype)
                    u_mid, wv2 = self.apply_window_once(h_mid, ctx, a, b)
                    window_layers += wv2
                    clocks = clocks.tick_rec(wv2)
                    f_mid = u_mid.float() - h_mid.float()
                    h = (h.float() + step_h * f_mid).to(z_pre.dtype)
                    actual_stages = j + 1
                    if record_stages:
                        stage_states.append(h[0, -1, :].detach().cpu().float())

            else:
                raise ValueError(f"unsupported window integrator: {spec.integrator}")

        else:  # granularity == "layer"
            step_h = 1.0 if spec.integrator == "naive" else (1.0 / float(K))
            for layer_idx in range(a, b + 1):
                z_l0 = h
                u_l0: torch.Tensor | None = None
                for j in range(K):
                    u_l = self._call_layer(layer_idx, h, ctx, past_key_values=None, use_cache=False)
                    window_layers += 1
                    clocks = clocks.tick_rec(1)
                    if j == 0:
                        u_l0 = u_l
                        if spec.integrator == "anchored_euler" and spec.reuse_stage0_anchor:
                            scratch_bytes = max(scratch_bytes, int(u_l.numel() * u_l.element_size()))
                    if spec.integrator == "naive":
                        h = u_l
                    else:
                        h = (h.float() + step_h * (u_l.float() - h.float())).to(z_pre.dtype)
                if spec.integrator == "anchored_euler":
                    if not spec.reuse_stage0_anchor or u_l0 is None:
                        u_l0 = self._call_layer(layer_idx, z_l0, ctx, past_key_values=None, use_cache=False)
                        window_layers += 1
                        clocks = clocks.tick_rec(1)
                    beta = float(spec.anchor_beta)
                    h = (beta * u_l0.float() + (1.0 - beta) * h.float()).to(z_pre.dtype)
                if record_stages:
                    stage_states.append(h[0, -1, :].detach().cpu().float())
            actual_stages = K

        final_logits, n_coda = self.run_coda(h, ctx, b, cand_ids)
        pred_idx, margin, ent = self._logits_stats(final_logits)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        ledger = InferenceResourceLedger(
            prelude_layers=prelude_layers,
            window_layers=window_layers,
            coda_layers=n_coda + coda_layers_obs,
            head_calls=1 + head_calls_obs,
            probe_calls=probe_calls,
            scratch_bytes=scratch_bytes,
            wall_ms=wall_ms,
        )
        return RecurrenceRunResult(
            spec=spec,
            cand_logits=final_logits,
            pred_idx=pred_idx,
            margin=margin,
            entropy=ent,
            actual_stages=actual_stages,
            clocks=clocks,
            ledger=ledger,
            stage_states_last=stage_states,
            base_endpoint_last=None if base_endpoint is None else base_endpoint[0, -1, :].detach().cpu().float(),
            final_endpoint_last=h[0, -1, :].detach().cpu().float(),
            intermediate_readouts=inter_readouts,
            early_stopped=early_stopped,
        )

    @torch.no_grad()
    def run_arm(
        self,
        input_ids: torch.Tensor,
        spec: RetrofitSpec,
        cand_ids: torch.Tensor | None = None,
        *,
        record_stages: bool = True,
        intermediate_coda: bool = False,
        early_stop_rel_tol: float | None = None,
        early_stop_margin_tol: float | None = None,
    ) -> RecurrenceRunResult:
        ctx = self.prepare_prefill(input_ids)
        z_pre, n_pre = self.run_prelude(ctx, spec.window_start)
        return self.run_arm_from_prelude(
            ctx,
            z_pre,
            n_pre,
            spec,
            cand_ids,
            record_stages=record_stages,
            intermediate_coda=intermediate_coda,
            early_stop_rel_tol=early_stop_rel_tol,
            early_stop_margin_tol=early_stop_margin_tol,
        )

    @torch.no_grad()
    def verify_k1_parity(
        self,
        input_ids: torch.Tensor,
        window_start: int,
        window_end: int,
        cand_ids: torch.Tensor | None = None,
        atol: float = 1e-4,
    ) -> dict[str, Any]:
        """Qualify K=1 parity against native model forward AND deterministic double replay."""
        native_out = self.model(input_ids=input_ids, use_cache=False)
        native_last = native_out.logits[0, -1, :].detach().cpu().float()
        if cand_ids is not None:
            native_last = native_last.index_select(0, cand_ids.detach().cpu())

        spec = RetrofitSpec(window_start, window_end, stage_budget_k=1, granularity="window", integrator="baseline")
        r1 = self.run_arm(input_ids, spec, cand_ids)
        r2 = self.run_arm(input_ids, spec, cand_ids)

        max_native_diff = float((r1.cand_logits - native_last).abs().max().item())
        max_replay_diff = float((r1.cand_logits - r2.cand_logits).abs().max().item())
        native_pred = int(native_last.argmax().item())
        passed = (
            max_native_diff <= atol
            and max_replay_diff == 0.0
            and r1.pred_idx == native_pred
            and r2.pred_idx == native_pred
            and r1.ledger.total_layer_visits == self.n_layers
        )
        return {
            "passed": passed,
            "atol": atol,
            "max_native_abs_diff": max_native_diff,
            "max_replay_abs_diff": max_replay_diff,
            "native_pred": native_pred,
            "wrapper_pred_run1": r1.pred_idx,
            "wrapper_pred_run2": r2.pred_idx,
            "actual_total_layer_visits": r1.ledger.total_layer_visits,
            "expected_layers": self.n_layers,
        }


# ============================================================================
# Separate Autoregressive KV-Cache Transaction Validator (Prefill != Generation)
# ============================================================================

def _clone_kv_cache(cache: Any) -> Any:
    """Deep-clone a transformers DynamicCache (handles both .layers and .key_cache APIs)."""
    if cache is None:
        return None
    cloned = DynamicCache()
    if hasattr(cache, "layers") and cache.layers is not None:
        for layer_idx, layer_cache in enumerate(cache.layers):
            if hasattr(layer_cache, "keys") and layer_cache.keys is not None:
                cloned.update(layer_cache.keys.clone(), layer_cache.values.clone(), layer_idx)
    elif hasattr(cache, "key_cache"):
        for layer_idx, (k, v) in enumerate(zip(cache.key_cache, cache.value_cache)):
            cloned.update(k.clone(), v.clone(), layer_idx)
    return cloned


@torch.no_grad()
def generate_with_kv_transactions(
    wrapper: FrozenRecurrenceWrapper,
    input_ids: torch.Tensor,
    spec: RetrofitSpec,
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    """Greedy autoregressive generation with explicit KV-cache transaction semantics.

    Supported ``spec.cache_semantics``:
      - ``kv_snapshot_restore``: snapshot KV cache before window [a, b]; each recurrence
        stage runs against an isolated snapshot clone so earlier stages never pollute KV,
        and ONLY the final stage's K/V tensors are committed to the persistent cache.
      - ``kv_first_commit``: stage 0 commits K/V once; subsequent stages read from the
        stage-0 KV snapshot without appending duplicate tokens.
    """
    if spec.cache_semantics not in ("kv_snapshot_restore", "kv_first_commit"):
        raise ValueError(f"generation requires explicit KV transaction policy, got {spec.cache_semantics}")
    if DynamicCache is None:
        raise RuntimeError("transformers DynamicCache unavailable")

    a, b = spec.window_start, spec.window_end
    K = spec.stage_budget_k
    past_kv = DynamicCache()
    generated: list[int] = []
    step_logits: list[torch.Tensor] = []
    cur_ids = input_ids
    total_layer_visits = 0
    kv_snapshots_taken = 0

    for _step in range(max_new_tokens):
        inputs_embeds = wrapper.core.embed_tokens(cur_ids)
        pos_ids, cache_pos, mask_map, pos_emb = wrapper._build_masks_and_rope(
            inputs_embeds, attention_mask=None, past_key_values=past_kv
        )
        ctx = PrefillContext(
            input_ids=cur_ids,
            position_ids=pos_ids,
            cache_position=cache_pos,
            causal_mask_mapping=mask_map,
            position_embeddings=pos_emb,
            embed_hidden=inputs_embeds,
        )
        # Prelude (commits prelude layers' KV into persistent past_kv)
        h = inputs_embeds
        for idx in range(a):
            h = wrapper._call_layer(idx, h, ctx, past_key_values=past_kv, use_cache=True)
            total_layer_visits += 1

        # Transactional window execution
        if spec.integrator == "baseline" or K == 1:
            for idx in range(a, b + 1):
                h = wrapper._call_layer(idx, h, ctx, past_key_values=past_kv, use_cache=True)
                total_layer_visits += 1
        else:
            pre_window_kv = _clone_kv_cache(past_kv)
            kv_snapshots_taken += 1
            step_h = 1.0 if spec.integrator == "naive" else (1.0 / float(K))
            base_end: torch.Tensor | None = None
            committed_kv: Any = None
            for j in range(K):
                stage_kv = _clone_kv_cache(pre_window_kv) if spec.cache_semantics == "kv_snapshot_restore" else (
                    past_kv if j == 0 else _clone_kv_cache(committed_kv)
                )
                kv_snapshots_taken += 1
                u_h = h
                use_c = True if (spec.cache_semantics == "kv_snapshot_restore" or j == 0) else False
                for idx in range(a, b + 1):
                    u_h = wrapper._call_layer(idx, u_h, ctx, past_key_values=stage_kv if use_c else None, use_cache=use_c)
                    total_layer_visits += 1
                if j == 0:
                    base_end = u_h
                    if spec.cache_semantics == "kv_first_commit":
                        committed_kv = stage_kv
                if spec.integrator == "naive":
                    h = u_h
                else:
                    h = (h.float() + step_h * (u_h.float() - h.float())).to(inputs_embeds.dtype)
                if spec.cache_semantics == "kv_snapshot_restore" and j == K - 1:
                    committed_kv = stage_kv
            if spec.integrator == "anchored_euler" and base_end is not None:
                beta = float(spec.anchor_beta)
                h = (beta * base_end.float() + (1.0 - beta) * h.float()).to(inputs_embeds.dtype)
            past_kv = committed_kv

        # Coda (commits coda layers' KV into persistent past_kv)
        for idx in range(b + 1, wrapper.n_layers):
            h = wrapper._call_layer(idx, h, ctx, past_key_values=past_kv, use_cache=True)
            total_layer_visits += 1

        normed_last = wrapper.core.norm(h[:, -1, :])
        logits_full = wrapper.apply_lm_head_candidates(normed_last, None)[0].detach().cpu().float()
        next_tok = int(logits_full.argmax().item())
        generated.append(next_tok)
        step_logits.append(logits_full)
        cur_ids = torch.tensor([[next_tok]], dtype=torch.long, device=input_ids.device)

    expected_kv_len = int(input_ids.shape[1] + max_new_tokens - 1)
    actual_kv_len = int(past_kv.get_seq_length())
    return {
        "generated_tokens": generated,
        "step_logits": step_logits,
        "expected_kv_seq_len": expected_kv_len,
        "actual_kv_seq_len": actual_kv_len,
        "kv_length_exact": actual_kv_len == expected_kv_len,
        "total_layer_visits": total_layer_visits,
        "kv_snapshots_taken": kv_snapshots_taken,
        "cache_semantics": spec.cache_semantics,
    }
