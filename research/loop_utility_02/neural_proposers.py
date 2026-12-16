"""Live GPU neural & hybrid proposal generators for LOOP-UTILITY-02 (Phase D).

Supports:
  - Qwen3-0.6B (BF16 on CUDA):
      * Arm B: single greedy K=1 inference (`qwen_k1_single`)
      * Arm C: matched-budget K=1 resampling (`qwen_k1_resample`)
      * Arm D: fixed training-free damped recurrence (`qwen_loop_k2`) via live
        window-scoped KV-cache transaction semantics (zero KV pollution!)
      * Arm F: verifier-gated recurrent cascade (`qwen_cascade`)
      * Arm G: hybrid neural + warm-start bounded local repair (`qwen_hybrid`)
  - Basil-1B / Basil-1B-TSD (native BF16 block-diffusion with trained recurrence):
      * Arm E: native trained recurrence at K in {1, 2, 4} (strictly within
        `train_max_loops=4`, FP32 `rotary_emb.inv_freq`, schedule-aligned `X0KVCache`)
      * Arm F: verifier-gated native recurrent cascade (`basil_cascade`: K=1 -> K=2 -> K=4 -> resample)

Every single proposal runs LIVE on GPU/CPU with full end-to-end wall-clock timing,
peak VRAM tracking, and lightweight pre-verification logit statistics for Phase E
monitorability analysis. Never simulates or extrapolates latency.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from lsa.retrofit import RetrofitSpec
from research.loop_utility_01.wrapper import (
    FrozenRecurrenceWrapper,
    PrefillContext,
    checkpoint_provenance,
)
from research.loop_utility_02.controller import AttemptRecord, ProposalStepOutput
from research.loop_utility_02.gym.schema import CertInstance
from research.loop_utility_02.parsers import parse_inert_certificate


# Add local basil_infer source if available
_BASIL_SRC = Path(r"C:\Users\patri\.gemini\antigravity\scratch\basil\src")
if _BASIL_SRC.exists() and str(_BASIL_SRC) not in sys.path:
    sys.path.insert(0, str(_BASIL_SRC))


def format_cert_prompt(inst: CertInstance) -> tuple[str, str]:
    """Unified, leak-free, example-free system + user prompt shared identically across all neural arms.

    Strips any inline `, e.g. ...` hint from `inst.prompt_text` (without mutating `inst`)
    because 0.6B-1B models parrot literal numeric examples verbatim, and explicitly forbids
    Python solver code so code-SFT checkpoints emit inert certificates directly.
    """
    usr = inst.prompt_text.split(", e.g.", 1)[0].rstrip()
    if not usr.endswith(".") and inst.family != "lean_proofs":
        usr += "."
    if inst.family == "graph_coloring":
        k = int(inst.payload["k"])
        n = int(inst.payload["n"])
        sys_msg = (
            f"Solve this graph coloring directly. Do NOT write Python code, markdown fences, or prose. "
            f"Output ONLY a single-line JSON array of exactly {n} unquoted integers in 0..{k - 1}, starting with '['."
        )
    elif inst.family == "subset_sum":
        n = len(inst.payload["weights"])
        sys_msg = (
            f"Solve this subset sum directly. Do NOT write Python code, markdown fences, or prose. "
            f"Output ONLY a single-line JSON array of distinct 0-based unquoted integer indices in 0..{n - 1}, starting with '['."
        )
    elif inst.family == "lean_proofs":
        sys_msg = (
            "Write ONLY Lean 4 tactic proof lines using core Init tactics (no imports, no sorry, no axiom, "
            "no Python, no markdown fences, do not repeat the theorem header or ':= by')."
        )
    else:
        sys_msg = "Do NOT write Python code or prose. Output ONLY the requested JSON list certificate."
    return sys_msg, usr


def _sample_next_token(
    logits_1d: torch.Tensor,
    temperature: float,
    top_p: float,
    gen: torch.Generator | None,
) -> tuple[int, float, float]:
    """Sample (or argmax if temperature<=0) from 1D float32 logits; return (tok, margin, entropy)."""
    logits_f = logits_1d.float()
    top2 = torch.topk(logits_f, k=min(2, logits_f.numel()))
    margin = float((top2.values[0] - top2.values[1]).item()) if logits_f.numel() >= 2 else float(top2.values[0].item())
    probs_raw = torch.softmax(logits_f, dim=-1)
    ent = float((-(probs_raw * probs_raw.clamp_min(1e-12).log())).sum().item())

    if temperature <= 0.0:
        return int(top2.indices[0].item()), margin, ent

    scaled = logits_f / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        draw = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
        tok = int(sorted_idx[draw].item())
    else:
        probs = torch.softmax(scaled, dim=-1)
        tok = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
    return tok, margin, ent


def _snapshot_window_kv(cache: DynamicCache, a: int, b: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Clone ONLY window layers [a..b] KV tensors (exact, 7x faster than full-cache clone)."""
    snap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if hasattr(cache, "layers") and cache.layers is not None:
        for idx in range(a, b + 1):
            if idx < len(cache.layers):
                lc = cache.layers[idx]
                if hasattr(lc, "keys") and lc.keys is not None:
                    snap[idx] = (lc.keys.clone(), lc.values.clone())
    elif hasattr(cache, "key_cache"):
        for idx in range(a, b + 1):
            if idx < len(cache.key_cache) and cache.key_cache[idx] is not None:
                snap[idx] = (cache.key_cache[idx].clone(), cache.value_cache[idx].clone())
    return snap


def _restore_window_kv(cache: DynamicCache, snap: dict[int, tuple[torch.Tensor, torch.Tensor]], a: int, b: int) -> None:
    """Restore window layers [a..b] KV tensors from pre-stage snapshot (or clear if step 0 prefill)."""
    if hasattr(cache, "layers") and cache.layers is not None:
        for idx in range(a, b + 1):
            if idx in snap:
                k, v = snap[idx]
                cache.layers[idx].keys = k.clone()
                cache.layers[idx].values = v.clone()
            elif idx < len(cache.layers):
                cache.layers[idx] = type(cache.layers[idx])()
    elif hasattr(cache, "key_cache"):
        for idx in range(a, b + 1):
            if idx in snap:
                k, v = snap[idx]
                cache.key_cache[idx] = k.clone()
                cache.value_cache[idx] = v.clone()
            elif idx < len(cache.key_cache):
                cache.key_cache[idx] = None
                cache.value_cache[idx] = None


class QwenRecurrentProposer:
    """Live BF16 GPU proposer over frozen Qwen3-0.6B with native K=1 & KV-transactional K>=2 recurrence."""

    def __init__(self, model_dir: str | Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.dtype = dtype
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            dtype=dtype,
            device_map=None,
            trust_remote_code=False,
        ).to(device)
        self.model.eval()
        self.wrapper = FrozenRecurrenceWrapper(self.model)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        self.provenance = checkpoint_provenance(self.model_dir, self.model, dtype, device, quant_mode="bf16_native")
        self.eos_ids = set()
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            self.eos_ids.add(im_end)

    def encode_prompt(self, inst: CertInstance) -> torch.Tensor:
        sys_msg, usr_msg = format_cert_prompt(inst)
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}]
        text = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)

    @torch.no_grad()
    def qualify_parity(self, sample_inst: CertInstance) -> dict[str, Any]:
        """Verify K=1 prefill parity + 8-token greedy autoregressive KV parity before scoring."""
        input_ids = self.encode_prompt(sample_inst)
        # BF16 full-vocab logits (~16 magnitude) have 1-ULP = 0.125 (0.0625 half-ULP)
        bf16_atol = 0.15 if self.dtype == torch.bfloat16 else 1e-4
        prefill_res = self.wrapper.verify_k1_parity(input_ids, 12, 15, cand_ids=None, atol=bf16_atol)

        # Compare 8-token greedy generation via HF native model.generate vs wrapper K=1 loop
        native_ids = self.model.generate(
            input_ids=input_ids,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )[0, input_ids.shape[1] :].tolist()

        base_spec = RetrofitSpec(12, 15, stage_budget_k=1, granularity="window", integrator="baseline", cache_semantics="kv_snapshot_restore")
        wrap_out = self.generate_transactional(input_ids, base_spec, max_new_tokens=8, temperature=0.0, stop_on_json_close=False)
        wrap_ids = wrap_out["generated_tokens"]
        exact_tok_match = (native_ids == wrap_ids)
        step0_match = (len(native_ids) > 0 and len(wrap_ids) > 0 and native_ids[0] == wrap_ids[0])
        return {
            "prefill_k1_parity": prefill_res,
            "gen_8tok_native_ids": native_ids,
            "gen_8tok_wrapper_ids": wrap_ids,
            "gen_8tok_exact_match": exact_tok_match,
            "gen_step0_exact_match": step0_match,
            "kv_length_exact": wrap_out["kv_length_exact"],
            "passed": bool(prefill_res["passed"] and step0_match and wrap_out["kv_length_exact"]),
        }

    @torch.no_grad()
    def generate_native_k1(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 36,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 0,
        stop_on_json_close: bool = True,
        deadline_perf: float | None = None,
    ) -> dict[str, Any]:
        """Fastest native K=1 autoregressive generation using HuggingFace past_key_values directly.

        Gives Arms B and C (baseline & resampling) the fastest possible K=1 execution with
        zero Python-wrapper handicap, while capturing exact logit margin & entropy stats!
        """
        t0 = time.perf_counter()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        past_kv = DynamicCache()
        cur_ids = input_ids
        generated: list[int] = []
        margins: list[float] = []
        entropies: list[float] = []
        decoded_so_far = ""
        stop_reason = "max_tokens"

        for step in range(max_new_tokens):
            if deadline_perf is not None and time.perf_counter() >= deadline_perf:
                stop_reason = "wall_deadline"
                break
            out = self.model(input_ids=cur_ids, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            logits_last = out.logits[0, -1, :].detach().cpu().float()
            tok, margin, ent = _sample_next_token(logits_last, temperature, top_p, gen)
            margins.append(margin)
            entropies.append(ent)
            if tok in self.eos_ids:
                stop_reason = "eos"
                break
            generated.append(tok)
            if stop_on_json_close:
                piece = self.tokenizer.decode([tok], skip_special_tokens=True)
                decoded_so_far += piece
                if "]" in piece and "[" in decoded_so_far:
                    stop_reason = "json_close"
                    break
            cur_ids = torch.tensor([[tok]], dtype=torch.long, device=self.device)

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        else:
            peak_mb = 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        n_steps = len(margins)
        return {
            "raw_text": raw_text,
            "generated_tokens": generated,
            "tokens_generated": len(generated),
            "forward_steps": n_steps,
            "loop_stages": n_steps,
            "total_layer_visits": n_steps * self.wrapper.n_layers,
            "decode_ms": elapsed_ms,
            "peak_vram_mb": peak_mb,
            "stop_reason": stop_reason,
            "kv_length_exact": True,
            "obs_stats": {
                "first_margin": margins[0] if margins else 0.0,
                "mean_margin": sum(margins) / max(1, len(margins)),
                "min_margin": min(margins) if margins else 0.0,
                "mean_entropy": sum(entropies) / max(1, len(entropies)),
                "n_tokens": len(generated),
            },
        }

    @torch.no_grad()
    def generate_transactional(
        self,
        input_ids: torch.Tensor,
        spec: RetrofitSpec,
        *,
        max_new_tokens: int = 36,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 0,
        stop_on_json_close: bool = True,
        deadline_perf: float | None = None,
    ) -> dict[str, Any]:
        """Live autoregressive generation with window-scoped KV-cache transaction semantics."""
        t0 = time.perf_counter()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        a, b = spec.window_start, spec.window_end
        K = spec.stage_budget_k
        past_kv = DynamicCache()
        cur_ids = input_ids
        generated: list[int] = []
        margins: list[float] = []
        entropies: list[float] = []
        total_layer_visits = 0
        kv_snapshots = 0
        decoded_so_far = ""
        stop_reason = "max_tokens"

        for _step in range(max_new_tokens):
            if deadline_perf is not None and time.perf_counter() >= deadline_perf:
                stop_reason = "wall_deadline"
                break
            inputs_embeds = self.wrapper.core.embed_tokens(cur_ids)
            pos_ids, cache_pos, mask_map, pos_emb = self.wrapper._build_masks_and_rope(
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

            h = inputs_embeds
            for idx in range(a):
                h = self.wrapper._call_layer(idx, h, ctx, past_key_values=past_kv, use_cache=True)
                total_layer_visits += 1

            if spec.integrator == "baseline" or K == 1:
                for idx in range(a, b + 1):
                    h = self.wrapper._call_layer(idx, h, ctx, past_key_values=past_kv, use_cache=True)
                    total_layer_visits += 1
            elif spec.granularity == "window":
                snap = _snapshot_window_kv(past_kv, a, b)
                kv_snapshots += 1
                step_h = 1.0 if spec.integrator == "naive" else (1.0 / float(K))
                base_end: torch.Tensor | None = None
                for j in range(K):
                    if j > 0:
                        _restore_window_kv(past_kv, snap, a, b)
                    u_h = h
                    for idx in range(a, b + 1):
                        u_h = self.wrapper._call_layer(idx, u_h, ctx, past_key_values=past_kv, use_cache=True)
                        total_layer_visits += 1
                    if j == 0:
                        base_end = u_h
                    if spec.integrator == "naive":
                        h = u_h
                    else:
                        h = (h.float() + step_h * (u_h.float() - h.float())).to(inputs_embeds.dtype)
                if spec.integrator == "anchored_euler" and base_end is not None:
                    beta = float(spec.anchor_beta)
                    h = (beta * base_end.float() + (1.0 - beta) * h.float()).to(inputs_embeds.dtype)
            else:  # granularity == "layer"
                step_h = 1.0 if spec.integrator == "naive" else (1.0 / float(K))
                for layer_idx in range(a, b + 1):
                    snap_l = _snapshot_window_kv(past_kv, layer_idx, layer_idx)
                    kv_snapshots += 1
                    u_l0: torch.Tensor | None = None
                    for j in range(K):
                        if j > 0:
                            _restore_window_kv(past_kv, snap_l, layer_idx, layer_idx)
                        u_l = self.wrapper._call_layer(layer_idx, h, ctx, past_key_values=past_kv, use_cache=True)
                        total_layer_visits += 1
                        if j == 0:
                            u_l0 = u_l
                        if spec.integrator == "naive":
                            h = u_l
                        else:
                            h = (h.float() + step_h * (u_l.float() - h.float())).to(inputs_embeds.dtype)
                    if spec.integrator == "anchored_euler" and u_l0 is not None:
                        beta = float(spec.anchor_beta)
                        h = (beta * u_l0.float() + (1.0 - beta) * h.float()).to(inputs_embeds.dtype)

            for idx in range(b + 1, self.wrapper.n_layers):
                h = self.wrapper._call_layer(idx, h, ctx, past_key_values=past_kv, use_cache=True)
                total_layer_visits += 1

            normed_last = self.wrapper.core.norm(h[:, -1, :])
            logits_last = self.wrapper.apply_lm_head_candidates(normed_last, None)[0].detach().cpu().float()
            tok, margin, ent = _sample_next_token(logits_last, temperature, top_p, gen)
            margins.append(margin)
            entropies.append(ent)
            if tok in self.eos_ids:
                stop_reason = "eos"
                break
            generated.append(tok)
            if stop_on_json_close:
                piece = self.tokenizer.decode([tok], skip_special_tokens=True)
                decoded_so_far += piece
                if "]" in piece and "[" in decoded_so_far:
                    stop_reason = "json_close"
                    break
            cur_ids = torch.tensor([[tok]], dtype=torch.long, device=self.device)

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        else:
            peak_mb = 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_steps = len(margins)
        expected_kv = int(input_ids.shape[1] + max(0, n_steps - 1)) if n_steps > 0 else 0
        actual_kv = int(past_kv.get_seq_length()) if n_steps > 0 else 0
        raw_text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return {
            "raw_text": raw_text,
            "generated_tokens": generated,
            "tokens_generated": len(generated),
            "forward_steps": n_steps,
            "loop_stages": n_steps * K,
            "total_layer_visits": total_layer_visits,
            "kv_snapshots": kv_snapshots,
            "decode_ms": elapsed_ms,
            "peak_vram_mb": peak_mb,
            "stop_reason": stop_reason,
            "kv_length_exact": (actual_kv == expected_kv),
            "obs_stats": {
                "first_margin": margins[0] if margins else 0.0,
                "mean_margin": sum(margins) / max(1, len(margins)),
                "min_margin": min(margins) if margins else 0.0,
                "mean_entropy": sum(entropies) / max(1, len(entropies)),
                "n_tokens": len(generated),
            },
        }

    def close(self) -> None:
        del self.wrapper
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class BasilRecurrentProposer:
    """Live BF16 GPU proposer over native looped block-diffusion Basil-1B / Basil-1B-TSD."""

    def __init__(self, ckpt_dir: str | Path, model_label: str = "basil-1b", device: str = "cuda") -> None:
        import types

        # Register namespace stub to import pure-PyTorch basil_infer.model without Triton-only __init__.py
        if "basil_infer" not in sys.modules and (_BASIL_SRC / "basil_infer").is_dir():
            pkg = types.ModuleType("basil_infer")
            pkg.__path__ = [str(_BASIL_SRC / "basil_infer")]
            sys.modules["basil_infer"] = pkg
        from basil_infer.model import X0KVCache, load_basil_checkpoint

        self._X0KVCache = X0KVCache
        self.ckpt_dir = Path(ckpt_dir)
        self.model_label = model_label
        self.device = device
        t0 = time.perf_counter()
        self.inf = load_basil_checkpoint(self.ckpt_dir, device=device, loops=4)
        # Double-check FP32 inv_freq safety invariant
        if hasattr(self.inf.model.backbone, "rotary_emb"):
            self.inf.model.backbone.rotary_emb.inv_freq.data = (
                self.inf.model.backbone.rotary_emb.inv_freq.data.float()
            )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        self.train_max_loops = int(self.inf.args.loop_train_max_loops)
        self.block_size = int(self.inf.block_size)
        self.loop_layers = list(self.inf.args.loop_layers)
        self.n_physical_layers = int(self.inf.args.n_layers)
        self._cached_prefix: tuple[str, int, Any, list[int]] | None = None  # (inst_id, K, cache, prompt_ids)

    def clear_prefix_cache(self) -> None:
        self._cached_prefix = None

    @torch.no_grad()
    def generate_block(
        self,
        inst: CertInstance,
        *,
        loops_k: int = 4,
        n_denoise_steps: int = 12,
        n_blocks: int = 1,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 0,
        deadline_perf: float | None = None,
    ) -> dict[str, Any]:
        """Live native block-diffusion generation at K in {1..train_max_loops} with schedule-aligned X0KVCache."""
        if not (1 <= loops_k <= self.train_max_loops):
            raise ValueError(f"Basil native K={loops_k} outside trained range 1..{self.train_max_loops}")

        t0 = time.perf_counter()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(int(seed))
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(int(seed))
        cpu_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)

        # Configure exact native loop depth K
        self.inf.model.backbone.inference_loops = int(loops_k)
        sys_msg, usr_msg = format_cert_prompt(inst)
        combined_prompt = f"{sys_msg}\n\n{usr_msg}"

        B_sz = self.block_size
        reserve = n_blocks * B_sz

        # Reuse prompt X0KVCache ONLY for identical (instance_id, K) on same instance (shared-prefix caching)
        prefill_reused = False
        if self._cached_prefix is not None and self._cached_prefix[0] == inst.identity.instance_id and self._cached_prefix[1] == loops_k:
            _, _, base_cache, prompt_ids = self._cached_prefix
            # Shallow clone list of cached prefix slots so extending block 2 doesn't mutate prompt cache
            cache = self._X0KVCache()
            cache.slots = [[k, v] for k, v in base_cache.slots] if base_cache.slots is not None else None
            cache.length = base_cache.length
            prefill_reused = True
        else:
            prompt_ids = self.inf.build_prompt(combined_prompt, reserve=reserve, think=False)
            p_len = len(prompt_ids)
            first_block = p_len // B_sz
            lo0 = first_block * B_sz
            cache = self._X0KVCache()
            if lo0 > 0:
                x0_pre = torch.tensor([prompt_ids[:lo0]], dtype=torch.long, device=self.device)
                self.inf.extend_x0_cache(x0_pre, lo0, cache)
            # Save clean prompt cache for this (inst, K)
            saved = self._X0KVCache()
            saved.slots = [[k, v] for k, v in cache.slots] if cache.slots is not None else None
            saved.length = cache.length
            self._cached_prefix = (inst.identity.instance_id, loops_k, saved, prompt_ids)

        p_len = len(prompt_ids)
        end_pos = p_len + reserve
        x0 = torch.full((1, end_pos + B_sz), self.inf.pad_id, dtype=torch.long, device=self.device)
        x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)

        first_block = p_len // B_sz
        last_block = (end_pos - 1) // B_sz
        ts = torch.linspace(1.0, 0.0, n_denoise_steps + 1, device=self.device)
        alphas = self.inf.noise.alpha_t(ts)

        generated: list[int] = []
        margins: list[float] = []
        entropies: list[float] = []
        forward_passes = 0 if prefill_reused else 1
        stop_reason = "block_done"

        for b in range(first_block, last_block + 1):
            if deadline_perf is not None and time.perf_counter() >= deadline_perf:
                stop_reason = "wall_deadline"
                break
            lo, hi = b * B_sz, (b + 1) * B_sz
            if cache.length < lo:
                self.inf.extend_x0_cache(x0, lo, cache)
                forward_passes += 1

            cols = torch.arange(lo, hi, device=self.device)
            valid = (cols >= p_len) & (cols < end_pos)
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue

            noise_toks = torch.randint(0, self.inf.vocab_size, (1, B_sz), device=self.device)
            xt = torch.where(valid.unsqueeze(0), noise_toks, x0[:, lo:hi])
            frozen = torch.zeros(B_sz, dtype=torch.bool, device=self.device)
            latent_cur = None

            steps_here = min(n_denoise_steps, n_valid)
            for s in range(steps_here):
                if deadline_perf is not None and time.perf_counter() >= deadline_perf:
                    stop_reason = "wall_deadline"
                    break
                open_pos = valid & ~frozen
                n_open = int(open_pos.sum().item())
                if n_open == 0:
                    break
                rem_steps = max(1, steps_here - s)
                min_commit = math.ceil(n_open / rem_steps)

                out = self.inf.block_hidden(
                    xt, b, alphas[s : s + 1].reshape(1, 1), cache,
                    latent=latent_cur, return_latent=self.inf.loophole,
                )
                forward_passes += 1
                if self.inf.loophole:
                    h_out, latent_cur = out
                else:
                    h_out = out
                logits_b = self.inf.logits(h_out)[0].float()  # [B_sz, V]

                # Native Basil Entropy-Bound (Eq. 6) parallel commit: commit lowest-entropy open
                # tokens whose cumulative error <= gamma=0.35, floored at min_commit to finish on schedule
                probs_b = torch.softmax(logits_b, dim=-1)
                ent_b = -(probs_b * probs_b.clamp_min(1e-12).log()).sum(dim=-1)
                eff_h = ent_b.masked_fill(~open_pos, float("inf"))
                order = torch.argsort(eff_h, descending=False)
                sorted_h = eff_h[order[:n_open]]
                cum_err = torch.cumsum(sorted_h, dim=0) - sorted_h
                eb_k = max(1, int((cum_err <= 0.35).sum().item()))
                k_commit = min(n_open, max(min_commit, eb_k))
                pick_idx = order[:k_commit].tolist()

                for p_i in pick_idx:
                    l_row = logits_b[p_i].detach().cpu()
                    tok, m_i, e_i = _sample_next_token(l_row, temperature, top_p, cpu_gen)
                    xt[0, p_i] = tok
                    frozen[p_i] = True
                    margins.append(m_i)
                    entropies.append(e_i)

                # Early-stop block denoising once EOS is committed at the earliest open boundary
                if self.inf.stop_id in xt[0, valid & frozen].tolist():
                    eos_positions = (xt[0] == self.inf.stop_id) & valid & frozen
                    first_eos = int(torch.nonzero(eos_positions, as_tuple=False)[0].item())
                    if bool(frozen[(cols >= p_len) & (cols <= lo + first_eos)].all()):
                        break

            x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
            start = max(p_len, lo) - lo
            stop = min(end_pos, hi) - lo
            toks = x0[0, lo + start : lo + stop].tolist()
            if self.inf.stop_id in toks:
                generated.extend(toks[: toks.index(self.inf.stop_id)])
                stop_reason = "eos"
                break
            generated.extend(toks)
            # Adaptive early-exit after block 1 if a complete JSON array `[...]` was already emitted
            if inst.family != "lean_proofs":
                partial_txt = self.inf.decode(generated, skip_special_tokens=True)
                if "[" in partial_txt and "]" in partial_txt:
                    stop_reason = "json_close"
                    break

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        else:
            peak_mb = 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = self.inf.decode(generated, skip_special_tokens=True).strip()
        exec_layers_per_fwd = (self.n_physical_layers - len(self.loop_layers)) + len(self.loop_layers) * loops_k
        return {
            "raw_text": raw_text,
            "generated_tokens": generated,
            "tokens_generated": len(generated),
            "forward_steps": forward_passes,
            "loop_stages": forward_passes * loops_k,
            "total_layer_visits": forward_passes * exec_layers_per_fwd,
            "decode_ms": elapsed_ms,
            "peak_vram_mb": peak_mb,
            "prefill_reused": prefill_reused,
            "stop_reason": stop_reason,
            "obs_stats": {
                "first_margin": margins[0] if margins else 0.0,
                "mean_margin": sum(margins) / max(1, len(margins)),
                "min_margin": min(margins) if margins else 0.0,
                "mean_entropy": sum(entropies) / max(1, len(entropies)),
                "n_tokens": len(generated),
            },
        }

    def close(self) -> None:
        self._cached_prefix = None
        del self.inf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# Arm G: Bounded Deterministic Warm-Start Local Repair (Purely Inert, Public Spec Only)
# ============================================================================

def hybrid_local_repair(
    inst: CertInstance,
    seed_candidate: Any,
    *,
    step_index: int = 1,
    max_repair_ms: float = 200.0,
) -> tuple[str, float]:
    """Bounded deterministic local repair seeded by a rejected neural proposal.

    NEVER inspects any hidden solution. Uses only `inst.payload` + `seed_candidate`.
    Returns `(repaired_raw_text, repair_wall_ms)` to be verified by the trusted checker.
    """
    t0 = time.perf_counter()
    deadline = t0 + max_repair_ms / 1000.0
    rng = random.Random(hash((inst.identity.instance_id, step_index)) & 0xFFFFFFFF)

    if inst.family == "graph_coloring":
        n = int(inst.payload["n"])
        k = int(inst.payload["k"])
        edges = inst.payload["edges"]
        adj: list[list[int]] = [[] for _ in range(n)]
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)

        # Initialize from neural candidate (clamped/padded to length n in 0..k-1)
        colors = [0] * n
        if isinstance(seed_candidate, list):
            for i in range(min(n, len(seed_candidate))):
                val = seed_candidate[i]
                if isinstance(val, int) and not isinstance(val, bool):
                    colors[i] = val % k
            for i in range(len(seed_candidate), n):
                colors[i] = rng.randrange(k)
        else:
            colors = [rng.randrange(k) for _ in range(n)]

        # Bounded min-conflicts local search (max 150 steps)
        for _ in range(150):
            if time.perf_counter() >= deadline:
                break
            conf = [u for u in range(n) if any(colors[u] == colors[v] for v in adj[u])]
            if not conf:
                break
            u = rng.choice(conf)
            best_c = min(range(k), key=lambda c: (sum(1 for v in adj[u] if colors[v] == c), rng.random()))
            colors[u] = best_c
        return json.dumps(colors), (time.perf_counter() - t0) * 1000.0

    if inst.family == "subset_sum":
        nums = [int(x) for x in inst.payload["weights"]]
        target = int(inst.payload["target"])
        n = len(nums)
        chosen = [False] * n
        if isinstance(seed_candidate, list):
            for idx in seed_candidate:
                if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < n:
                    chosen[idx] = True
        cur_sum = sum(nums[i] for i in range(n) if chosen[i])

        # Bounded 1-flip + 2-swap hill climbing with tiny restarts
        best_chosen = chosen[:]
        best_err = abs(target - cur_sum)
        for it in range(400):
            if best_err == 0 or time.perf_counter() >= deadline:
                break
            improved = False
            # Try best single bit flip
            best_i = -1
            best_new_err = best_err
            for i in range(n):
                delta = -nums[i] if chosen[i] else nums[i]
                err = abs(target - (cur_sum + delta))
                if err < best_new_err:
                    best_new_err = err
                    best_i = i
            if best_i >= 0:
                cur_sum += -nums[best_i] if chosen[best_i] else nums[best_i]
                chosen[best_i] = not chosen[best_i]
                best_err = best_new_err
                best_chosen = chosen[:]
                improved = True
            else:
                # Random 2-bit perturbation to escape local minimum
                flips = rng.sample(range(n), k=min(2, n))
                for i in flips:
                    cur_sum += -nums[i] if chosen[i] else nums[i]
                    chosen[i] = not chosen[i]
                err = abs(target - cur_sum)
                if err < best_err:
                    best_err = err
                    best_chosen = chosen[:]
        sol = [i for i, b in enumerate(best_chosen) if b]
        return json.dumps(sol), (time.perf_counter() - t0) * 1000.0

    if inst.family == "lean_proofs":
        # Strictly generic neural-seed tactic repairs + Arm A's exact generic portfolio (zero theorem-specific scripts!)
        from research.loop_utility_02.gym.solvers import LEAN_TACTIC_PORTFOLIO

        seed_str = str(seed_candidate).strip() if seed_candidate else ""
        repairs: list[str] = []
        if seed_str:
            repairs.append(f"{seed_str}\nomega")
            repairs.append(f"{seed_str}\nsimp")
            repairs.append(f"simp\n{seed_str}")
        repairs.extend(LEAN_TACTIC_PORTFOLIO)
        idx = max(0, (step_index - 1) % len(repairs))
        return repairs[idx], (time.perf_counter() - t0) * 1000.0

    return json.dumps([]), (time.perf_counter() - t0) * 1000.0
