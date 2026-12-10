"""LoopScope instrumentation for Basil-1B nested recurrence + discrete denoising.

Exposes the canonical activation address:
    (block_index, denoising_pass, recurrent_visit, physical_layer, token_position, register)

Captures compact per-visit and per-denoising-pass statistics by default, retaining full
tensors only for explicitly enabled replay fixtures. Preserves exact native outputs
under matched seeds, noise, and batch layout when no active intervention hook mutates
the state.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ActivationAddress:
    block_index: int
    denoising_pass: int
    recurrent_visit: int | None
    physical_layer: int | None
    token_position: int | str  # int index or "all"
    register: str

    def as_tuple(self) -> tuple[int, int, int | None, int | None, int | str, str]:
        return (
            self.block_index,
            self.denoising_pass,
            self.recurrent_visit,
            self.physical_layer,
            self.token_position,
            self.register,
        )

    def key(self) -> str:
        rv = "none" if self.recurrent_visit is None else str(self.recurrent_visit)
        pl = "none" if self.physical_layer is None else str(self.physical_layer)
        return f"b{self.block_index}:t{self.denoising_pass}:r{rv}:L{pl}:pos{self.token_position}:{self.register}"


@dataclass
class LoopScopeConfig:
    capture_full_tensors: bool = False
    compute_visit_coda_readout: bool = True
    compute_effective_rank: bool = True
    target_token_ids: dict[int, int] | None = None  # token_position -> expected target token id
    record_per_layer_core: bool = False


@dataclass
class InterventionHook:
    """Typed causal intervention attached to a specific activation site."""

    name: str
    block_index: int | None = None
    denoising_pass: int | None = None
    recurrent_visit: int | None = None
    physical_layer: int | None = None
    register: str = "loophole_in"
    fn: Callable[[torch.Tensor, ActivationAddress], torch.Tensor] | None = None

    def matches(self, addr: ActivationAddress) -> bool:
        if self.register != addr.register:
            return False
        if self.block_index is not None and self.block_index != addr.block_index:
            return False
        if self.denoising_pass is not None and self.denoising_pass != addr.denoising_pass:
            return False
        if self.recurrent_visit is not None and self.recurrent_visit != addr.recurrent_visit:
            return False
        if self.physical_layer is not None and self.physical_layer != addr.physical_layer:
            return False
        return True


@dataclass
class LoopScopeMetrics:
    block_index: int
    denoising_pass: int
    sigma: float
    alpha_t: float
    prefix_cache_len: int
    kv_slot_count: int
    tensor_shapes: dict[str, list[int]]
    visit_metrics: list[dict[str, Any]]
    token_hamming_from_prev: int
    positions_revised_before_commit: int
    committed_positions: list[int]
    open_positions_count: int
    mean_logit_entropy: float
    mean_top1_prob: float
    mean_top1_top2_margin: float
    loophole_in_norm: float
    loophole_delta_norm: float
    loophole_out_norm: float
    prelude_out_norm: float
    coda_in_norm: float
    coda_out_norm: float
    target_margin_mean: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoopScopeCapture:
    parameter_sharing: dict[str, Any]
    prefix_boundaries: list[dict[str, Any]] = field(default_factory=list)
    step_metrics: list[LoopScopeMetrics] = field(default_factory=list)
    full_tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    address_catalog: list[tuple[int, int, int | None, int | None, int | str, str]] = field(default_factory=list)


def verify_parameter_sharing(backbone) -> dict[str, Any]:
    """Prove physical parameter sharing across recurrent core visits by data_ptr and module id."""
    schedule, n_loops = backbone._schedule(backbone.inference_loops)
    loop_layers = list(backbone.loop_layers or [])
    visits_by_layer: dict[int, list[dict[str, Any]]] = {i: [] for i in loop_layers}
    for step_idx, (layer_idx, iteration) in enumerate(schedule):
        if iteration is not None and layer_idx in visits_by_layer:
            mod = backbone.layers[str(layer_idx)]
            visits_by_layer[layer_idx].append(
                {
                    "schedule_step": step_idx,
                    "recurrent_visit": iteration,
                    "module_id": id(mod),
                    "attn_qkv_ptr": int(mod.attn_qkv.weight.data_ptr()),
                    "attn_out_ptr": int(mod.attn_out.weight.data_ptr()),
                    "mlp0_ptr": int(mod.mlp[0].weight.data_ptr()),
                    "mlp2_ptr": int(mod.mlp[2].weight.data_ptr()),
                }
            )
    all_shared = True
    per_layer_summary: dict[str, Any] = {}
    for layer_idx, entries in visits_by_layer.items():
        unique_mod_ids = {e["module_id"] for e in entries}
        unique_qkv = {e["attn_qkv_ptr"] for e in entries}
        unique_mlp0 = {e["mlp0_ptr"] for e in entries}
        is_shared = (len(entries) == n_loops) and len(unique_mod_ids) == 1 and len(unique_qkv) == 1 and len(unique_mlp0) == 1
        all_shared = all_shared and is_shared
        per_layer_summary[str(layer_idx)] = {
            "visit_count": len(entries),
            "unique_module_ids": len(unique_mod_ids),
            "unique_qkv_ptrs": len(unique_qkv),
            "unique_mlp0_ptrs": len(unique_mlp0),
            "shared_verified": is_shared,
        }

    # Verify untied vs tied embeddings/output head and count unique physical parameters
    seen_ptrs: set[int] = set()
    unique_params = 0
    total_params = 0
    for p in backbone.parameters():
        total_params += p.numel()
        ptr = int(p.data_ptr())
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            unique_params += p.numel()

    return {
        "n_physical_layers": len(backbone.layers),
        "loop_layers": loop_layers,
        "inference_loops": int(n_loops),
        "executed_schedule_steps": len(schedule),
        "all_core_layers_shared": all_shared,
        "tok_output_tied": int(backbone.tok_embeddings.embedding.data_ptr()) == int(backbone.output.weight.data_ptr()),
        "total_parameter_count": int(total_params),
        "unique_physical_parameter_count": int(unique_params),
        "per_core_layer": per_layer_summary,
    }


def effective_rank_f64(x: torch.Tensor) -> float:
    """Roy-Vetterli effective rank exp(H(s_i^2 / sum s^2)) in float64 over (tokens, dim)."""
    mat = x.detach().reshape(-1, x.shape[-1]).to(dtype=torch.float64, device="cpu")
    if mat.shape[0] < 2:
        return 1.0
    mat = mat - mat.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(mat)
    p = s.pow(2)
    denom = float(p.sum().item())
    if denom <= 1e-30:
        return 0.0
    p = (p / denom).clamp_min(1e-30)
    ent = float(-(p * p.log()).sum().item())
    return float(math.exp(ent))


def cosine_displacement(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    """Return ``(mean_cos_sim, mean_cos_disp, rel_residual_norm)`` between ``a`` (prev) and ``b`` (cur)."""
    af = a.detach().float()
    bf = b.detach().float()
    cos = F.cosine_similarity(af, bf, dim=-1, eps=1e-12)
    cos_sim = float(cos.mean().item())
    cos_disp = float((1.0 - cos).mean().item())
    diff_norm = float((bf - af).norm(dim=-1).mean().item())
    base_norm = float(af.norm(dim=-1).mean().item())
    rel_res = diff_norm / max(base_norm, 1e-12)
    return cos_sim, cos_disp, rel_res


def _logit_stats(
    logits: torch.Tensor,
    target_token_ids: dict[int, int] | None = None,
) -> dict[str, Any]:
    lf = logits.detach().float()
    log_p = F.log_softmax(lf, dim=-1)
    p = log_p.exp()
    ent = (-(p * log_p).sum(dim=-1)).clamp_min(0.0)
    top2_vals, top2_idx = torch.topk(lf, k=2, dim=-1)
    top1_prob = p.max(dim=-1).values
    margin = top2_vals[..., 0] - top2_vals[..., 1]

    target_margin_mean: float | None = None
    if target_token_ids:
        margins: list[float] = []
        for pos, tid in target_token_ids.items():
            if 0 <= pos < lf.shape[-2] and 0 <= tid < lf.shape[-1]:
                t_logit = float(lf[0, pos, tid].item())
                # Best rival logit excluding tid
                row = lf[0, pos].clone()
                row[tid] = float("-inf")
                rival = float(row.max().item())
                margins.append(t_logit - rival)
        if margins:
            target_margin_mean = sum(margins) / len(margins)

    return {
        "entropy_mean": float(ent.mean().item()),
        "top1_prob_mean": float(top1_prob.mean().item()),
        "top1_top2_margin_mean": float(margin.mean().item()),
        "top1_ids": top2_idx[0, :, 0].tolist(),
        "target_margin_mean": target_margin_mean,
    }


class LoopScopeEngine:
    """LoopScope-instrumented forward & block-diffusion runner for Basil-1B.

    Guarantees exact bitwise parity with native ``BasilInference.block_hidden`` /
    ``PyTorchBlockEngine.forward_block`` when ``interventions=[]`` and matched RNG
    state is provided.
    """

    def __init__(
        self,
        engine,
        *,
        config: LoopScopeConfig | None = None,
        interventions: list[InterventionHook] | None = None,
    ):
        self.engine = engine
        self.inf = engine.inf
        self.bb = engine.bb
        self.device = engine.device
        self.dtype = engine.dtype
        self.config = config or LoopScopeConfig()
        self.interventions = list(interventions or [])
        self.capture = LoopScopeCapture(parameter_sharing=verify_parameter_sharing(self.bb))

    def _apply_hooks(self, tensor: torch.Tensor, addr: ActivationAddress) -> torch.Tensor:
        out = tensor
        for hook in self.interventions:
            if hook.fn is not None and hook.matches(addr):
                out = hook.fn(out, addr)
        return out

    def _maybe_store(self, addr: ActivationAddress, tensor: torch.Tensor) -> None:
        self.capture.address_catalog.append(addr.as_tuple())
        if self.config.capture_full_tensors:
            self.capture.full_tensors[addr.key()] = tensor.detach().cpu().clone()

    @torch.no_grad()
    def _coda_readout_from_core_state(
        self,
        core_state: torch.Tensor,
        rotary_cos_sin: tuple[torch.Tensor, torch.Tensor],
        base_cond: torch.Tensor | None,
        past_kvs,
        coda_start_step: int,
    ) -> torch.Tensor:
        """Non-mutating Coda + FinalNorm + LM-head lens applied to an intermediate core state."""
        h = core_state
        loop_end = self.bb.loop_layers[-1] + 1
        step = coda_start_step
        with self.engine._autocast_ctx():
            for layer_idx in range(loop_end, len(self.bb.layers)):
                h = self.bb.layers[str(layer_idx)](
                    h,
                    rotary_cos_sin,
                    c=base_cond,
                    attn_mask=None,
                    cond_index=None,
                    past_kv=None if past_kvs is None else past_kvs[step],
                    return_kv=False,
                )
                step += 1
            out = self.bb.norm(h, base_cond, None)
            return self.inf.model.output(out)

    @torch.no_grad()
    def instrumented_forward_block(
        self,
        xt_batch: torch.Tensor,
        block_index: int,
        denoising_pass: int,
        alpha_batch: torch.Tensor,
        latent_in: torch.Tensor | None,
        *,
        prev_xt: torch.Tensor | None = None,
        prev_pred: torch.Tensor | None = None,
        frozen_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        init_loop_noise: torch.Tensor | None = None,
        n_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, LoopScopeMetrics]:
        """Execute one instrumented denoising pass over a 32-token block."""
        B_tree = int(xt_batch.shape[0])
        B_sz = self.engine.B_sz
        lo = block_index * B_sz
        if self.engine.cache_len != lo:
            raise ValueError(f"cache_len={self.engine.cache_len} != block start lo={lo}")

        loops = int(n_loops if n_loops is not None else self.engine.n_loops)
        schedule, n_loops_used = self.bb._schedule(loops)
        loop_start = self.bb.loop_layers[0]
        loop_end = self.bb.loop_layers[-1] + 1
        coda_start_step = loop_start + n_loops_used * len(self.bb.loop_layers)

        pos = torch.arange(lo, lo + B_sz, device=self.device).unsqueeze(0).expand(B_tree, -1)
        alpha_val = float(alpha_batch.reshape(-1)[0].item())
        sig = (-torch.log(alpha_batch.clamp(min=1e-12))).reshape(B_tree, 1).float()
        sigma_val = float(sig.reshape(-1)[0].item())
        past_kvs = self.engine._past_kvs_for_batch(B_tree, lo)

        shapes: dict[str, list[int]] = {
            "xt_block": list(xt_batch.shape),
            "prefix_kv_per_slot": [B_tree, self.engine.n_heads, lo, self.engine.head_dim],
        }
        addr_pfx = ActivationAddress(block_index, denoising_pass, None, None, "all", "prefix_cache_boundary")
        self.capture.address_catalog.append(addr_pfx.as_tuple())
        self.capture.prefix_boundaries.append(
            {
                "block_index": block_index,
                "denoising_pass": denoising_pass,
                "prefix_len": lo,
                "kv_slots": len(schedule),
                "kv_cache_bytes": self.engine.kv_cache_bytes(),
            }
        )

        # Optional token-state intervention before embedding lookup
        addr_tok = ActivationAddress(block_index, denoising_pass, None, None, "all", "token_state")
        xt_eff = self._apply_hooks(xt_batch, addr_tok)
        self._maybe_store(addr_tok, xt_eff)

        with self.engine._autocast_ctx():
            h = self.bb.tok_embeddings(xt_eff)
            shapes["tok_embeddings"] = list(h.shape)

            loophole_in_norm = 0.0
            loophole_delta_norm = 0.0
            if self.inf.loophole:
                lat_tensor = (
                    (latent_in if latent_in.shape[0] == B_tree else latent_in.expand(B_tree, -1, -1))
                    if latent_in is not None
                    else torch.zeros_like(h)
                )
                addr_lh_in = ActivationAddress(block_index, denoising_pass, None, None, "all", "loophole_in")
                lat_tensor = self._apply_hooks(lat_tensor, addr_lh_in)
                self._maybe_store(addr_lh_in, lat_tensor)
                # Preserve exact native path when latent_in was None AND no hook made it nonzero
                if latent_in is not None or float(lat_tensor.abs().max().item()) > 0.0:
                    loophole_in_norm = float(lat_tensor.float().norm(dim=-1).mean().item())
                    delta = self.bb.loophole_norm(lat_tensor).to(h.dtype)
                    loophole_delta_norm = float(delta.float().norm(dim=-1).mean().item())
                    h = h + delta
                    shapes["loophole_in"] = list(lat_tensor.shape)

            cond = self.bb.conditioning(sig).squeeze(1)
            rotary_cos_sin = self.bb.rotary_emb(pos, dtype=h.dtype)
            base_cond = None if cond is None else F.silu(cond)
            loop_conds = self.bb._loop_conditioning(cond, n_loops_used)

            write_src: torch.Tensor | None = h if self.bb.loop_injection == "embed" else None
            prelude_out: torch.Tensor | None = None
            coda_in: torch.Tensor | None = None
            visit_records: list[dict[str, Any]] = []
            prev_visit_out: torch.Tensor | None = None
            cur_visit_in: torch.Tensor | None = None
            cur_visit_post_write: torch.Tensor | None = None

            for step, (layer_idx, iteration) in enumerate(schedule):
                if iteration is None:
                    c = base_cond
                else:
                    if self.bb.loop_write is not None and layer_idx == loop_start:
                        if write_src is None:
                            write_src = h
                            prelude_out = h
                            shapes["prelude_out"] = list(h.shape)
                            addr_pre = ActivationAddress(
                                block_index, denoising_pass, None, loop_start - 1, "all", "prelude_out"
                            )
                            write_src = self._apply_hooks(write_src, addr_pre)
                            prelude_out = write_src
                            self._maybe_store(addr_pre, write_src)
                        if iteration == 0 and self.bb.loop_state_init == "noise":
                            if init_loop_noise is not None:
                                h = init_loop_noise.to(device=h.device, dtype=h.dtype)
                            else:
                                h = torch.randn_like(h) * (self.bb.hidden_size ** -0.5)
                        addr_cin = ActivationAddress(
                            block_index, denoising_pass, iteration, layer_idx, "all", "core_in"
                        )
                        h = self._apply_hooks(h, addr_cin)
                        cur_visit_in = h
                        self._maybe_store(addr_cin, h)
                        shapes[f"core_in_r{iteration}"] = list(h.shape)

                        h = self.bb.loop_write(h, write_src)
                        addr_cwin = ActivationAddress(
                            block_index, denoising_pass, iteration, layer_idx, "all", "core_write_in"
                        )
                        h = self._apply_hooks(h, addr_cwin)
                        cur_visit_post_write = h
                        self._maybe_store(addr_cwin, h)
                    c = base_cond if loop_conds is None else loop_conds[iteration]

                if layer_idx == loop_end and iteration is None:
                    addr_codain = ActivationAddress(
                        block_index, denoising_pass, None, layer_idx, "all", "coda_in"
                    )
                    h = self._apply_hooks(h, addr_codain)
                    coda_in = h
                    self._maybe_store(addr_codain, h)
                    shapes["coda_in"] = list(h.shape)

                h = self.bb.layers[str(layer_idx)](
                    h,
                    rotary_cos_sin,
                    c=c,
                    attn_mask=None,
                    cond_index=None,
                    past_kv=None if past_kvs is None else past_kvs[step],
                    return_kv=False,
                )

                if iteration is not None and self.config.record_per_layer_core:
                    addr_pl = ActivationAddress(
                        block_index, denoising_pass, iteration, layer_idx, "all", "core_layer_out"
                    )
                    self._maybe_store(addr_pl, h)

                if iteration is not None and layer_idx == loop_end - 1:
                    addr_cout = ActivationAddress(
                        block_index, denoising_pass, iteration, layer_idx, "all", "core_out"
                    )
                    h = self._apply_hooks(h, addr_cout)
                    self._maybe_store(addr_cout, h)
                    shapes[f"core_out_r{iteration}"] = list(h.shape)

                    ref_in = cur_visit_post_write if cur_visit_post_write is not None else h
                    cos_in_out, disp_in_out, rel_in_out = cosine_displacement(ref_in, h)
                    if prev_visit_out is not None:
                        cos_prev, disp_prev, rel_prev = cosine_displacement(prev_visit_out, h)
                    else:
                        cos_prev, disp_prev, rel_prev = float("nan"), float("nan"), float("nan")

                    vrec: dict[str, Any] = {
                        "recurrent_visit": iteration,
                        "state_in_norm": float(cur_visit_in.float().norm(dim=-1).mean().item()) if cur_visit_in is not None else 0.0,
                        "state_post_write_norm": float(ref_in.float().norm(dim=-1).mean().item()),
                        "state_out_norm": float(h.float().norm(dim=-1).mean().item()),
                        "cos_sim_from_write": cos_in_out,
                        "cos_disp_from_write": disp_in_out,
                        "rel_res_from_write": rel_in_out,
                        "cos_sim_from_prev_visit": cos_prev,
                        "cos_disp_from_prev_visit": disp_prev,
                        "rel_res_from_prev_visit": rel_prev,
                        "effective_rank": effective_rank_f64(h) if self.config.compute_effective_rank else None,
                    }
                    if self.config.compute_visit_coda_readout:
                        v_logits = self._coda_readout_from_core_state(
                            h, rotary_cos_sin, base_cond, past_kvs, coda_start_step
                        )
                        v_lstats = _logit_stats(v_logits, self.config.target_token_ids)
                        vrec["coda_lens_entropy"] = v_lstats["entropy_mean"]
                        vrec["coda_lens_top1_prob"] = v_lstats["top1_prob_mean"]
                        vrec["coda_lens_margin"] = v_lstats["top1_top2_margin_mean"]
                        vrec["coda_lens_target_margin"] = v_lstats["target_margin_mean"]
                        vrec["coda_lens_top1_ids"] = v_lstats["top1_ids"]
                    visit_records.append(vrec)
                    prev_visit_out = h

            # Coda output (pre-FinalNorm = outgoing loophole latent!)
            addr_codaout = ActivationAddress(
                block_index, denoising_pass, None, len(self.bb.layers) - 1, "all", "coda_out"
            )
            h = self._apply_hooks(h, addr_codaout)
            self._maybe_store(addr_codaout, h)
            shapes["coda_out"] = list(h.shape)

            addr_lh_out = ActivationAddress(
                block_index, denoising_pass, None, len(self.bb.layers) - 1, "all", "loophole_out"
            )
            lat_out = self._apply_hooks(h, addr_lh_out)
            self._maybe_store(addr_lh_out, lat_out)
            shapes["loophole_out"] = list(lat_out.shape)

            out = self.bb.norm(h, base_cond, None)
            logits = self.inf.model.output(out)
            shapes["token_logits"] = list(logits.shape)
            addr_logits = ActivationAddress(block_index, denoising_pass, None, None, "all", "token_logits")
            self._maybe_store(addr_logits, logits)

        # Compute exact drawn, scores, entropy matching PyTorchBlockEngine
        from .runtime import _compute_top1_and_entropy

        drawn, scores, ent = _compute_top1_and_entropy(logits)
        lstats = _logit_stats(logits, self.config.target_token_ids)

        hamming = int((xt_eff[0] != prev_xt[0]).sum().item()) if prev_xt is not None else 0
        if valid_mask is not None and frozen_mask is not None:
            open_pos = valid_mask & ~frozen_mask
            open_count = int(open_pos.sum().item())
            committed_list = torch.nonzero(frozen_mask & valid_mask, as_tuple=False).squeeze(-1).tolist()
            revised = int(((drawn[0] != prev_pred[0]) & open_pos).sum().item()) if prev_pred is not None else 0
        else:
            open_count = B_sz
            committed_list = []
            revised = int((drawn[0] != prev_pred[0]).sum().item()) if prev_pred is not None else 0

        metrics = LoopScopeMetrics(
            block_index=block_index,
            denoising_pass=denoising_pass,
            sigma=sigma_val,
            alpha_t=alpha_val,
            prefix_cache_len=lo,
            kv_slot_count=len(schedule),
            tensor_shapes=shapes,
            visit_metrics=visit_records,
            token_hamming_from_prev=hamming,
            positions_revised_before_commit=revised,
            committed_positions=committed_list,
            open_positions_count=open_count,
            mean_logit_entropy=lstats["entropy_mean"],
            mean_top1_prob=lstats["top1_prob_mean"],
            mean_top1_top2_margin=lstats["top1_top2_margin_mean"],
            loophole_in_norm=loophole_in_norm,
            loophole_delta_norm=loophole_delta_norm,
            loophole_out_norm=float(lat_out.float().norm(dim=-1).mean().item()),
            prelude_out_norm=float(prelude_out.float().norm(dim=-1).mean().item()) if prelude_out is not None else 0.0,
            coda_in_norm=float(coda_in.float().norm(dim=-1).mean().item()) if coda_in is not None else 0.0,
            coda_out_norm=float(h.float().norm(dim=-1).mean().item()),
            target_margin_mean=lstats["target_margin_mean"],
        )
        self.capture.step_metrics.append(metrics)
        return drawn, scores, ent, lat_out, logits, metrics

    @torch.no_grad()
    def generate_stepwise_traced(
        self,
        prompt: str | list[int],
        *,
        max_new_tokens: int = 64,
        think: bool = True,
        steps_per_block: int = 32,
        seed: int = 42,
        shared_block_noises: list[torch.Tensor] | None = None,
    ) -> tuple[str, list[int], LoopScopeCapture]:
        """Run exact stepwise block-diffusion generation under full LoopScope tracing."""
        from .runtime import fresh_noise_tokens

        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        inf = self.inf
        B_sz = self.engine.B_sz
        prompt_ids = (
            inf.build_prompt(prompt, max_new_tokens, think=think)
            if isinstance(prompt, str)
            else list(prompt)
        )
        p_len = len(prompt_ids)
        budget = min(int(max_new_tokens), self.engine.max_seq - p_len)
        if budget <= 0:
            return "", [], self.capture

        self.engine.reset_cache()
        end_pos = p_len + budget
        total_len = ((end_pos + B_sz - 1) // B_sz) * B_sz
        x0 = torch.full((1, max(total_len, self.engine.max_seq)), inf.pad_id, dtype=torch.long, device=self.device)
        x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)

        first_block = p_len // B_sz
        last_block = (end_pos - 1) // B_sz
        ts = torch.linspace(1.0, 0.0, max(steps_per_block, 1) + 1, device=self.device)
        alphas = inf.noise.alpha_t(ts)
        generated: list[int] = []

        for bi, b in enumerate(range(first_block, last_block + 1)):
            lo, hi = b * B_sz, (b + 1) * B_sz
            if self.engine.cache_len < lo:
                self.engine.extend_cache(x0, lo)

            cols = torch.arange(lo, hi, device=self.device)
            valid = (cols >= p_len) & (cols < end_pos)
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue

            if shared_block_noises is not None and bi < len(shared_block_noises):
                noise_blk = shared_block_noises[bi].to(device=self.device, dtype=torch.long)
            else:
                noise_blk = fresh_noise_tokens(inf, (1, B_sz))
            xt = torch.where(valid.unsqueeze(0), noise_blk, x0[:, lo:hi])
            frozen = torch.zeros(B_sz, dtype=torch.bool, device=self.device)
            latent_cur: torch.Tensor | None = None
            prev_xt: torch.Tensor | None = None
            prev_pred: torch.Tensor | None = None

            for step in range(min(int(steps_per_block), n_valid)):
                open_pos = valid & ~frozen
                if not bool(open_pos.any()):
                    break
                drawn, scores, _, lat_out, _, _ = self.instrumented_forward_block(
                    xt,
                    b,
                    step,
                    alphas[step : step + 1].reshape(1, 1),
                    latent_cur,
                    prev_xt=prev_xt,
                    prev_pred=prev_pred,
                    frozen_mask=frozen,
                    valid_mask=valid,
                )
                prev_xt = xt.clone()
                prev_pred = drawn.clone()
                latent_cur = lat_out

                pick = scores[0].masked_fill(~open_pos, float("-inf")).argmax()
                xt[0, pick] = drawn[0, pick]
                frozen[pick] = True

            x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
            start = max(p_len, lo) - lo
            stop = min(end_pos, hi) - lo
            toks = x0[0, lo + start : lo + stop].tolist()
            fmask = frozen[start:stop].tolist()
            stop_hit = False
            for tok_val, is_comm in zip(toks, fmask):
                if not is_comm:
                    break
                if tok_val == inf.stop_id:
                    stop_hit = True
                    break
                generated.append(tok_val)
            if stop_hit or not all(fmask):
                break

        return inf.decode(generated, skip_special_tokens=False), generated, self.capture
