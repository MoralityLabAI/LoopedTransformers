"""Pure-PyTorch Ampere-safe runtime adapter for Basil-1B block-diffusion inference.

Targets RTX 3050 4 GiB (SM86) without requiring Hopper SM90 FP8 kernels, Linux Triton,
CUDA graph capture, or oversized 4,864-token static KV caches. Reuses the upstream
``basil_infer.model`` and ``basil_infer.dit`` modules directly when available and
exposes exact ``SigmaFastBlockEngine``-compatible ``extend_cache`` / ``forward_block``
methods so ``stepwise``, ``lossless``, ``prefix_eb``, ``gated_of``, ``ancestral``,
and ``res`` samplers run natively in BF16 (or clearly labeled CPU / INT8 modes).
"""

from __future__ import annotations

import gc
import importlib
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

UPSTREAM_BASIL_COMMIT = "e3a743a21e294576e3daacb8799cbf51a4f2185c"


def _ensure_basil_importable(basil_repo_dir: str | Path | None = None) -> None:
    """Add the pinned upstream ``basil/src`` tree to ``sys.path`` if needed."""
    candidates: list[Path] = []
    if basil_repo_dir is not None:
        candidates.append(Path(basil_repo_dir) / "src")
        candidates.append(Path(basil_repo_dir))
    env_dir = os.environ.get("BASIL_REPO_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / "src")
    here = Path(__file__).resolve()
    candidates.append(here.parents[3] / "basil" / "src")
    candidates.append(Path(r"C:\Users\patri\.gemini\antigravity\scratch\basil\src"))
    for cand in candidates:
        if (cand / "basil_infer" / "model.py").is_file():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            return


def import_basil_core(basil_repo_dir: str | Path | None = None):
    """Import Triton-free core modules from ``basil_infer`` without importing ``fast_engine``."""
    _ensure_basil_importable(basil_repo_dir)
    # Import submodules directly to avoid triggering basil_infer.__init__ -> fast_engine -> triton.
    import types

    if "basil_infer" not in sys.modules:
        _ensure_basil_importable(basil_repo_dir)
        for p in sys.path:
            pkg_dir = Path(p) / "basil_infer"
            if (pkg_dir / "model.py").is_file():
                pkg = types.ModuleType("basil_infer")
                pkg.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
                pkg.__package__ = "basil_infer"
                sys.modules["basil_infer"] = pkg
                break
    dit = importlib.import_module("basil_infer.dit")
    formatting = importlib.import_module("basil_infer.formatting")
    model = importlib.import_module("basil_infer.model")
    return model, dit, formatting


@dataclass
class BasilRuntimeConfig:
    ckpt_or_repo: str
    revision: str | None = None
    device: str = "cuda"
    dtype: str = "bf16"
    max_seq: int = 512
    loops: int | None = None
    dynamic_cache: bool = True
    max_batch_nodes: int = 12
    seed: int = 42
    basil_repo_dir: str | None = None
    quantization: str = "none"  # "none" | "int8_weight_only"


@dataclass
class MemoryProfile:
    peak_vram_allocated_mib: float
    peak_vram_reserved_mib: float
    current_vram_allocated_mib: float
    current_vram_reserved_mib: float
    process_rss_mib: float


@dataclass
class RunProfile:
    checkpoint: str
    revision: str | None
    device: str
    dtype: str
    quantization: str
    mode: str
    max_seq: int
    loops: int
    prompt_tokens: int
    generated_tokens: int
    forward_passes: int
    load_time_s: float
    ttfo_s: float
    elapsed_s: float
    mean_forward_ms: float
    tokens_per_second: float
    tokens_per_forward: float
    memory: MemoryProfile
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def snapshot_memory(device: torch.device) -> MemoryProfile:
    proc = psutil.Process(os.getpid())
    rss_mib = proc.memory_info().rss / (1024**2)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        return MemoryProfile(
            peak_vram_allocated_mib=round(torch.cuda.max_memory_allocated(device) / (1024**2), 2),
            peak_vram_reserved_mib=round(torch.cuda.max_memory_reserved(device) / (1024**2), 2),
            current_vram_allocated_mib=round(torch.cuda.memory_allocated(device) / (1024**2), 2),
            current_vram_reserved_mib=round(torch.cuda.memory_reserved(device) / (1024**2), 2),
            process_rss_mib=round(rss_mib, 2),
        )
    return MemoryProfile(0.0, 0.0, 0.0, 0.0, round(rss_mib, 2))


def reset_vram_peaks(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


class WeightOnlyInt8Linear(nn.Module):
    """Per-output-channel symmetric weight-only INT8 linear layer (experimental quantization arm).

    Kept strictly separate from reference BF16 results. Dequantizes weights on-the-fly
    to the activation dtype during ``forward``.
    """

    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach().float()
        scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8)
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8).contiguous()
        self.register_buffer("weight_int8", q)
        self.register_buffer("weight_scale", scale.squeeze(1).to(torch.float16).contiguous())
        if linear.bias is not None:
            self.register_buffer("bias_buf", linear.bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias_buf = None
        self.in_features = linear.in_features
        self.out_features = linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_int8.to(x.dtype) * self.weight_scale.to(x.dtype).unsqueeze(1)
        b = None if self.bias_buf is None else self.bias_buf.to(x.dtype)
        return F.linear(x, w, b)


@torch.no_grad()
def quantize_weight_only_int8(inf, *, include_lm_head: bool = False) -> int:
    """Replace DiT block linear projections with ``WeightOnlyInt8Linear`` (experimental arm)."""
    bb = inf.model.backbone
    replaced = 0
    for idx in range(len(bb.layers)):
        blk = bb.layers[str(idx)]
        blk.attn_qkv = WeightOnlyInt8Linear(blk.attn_qkv)
        blk.attn_out = WeightOnlyInt8Linear(blk.attn_out)
        blk.mlp[0] = WeightOnlyInt8Linear(blk.mlp[0])
        blk.mlp[2] = WeightOnlyInt8Linear(blk.mlp[2])
        replaced += 4
    if include_lm_head and isinstance(inf.model.output, nn.Linear):
        inf.model.output = WeightOnlyInt8Linear(inf.model.output)
        replaced += 1
    return replaced


def load_basil_native(
    cfg: BasilRuntimeConfig,
) -> tuple[Any, float, dict[str, Any]]:
    """Load Basil-1B via safetensors without Triton/CUDA graphs, recording load time & param counts."""
    model_mod, _, _ = import_basil_core(cfg.basil_repo_dir)
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    reset_vram_peaks(device)
    t0 = time.perf_counter()

    ckpt_path = model_mod.resolve_checkpoint_dir(cfg.ckpt_or_repo, revision=cfg.revision)
    bcfg = model_mod.BasilConfig.from_json(ckpt_path / "config.json")
    if cfg.loops is not None:
        bcfg.loop_inference_loops = int(cfg.loops)

    tok = model_mod.ChatTokenizer(str(ckpt_path / "tokenizer"), bcfg.special_tokens)
    model = model_mod.BasilModel(bcfg)

    from safetensors.torch import load_file

    weights = load_file(str(ckpt_path / "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(weights, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")
    del weights

    dtype_map = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    target_dtype = dtype_map[cfg.dtype.lower()]
    if device.type == "cpu" and target_dtype == torch.float16:
        target_dtype = torch.bfloat16

    model.to(device=device, dtype=target_dtype)
    if hasattr(model.backbone, "rotary_emb") and hasattr(model.backbone.rotary_emb, "inv_freq"):
        model.backbone.rotary_emb.inv_freq.data = model.backbone.rotary_emb.inv_freq.data.float()
    model.eval()

    inf = model_mod.BasilInference(model, tok, device=device)
    int8_layers = 0
    if cfg.quantization == "int8_weight_only":
        int8_layers = quantize_weight_only_int8(inf, include_lm_head=False)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_time_s = time.perf_counter() - t0

    n_params = sum(p.numel() for p in model.parameters())
    n_buffers = sum(b.numel() for b in model.buffers())
    meta = {
        "ckpt_dir": str(ckpt_path),
        "stored_parameters": int(n_params),
        "stored_buffers": int(n_buffers),
        "tokenizer_sha256": tok.sha256,
        "config": asdict(bcfg),
        "int8_replaced_layers": int8_layers,
        "post_load_memory": asdict(snapshot_memory(device)),
    }
    return inf, load_time_s, meta


def fresh_noise_tokens(inf, shape: tuple[int, ...], generator: torch.Generator | None = None) -> torch.Tensor:
    return torch.randint(0, inf.vocab_size, shape, device=inf.device, generator=generator)


def _compute_top1_and_entropy(logits_3d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch exact equivalent of ``_top1_ent_stage1/2`` without materializing huge FP32 copies."""
    B, S, _ = logits_3d.shape
    drawn = torch.empty((B, S), dtype=torch.long, device=logits_3d.device)
    scores = torch.empty((B, S), dtype=torch.float32, device=logits_3d.device)
    ent = torch.empty((B, S), dtype=torch.float32, device=logits_3d.device)
    # Process one branch at a time to cap peak VRAM on 4 GiB GPUs.
    for i in range(B):
        lf = logits_3d[i].float()
        log_p = F.log_softmax(lf, dim=-1)
        p = log_p.exp()
        max_p, argmax = p.max(dim=-1)
        h = (-(p * log_p).sum(dim=-1)).clamp_min(0.0)
        drawn[i] = argmax
        scores[i] = max_p
        ent[i] = h
    return drawn, scores, ent


class PyTorchBlockEngine:
    """Eager pure-PyTorch drop-in engine compatible with Basil's block-diffusion samplers.

    Supports both dynamic ``X0KVCache`` (minimal memory, grows only to prompt+output length)
    and bounded preallocated cache (to sweep exact context allocations 256/512/1024/2048).
    No CUDA graphs, no Triton, and no Hopper FP8 kernels.
    """

    def __init__(
        self,
        inf,
        *,
        max_seq: int = 512,
        max_batch_nodes: int = 12,
        dynamic_cache: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        n_loops: int | None = None,
    ):
        self.inf = inf
        self.bb = inf.model.backbone
        self.device = torch.device(inf.device)
        self.B_sz = int(inf.block_size)
        self.max_seq = int(max_seq)
        self.buckets = (1, 4, 8, int(max_batch_nodes))
        self.dynamic_cache = bool(dynamic_cache)
        self.dtype = dtype
        self.n_loops = n_loops if n_loops is not None else int(self.bb.inference_loops)

        schedule, _ = self.bb._schedule(self.n_loops)
        self.n_steps = len(schedule)
        first_layer = next(iter(self.bb.layers.values()))
        self.n_heads = int(first_layer.n_heads)
        self.hidden_size = int(self.bb.hidden_size)
        self.head_dim = self.hidden_size // self.n_heads
        self.vocab_size = int(inf.vocab_size)
        self.cache_len = 0
        self.forward_latencies_ms: list[float] = []

        self._k_slots: list[torch.Tensor] | None = None
        self._v_slots: list[torch.Tensor] | None = None
        self._static_k: torch.Tensor | None = None
        self._static_v: torch.Tensor | None = None

        if not self.dynamic_cache:
            self._static_k = torch.zeros(
                (self.n_steps, self.n_heads, self.max_seq, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            self._static_v = torch.zeros(
                (self.n_steps, self.n_heads, self.max_seq, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )

    def reset_cache(self) -> None:
        self.cache_len = 0
        self._k_slots = None
        self._v_slots = None
        self.forward_latencies_ms = []

    def kv_cache_bytes(self) -> int:
        if not self.dynamic_cache and self._static_k is not None and self._static_v is not None:
            return int(self._static_k.numel() * self._static_k.element_size() * 2)
        if self._k_slots is None or self._v_slots is None:
            return 0
        return int(sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in zip(self._k_slots, self._v_slots)))

    def _past_kvs_for_batch(self, batch: int, length: int):
        if length <= 0:
            return None
        if not self.dynamic_cache:
            assert self._static_k is not None and self._static_v is not None
            return [
                (
                    self._static_k[s, :, :length, :].unsqueeze(0).expand(batch, -1, -1, -1),
                    self._static_v[s, :, :length, :].unsqueeze(0).expand(batch, -1, -1, -1),
                )
                for s in range(self.n_steps)
            ]
        if self._k_slots is None or self._v_slots is None:
            return None
        return [
            (
                self._k_slots[s][:, :, :length, :].expand(batch, -1, -1, -1),
                self._v_slots[s][:, :, :length, :].expand(batch, -1, -1, -1),
            )
            for s in range(self.n_steps)
        ]

    def _autocast_ctx(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=self.dtype)
        return torch.autocast("cpu", dtype=self.dtype, enabled=(self.dtype == torch.bfloat16))

    @torch.no_grad()
    def extend_cache(self, x0: torch.Tensor, target_len: int) -> int:
        """Extend clean-stream prefix KV cache in 32-token blocks (matching SigmaFastBlockEngine)."""
        lo = self.cache_len
        if target_len <= lo:
            return 0
        n_fwd = 0
        pos_cur = lo
        while pos_cur + self.B_sz <= target_len:
            t0 = time.perf_counter()
            xt = x0[:, pos_cur : pos_cur + self.B_sz]
            pos = torch.arange(pos_cur, pos_cur + self.B_sz, device=self.device).unsqueeze(0)
            sig = torch.zeros((1, 1), dtype=torch.float32, device=self.device)
            past = self._past_kvs_for_batch(1, pos_cur)
            with self._autocast_ctx():
                h = self.bb.tok_embeddings(xt)
                c = self.bb.conditioning(sig).squeeze(1)
                _, new_kvs = self.bb(
                    h,
                    pos,
                    c,
                    None,
                    cond_index=None,
                    past_kvs=past,
                    collect_kvs=True,
                    return_latent=False,
                    n_loops=self.n_loops,
                )
            if not self.dynamic_cache:
                assert self._static_k is not None and self._static_v is not None
                for s, (k, v) in enumerate(new_kvs):
                    self._static_k[s, :, pos_cur : pos_cur + self.B_sz, :].copy_(k[0])
                    self._static_v[s, :, pos_cur : pos_cur + self.B_sz, :].copy_(v[0])
            else:
                if self._k_slots is None or self._v_slots is None:
                    self._k_slots = [k for k, _ in new_kvs]
                    self._v_slots = [v for _, v in new_kvs]
                else:
                    for s, (k, v) in enumerate(new_kvs):
                        self._k_slots[s] = torch.cat([self._k_slots[s], k], dim=2)
                        self._v_slots[s] = torch.cat([self._v_slots[s], v], dim=2)
            pos_cur += self.B_sz
            n_fwd += 1
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.forward_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        self.cache_len = pos_cur
        return n_fwd

    @torch.no_grad()
    def forward_block(
        self,
        xt_batch: torch.Tensor,
        block_index: int,
        alpha_batch: torch.Tensor,
        latent_1: torch.Tensor | None,
        *,
        return_logits: bool = False,
    ):
        """Denoise ``B_tree`` candidate block states against the shared prefix cache."""
        t0 = time.perf_counter()
        B_tree = int(xt_batch.shape[0])
        lo = block_index * self.B_sz
        if self.cache_len != lo:
            raise ValueError(f"cache_len={self.cache_len} != block start lo={lo}")
        pos = torch.arange(lo, lo + self.B_sz, device=self.device).unsqueeze(0).expand(B_tree, -1)
        sig = (-torch.log(alpha_batch.clamp(min=1e-12))).reshape(B_tree, 1).float()
        past = self._past_kvs_for_batch(B_tree, lo)

        with self._autocast_ctx():
            h = self.bb.tok_embeddings(xt_batch)
            if latent_1 is not None and self.inf.loophole:
                lat_in = latent_1 if latent_1.shape[0] == B_tree else latent_1.expand(B_tree, -1, -1)
                h = self.bb.add_latent(h, lat_in)
            c = self.bb.conditioning(sig).squeeze(1)
            out, lat_out = self.bb(
                h,
                pos,
                c,
                None,
                cond_index=None,
                past_kvs=past,
                collect_kvs=False,
                return_latent=True,
                n_loops=self.n_loops,
            )
            logits = self.inf.model.output(out)

        drawn, scores, ent = _compute_top1_and_entropy(logits)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.forward_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if return_logits:
            return drawn, scores, ent, lat_out, logits
        return drawn, scores, ent, lat_out


@dataclass
class DenoiseStepBudgetResult:
    text: str
    token_ids: list[int]
    committed_mask_per_block: list[list[bool]]
    incomplete_blocks: int
    total_blocks: int
    committed_tokens: int
    active_positions_total: int
    forward_passes: int
    elapsed_s: float
    ttfo_s: float
    mean_forward_ms: float
    estimated_flops: int
    stop_hit: bool
    block_intermediate_metrics: list[dict[str, Any]] = field(default_factory=list)


def estimate_basil_forward_flops(
    *,
    n_loops: int,
    query_len: int,
    kv_len: int,
    batch: int = 1,
    dim: int = 2048,
    mlp_ratio: int = 4,
    vocab_size: int = 65536,
    include_lm_head: bool = True,
) -> int:
    """Analytical MAC*2 FLOP estimate for one Basil-1B forward pass."""
    executed_blocks = 2 + 5 * int(n_loops) + 7
    # Per DDiTBlock: QKV (3d^2) + Out (d^2) + MLP (2*mlp_ratio*d^2) = 12*d^2 weights -> 24*d^2 FLOPs/tok
    linear_per_tok = 2 * (4 + 2 * mlp_ratio) * dim * dim
    # Attention QK^T + PV: 4 * query_len * kv_len * dim per block
    attn_per_block = 4 * query_len * kv_len * dim
    # DiagonalWrite once per recurrent visit: 2 * d^2 FLOPs/tok
    diag_write = int(n_loops) * 2 * query_len * dim * dim
    lm_head = (2 * query_len * dim * vocab_size) if include_lm_head else 0
    return int(batch * (executed_blocks * (query_len * linear_per_tok + attn_per_block) + diag_write + lm_head))


@torch.no_grad()
def run_budgeted_generation(
    engine: PyTorchBlockEngine,
    prompt: str | list[int],
    *,
    max_new_tokens: int = 128,
    think: bool = True,
    steps_per_block: int = 32,
    commit_k_per_step: int = 1,
    seed: int = 42,
    loophole_enabled: bool = True,
    shared_block_noises: list[torch.Tensor] | None = None,
) -> DenoiseStepBudgetResult:
    """Controlled block-diffusion generation with exact denoising pass budget ``T = steps_per_block``.

    Crucially, if ``steps_per_block * commit_k_per_step < n_valid`` for a block,
    uncommitted positions remain **explicitly incomplete** (never forced to commit to
    manufacture artificial parity). Uncommitted positions are tracked in
    ``committed_mask_per_block`` and ``incomplete_blocks``, while their current argmax
    distribution is logged as an intermediate diagnostic.
    """
    torch.manual_seed(seed)
    if engine.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    t0 = time.perf_counter()
    ttfo_s: float | None = None
    inf = engine.inf
    device = engine.device
    B_sz = engine.B_sz

    prompt_ids = (
        inf.build_prompt(prompt, max_new_tokens, think=think)
        if isinstance(prompt, str)
        else list(prompt)
    )
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), engine.max_seq - p_len)
    if budget <= 0:
        return DenoiseStepBudgetResult("", [], [], 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0, False)

    engine.reset_cache()
    end_pos = p_len + budget
    total_len = ((end_pos + B_sz - 1) // B_sz) * B_sz
    x0 = torch.full((1, max(total_len, engine.max_seq)), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    first_block = p_len // B_sz
    last_block = (end_pos - 1) // B_sz
    ts = torch.linspace(1.0, 0.0, max(steps_per_block, 1) + 1, device=device)
    alphas = inf.noise.alpha_t(ts)

    generated: list[int] = []
    committed_masks: list[list[bool]] = []
    block_metrics: list[dict[str, Any]] = []
    incomplete_blocks = 0
    total_blocks = 0
    committed_tokens = 0
    active_positions_total = 0
    forward_passes = 0
    total_flops = 0
    stop_hit = False

    for bi, b in enumerate(range(first_block, last_block + 1)):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if engine.cache_len < lo:
            prev_len = engine.cache_len
            n_ext = engine.extend_cache(x0, lo)
            forward_passes += n_ext
            for k_ext in range(n_ext):
                cur_kv = prev_len + (k_ext + 1) * B_sz
                total_flops += estimate_basil_forward_flops(
                    n_loops=engine.n_loops,
                    query_len=B_sz,
                    kv_len=cur_kv,
                    dim=engine.hidden_size,
                    vocab_size=engine.vocab_size,
                    include_lm_head=False,
                )

        cols = torch.arange(lo, hi, device=device)
        valid = (cols >= p_len) & (cols < end_pos)
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            continue
        total_blocks += 1

        if shared_block_noises is not None and bi < len(shared_block_noises):
            noise_blk = shared_block_noises[bi].to(device=device, dtype=torch.long)
        else:
            noise_blk = fresh_noise_tokens(inf, (1, B_sz))
        xt = torch.where(valid.unsqueeze(0), noise_blk, x0[:, lo:hi])
        frozen = torch.zeros(B_sz, dtype=torch.bool, device=device)
        latent_cur: torch.Tensor | None = None
        last_drawn = xt.clone()
        last_scores = torch.zeros(B_sz, device=device)
        last_ent = torch.zeros(B_sz, device=device)

        n_steps_block = min(int(steps_per_block), n_valid)
        revisions_before_commit = 0
        prev_pred_open: torch.Tensor | None = None

        for step in range(n_steps_block):
            open_pos = valid & ~frozen
            n_open = int(open_pos.sum().item())
            if n_open == 0:
                break
            active_positions_total += n_open
            lat_in = latent_cur if loophole_enabled else None
            drawn, scores, ent, lat_out = engine.forward_block(
                xt, b, alphas[step : step + 1].reshape(1, 1), lat_in
            )
            forward_passes += 1
            total_flops += estimate_basil_forward_flops(
                n_loops=engine.n_loops,
                query_len=B_sz,
                kv_len=lo + B_sz,
                dim=engine.hidden_size,
                vocab_size=engine.vocab_size,
                include_lm_head=True,
            )
            if ttfo_s is None:
                ttfo_s = time.perf_counter() - t0

            if prev_pred_open is not None:
                revisions_before_commit += int(((drawn[0] != prev_pred_open) & open_pos).sum().item())
            prev_pred_open = drawn[0].clone()
            last_drawn = drawn
            last_scores = scores[0]
            last_ent = ent[0]
            latent_cur = lat_out

            k_commit = min(int(commit_k_per_step), n_open)
            masked_scores = scores[0].masked_fill(~open_pos, float("-inf"))
            picks = torch.topk(masked_scores, k=k_commit).indices
            xt[0, picks] = drawn[0, picks]
            frozen[picks] = True
            committed_tokens += k_commit

        n_frozen_valid = int((frozen & valid).sum().item())
        block_complete = n_frozen_valid == n_valid
        if not block_complete:
            incomplete_blocks += 1

        committed_masks.append((frozen & valid).tolist())
        # Never force uncommitted slots to overwrite xt; record diagnostic argmax separately.
        x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
        start = max(p_len, lo) - lo
        stop = min(end_pos, hi) - lo
        # Emit ONLY committed tokens from valid range; stop at first uncommitted gap or stop_id.
        block_valid_frozen = frozen[start:stop].tolist()
        block_toks_raw = x0[0, lo + start : lo + stop].tolist()
        emitted_block: list[int] = []
        for tok_val, is_comm in zip(block_toks_raw, block_valid_frozen):
            if not is_comm:
                break
            if tok_val == inf.stop_id:
                stop_hit = True
                break
            emitted_block.append(tok_val)
        generated.extend(emitted_block)

        block_metrics.append(
            {
                "block_index": b,
                "n_valid": n_valid,
                "n_committed": n_frozen_valid,
                "complete": block_complete,
                "steps_executed": n_steps_block,
                "revisions_before_commit": revisions_before_commit,
                "mean_final_entropy": float(last_ent[valid].mean().item()),
                "mean_final_confidence": float(last_scores[valid].mean().item()),
                "emitted_tokens": len(emitted_block),
                "uncommitted_argmax_preview": inf.decode(last_drawn[0, start:stop].tolist(), skip_special_tokens=False)
                if not block_complete
                else None,
            }
        )
        if stop_hit or not block_complete:
            break

    elapsed_s = time.perf_counter() - t0
    mean_fwd_ms = (
        sum(engine.forward_latencies_ms) / len(engine.forward_latencies_ms)
        if engine.forward_latencies_ms
        else 0.0
    )
    return DenoiseStepBudgetResult(
        text=inf.decode(generated, skip_special_tokens=False),
        token_ids=generated,
        committed_mask_per_block=committed_masks,
        incomplete_blocks=incomplete_blocks,
        total_blocks=total_blocks,
        committed_tokens=committed_tokens,
        active_positions_total=active_positions_total,
        forward_passes=forward_passes,
        elapsed_s=elapsed_s,
        ttfo_s=ttfo_s if ttfo_s is not None else elapsed_s,
        mean_forward_ms=mean_fwd_ms,
        estimated_flops=total_flops,
        stop_hit=stop_hit,
        block_intermediate_metrics=block_metrics,
    )


# Upstream sampler implementations (Triton-free) mirroring basil_infer/samplers.py
DECODE_MODES = {
    "stepwise": ("stepwise", {}),
    "lossless": ("eb_ssd", dict(gamma_draft=10.0, k_min=4, k_max=4, gamma_free=0.0, tau_free=0.0, mix_order=True)),
    "prefix_eb": ("eb_ssd", dict(gamma_draft=1.0, k_min=1, k_max=6, gamma_free=0.15, tau_free=0.15, max_free=6, mix_order=False)),
    "gated_of": ("gated_of", dict(k_min=3, k_max=11, tau_of=0.80, max_gap=0.25, tau_draft=1.20, gamma_free=0.15, tau_free=0.15, max_free=6)),
    "gated_of_nofree": ("gated_of", dict(k_min=3, k_max=11, tau_of=0.80, max_gap=0.25, tau_draft=1.20, gamma_free=0.0, tau_free=0.0)),
    "ancestral": ("ancestral", dict(steps_per_block=32, temperature=0.0)),
}


@torch.no_grad()
def _run_eb_ssd(
    engine: PyTorchBlockEngine,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    gamma_draft: float,
    k_min: int,
    k_max: int,
    gamma_free: float,
    tau_free: float,
    max_free: int = 6,
    mix_order: bool = False,
) -> tuple[list[int], dict[str, Any]]:
    t0 = time.perf_counter()
    ttfo_s: float | None = None
    inf = engine.inf
    device = engine.device
    B_sz = engine.B_sz
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), engine.max_seq - p_len)
    if budget <= 0:
        return [], {"forward_passes": 0, "ttfo_s": 0.0, "elapsed_s": 0.0, "verify_iters": 0, "mix_order_hits": 0}

    engine.reset_cache()
    end_pos = p_len + budget
    x0 = torch.full((1, engine.max_seq), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    first_block = p_len // B_sz
    last_block = (end_pos - 1) // B_sz
    ts = torch.linspace(1.0, 0.0, B_sz + 1, device=device)
    alphas = inf.noise.alpha_t(ts)
    max_b = max(engine.buckets)
    generated: list[int] = []

    nodes_xt_buf = torch.empty((max_b, B_sz), dtype=torch.long, device=device)
    nodes_alpha_buf = torch.empty((max_b, 1), dtype=torch.float32, device=device)
    d_cur = torch.empty(B_sz, dtype=torch.long, device=device)
    c_cur = torch.empty(B_sz, dtype=torch.float32, device=device)
    ent_cur = torch.empty(B_sz, dtype=torch.float32, device=device)
    lat_cur_buf = torch.empty((1, B_sz, engine.hidden_size), dtype=engine.dtype, device=device)

    forward_passes = 0
    verify_iters = 0
    mix_order_hits = 0
    total_free_commits = 0
    total_accepted = 0

    for b in range(first_block, last_block + 1):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if engine.cache_len < lo:
            forward_passes += engine.extend_cache(x0, lo)

        cols = torch.arange(lo, hi, device=device)
        valid = (cols >= p_len) & (cols < end_pos)
        n_open = int(valid.sum().item())
        if n_open == 0:
            continue

        xt = torch.where(valid.unsqueeze(0), fresh_noise_tokens(inf, (1, B_sz)), x0[:, lo:hi])
        frozen = torch.zeros(B_sz, dtype=torch.bool, device=device)
        step = 0
        d0, c0, e0, lat0 = engine.forward_block(xt, b, alphas[0:1].reshape(1, 1), None)
        forward_passes += 1
        if ttfo_s is None:
            ttfo_s = time.perf_counter() - t0
        d_cur.copy_(d0[0])
        c_cur.copy_(c0[0])
        ent_cur.copy_(e0[0])
        lat_cur_buf.copy_(lat0[0:1])

        while n_open > 0:
            open_pos = valid & ~frozen
            masked_c = c_cur.masked_fill(~open_pos, float("-inf"))
            _, sort_idx = torch.sort(masked_c, dim=0, descending=True, stable=True)
            k_scan = min(n_open, max_free + k_max + 2)
            top_idx = sort_idx[:k_scan]
            cand_all = top_idx.tolist()
            ent_vals = ent_cur[top_idx].tolist()
            d_vals = d_cur[top_idx].tolist()

            n_free = 1
            if tau_free > 0.0 and gamma_free > 0.0 and len(cand_all) > 1:
                h_sum = ent_vals[0]
                h_max = ent_vals[0]
                if ent_vals[0] <= tau_free:
                    for idx_c in range(1, min(len(cand_all), max_free)):
                        hv = ent_vals[idx_c]
                        if hv > tau_free:
                            break
                        nh_sum = h_sum + hv
                        nh_max = max(h_max, hv)
                        if (nh_sum - nh_max) <= gamma_free:
                            n_free += 1
                            h_sum, h_max = nh_sum, nh_max
                        else:
                            break

            rem_cands = ent_vals[n_free:]
            if not rem_cands:
                m = 0
            elif gamma_draft <= 0.0 or k_min == k_max:
                m = min(k_max, len(rem_cands))
            else:
                m = min(k_min, len(rem_cands))
                h_sum = sum(rem_cands[:m])
                h_max = max(rem_cands[:m]) if m > 0 else 0.0
                for idx_c in range(m, min(k_max, len(rem_cands))):
                    hv = rem_cands[idx_c]
                    nh_sum = h_sum + hv
                    nh_max = max(h_max, hv)
                    if (nh_sum - nh_max) <= gamma_draft:
                        m += 1
                        h_sum, h_max = nh_sum, nh_max
                    else:
                        break

            free_idx = top_idx[:n_free]
            xt[0, free_idx] = d_cur[free_idx]
            frozen[free_idx] = True
            step += n_free
            n_open -= n_free
            total_free_commits += max(0, n_free - 1)

            if n_open <= 0:
                verify_iters += 1
                total_accepted += n_free
                break

            m = min(m, (max_b // 2) if mix_order else (max_b - 1), n_open)
            draft_pos = cand_all[n_free : n_free + m]
            draft_tok = d_vals[n_free : n_free + m]

            need_leaf = n_open > m
            n_primary = (m + 1) if need_leaf else m
            nodes_xt_buf[0].copy_(xt[0])
            nodes_alpha_buf[0, 0] = alphas[min(step, B_sz - 1)]
            for j in range(1, n_primary):
                nodes_xt_buf[j].copy_(nodes_xt_buf[j - 1])
                nodes_xt_buf[j, draft_pos[j - 1]] = draft_tok[j - 1]
                nodes_alpha_buf[j, 0] = alphas[min(step + j, B_sz - 1)]

            n_nodes = n_primary
            mix_map: dict[int, int] = {}
            if mix_order and m >= 2:
                for j in range(0, m - 1):
                    if step + j + 1 < B_sz and n_nodes < max_b:
                        nodes_xt_buf[n_nodes].copy_(nodes_xt_buf[j])
                        nodes_xt_buf[n_nodes, draft_pos[j + 1]] = draft_tok[j + 1]
                        nodes_alpha_buf[n_nodes, 0] = alphas[step + j + 1]
                        mix_map[j] = n_nodes
                        n_nodes += 1

            drawn_batch, scores_batch, ent_batch, lat_out = engine.forward_block(
                nodes_xt_buf[:n_nodes], b, nodes_alpha_buf[:n_nodes], lat_cur_buf
            )
            forward_passes += 1

            open_mat = (valid & ~frozen).unsqueeze(0).expand(m, -1).clone()
            for j in range(1, m):
                open_mat[j, draft_pos[:j]] = False
            pred_pos_vec = scores_batch[:m].masked_fill(~open_mat, float("-inf")).argmax(dim=1)
            pred_tok_vec = drawn_batch[:m].gather(1, pred_pos_vec.unsqueeze(1)).squeeze(1)
            pred_pos_list = pred_pos_vec.tolist()
            pred_tok_list = pred_tok_vec.tolist()

            accepted_extra = 0
            next_node_idx = 0
            matched_all = True
            for j in range(m):
                p_pos = pred_pos_list[j]
                p_tok = pred_tok_list[j]
                if p_pos == draft_pos[j] and p_tok == draft_tok[j]:
                    xt[0, p_pos] = p_tok
                    frozen[p_pos] = True
                    step += 1
                    n_open -= 1
                    accepted_extra += 1
                else:
                    if mix_order and j in mix_map and p_pos == draft_pos[j + 1] and p_tok == draft_tok[j + 1]:
                        xt[0, p_pos] = p_tok
                        frozen[p_pos] = True
                        step += 1
                        n_open -= 1
                        accepted_extra += 1
                        mix_order_hits += 1
                        next_node_idx = mix_map[j]
                        matched_all = False
                        break
                    next_node_idx = j
                    matched_all = False
                    break

            verify_iters += 1
            total_accepted += n_free + accepted_extra
            if matched_all:
                if not need_leaf:
                    break
                next_node_idx = m

            d_cur.copy_(drawn_batch[next_node_idx])
            c_cur.copy_(scores_batch[next_node_idx])
            ent_cur.copy_(ent_batch[next_node_idx])
            lat_cur_buf.copy_(lat_out[next_node_idx : next_node_idx + 1])

        x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
        start = max(p_len, lo) - lo
        stop = min(end_pos, hi) - lo
        toks = x0[0, lo + start : lo + stop].tolist()
        if inf.stop_id in toks:
            generated.extend(toks[: toks.index(inf.stop_id)])
            break
        generated.extend(toks)

    elapsed_s = time.perf_counter() - t0
    return generated, {
        "forward_passes": forward_passes,
        "ttfo_s": ttfo_s if ttfo_s is not None else elapsed_s,
        "elapsed_s": elapsed_s,
        "verify_iters": verify_iters,
        "mix_order_hits": mix_order_hits,
        "total_free_commits": total_free_commits,
        "total_accepted": total_accepted,
    }


@torch.no_grad()
def _run_gated_of(
    engine: PyTorchBlockEngine,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    k_min: int = 3,
    k_max: int = 11,
    tau_of: float = 0.80,
    max_gap: float = 0.25,
    tau_draft: float = 1.20,
    gamma_free: float = 0.0,
    tau_free: float = 0.0,
    max_free: int = 6,
) -> tuple[list[int], dict[str, Any]]:
    t0 = time.perf_counter()
    ttfo_s: float | None = None
    inf = engine.inf
    device = engine.device
    B_sz = engine.B_sz
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), engine.max_seq - p_len)
    if budget <= 0:
        return [], {"forward_passes": 0, "ttfo_s": 0.0, "elapsed_s": 0.0, "verify_iters": 0}

    engine.reset_cache()
    end_pos = p_len + budget
    x0 = torch.full((1, engine.max_seq), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    first_block = p_len // B_sz
    last_block = (end_pos - 1) // B_sz
    ts = torch.linspace(1.0, 0.0, B_sz + 1, device=device)
    alphas = inf.noise.alpha_t(ts)
    max_b = max(engine.buckets)
    generated: list[int] = []

    nodes_xt_buf = torch.empty((max_b, B_sz), dtype=torch.long, device=device)
    nodes_alpha_buf = torch.empty((max_b, 1), dtype=torch.float32, device=device)
    d_cur = torch.empty(B_sz, dtype=torch.long, device=device)
    c_cur = torch.empty(B_sz, dtype=torch.float32, device=device)
    ent_cur = torch.empty(B_sz, dtype=torch.float32, device=device)
    lat_cur_buf = torch.empty((1, B_sz, engine.hidden_size), dtype=engine.dtype, device=device)

    forward_passes = 0
    verify_iters = 0
    total_free_commits = 0
    total_accepted = 0

    for b in range(first_block, last_block + 1):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if engine.cache_len < lo:
            forward_passes += engine.extend_cache(x0, lo)

        cols = torch.arange(lo, hi, device=device)
        valid = (cols >= p_len) & (cols < end_pos)
        n_open = int(valid.sum().item())
        if n_open == 0:
            continue

        xt = torch.where(valid.unsqueeze(0), fresh_noise_tokens(inf, (1, B_sz)), x0[:, lo:hi])
        frozen = torch.zeros(B_sz, dtype=torch.bool, device=device)
        step = 0
        d0, c0, e0, lat0 = engine.forward_block(xt, b, alphas[0:1].reshape(1, 1), None)
        forward_passes += 1
        if ttfo_s is None:
            ttfo_s = time.perf_counter() - t0
        d_cur.copy_(d0[0])
        c_cur.copy_(c0[0])
        ent_cur.copy_(e0[0])
        lat_cur_buf.copy_(lat0[0:1])

        while n_open > 0:
            open_pos = valid & ~frozen
            masked_c = c_cur.masked_fill(~open_pos, float("-inf"))
            _, sort_idx = torch.sort(masked_c, dim=0, descending=True, stable=True)
            k_scan = min(n_open, max_free + k_max + 2)
            top_idx = sort_idx[:k_scan]
            cand_all = top_idx.tolist()
            ent_vals = ent_cur[top_idx].tolist()
            d_vals = d_cur[top_idx].tolist()

            n_free = 1
            if tau_free > 0.0 and gamma_free > 0.0 and len(cand_all) > 1:
                h_sum = ent_vals[0]
                h_max = ent_vals[0]
                if ent_vals[0] <= tau_free:
                    for idx_c in range(1, min(len(cand_all), max_free)):
                        hv = ent_vals[idx_c]
                        if hv > tau_free:
                            break
                        nh_sum = h_sum + hv
                        nh_max = max(h_max, hv)
                        if (nh_sum - nh_max) <= gamma_free:
                            n_free += 1
                            h_sum, h_max = nh_sum, nh_max
                        else:
                            break

            free_idx = top_idx[:n_free]
            xt[0, free_idx] = d_cur[free_idx]
            frozen[free_idx] = True
            step += n_free
            n_open -= n_free
            total_free_commits += max(0, n_free - 1)

            if n_open <= 0:
                verify_iters += 1
                total_accepted += n_free
                break

            rem_ents = ent_vals[n_free:]
            if tau_draft > 0.0 and k_min < k_max:
                m_dyn = 0
                for hv in rem_ents[:k_max]:
                    if hv <= tau_draft:
                        m_dyn += 1
                    else:
                        break
                m = max(k_min, min(k_max, m_dyn + 1))
            else:
                m = k_max
            m = min(m, max_b - 1, n_open)
            draft_pos = cand_all[n_free : n_free + m]
            draft_tok = d_vals[n_free : n_free + m]

            need_leaf = n_open > m
            n_nodes = (m + 1) if need_leaf else m
            nodes_xt_buf[0].copy_(xt[0])
            nodes_alpha_buf[0, 0] = alphas[min(step, B_sz - 1)]
            for j in range(1, n_nodes):
                nodes_xt_buf[j].copy_(nodes_xt_buf[j - 1])
                nodes_xt_buf[j, draft_pos[j - 1]] = draft_tok[j - 1]
                nodes_alpha_buf[j, 0] = alphas[min(step + j, B_sz - 1)]

            drawn_batch, scores_batch, ent_batch, lat_out = engine.forward_block(
                nodes_xt_buf[:n_nodes], b, nodes_alpha_buf[:n_nodes], lat_cur_buf
            )
            forward_passes += 1

            open_mat = (valid & ~frozen).unsqueeze(0).expand(m, -1).clone()
            for j in range(1, m):
                open_mat[j, draft_pos[:j]] = False
            masked_s = scores_batch[:m].masked_fill(~open_mat, float("-inf"))
            pred_pos_vec = masked_s.argmax(dim=1)
            pred_score_vec = masked_s.gather(1, pred_pos_vec.unsqueeze(1)).squeeze(1)
            pred_tok_vec = drawn_batch[:m].gather(1, pred_pos_vec.unsqueeze(1)).squeeze(1)

            dpos_t = torch.tensor(draft_pos, dtype=torch.long, device=device)
            v_tok_vec = drawn_batch[:m].gather(1, dpos_t.unsqueeze(1)).squeeze(1)
            v_score_vec = scores_batch[:m].gather(1, dpos_t.unsqueeze(1)).squeeze(1)
            v_ent_vec = ent_batch[:m].gather(1, dpos_t.unsqueeze(1)).squeeze(1)

            pred_pos_list = pred_pos_vec.tolist()
            pred_score_list = pred_score_vec.tolist()
            pred_tok_list = pred_tok_vec.tolist()
            v_tok_list = v_tok_vec.tolist()
            v_score_list = v_score_vec.tolist()
            v_ent_list = v_ent_vec.tolist()

            accepted_extra = 0
            next_node_idx = 0
            matched_all = True
            for j in range(m):
                dp, dt = draft_pos[j], draft_tok[j]
                exact_ok = (pred_pos_list[j] == dp) and (pred_tok_list[j] == dt)
                gated_of_ok = (
                    (v_tok_list[j] == dt)
                    and (v_ent_list[j] <= tau_of)
                    and ((pred_score_list[j] - v_score_list[j]) <= max_gap)
                )
                if exact_ok or gated_of_ok:
                    xt[0, dp] = dt
                    frozen[dp] = True
                    step += 1
                    n_open -= 1
                    accepted_extra += 1
                else:
                    next_node_idx = j
                    matched_all = False
                    break

            verify_iters += 1
            total_accepted += n_free + accepted_extra
            if matched_all:
                if not need_leaf:
                    break
                next_node_idx = m

            d_cur.copy_(drawn_batch[next_node_idx])
            c_cur.copy_(scores_batch[next_node_idx])
            ent_cur.copy_(ent_batch[next_node_idx])
            lat_cur_buf.copy_(lat_out[next_node_idx : next_node_idx + 1])

        x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
        start = max(p_len, lo) - lo
        stop = min(end_pos, hi) - lo
        toks = x0[0, lo + start : lo + stop].tolist()
        if inf.stop_id in toks:
            generated.extend(toks[: toks.index(inf.stop_id)])
            break
        generated.extend(toks)

    elapsed_s = time.perf_counter() - t0
    return generated, {
        "forward_passes": forward_passes,
        "ttfo_s": ttfo_s if ttfo_s is not None else elapsed_s,
        "elapsed_s": elapsed_s,
        "verify_iters": verify_iters,
        "total_free_commits": total_free_commits,
        "total_accepted": total_accepted,
    }


@torch.no_grad()
def _run_ancestral_pure(
    engine: PyTorchBlockEngine,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    steps_per_block: int = 32,
    temperature: float = 0.0,
) -> tuple[list[int], dict[str, Any]]:
    """Pure-PyTorch ancestral uniform-state diffusion matching ``samplers.generate_ancestral``."""
    t0 = time.perf_counter()
    ttfo_s: float | None = None
    inf = engine.inf
    device = engine.device
    B_sz = engine.B_sz
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), engine.max_seq - p_len)
    if budget <= 0:
        return [], {"forward_passes": 0, "ttfo_s": 0.0, "elapsed_s": 0.0}

    engine.reset_cache()
    end_pos = p_len + budget
    max_len = ((end_pos + B_sz - 1) // B_sz) * B_sz
    x0 = torch.full((1, max(max_len, engine.max_seq)), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    first_block = p_len // B_sz
    last_block = (end_pos - 1) // B_sz
    ts = torch.linspace(1.0, 0.0, steps_per_block + 1, device=device)
    use_f64 = bool(inf.args.sampling_use_float64)
    generated: list[int] = []
    forward_passes = 0

    for b in range(first_block, last_block + 1):
        lo, hi = b * B_sz, (b + 1) * B_sz
        if engine.cache_len < lo:
            forward_passes += engine.extend_cache(x0, lo)

        cols = torch.arange(lo, hi, device=device)
        valid = ((cols >= p_len) & (cols < end_pos)).unsqueeze(0)
        if not bool(valid.any()):
            continue

        xt = torch.where(valid, fresh_noise_tokens(inf, (1, B_sz)), x0[:, lo:hi])
        latent = None
        for step in range(steps_per_block):
            alpha_t = inf.noise.alpha_t(ts[step]).reshape(1, 1)
            alpha_s = inf.noise.alpha_t(ts[step + 1]).reshape(1, 1)
            drawn_greedy, _, _, lat_out, logits = engine.forward_block(
                xt, b, alpha_t, latent, return_logits=True
            )
            latent = lat_out if inf.loophole else None
            forward_passes += 1
            if ttfo_s is None:
                ttfo_s = time.perf_counter() - t0
            if step == steps_per_block - 1:
                drawn = drawn_greedy
            else:
                if temperature == 0.0:
                    probs = F.one_hot(logits.argmax(dim=-1), inf.vocab_size).to(
                        torch.float64 if use_f64 else torch.float32
                    )
                else:
                    probs = F.softmax((logits.float() / temperature), dim=-1)
                    if use_f64:
                        probs = probs.to(torch.float64)
                p_xt = torch.gather(probs, -1, xt.unsqueeze(-1)).squeeze(-1)
                at = alpha_t.expand_as(p_xt).to(probs.dtype)
                as_ = alpha_s.expand_as(p_xt).to(probs.dtype)
                denom = at * inf.vocab_size * p_xt + (1.0 - at)
                gumbel = 1e-10 - (torch.rand_like(probs) + 1e-10).log()
                sampled_x0 = (probs / gumbel).argmax(dim=-1)
                thresh = torch.rand_like(p_xt)
                alpha_ts = at / as_
                u_prob = ((1.0 - alpha_ts) * (1.0 - as_) / denom).clamp(0.0, 1.0)
                k_prob = ((at * inf.vocab_size * p_xt + alpha_ts - at) / denom).clamp(0.0, 1.0)
                u_draw = torch.randint(0, inf.vocab_size, xt.shape, device=device)
                keep_or_res = torch.where((u_prob + k_prob).clamp(max=1.0) > thresh, xt, sampled_x0)
                drawn = torch.where(u_prob > thresh, u_draw, keep_or_res)
            xt = torch.where(valid, drawn, xt)

        x0[:, lo:hi] = torch.where(valid, xt, x0[:, lo:hi])
        start = max(p_len, lo) - lo
        stop = min(end_pos, hi) - lo
        toks = x0[0, lo + start : lo + stop].tolist()
        if inf.stop_id in toks:
            generated.extend(toks[: toks.index(inf.stop_id)])
            break
        generated.extend(toks)

    elapsed_s = time.perf_counter() - t0
    return generated, {
        "forward_passes": forward_passes,
        "ttfo_s": ttfo_s if ttfo_s is not None else elapsed_s,
        "elapsed_s": elapsed_s,
    }


@torch.no_grad()
def run_mode_generation(
    engine: PyTorchBlockEngine,
    prompt: str | list[int],
    *,
    mode: str = "stepwise",
    max_new_tokens: int = 128,
    think: bool = True,
    seed: int = 42,
    load_time_s: float = 0.0,
    checkpoint: str = "Rhine-AI/basil-1b",
    revision: str | None = None,
    quantization: str = "none",
    steps_per_block: int | None = None,
) -> tuple[str, list[int], RunProfile]:
    """Run any supported decoding mode and return ``(text, token_ids, RunProfile)``."""
    if mode not in DECODE_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; valid={sorted(DECODE_MODES)}")

    reset_vram_peaks(engine.device)
    torch.manual_seed(seed)
    if engine.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    inf = engine.inf
    prompt_ids = (
        inf.build_prompt(prompt, max_new_tokens, think=think)
        if isinstance(prompt, str)
        else list(prompt)
    )
    kind, kw = DECODE_MODES[mode]
    kw = dict(kw)

    if kind == "stepwise":
        res = run_budgeted_generation(
            engine,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            think=think,
            steps_per_block=steps_per_block or engine.B_sz,
            commit_k_per_step=1,
            seed=seed,
        )
        tok_ids = res.token_ids
        text = res.text
        fwd = res.forward_passes
        ttfo_s = res.ttfo_s
        elapsed_s = res.elapsed_s
        extra: dict[str, Any] = {
            "incomplete_blocks": res.incomplete_blocks,
            "committed_tokens": res.committed_tokens,
            "estimated_flops": res.estimated_flops,
            "stop_hit": res.stop_hit,
        }
    elif kind == "eb_ssd":
        tok_ids, st = _run_eb_ssd(engine, prompt_ids, max_new_tokens=max_new_tokens, **kw)
        text = inf.decode(tok_ids, skip_special_tokens=False)
        fwd = st["forward_passes"]
        ttfo_s = st["ttfo_s"]
        elapsed_s = st["elapsed_s"]
        extra = {k: v for k, v in st.items() if k not in ("forward_passes", "ttfo_s", "elapsed_s")}
    elif kind == "gated_of":
        tok_ids, st = _run_gated_of(engine, prompt_ids, max_new_tokens=max_new_tokens, **kw)
        text = inf.decode(tok_ids, skip_special_tokens=False)
        fwd = st["forward_passes"]
        ttfo_s = st["ttfo_s"]
        elapsed_s = st["elapsed_s"]
        extra = {k: v for k, v in st.items() if k not in ("forward_passes", "ttfo_s", "elapsed_s")}
    else:
        if steps_per_block is not None:
            kw["steps_per_block"] = int(steps_per_block)
        tok_ids, st = _run_ancestral_pure(engine, prompt_ids, max_new_tokens=max_new_tokens, **kw)
        text = inf.decode(tok_ids, skip_special_tokens=False)
        fwd = st["forward_passes"]
        ttfo_s = st["ttfo_s"]
        elapsed_s = st["elapsed_s"]
        extra = {}

    extra["kv_cache_mib"] = round(engine.kv_cache_bytes() / (1024**2), 3)
    mean_fwd_ms = (
        sum(engine.forward_latencies_ms) / len(engine.forward_latencies_ms)
        if engine.forward_latencies_ms
        else 0.0
    )
    mem = snapshot_memory(engine.device)
    profile = RunProfile(
        checkpoint=checkpoint,
        revision=revision,
        device=str(engine.device),
        dtype=str(engine.dtype).replace("torch.", ""),
        quantization=quantization,
        mode=mode,
        max_seq=engine.max_seq,
        loops=engine.n_loops,
        prompt_tokens=len(prompt_ids),
        generated_tokens=len(tok_ids),
        forward_passes=fwd,
        load_time_s=round(load_time_s, 3),
        ttfo_s=round(ttfo_s, 4),
        elapsed_s=round(elapsed_s, 4),
        mean_forward_ms=round(mean_fwd_ms, 2),
        tokens_per_second=round(len(tok_ids) / max(elapsed_s, 1e-6), 2),
        tokens_per_forward=round(len(tok_ids) / max(fwd, 1), 3),
        memory=mem,
        extra=extra,
    )
    return text, tok_ids, profile
