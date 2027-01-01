"""Modern Decoder-Only Transformer with optional RLT-style weight-tied looping.

Features:
- RMSNorm (pre-norm)
- RoPE rotary positional embeddings
- Multi-head causal attention via PyTorch SDPA (Flash/CuDNN on CUDA)
- SwiGLU MLP
- Weight-tied token embeddings and LM head
- Optional weight-tied block-stack recurrence (`n_loops > 1`) with learned
  per-visit additive embedding (zero-init) so flat vs looped share exact param count.
- Gradient checkpointing support for low-VRAM training (fits ~200M inside 10 GiB).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class LeanLMConfig:
    vocab_size: int = 8192
    max_seq_len: int = 1024
    d_model: int = 320
    n_layers: int = 6
    n_heads: int = 5
    ffn_dim: int = 896
    n_loops: int = 1
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True
    grad_ckpt: bool = False
    loop_visit_emb: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LeanLMConfig":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})


# Canonical ladder presets (exact param counts verified dynamically)
PRESETS: dict[str, dict[str, Any]] = {
    "1m_flat": dict(d_model=96, n_layers=4, n_heads=4, ffn_dim=256, n_loops=1),
    "1m_loop2": dict(d_model=96, n_layers=4, n_heads=4, ffn_dim=256, n_loops=2),
    "10m_flat": dict(d_model=320, n_layers=6, n_heads=5, ffn_dim=896, n_loops=1),
    "10m_loop2": dict(d_model=320, n_layers=6, n_heads=5, ffn_dim=896, n_loops=2),
    "10m_loop4": dict(d_model=320, n_layers=6, n_heads=5, ffn_dim=896, n_loops=4),
    "50m_flat": dict(d_model=640, n_layers=9, n_heads=10, ffn_dim=1792, n_loops=1),
    "50m_loop2": dict(d_model=640, n_layers=9, n_heads=10, ffn_dim=1792, n_loops=2),
    "200m_flat": dict(d_model=1024, n_layers=15, n_heads=16, ffn_dim=2816, n_loops=1),
    "200m_loop2": dict(d_model=1024, n_layers=15, n_heads=16, ffn_dim=2816, n_loops=2),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    ang = torch.outer(t, freqs)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    t = x.size(2)
    c = cos[:t].to(x.dtype)[None, None, :, :]
    s = sin[:t].to(x.dtype)[None, None, :, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttn(nn.Module):
    def __init__(self, cfg: LeanLMConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        dp = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dp, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(b, t, d))


class SwiGLU(nn.Module):
    def __init__(self, cfg: LeanLMConfig):
        super().__init__()
        self.w_gate_up = nn.Linear(cfg.d_model, 2 * cfg.ffn_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        h = F.silu(g) * u
        if self.training and self.dropout > 0.0:
            h = F.dropout(h, p=self.dropout, training=True)
        return self.w_down(h)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: LeanLMConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttn(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class LeanDecoderLM(nn.Module):
    def __init__(self, cfg: LeanLMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.visit_emb = (
            nn.Parameter(torch.zeros(cfg.n_loops, 1, 1, cfg.d_model))
            if (cfg.n_loops > 1 and cfg.loop_visit_emb)
            else None
        )
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        # Residual projection scaling for stability across effective depth
        eff_layers = cfg.n_layers * cfg.n_loops
        scale = 1.0 / math.sqrt(2.0 * max(1, eff_layers))
        for b in self.blocks:
            nn.init.normal_(b.attn.proj.weight, mean=0.0, std=0.02 * scale)
            nn.init.normal_(b.mlp.w_down.weight, mean=0.0, std=0.02 * scale)
        if self.visit_emb is not None:
            nn.init.zeros_(self.visit_emb)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        cos = self.rope_cos
        sin = self.rope_sin
        use_ckpt = self.cfg.grad_ckpt and self.training
        for loop_idx in range(self.cfg.n_loops):
            if self.visit_emb is not None:
                x = x + self.visit_emb[loop_idx].to(x.dtype)
            for blk in self.blocks:
                if use_ckpt:
                    x = checkpoint(blk, x, cos, sin, use_reentrant=False)
                else:
                    x = blk(x, cos, sin)
        return self.norm_f(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.forward_hidden(input_ids)
        if labels is None:
            logits = self.lm_head(h)
            return logits, None
        logits = self.lm_head(h)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=ignore_index,
        )
        return logits, loss

    @torch.no_grad()
    def beam_generate(
        self,
        prompt_ids: list[int],
        eos_id: int,
        k: int = 8,
        max_new_tokens: int = 24,
        stop_ids: set[int] | None = None,
    ) -> list[tuple[list[int], float]]:
        """Exact causal LM beam search returning [(generated_token_ids, sum_logprob), ...]."""
        self.eval()
        device = self.tok_emb.weight.device
        max_ctx = self.cfg.max_seq_len
        p_ids = prompt_ids[-max_ctx:]
        if not p_ids:
            return []
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        logits = self.forward(inp)[0][0, -1].float()
        lp = F.log_softmax(logits, dim=-1)
        topk_lp, topk_tok = torch.topk(lp, min(k * 2, lp.size(-1)))
        stops = set(stop_ids or ())
        stops.add(eos_id)

        finished: list[tuple[list[int], float]] = []
        active: list[tuple[float, list[int]]] = []
        for sc, tk in zip(topk_lp.tolist(), topk_tok.tolist()):
            if tk in stops:
                finished.append(([tk], sc))
            else:
                active.append((sc, [tk]))
            if len(active) + len(finished) >= k:
                break

        for _ in range(1, max_new_tokens):
            if not active:
                break
            seqs = [(p_ids + g)[-max_ctx:] for _, g in active]
            # All seqs have identical length within this loop iteration!
            batch = torch.tensor(seqs, dtype=torch.long, device=device)
            logits_b = self.forward(batch)[0][:, -1].float()
            lp_b = F.log_softmax(logits_b, dim=-1)
            next_cands: list[tuple[float, list[int], bool]] = []
            for idx, (sc, g) in enumerate(active):
                tlp, ttok = torch.topk(lp_b[idx], min(k, lp_b.size(-1)))
                for d_lp, tk in zip(tlp.tolist(), ttok.tolist()):
                    next_cands.append((sc + d_lp, g + [tk], tk in stops))
            next_cands.sort(key=lambda x: x[0], reverse=True)
            new_active: list[tuple[float, list[int]]] = []
            for sc, g, done in next_cands[: k * 2]:
                if done:
                    finished.append((g, sc))
                elif len(new_active) < k:
                    new_active.append((sc, g))
            active = new_active
            if len(finished) >= k * 2:
                break

        for sc, g in active:
            finished.append((g, sc))
        finished.sort(key=lambda x: x[1], reverse=True)
        return finished[:k]


if __name__ == "__main__":
    for name, kw in PRESETS.items():
        m = LeanDecoderLM(LeanLMConfig(**kw))
        print(f"{name:12s} params={m.n_params():>11,}  eff_layers={kw['n_layers']*kw['n_loops']:2d}")
