"""Matched architecture controls for LT-RLENS-01: UntiedChase and CodaChase.

All models preserve the exact tokenization, embedding, Block (centered LayerNorm +
GELU), and readout conventions of `research_gym.scripts.loopscope_toy.LoopedChase`
so tied vs untied, parameter-matched vs width-matched, and prelude/core/coda
comparisons hold data and optimization identical.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import math
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from research_gym.scripts.loopscope_toy import Block, LoopedChase
from research_gym.scripts.rlens3050 import ForwardAs


class UntiedChase(nn.Module):
    """Untied-weight control matching LoopedChase width and effective depth."""

    def __init__(self, n_nodes: int = 16, d: int = 128, layers: int = 2, heads: int = 4, max_loops: int = 8):
        super().__init__()
        self.n_nodes = n_nodes
        self.d = d
        self.layers = layers
        self.heads = heads
        self.max_loops = max_loops
        self.tok = nn.Embedding(n_nodes + 17, d)
        self.dst = nn.Embedding(n_nodes, d)
        self.pos = nn.Embedding(n_nodes + 3, d)
        self.injects = nn.ModuleList([nn.LayerNorm(d) for _ in range(max_loops)])
        self.steps = nn.ModuleList(
            [nn.ModuleList([Block(d, heads) for _ in range(layers)]) for _ in range(max_loops)]
        )
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_nodes)

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.ln_f(h))

    def forward(self, tokens: torch.Tensor, n_loops: int) -> torch.Tensor:
        if n_loops > self.max_loops:
            raise ValueError(f"UntiedChase supports at most {self.max_loops} loops, got {n_loops}")
        n = self.n_nodes
        edges = tokens[:, :2 * n].reshape(tokens.shape[0], n, 2)
        h = torch.cat([self.tok(edges[..., 0]) + self.dst(edges[..., 1]), self.tok(tokens[:, 2 * n:])], 1)
        e = h + self.pos(torch.arange(h.shape[1], device=tokens.device))
        h = torch.zeros_like(e)
        states = []
        for t in range(n_loops):
            h = self.injects[t](h) + e
            for blk in self.steps[t]:
                h = blk(h)
            states.append(h[:, -1])
        return torch.stack(states)


class CodaChase(nn.Module):
    """Prelude / Recurrent Core / Coda variant of LoopedChase for Phase C/E."""

    def __init__(
        self,
        n_nodes: int = 16,
        d: int = 128,
        prelude_layers: int = 1,
        core_layers: int = 2,
        coda_layers: int = 2,
        heads: int = 4,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.d = d
        self.prelude_layers = prelude_layers
        self.core_layers = core_layers
        self.coda_layers = coda_layers
        self.heads = heads
        self.tok = nn.Embedding(n_nodes + 17, d)
        self.dst = nn.Embedding(n_nodes, d)
        self.pos = nn.Embedding(n_nodes + 3, d)
        self.prelude = nn.ModuleList([Block(d, heads) for _ in range(prelude_layers)])
        self.inject = nn.LayerNorm(d)
        self.core = nn.ModuleList([Block(d, heads) for _ in range(core_layers)])
        self.coda = nn.ModuleList([Block(d, heads) for _ in range(coda_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_nodes)

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.ln_f(h))

    def apply_coda(self, h_full: torch.Tensor) -> torch.Tensor:
        for blk in self.coda:
            h_full = blk(h_full)
        return h_full

    def forward(self, tokens: torch.Tensor, n_loops: int, return_coda_states: bool = False) -> torch.Tensor:
        n = self.n_nodes
        edges = tokens[:, :2 * n].reshape(tokens.shape[0], n, 2)
        h = torch.cat([self.tok(edges[..., 0]) + self.dst(edges[..., 1]), self.tok(tokens[:, 2 * n:])], 1)
        e = h + self.pos(torch.arange(h.shape[1], device=tokens.device))
        for blk in self.prelude:
            e = blk(e)
        h = torch.zeros_like(e)
        core_states = []
        coda_states = []
        for _ in range(n_loops):
            h = self.inject(h) + e
            for blk in self.core:
                h = blk(h)
            core_states.append(h[:, -1])
            if return_coda_states:
                hc = self.apply_coda(h)
                coda_states.append(hc[:, -1])
        if return_coda_states:
            return torch.stack(coda_states)
        hc = self.apply_coda(h)
        # Return [n_loops, B, d] where entry -1 is post-coda final cursor state,
        # matching LoopedChase's `model.readout(model(tokens, loops)[-1])` contract.
        out = core_states[:-1] + [hc[:, -1]]
        return torch.stack(out)


def _make_relp_ln(m: nn.LayerNorm):
    def ln(x: torch.Tensor) -> torch.Tensor:
        value = F.layer_norm(x, m.normalized_shape, m.weight, m.bias, m.eps)
        dims = tuple(range(x.ndim - len(m.normalized_shape), x.ndim))
        z = x - x.mean(dims, keepdim=True)
        proxy = z * (z.square().mean(dims, keepdim=True) + m.eps).rsqrt().detach()
        if m.weight is not None:
            proxy = proxy * m.weight
        if m.bias is not None:
            proxy = proxy + m.bias
        return ForwardAs.apply(value.detach(), proxy)

    return ln


def _relp_gelu(original_gelu, x: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    value = original_gelu(x, approximate=approximate)
    if approximate == "tanh":
        factor = 0.5 * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
    elif approximate == "none":
        factor = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
    else:
        raise ValueError(approximate)
    return ForwardAs.apply(value.detach(), x * factor.detach())


@contextmanager
def scoped_relevance_rules(model: nn.Module, scope: str = "all"):
    """Apply centered LayerNorm + GELU RelP rules to all/core_only/coda_only/none.

    For `core_only` and `coda_only` on CodaChase, patches Block.forward locally so
    F.gelu only uses the RelP proxy inside the targeted submodule set while leaving
    the other region under exact ordinary VJP.
    """
    if scope == "none":
        yield
        return
    if scope not in ("all", "core_only", "coda_only"):
        raise ValueError(f"unsupported scope: {scope}")

    original_gelu = F.gelu

    if scope == "all":
        with ExitStack() as stack:
            for m in model.modules():
                if isinstance(m, nn.LayerNorm):
                    stack.enter_context(patch.object(m, "forward", _make_relp_ln(m)))
            stack.enter_context(patch.object(F, "gelu", lambda x, approximate="none": _relp_gelu(original_gelu, x, approximate)))
            yield
        return

    if not isinstance(model, CodaChase):
        raise ValueError("core_only/coda_only scopes require CodaChase")

    target_blocks = list(model.core) if scope == "core_only" else list(model.coda)
    target_lns: list[nn.LayerNorm] = []
    if scope == "core_only":
        target_lns.append(model.inject)
        for blk in model.core:
            target_lns.extend([blk.ln1, blk.ln2])
    else:
        for blk in model.coda:
            target_lns.extend([blk.ln1, blk.ln2])
        target_lns.append(model.ln_f)

    def make_relp_block(blk: Block):
        def fwd(x: torch.Tensor) -> torch.Tensor:
            b, t, d = x.shape
            q, k, v = blk.qkv(blk.ln1(x)).view(b, t, 3, blk.heads, d // blk.heads).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
            x = x + blk.proj(a)
            return x + blk.fc2(_relp_gelu(original_gelu, blk.fc1(blk.ln2(x))))

        return fwd

    with ExitStack() as stack:
        for ln_mod in target_lns:
            stack.enter_context(patch.object(ln_mod, "forward", _make_relp_ln(ln_mod)))
        for blk in target_blocks:
            stack.enter_context(patch.object(blk, "forward", make_relp_block(blk)))
        yield


def trace_any(model: nn.Module, tokens: torch.Tensor, loops: int, relp_scope: str = "none", grad: bool = False, shift=None):
    """Unified trace across LoopedChase, UntiedChase, and CodaChase."""
    states, delivered = [], []

    def make_hook():
        def hook(_module, _args, x):
            if shift is not None and len(states) == shift[0]:
                y = x.clone()
                if shift[1].ndim == 1:
                    y[:, -1] = y[:, -1] + shift[1]
                    delivered.append((y[:, -1] - x[:, -1]).norm(dim=-1))
                elif shift[1].ndim == 2:
                    # Per-example cursor shift [B, d]
                    y[:, -1] = y[:, -1] + shift[1]
                    delivered.append((y[:, -1] - x[:, -1]).norm(dim=-1))
                else:
                    # Full residual shift [B, T, d]
                    y = y + shift[1]
                    delivered.append((y - x).flatten(1).norm(dim=-1))
                x = y
            if grad and not x.requires_grad:
                x.requires_grad_(True)
            states.append(x)
            return x

        return hook

    if shift is not None and not 0 <= shift[0] < loops:
        raise ValueError("shift site outside trace")

    handles = []
    if isinstance(model, LoopedChase):
        handles.append(model.core[-1].register_forward_hook(make_hook()))
    elif isinstance(model, UntiedChase):
        for t in range(loops):
            handles.append(model.steps[t][-1].register_forward_hook(make_hook()))
    elif isinstance(model, CodaChase):
        handles.append(model.core[-1].register_forward_hook(make_hook()))
    else:
        raise TypeError(f"unsupported model class: {type(model)}")

    try:
        with scoped_relevance_rules(model, scope=relp_scope):
            logits = model.readout(model(tokens, loops)[-1])
    finally:
        for h in handles:
            h.remove()

    if len(states) != loops or (shift is not None and len(delivered) != 1):
        raise RuntimeError(f"loop hook contract violated: got {len(states)} states for {loops} loops")
    return logits, states, delivered


def load_chase_checkpoint(path, device: str = "cpu"):
    """Load LoopedChase, UntiedChase, or CodaChase checkpoint strictly."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    arch = cfg.get("arch", "LoopedChase")
    if arch == "LoopedChase":
        model = LoopedChase(cfg["n_nodes"], cfg["d"], cfg["layers"], cfg["heads"])
    elif arch == "UntiedChase":
        model = UntiedChase(cfg["n_nodes"], cfg["d"], cfg["layers"], cfg["heads"], cfg.get("max_loops", cfg["loops"]))
    elif arch == "CodaChase":
        model = CodaChase(
            cfg["n_nodes"],
            cfg["d"],
            cfg["prelude_layers"],
            cfg["core_layers"],
            cfg["coda_layers"],
            cfg["heads"],
        )
    else:
        raise ValueError(f"unknown arch: {arch}")
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, cfg
