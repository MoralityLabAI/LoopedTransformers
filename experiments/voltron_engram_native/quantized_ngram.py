"""Experimental per-row symmetric INT8 quantization for VoltronNgramPLE tables."""

from __future__ import annotations

import torch
import torch.nn as nn


class Int8NgramEmbedding(nn.Module):
    """Drop-in replacement for NgramEmbedding storing int8 weights + float16 row scales.

    Reduces 3.035B-parameter BF16 table footprint (~6.07 GB) to ~3.10 GB (int8 + fp16 scales).
    """

    def __init__(self, orig_embed: nn.Module, target_device: str | torch.device | None = None):
        super().__init__()
        self.vocab_size = orig_embed.vocab_size
        self.ngram_size = orig_embed.ngram_size
        self.context_len = orig_embed.context_len
        self.heads_per_ngram = orig_embed.heads_per_ngram
        self.n_heads = orig_embed.n_heads
        self.embed_dim = orig_embed.embed_dim
        self.base_bucket = orig_embed.base_bucket
        self.layer_index = orig_embed.layer_index
        self.seed = orig_embed.seed
        self.eos_token_id = orig_embed.eos_token_id
        self.pad_token_id = orig_embed.pad_token_id
        self.head_dim = orig_embed.head_dim
        self.total_rows = orig_embed.total_rows
        self._boundary_mask = orig_embed._boundary_mask
        self._shift_window = orig_embed._shift_window

        w = orig_embed.table.weight.detach()
        dev = torch.device(target_device) if target_device is not None else w.device
        # Quantize row-wise in chunks to keep peak extra RAM tiny
        n_rows, d = w.shape
        q = torch.empty((n_rows, d), dtype=torch.int8, device="cpu")
        s = torch.empty((n_rows, 1), dtype=torch.float16, device="cpu")
        chunk = 65536
        for start in range(0, n_rows, chunk):
            end = min(start + chunk, n_rows)
            blk = w[start:end].to("cpu", dtype=torch.float32)
            row_max = blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = row_max / 127.0
            q[start:end] = torch.clamp(torch.round(blk / scale), -127, 127).to(torch.int8)
            s[start:end] = scale.to(torch.float16)

        self.register_buffer("q_weight", q.to(dev))
        self.register_buffer("row_scale", s.to(dev))
        self.register_buffer("head_vocab_sizes", orig_embed.head_vocab_sizes.detach().to(dev))
        self.register_buffer("head_offsets", orig_embed.head_offsets.detach().to(dev))
        self.register_buffer("layer_multipliers", orig_embed.layer_multipliers.detach().to(dev))
        self.out_dtype = w.dtype

    def forward(
        self, input_ids: torch.Tensor, tok_hist: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ids = input_ids.long()
        B, L = ids.shape
        if tok_hist is not None and tok_hist.shape[0] == B:
            full_ids = torch.cat([tok_hist.to(ids.device, dtype=torch.long), ids], dim=1)
        else:
            full_ids = ids

        shifted = [self._shift_window(full_ids, s, L) for s in range(self.ngram_size)]
        mults = self.layer_multipliers.to(ids.device)
        v_sizes = self.head_vocab_sizes.to(ids.device)
        offs = self.head_offsets.to(ids.device)
        blocks = []
        for order in range(2, self.ngram_size + 1):
            lo = (order - 2) * self.heads_per_ngram
            hi = (order - 1) * self.heads_per_ngram
            mixed = shifted[0] * mults[0]
            for p in range(1, order):
                mixed = torch.bitwise_xor(mixed, shifted[p] * mults[p])
            vs = v_sizes[lo:hi]
            off = offs[lo:hi]
            idx = torch.remainder(mixed.unsqueeze(-1), vs.view(1, 1, -1)) + off.view(1, 1, -1)
            blocks.append(idx)

        ngram_ids = torch.cat(blocks, dim=-1)
        tbl_dev = self.q_weight.device
        idx_tbl = ngram_ids.to(tbl_dev)
        gathered_q = self.q_weight[idx_tbl].to(device=ids.device, dtype=torch.float32)
        gathered_s = self.row_scale[idx_tbl].to(device=ids.device, dtype=torch.float32)
        emb = (gathered_q * gathered_s).to(dtype=self.out_dtype).flatten(-2)

        if full_ids.shape[1] >= self.context_len:
            new_hist = full_ids[:, -self.context_len :]
        else:
            pad_n = self.context_len - full_ids.shape[1]
            pad_tok = full_ids.new_full((B, pad_n), self.eos_token_id)
            new_hist = torch.cat([pad_tok, full_ids], dim=1)
        return emb, new_hist.detach()


def quantize_ngram_modules_int8(ples: nn.ModuleList, target_device: str | torch.device | None = None) -> int:
    """Replace each PLE's BF16 embed table with Int8NgramEmbedding, returning bytes saved."""
    saved = 0
    for ple in ples:
        orig = ple.embed
        bf16_bytes = orig.table.weight.numel() * orig.table.weight.element_size()
        qmod = Int8NgramEmbedding(orig, target_device=target_device)
        q_bytes = qmod.q_weight.numel() * qmod.q_weight.element_size() + qmod.row_scale.numel() * qmod.row_scale.element_size()
        ple.embed = qmod
        saved += bf16_bytes - q_bytes
    return saved
