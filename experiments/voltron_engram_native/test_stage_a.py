"""Unit tests for Int8NgramEmbedding and Stage A helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

# Add voltron12_code or model_dir if available
from quantized_ngram import Int8NgramEmbedding, quantize_ngram_modules_int8


class _DummyEmbed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab_size = 100
        self.ngram_size = 4
        self.context_len = 3
        self.heads_per_ngram = 2
        self.n_heads = 6
        self.embed_dim = 24
        self.base_bucket = 31
        self.layer_index = 0
        self.seed = 0
        self.eos_token_id = 99
        self.pad_token_id = 98
        self.head_dim = 4
        self.total_rows = 256
        self.register_buffer("head_vocab_sizes", torch.tensor([31, 37, 41, 43, 47, 53], dtype=torch.long))
        self.register_buffer("head_offsets", torch.tensor([0, 31, 68, 109, 152, 199], dtype=torch.long))
        self.register_buffer("layer_multipliers", torch.tensor([3, 5, 7, 11], dtype=torch.long))
        self.table = torch.nn.Embedding(256, 4, dtype=torch.bfloat16)
        torch.manual_seed(0)
        self.table.weight.data.normal_(0, 0.02)

    def _boundary_mask(self, ids):
        return (ids == self.eos_token_id) | (ids == self.pad_token_id)

    def _shift_window(self, full_ids, shift, out_len):
        if shift == 0:
            return full_ids[:, -out_len:]
        B, T = full_ids.shape
        out = torch.full((B, out_len), self.eos_token_id, dtype=full_ids.dtype, device=full_ids.device)
        if shift < T:
            src = full_ids[:, max(0, T - out_len - shift) : T - shift]
            out[:, -src.shape[1] :] = src
        return out


def test_int8_ngram_embedding_parity():
    orig = _DummyEmbed()
    q = Int8NgramEmbedding(orig, target_device="cpu")
    assert q.q_weight.dtype == torch.int8
    assert q.row_scale.dtype == torch.float16

    ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    # Reference lookup
    w_deq = q.q_weight.float() * q.row_scale.float()
    max_err = (w_deq - orig.table.weight.float()).abs().max().item()
    assert max_err < 1e-3, f"quantization error too large: {max_err}"

    emb, hist = q(ids)
    assert emb.shape == (1, 6, 24)
    assert emb.dtype == torch.bfloat16
    assert hist.shape == (1, 3)

    # Incremental decode parity
    emb_step, hist_step = q(ids[:, -1:], tok_hist=ids[:, -4:-1])
    torch.testing.assert_close(emb[:, -1:, :], emb_step)
    print("PASS: test_int8_ngram_embedding_parity")


if __name__ == "__main__":
    test_int8_ngram_embedding_parity()
