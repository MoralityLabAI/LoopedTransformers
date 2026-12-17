"""A small weight-tied transformer with explicit recurrent intervention sites."""

import torch
from torch import nn
from torch.nn import functional as F


class LoopedTransformer(nn.Module):
    def __init__(self, length, classes, width=32):
        super().__init__()
        self.embedding = nn.Embedding(17, width)
        self.positions = nn.Parameter(torch.randn(length + 1, width) * 0.1)
        self.readout = nn.Parameter(torch.randn(1, 1, width) * 0.1)
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.mix = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.final = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, classes))

    def forward(self, tokens, loops, perturbation=None):
        h = torch.cat((self.readout.expand(len(tokens), -1, -1), self.embedding(tokens)), dim=1)
        h = h + self.positions
        capture = []
        for i in range(loops):
            q, k, v = self.qkv(self.attn_norm(h)).unflatten(-1, (3, 2, -1)).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v)
            h = h + self.mix(a.transpose(1, 2).flatten(2))
            h = h + self.mlp(self.mlp_norm(h))
            if perturbation is not None and i == 0:
                state = h[:, :1]
                noise = F.normalize(perturbation, dim=-1) * state.norm(dim=-1, keepdim=True)
                h = torch.cat((state + noise, h[:, 1:]), dim=1)
            capture.append(h)
        return self.final(h[:, 0]), capture
