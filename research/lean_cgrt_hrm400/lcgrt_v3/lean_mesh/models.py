"""Two small recurrent workers and a controller trained on disjoint modules."""

import torch
from torch import nn
from torch.nn import functional as F

from lcgrt_v3.common import ContractiveAdapter, SandwichBlock, SwiGLU

from .context import dag

WIDTH = 48
POLICIES = ("dense", "trm", "mesh", "trm_ldt", "mesh_ldt", "lexical", "lexical_compact", "mesh_compact")


class DualCore(nn.Module):
    """TRM-style token and channel SwiGLU, both with residual post-normalization."""

    def __init__(self):
        super().__init__()
        self.token = SwiGLU(dag.MAX_NODES, mult=2.0)
        self.channel = SwiGLU(WIDTH, mult=2.0)

    def forward(self, x, valid):
        t = (x * valid).transpose(1, 2)
        t = F.rms_norm(t + self.token(t), (t.shape[-1],), eps=1e-5).transpose(1, 2)
        return F.rms_norm(t + self.channel(t), (WIDTH,), eps=1e-5) * valid


class Worker(nn.Module):
    def __init__(self, dual):
        super().__init__()
        self.dual = dual
        self.input = nn.Sequential(nn.Linear(dag.FEAT_DIM, WIDTH), nn.RMSNorm(WIDTH))
        if dual:
            self.core = DualCore()
        else:
            self.core = SandwichBlock(WIDTH, 4, exec_depth=6)
            self.adapter = ContractiveAdapter(
                WIDTH, init_mode="identity", ws_init_scale=0.75, we_init_scale=0.5
            )
            self.adapter.enforce_ws_cap()
        self.family = nn.Linear(WIDTH, dag.NUM_FAMILIES)
        self.premise = nn.Sequential(nn.Linear(3 * WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1))
        self.use = nn.Linear(2 * WIDTH, dag.NUM_FAMILIES)

    def forward(self, features, mask):
        active = mask.clone()
        active[:, 0] = True
        valid = active.unsqueeze(-1)
        x = self.input(features) * valid
        y = torch.zeros_like(x)
        if self.dual:
            z = torch.zeros_like(x)
            for _ in range(2):
                for _ in range(2):
                    z = self.core(z + x + y, valid)
                y = self.core(y + z, valid)
        else:
            for _ in range(6):
                y = self.core(self.adapter(y, x), attn_mask=active[:, None, None, :]) * valid
        goal = y[:, 0]
        g = goal[:, None, :].expand_as(y)
        return (
            self.family(goal),
            self.premise(torch.cat([y, g, y * g], -1)).squeeze(-1),
            self.use(torch.cat([y, g], -1)),
            goal,
        )


class Mesh(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = Worker(False)
        self.trm = Worker(True)
        self.router = nn.Sequential(nn.Linear(2 * WIDTH + dag.FEAT_DIM, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, x, mask, mode):
        if mode not in POLICIES:
            raise ValueError(mode)
        if mode.startswith("lexical"):
            return (x.new_zeros(x.shape[0], dag.NUM_FAMILIES), x[:, :, 4], None, None)
        if mode == "dense" or mode.startswith("trm"):
            out = (self.dense if mode == "dense" else self.trm)(x, mask)
            return (*out[:3], None)
        a, b = self.dense(x, mask), self.trm(x, mask)
        w = self.router(torch.cat([a[3], b[3], x[:, 0]], -1)).softmax(-1)

        def mix(i):
            gate = w[:, 0].reshape(-1, *([1] * (a[i].ndim - 1)))
            return gate * a[i] + (1 - gate) * b[i]

        return mix(0), mix(1), mix(2), w


def objective(pred, mask, family, pos):
    fam, prem, use, _ = pred
    loss = F.cross_entropy(fam, family)
    # Multi-positive next-premise likelihood. Unmentioned steps supply no premise supervision.
    labeled = pos.any(dim=1)
    if labeled.any():
        target = pos.float() / pos.sum(1, keepdim=True).clamp_min(1)
        loss = loss + F.cross_entropy(prem.masked_fill(~mask, -1e4)[labeled], target[labeled])
        # Predict which family would consume a given premise. This is a proposal, never a proof.
        loss = loss + 0.35 * F.cross_entropy(use[pos], family[:, None].expand_as(mask)[pos])
    return loss


def load_model(path):
    model = Mesh()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
