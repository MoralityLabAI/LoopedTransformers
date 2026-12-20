"""Compute the same neighborhood statistics in one matrix product per decision."""

import torch

from .order import bits


class BatchedInputs:
    """An optional CPU backend for the small graphs in this experiment."""

    def __init__(self, attrs, edges):
        n = len(edges)
        if not 0 < n <= 2048 or len(attrs) != n:
            raise ValueError("Expected between 1 and 2048 vertices")
        if any(e < 0 or e >> n or e >> i & 1 for i, e in enumerate(edges)):
            raise ValueError("Invalid adjacency")
        self.attrs = torch.tensor(attrs, dtype=torch.float32)
        packed = torch.tensor([list(e.to_bytes((n + 7) // 8, "little")) for e in edges], dtype=torch.uint8)
        self.graph = (
            ((packed.unsqueeze(-1) >> torch.arange(8, dtype=torch.uint8)) & 1).reshape(n, -1)[:, :n].bool()
        )
        if not torch.equal(self.graph, self.graph.T):
            raise ValueError("Asymmetric adjacency")

    def __call__(self, mask):
        if not 0 < mask < 1 << len(self.graph):
            raise ValueError("Empty or out-of-range candidate set")
        idx = torch.tensor(list(bits(mask)), dtype=torch.long)
        n = len(idx)
        a = self.graph.index_select(0, idx).index_select(1, idx)
        rest = ~a
        rest.fill_diagonal_(False)
        # Products and sums here are integers below 2^24, exactly represented in float32.
        f = a.float()
        d = f.sum(1)
        common = f @ f.T
        total = (common * a).sum(1).double()
        deg = d.double()
        denom = deg.clamp_min(1)
        other = (n - 1 - deg).clamp_min(1)
        local_max = (common * a).amax(1)
        local_min = torch.where(d > 0, common.masked_fill(~a, n).amin(1), 0)
        other_min = torch.where(d < n - 1, d.expand(n, n).masked_fill(~rest, n).amin(1), 0)
        other_max = (rest * d).amax(1)
        stats = [
            deg / n,
            torch.full_like(deg, n / 64),
            deg / max(1, n - 1),
            (a & (common == d[:, None] - 1)).sum(1) / denom,
            total / (deg * (deg - 1)).clamp_min(1),
            local_min / denom,
            local_max / denom,
            total / denom.square(),
            other_min.double() / n,
            other_max.double() / n,
            (rest * d).sum(1) / (n * other),
        ]
        return torch.cat([torch.stack(stats, dim=1).float(), self.attrs.index_select(0, idx)], dim=1)
