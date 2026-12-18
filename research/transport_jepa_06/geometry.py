"""Experimental LA-Muon. Shadow proposals exclude all weight decay."""

import time

import torch
import torch.nn.functional as F


def rms(x):
    return x.square().mean().sqrt()


def cosine(a, b):
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def tensor_bytes(obj):
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(map(tensor_bytes, obj.values()))
    if isinstance(obj, (tuple, list)):
        return sum(map(tensor_bytes, obj))
    return 0


class LAMuon:
    """Hybrid dense FP32 optimizer with AdamW on all other parameters.

    Supply the joint gradient through .grad. The optional split is a list of
    weighted auxiliary matrix gradients in the same order as matrices.
    """

    def __init__(
        self,
        model,
        matrices,
        mode,
        global_factor,
        per_matrix=None,
        lr=0.003,
        wd=0.01,
        split=False,
    ):
        self.w = list(matrices)
        ids = set(map(id, self.w))
        assert mode in "ABCDEP" and len(mode) == 1
        assert len(self.w) == len(ids) and all(x.ndim == 2 for x in self.w)
        self.mode, self.lr, self.wd = mode, lr, wd
        self.n = 0
        self.device = self.w[0].device
        self.adaptive = mode in ("E", "P")
        self.adam = torch.optim.AdamW(
            [x for x in model.parameters() if mode == "A" or id(x) not in ids],
            lr=lr,
            weight_decay=wd,
            foreach=False,
        )
        self.scale = [1.0 if mode in "AB" else global_factor] * len(self.w)
        if mode == "D":
            assert len(per_matrix) == len(self.w)
            self.scale = list(per_matrix)
        # Fixed recipes keep a diagnostic-only shadow, timed separately.
        self.m, self.v = ([torch.zeros_like(x) for x in self.w] for _ in range(2))
        self.buffers = [
            [torch.zeros_like(x) for x in self.w] for _ in range(3 if split else 1)
        ]
        self.shadow_seconds = 0.0
        self.measured = 0

    def state_dict(self):
        return {
            "n": self.n,
            "adam": self.adam.state_dict(),
            "m": self.m,
            "v": self.v,
            "buffers": self.buffers,
            "scale": self.scale,
            "shadow_seconds": self.shadow_seconds,
            "measured": self.measured,
        }

    def load_state_dict(self, state):
        self.adam.load_state_dict(state["adam"])
        for k, v in state.items():
            if k != "adam":
                setattr(self, k, v)

    @property
    def shadow_bytes(self):
        return tensor_bytes((self.m, self.v)) if self.adaptive else 0

    def proposal(self, i):
        return (
            (-self.lr / (1 - 0.9**self.n))
            * self.m[i]
            / (self.v[i].sqrt() / (1 - 0.999**self.n) ** 0.5 + 1e-8)
        )

    def direction(self, i, g, stream=0):
        buf = self.buffers[stream][i]
        buf.lerp_(g, 0.05)
        x = g.lerp(buf, 0.95).bfloat16()
        transposed = x.size(0) > x.size(1)
        if transposed:
            x = x.T
        x.div_(x.norm().clamp_min(1e-7))
        for _ in range(5):
            a = x @ x.T
            b = torch.addmm(a, a, a, beta=-4.775, alpha=2.0315)
            x = torch.addmm(x, b, x, beta=3.4445)
        return (x.T if transposed else x).float() * (
            -self.lr * 0.2 * max(g.shape) ** 0.5
        )

    @torch.no_grad()
    def step(self, split=None, record=False):
        assert (split is not None) == (len(self.buffers) == 3)
        self.n += 1
        tick = clock(self.device)
        for w, m, v in zip(self.w, self.m, self.v):
            m.lerp_(w.grad, 0.1)
            v.mul_(0.999).addcmul_(w.grad, w.grad, value=0.001)
        refresh = self.mode == "E" or (self.mode == "P" and (self.n - 1) % 20 == 0)
        shadow = [self.proposal(i) for i in range(len(self.w))] if refresh else None
        elapsed = clock(self.device) - tick
        self.shadow_seconds += elapsed
        self.measured += int(refresh)
        exclude = 0 if self.adaptive else elapsed
        updates = []
        if self.mode != "A":
            for i, w in enumerate(self.w):
                if split is None:
                    d = self.direction(i, w.grad)
                else:
                    u = self.direction(i, w.grad - split[i])
                    v = self.direction(i, split[i], 1)
                    # Match joint C dose, retaining the relative gradient magnitude.
                    ratio = split[i].norm() / (w.grad - split[i]).norm().clamp_min(
                        1e-12
                    )
                    d = u + ratio * v
                    d.mul_(rms(self.direction(i, w.grad, 2)) / rms(d).clamp_min(1e-12))
                if refresh:
                    self.scale[i] = rms(shadow[i]) / (rms(d) + 1e-12)
                delta = d * self.scale[i]
                w.mul_(1 - self.lr * self.wd).add_(delta)
                if record:
                    updates.append(delta)
        self.adam.step()
        metrics = []
        if record:
            tick = clock(self.device)
            for i, w in enumerate(self.w):
                ref = self.proposal(i)
                d = ref if self.mode == "A" else updates[i]
                metrics.append(
                    {
                        "matrix": i,
                        "shape": list(w.shape),
                        "rms": float(rms(d)),
                        "adam": float(rms(ref)),
                        "scale": float(self.scale[i]),
                        "cos": cosine(d, ref),
                        "gradient_cos": cosine(d, -w.grad),
                        "sv": torch.linalg.svdvals(d).tolist(),
                    }
                )
            exclude += clock(self.device) - tick
        return metrics, exclude
