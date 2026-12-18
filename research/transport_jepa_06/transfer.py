"""Shared-block transformer stress test. No adjacency masks or state routing."""

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from torch import nn

import mixer as m
from geometry import LAMuon, clock, cosine, tensor_bytes
from scope import geometry, pack
from worlds import FEATURES, TASKS, panel_set, world


class Recurrent(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.init = nn.Linear(5, width)
        self.table = nn.Linear(FEATURES, width)
        self.pre = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 4),
            nn.GELU(),
            nn.Linear(width * 4, width),
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 5)

    def matrices(self):
        return [
            layer.weight for layer in (self.qkv, self.out, self.mlp[1], self.mlp[3])
        ]

    def block(self, h, t):
        b, n, d = h.shape
        x = h + self.table(t)
        q, k, v = (
            self.qkv(self.pre(x)).reshape(b, n, 3, 4, d // 4).permute(2, 0, 3, 1, 4)
        )
        a = F.scaled_dot_product_attention(q, k, v)
        z = x + self.out(a.transpose(1, 2).reshape(b, n, d))
        residual = z + self.mlp(z)
        return self.norm(residual), z, residual

    def forward(self, init, x, pre_norm=False):
        h = self.init(init)
        hs, mid = [], []
        for t in x:
            h, z, residual = self.block(h, t)
            hs.append(h)
            mid.append(residual if pre_norm else z)
        return hs, mid


def transfer_penalty(
    name, hs, mid, teacher, init, x, proj, step, steps, competence, cache
):
    if name == "1" or (name == "early" and step > steps // 3):
        return None
    if name == "pre":
        return torch.stack(mid).square().mean()
    if name == "l2":
        # Post-normalization L2 has little freedom. Keep it as registered.
        return torch.stack(hs).square().mean()
    if name == "random":
        return F.mse_loss(torch.stack(hs), torch.tanh(x @ proj))
    if name in ("cov", "spectrum"):
        z = torch.stack(hs).flatten(0, 2)
        z = z - z.mean(0)
        cov = z.T @ z / len(z)
        if name == "cov":
            return (
                (cov - 0.01 * torch.eye(cov.size(0), device=z.device)).square().mean()
            )
        return (torch.linalg.eigvalsh(cov) - 0.01).abs().mean()
    with torch.no_grad():
        if name == "cache":
            targets = cache[step - 1]
        else:
            targets, hidden = teacher(init, x[:2] if name == "loop" else x)
    if name == "layer":
        return F.mse_loss(torch.stack(mid), torch.stack(hidden))
    if name == "loop":
        return F.mse_loss(hs[1], targets[1])
    z = torch.stack(hs) - torch.stack(targets)
    if name == "sketch":
        z = z @ proj
    return z.square().mean() * (1 - competence if name == "decay" else 1.0)


@torch.no_grad()
def evaluate(model, batch, device, transplant):
    init, x, y = m.move(batch, device)
    hs, _ = model(init, x)
    pred = model.head(hs[-1]).argmax(-1)
    truth = y[-1]
    correct = pred == truth

    def exact(ok):
        return {
            k: pack(row.all(-1))
            for k, row in zip(TASKS, ok.chunk(len(TASKS)), strict=True)
        }

    out = {
        "native": exact(correct),
        "tokens": correct.float().mean(-1).reshape(6, -1).mean(1).tolist(),
    }
    if transplant:
        # Permuting the token rows leaves their symbolic names intact.
        # Undoing the row permutation gives the aligned donor.
        cut = 2
        donor = model(init.flip(1), x[:cut].flip(2))[0][-1].flip(1)
        base = hs[cut - 1]
        independent = (
            donor.reshape(6, -1, *donor.shape[1:]).roll(1, 1).reshape_as(donor)
        )
        for k, z in [
            ("correct", donor),
            ("wrong", donor.roll(1, 1)),
            ("wrong2", donor.roll(2, 1)),
            ("independent", independent),
            ("zero", torch.zeros_like(donor)),
        ]:
            z = (
                z
                * (
                    base.flatten(1).norm(dim=1)
                    / z.flatten(1).norm(dim=1).clamp_min(1e-12)
                )[:, None, None]
            )
            for t in x[cut:]:
                z = model.block(z, t)[0]
            out[k] = exact(model.head(z).argmax(-1) == truth)
    return out


def mean_score(panel):
    return (
        sum(
            sum(v.bit_count() for v in bytes.fromhex(mask))
            for mask in panel["native"].values()
        )
        / 384
    )


def run(seed, width, arm, steps, device, folder, panels, interval=50, interrupt=None):
    torch.manual_seed(seed)
    model = Recurrent(width).to(device)
    initial = m.digest(model)
    name = arm[1:]
    lr = 0.001
    opt = LAMuon(model, model.matrices(), arm[0], m.calibration()[0], lr=lr)
    g = torch.Generator().manual_seed(51000 + seed)
    rng = torch.Generator().manual_seed(71000 + seed)
    proc = psutil.Process()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tick = clock(device)
    teacher = (
        copy.deepcopy(model).requires_grad_(False)
        if name in ("2", "early", "layer", "loop", "decay", "cache", "sketch")
        else None
    )
    proj = None
    if name == "sketch":
        proj = torch.linalg.qr(torch.randn(width, width // 4, generator=rng)).Q.to(
            device
        )
    if name == "random":
        proj = (torch.randn(FEATURES, width, generator=rng) * 0.1).to(device)
    cache = []
    if name == "cache":
        cg = torch.Generator().manual_seed(51000 + seed)
        with torch.no_grad():
            for _ in range(steps):
                init, x, _ = m.move(world(cg, 4, 6, 3), device)
                cache.append(teacher(init, x)[0])
    cost = clock(device) - tick
    rows = []
    competence = 0.0
    key = (seed, width, arm, steps, str(device), str(torch.__version__), interval)
    cp = folder / f"{width}-{seed}-{arm}.pt"
    if cp.exists():
        state = torch.load(cp, map_location=device, weights_only=True)
        assert state["key"] == key
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        g.set_state(state["g"].cpu())
        rows = state["rows"]
        cost = rows[-1]["seconds"]
        competence = mean_score(rows[-1]["cal"])
    for step in range(opt.n + 1, steps + 1):
        tick = clock(device)
        model.zero_grad(set_to_none=True)
        init, x, y = m.move(world(g, 4, 6, 3), device)
        hs, mid = model(init, x, pre_norm=name == "pre")
        logits = model.head(torch.stack(hs))
        loss = F.cross_entropy(logits.reshape(-1, 5), y.flatten())
        aux = transfer_penalty(
            name, hs, mid, teacher, init, x, proj, step, steps, competence, cache
        )
        diag = {}
        record = step == 1 or step % interval == 0 or step == steps
        probe = step in (1, steps // 2, steps)
        if probe:
            cost += clock(device) - tick
            final = F.cross_entropy(model.head(hs[-1]).reshape(-1, 5), y[-1].flatten())
            diag["states"] = geometry(hs, final, None)
            if aux is not None:
                params = list(model.parameters())
                diag["alignment"] = cosine(
                    m.flatten(m.grads(loss, params)), m.flatten(m.grads(aux, params))
                )
            tick = clock(device)
        (loss if aux is None else loss + aux).backward()
        metrics, exclude = opt.step(record=probe)
        cost += clock(device) - tick - exclude
        if record:
            row = {
                "step": step,
                "seconds": cost,
                "loss": float(loss.detach()),
                "weights": m.digest(model),
                "matrices": metrics,
                "rss": proc.memory_info().rss,
                **diag,
            }
            for k, data in panels.items():
                if k in ("cal", "dev") or step == steps:
                    row[k] = evaluate(model, data, device, k == "dev" and step != 1)
            competence = mean_score(row["cal"])
            rows.append(row)
            if step % 100 == 0 or step == steps or step == interrupt:
                tmp = cp.with_suffix(".tmp")
                torch.save(
                    {
                        "key": key,
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "rows": rows,
                        "g": g.get_state(),
                    },
                    tmp,
                )
                tmp.replace(cp)
                if step == interrupt:
                    return
    return {
        "seed": seed,
        "width": width,
        "arm": arm,
        "initial": initial,
        "rows": rows,
        "lr": lr,
        "torch": str(torch.__version__),
        "device": str(device),
        "params": sum(x.numel() for x in model.parameters()),
        "tokens": steps * 24 * 6 * 3,
        "optimizer_bytes": tensor_bytes(opt.adam.state_dict())
        + (0 if arm == "A1" else tensor_bytes(opt.buffers)),
        "peak_cuda": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "train_stream": hashlib.sha256(g.get_state().numpy().tobytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("transfer.json"))
    parser.add_argument("--selection", type=Path, default=Path("evidence/summary.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    chosen = json.loads(args.selection.read_text())["selected"]
    device = torch.device(args.device)
    m.configure(device)
    args.out.mkdir(exist_ok=True, parents=True)
    for group in cfg:
        width = group["width"]
        for seed in group["seeds"][args.shard :: args.workers]:
            panels = panel_set(seed)
            arms = ["A1", "B1", "C1", chosen]
            random.Random(seed).shuffle(arms)
            if width in (96, 288):
                arms.extend(["Cpre", "C2"] if seed % 2 else ["C2", "Cpre"])
            for arm in arms:
                path = args.out / f"{width}-{seed}-{arm}.json.gz"
                if path.exists():
                    continue
                doc = run(seed, width, arm, group["steps"], device, args.out, panels)
                m.save(path, doc)
                print(
                    width, seed, arm, round(doc["rows"][-1]["seconds"], 3), flush=True
                )


if __name__ == "__main__":
    main()
