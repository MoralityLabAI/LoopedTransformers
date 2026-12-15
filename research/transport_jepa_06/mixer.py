"""Paired TJ06 development runner. Run from this directory."""

import argparse
import copy
import gzip
import hashlib
import importlib.util
import json
import platform
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from geometry import LAMuon, clock, cosine, tensor_bytes
from scope import geometry, panel

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "tj05", HERE.parent / "transport_jepa_05" / "pilot.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
p = old.p
PENALTIES = [
    "l2",
    "random",
    "cache",
    "sketch",
    "layer",
    "loop",
    "early",
    "decay",
    "noise",
    "cov",
    "spectrum",
]
SCREEN = (
    [x + y for x in "ABCDEP" for y in "123"]
    + ["C" + k for k in PENALTIES]
    + ["Csplit", "Ploop", "Psketch", "Pdecay", "Pcombo"]
)
PRIMARY = ["C1", "C2", "Cnoise"]


def seed_arms(seed):
    arms = list(SCREEN if seed <= 612 else PRIMARY)
    random.Random(seed).shuffle(arms)
    return arms


def save(path, doc):
    temp = path.with_suffix(".partial")
    temp.write_bytes(
        gzip.compress(
            json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
    temp.replace(path)


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def digest(model):
    return old.model_hash(copy.deepcopy(model).cpu())


def configure(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda" and "3050" not in torch.cuda.get_device_name(device):
        raise RuntimeError("This campaign only permits the local RTX 3050")


def move(batch, device):
    return tuple(x.to(device) if torch.is_tensor(x) else x for x in batch)


def examples(g, device):
    a, s = p.sample(g, p.BATCH)
    q = p.qdraw(g, p.BATCH)
    return move((a, s, *p.transport(a, s, q)), device)


def panels(seed, device):
    out = []
    for offset in (0, 500):
        data = p.problem(2000000 + 1000 * seed + offset)
        assert all(all(x) for x in data[-1]["correct"])
        out.append(move(data, device))
    return out


def accuracy(mask):
    return sum(x.bit_count() for x in bytes.fromhex(mask)) / 512


def grads(loss, params):
    raw = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return [torch.zeros_like(x) if v is None else v for x, v in zip(params, raw)]


def flatten(xs):
    return torch.cat([x.flatten() for x in xs])


def loss_fn(model, a, s):
    hs = model(a, s)
    return F.binary_cross_entropy_with_logits(
        model.logits(hs), torch.stack(p.oracle(a, s), 1)
    ), hs


def penalty(name, h, teacher, ap, sp, step, competence, proj, cache, hidden):
    if name == "1" or (name == "early" and step > 100):
        return None
    if name == "l2":
        return torch.stack(h).square().mean()
    if name == "random":
        # Input features are only the relabeled relation and initial start bit.
        target = torch.cat(
            [ap.transpose(2, 3), sp[:, None, :, None].expand(-1, p.T, -1, -1)], -1
        )
        return F.mse_loss(torch.stack(h, 1), torch.tanh(target @ proj))
    if name in ("cov", "spectrum"):
        x = torch.stack(h).reshape(-1, p.D)
        x = x - x.mean(0)
        cov = x.T @ x / len(x)
        if name == "cov":
            return (cov - 0.01 * torch.eye(p.D, device=x.device)).square().mean()
        return (torch.linalg.eigvalsh(cov) - 0.01).abs().mean()
    if name == "cache":
        targets = cache[step - 1]
    else:
        with torch.no_grad():
            stop = 2 if name in ("loop", "combo") else p.T
            targets = teacher(ap[:, :stop], sp)
    if name == "layer":
        return F.mse_loss(torch.stack(hidden[0]), torch.stack(hidden[1]))
    slots = [1] if name in ("loop", "combo") else range(p.T)
    errors = [h[k] - targets[k] for k in slots]
    z = torch.stack(errors)
    if name in ("sketch", "combo"):
        z = z @ proj
    return z.square().mean() * ((1 - competence) if name in ("decay", "combo") else 1.0)


def fit(seed, arm, device, data, factors, checkpoint, steps=300, interrupt=None):
    torch.manual_seed(seed)
    model = p.Mixer().to(device)
    init = digest(model)
    params = list(model.parameters())
    matrices = old.matrix_weights(model)
    indexes = [next(i for i, x in enumerate(params) if x is w) for w in matrices]
    name = arm[1:]
    opt = LAMuon(model, matrices, arm[0], *factors, split=name == "split")
    g = torch.Generator().manual_seed(41000 + seed)
    ng = torch.Generator().manual_seed(81000 + seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = clock(device)
    teacher = (
        copy.deepcopy(model).requires_grad_(False)
        if name not in ("1", "l2", "cov", "spectrum", "random")
        else None
    )
    hidden = [[], []]
    if name == "layer":
        for i, obj in enumerate((model, teacher)):
            obj.mix[1].register_forward_hook(
                lambda m, args, y, i=i: hidden[i].append(y)
            )
    proj = None
    if name in ("sketch", "combo"):
        proj = torch.linalg.qr(torch.randn(p.D, 2, generator=ng)).Q.to(device)
    if name == "random":
        proj = (torch.randn(p.N + 1, p.D, generator=ng) * 0.1).to(device)
    cache = []
    if name == "cache":
        cg = torch.Generator().manual_seed(41000 + seed)
        with torch.no_grad():
            for _ in range(steps):
                _, _, ap, sp = examples(cg, device)
                cache.append(teacher(ap, sp))
    setup = cost = clock(device) - start
    rows = []
    competence = 0.0
    identity = (seed, arm, steps, str(device), str(torch.__version__), factors)
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        assert state["id"] == identity
        model.load_state_dict(state["model"])
        if teacher:
            teacher.load_state_dict(state["teacher"])
        opt.load_state_dict(state["opt"])
        for k in ("m", "v", "buffers", "scale"):

            def move_state(x):
                if isinstance(x, list):
                    return [move_state(v) for v in x]
                return x.to(device) if torch.is_tensor(x) else x

            setattr(opt, k, move_state(getattr(opt, k)))
        g.set_state(state["g"])
        ng.set_state(state["ng"])
        rows = state["rows"]
        cost, competence = rows[-1]["seconds"], accuracy(rows[-1]["cal"])
    for step in range(opt.n + 1, steps + 1):
        tick = clock(device)
        model.zero_grad(set_to_none=True)
        a, s, ap, sp = examples(g, device)
        left, _ = loss_fn(model, a, s)
        hidden[0].clear()
        hidden[1].clear()
        right, h = loss_fn(model, ap, sp)
        task = (left + right) * 0.5
        aux = penalty(name, h, teacher, ap, sp, step, competence, proj, cache, hidden)
        extra = grads(aux, params) if name in ("noise", "split") else None
        if name == "noise":
            y = flatten(extra)
            z = torch.randn(y.shape, generator=ng).to(device)
            z.mul_(y.norm() / z.norm().clamp_min(1e-12))
            extra = [
                v.view_as(x)
                for v, x in zip(z.split([x.numel() for x in params]), params)
            ]
        record = step == 1 or step % 25 == 0
        diag = {}
        if record:
            cost += clock(device) - tick
            u = flatten(grads(task, params))
            if aux is not None:
                v = flatten(extra or grads(aux, params))
                diag.update(
                    aux_norm=float(v.norm()),
                    alignment=cosine(u, v),
                    aux=float(aux.detach()),
                )
            diag.update(task=float(task.detach()), task_norm=float(u.norm()))
            if arm in ("C1", "C2") and step in (1, 75, 150, 225, 300):
                last = F.binary_cross_entropy_with_logits(
                    model.head(h[-1]).squeeze(-1), p.oracle(ap, sp)[-1]
                )
                diag["states"] = geometry(
                    h, last, lambda i, x, ap=ap: model.advance(x, ap[:1, i : i + 1])[0]
                )
            tick = clock(device)
        if name == "noise":
            task.backward()
            for x, d in zip(params, extra):
                x.grad.add_(d)
        else:
            (task if aux is None else task + aux).backward()
        split = [extra[i] for i in indexes] if name == "split" else None
        metrics, excluded = opt.step(split, record)
        if name == "3":
            with torch.no_grad():
                for t, x in zip(teacher.parameters(), params):
                    t.lerp_(x, 0.02)
        cost += clock(device) - tick - excluded
        if record:
            cal = panel(p, model, data[0], False)["native"]
            competence = accuracy(cal)
            dev = panel(p, model, data[1], arm in ("C1", "C2") and step > 1)
            rows.append(
                dict(
                    step=step,
                    seconds=cost,
                    cal=cal,
                    dev=dev,
                    weights=digest(model),
                    matrices=metrics,
                    **diag,
                )
            )
            if step % 100 == 0 or step == interrupt:
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(
                    {
                        "id": identity,
                        "model": model.state_dict(),
                        "teacher": teacher.state_dict() if teacher else None,
                        "opt": opt.state_dict(),
                        "rows": rows,
                        "g": g.get_state(),
                        "ng": ng.get_state(),
                    },
                    tmp,
                )
                tmp.replace(checkpoint)
                if step == interrupt:
                    return
    return {
        "seed": seed,
        "arm": arm,
        "initial": init,
        "train_stream": hashlib.sha256(g.get_state().numpy().tobytes()).hexdigest(),
        "rows": rows,
        "setup": setup,
        "cache_bytes": tensor_bytes(cache),
        "shadow_bytes": opt.shadow_bytes,
        "shadow_moment_proposal_s": opt.shadow_seconds,
        "refreshes": opt.measured,
        "optimizer_bytes": tensor_bytes(opt.adam.state_dict())
        + opt.shadow_bytes
        + (tensor_bytes(opt.buffers) if arm[0] != "A" else 0),
        "peak_cuda": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "device": str(device),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
    }


def calibration():
    cal = json.loads((HERE / "calibration.json").read_text())
    return cal["lr_factor"], [
        1 / statistics.median(r["ratio"] for r in cal["rows"] if r["matrix"] == i)
        for i in (0, 1)
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--start", type=int, default=601)
    ap.add_argument("--end", type=int, default=660)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    device = torch.device(args.device)
    configure(device)
    old.checks()
    factors = calibration()
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in range(args.start, args.end + 1, args.stride):
        data = panels(seed, device)
        for arm in seed_arms(seed):
            path = args.out / f"{seed}-{arm}.json.gz"
            if path.exists():
                continue
            cp = path.with_suffix(".pt")
            doc = fit(seed, arm, device, data, factors, cp)
            save(path, doc)
            print(seed, arm, round(doc["rows"][-1]["seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
