"""Development-only state and full cut-2 intervention receipts."""

import torch

from geometry import cosine, rms


def geometry(states, loss, transition):
    # Four receiver sequences. The last-step loss probes through-depth gradients.
    grads = torch.autograd.grad(loss, states, retain_graph=True)
    rows = []
    for i, (x, grad) in enumerate(zip(states, grads)):
        z = x.detach()[:4]
        flat = z.flatten(0, 1)
        cov = torch.cov(flat.T)
        ev = torch.linalg.eigvalsh(cov).clamp_min(0)
        p = ev / ev.sum().clamp_min(1e-12)
        entropy = -(p * p.clamp_min(1e-12).log()).sum()
        row = {
            "depth": i + 1,
            "covariance_spectrum": ev.tolist(),
            "variance": float(ev.mean()),
            "entropy": float(entropy),
            "rank": float(entropy.exp()),
            "grad_rms": float(rms(grad)),
            "sample": z[0].tolist(),
        }
        if i:
            prev = states[i - 1].detach()[:4]
            row.update(drift=float(rms(z - prev)), cos=cosine(z, prev))
            # Exact local Jacobian for one sequence, no batch interactions.
            if transition is not None:
                j = torch.autograd.functional.jacobian(
                    lambda h, i=i: transition(i, h), prev[:1], vectorize=True
                )
                row["jacobian_sv"] = torch.linalg.svdvals(
                    j.reshape(z[0].numel(), -1)
                ).tolist()
        rows.append(row)
    return rows


def pack(ok):
    bits = ok.long().reshape(-1, 8)
    return bytes(
        (bits * (2 ** torch.arange(8, device=bits.device))).sum(1).tolist()
    ).hex()


@torch.no_grad()
def panel(p, m, data, intervene):
    a, s, q, sf, other, os, ap, sp, truth, _exact = data
    native = m(ap, sp)[-1]
    states = {"native": native}
    if intervene:
        donor = m(a, s)[-1]
        for key, shift in [
            ("correct", 0),
            ("wrong", 1),
            ("wrong2", 2),
            ("independent", 0),
        ]:
            d = m(other, os)[-1] if key == "independent" else donor
            t = p.gather(d, q.roll(shift, 1))
            gain = native.flatten(1).norm(dim=1) / t.flatten(1).norm(dim=1).clamp_min(
                1e-12
            )
            states[key] = t * gain[:, None, None]
        states["zero"] = torch.zeros_like(native)
    out = {}
    for key, z in states.items():
        pred = m.logits(m.advance(z.repeat_interleave(p.CONT, 0), sf))[:, -1] > 0
        out[key] = pack((pred == truth).all(-1))
        if intervene:
            out[key + "_norm"] = float(z.flatten(1).norm(dim=1).mean())
    return out
