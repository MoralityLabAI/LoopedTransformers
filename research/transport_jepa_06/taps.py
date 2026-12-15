"""Where does the activation penalty deliver gradient at initialization?"""

from pathlib import Path

import torch

from analyse import write
from transfer import Recurrent, m, world


def probe(width):
    torch.manual_seed(998)
    model = Recurrent(width)
    init, x, _ = world(torch.Generator().manual_seed(51998), 4, 6, 3)
    h, z = model(init, x, pre_norm=True)
    values = {}
    for label, tap in [("pre", z), ("post", h)]:
        loss = torch.stack(tap).square().mean()
        values[label] = {
            "penalty": float(loss.detach()),
            "matrix_grad_norm": float(
                m.flatten(m.grads(loss, model.matrices())).norm()
            ),
            "norm_affine_grad": float(
                m.flatten(m.grads(loss, list(model.norm.parameters()))).norm()
            ),
        }
    return values


if __name__ == "__main__":
    m.configure(torch.device("cpu"))
    write(Path("evidence/taps.json"), {w: probe(w) for w in [96, 288, 648]})
