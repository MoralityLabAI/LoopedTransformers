"""Check the NumPy path with unpadded lists independent of the study cases."""

import numpy as np
import pytest
import torch

from .host import digest, line
from .index import DIM
from .models import KINDS, Workers, logits, net
from .portable import Portable, export


def test_parity(tmp_path):
    meta = {}
    for f in ("scopes.jsonl", "signatures.jsonl"):
        p = tmp_path / f
        p.write_bytes(b"")
        meta[f] = digest(p)
    torch.manual_seed(20613)
    for k in KINDS:
        p = tmp_path / (k + ".pt")
        torch.save(net(k).state_dict(), p)
        meta[k] = {"sha256": digest(p)}
    (tmp_path / "workers.json").write_text(line(meta))
    export(tmp_path)
    ref = Workers(tmp_path)
    cpu = Portable(tmp_path)
    for n in (1, 5, 11, 26):
        x = torch.randn(1, n, DIM)
        valid = torch.ones(1, n, dtype=torch.bool)
        actual = cpu.scores(x[0].numpy())
        votes = []
        for k in KINDS:
            s = logits(ref.nets[k], x, valid, votes)
            votes.append(s)
            np.testing.assert_allclose(actual[k], s.detach().numpy()[0], atol=3e-5, rtol=1e-5)
        x[:] = x[:, 0:1].clone()
        for y in cpu.scores(x[0].numpy()).values():
            assert np.all(y == y[0])
    model = Portable(tmp_path, "loop")
    assert list(model.weights) == ["loop"] and sum(a.size for a in model.weights["loop"].values()) == 2353
    (tmp_path / "loop.npz").write_bytes(b"bad weights")
    with pytest.raises(ValueError):
        Portable(tmp_path, "loop")
