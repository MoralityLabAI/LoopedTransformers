import copy
import tempfile
import unittest
from pathlib import Path

import torch

import mixer as m
from geometry import LAMuon

CPU = torch.device("cpu")
FACTORS = (4.309, [3.0, 4.0])


def exercise(device):
    m.configure(device)
    torch.manual_seed(99)
    g = torch.Generator().manual_seed(99)
    model = m.p.Mixer().to(device)
    mats = m.old.matrix_weights(model)
    ref = [torch.nn.Parameter(x.clone()) for x in mats]
    adam = torch.optim.AdamW(ref, lr=0.003, weight_decay=0.0, foreach=False)
    opt = LAMuon(model, mats, "E", 1.0)
    for _ in range(3):
        for x in model.parameters():
            x.grad = torch.randn(x.shape, generator=g).to(device)
        for u, w in zip(ref, mats):
            u.grad = w.grad.clone()
            u.data.zero_()
        before = [w.detach().clone() for w in mats]
        adam.step()
        rows, _ = opt.step(record=True)
        for u, w, prev, row in zip(ref, mats, before, rows):
            torch.testing.assert_close(
                (w.detach() - prev * (1 - 0.003 * 0.01)).norm(),
                u.detach().norm(),
                rtol=2e-5,
                atol=1e-6,
            )
            assert abs(row["rms"] / row["adam"] - 1) < 1e-5


def split_dose(device):
    m.configure(device)
    torch.manual_seed(112)
    base = m.p.Mixer().to(device)
    other = copy.deepcopy(base)
    matrices = m.old.matrix_weights(base)
    joint = LAMuon(base, matrices, "C", 4.309)
    split = LAMuon(other, m.old.matrix_weights(other), "C", 4.309, split=True)
    for step in range(3):
        for x, y in zip(base.parameters(), other.parameters(), strict=True):
            x.grad = torch.randn_like(x) if step else torch.zeros_like(x)
            y.grad = x.grad.clone()
        aux = [torch.randn_like(w) if step else torch.zeros_like(w) for w in matrices]
        u, _ = joint.step(record=True)
        v, _ = split.step(split=aux, record=True)
        for first, second in zip(u, v, strict=True):
            torch.testing.assert_close(
                first["rms"], second["rms"], atol=1e-8, rtol=2e-5
            )
            if not step:
                assert first["rms"] == 0
    assert not torch.equal(matrices[0], m.old.matrix_weights(other)[0])


class Checks(unittest.TestCase):
    def setUp(self):
        m.configure(CPU)

    def test_adaptive(self):
        exercise(CPU)

    def test_split_dose(self):
        split_dose(CPU)

    @unittest.skipUnless(
        torch.cuda.is_available() and "3050" in torch.cuda.get_device_name(),
        "requires authorized RTX 3050",
    )
    def test_cuda_split(self):
        split_dose(torch.device("cuda"))

    @unittest.skipUnless(
        torch.cuda.is_available() and "3050" in torch.cuda.get_device_name(),
        "requires authorized RTX 3050",
    )
    def test_cuda(self):
        exercise(torch.device("cuda"))

    def test_periodic(self):
        model = m.p.Mixer()
        mats = m.old.matrix_weights(model)
        opt = LAMuon(model, mats, "P", 1.0)
        for i in range(21):
            for x in model.parameters():
                x.grad = torch.randn_like(x)
            opt.step()
            if i == 0:
                first = opt.scale.copy()
            elif i < 20:
                self.assertEqual(first, opt.scale)
        self.assertEqual(opt.measured, 2)
        self.assertNotEqual(first, opt.scale)
        self.assertEqual(opt.shadow_bytes, 8 * sum(x.numel() for x in mats))

    def test_original(self):
        model = m.p.Mixer()
        mats = m.old.matrix_weights(model)
        ref = [torch.nn.Parameter(x.clone()) for x in mats]
        mu = torch.optim.Muon(
            ref, lr=0.003, weight_decay=0.01, adjust_lr_fn="match_rms_adamw"
        )
        opt = LAMuon(model, mats, "B", 1.0)
        for _ in range(4):
            for x in model.parameters():
                x.grad = torch.randn_like(x)
            for u, x in zip(ref, mats):
                u.grad = x.grad.clone()
            mu.step()
            opt.step()
            for u, x in zip(ref, mats):
                torch.testing.assert_close(u, x, atol=1e-7, rtol=1e-6)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as td:
            data = m.panels(990, CPU)
            for arm in ("Cnoise", "P3", "Csplit", "C2"):

                def run(file, interrupt=None, arm=arm):
                    return m.fit(
                        990, arm, CPU, data, FACTORS, Path(td) / file, 25, interrupt
                    )

                self.assertIsNone(run(arm, 1))
                a, b = run(arm), run("base")
                self.assertEqual(a["rows"][-1]["weights"], b["rows"][-1]["weights"])
                self.assertEqual(a["rows"][-1]["dev"], b["rows"][-1]["dev"])

    def test_screen(self):
        data = m.panels(991, CPU)
        with tempfile.TemporaryDirectory() as td:
            docs = {
                arm: m.fit(991, arm, CPU, data, FACTORS, Path(td) / arm, steps=2)
                for arm in m.SCREEN
            }
            self.assertEqual(len({x["train_stream"] for x in docs.values()}), 1)
            self.assertEqual(len({x["initial"] for x in docs.values()}), 1)
            for arm in ("Ccache", "Csplit", "C3"):
                self.assertEqual(
                    docs[arm]["rows"][0]["weights"], docs["C2"]["rows"][0]["weights"]
                )
