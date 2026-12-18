import tempfile
import unittest
from pathlib import Path

import torch

from transfer import Recurrent, evaluate, m, run
from worlds import oracle, panel_set, world


class Checks(unittest.TestCase):
    def setUp(self):
        self.cpu = torch.device("cpu")
        m.configure(self.cpu)

    def test_symbols(self):
        for reverse in (False, True):
            batch = world(torch.Generator().manual_seed(123), 8, 8, 5, reverse)
            torch.testing.assert_close(oracle(batch), batch[2])
            self.assertTrue(torch.all(batch[2][:, 8:16].sum(-1) == 1))

    def test_permutation(self):
        batch = world(torch.Generator().manual_seed(111), 8, 6, 3)
        model = Recurrent(96)
        init, x, _ = batch
        a = model(init, x)[0][-1]
        b = model(init.flip(1), x.flip(2))[0][-1].flip(1)
        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-6)
        rows = evaluate(model, batch, self.cpu, True)
        self.assertEqual(
            set(rows),
            {"correct", "wrong", "wrong2", "independent", "zero", "tokens", "native"},
        )

    def test_recovery(self):
        data = panel_set(993)
        with (
            tempfile.TemporaryDirectory() as folder,
            tempfile.TemporaryDirectory() as other,
        ):
            args = (993, 48, "C2", 4, self.cpu)
            self.assertIsNone(run(*args, Path(folder), data, interval=2, interrupt=2))
            r = run(*args, Path(folder), data, interval=2)
            s = run(*args, Path(other), data, interval=2)
            self.assertEqual(r["rows"][-1]["weights"], s["rows"][-1]["weights"])
            self.assertEqual(r["rows"][-1]["dev"], s["rows"][-1]["dev"])
            self.assertEqual(r["tokens"], 4 * 24 * 6 * 3)
