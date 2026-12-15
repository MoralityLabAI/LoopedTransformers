import itertools
import unittest

import analyse as a


class Arithmetic(unittest.TestCase):
    def test_balance(self):
        from interaction import ARMS, order

        for start in (0, 4, 8):
            block = [order(i) for i in range(start, start + 4)]
            for slot in zip(*block, strict=True):
                self.assertEqual(set(slot), set(ARMS))
            self.assertEqual(
                len({edge for row in block for edge in itertools.pairwise(row)}), 12
            )

    def test_masks(self):
        mask = "55" * 8
        self.assertEqual(a.rate(mask), 0.5)
        self.assertEqual(a.rate({str(i): mask for i in range(6)}), 0.5)
        self.assertEqual(a.rate("ff" * 64), 1)
        self.assertEqual(a.unpack("81"), [1, 0, 0, 0, 0, 0, 0, 1])
        with self.assertRaises(AssertionError):
            a.score({"dev": {"native": mask}})

    def test_grid(self):
        def rows(t):
            return {
                k: {
                    "seconds": k * t,
                    "dev": {"native": ("ff" if k == 50 else "00") * 64},
                }
                for k in (1, 25, 50)
            }

        self.assertEqual(a.time_pair(rows(1), rows(2), 50)["equal_gain"], 1.0)
        self.assertEqual(a.time_pair(rows(2), rows(1), 50)["equal_gain"], -1.0)
        self.assertEqual(a.time_pair(rows(3), rows(1), 50)["k_arm"], 0)

    def test_qualification(self):
        table = {
            "C1": {"seconds": 1},
            "C2": {"seconds": 1.4, "gain": 0.5, "equal_gain": -0.1},
            "Cl2": {"seconds": 1.09, "gain": 0.4, "equal_gain": 0.1},
            "Crandom": {"seconds": 1.10, "gain": 0.6, "equal_gain": 0.2},
        }
        self.assertEqual(a.choose(table, ["C2", "Cl2", "Crandom"]), "Cl2")
        self.assertFalse(table["Crandom"]["pass_target"])
