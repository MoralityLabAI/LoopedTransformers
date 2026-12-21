"""Unit Tests for Arm 4C (`arm4c_brutal_sudoku_stress`)."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.sudoku_engine import is_valid_solution, lean_propagate
from lcgrt_v3.arm4c_brutal_sudoku_stress.brutal_monsters import load_published_tiers


class TestArm4CBrutalSudokuStress(unittest.TestCase):
    def test_published_tiers_are_unique_valid_disjoint_and_unsolvable_by_prop(self) -> None:
        tiers = load_published_tiers()
        self.assertGreaterEqual(len(tiers["tier2_top95_hard"]), 40)
        self.assertGreaterEqual(len(tiers["tier3_top95_extreme"]), 30)
        self.assertGreaterEqual(len(tiers["tier4_world5_and_hardest"]), 10)
        seen_ids = set()
        seen_clues = set()
        for sp, plist in tiers.items():
            for p in plist:
                self.assertNotIn(p.puzzle_id, seen_ids)
                self.assertNotIn(p.clues, seen_clues)
                seen_ids.add(p.puzzle_id)
                seen_clues.add(p.clues)
                self.assertFalse(p.prop_solvable)
                self.assertGreater(p.prop_remaining, 20)
                self.assertGreaterEqual(p.backtracks, 2)
                self.assertTrue(is_valid_solution(p.clues, p.solution))
                pg, _, unsat, _ = lean_propagate(p.clues)
                self.assertFalse(unsat)
                self.assertGreater(sum(1 for x in pg if x == 0), 20)

    def test_zero_personal_path_leaks(self) -> None:
        arm_dir = Path(__file__).resolve().parent
        leak_pat = re.compile(
            "(" + "C:\\\\" + "Users\\\\|" + "/mnt/c/" + "Users/|" + "\\\\" + "pat" + "ri\\\\|" + "/pat" + "ri/)",
            re.IGNORECASE,
        )
        leaks = []
        for f in arm_dir.rglob("*"):
            if f.is_file() and f.suffix in (".py", ".md", ".json", ".svg"):
                txt = f.read_text(encoding="utf-8", errors="ignore")
                if leak_pat.search(txt):
                    leaks.append(f.name)
        self.assertEqual(leaks, [], f"Path leaks: {leaks}")


if __name__ == "__main__":
    unittest.main()
