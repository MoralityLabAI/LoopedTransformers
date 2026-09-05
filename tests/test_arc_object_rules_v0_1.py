import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from research_gym.scripts import arc_object_rules_v0_1 as arc

CONFIG = json.loads(Path("configs/arc_object_rules_v0_1.json").read_text())


def fixture(square_color=2, rectangle_color=1, shift=0):
    source = [[0]*10 for _ in range(7)]
    target = copy.deepcopy(source)
    for y,x in [(1+shift,1),(1+shift,2),(2+shift,1),(2+shift,2)]:
        source[y][x] = 8
        target[y][x] = square_color
    for y,x in [(1,6),(2,6),(3,6)]:
        source[y][x] = 8
        target[y][x] = rectangle_color
    return {"input":source, "output":target}


class ObjectRuleTests(unittest.TestCase):
    def test_square_rule_learned_and_crossvalidated(self):
        result = arc.evaluate([fixture(), fixture(shift=1)], CONFIG)
        self.assertEqual(result["rule"]["predicate"], {"feature":"square","operator":"is_true"})
        self.assertTrue(result["all_omitted_demonstrations_exact"])
        self.assertEqual(len(result["full_fit_traces"][0]["events"]),2)

    def test_uniform_baseline_precedes_stumps(self):
        rule, reason = arc.fit([fixture(3,3)], CONFIG)
        self.assertEqual(rule, {"kind":"constant","color":3})
        self.assertIsNone(reason)

    def test_unknown_target_not_used_in_fold_selection(self):
        first, second = fixture(), fixture(4,5,shift=1)
        expected, _ = arc.fit([first], CONFIG)
        result = arc.evaluate([first,second], CONFIG)
        self.assertEqual(result["omitted_demo_folds"][1]["rule"], expected)
        self.assertFalse(result["omitted_demo_folds"][1]["exact"])

    def test_omitted_pair_never_passed_to_fit(self):
        pairs = [fixture(),fixture(shift=1),fixture(shift=2)]
        original = arc.fit
        with patch.object(arc, "fit", wraps=original) as observed:
            arc.evaluate(pairs, CONFIG)
        calls = observed.call_args_list
        self.assertEqual(len(calls),4)
        for i, call in enumerate(calls[1:]):
            self.assertFalse(any(pair is pairs[i] for pair in call.args[0]))

    def test_background_and_nonuniform_changes_refused(self):
        pair = fixture()
        pair["output"][0][0] = 9
        self.assertEqual(arc.fit([pair], CONFIG)[1], "background_change")
        pair = fixture()
        pair["output"][1][1] = 7
        self.assertEqual(arc.fit([pair], CONFIG)[1], "nonuniform_object_recolor")

    def test_execute_cannot_mutate_input(self):
        pair = fixture()
        original = copy.deepcopy(pair)
        rule,_ = arc.fit([pair], CONFIG)
        arc.execute(pair["input"],rule)
        self.assertEqual(pair,original)

    def test_monochrome_connectivity_and_background_tie(self):
        background, parts = arc.objects([[0,1],[1,0]])
        self.assertEqual(background,0)
        self.assertEqual(len(parts),2)

    def test_invalid_color_and_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            arc.objects([[10]])
        pair = fixture()
        pair["output"] = [[0]]
        self.assertEqual(arc.fit([pair], CONFIG)[1], "shape_change")

    def test_single_demo_cannot_claim_crossvalidation(self):
        result = arc.evaluate([fixture()],CONFIG)
        self.assertFalse(result["all_omitted_demonstrations_exact"])
        self.assertIsNone(result["omitted_demo_folds"][0]["rule"])


if __name__ == "__main__":
    unittest.main()
