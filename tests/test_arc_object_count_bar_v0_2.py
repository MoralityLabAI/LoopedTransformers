import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from research_gym.scripts import arc_object_count_bar_v0_2 as arc
from tests.test_arc_object_count_bar_v0_1 import fixture as variable_fixture

CONFIG=json.loads(Path("configs/arc_object_count_bar_v0_2.json").read_text())


def fixture(first=2,second=1):
    pair=variable_fixture(first,second)
    pair["output"]=[[1]*first+[0]*(5-first)]
    pair["input"][7][10]=1
    return pair


class FixedCapacityTests(unittest.TestCase):
    def test_learns_capacity_counted_color_and_padding(self):
        result=arc.evaluate([fixture(),fixture(4,2),fixture(3,2)],CONFIG)
        self.assertTrue(result["full_fit_exact"])
        self.assertTrue(result["all_omitted_demonstrations_exact"])
        self.assertTrue(all(p["capacity"]==5 and p["count_color"]==1 and p["mark"]==1 and p["pad"]==0
                            for p in result["rule"]["programs"]))

    def test_underdetermined_two_demo_folds_refuse(self):
        result=arc.evaluate([fixture(),fixture(4,2)],CONFIG)
        self.assertTrue(result["full_fit_exact"])
        self.assertFalse(result["all_omitted_demonstrations_exact"])
        self.assertTrue(all(f["inference_refusal_reason"]=="program_prediction_disagreement"
                            for f in result["omitted_demo_folds"]))

    def test_other_color_count_does_not_fill_slots(self):
        rule,_,_=arc.fit([fixture(),fixture(4,2)],CONFIG)
        self.assertEqual(arc.execute(fixture(2,3)["input"],rule,CONFIG)[0],[[1,1,0,0,0]])

    def test_overflow_refuses_instead_of_clipping(self):
        program={"selector":"two_by_two","orientation":"row","placement":"prefix",
                 "capacity":5,"count_color":1,"mark":1,"pad":0}
        with self.assertRaisesRegex(arc.base.Unsupported,"exceeds_capacity"):
            arc.draw(fixture(6,0)["input"],program,CONFIG)

    def test_zero_count_is_all_padding(self):
        program={"selector":"two_by_two","orientation":"row","placement":"prefix",
                 "capacity":5,"count_color":1,"mark":1,"pad":0}
        self.assertEqual(arc.draw([[0,0]],program,CONFIG)[0],[[0,0,0,0,0]])

    def test_suffix_and_column(self):
        program={"selector":"two_by_two","orientation":"column","placement":"suffix",
                 "capacity":5,"count_color":1,"mark":1,"pad":0}
        self.assertEqual(arc.draw(fixture()["input"],program,CONFIG)[0],[[0],[0],[0],[1],[1]])

    def test_omitted_pair_never_reaches_fit(self):
        pairs=[fixture(),fixture(4,2)]
        original=arc.fit
        with patch.object(arc,"fit",wraps=original) as observed:
            arc.evaluate(pairs,CONFIG)
        for i,call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(p is pairs[i] for p in call.args[0]))

    def test_changed_omitted_target_does_not_choose_program(self):
        pairs=[fixture(),fixture(4,2)]
        expected,_,_=arc.fit([pairs[0]],CONFIG)
        pairs[1]["output"]=[[0]*5]
        result=arc.evaluate(pairs,CONFIG)
        self.assertEqual(result["omitted_demo_folds"][1]["rule"],expected)
        self.assertFalse(result["omitted_demo_folds"][1]["exact"])

    def test_capacity_mismatch_refuses(self):
        pairs=[fixture(),fixture(4,2)]
        pairs[1]["output"]=[[1]*4]
        self.assertEqual(arc.fit(pairs,CONFIG)[1],"nonconstant_capacity")

    def test_budget_failure_does_not_accept_partial_candidates(self):
        config=copy.deepcopy(CONFIG)
        config["grammar"]["maximum_program_attempts"]=1
        self.assertEqual(arc.fit([fixture()],config)[1],"program_budget_exceeded")


if __name__=="__main__":
    unittest.main()
