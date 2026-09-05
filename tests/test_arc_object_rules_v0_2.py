import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from research_gym.scripts import arc_object_rules_v0_2 as arc

CONFIG = json.loads(Path("configs/arc_object_rules_v0_2.json").read_text())


def area_config(depth=3, budget=10000):
    config = copy.deepcopy(CONFIG)
    config["predicates"]["boolean_order"] = []
    config["predicates"]["threshold_feature_order"] = ["area"]
    config["tree_search"] = {"maximum_depth":depth,"maximum_recursive_states":budget}
    return config


def fixture(shift=0):
    source = [[0]*10 for _ in range(9)]
    target = copy.deepcopy(source)
    for y,area in [(1,5),(3,6),(5,7)]:
        for x in range(area):
            source[y+shift][x+1] = 8
            target[y+shift][x+1] = 2 if area == 6 else 1
    return {"input":source,"output":target}


class TreeRuleTests(unittest.TestCase):
    def test_two_comparison_rule_and_crossvalidation(self):
        result = arc.evaluate([fixture(),fixture(shift=1)],area_config())
        self.assertTrue(result["full_fit_exact"])
        self.assertTrue(result["all_omitted_demonstrations_exact"])
        self.assertEqual(result["rule"]["kind"],"tree")

    def test_depth_one_cannot_express_middle_interval(self):
        rule,reason,_ = arc.fit([fixture()],area_config(depth=1))
        self.assertIsNone(rule)
        self.assertEqual(reason,"no_consistent_registered_tree")

    def test_state_budget_refuses(self):
        rule,reason,states = arc.fit([fixture()],area_config(budget=1))
        self.assertIsNone(rule)
        self.assertEqual(reason,"recursive_state_budget")
        self.assertEqual(states,1)

    def test_contradictory_features_rejected(self):
        a,b = fixture(),fixture()
        b["output"][1][1:6] = [3]*5
        rule,reason,_ = arc.fit([a,b],area_config())
        self.assertIsNone(rule)
        self.assertEqual(reason,"contradictory_feature_labels")

    def test_omitted_target_not_passed_to_fit(self):
        pairs=[fixture(),fixture(shift=1)]
        original=arc.fit
        with patch.object(arc,"fit",wraps=original) as observed:
            arc.evaluate(pairs,area_config())
        for i,call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(pair is pairs[i] for pair in call.args[0]))

    def test_serialized_rule_replays_without_teacher(self):
        pair=fixture()
        original=copy.deepcopy(pair)
        rule,_,_=arc.fit([pair],area_config())
        restored=json.loads(json.dumps(rule))
        output,events=arc.execute(pair["input"],restored)
        self.assertEqual(output,pair["output"])
        self.assertTrue(any(len(event["decisions"]) == 2 for event in events))
        self.assertEqual(pair,original)

    def test_changed_omitted_target_cannot_change_selected_rule(self):
        a,b=fixture(),fixture(shift=1)
        expected,_,_=arc.fit([a],area_config())
        b["output"][0][0]=9
        result=arc.evaluate([a,b],area_config())
        self.assertEqual(result["omitted_demo_folds"][1]["rule"],expected)
        self.assertFalse(result["omitted_demo_folds"][1]["exact"])


if __name__ == "__main__":
    unittest.main()
