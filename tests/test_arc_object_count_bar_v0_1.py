import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from research_gym.scripts import arc_object_count_bar_v0_1 as arc

CONFIG=json.loads(Path("configs/arc_object_count_bar_v0_1.json").read_text())


def fixture(first=2,second=1):
    source=[[0]*12 for _ in range(8)]
    colors=[1]*first+[2]*second
    for index,color in enumerate(colors):
        top=1+3*(index//3)
        left=1+3*(index%3)
        for r in (top,top+1):
            for c in (left,left+1):
                source[r][c]=color
    source[7][11]=7
    return {"input":source,"output":[[1]*first+[0]*second]}


class CountBarTests(unittest.TestCase):
    def test_color_counts_and_shape_change(self):
        result=arc.evaluate([fixture(),fixture(1,2)],CONFIG)
        self.assertTrue(result["full_fit_exact"])
        self.assertTrue(result["all_omitted_demonstrations_exact"])
        self.assertEqual(result["canonical_traces"][0]["output"],[[1,1,0]])

    def test_selector_disagreement_refuses_new_noise(self):
        rule,_,_=arc.fit([fixture(),fixture(1,2)],CONFIG)
        query=fixture()["input"]
        query[0][10]=1
        query[0][11]=1
        output,reason=arc.execute(query,rule,CONFIG)
        self.assertIsNone(output)
        self.assertEqual(reason,"program_prediction_disagreement")

    def test_uniform_rule_accepts_unseen_input_colors(self):
        pair=fixture()
        program={"selector":"two_by_two","orientation":"row","kind":"uniform","symbol":6}
        pair["input"]=[[9 if c else 0 for c in row] for row in pair["input"]]
        self.assertEqual(arc.draw(pair["input"],program,CONFIG)[0],[[6,6,6]])

    def test_by_color_unknown_selected_color_refuses(self):
        rule,_,_=arc.fit([fixture(),fixture(1,2)],CONFIG)
        query=[[8 if c==1 else c for c in row] for row in fixture()["input"]]
        self.assertEqual(arc.execute(query,rule,CONFIG)[1],"unknown_selected_color")

    def test_column_orientation(self):
        pair=fixture()
        program={"selector":"two_by_two","orientation":"column","kind":"uniform","symbol":4}
        self.assertEqual(arc.draw(pair["input"],program,CONFIG)[0],[[4],[4],[4]])

    def test_omitted_target_not_used(self):
        pairs=[fixture(),fixture(1,2)]
        expected,_,_=arc.fit([pairs[0]],CONFIG)
        pairs[1]["output"]=[[9]]
        result=arc.evaluate(pairs,CONFIG)
        self.assertEqual(result["omitted_demo_folds"][1]["rule"],expected)
        self.assertFalse(result["omitted_demo_folds"][1]["exact"])

    def test_omitted_pair_not_passed_to_fit(self):
        pairs=[fixture(),fixture(1,2)]
        original=arc.fit
        with patch.object(arc,"fit",wraps=original) as observed:
            arc.evaluate(pairs,CONFIG)
        for i,call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(p is pairs[i] for p in call.args[0]))

    def test_budget_exhaustion_refuses_partial_program_set(self):
        config=copy.deepcopy(CONFIG)
        config["grammar"]["maximum_program_attempts"]=1
        self.assertEqual(arc.fit([fixture()],config)[1],"program_budget_exceeded")

    def test_input_and_cached_components_immutable(self):
        pair=fixture()
        original=copy.deepcopy(pair)
        rule,_,_=arc.fit([pair],CONFIG)
        arc.execute(pair["input"],rule,CONFIG)
        self.assertEqual(pair,original)
        component=arc.selected(pair["input"],"all")[0]
        with self.assertRaises(Exception):
            component.color=8

    def test_no_output_for_zero_components(self):
        program={"selector":"all","orientation":"row","kind":"uniform","symbol":1}
        with self.assertRaisesRegex(arc.Unsupported,"object_count"):
            arc.draw([[0,0]],program,CONFIG)


if __name__=="__main__":
    unittest.main()
