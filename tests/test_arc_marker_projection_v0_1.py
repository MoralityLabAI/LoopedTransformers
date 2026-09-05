import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from research_gym.scripts import arc_marker_projection_v0_1 as arc

CONFIG=json.loads(Path("configs/arc_marker_projection_v0_1.json").read_text())


def fixture(row1=1,row2=4):
    source=[[0]*6 for _ in range(6)]
    source[row1][1]=1
    source[row2][4]=2
    target=[row[:] for row in source]
    for r in range(6):
        target[r][4]=2
    target[row1]=[1]*6
    return {"input":source,"output":target}


class MarkerProjectionTests(unittest.TestCase):
    def test_learns_modes_priority_and_crossvalidates(self):
        result=arc.evaluate([fixture(),fixture(4,1)],CONFIG)
        self.assertTrue(result["full_fit_exact"])
        self.assertTrue(result["all_omitted_demonstrations_exact"])
        program=result["rule"]["programs"][0]
        self.assertEqual(program["modes"],{"1":"row","2":"column"})
        self.assertEqual(program["order"],[2,1])

    def test_undetermined_priority_causes_query_refusal(self):
        pair=fixture()
        pair["output"]=[[1]*6 if r==1 else [2]*6 if r==4 else [0]*6 for r in range(6)]
        rule,_,_=arc.fit([pair],CONFIG)
        self.assertEqual(len(rule["programs"]),2)
        query=[[0]*6 for _ in range(6)]
        query[2][1]=1
        query[2][4]=2
        output,reason=arc.execute(query,rule,CONFIG)
        self.assertIsNone(output)
        self.assertEqual(reason,"program_prediction_disagreement")

    def test_original_addresses_do_not_expand_recursively(self):
        pair=fixture()
        program={"modes":{"1":"row","2":"column"},"order":[1,2]}
        output,trace=arc.draw(pair["input"],program,CONFIG,True)
        self.assertEqual(output[0][0],0)
        self.assertEqual(output[1][4],2)
        self.assertEqual(len(trace),3)

    def test_literal_priority_changes_crossing(self):
        pair=fixture()
        a={"modes":{"1":"row","2":"column"},"order":[1,2]}
        b=dict(a,order=[2,1])
        self.assertEqual(arc.draw(pair["input"],a,CONFIG)[0][1][4],2)
        self.assertEqual(arc.draw(pair["input"],b,CONFIG)[0][1][4],1)

    def test_omitted_target_not_used_for_selection(self):
        pairs=[fixture(),fixture(4,1)]
        expected,_,_=arc.fit([pairs[0]],CONFIG)
        pairs[1]["output"][0][0]=9
        result=arc.evaluate(pairs,CONFIG)
        self.assertEqual(result["omitted_demo_folds"][1]["rule"],expected)
        self.assertFalse(result["omitted_demo_folds"][1]["exact"])

    def test_omitted_pair_never_passed_to_fit(self):
        pairs=[fixture(),fixture(4,1)]
        original=arc.fit
        with patch.object(arc,"fit",wraps=original) as observed:
            arc.evaluate(pairs,CONFIG)
        for i,call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(pair is pairs[i] for pair in call.args[0]))

    def test_budget_does_not_authorize_partial_version_space(self):
        config=copy.deepcopy(CONFIG)
        config["grammar"]["maximum_program_attempts"]=1
        rule,reason,_=arc.fit([fixture()],config)
        self.assertIsNone(rule)
        self.assertEqual(reason,"program_budget_exceeded")

    def test_unknown_colors_and_nonisolated_markers_refuse(self):
        rule,_,_=arc.fit([fixture()],CONFIG)
        query=[[0]*6 for _ in range(6)]
        query[1][1]=3
        self.assertEqual(arc.execute(query,rule,CONFIG)[1],"unknown_color")
        query[1][2]=3
        self.assertEqual(arc.execute(query,rule,CONFIG)[1],"nonisolated_markers")

    def test_inputs_unchanged_and_programs_coordinate_free(self):
        pair=fixture()
        original=copy.deepcopy(pair)
        rule,_,_=arc.fit([pair],CONFIG)
        arc.execute(pair["input"],rule,CONFIG)
        self.assertEqual(pair,original)
        self.assertTrue(all(set(p)=={"modes","order"} for p in rule["programs"]))

    def test_four_color_grammar_fits_registered_budget(self):
        candidates=list(arc.programs([1,2,3,4],CONFIG))
        self.assertEqual(len(candidates),2712)
        self.assertLessEqual(len(candidates),CONFIG["grammar"]["maximum_program_attempts"])


if __name__=="__main__":
    unittest.main()
