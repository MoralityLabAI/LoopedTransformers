import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from research_gym.scripts import arc_marker_axis_reflection_v0_1 as subject


def fixture(color=4,transform="identity"):
    source = [[0]*10 for _ in range(8)]
    target = [[3]*10 for _ in range(8)]
    for r,c in ((2,3),(3,1),(3,2),(3,3),(4,3)):
        source[r][c] = color
        target[r][c] = color
        target[r][7-c] = color
    for r in (2,3,4):
        source[r][4] = 2
    pair = {"input":source,"output":target}
    if transform == "reverse":
        pair = {k:[list(reversed(row)) for row in grid] for k,grid in pair.items()}
    elif transform == "transpose":
        pair = {k:list(map(list,zip(*grid))) for k,grid in pair.items()}
    elif transform == "reverse_transpose":
        pair = {k:list(map(list,zip(*(list(reversed(row)) for row in grid)))) for k,grid in pair.items()}
    return pair


class MarkerBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("configs/arc_marker_axis_reflection_v0_1.json").read_text())
        self.program = {"marker_color":2,"fill_color":3}

    def test_all_four_sides_and_omitted_demonstrations(self):
        pairs = [fixture(4),fixture(6,"reverse"),fixture(7,"transpose"),fixture(8,"reverse_transpose")]
        result = subject.evaluate(pairs,self.config)
        self.assertTrue(result["full_fit_exact"])
        self.assertTrue(result["all_omitted_demonstrations_exact"])
        self.assertEqual(result["rule"],{"programs":[self.program]})

    def test_new_extent_and_ink_color_without_stored_shape(self):
        rule = subject.fit([fixture(),fixture(6,"transpose")],self.config)[0]
        pair = fixture(9)
        pair["input"][3][0] = 9
        pair["output"][3][0] = pair["output"][3][7] = 9
        self.assertEqual(subject.execute(pair["input"],rule,self.config)[0],pair["output"])

    def test_singleton_marker_axis(self):
        grid = [[0]*6 for _ in range(6)]
        for r,c in ((2,2),(2,3),(3,3)):
            grid[r][c] = 8
        grid[4][3] = 2
        output,trace = subject.draw(grid,self.program,self.config,True)
        self.assertEqual(trace[0]["orientation"],"row")
        self.assertEqual(trace[0]["axis2"],7)
        self.assertEqual(output[5][2:4],[8,8])
        self.assertEqual(output[4][3],8)

    def test_literal_trace_and_input_immutability(self):
        pair = fixture()
        original = copy.deepcopy(pair["input"])
        output,trace = subject.draw(pair["input"],self.program,self.config,True)
        self.assertEqual(original,pair["input"])
        self.assertEqual(output,pair["output"])
        self.assertEqual(trace[0]["axis2"],7)
        for write in trace[0]["writes"]:
            r,c = write["input_cell"]
            rr,cc = write["reflected_cell"]
            self.assertEqual(original[r][c],write["color"])
            self.assertEqual(output[rr][cc],write["color"])

    def test_multicolor_foreground_is_preserved(self):
        grid = [[0]*5 for _ in range(4)]
        grid[1][2],grid[2][2] = 4,6
        grid[1][3] = grid[2][3] = 2
        output,_ = subject.draw(grid,self.program,self.config)
        self.assertEqual(output[1][2:4],[4,4])
        self.assertEqual(output[2][2:4],[6,6])

    def test_gap_both_sides_uncovered_marker_and_clipping_refuse(self):
        grids = [
            [[0,0,0,4,2],[0,0,0,0,0],[0,0,0,0,2]],
            [[0,0,0,0,0],[0,4,2,4,0],[0,4,2,0,0]],
            [[0,0,4,2,0],[0,0,0,2,0],[0,0,0,0,0]],
            [[0,0,0,0],[4,0,4,2],[0,0,0,0]]]
        for grid in grids:
            with self.assertRaisesRegex(subject.base.Unsupported,"no_supported"):
                subject.draw(grid,self.program,self.config)

    def test_empty_marker_and_foreground_refuse(self):
        for grid,reason in (([[0,4]],"marker_absent"),([[0,2]],"foreground_absent")):
            with self.assertRaisesRegex(subject.base.Unsupported,reason):
                subject.draw(grid,self.program,self.config)

    def test_background_fill_is_learned(self):
        pair = fixture()
        pair["output"] = [[7 if value == 3 else value for value in row] for row in pair["output"]]
        rule,_,_ = subject.fit([pair],self.config)
        self.assertEqual(rule,{"programs":[{"marker_color":2,"fill_color":7}]})

    def test_omitted_target_isolation(self):
        pairs = [fixture(),fixture(6,"transpose")]
        before = subject.evaluate(pairs,self.config)["omitted_demo_folds"][0]
        pairs[0]["output"][0][0] = 9
        after = subject.evaluate(pairs,self.config)["omitted_demo_folds"][0]
        self.assertEqual(before["rule"],after["rule"])
        self.assertEqual(before["prediction"],after["prediction"])
        self.assertFalse(after["exact"])

    def test_partial_program_search_refuses(self):
        self.config["grammar"]["marker_colors"] = [2,1]
        self.config["grammar"]["fill_colors"] = [3]
        self.config["grammar"]["maximum_program_attempts"] = 1
        self.assertEqual(subject.fit([fixture()],self.config)[1],"program_budget_exceeded")

    def test_every_retained_program_must_produce_and_agree(self):
        rule = {"programs":[self.program,{"marker_color":2,"fill_color":7}]}
        self.assertEqual(subject.execute(fixture()["input"],rule,self.config)[1],"program_prediction_disagreement")
        with patch.object(subject,"draw",side_effect=[([[1]],None),subject.base.Unsupported("unsupported")]):
            self.assertEqual(subject.execute([[0]],rule,self.config)[1],"unsupported")

    def test_empty_shape_change_and_invalid_program(self):
        self.assertIsNone(subject.fit([],self.config)[0])
        self.assertEqual(subject.fit([{"input":[[2,4]],"output":[[4]]}],self.config)[1],"shape_change_unsupported")
        self.assertEqual(subject.execute([[0]],{"programs":[]},self.config)[1],"empty_version_space")
        with self.assertRaises(ValueError):
            subject.draw([[0]],{"marker_color":0,"fill_color":3},self.config)


if __name__ == "__main__":
    unittest.main()
