import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from research_gym.scripts import arc_masked_reflection_v0_1 as subject


def fixture(color=2, mask=9):
    target = [[0,0,color,0,color,0,0,0],
              [0,color,color,color,color,color,0,0],
              [0,0,color,0,color,0,0,0],
              [0,0,0,0,0,0,0,0]]
    grid = copy.deepcopy(target)
    for row in (0,1):
        for col in (4,5):
            grid[row][col] = mask
    return {"input": grid, "output": target}


class ReflectionTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("configs/arc_masked_reflection_v0_1.json").read_text())
        self.program = {"orientation": "reflect_columns"}

    def test_off_center_repair_and_literal_trace(self):
        pair = fixture()
        original = copy.deepcopy(pair["input"])
        output, trace = subject.draw(pair["input"], self.program, self.config, True)
        self.assertEqual(output, pair["output"])
        self.assertEqual(pair["input"], original)
        self.assertTrue(trace)
        self.assertEqual({event["axis2"] for event in trace}, {6})
        for event in trace:
            for write in event["writes"]:
                r,c = write["destination"]
                mr,mc = write["mirror"]
                self.assertFalse(write["outside_background"])
                self.assertEqual(output[r][c], original[mr][mc])
                self.assertEqual(write["value"], output[r][c])

    def test_variable_mask_and_foreground_colors_all_omitted(self):
        result = subject.evaluate([fixture(), fixture(3,8)], self.config)
        self.assertTrue(result["full_fit_exact"])
        self.assertTrue(result["all_omitted_demonstrations_exact"])
        self.assertEqual(result["rule"], {"programs":[self.program]})

    def test_transpose_vertical_repair(self):
        pair = fixture()
        pair = {key: list(map(list, zip(*grid))) for key,grid in pair.items()}
        output, _ = subject.draw(pair["input"], {"orientation":"reflect_rows"}, self.config)
        self.assertEqual(output, pair["output"])

    def test_half_cell_axis(self):
        grid = ((0,2,9,9), (2,2,9,9), (0,0,0,0))
        reconstructed = subject.reconstruct(grid, 9, "reflect_columns", 3)
        self.assertIsNotNone(reconstructed)
        self.assertEqual(reconstructed[0], ((0,2,2,0),(2,2,2,2),(0,0,0,0)))

    def test_masked_mirror_partner_refuses(self):
        self.assertIsNone(subject.reconstruct(((2,9,9,2),),9,"reflect_columns",3))

    def test_known_mirror_disagreement_refuses(self):
        self.assertIsNone(subject.reconstruct(((2,0,3,9,9),),9,"reflect_columns",2))

    def test_outside_canvas_is_explicit_background(self):
        result = subject.reconstruct(((2,0,2,9,9),(2,0,2,9,9)),9,"reflect_columns",2)
        self.assertEqual(result[0], ((2,0,2,0,0),(2,0,2,0,0)))
        self.assertTrue(all(write[-1] for write in result[1]))

    def test_no_foreground_and_nonrectangle_masks_refuse(self):
        for grid in ([[9,9],[9,9]], [[9,0,9],[0,2,0],[9,0,9]]):
            with self.assertRaises(subject.base.Unsupported):
                subject.draw(grid, self.program, self.config)

    def test_budget_failure_does_not_accept_partial_search(self):
        self.config["grammar"]["maximum_axis_mask_attempts"] = 0
        with self.assertRaisesRegex(subject.base.Unsupported, "budget"):
            subject.draw(fixture()["input"],self.program,self.config)

    def test_different_axis_mask_completions_refuse(self):
        first = (9, 2, ((1,1),), ())
        second = (8, 3, ((2,2),), ())
        with patch.object(subject, "search", return_value=((first,second),2)):
            with self.assertRaisesRegex(subject.base.Unsupported, "disagreement"):
                subject.draw([[1,9]],self.program,self.config)

    def test_every_retained_orientation_must_agree_and_produce(self):
        rule = {"programs":[self.program,{"orientation":"reflect_rows"}]}
        with patch.object(subject, "draw", side_effect=[([[1]],None),([[2]],None)]):
            self.assertEqual(subject.execute([[9]],rule,self.config)[1],"program_prediction_disagreement")
        with patch.object(subject, "draw", side_effect=[([[1]],None),subject.base.Unsupported("unsupported")]):
            self.assertEqual(subject.execute([[9]],rule,self.config),(None,"unsupported"))

    def test_omitted_target_cannot_change_its_prediction(self):
        pairs = [fixture(),fixture(3,8)]
        before = subject.evaluate(pairs,self.config)["omitted_demo_folds"][0]
        pairs[0]["output"][0][0] = 7
        after = subject.evaluate(pairs,self.config)["omitted_demo_folds"][0]
        for key in ("rule","prediction","fit_refusal_reason","inference_refusal_reason"):
            self.assertEqual(before[key],after[key])
        self.assertFalse(after["exact"])

    def test_empty_shape_change_and_empty_version_space(self):
        self.assertIsNone(subject.fit([],self.config)[0])
        pair = fixture()
        pair["output"] = [[2]]
        self.assertEqual(subject.fit([pair],self.config)[1],"shape_change_unsupported")
        self.assertEqual(subject.execute([[0]],{"programs":[]},self.config)[1],"empty_version_space")


if __name__ == "__main__":
    unittest.main()
