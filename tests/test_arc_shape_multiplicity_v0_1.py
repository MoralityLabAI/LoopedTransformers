import copy
import json
from pathlib import Path
import unittest

from research_gym.scripts import arc_shape_multiplicity_v0_1 as subject


def fixture(color=8, kind=0, repeat_count=2):
    repeated = ((0,0),(1,0),(1,1)) if kind == 0 else ((0,0),(0,1),(0,2),(1,1))
    unique = ((0,0),(0,1),(1,0),(1,1)) if kind == 0 else ((0,0),(0,1),(0,2))
    source = [[0]*20 for _ in range(12)]
    target = copy.deepcopy(source)
    for index in range(repeat_count):
        for r,c in repeated:
            source[1+r][1+6*index+c] = color
            target[1+r][1+6*index+c] = 1
    for r,c in unique:
        source[7+r][3+c] = color
        target[7+r][3+c] = 2
    return {"input":source,"output":target}


class MultiplicityTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("configs/arc_shape_multiplicity_v0_1.json").read_text())
        self.pairs = [fixture(),fixture(7,1)]
        self.rule = subject.fit(self.pairs,self.config)[0]
        self.assertIsNotNone(self.rule)

    def test_all_omitted_folds_and_unseen_shapes(self):
        result = subject.evaluate(self.pairs,self.config)
        self.assertTrue(result["all_omitted_demonstrations_exact"])
        self.assertEqual(len(self.rule["programs"]),4)
        for kind in (0,1):
            pair = fixture(6,kind,3)
            self.assertEqual(subject.execute(pair["input"],self.rule,self.config)[0],pair["output"])
        self.assertEqual(set(self.rule["programs"][0]),{"equivalence","color_sensitive","mapping"})

    def test_translation_and_dihedral_signatures(self):
        cells = ((0,0),(1,0),(1,1))
        shifted = tuple((r+7,c+11) for r,c in cells)
        rotated = tuple((c,-r) for r,c in cells)
        self.assertEqual(subject.shape_signature(cells,"translation"),subject.shape_signature(shifted,"translation"))
        self.assertNotEqual(subject.shape_signature(cells,"translation"),subject.shape_signature(rotated,"translation"))
        self.assertEqual(subject.shape_signature(cells,"dihedral"),subject.shape_signature(rotated,"dihedral"))
        mirrored = tuple((r,-c) for r,c in cells)
        self.assertEqual(subject.shape_signature(cells,"dihedral"),subject.shape_signature(mirrored,"dihedral"))

    def test_trace_groups_and_no_input_mutation(self):
        pair = fixture()
        original = copy.deepcopy(pair["input"])
        output,trace = subject.draw(pair["input"],self.rule["programs"][0],self.config,True)
        self.assertEqual(original,pair["input"])
        self.assertEqual(output,pair["output"])
        self.assertEqual([event["multiplicity"] for event in trace],[2,2,1])
        self.assertEqual(trace[0]["matching_object_indices"],[0,1])
        for event in trace:
            for r,c in event["cells"]:
                self.assertEqual(output[r][c],event["output_color"])

    def test_color_policy_disagreement_refuses(self):
        pair = fixture()
        for r,c in ((1,7),(2,7),(2,8)):
            pair["input"][r][c] = 3
        self.assertEqual(subject.execute(pair["input"],self.rule,self.config)[1],
                         "program_prediction_disagreement")

    def test_shape_policy_disagreement_refuses(self):
        pair = fixture()
        pair["input"][2][7] = 0
        pair["input"][1][8] = 8
        self.assertEqual(subject.execute(pair["input"],self.rule,self.config)[1],
                         "program_prediction_disagreement")

    def test_conflicting_targets_refuse(self):
        pair = fixture()
        pair["output"][1][1] = 2
        pair["output"][2][1] = 2
        pair["output"][2][2] = 2
        self.assertIsNone(subject.fit([pair,fixture(7,1)],self.config)[0])

    def test_unobserved_class_and_constant_targets_refuse(self):
        pair = fixture()
        for grid in pair.values():
            for row in range(7,9):
                for col in range(3,5):
                    grid[row][col] = 0
        self.assertIsNone(subject.fit([pair],self.config)[0])
        pair = fixture()
        pair["output"] = [[1 if value else 0 for value in row] for row in pair["input"]]
        self.assertIsNone(subject.fit([pair],self.config)[0])

    def test_structural_failures(self):
        for reason,modify in [
            ("shape_change_unsupported",lambda p:p.update(output=[[1]])),
            ("background_change",lambda p:p["output"][0].__setitem__(0,1)),
            ("nonuniform_object_recolor",lambda p:p["output"][1].__setitem__(1,2)),
            ("foreground_erasure",lambda p:p.update(output=[[0]*20 for _ in range(12)]))]:
            pair = fixture()
            modify(pair)
            self.assertEqual(subject.fit([pair],self.config)[1],reason)

    def test_partial_search_and_object_cap_refuse(self):
        self.config["grammar"]["maximum_program_attempts"] = 1
        self.assertEqual(subject.fit(self.pairs,self.config)[1],"program_budget_exceeded")
        self.config["grammar"]["maximum_objects"] = 2
        self.assertEqual(subject.execute(fixture()["input"],self.rule,self.config)[1],
                         "object_budget_exceeded")

    def test_omitted_target_isolated(self):
        pairs = copy.deepcopy(self.pairs)
        before = subject.evaluate(pairs,self.config)["omitted_demo_folds"][0]
        pairs[0]["output"][0][0] = 7
        after = subject.evaluate(pairs,self.config)["omitted_demo_folds"][0]
        self.assertEqual(before["rule"],after["rule"])
        self.assertEqual(before["prediction"],after["prediction"])
        self.assertFalse(after["exact"])

    def test_missing_mapping_and_empty_inputs(self):
        program = copy.deepcopy(self.rule["programs"][0])
        del program["mapping"]["unique"]
        self.assertEqual(subject.execute(fixture()["input"],{"programs":[program]},self.config)[1],
                         "unobserved_multiplicity_class")
        self.assertEqual(subject.execute([[0]],self.rule,self.config)[1],"no_foreground_objects")
        self.assertIsNone(subject.fit([],self.config)[0])
        self.assertEqual(subject.execute([[0]],{"programs":[]},self.config)[1],"empty_version_space")


if __name__ == "__main__":
    unittest.main()
