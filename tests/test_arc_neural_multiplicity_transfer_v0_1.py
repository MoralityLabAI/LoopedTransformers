import copy
import itertools
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from research_gym.scripts import arc_neural_multiplicity_transfer_v0_1 as subject
from tests.test_arc_shape_multiplicity_v0_1 import fixture


class NeuralTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = [subject.cell.semantic_target(s,i) for s,i in subject.cell.local_examples()]

    def setUp(self):
        self.config = json.loads(subject.DEFAULT_CONFIG.read_text())
        self.teacher_config = json.loads(Path("configs/arc_shape_multiplicity_v0_1.json").read_text())
        self.runtime = subject.Runtime(self.table)
        self.module = subject.LearnedMultiplicity(self.table,self.teacher_config,self.config)

    def test_all_local_destination_writes_match_independent_oracle(self):
        for index,(state,instruction) in enumerate(subject.cell.local_examples()):
            actual = self.runtime.step(subject.state_code(state),instruction.op,instruction.bit,instruction.mode)
            expected = subject.state_code(subject.cell.oracle_step(state,instruction))
            self.assertEqual(actual,expected,index)

    def test_exhaustive_short_equality_and_long_endpoints(self):
        for length in (1,2,3,4):
            vectors = list(itertools.product((0,1),repeat=length))
            for left in vectors:
                for right in vectors:
                    result = self.runtime.compare(left,right)
                    self.assertEqual(result["prediction"],int(left == right))
                    self.assertEqual(result["semantic_steps"],5*length)
        vector = (0,)*904
        for position in (0,903):
            changed = list(vector)
            changed[position] = 1
            self.assertEqual(self.runtime.compare(vector,changed)["prediction"],0)
        self.assertEqual(self.runtime.compare(vector,vector)["prediction"],1)

    def test_literal_saved_accumulator_and_state_trace(self):
        result = self.runtime.compare((1,0,1),(1,1,1),capture=True)
        state = subject.cell.State(1,0,0)
        expected = [subject.state_code(state)]
        for a,b in zip((1,0,1),(1,1,1)):
            saved = state.left
            for op,bit in ((1,b),(5,a),(7,0),(1,saved),(3,0)):
                state = subject.cell.oracle_step(state,subject.cell.Instruction(op,bit,0))
                expected.append(subject.state_code(state))
        self.assertEqual(result["states"],expected)
        self.assertEqual(result["prediction"],0)

    def test_repeated_fold_and_group_classes(self):
        for length in range(5):
            for bits in itertools.product((0,1),repeat=length):
                self.assertEqual(self.runtime.repeated(bits)["prediction"],int(any(bits)))
        rows,steps = self.runtime.relations([(1,0),(0,1),(1,0),(1,0)],1000)
        self.assertEqual([row["class"] for row in rows],["repeated","unique","repeated","repeated"])
        self.assertEqual(steps,4*3*(5*2+2))

    def test_errors_enter_and_propagate_without_correction(self):
        vector = (0,)*900
        original = self.runtime.compare(vector,vector)
        changed = self.runtime.compare(vector,vector,force_step=1)
        self.assertNotEqual(original["prefix_states"][2],changed["prefix_states"][2])
        self.assertEqual((original["prediction"],changed["prediction"]),(1,0))
        original = self.runtime.repeated([0,0,0])
        changed = self.runtime.repeated([0,0,0],force_step=0)
        self.assertNotEqual(original["states"][1],changed["states"][1])
        self.assertEqual((original["prediction"],changed["prediction"]),(0,1))

    def test_real_grid_path_never_calls_symbolic_semantics(self):
        pairs = [fixture(),fixture(7,1)]
        with patch.object(subject.teacher,"features",side_effect=AssertionError("symbolic grouping")):
            with patch.object(subject.cell,"semantic_target",side_effect=AssertionError("teacher correction")):
                with patch.object(subject.cell,"oracle_step",side_effect=AssertionError("oracle correction")):
                    rule,_,_ = self.module.fit(pairs)
                    self.assertIsNotNone(rule)
                    for pair in pairs:
                        self.assertEqual(self.module.execute(pair["input"],rule)[0],pair["output"])

    def test_wrong_predictions_write_wrong_grid_and_change_induction(self):
        pair = fixture()
        rule = subject.teacher.fit([pair,fixture(7,1)],self.teacher_config)[0]
        wrong = subject.LearnedMultiplicity([0]*576,self.teacher_config,self.config)
        output,reason = wrong.execute(pair["input"],rule)
        self.assertIsNone(reason)
        self.assertNotEqual(output,pair["output"])
        self.assertEqual({v for row in output for v in row},{0,2})
        self.assertIsNone(wrong.fit([pair,fixture(7,1)])[0])

    def test_policy_ambiguity_and_omitted_target_isolation(self):
        pairs = [fixture(),fixture(7,1)]
        result = self.module.evaluate(pairs,self.config)
        self.assertTrue(result["all_omitted_demonstrations_exact"])
        before = result["omitted_demo_folds"][0]
        pairs[0]["output"][0][0] = 7
        after = self.module.evaluate(pairs,self.config)["omitted_demo_folds"][0]
        self.assertEqual(before["rule"],after["rule"])
        self.assertEqual(before["prediction"],after["prediction"])
        self.assertFalse(after["exact"])
        query = fixture()["input"]
        for r,c in ((1,7),(2,7),(2,8)):
            query[r][c] = 3
        self.assertEqual(self.module.execute(query,result["rule"])[1],"program_prediction_disagreement")

    def test_budget_checked_despite_operand_and_feature_caches(self):
        self.runtime.compare((0,1),(0,1))
        with self.assertRaisesRegex(subject.base.Unsupported,"budget"):
            self.runtime.relations([(0,1),(0,1)],0)
        pair = fixture()
        program = {"equivalence":"translation","color_sensitive":False}
        self.module.features(pair["input"],program)
        self.config["runtime"]["maximum_semantic_steps_per_features"] = 0
        with self.assertRaisesRegex(subject.base.Unsupported,"budget"):
            self.module.features(pair["input"],program)

    def test_structural_and_mapping_refusals(self):
        pair = fixture()
        pair["output"] = [[1]]
        self.assertEqual(self.module.fit([pair])[1],"shape_change_unsupported")
        self.assertIsNone(self.module.fit([])[0])
        self.assertEqual(self.module.execute([[0]],{"programs":[]})[1],"empty_version_space")
        with self.assertRaises(subject.base.Unsupported):
            self.module.features([[0]],{"equivalence":"translation","color_sensitive":False})

    def test_invalid_table_prediction_refuses_instead_of_repair(self):
        with self.assertRaises(ValueError):
            subject.Runtime([0]*575)
        invalid = subject.Runtime([3]*576)
        with self.assertRaisesRegex(subject.base.Unsupported,"invalid_predicted_symbol"):
            invalid.compare((0,),(0,))

    def test_frozen_component_hash_guard(self):
        entry = {"path":str(subject.DEFAULT_CONFIG),"sha256":"0"*64}
        with self.assertRaisesRegex(RuntimeError,"Frozen component"):
            subject.check_components({"components":{"test":entry}})


if __name__ == "__main__":
    unittest.main()
