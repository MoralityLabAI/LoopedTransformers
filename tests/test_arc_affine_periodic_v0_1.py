import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from research_gym.scripts import arc_affine_periodic_v0_1 as subject


def fixture(period=3,size=7):
    target = [[1+(r+c)%period for c in range(size)] for r in range(size)]
    source = [[target[r][c] if r+c < period else 0 for c in range(size)] for r in range(size)]
    return {"input":source,"output":target}


class AffinePeriodicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = [subject.transfer.cell.semantic_target(s,i) for s,i in subject.transfer.cell.local_examples()]

    def setUp(self):
        self.config = json.loads(subject.DEFAULT_CONFIG.read_text())
        self.oracle = subject.AffineRepair(subject.OracleConsensus(),self.config)
        self.neural = subject.AffineRepair(
            subject.NeuralConsensus(subject.transfer.Runtime(self.table)),self.config)
        self.program = {"mask_color":0,"direction":[1,1]}

    def test_diagonal_sparse_support_and_new_period(self):
        pairs = [fixture(),fixture(4)]
        for module in (self.oracle,self.neural):
            result = module.evaluate(pairs,self.config)
            self.assertTrue(result["all_omitted_demonstrations_exact"])
            self.assertEqual(result["rule"],{"programs":[self.program]})
            query = fixture(5,9)
            self.assertEqual(module.execute(query["input"],result["rule"])[0],query["output"])

    def test_literal_copy_trace_and_preserved_input(self):
        pair = fixture()
        original = copy.deepcopy(pair["input"])
        output,trace = self.neural.draw(pair["input"],self.program,with_trace=True)
        self.assertEqual(original,pair["input"])
        self.assertEqual(output,pair["output"])
        self.assertEqual(trace[0]["witness_periods"],[3])
        self.assertEqual(len(trace[0]["phases"][0]["known_cells"]),1)
        for event in trace[0]["writes"]:
            r,c = event["cell"]
            known = trace[0]["phases"][event["phase"]]["known_cells"][0]
            self.assertEqual(output[r][c],original[known[0]][known[1]])

    def test_anti_diagonal_direction(self):
        pair = fixture()
        source = [list(reversed(row)) for row in pair["input"]]
        target = [list(reversed(row)) for row in pair["output"]]
        output,_ = self.neural.draw(source,{"mask_color":0,"direction":[1,-1]})
        self.assertEqual(output,target)

    def test_ambiguous_periods_refuse(self):
        for module in (self.oracle,self.neural):
            with self.assertRaisesRegex(subject.base.Unsupported,"disagreement"):
                module.draw([[1,2,1,0,0,0]],{"mask_color":0,"direction":[0,1]})

    def test_mask_missing_all_masked_and_low_support(self):
        for grid,reason in (([[1,2]],"mask_absent"),([[0,0]],"insufficient_known"),
                            ([[1,0]],"insufficient_known")):
            with self.assertRaisesRegex(subject.base.Unsupported,reason):
                self.neural.draw(grid,self.program)

    def test_group_primitive_and_wrong_prediction_is_not_repaired(self):
        for values in ((1,),(1,1),(1,2),(9,9,9),(2,2,3)):
            self.assertEqual(self.neural.consensus(values)["accepted"],
                             self.oracle.consensus(values)["accepted"])
        wrong = subject.AffineRepair(
            subject.NeuralConsensus(subject.transfer.Runtime([1]*576)),self.config)
        # Wrong neural agreement accepts contradictory observations; no exact correction.
        output,_ = wrong.draw([[1,2,0]],{"mask_color":0,"direction":[1,0]})
        self.assertEqual(output,[[1,2,1]])
        with self.assertRaises(subject.base.Unsupported):
            self.oracle.draw([[1,2,0]],{"mask_color":0,"direction":[1,0]})

    def test_forced_error_enters_and_changes_final(self):
        normal = self.neural.consensus((2,2,2))
        forced = self.neural.consensus((2,2,2),force_step=0)
        self.assertNotEqual(normal["fold_states"][1],forced["fold_states"][1])
        self.assertTrue(normal["accepted"])
        self.assertFalse(forced["accepted"])

    def test_omitted_target_isolation(self):
        pairs = [fixture(),fixture(4)]
        before = self.neural.evaluate(pairs,self.config)["omitted_demo_folds"][0]
        pairs[0]["output"][0][0] = 8
        after = self.neural.evaluate(pairs,self.config)["omitted_demo_folds"][0]
        self.assertEqual(before["rule"],after["rule"])
        self.assertEqual(before["prediction"],after["prediction"])
        self.assertFalse(after["exact"])

    def test_search_budgets_include_cached_work(self):
        pair = fixture()
        self.neural.draw(pair["input"],self.program)
        self.config["grammar"]["maximum_logical_semantic_steps_per_inference"] = 0
        with self.assertRaisesRegex(subject.base.Unsupported,"budget"):
            self.neural.draw(pair["input"],self.program)
        self.config["grammar"]["maximum_program_attempts"] = 1
        self.assertEqual(self.oracle.fit([pair])[1],"program_budget_exceeded")

    def test_partial_program_search_refuses_even_if_first_fits(self):
        config = copy.deepcopy(self.config)
        config["grammar"]["directions"] = [[1,1],[1,0]]
        config["grammar"]["maximum_program_attempts"] = 1
        module = subject.AffineRepair(subject.OracleConsensus(),config)
        self.assertEqual(module.fit([fixture()])[1],"program_budget_exceeded")

    def test_no_symbolic_agreement_used_in_neural_path(self):
        with patch.object(subject.OracleConsensus,"__call__",side_effect=AssertionError("oracle")):
            with patch.object(subject.transfer.cell,"semantic_target",side_effect=AssertionError("teacher")):
                with patch.object(subject.transfer.cell,"oracle_step",side_effect=AssertionError("oracle step")):
                    output,_ = self.neural.draw(fixture()["input"],self.program)
                    self.assertEqual(output,fixture()["output"])

    def test_all_retained_programs_must_agree_or_produce(self):
        rule = {"programs":[self.program,{"mask_color":0,"direction":[1,0]}]}
        with patch.object(self.neural,"draw",side_effect=[([[1]],None),([[2]],None)]):
            self.assertEqual(self.neural.execute([[0]],rule)[1],"program_prediction_disagreement")
        with patch.object(self.neural,"draw",side_effect=[([[1]],None),subject.base.Unsupported("unsupported")]):
            self.assertEqual(self.neural.execute([[0]],rule)[1],"unsupported")

    def test_empty_shape_and_hash_guards(self):
        self.assertIsNone(self.neural.fit([])[0])
        self.assertEqual(self.neural.fit([{"input":[[1,0]],"output":[[1]]}])[1],"shape_change_unsupported")
        self.assertEqual(self.neural.execute([[0]],{"programs":[]})[1],"empty_version_space")
        with self.assertRaisesRegex(RuntimeError,"Frozen component"):
            subject.check_components({"components":{"x":{"path":str(subject.DEFAULT_CONFIG),"sha256":"0"*64}}})


if __name__ == "__main__":
    unittest.main()
