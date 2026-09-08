import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from research_gym.scripts import evaluate_learned_notch_controller_v0_1 as subject
from tests.test_arc_notch_packing_v0_1 import fixture


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.config,self.teacher_config = subject.cell.load_config()
        self.program = {"host_color":2,"piece_color":5,"placed_color":1}

    def test_incomplete_matrix_rejected(self):
        config = copy.deepcopy(self.config)
        with tempfile.TemporaryDirectory() as directory:
            config["outputs"]["directory"] = directory
            with self.assertRaisesRegex(RuntimeError,"Incomplete"):
                subject.matrix(config,Path(directory))

    def test_every_program_must_agree_or_refuse(self):
        rule = {"programs":[self.program,dict(self.program,placed_color=7)]}
        a = {"prediction":[[1]],"reason":None}
        b = {"prediction":[[2]],"reason":None}
        with patch.object(subject.cell,"problem",return_value={}):
            with patch.object(subject.cell,"rollout",side_effect=[a,b]):
                self.assertEqual(subject.execute([[0]],rule,None,self.config,self.teacher_config)[1],
                                 "program_prediction_disagreement")
            with patch.object(subject.cell,"rollout",side_effect=[a,{"prediction":None,"reason":"model_refused"}]):
                self.assertEqual(subject.execute([[0]],rule,None,self.config,self.teacher_config)[1],"model_refused")

    def test_omitted_target_cannot_change_learned_rule_or_rollout(self):
        class Positive:
            def __call__(self,x,padding):
                return torch.ones(x.shape[:2])
        pairs = [fixture(),fixture(4,1)]
        before = subject.evaluate_pairs(pairs,self.teacher_config,Positive(),self.config)["omitted_demo_folds"][0]
        pairs[0]["output"][7][7] = 9
        after = subject.evaluate_pairs(pairs,self.teacher_config,Positive(),self.config)["omitted_demo_folds"][0]
        for key in ("rule","prediction","trace"):
            self.assertEqual(before[key],after[key])

    def test_query_execution_cannot_use_placement_search(self):
        class Positive:
            def __call__(self,x,padding):
                return torch.ones(x.shape[:2])
        with patch.object(subject.cell.teacher,"fit",side_effect=AssertionError("No fit at query")), \
             patch.object(subject.cell.Oracle,"feasible",side_effect=AssertionError("No search at query")), \
             patch.object(subject.cell.teacher,"search",side_effect=AssertionError("No search at query")):
            output,reason,traces = subject.execute(fixture()["input"],{"programs":[self.program]},
                                                   Positive(),self.config,self.teacher_config)
        self.assertTrue(traces)


if __name__ == "__main__":
    unittest.main()

