import copy
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from research_gym.scripts import relational_notch_controller_v0_1 as subject
from tests.test_relational_notch_graph_v0_1 import ConstantModel
from tests.test_arc_notch_packing_v0_1 import fixture


class RelationalExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.reg,cls.raw,cls.tc,cls.corpus,cls.probs,cls.probes = subject.context()

    def test_frozen_denominators_and_update_budget(self):
        self.assertEqual(len(self.corpus["cases"]),72)
        self.assertEqual(len(self.probes),600)
        self.assertEqual([len(subject.rows_for(self.corpus,s)) for s in subject.SPLITS],[190,142,96])
        self.assertEqual(math.ceil(190/self.reg["training"]["batch_size"])*self.reg["training"]["epochs"],720)
        self.assertEqual(self.reg["training"]["positive_weight"],1200/43)

    def test_component_hash_mismatch_refuses(self):
        with patch.object(subject.teacher.base,"sha",return_value="0"*64):
            with self.assertRaisesRegex(RuntimeError,"Frozen component mismatch"):
                subject.context()

    def test_preparation_manifest_deterministic_and_does_not_relabel(self):
        before = subject.base.digest(self.corpus)
        # Small preflight fixture deliberately cannot pass full-corpus gates.
        case = self.corpus["cases"][0]
        small = {"cases":[case],"states":{case["id"]:self.corpus["states"][case["id"]]}}
        manifest,receipt = subject.preparation_data(self.reg,self.tc,small,self.probs)
        manifest2,receipt2 = subject.preparation_data(self.reg,self.tc,small,self.probs)
        self.assertEqual((manifest,receipt),(manifest2,receipt2))
        self.assertEqual(before,subject.base.digest(self.corpus))
        self.assertEqual(receipt["status"],"failed")
        self.assertEqual(receipt["root_rotation_isomorphisms"],3)

    def test_caps_record_failure_and_prevent_passing(self):
        reg = copy.deepcopy(self.reg)
        reg["graph"]["maximum_nodes"] = 0
        case = self.corpus["cases"][0]
        small = {"cases":[case],"states":{case["id"]:self.corpus["states"][case["id"]]}}
        manifest,receipt = subject.preparation_data(reg,self.tc,small,self.probs)
        self.assertEqual(manifest,[])
        self.assertEqual(receipt["status"],"failed")
        self.assertTrue(receipt["failures"])

    def test_failed_preparation_prevents_optimizer(self):
        with patch.object(subject,"prepared",side_effect=RuntimeError("gate failed")), \
             patch.object(torch.optim,"AdamW",side_effect=AssertionError("No optimizer before gate")):
            with self.assertRaisesRegex(RuntimeError,"gate failed"):
                subject.train("tied_graph",457)

    def test_valid_and_exact_are_separate(self):
        rows = [{"split":"test","valid_placement":True,"exact_target":False,"reason":None},
                {"split":"test","valid_placement":False,"exact_target":False,"reason":"model_refused"}]
        summary = subject.summarize_cases(rows)["test"]
        self.assertEqual(summary["valid_placement_rate"],0.5)
        self.assertEqual(summary["exact_target_rate"],0)
        self.assertEqual(summary["refusal_reasons"],{"model_refused":1})

    def test_no_label_exposure_during_rollout(self):
        case = self.corpus["cases"][0]
        prob = self.probs[case["id"]]
        with patch.object(subject.graph,"labelled_graph",side_effect=AssertionError("No labels")), \
             patch.object(subject.base,"Oracle",side_effect=AssertionError("No search")):
            result = subject.graph.rollout(prob,case["program"],self.tc,self.reg,ConstantModel(1.0))
        self.assertIn("prediction",result)

    def test_omitted_pair_never_enters_its_rule_fit(self):
        pairs = [fixture(3),fixture(4)]
        fits = []
        def fit(subset, tc):
            fits.append(copy.deepcopy(subset))
            return {"programs":[{"host_color":2,"piece_color":5,"placed_color":1}]},None,1
        with patch.object(subject.teacher,"fit",side_effect=fit), \
             patch.object(subject,"execute",return_value=(None,"model_refused",[])):
            result = subject.evaluate_pairs(pairs,self.tc,ConstantModel(-1.0),self.reg)
        self.assertEqual(fits,[pairs,[pairs[1]],[pairs[0]]])
        self.assertFalse(result["full_fit_exact"])
        self.assertFalse(result["all_omitted_demonstrations_exact"])

    def test_untrained_score_equivariance(self):
        case = self.corpus["cases"][0]
        variants = subject.root_variants([case],self.probs,self.tc,self.reg)
        for policy in self.reg["policies"]:
            torch.manual_seed(457)
            result = subject.equivariance(subject.graph.Controller(self.reg,policy).eval(),variants)
            self.assertTrue(result["passed"])
            self.assertEqual(result["rotation_checks"],3)
            self.assertEqual(result["permutation_checks"],1)

    def test_batch_gradient_is_finite_without_optimizer_step(self):
        rows = subject.rows_for(self.corpus,"train")[:2]
        encoded = subject.encoded_rows(rows,self.probs,self.reg)
        x,edges,pad,y = subject.graph.batch(encoded)
        for policy in self.reg["policies"]:
            model = subject.graph.Controller(self.reg,policy)
            logits = model(x,edges,pad)
            active = y>=0
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[active],y[active],
                           pos_weight=torch.tensor(self.reg["training"]["positive_weight"]))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__=="__main__":
    unittest.main()

