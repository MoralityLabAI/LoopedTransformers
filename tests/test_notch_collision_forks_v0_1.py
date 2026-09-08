import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from research_gym.scripts import notch_collision_forks_v0_1 as subject
from tests.test_relational_notch_graph_v0_1 import ConstantModel


class CollisionForkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.reg,cls.cfg,cls.tc,cls.old = subject.context()
        cls.cases = subject.make_cases(cls.reg)

    def test_exact_case_grid_and_geometry_budget(self):
        self.assertEqual(len(self.cases),92)
        self.assertEqual(len({c["id"] for c in self.cases}),92)
        self.assertEqual(len({(c["tail_a"],c["tail_b"],c["spacing"]) for c in self.cases}),23)
        for case in self.cases:
            self.assertGreaterEqual(case["tail_a"]+case["tail_b"],case["spacing"])
            self.assertEqual(set(v for row in case["input"] for v in row),{0,2,5})
            self.assertEqual(set(v for row in case["target"] for v in row),{0,1,2})

    def test_rotation_is_literal_for_input_and_target(self):
        lookup = {(c["tail_a"],c["tail_b"],c["spacing"],c["turns"]):c for c in self.cases}
        for case in self.cases:
            original = lookup[case["tail_a"],case["tail_b"],case["spacing"],0]
            self.assertEqual(case["input"],subject.parent.factors.rotate(original["input"],case["turns"]))
            self.assertEqual(case["target"],subject.parent.factors.rotate(original["target"],case["turns"]))

    def test_all_grids_are_unique_certified_and_have_opposing_scalar_alias(self):
        for case in self.cases:
            root = subject.certify_case(case,self.reg,self.cfg,self.tc)
            self.assertGreaterEqual(len(root["pairs"]),1)
            self.assertGreaterEqual(root["valid_assignments"],1)
            self.assertTrue(subject.teacher.verify_certificate(
                case["input"],case["program"],case["target"],root["target_certificate"],self.tc))
            for pair in root["pairs"]:
                self.assertTrue(pair["identical_features_after_swap"])
                self.assertTrue(pair["changed_relations_after_swap"])
                self.assertNotEqual(pair["positive_candidate_index"],pair["negative_candidate_index"])

    def test_cartesian_reference_independent_of_both_searches(self):
        case = self.cases[0]
        prob = subject.base.problem(case["input"],case["program"],self.tc)
        with patch.object(subject.base,"Oracle",side_effect=AssertionError("No original search")), \
             patch.object(subject.alias,"FixedOrderReference",side_effect=AssertionError("No fixed-order search")):
            valid,attempts = subject.all_assignments(prob,case["program"],self.tc,100000)
        self.assertTrue(valid)
        self.assertTrue(all(r["prediction"]==case["target"] for r in valid))
        self.assertEqual(attempts,len(prob["candidates"][0])*len(prob["candidates"][1]))

    def test_all_three_budgets_fail_closed(self):
        for name in ("cartesian_assignment_budget_per_case","oracle_budget_per_case","fixed_order_budget_per_case"):
            reg = copy.deepcopy(self.reg)
            reg["reference"][name] = 0
            with self.assertRaises(subject.teacher.base.Unsupported):
                subject.certify_case(self.cases[0],reg,self.cfg,self.tc)

    def test_corrupt_target_is_rejected(self):
        case = copy.deepcopy(self.cases[0])
        case["target"][0][0] = 0
        with self.assertRaisesRegex(RuntimeError,"unique valid footprint"):
            subject.certify_case(case,self.reg,self.cfg,self.tc)

    def test_negative_alias_really_has_no_completion(self):
        case = self.cases[0]
        prob = subject.base.problem(case["input"],case["program"],self.tc)
        root = subject.certify_case(case,self.reg,self.cfg,self.tc)
        valid,_ = subject.all_assignments(prob,case["program"],self.tc,100000)
        for pair in root["pairs"]:
            positive = [root["chosen"],pair["positive_candidate_index"]]
            negative = [root["chosen"],pair["negative_candidate_index"]]
            self.assertTrue(any(positive in r["assignment"] for r in valid))
            self.assertFalse(any(negative in r["assignment"] for r in valid))

    def test_model_scoring_uses_no_reference_or_certificate_correction(self):
        case = self.cases[0]
        root = subject.certify_case(case,self.reg,self.cfg,self.tc)
        corpus = {"cases":[case],"roots":[root]}
        with patch.object(subject.base,"Oracle",side_effect=AssertionError("No Oracle")), \
             patch.object(subject.alias,"FixedOrderReference",side_effect=AssertionError("No search")), \
             patch.object(subject,"all_assignments",side_effect=AssertionError("No enumeration")), \
             patch.object(subject.teacher,"search",side_effect=AssertionError("No teacher correction")):
            result = subject.evaluate(ConstantModel(0.0),self.reg,self.cfg,self.tc,corpus)
        self.assertEqual(result["summary"]["all"]["cases"],1)
        self.assertEqual(result["summary"]["all"]["tied"],1)
        self.assertFalse(result["records"][0]["valid"])

    def test_scoring_graph_corruption_refuses(self):
        case = self.cases[0]
        root = subject.certify_case(case,self.reg,self.cfg,self.tc)
        root["features_sha256"] = "0"*64
        with patch.object(subject.graph,"scores",side_effect=AssertionError("No scoring")):
            with self.assertRaisesRegex(RuntimeError,"Certified graph changed"):
                subject.evaluate(ConstantModel(0),self.reg,self.cfg,self.tc,{"cases":[case],"roots":[root]})

    def test_no_models_are_used_to_construct_cases(self):
        with patch.object(subject.graph,"Controller",side_effect=AssertionError("No models")):
            cases = subject.make_cases(self.reg)
            root = subject.certify_case(cases[0],self.reg,self.cfg,self.tc)
        self.assertTrue(root["pairs"])

    def test_component_hash_mismatch_refuses(self):
        with patch.object(subject.teacher.base,"sha",return_value="0"*64):
            with self.assertRaisesRegex(RuntimeError,"Frozen component"):
                subject.context()

    def test_saved_corpus_and_receipt_replay_from_fixed_generator(self):
        reg,cfg,tc,corpus,receipt = subject.prepared()
        generated,audit = subject.preparation_data(reg,cfg,tc,self.old)
        self.assertEqual(generated,corpus)
        for key,value in audit.items():
            self.assertEqual(receipt[key],value)
        self.assertEqual(receipt["status"],"passed")
        self.assertEqual(receipt["opposing_pairs"],92)
        self.assertEqual(receipt["parent_shape_group_overlap"],[])

    def test_all_saved_model_outcomes_have_valid_accounting_and_certificates(self):
        reg,cfg,tc,corpus,receipt = subject.prepared()
        cases = {c["id"]:c for c in corpus["cases"]}
        roots = {r["id"]:r for r in corpus["roots"]}
        frozen = json.loads(Path(reg["components"]["controller_result"]["path"]).read_text())
        checkpoints = {(r["policy"],r["seed"]):r["replay"]["checkpoint_sha256"] for r in frozen["results"]}
        for policy in reg["policies"]:
            for seed in reg["seeds"]:
                path,_ = subject.base.artifact_paths(reg,policy,seed)
                saved = json.loads(path.read_text())
                self.assertEqual(saved["optimizer_steps"],0)
                self.assertEqual(saved["official_rows_evaluated"],0)
                self.assertFalse(saved["protected_evaluation_accessed"])
                self.assertEqual(saved["checkpoint_sha256"],checkpoints[policy,seed])
                self.assertEqual(saved["corpus_sha256"],receipt["corpus_sha256"])
                self.assertEqual(saved["registration_sha256"],subject.teacher.base.sha(subject.CONFIG))
                rows = saved["result"]["records"]
                self.assertEqual(len(rows),92)
                self.assertEqual({r["id"] for r in rows},set(cases))
                for row in rows:
                    case = cases[row["id"]]
                    self.assertEqual(row["valid"],row["prediction"] is not None)
                    self.assertEqual(row["exact"],row["prediction"]==case["target"])
                    if row["valid"]:
                        self.assertTrue(subject.teacher.verify_certificate(
                            case["input"],case["program"],row["prediction"],row["certificate"],tc))
                    for pair in row["pair_scores"]:
                        self.assertEqual(pair["margin"],pair["positive_logit"]-pair["negative_logit"])
                        expected = ("correct" if pair["margin"]>0.0001 else
                                    "wrong" if pair["margin"] < -0.0001 else "tied")
                        self.assertEqual(pair["ranking"],expected)
                        self.assertEqual(pair["both_endpoint_labels_correct"],
                                         pair["positive_logit"]>=0 and pair["negative_logit"]<0)
                    labels = dict(roots[row["id"]]["labels"])
                    for direction in ("forward","reverse"):
                        choice = row[direction]
                        self.assertEqual(choice["feasible"],not choice["refused"] and bool(labels[choice["candidate"]]))
                self.assertEqual(saved["result"]["summary"],subject.summary(rows))


if __name__=="__main__":
    unittest.main()
