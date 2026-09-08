import copy
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from research_gym.scripts import notch_scalar_alias_probe_v0_1 as subject


def abstract_unit_fork():
    # A hand-checkable residual CSP for unit tests, not an extracted grid task.
    def candidate(cells):
        return {"bits":sum(1<<c for c in cells),"covered":sum(1<<c for c in cells if c in (0,3)),
                "cells":[[0,c] for c in cells],"translation":[0,0]}
    pieces = [SimpleNamespace(area=2,cells=((3,0),(3,1))),
              SimpleNamespace(area=2,cells=((4,0),(4,1)))]
    return {"height":5,"width":6,"grid":[[0]*6 for _ in range(5)],"holes":(1<<0)|(1<<3),
            "pieces":pieces,"candidates":[[candidate((0,1)),candidate((2,3))],
                                         [candidate((2,3)),candidate((3,4))]]}


class ScalarAliasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.reg = json.loads(subject.CONFIG.read_text())
        cls.cfg = json.loads(Path(cls.reg["components"]["controller_config"]["path"]).read_text())

    def setUp(self):
        self.prob = abstract_unit_fork()
        self.state = {"remaining":[0,1],"occupied":0,"chosen":0,"labels":[[0,1],[1,0]]}
        self.corpus = {"cases":[{"id":"unit","split":"train"}],"states":{"unit":[self.state]}}
        self.probs = {"unit":self.prob}

    def test_fixed_order_matches_exhaustive_assignments_for_all_small_states(self):
        reference = subject.FixedOrderReference(self.prob,10000)
        for remaining in ((),(0,),(1,),(0,1)):
            for occupied in range(32):
                expected = False
                domains = [range(len(self.prob["candidates"][i])) for i in remaining]
                for assignment in itertools.product(*domains):
                    used,legal = occupied,True
                    for piece,candidate in zip(remaining,assignment):
                        bits = self.prob["candidates"][piece][candidate]["bits"]
                        if bits&used:
                            legal = False
                            break
                        used |= bits
                    if legal and used&self.prob["holes"]==self.prob["holes"]:
                        expected = True
                self.assertEqual(reference.feasible(remaining,occupied),expected)

    def test_reference_is_independent_of_original_helpers(self):
        with patch.object(subject.base,"Oracle",side_effect=AssertionError("No original oracle")), \
             patch.object(subject.base,"legal_state",side_effect=AssertionError("No original MRV")):
            ref = subject.FixedOrderReference(self.prob,1000)
            self.assertTrue(ref.feasible((0,1),0))
            self.assertFalse(ref.feasible((1,),self.prob["candidates"][0][1]["bits"]))

    def test_budget_exhaustion_is_not_a_negative_answer(self):
        ref = subject.FixedOrderReference(self.prob,0)
        with self.assertRaises(subject.teacher.base.Unsupported):
            ref.feasible((0,1),0)
        self.assertEqual(ref.cache,{})

    def test_positive_witness_and_independent_verification(self):
        ref = subject.FixedOrderReference(self.prob,1000)
        witness = ref.witness((0,1),0,[0,0])
        self.assertTrue(subject.verify_witness(self.prob,(0,1),0,[0,0],witness))
        self.assertIsNone(ref.witness((0,1),0,[0,1]))
        with self.assertRaises(ValueError):
            subject.verify_witness(self.prob,(0,1),0,[0,0],[[0,0]])
        with self.assertRaises(ValueError):
            subject.verify_witness(self.prob,(0,1),0,[0,1],[[0,1],[1,0]])
        with self.assertRaises(ValueError):
            subject.verify_witness(self.prob,(0,1),0,[0,0],[[0,0],[1,-1]])

    def test_swap_preserves_all_features_but_changes_edges(self):
        g,y = subject.graph.labelled_graph(self.prob,self.state,self.cfg)
        self.assertTrue(torch.equal(g.features[0],g.features[1]))
        proof = subject.swapped_input_proof(g,0,1)
        self.assertTrue(all(proof.values()))
        with self.assertRaises(RuntimeError):
            subject.swapped_input_proof(g,0,len(g.features)-1)

    def test_extraction_selects_certified_pair_without_models(self):
        with patch.object(subject.graph,"Controller",side_effect=AssertionError("No model in extraction")):
            extracted,receipt = subject.extract(self.reg,self.cfg,self.corpus,self.probs)
        self.assertEqual(receipt["pair_count"],1)
        self.assertEqual(receipt["selected_state_count"],1)
        self.assertFalse(receipt["failures"])
        self.assertEqual(receipt["status"],"failed")  # One unit case is not the registered72.
        pair = extracted["pairs"][0]
        self.assertEqual((pair["positive_candidate_index"],pair["negative_candidate_index"]),(0,1))
        self.assertEqual(pair["class_members"],[[0,1],[1,0]])
        self.assertEqual(receipt["statistics"]["train"]["optimistic_scalar_class_accuracy_ceiling"],0.5)
        self.assertEqual(receipt["statistics"]["train"]["false_positive_floor_if_zero_false_negatives"],1)

    def test_corrupt_frozen_label_fails_preparation(self):
        corpus = copy.deepcopy(self.corpus)
        corpus["states"]["unit"][0]["labels"][0][1] = 0
        extracted,receipt = subject.extract(self.reg,self.cfg,corpus,self.probs)
        self.assertEqual(receipt["status"],"failed")
        self.assertIn("disagrees",receipt["failures"][0]["reason"])

    def test_pair_cap_fails_instead_of_passing_truncation(self):
        reg = copy.deepcopy(self.reg)
        reg["references"]["maximum_pairs"] = 0
        extracted,receipt = subject.extract(reg,self.cfg,self.corpus,self.probs)
        self.assertEqual(receipt["status"],"failed")
        self.assertIn("cap exceeded",receipt["failures"][0]["reason"])

    def test_references_have_distinct_budgets_and_propagate_failures(self):
        for key in ("original_oracle_budget_per_case","independent_fixed_order_budget_per_case"):
            reg = copy.deepcopy(self.reg)
            reg["references"][key] = 0
            _,receipt = subject.extract(reg,self.cfg,self.corpus,self.probs)
            self.assertEqual(receipt["status"],"failed")
            self.assertTrue(receipt["failures"])

    def test_scoring_has_no_oracle_and_literal_tie_order_can_matter(self):
        extracted,_ = subject.extract(self.reg,self.cfg,self.corpus,self.probs)
        count = len(subject.graph.encode(self.prob,(0,1),0,self.cfg).features)
        model = subject.graph.Controller(self.cfg,"relation_masked_graph")
        with patch.object(subject.base,"Oracle",side_effect=AssertionError("No Oracle in scoring")), \
             patch.object(subject,"FixedOrderReference",side_effect=AssertionError("No search in scoring")), \
             patch.object(subject.graph,"labelled_graph",side_effect=AssertionError("No labels in model input")), \
             patch.object(subject.graph,"scores",return_value=torch.zeros(count)):
            result = subject.evaluate(model,self.cfg,self.probs,extracted,0.0001)
        pair = result["pairs"][0]
        self.assertEqual(pair["ranking"],"tied")
        self.assertFalse(pair["both_endpoint_labels_correct"])
        state = result["states"][0]
        self.assertTrue(state["forward"]["feasible"])
        self.assertFalse(state["reverse"]["feasible"])
        self.assertEqual(result["summary"]["train"]["tie_order_changed_feasibility"],1)

    def test_frozen_masked_architecture_cannot_distinguish_the_pair(self):
        extracted,_ = subject.extract(self.reg,self.cfg,self.corpus,self.probs)
        for seed in self.reg["seeds"]:
            torch.manual_seed(seed)
            model = subject.graph.Controller(self.cfg,"relation_masked_graph")
            result = subject.evaluate(model,self.cfg,self.probs,extracted,0.0001)
            self.assertLessEqual(result["maximum_pair_score_difference"],0.0001)
            self.assertEqual(result["pairs"][0]["ranking"],"tied")

    def test_component_mismatch_refuses(self):
        with patch.object(subject.teacher.base,"sha",return_value="0"*64):
            with self.assertRaisesRegex(RuntimeError,"Frozen component"):
                subject.context()

    def test_prepared_graph_mutation_refuses_before_scoring(self):
        extracted,_ = subject.extract(self.reg,self.cfg,self.corpus,self.probs)
        extracted["states"][0]["features_sha256"] = "0"*64
        with patch.object(subject.graph,"scores",side_effect=AssertionError("No scoring after mismatch")):
            with self.assertRaisesRegex(RuntimeError,"Prepared state graph"):
                subject.evaluate(subject.graph.Controller(self.cfg,"tied_graph"),self.cfg,
                                 self.probs,extracted,0.0001)

    def test_preserved_empty_extraction_replays_and_blocks_model_evaluation(self):
        reg,cfg,tc,corpus,probs = subject.context()
        root = Path(reg["outputs"]["directory"])
        receipt = json.loads((root/"preparation.json").read_text())
        saved = json.loads((root/"corpus.json").read_text())
        actual,audit = subject.extract(reg,cfg,corpus,probs)
        self.assertEqual(actual,saved)
        for key,value in json.loads(json.dumps(audit)).items():
            self.assertEqual(receipt[key],value)
        self.assertEqual(receipt["registration_sha256"],subject.teacher.base.sha(subject.CONFIG))
        self.assertEqual(receipt["source_sha256"],subject.teacher.base.sha(Path(subject.__file__)))
        self.assertEqual(receipt["corpus_sha256"],subject.teacher.base.sha(root/"corpus.json"))
        self.assertEqual(receipt["status"],"failed")
        self.assertEqual(receipt["pair_count"],0)
        self.assertFalse(receipt["failures"])
        self.assertEqual(sum(r["actions"] for r in receipt["statistics"].values()),3329)
        with patch.object(subject.graph,"Controller",side_effect=AssertionError("Failed gate must block model")):
            with self.assertRaisesRegex(RuntimeError,"Preparation/source/corpus gate"):
                subject.run("tied_graph",457)


if __name__=="__main__":
    unittest.main()
