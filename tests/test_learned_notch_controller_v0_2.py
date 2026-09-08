import copy
import math
import unittest
from unittest.mock import patch
import torch
from research_gym.scripts import learned_notch_controller_v0_2 as subject
from tests.test_arc_notch_packing_v0_1 import fixture


class FullPathTests(unittest.TestCase):
    def setUp(self):
        self.config,self.tc = subject.base.load_config()
        self.program = {"host_color":2,"piece_color":5,"placed_color":1}
        self.prob = subject.base.problem(fixture()["input"],self.program,self.tc)
        self.certificate = subject.base.Oracle(self.prob,100000).assignment()
        self.original = subject.base.sample_states(self.prob,self.config["generator"],123,
                                                   subject.base.Oracle(self.prob,100000))

    def test_complete_path_and_exact_slot_budget(self):
        changed,audit = subject.replace_states(self.prob,self.certificate,self.original,100000,256)
        self.assertEqual(len(changed),len(self.original))
        steps = subject.coverage.path_coverage(self.prob,self.certificate,changed)
        self.assertTrue(all(s["state_present_in_sampled_corpus"] for s in steps))
        replaced = {r["slot"] for r in audit["replaced_slots"]}
        for i,state in enumerate(self.original):
            if i not in replaced:
                self.assertEqual(changed[i],state)
        self.assertEqual(audit["covered_after"],len(self.prob["pieces"]))

    def test_existing_path_slots_never_move_and_replacement_is_deterministic(self):
        original = copy.deepcopy(self.original)
        old_path = subject.coverage.path_coverage(self.prob,self.certificate,self.original)
        path_keys = {subject.state_key(s) for s in old_path}
        changed,audit = subject.replace_states(self.prob,self.certificate,self.original,100000,256)
        for i,state in enumerate(original):
            if subject.state_key(state) in path_keys:
                self.assertEqual(changed[i],state)
        self.assertEqual(self.original,original)
        self.assertEqual((changed,audit),subject.replace_states(self.prob,self.certificate,self.original,100000,256))

    def test_labels_recomputed_against_frozen_oracle(self):
        changed,_ = subject.replace_states(self.prob,self.certificate,self.original,100000,256)
        oracle = subject.base.Oracle(self.prob,100000)
        for state in changed:
            remaining = tuple(state["remaining"])
            legal,chosen = subject.base.legal_state(self.prob,remaining,state["occupied"])
            rest = tuple(i for i in remaining if i!=chosen)
            expected = [[j,int(oracle.feasible(rest,state["occupied"]|p["bits"]))] for j,p in legal[chosen]]
            self.assertEqual(state["labels"],expected)

    def test_missing_path_insufficient_slots_refuses(self):
        root = next(s for s in self.original if s["occupied"]==0)
        with self.assertRaisesRegex(RuntimeError,"Insufficient"):
            subject.replace_states(self.prob,self.certificate,[root],100000,256)

    def test_no_new_state_when_path_already_complete(self):
        changed,_ = subject.replace_states(self.prob,self.certificate,self.original,100000,256)
        again,audit = subject.replace_states(self.prob,self.certificate,changed,0,256)
        self.assertEqual(again,changed)
        self.assertEqual(audit["replaced_slots"],[])

    def test_budget_failure_is_not_silently_skipped(self):
        # The two-piece fixture has no spare reachable state. Use the frozen
        # synthetic corpus to select an already-audited missing-path case.
        _,_,_,corpus,probs,receipt = subject.inherited()
        certificates = {r["id"]:r["certificate"] for r in receipt["baselines"]}
        for case in corpus["cases"]:
            if case["split"] != "train":
                continue
            prob,certificate,states = probs[case["id"]],certificates[case["id"]],corpus["states"][case["id"]]
            path = subject.coverage.path_coverage(prob,certificate,states)
            if any(not s["state_present_in_sampled_corpus"] for s in path):
                break
        else:
            self.fail("Frozen corpus no longer contains the audited coverage gap")
        with self.assertRaises(subject.teacher.base.Unsupported):
            subject.replace_states(prob,certificate,states,0,256)
        with self.assertRaises(subject.teacher.base.Unsupported):
            subject.replace_states(prob,certificate,states,100000,0)

    def test_model_runtime_and_evaluator_are_frozen_aliases(self):
        self.assertIs(subject.Controller,subject.base.Controller)
        self.assertIs(subject.batch,subject.base.batch)
        self.assertIs(subject.evaluate_model,subject.base.evaluate_model)
        self.assertIs(subject.teacher,subject.base.teacher)

    def test_inherited_settings_and_fixed_class_weight(self):
        reg,config,tc,corpus,probs,receipt = subject.inherited()
        self.assertEqual(config["architecture"],self.config["architecture"])
        self.assertEqual(config["generator"],self.config["generator"])
        self.assertEqual(config["policies"],self.config["policies"])
        self.assertEqual(config["seeds"],self.config["seeds"])
        old_training = dict(config["training"])
        fixed = old_training.pop("fixed_positive_weight")
        self.assertEqual(old_training,self.config["training"])
        self.assertEqual(float(torch.tensor(fixed)),float(torch.tensor(1200/43)))
        self.assertEqual(math.ceil(190/config["training"]["batch_size"])*config["training"]["epochs"],720)

    def test_parent_hash_mismatch_refuses(self):
        with patch.object(subject.teacher.base,"sha",return_value="0"*64):
            with self.assertRaisesRegex(RuntimeError,"Frozen parent"):
                subject.registration()

    def test_prepared_corpus_replays_from_frozen_parent(self):
        reg,config,tc,parent,probs,parent_receipt = subject.inherited()
        _,_,actual,_,receipt = subject.prepared()
        certificates = {r["id"]:r["certificate"] for r in parent_receipt["baselines"]}
        audits = []
        total = 0
        for case in parent["cases"]:
            key = case["id"]
            if case["split"] == "train":
                states,audit = subject.replace_states(
                    probs[key],certificates[key],parent["states"][key],
                    config["generator"]["teacher_node_budget_per_case"],
                    config["generator"]["candidate_limit"])
                audits.append(dict(audit,id=key))
                total += len(states)
            else:
                states = parent["states"][key]
            self.assertEqual(actual["states"][key],states)
        self.assertEqual(actual["cases"],parent["cases"])
        self.assertEqual(receipt["case_audits"],audits)
        self.assertEqual(total,190)
        self.assertEqual(sum(len(a["replaced_slots"]) for a in audits),54)
        self.assertEqual(sum(a["covered_after"] for a in audits),96)


if __name__=="__main__":
    unittest.main()
