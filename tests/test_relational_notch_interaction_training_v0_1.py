"""Registered data-only intervention and frozen-control safety tests."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from research_gym.scripts import relational_notch_interaction_data_v0_1 as data
from research_gym.scripts import relational_notch_interaction_training_v0_1 as subject
from tests.test_relational_notch_graph_v0_1 import ConstantModel


class InteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.values = data.context()
        cls.reg,cls.cfg,_,cls.tc,cls.old,cls.old_probs,cls.factors,_,cls.forks = cls.values
        with patch.object(data.graph,"Controller",side_effect=AssertionError("No model-based selection")):
            cls.corpus,cls.manifest,cls.receipt = data.build(cls.values)
        cls.cache = subject.caches(cls.cfg,cls.old,cls.old_probs,cls.corpus,cls.tc)

    def test_registered_counts_and_successful_path_coverage(self):
        r = self.receipt
        self.assertEqual(r["status"],"passed")
        self.assertEqual(r["failures"],[])
        for key,expected in (("candidate_pool",50),("new_cases",31),("training_rows",190),
                             ("retained_legacy_rows",97),("new_rows",93),("legacy_path_states",96),
                             ("new_path_states",62),("root_rotation_isomorphisms",93)):
            self.assertEqual(r[key],expected)
        self.assertTrue(r["retained_rows_unchanged"])

    def test_input_only_selection_and_pose_reproduce(self):
        forbidden = {g for r in self.forks["roots"] for g in r["shape_groups"]}
        pool = data.candidate_pool(self.reg,forbidden)
        self.assertEqual(len(pool),50)
        self.assertEqual(self.corpus["cases"],pool[:31])
        self.assertEqual([c["geometry_sha256"] for c in pool],sorted(c["geometry_sha256"] for c in pool))
        for c in pool:
            self.assertEqual(c["turns"],int(c["geometry_sha256"],16)%4)
            self.assertLess(max(c["tail_a"],c["tail_b"]),c["spacing"])
            self.assertLessEqual(c["spacing"],c["tail_a"]+c["tail_b"])

    def test_no_fitting_overlap_with_diagnostics(self):
        forbidden = {g for r in self.forks["roots"] for g in r["shape_groups"]}
        inputs = {data.base.digest(c["input"]) for c in self.forks["cases"]+self.factors+
                  [c for c in self.old["cases"] if c["split"]!="train"]}
        for c in self.corpus["cases"]:
            self.assertFalse(set(c["shape_groups"])&forbidden)
            self.assertNotIn(data.base.digest(c["input"]),inputs)

    def test_exact_legacy_slots_and_labels_preserved(self):
        old = data.parent.rows_for(self.old,"train")
        rows = self.corpus["rows"]
        self.assertEqual([r["slot"] for r in rows],list(range(190)))
        retained = self.corpus["retained_slots"]
        for i in retained:
            self.assertEqual(rows[i]["origin"],"legacy")
            self.assertEqual((rows[i]["case_id"],rows[i]["state"]),old[i])
        self.assertEqual(set(retained)|set(self.corpus["replaced_slots"]),set(range(190)))
        self.assertFalse(set(retained)&set(self.corpus["replaced_slots"]))

    def test_replacement_order_is_fixed(self):
        expected = [(c["id"],s) for c in self.corpus["cases"] for s in self.corpus["states"][c["id"]]]
        actual = [(r["case_id"],r["state"]) for r in self.corpus["rows"] if r["origin"]=="interaction"]
        self.assertEqual(actual,expected)

    def test_new_bad_states_legal_but_all_actions_infeasible(self):
        for c in self.corpus["cases"]:
            prob = self.cache[3][c["id"]]
            root,good,bad = self.corpus["states"][c["id"]]
            self.assertTrue(any(y for j,y in root["labels"]))
            self.assertTrue(any(y for j,y in good["labels"]))
            self.assertTrue(bad["labels"])
            self.assertFalse(any(y for j,y in bad["labels"]))
            self.assertIsNotNone(data.graph.encode(prob,bad["remaining"],bad["occupied"],self.cfg))

    def test_certificates_are_exact_and_references_agree(self):
        roots = {r["id"]:r for r in self.corpus["roots"]}
        for c in self.corpus["cases"]:
            root = roots[c["id"]]
            self.assertTrue(data.teacher.verify_certificate(c["input"],c["program"],c["target"],
                                                           root["target_certificate"],self.tc))
            prob,states,audit = data.new_case_states(c,root,self.reg["generator"]["reference"],self.cfg,self.tc)
            self.assertEqual(states,self.corpus["states"][c["id"]])
            self.assertEqual(audit["successful_path_states"],2)

    def test_failed_reference_records_failure_without_reselecting(self):
        altered = copy.deepcopy(self.values)
        altered[0]["generator"]["reference"]["oracle_budget_per_case"] = 0
        payload,manifest,receipt = data.build(altered)
        self.assertEqual(payload["cases"],self.corpus["cases"])
        self.assertEqual(receipt["status"],"failed")
        self.assertEqual(len(receipt["failures"]),31)
        self.assertEqual(receipt["new_rows"],0)

    def test_actual_fit_and_legacy_diagnostic_caches_are_separate(self):
        mixed,legacy,new,probs,new_cache = self.cache
        self.assertEqual(len(mixed),190)
        self.assertEqual([len(legacy[s]) for s in data.parent.SPLITS],[190,142,96])
        self.assertEqual([len(new_cache[s]) for s in data.parent.SPLITS],[93,0,0])
        self.assertEqual(len(self.manifest),190)
        labels = [int(v) for g,y in mixed for v in y[y>=0].tolist()]
        self.assertEqual({i:labels.count(i) for i in (0,1)},self.receipt["train_labels"])

    def test_model_architecture_and_numeric_training_settings_unchanged(self):
        for p in self.reg["policies"]:
            torch.manual_seed(457)
            model = data.graph.Controller(self.cfg,p)
            self.assertEqual(sum(v.numel() for v in model.parameters()),31295)
        self.assertEqual(self.cfg["training"]["epochs"],60)
        self.assertEqual(self.cfg["training"]["batch_size"],16)
        self.assertEqual(self.cfg["training"]["optimizer_updates"],720)
        self.assertEqual(self.cfg["training"]["positive_weight"],1200/43)

    def test_mixed_batch_loss_and_gradients_finite(self):
        torch.manual_seed(457)
        model = data.graph.Controller(self.cfg,"tied_graph")
        rows = [self.cache[0][i] for i in self.corpus["replaced_slots"][:6]]
        x,edges,pad,y = data.graph.batch(rows)
        logits = model(x,edges,pad)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[y>=0],y[y>=0],pos_weight=torch.tensor(self.cfg["training"]["positive_weight"]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_confusion_zero_logits_accepts_without_search(self):
        with patch.object(data.base,"Oracle",side_effect=AssertionError("No search")), \
             patch.object(data.forks.alias,"FixedOrderReference",side_effect=AssertionError("No search")):
            result = subject.confusion(ConstantModel(0),self.cache[0],self.cfg)
        self.assertEqual(result["tp"],self.receipt["train_labels"][1])
        self.assertEqual(result["fp"],self.receipt["train_labels"][0])
        self.assertEqual(result["tn"]+result["fn"],0)

    def test_paired_cases_validate_identities(self):
        old = [{"id":"a","valid":False,"exact":False},{"id":"b","valid":True,"exact":True}]
        new = [{"id":"b","valid":False,"exact":False},{"id":"a","valid":True,"exact":False}]
        self.assertEqual(subject.paired_cases(old,new,"valid","exact"),
                         {"cases":2,"valid_gained":1,"valid_lost":1,"exact_gained":0,"exact_lost":1})
        with self.assertRaisesRegex(RuntimeError,"identities"):
            subject.paired_cases(old,[new[0],new[0]],"valid","exact")

    def test_all_frozen_control_files_validate_without_model_inference(self):
        with patch.object(data.graph,"Controller",side_effect=AssertionError("No retraining or inference")):
            for policy in self.reg["policies"]:
                for seed in self.reg["seeds"]:
                    old,collision = subject.frozen_control(self.reg,policy,seed)
                    self.assertEqual(len(old["synthetic"]["cases"]),72)
                    self.assertEqual(len(old["probes"]["records"]),600)
                    self.assertEqual(len(collision["records"]),92)

    def test_aggregate_accounts_for_all_nine_cells_and_paired_denominators(self):
        old,collision = subject.frozen_control(self.reg,"tied_graph",457)
        result = {"legacy":old,"collision_diagnostic":collision,
                  "mixed_fit_confusion":{},"new_fitting":old["synthetic"]}
        original_read = Path.read_text
        def read(path,*args,**kwargs):
            if str(path.parent)==str(Path(self.reg["outputs"]["directory"])):
                return json.dumps({"result":result})
            return original_read(path,*args,**kwargs)
        receipt = {**self.receipt,"corpus_sha256":"mock-corpus","manifest_sha256":"mock-manifest"}
        with patch.object(data,"prepared",return_value=(*self.values,self.corpus,receipt)), \
             patch.object(subject,"verify",return_value={"status":"checkpoint_replay_exact"}), \
             patch.object(subject,"frozen_control",return_value=(old,collision)), \
             patch.object(Path,"read_text",read):
            aggregate = subject.aggregate()
        self.assertEqual(aggregate["run_count"],9)
        self.assertFalse(aggregate["integrated"])
        self.assertFalse(aggregate["environment_mastery_established"])
        for row in aggregate["results"]:
            self.assertEqual(row["paired_factor_cases"]["cases"],600)
            self.assertEqual(row["paired_collision_cases"]["cases"],92)
            self.assertEqual(row["paired_factor_cases"]["valid_gained"],0)
            self.assertEqual(row["paired_factor_cases"]["valid_lost"],0)

    def test_component_corruption_refuses(self):
        with patch.object(data.teacher.base,"sha",return_value="0"*64):
            with self.assertRaisesRegex(RuntimeError,"Frozen component"):
                data.context()


if __name__=="__main__":
    unittest.main()
