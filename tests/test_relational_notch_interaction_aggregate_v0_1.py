"""Recompute matched interaction claims from raw saved outcomes, without inference."""
import json
from pathlib import Path
import unittest
from research_gym.scripts import relational_notch_interaction_training_v0_1 as subject

data,base,parent,teacher = subject.data,subject.base,subject.parent,subject.teacher


class InteractionAggregateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        values = data.prepared()
        cls.reg,cls.cfg = values[:2]
        cls.receipt = values[-1]
        cls.result_path = Path(cls.reg["outputs"]["directory"])/"matched_result.json"
        if not cls.result_path.exists():
            raise AssertionError("Matched aggregate is not available; closeout is incomplete")
        cls.aggregate = json.loads(cls.result_path.read_text())
        cls.expected = [(p,s) for p in cls.cfg["policies"] for s in cls.cfg["seeds"]]

    def records(self):
        for row in self.aggregate["results"]:
            metrics,checkpoint = base.artifact_paths(self.cfg,row["policy"],row["seed"])
            yield row,json.loads(metrics.read_text()),metrics,checkpoint

    def test_complete_matrix_provenance_and_exact_result_field_mapping(self):
        a = self.aggregate
        self.assertEqual([(r["policy"],r["seed"]) for r in a["results"]],self.expected)
        self.assertEqual(a["run_count"],9)
        self.assertEqual(a["status"],"complete")
        self.assertEqual(a["registration_sha256"],teacher.base.sha(data.CONFIG))
        self.assertEqual(a["source_hashes"],data.source_hashes())
        self.assertEqual(a["corpus_sha256"],self.receipt["corpus_sha256"])
        self.assertEqual(a["manifest_sha256"],self.receipt["manifest_sha256"])
        self.assertEqual(a["training_rows"],190)
        self.assertEqual(a["train_labels"],self.receipt["train_labels"])
        for row,saved,metrics,checkpoint in self.records():
            r = saved["result"]
            self.assertEqual(row["replay"]["status"],"checkpoint_replay_exact")
            self.assertEqual(row["replay"]["metrics_sha256"],teacher.base.sha(metrics))
            self.assertEqual(row["replay"]["checkpoint_sha256"],teacher.base.sha(checkpoint))
            self.assertEqual(row["legacy_summary"],r["legacy"]["synthetic"]["summary"])
            self.assertEqual(row["new_fitting_summary"],r["new_fitting"]["summary"])
            self.assertEqual(row["mixed_fit_confusion"],r["mixed_fit_confusion"])
            self.assertEqual(row["legacy_confusion"],r["legacy"]["synthetic"]["local_confusion"])
            self.assertEqual(row["new_fitting_confusion"],r["new_fitting"]["local_confusion"])
            self.assertEqual(row["equivariance"],r["legacy"]["equivariance"])
            self.assertEqual(row["factor_summary"],r["legacy"]["probes"]["summary"])
            self.assertEqual(row["collision_summary"],r["collision_diagnostic"]["summary"])
            self.assertEqual(row["arc_transfer"],r["legacy"]["arc_transfer"])

    def test_primary_denominators_margins_and_promotion_gates_from_raw_rows(self):
        stats = {p:{s:[] for s in parent.SPLITS} for p in self.cfg["policies"]}
        collision = {p:[] for p in self.cfg["policies"]}
        tied_test,tied_extra,tied_arc,tied_collision,eq = [],[],[],[],[]
        for row,saved,*_ in self.records():
            p = row["policy"]
            r = saved["result"]
            cases = r["legacy"]["synthetic"]["cases"]
            per_split = {}
            for split,denominator in (("train",32),("test",24),("extrapolation",16)):
                selected = [v for v in cases if v["split"]==split]
                self.assertEqual(len(selected),denominator)
                per_split[split] = sum(v["prediction"] is not None for v in selected)/denominator
                stats[p][split].append(per_split[split])
            c = r["collision_diagnostic"]["records"]
            self.assertEqual(len(c),92)
            collision[p].append(sum(v["exact"] for v in c)/92)
            errors = r["legacy"]["equivariance"]["records"]
            eq.append(max(e for v in errors for e in [v["permutation_max_error"]]+v["rotation_max_errors"])<=1e-4)
            if p=="tied_graph":
                tied_test.append(per_split["test"]>=0.95)
                tied_extra.append(per_split["extrapolation"]>=0.9)
                tied_collision.append(collision[p][-1]>=0.95)
                arc = r["legacy"]["arc_transfer"]["results"]
                self.assertEqual(len(arc),90)
                tied_arc.append(any(2454 in v["source_indices"] and v["full_fit_exact"]
                                    and v["all_omitted_demonstrations_exact"] for v in arc))
        a = self.aggregate
        combined = {}
        for p in self.cfg["policies"]:
            for split in parent.SPLITS:
                self.assertEqual(len(stats[p][split]),3)
                self.assertAlmostEqual(a["legacy_policy_mean_validity"][p][split],sum(stats[p][split])/3,places=12)
            combined[p] = (sum(stats[p]["test"])*24+sum(stats[p]["extrapolation"])*16)/120
            self.assertAlmostEqual(a["combined_legacy_test_extrapolation"][p],combined[p],places=12)
            self.assertAlmostEqual(a["collision_policy_mean_exactness"][p],sum(collision[p])/3,places=12)
        self.assertEqual(a["registered_loop_effect"],combined["tied_graph"]-combined["single_visit_graph"]>=0.05)
        self.assertEqual(a["registered_relation_effect"],combined["tied_graph"]-combined["relation_masked_graph"]>=0.05)
        expected = {"legacy_test":all(tied_test),"legacy_extrapolation":all(tied_extra),
                    "arc_2454_full_and_all_folds":all(tied_arc),"collision_exact":all(tied_collision),
                    "equivariance":all(eq),"replay":True}
        self.assertEqual(a["promotion_gates"],expected)
        self.assertEqual(a["nominate_for_separate_compatibility_audit"],all(expected.values()))
        self.assertFalse(a["integrated"])
        self.assertFalse(a["environment_mastery_established"])
        self.assertEqual(a["official_rows_evaluated"],0)
        self.assertFalse(a["protected_evaluation_accessed"])

    def test_paired_changes_against_pinned_frozen_controls(self):
        def independent(before,after,valid,exact):
            old = {r["id"]:r for r in before}
            self.assertEqual(len(old),len(before))
            self.assertEqual(set(old),{r["id"] for r in after})
            self.assertEqual(len(before),len(after))
            result = {"cases":len(after),"valid_gained":0,"valid_lost":0,"exact_gained":0,"exact_lost":0}
            for r in after:
                for field,label in ((valid,"valid"),(exact,"exact")):
                    if r[field]!=old[r["id"]][field]:
                        result[label+("_gained" if r[field] else "_lost")] += 1
            return result
        for row,saved,*_ in self.records():
            old,old_collision = subject.frozen_control(self.reg,row["policy"],row["seed"])
            r = saved["result"]
            for split in parent.SPLITS:
                before = [v for v in old["synthetic"]["cases"] if v["split"]==split]
                after = [v for v in r["legacy"]["synthetic"]["cases"] if v["split"]==split]
                self.assertEqual(row["paired_legacy_cases"][split],
                                 independent(before,after,"valid_placement","exact_target"))
            self.assertEqual(row["paired_factor_cases"],
                             independent(old["probes"]["records"],r["legacy"]["probes"]["records"],
                                         "valid_placement","exact_target"))
            self.assertEqual(row["paired_collision_cases"],
                             independent(old_collision["records"],r["collision_diagnostic"]["records"],"valid","exact"))
            self.assertEqual(row["parent_collision_summary"],old_collision["summary"])
            self.assertEqual(row["parent_arc_exact"],old["arc_transfer"]["all_omitted_demonstrations_exact_tasks"])
            for group,summary in old["probes"]["summary"].items():
                for metric in ("valid_placement_rate","exact_target_rate"):
                    self.assertAlmostEqual(row["factor_rate_deltas"][group][metric],
                        r["legacy"]["probes"]["summary"][group][metric]-summary[metric],places=12)


if __name__=="__main__":
    unittest.main()
