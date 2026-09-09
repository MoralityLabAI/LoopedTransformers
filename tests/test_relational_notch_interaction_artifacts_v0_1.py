"""Independent accounting/certificate audits of saved interaction outcomes.

The complete-matrix test deliberately fails until all nine registered cells
exist. Other tests audit all currently finished result files without pretending
that partial availability is a complete matched comparison.
"""
from collections import Counter
import json
from pathlib import Path
import unittest
from research_gym.scripts import relational_notch_interaction_training_v0_1 as subject

data,base,parent,teacher = subject.data,subject.base,subject.parent,subject.teacher


class InteractionArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        values = data.prepared()
        cls.reg,cls.cfg,_,cls.tc,cls.old,_,cls.factors,_,cls.forks,cls.fitting,cls.receipt = values
        cls.expected = [(p,s) for p in cls.cfg["policies"] for s in cls.cfg["seeds"]]
        cls.cells = []
        for policy,seed in cls.expected:
            metrics,checkpoint = base.artifact_paths(cls.cfg,policy,seed)
            if metrics.exists():
                cls.cells.append((policy,seed,metrics,checkpoint,json.loads(metrics.read_text())))
        if not cls.cells:
            raise AssertionError("No saved interaction outcomes available")

    def assert_outcomes(self, records, cases, valid_key="valid_placement", exact_key="exact_target"):
        index = {c["id"]:c for c in cases}
        self.assertEqual(len(records),len(index))
        self.assertEqual({r["id"] for r in records},set(index))
        for row in records:
            case = index[row["id"]]
            self.assertEqual(row[valid_key],row["prediction"] is not None)
            self.assertEqual(row[exact_key],row["prediction"]==case["target"])
            if row[valid_key]:
                self.assertTrue(teacher.verify_certificate(case["input"],case["program"],row["prediction"],
                                                           row["certificate"],self.tc))

    def test_complete_registered_matrix_is_required(self):
        self.assertEqual([(p,s) for p,s,*_ in self.cells],self.expected,
                         "The matched experiment is incomplete; do not close out or aggregate")

    def test_frozen_provenance_training_budget_and_protected_boundaries(self):
        for policy,seed,metrics,checkpoint,saved in self.cells:
            self.assertEqual((saved["policy"],saved["seed"]),(policy,seed))
            self.assertEqual(saved["parameters"],31295)
            self.assertEqual(saved["optimizer_updates"],720)
            self.assertEqual(saved["training_rows"],190)
            self.assertEqual(saved["train_labels"],self.receipt["train_labels"])
            self.assertAlmostEqual(saved["positive_weight"],1200/43,places=6)
            self.assertEqual(saved["registration_sha256"],teacher.base.sha(data.CONFIG))
            self.assertEqual(saved["source_hashes"],data.source_hashes())
            self.assertEqual(saved["corpus_sha256"],self.receipt["corpus_sha256"])
            self.assertEqual(saved["manifest_sha256"],self.receipt["manifest_sha256"])
            self.assertEqual(saved["checkpoint_sha256"],teacher.base.sha(checkpoint))
            self.assertEqual(saved["official_rows_evaluated"],0)
            self.assertFalse(saved["protected_evaluation_accessed"])

    def test_all_new_and_legacy_grid_outcomes_and_certificates(self):
        for *_,saved in self.cells:
            result = saved["result"]
            for value,cases in ((result["new_fitting"],self.fitting["cases"]),
                                (result["legacy"]["synthetic"],self.old["cases"])):
                self.assert_outcomes(value["cases"],cases)
                self.assertEqual(value["summary"],parent.summarize_cases(value["cases"]))

    def test_confusion_denominators_are_actual_action_labels(self):
        def counts(states):
            return Counter(label for state in states for j,label in state["labels"])
        def check(confusion,labels):
            self.assertEqual(confusion["tp"]+confusion["fn"],labels[1])
            self.assertEqual(confusion["tn"]+confusion["fp"],labels[0])
            self.assertTrue(all(confusion[k]>=0 for k in ("tp","tn","fp","fn")))
        mixed = counts(r["state"] for r in self.fitting["rows"])
        for *_,saved in self.cells:
            result = saved["result"]
            check(result["mixed_fit_confusion"],mixed)
            for corpus,value in ((self.old,result["legacy"]["synthetic"]),
                                 (self.fitting,result["new_fitting"])):
                for split in parent.SPLITS:
                    labels = counts(s for c in corpus["cases"] if c["split"]==split
                                    for s in corpus["states"][c["id"]])
                    check(value["local_confusion"][split],labels)

    def test_all_collision_certificates_alias_scores_and_summaries(self):
        for *_,saved in self.cells:
            value = saved["result"]["collision_diagnostic"]
            self.assert_outcomes(value["records"],self.forks["cases"],"valid","exact")
            self.assertEqual(value["summary"],data.forks.summary(value["records"]))
            for row in value["records"]:
                for pair in row["pair_scores"]:
                    margin = pair["positive_logit"]-pair["negative_logit"]
                    self.assertEqual(pair["margin"],margin)
                    self.assertEqual(pair["ranking"],
                                     "correct" if margin>1e-4 else "wrong" if margin < -1e-4 else "tied")
                    self.assertEqual(pair["both_endpoint_labels_correct"],
                                     pair["positive_logit"]>=0 and pair["negative_logit"]<0)

    def test_all_600_factor_certificates_and_144_identity_controls(self):
        for *_,saved in self.cells:
            legacy = saved["result"]["legacy"]
            value = legacy["probes"]
            self.assertEqual(value["cases"],600)
            self.assert_outcomes(value["records"],self.factors)
            self.assertEqual(value["summary"],parent.factors.summary(value["records"]))
            self.assertEqual(value["paired"],parent.factors.paired(value["records"]))
            originals = {r["id"]:r for r in legacy["synthetic"]["cases"]}
            rows = {r["id"]:r for r in value["records"]}
            identities = 0
            for case in self.factors:
                if case["identity_control"]:
                    identities += 1
                    old,now = originals[case["origin"]],rows[case["id"]]
                    for key in ("prediction","reason","decisions","certificate"):
                        self.assertEqual(old.get(key),now.get(key))
            self.assertEqual(identities,144)
            self.assertEqual(value["identity_replays"],identities)

    def test_numerical_equivariance_gate_is_not_relaxed(self):
        for *_,saved in self.cells:
            value = saved["result"]["legacy"]["equivariance"]
            self.assertEqual(value["rotation_checks"],216)
            self.assertEqual(value["permutation_checks"],72)
            self.assertEqual(len(value["records"]),72)
            errors = []
            for row in value["records"]:
                self.assertEqual(len(row["rotation_max_errors"]),3)
                errors.extend(row["rotation_max_errors"])
                errors.append(row["permutation_max_error"])
            self.assertEqual(value["maximum_error"],max(errors))
            self.assertEqual(value["passed"],max(errors)<=1e-4)

    def test_arc_acceptance_requires_full_fit_and_every_omitted_fold(self):
        # Accounting audit only; the frozen checkpoint replay checks actual predictions.
        for *_,saved in self.cells:
            value = saved["result"]["legacy"]["arc_transfer"]
            self.assertEqual(value["selected_tasks"],90)
            self.assertEqual(len(value["results"]),90)
            accepted = []
            for row in value["results"]:
                full = row["rule"] is not None and all(d["exact"] for d in row["demonstrations"])
                folded = len(row["omitted_demo_folds"])>=2 and all(d["exact"] for d in row["omitted_demo_folds"])
                self.assertEqual(row["full_fit_exact"],full)
                self.assertEqual(row["all_omitted_demonstrations_exact"],folded)
                if full and folded:
                    accepted.append(row["source_indices"])
            self.assertEqual(value["accepted_source_indices"],accepted)
            self.assertEqual(value["all_omitted_demonstrations_exact_tasks"],len(accepted))
            self.assertEqual(value["official_rows_evaluated"],0)
            self.assertFalse(value["protected_evaluation_accessed"])


if __name__=="__main__":
    unittest.main()
