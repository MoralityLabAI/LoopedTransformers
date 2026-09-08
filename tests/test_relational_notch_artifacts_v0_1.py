"""Independent accounting/certificate audit of the frozen nine-cell artifacts."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from research_gym.scripts import relational_notch_controller_v0_1 as subject


class RelationalArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.reg,cls.raw,cls.tc,cls.corpus,cls.probs,cls.probes,cls.receipt) = subject.prepared()
        cls.cases = {c["id"]:c for c in cls.corpus["cases"]}
        cls.probe_index = {c["id"]:c for c in cls.probes}
        cls.cells = []
        for policy in cls.reg["policies"]:
            for seed in cls.reg["seeds"]:
                metrics,checkpoint = subject.base.artifact_paths(cls.reg,policy,seed)
                cls.cells.append((json.loads(metrics.read_text()),checkpoint))

    def test_complete_registered_matrix_and_checkpoint_provenance(self):
        self.assertEqual(len(self.cells),9)
        identities = set()
        for cell,checkpoint in self.cells:
            identities.add((cell["policy"],cell["seed"]))
            self.assertEqual(cell["optimizer_updates"],720)
            self.assertEqual(cell["training_states"],190)
            self.assertEqual(cell["parameters"],31295)
            self.assertEqual(cell["source_hashes"],subject.source_hashes())
            self.assertEqual(cell["checkpoint_sha256"],subject.teacher.base.sha(checkpoint))
            self.assertEqual(cell["manifest_sha256"],self.receipt["manifest_sha256"])
            self.assertEqual(cell["parent_corpus_sha256"],self.receipt["parent_corpus_sha256"])
            self.assertEqual(cell["registration_sha256"],subject.teacher.base.sha(subject.CONFIG))
            self.assertEqual(cell["official_rows_evaluated"],0)
            self.assertFalse(cell["protected_evaluation_accessed"])
            model = subject.graph.Controller(self.reg,cell["policy"])
            model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        self.assertEqual(identities,{(p,s) for p in self.reg["policies"] for s in self.reg["seeds"]})

    def audit_prediction(self, case, record):
        self.assertEqual(record["valid_placement"],record["prediction"] is not None)
        self.assertEqual(record["exact_target"],record["prediction"]==case["target"])
        if record["prediction"] is not None:
            self.assertTrue(subject.teacher.verify_certificate(
                case["input"],case["program"],record["prediction"],record["certificate"],self.tc))

    def test_all_synthetic_predictions_and_summaries_independently(self):
        with patch.object(subject.base,"Oracle",side_effect=AssertionError("No oracle in certificate audit")), \
             patch.object(subject.teacher,"search",side_effect=AssertionError("No search in certificate audit")):
            for cell,_ in self.cells:
                result = cell["result"]["synthetic"]
                self.assertEqual(len(result["cases"]),72)
                self.assertEqual({r["id"] for r in result["cases"]},set(self.cases))
                for record in result["cases"]:
                    self.audit_prediction(self.cases[record["id"]],record)
                self.assertEqual(result["summary"],subject.summarize_cases(result["cases"]))
                for split in subject.SPLITS:
                    actual = [label for _,state in subject.rows_for(self.corpus,split) for _,label in state["labels"]]
                    confusion = result["local_confusion"][split]
                    self.assertEqual(confusion["tp"]+confusion["fn"],sum(actual))
                    self.assertEqual(confusion["tn"]+confusion["fp"],len(actual)-sum(actual))

    def test_all_5400_probe_predictions_pairing_and_identity_controls(self):
        for cell,_ in self.cells:
            result = cell["result"]["probes"]
            controls = {r["id"]:r for r in cell["result"]["synthetic"]["cases"]}
            self.assertEqual(result["cases"],600)
            self.assertEqual(len(result["records"]),600)
            self.assertEqual({r["id"] for r in result["records"]},set(self.probe_index))
            identities = 0
            for record in result["records"]:
                case = self.probe_index[record["id"]]
                self.audit_prediction(case,record)
                if case["identity_control"]:
                    identities += 1
                    for key in ("prediction","reason","decisions","certificate"):
                        self.assertEqual(record.get(key),controls[case["origin"]].get(key))
            self.assertEqual(identities,144)
            self.assertEqual(result["identity_replays"],identities)
            self.assertEqual(result["summary"],subject.factors.summary(result["records"]))
            self.assertEqual(result["paired"],subject.factors.paired(result["records"]))

    def test_numerical_gate_accounting_preserves_failures(self):
        for cell,_ in self.cells:
            result = cell["result"]["equivariance"]
            self.assertEqual(result["rotation_checks"],216)
            self.assertEqual(result["permutation_checks"],72)
            self.assertEqual(len(result["records"]),72)
            maximum = max(max(*r["rotation_max_errors"],r["permutation_max_error"]) for r in result["records"])
            self.assertEqual(result["maximum_error"],maximum)
            self.assertEqual(result["passed"],maximum<=self.reg["gates"]["trained_score_equivariance_max_error"])

    def test_arc_denominator_and_acceptance_accounting(self):
        for cell,_ in self.cells:
            result = cell["result"]["arc_transfer"]
            self.assertEqual(result["selected_tasks"],90)
            self.assertEqual(len(result["results"]),90)
            self.assertEqual(result["official_rows_evaluated"],0)
            self.assertFalse(result["protected_evaluation_accessed"])
            accepted = [r for r in result["results"]
                        if r["full_fit_exact"] and r["all_omitted_demonstrations_exact"]]
            self.assertEqual(result["all_omitted_demonstrations_exact_tasks"],len(accepted))
            self.assertEqual(result["accepted_source_indices"],[r["source_indices"] for r in accepted])
            for record in result["results"]:
                self.assertEqual(record["full_fit_exact"],
                                 record["rule"] is not None and all(r["exact"] for r in record["demonstrations"]))
                self.assertEqual(record["all_omitted_demonstrations_exact"],
                                 len(record["omitted_demo_folds"])>=2 and
                                 all(r["exact"] for r in record["omitted_demo_folds"]))


if __name__=="__main__":
    unittest.main()

