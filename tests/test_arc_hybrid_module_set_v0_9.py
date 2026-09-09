import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from research_gym.scripts import arc_hybrid_module_set_v0_9 as subject
from research_gym.scripts import arc_cyclic_broadcast_data_v0_1 as data
from tests import test_arc_hybrid_module_set_v0_8 as fixtures


class HybridV9Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loaded, _, _ = subject.load(subject.DEFAULT_CONFIG)

    def setUp(self):
        self.module = copy.deepcopy(self.loaded)

    def test_actual_shared_runtime_and_inherited_checkpoint_identity(self):
        actual = subject.identity(self.module)
        self.assertTrue(actual["cyclic_shares_relational_runtime"])
        self.assertTrue(actual["affine_shares_relational_runtime"])
        self.assertEqual(actual["relational_table_sha256"], actual["cyclic_table_sha256"])
        self.assertEqual(actual["relational_checkpoint"]["parameters"], 9796)
        self.assertEqual(actual["relational_checkpoint"]["sha256"],
                         "f1755df01572d28b0b6787728303e1ec6a1a10e7e0ed661aa8f510fb40a8f03b")

    def test_no_new_checkpoint_load_for_cyclic_module(self):
        original = subject.cyclic.transfer.load
        with patch.object(subject.cyclic.transfer, "load", wraps=original) as observed:
            loaded, _, _ = subject.load(subject.DEFAULT_CONFIG)
        self.assertEqual(observed.call_count, 1)
        self.assertEqual(observed.call_args.args[1:], ("typed_cell", 307))
        self.assertTrue(subject.identity(loaded)["cyclic_shares_relational_runtime"])

    def test_all_nine_family_fixtures_fit_and_predict(self):
        groups = [
            ("notch_packing", [fixtures.fixture(), fixtures.fixture(4, 1)]),
            ("marker_axis", [fixtures.boundary_fixture(), fixtures.boundary_fixture(6, "transpose")]),
            ("affine", [fixtures.affine_fixture(), fixtures.affine_fixture(4)]),
            ("multiplicity", [fixtures.shape_fixture(), fixtures.shape_fixture(7, 1)]),
            ("reflection", [fixtures.reflection_fixture(), fixtures.reflection_fixture(3, 8)]),
            ("marker", [fixtures.marker_fixture(), fixtures.marker_fixture(4, 1)]),
            ("periodic", [fixtures.periodic_fixture(), fixtures.periodic_fixture(8, (2, 3))]),
            ("counting", [fixtures.count_fixture(), fixtures.count_fixture(4, 2), fixtures.count_fixture(3, 2)]),
            ("cyclic_broadcast", data.fixtures()["extent"]["pairs"])]
        for family, pairs in groups:
            bundle = self.module.fit(pairs)
            self.assertIn(family, bundle)
            for pair in pairs:
                self.assertEqual(self.module.predict(pair["input"], bundle)[0], pair["output"], family)

    def test_old_refusal_cannot_be_overridden(self):
        bundle = {"marker": {}, "cyclic_broadcast": {}}
        with patch.object(self.module.previous, "predict", return_value=(None, "old_refusal")), \
             patch.object(self.module.cyclic, "execute") as observed:
            self.assertEqual(self.module.predict([[0]], bundle), (None, "old_refusal"))
            observed.assert_not_called()

    def test_new_refusal_cannot_be_dropped_after_old_success(self):
        bundle = {"marker": {}, "cyclic_broadcast": {}}
        with patch.object(self.module.previous, "predict", return_value=([[1]], None)), \
             patch.object(self.module.cyclic, "execute", return_value=(None, "unsupported_two_cycle_extent")):
            self.assertEqual(self.module.predict([[0]], bundle),
                             (None, "cyclic_broadcast_refused:unsupported_two_cycle_extent"))

    def test_cross_family_disagreement_and_agreement(self):
        bundle = {"marker": {}, "cyclic_broadcast": {}}
        with patch.object(self.module.previous, "predict", return_value=([[1]], None)):
            with patch.object(self.module.cyclic, "execute", return_value=([[2]], None)):
                self.assertEqual(self.module.predict([[0]], bundle),
                                 (None, "cross_module_prediction_disagreement"))
            with patch.object(self.module.cyclic, "execute", return_value=([[1]], None)):
                self.assertEqual(self.module.predict([[0]], bundle), ([[1]], None))

    def test_empty_unknown_and_incomplete_cyclic_fits_refuse(self):
        self.assertEqual(self.module.predict([[0]], {}), (None, "no_fitted_module"))
        self.assertEqual(self.module.predict([[0]], {"unknown": {}}), (None, "unknown_module_family"))
        self.assertEqual(self.module.fit([]), {})
        with patch.object(self.module.cyclic, "fit", return_value=(None, "incomplete", 16)):
            self.assertNotIn("cyclic_broadcast", self.module.fit(data.fixtures()["extent"]["pairs"]))

    def test_fit_does_not_mutate_inherited_bundle(self):
        old = {"marker": {"fixture": [1, 2]}}
        with patch.object(self.module.previous, "fit", return_value=old):
            bundle = self.module.fit(data.fixtures()["extent"]["pairs"])
        self.assertEqual(old, {"marker": {"fixture": [1, 2]}})
        self.assertIn("cyclic_broadcast", bundle)

    def test_both_ambiguities_survive_joint_fitting(self):
        for name in ("extent", "orientation"):
            fixture = data.fixtures()[name]
            bundle = self.module.fit(fixture["pairs"])
            self.assertIn("cyclic_broadcast", bundle)
            self.assertIsNone(self.module.predict(fixture["query"], bundle)[0])
            rule = bundle["cyclic_broadcast"]
            if name == "extent":
                self.assertEqual({p["extent_mode"] for p in rule["programs"]},
                                 {"fill_available", "two_cycles_only"})
            else:
                self.assertEqual({p["orientation"] for p in rule["programs"]}, {0, 4})

    def test_shared_runtime_wrong_wrap_changes_real_state_and_refuses(self):
        fixture = data.fixtures()["intervention"]
        normal, _ = self.module.cyclic.draw(fixture["input"], fixture["program"], with_trace=True)
        forced, trace = self.module.cyclic.draw(fixture["input"], fixture["program"],
                                               with_trace=True, force_advance=0)
        self.assertNotEqual(normal, forced)
        self.assertEqual(trace["advances"][1]["left_integer"], 1)
        with self.assertRaisesRegex(subject.cyclic.Refusal, "phase_out_of_bounds") as caught:
            self.module.cyclic.draw(fixture["input"], fixture["program"], force_advance=2)
        self.assertEqual(caught.exception.trace["advances"][-1]["next_phase"], 3)

    def test_no_symbolic_cyclic_fallback_or_semantic_target_call(self):
        pairs = data.fixtures()["extent"]["pairs"]
        with patch.object(data, "reference_render", side_effect=AssertionError("reference fallback")), \
             patch.object(data.ExactTeacher, "draw", side_effect=AssertionError("teacher fallback")), \
             patch.object(subject.cyclic.transfer.cell, "semantic_target", side_effect=AssertionError("target leak")):
            bundle = self.module.fit(pairs)
            for pair in pairs:
                self.assertEqual(self.module.predict(pair["input"], bundle)[0], pair["output"])

    def test_omitted_target_mutation_does_not_change_bundle_or_prediction(self):
        pairs = data.fixtures()["extent"]["pairs"]
        rows = [{"pairs": pairs, "source_indices": [1], "canonical_sha256": "fixture"}]
        with patch.object(self.module, "fit", wraps=self.module.fit) as observed:
            before = subject.previous.evaluation.evaluate(self.module, rows)
        for index, call in enumerate(observed.call_args_list[1:]):
            self.assertFalse(any(pair is pairs[index] for pair in call.args[0]))
        first = before["results"][0]["omitted_demo_folds"][0]
        pairs[0]["output"][2][0] = 9
        after = subject.previous.evaluation.evaluate(self.module, rows)["results"][0]["omitted_demo_folds"][0]
        self.assertEqual(first["bundle"], after["bundle"])
        self.assertEqual(first["prediction"], after["prediction"])
        self.assertTrue(first["exact"])
        self.assertFalse(after["exact"])

    def test_inherited_bundle_audit_detects_changes(self):
        old = [{"source_indices": [1], "canonical_sha256": "fixture", "bundle": {"marker": {}},
                "omitted_demo_folds": [{"omitted_pair_index": 0, "bundle": {"marker": {}}}]}]
        new = copy.deepcopy(old)
        new[0]["bundle"]["cyclic_broadcast"] = {}
        new[0]["omitted_demo_folds"][0]["bundle"]["cyclic_broadcast"] = {}
        self.assertTrue(subject.inherited_bundles_unchanged(new, old))
        new[0]["omitted_demo_folds"][0]["bundle"]["marker"]["changed"] = True
        self.assertFalse(subject.inherited_bundles_unchanged(new, old))
        self.assertFalse(subject.inherited_bundles_unchanged([], old))

    def test_component_hash_guard(self):
        config = subject.audit.read_json(subject.DEFAULT_CONFIG)
        config["components"]["operator_source"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "Frozen component"):
            subject.check_components(config)


if __name__ == "__main__":
    unittest.main()
