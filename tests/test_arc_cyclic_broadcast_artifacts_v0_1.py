"""Independent case-level audit of frozen cyclic-broadcast artifacts (no training)."""
import hashlib
import json
from pathlib import Path
import unittest

from research_gym.scripts import arc_neural_cyclic_broadcast_v0_1 as compiler
from research_gym.scripts import evaluate_arc_cyclic_broadcast_v0_1 as runner


class CyclicArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = compiler.load_config()
        cls.directory = Path(cls.config["outputs"]["directory"])
        cls.corpus = runner.read_json(cls.directory / "corpus.json")
        cls.manifest = runner.read_json(cls.directory / "manifest.json")
        cls.teacher = runner.read_json(cls.directory / "teacher.json")
        cls.runs = [runner.read_json(cls.directory / f"{policy}_seed{seed}.json")
                    for policy, seed in runner.matrix(cls.config)]
        prior = runner.read_json(cls.config["prior_registration"])
        root = Path(cls.config["source_root"])
        baseline = runner.read_json(root / prior["baseline"]["path"])
        with (root / prior["source"]["path"]).open(encoding="utf-8") as stream:
            cls.arc_rows = compiler.base.select_rows(
                (json.loads(line) for line in stream if line.strip()),
                {row["source_index"] for row in baseline["failures"]})

    def test_all_identities_and_fresh_replay_receipts(self):
        self.assertEqual(len(self.runs), 9)
        for result, expected in zip(self.runs, self.manifest["checkpoints"]):
            self.assertEqual((result["policy"], result["seed"]), (expected["policy"], expected["seed"]))
            self.assertEqual(result["checkpoint"]["sha256"], expected["sha256"])
            self.assertEqual(result["checkpoint"]["parameters"], 9796)
            self.assertEqual(len(result["prediction_table"]), 576)
            table_sha = hashlib.sha256(bytes(result["prediction_table"])).hexdigest()
            self.assertEqual(table_sha, result["prediction_table_sha256"])
            stem = f'{result["policy"]}_seed{result["seed"]}'
            replay = runner.read_json(self.directory / (stem + "_replay.json"))
            self.assertEqual(replay["status"], "fresh_checkpoint_replay_exact")
            self.assertEqual(replay["result_sha256"], compiler.base.sha(self.directory / (stem + ".json")))
            self.assertEqual(replay["prediction_table_sha256"], table_sha)
            self.assertEqual(result["manifest_sha256"], compiler.base.sha(self.directory / "manifest.json"))
            self.assertEqual(result["neural_optimizer_steps"], 0)

    def test_local_measured_decisions_against_independent_integer_references(self):
        for result in self.runs:
            equality, phases = result["local"]["equalities"], result["local"]["phases"]
            self.assertEqual([(r["left"], r["right"]) for r in equality],
                             [(a, b) for a in range(32) for b in range(32)])
            self.assertEqual([(r["width"], r["phase"]) for r in phases],
                             [(w, p) for w in range(2, 31) for p in range(w)])
            for row in equality:
                self.assertEqual(row["expected"], int(row["left"] == row["right"]))
                self.assertEqual(row["exact"], row["measured"] is not None
                                 and row["measured"]["prediction"] == int(row["left"] == row["right"]))
            for row in phases:
                self.assertEqual(row["expected"], (row["phase"] + 1) % row["width"])
                self.assertEqual(row["exact"], row["reason"] is None
                                 and row["measured"]["next_phase"] == (row["phase"] + 1) % row["width"])
            self.assertEqual(result["summary"]["equality_exact"], sum(r["exact"] for r in equality))
            self.assertEqual(result["summary"]["phase_exact"], sum(r["exact"] for r in phases))

    def test_grid_denominators_targets_and_no_filtering(self):
        for result in [self.teacher] + self.runs:
            self.assertEqual([r["case_id"] for r in result["positives"]],
                             [r["case_id"] for r in self.corpus["positives"]])
            self.assertEqual([r["case_id"] for r in result["negatives"]],
                             [r["case_id"] for r in self.corpus["negatives"]])
            for measured, frozen in zip(result["positives"], self.corpus["positives"]):
                self.assertEqual(measured["exact"], measured["prediction"] == frozen["output"])
                self.assertEqual(measured["wrap_required"], frozen["height"] - 2 > frozen["width"])
            for measured in result["negatives"]:
                self.assertEqual(len(measured["outcomes"]), 16)
                self.assertTrue(all(row["prediction"] is None and row["reason"]
                                    and row["trace"] is None for row in measured["outcomes"]))
            summary = result["summary"]
            self.assertEqual(summary["positive_exact"], sum(r["exact"] for r in result["positives"]))
            self.assertEqual(summary["wrap_required_exact"],
                             sum(r["exact"] for r in result["positives"] if r["wrap_required"]))
            self.assertEqual(summary["no_wrap_exact"],
                             sum(r["exact"] for r in result["positives"] if not r["wrap_required"]))
            self.assertEqual((summary["positive_cases"], summary["negative_cases"],
                              summary["wrap_required_cases"]), (640, 112, 352))

    def audit_trace(self, runtime, result, input_grid, program):
        trace = result["trace"]
        if trace is None:
            self.assertIsNone(result["prediction"])
            return
        canonical = compiler.orient(input_grid, program["orientation"])
        width = len(canonical[0])
        self.assertEqual(trace["logical_semantic_steps"], 25 * len(trace["advances"]))
        self.assertLessEqual(trace["logical_semantic_steps"], 675)
        self.assertEqual(trace["phase_trajectory"], [r["phase"] for r in trace["written_rows"]])
        for index, event in enumerate(trace["advances"]):
            self.assertEqual(event["phase"], trace["phase_trajectory"][index])
            self.assertEqual(event["left_integer"], event["phase"] + 1)
            self.assertEqual(event["right_integer"], width)
            self.assertEqual(event["left_bits"], list(compiler.bits(event["left_integer"])))
            self.assertEqual(event["right_bits"], list(compiler.bits(width)))
            try:
                repeated = runtime.compare(event["left_bits"], event["right_bits"],
                                           force_step=event["force_step"])
            except compiler.base.Unsupported as exc:
                self.assertEqual(event["refusal"], str(exc))
                continue
            self.assertEqual(event["comparison"], repeated)
            self.assertEqual(event["next_phase"], 0 if repeated["prediction"] else event["phase"] + 1)
            if index + 1 < len(trace["phase_trajectory"]):
                self.assertEqual(trace["phase_trajectory"][index + 1], event["next_phase"])
        reconstructed = [row[:] for row in canonical]
        for row in trace["written_rows"]:
            self.assertTrue(0 <= row["phase"] < width)
            self.assertEqual(row["color"], canonical[0][row["phase"]])
            reconstructed[row["row"]] = [row["color"]] * width
        if result["prediction"] is not None:
            self.assertEqual(len(trace["written_rows"]), len(canonical) - 2)
            self.assertEqual(result["prediction"],
                             compiler.orient(reconstructed, program["orientation"], inverse=True))
        else:
            self.assertIsNotNone(result["reason"])

    def test_actual_neural_transition_traces_and_rendered_addresses_replay(self):
        for result in self.runs:
            runtime = compiler.transfer.Runtime(result["prediction_table"])
            for measured, case in zip(result["positives"], self.corpus["positives"]):
                self.audit_trace(runtime, measured, case["input"], case["program"])
            fixture = self.corpus["fixtures"]["intervention"]
            for name in ("normal", "early", "boundary"):
                self.audit_trace(runtime, result["probes"]["interventions"][name],
                                 fixture["input"], fixture["program"])

    def test_arc_full_and_every_fold_scored_against_visible_targets_only(self):
        self.assertEqual(len(self.arc_rows), 90)
        for result in [self.teacher] + self.runs:
            arc = result["arc"]
            self.assertEqual(arc["selected_tasks"], 90)
            self.assertEqual(arc["official_rows_evaluated"], 0)
            self.assertFalse(arc["protected_evaluation_accessed"])
            accepted = []
            for measured, case in zip(arc["results"], self.arc_rows):
                self.assertEqual(measured["source_indices"], case["source_indices"])
                self.assertEqual(measured["canonical_sha256"], case["canonical_sha256"])
                self.assertEqual(len(measured["omitted_demo_folds"]), len(case["pairs"]))
                for fold in measured["omitted_demo_folds"]:
                    target = case["pairs"][fold["omitted_pair_index"]]["output"]
                    self.assertEqual(fold["exact"], fold["prediction"] is not None and fold["prediction"] == target)
                self.assertEqual(measured["all_omitted_demonstrations_exact"],
                                 len(case["pairs"]) >= 2 and all(f["exact"] for f in measured["omitted_demo_folds"]))
                if measured["full_fit_exact"]:
                    self.assertIsNotNone(measured["rule"])
                    self.assertEqual(len(measured["canonical_traces"]), len(case["pairs"]))
                    for trace, pair in zip(measured["canonical_traces"], case["pairs"]):
                        self.assertEqual(trace["output"], pair["output"])
                if measured["full_fit_exact"] and measured["all_omitted_demonstrations_exact"]:
                    accepted.append(case["source_indices"])
            self.assertEqual(arc["accepted_source_indices"], accepted)
            self.assertEqual(result["summary"]["arc_accepted_sources"], sorted(i for ids in accepted for i in ids))

    def test_typed_ambiguities_and_forced_state_gates_from_raw_events(self):
        for result in self.runs[:3]:
            probe = result["probes"]
            extent = probe["ambiguity"]["extent"]
            orientation = probe["ambiguity"]["orientation"]
            self.assertEqual({p["extent_mode"] for p in extent["rule"]["programs"]},
                             {"fill_available", "two_cycles_only"})
            self.assertEqual(extent["reason"], "unsupported_two_cycle_extent")
            self.assertEqual({p["orientation"] for p in orientation["rule"]["programs"]}, {0, 4})
            self.assertEqual(orientation["reason"], "program_prediction_disagreement")
            interventions = probe["interventions"]
            early = interventions["early"]["trace"]
            self.assertEqual(early["phase_trajectory"], [0, 0, 1, 2, 0])
            self.assertEqual(early["advances"][1]["left_integer"], 1)
            self.assertNotEqual(interventions["early"]["prediction"], interventions["normal"]["prediction"])
            self.assertEqual(interventions["boundary"]["reason"], "phase_out_of_bounds")
            self.assertEqual(interventions["boundary"]["trace"]["advances"][-1]["next_phase"], 3)



    def test_aggregate_gates_recomputed_from_case_level_records(self):
        matched = runner.read_json(self.directory / "matched_result.json")
        primary = [r for r in self.runs if r["policy"] == "typed_cell"]
        controls = [r for r in self.runs if r["policy"] != "typed_cell"]
        def accepted(result):
            return sorted(i for row in result["arc"]["results"]
                          if row["full_fit_exact"] and all(f["exact"] for f in row["omitted_demo_folds"])
                          for i in row["source_indices"])
        def wrap_accuracy(result):
            rows = [r for r in result["positives"] if r["wrap_required"]]
            self.assertEqual(len(rows), 352)
            return sum(r["exact"] for r in rows) / len(rows)
        advantage = min(map(wrap_accuracy, primary)) - max(map(wrap_accuracy, controls))
        old = runner.read_json(self.config["components"]["hybrid_result"]["path"])
        old_sources = {i for ids in old["accepted_source_indices"] for i in ids}
        gates = {
            "each_typed_equality_exact": all(all(c["exact"] for c in r["local"]["equalities"]) for r in primary),
            "each_typed_phase_exact": all(all(c["exact"] for c in r["local"]["phases"]) for r in primary),
            "each_typed_positive_grid_exact": all(all(c["exact"] for c in r["positives"]) for r in primary),
            "each_typed_structural_negative_refusal": all(all(c["exact"] for c in r["negatives"]) for r in primary),
            "each_typed_preserves_both_ambiguities":
                all(all(p["passed"] for p in r["probes"]["ambiguity"].values()) for r in primary),
            "each_typed_forced_error_changes_actual_state_and_output_or_refusal":
                all(r["probes"]["interventions"]["early_passed"] and
                    r["probes"]["interventions"]["boundary_passed"] for r in primary),
            "each_typed_matches_exact_teacher_arc_sources": all(accepted(r) == accepted(self.teacher) for r in primary),
            "each_typed_adds_source2457_beyond_frozen_hybrid":
                2457 not in old_sources and all(2457 in accepted(r) for r in primary),
            "minimum_typed_wrap_required_grid_advantage_over_best_masked_control":
                advantage >= self.config["gates"]["minimum_typed_wrap_required_grid_advantage_over_best_masked_control"],
            "all_checkpoint_replays_exact": all(
                runner.read_json(self.directory / f'{r["policy"]}_seed{r["seed"]}_replay.json')["status"]
                == "fresh_checkpoint_replay_exact" for r in self.runs)}
        self.assertEqual(matched["gates"], gates)
        self.assertEqual(matched["wrap_required_advantage"], advantage)
        self.assertEqual(matched["nominate_for_separate_compatibility_audit"], all(gates.values()))
        self.assertFalse(matched["integrated"])
        self.assertFalse(matched["environment_mastery_established"])


if __name__ == "__main__":
    unittest.main()
