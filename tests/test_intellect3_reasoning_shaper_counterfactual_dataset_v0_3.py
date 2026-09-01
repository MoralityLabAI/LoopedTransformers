import copy
import unittest

from research_gym.benchmarks.intellect3_reasoning_shaper_candidate_dataset_v0_2 import (
    candidate_tokens,
    evaluate_candidate_families,
)
from research_gym.benchmarks.intellect3_reasoning_shaper_counterfactual_dataset_v0_3 import (
    _compatibility,
    _load_effective_registration,
    build_task_counterfactual_record,
    family_pair_id,
    filter_cross_split_family_pairs,
    freeze_selected_candidate_families,
    output_trace_sha256,
    pair_id,
    partition_family_pairs_by_owner,
)


def grid_payload(colors, pair_index, role):
    return {
        "colors": colors,
        "column_indices": list(range(len(colors[0]))),
        "height": len(colors),
        "pair_index": pair_index,
        "role": role,
        "row_indices": list(range(len(colors))),
        "width": len(colors[0]),
    }


def source_example():
    colors = [[1, 1, 2], [1, 2, 2]]
    return {
        "canonical_sha256": "task-copy",
        "split": "fit",
        "source_index": 17,
        "source_indices": [17],
        "pairs": [
            {
                "input": grid_payload(colors, 0, "input"),
                "output": grid_payload(colors, 0, "output"),
                "pair_index": 0,
            }
        ],
    }


def candidate_row(family):
    return {
        "task_sha256": "task-copy",
        "split": "fit",
        "candidate_base_program_id": family["base_program_id"],
        "candidate_tokens": family["candidate_tokens"],
        "compatible": family["compatible"],
        "compatibility_mode": family["compatibility_mode"],
        "visible_similarity": family["visible_similarity"],
        "catalog_instances": family["catalog_instances"],
        "preserve_colors": family["preserve_colors"],
        "catalog_parameterized": family["catalog_parameterized"],
        "source_function": family["source_function"],
        "selection": "positive" if family["compatible"] else "hard_negative",
    }


class CounterfactualDatasetV03Tests(unittest.TestCase):
    def test_pair_ids_are_stable_and_directionally_explicit(self):
        factual = [[[1]]]
        counterfactual = [[[2]]]
        arguments = {
            "source_task_sha256": "task",
            "factual_family": "arc.v023/copy",
            "counterfactual_family": "arc.v023/flip_h",
            "factual_output_trace_sha256": output_trace_sha256(factual),
            "counterfactual_output_trace_sha256": output_trace_sha256(counterfactual),
        }
        self.assertEqual(pair_id(**arguments), pair_id(**arguments))
        reversed_arguments = dict(arguments)
        reversed_arguments["factual_family"] = arguments["counterfactual_family"]
        reversed_arguments["counterfactual_family"] = arguments["factual_family"]
        self.assertNotEqual(pair_id(**arguments), pair_id(**reversed_arguments))
        self.assertEqual(
            family_pair_id(arguments["factual_family"], arguments["counterfactual_family"]),
            family_pair_id(arguments["counterfactual_family"], arguments["factual_family"]),
        )

    def test_task_record_changes_only_outputs_and_target_labels(self):
        example = source_example()
        pairs = [
            (
                example["pairs"][0]["input"]["colors"],
                example["pairs"][0]["output"]["colors"],
            )
        ]
        families = evaluate_candidate_families(pairs)
        selected_names = {"arc.v023/copy", "arc.v023/flip_h"}
        rows = [
            candidate_row(family)
            for family in families
            if family["base_program_id"] in selected_names
        ]
        self.assertEqual(len(rows), 2)
        copy_row = next(row for row in rows if row["candidate_base_program_id"].endswith("/copy"))
        flip_row = next(row for row in rows if row["candidate_base_program_id"].endswith("/flip_h"))
        self.assertTrue(copy_row["compatible"])
        self.assertFalse(flip_row["compatible"])
        first = build_task_counterfactual_record(example, rows, task_index=0)
        second = build_task_counterfactual_record(example, rows, task_index=0)
        self.assertEqual(first, second)
        self.assertIsNotNone(first)
        assert first is not None
        self.assertEqual(first["inputs"], [example["pairs"][0]["input"]["colors"]])
        self.assertEqual(
            [candidate["candidate_base_program_id"] for candidate in first["candidates"]],
            sorted(selected_names),
        )
        variant = first["counterfactuals"][0]
        self.assertEqual(variant["factual_target_family"], "arc.v023/copy")
        self.assertEqual(variant["counterfactual_target_family"], "arc.v023/flip_h")
        self.assertNotEqual(first["factual_outputs"], variant["counterfactual_outputs"])
        self.assertTrue(variant["dimension_matched"])
        self.assertNotIn(
            variant["factual_target_family"],
            variant["counterfactual_compatible_candidate_base_program_ids"],
        )

    def test_cross_split_family_pairs_are_removed_deterministically(self):
        base = {
            "schema": "row",
            "source_task_sha256": "fit-task",
            "source_task_index": 0,
            "split": "fit",
            "source_index": 1,
            "source_indices": [1],
            "inputs": [[[1]]],
            "factual_outputs": [[[1]]],
            "factual_output_trace_sha256": "factual",
            "factual_compatible_candidate_base_program_ids": ["a"],
            "candidates": [],
            "counterfactuals": [
                {"pair_id": "fit-pair", "candidate_family_pair_id": "shared"},
                {"pair_id": "kept-pair", "candidate_family_pair_id": "fit-only"},
            ],
            "canonical_sha256": "old",
        }
        held = copy.deepcopy(base)
        held["source_task_sha256"] = "held-task"
        held["split"] = "grouped_holdout"
        held["source_index"] = 2
        held["source_indices"] = [2]
        held["counterfactuals"] = [
            {"pair_id": "held-pair", "candidate_family_pair_id": "shared"}
        ]
        records, removed, overlapping = filter_cross_split_family_pairs([base, held])
        self.assertEqual(removed, 2)
        self.assertEqual(overlapping, ("shared",))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["counterfactuals"][0]["pair_id"], "kept-pair")

    def test_candidate_tokens_remain_parameter_hash_free(self):
        tokens = candidate_tokens(
            "arc.v023/flip_h", preserve_colors=False, learned=False
        )
        self.assertFalse(any("@" in token for token in tokens))

    def test_split_owner_partition_retains_highest_precedence_occurrence(self):
        fit = {
            "schema": "row",
            "source_task_sha256": "fit-task",
            "source_task_index": 0,
            "split": "fit",
            "source_index": 1,
            "source_indices": [1],
            "inputs": [[[1]]],
            "factual_outputs": [[[1]]],
            "factual_output_trace_sha256": "factual",
            "factual_compatible_candidate_base_program_ids": ["a"],
            "candidates": [],
            "counterfactuals": [
                {"pair_id": "fit-shared", "candidate_family_pair_id": "shared"},
                {"pair_id": "fit-only", "candidate_family_pair_id": "fit-only"},
            ],
            "canonical_sha256": "old-fit",
        }
        held = copy.deepcopy(fit)
        held["source_task_sha256"] = "held-task"
        held["split"] = "grouped_holdout"
        held["source_index"] = 2
        held["source_indices"] = [2]
        held["counterfactuals"] = [
            {"pair_id": "held-shared", "candidate_family_pair_id": "shared"}
        ]
        records, removed, overlapping, owner_counts = partition_family_pairs_by_owner(
            [fit, held], ["grouped_holdout", "calibration", "fit"]
        )
        self.assertEqual(removed, 1)
        self.assertEqual(overlapping, ("shared",))
        self.assertEqual(owner_counts, {"fit": 1, "grouped_holdout": 1})
        kept = {
            variant["pair_id"]
            for record in records
            for variant in record["counterfactuals"]
        }
        self.assertEqual(kept, {"fit-only", "held-shared"})

    def test_v031_effective_registration_inherits_training_and_gates(self):
        registration, effective = _load_effective_registration(
            __import__("pathlib").Path("configs/intellect3_reasoning_shaper_v0_3_1.json")
        )
        self.assertEqual(registration["dataset_gate"], effective["dataset_gate"])
        self.assertEqual(effective["training"]["seeds"], [251, 263, 277])
        self.assertEqual(effective["model"]["loop_visits"], 6)
        self.assertEqual(
            effective["data"]["output_dataset_path"],
            "data/datasets/intellect3_reasoning_shaper_counterfactual_pairs_v0_3_1.jsonl",
        )

    def test_frozen_similarity_precedes_generation_size_cap(self):
        colors = [[1] for _ in range(31)]
        pairs = [(colors, colors)]
        copy_family = next(
            family
            for family in evaluate_candidate_families(pairs)
            if family["base_program_id"] == "arc.v023/copy"
        )
        row = candidate_row(copy_family)
        row["task_sha256"] = "oversize-copy"
        frozen = freeze_selected_candidate_families(
            pairs,
            [row],
            maximum_height=30,
            maximum_width=30,
            allowed_cells=frozenset(range(10)),
        )["arc.v023/copy"]
        self.assertTrue(frozen.factual_compatible)
        self.assertEqual(frozen.visible_similarity, 1.0)
        self.assertIsNone(frozen.outputs)

    def test_partial_similarity_survives_one_empty_candidate_output(self):
        compatible, mode, similarity = _compatibility(
            [[], [[1]]],
            [[[0]], [[1]]],
            preserve_colors=False,
        )
        self.assertFalse(compatible)
        self.assertEqual(mode, "none")
        self.assertEqual(similarity, 0.5)


if __name__ == "__main__":
    unittest.main()
