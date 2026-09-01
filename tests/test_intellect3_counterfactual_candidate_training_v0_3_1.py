from pathlib import Path
import unittest

import torch

from research_gym.neural.candidate_reasoning_shaper import (
    CandidateReasoningConfig,
    CandidateReasoningOutput,
    CandidateReasoningShaper,
    build_candidate_reasoning_controls,
)
from research_gym.neural.counterfactual_candidate_reasoning_training import (
    CounterfactualCorpus,
    counterfactual_training_loss,
    load_counterfactual_corpus,
    run_counterfactual_training,
    tensorize_counterfactual_pairs,
)


ROOT = Path(__file__).resolve().parents[1]


def small_config() -> CandidateReasoningConfig:
    return CandidateReasoningConfig(
        d_model=24,
        nhead=4,
        dim_feedforward=48,
        color_channels=8,
        convolution_channels=12,
        dropout=0.0,
    )


class CounterfactualCandidateTrainingV031Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_counterfactual_corpus(
            dataset_path=ROOT
            / "data/datasets/intellect3_reasoning_shaper_counterfactual_pairs_v0_3_1.jsonl",
            manifest_path=ROOT
            / "data/manifests/intellect3_reasoning_shaper_counterfactual_pairs_v0_3_1.json",
            registration_path=ROOT / "configs/intellect3_reasoning_shaper_v0_3_1.json",
        )

    def test_corpus_counts_and_hashes_are_sealed(self):
        self.assertEqual(len(self.corpus.records), 825)
        self.assertEqual(len(self.corpus.pairs), 8282)
        self.assertEqual(len(self.corpus.split_pairs("fit")), 7828)
        self.assertEqual(len(self.corpus.split_pairs("calibration")), 84)
        self.assertEqual(len(self.corpus.split_pairs("grouped_holdout")), 370)
        self.assertEqual(len(self.corpus.token_vocabulary), 345)

    def test_output_ablated_pair_tensors_are_identical_except_labels(self):
        pair = self.corpus.split_pairs("fit")[0]
        batch = tensorize_counterfactual_pairs(
            [pair], self.corpus, output_ablated=True
        )
        self.assertEqual(batch.colors.shape[0], 1)
        self.assertEqual(batch.grid_shapes.shape[0], 1)
        self.assertEqual(batch.shared_input_task_index.tolist(), [0])
        count = len(batch.factual_member_candidate_indices[0])
        factual_reuse = batch.candidate_reuse_index[:count]
        self.assertEqual(len(factual_reuse), count)
        self.assertEqual(len(batch.candidate_tokens), count)
        torch.testing.assert_close(
            batch.score_reuse_index[:count],
            batch.score_reuse_index[count : 2 * count],
            rtol=0.0,
            atol=0.0,
        )
        self.assertFalse(torch.equal(batch.labels[:count], batch.labels[count : 2 * count]))

    def test_registered_margin_rewards_both_ranking_directions(self):
        pair = self.corpus.split_pairs("fit")[0]
        batch = tensorize_counterfactual_pairs(
            [pair], self.corpus, output_ablated=False
        )
        good = torch.zeros(int(batch.score_reuse_index.max()) + 1)
        good[batch.score_reuse_index[batch.factual_target_indices]] = 2.0
        good[batch.score_reuse_index[batch.factual_alternate_indices]] = 0.0
        good[batch.score_reuse_index[batch.counterfactual_target_indices]] = 2.0
        good[batch.score_reuse_index[batch.counterfactual_alternate_indices]] = 0.0
        bad = -good
        confidence = torch.zeros_like(good)
        good_loss = counterfactual_training_loss(
            CandidateReasoningOutput(good, (), confidence), batch
        )
        bad_loss = counterfactual_training_loss(
            CandidateReasoningOutput(bad, (), confidence), batch
        )
        self.assertEqual(float(good_loss.pairwise), 0.0)
        self.assertGreater(float(bad_loss.pairwise), 1.0)

    def test_shared_inputs_are_encoded_once_and_tied_block_reused(self):
        torch.manual_seed(251)
        pair = self.corpus.split_pairs("fit")[0]
        batch = tensorize_counterfactual_pairs(
            [pair], self.corpus, output_ablated=False
        )
        model = CandidateReasoningShaper(
            candidate_token_vocabulary_size=len(self.corpus.token_vocabulary) + 1,
            policy="tied_looped",
            config=small_config(),
        ).eval()
        grid_batch_sizes = []
        reasoning_calls = []
        grid_hook = model.grid_encoder.register_forward_pre_hook(
            lambda _, args: grid_batch_sizes.append(args[0].shape[0])
        )
        reasoning_hook = model.reasoning_block.register_forward_hook(
            lambda *_: reasoning_calls.append(1)
        )
        try:
            with torch.no_grad():
                model(
                   *batch.model_inputs(),
                   candidate_task_index=batch.candidate_task_index,
                    candidate_reuse_index=batch.candidate_reuse_index,
                   shared_input_task_index=batch.shared_input_task_index,
                )
        finally:
            grid_hook.remove()
            reasoning_hook.remove()
        self.assertEqual(grid_batch_sizes, [1, 2])
        self.assertEqual(len(reasoning_calls), 6)

    def test_output_ablation_forces_equal_member_logits(self):
        torch.manual_seed(251)
        pair = self.corpus.split_pairs("fit")[0]
        batch = tensorize_counterfactual_pairs(
            [pair], self.corpus, output_ablated=True
        )
        model = CandidateReasoningShaper(
            candidate_token_vocabulary_size=len(self.corpus.token_vocabulary) + 1,
            policy="demo_output_ablated",
            config=small_config(),
        ).eval()
        with torch.no_grad():
            output = model(
                *batch.model_inputs(),
                candidate_task_index=batch.candidate_task_index,
                candidate_reuse_index=batch.candidate_reuse_index,
                shared_input_task_index=batch.shared_input_task_index,
            )
        factual = batch.factual_member_candidate_indices[0]
        counterfactual = batch.counterfactual_member_candidate_indices[0]
        logical_logits = output.logits.index_select(0, batch.score_reuse_index)
        torch.testing.assert_close(
            logical_logits[list(factual)],
            logical_logits[list(counterfactual)],
            rtol=0.0,
            atol=0.0,
        )

    def test_pair_loss_has_finite_gradients_and_output_sensitivity(self):
        torch.manual_seed(263)
        pair = self.corpus.split_pairs("fit")[0]
        batch = tensorize_counterfactual_pairs(
            [pair], self.corpus, output_ablated=False
        )
        model = CandidateReasoningShaper(
            candidate_token_vocabulary_size=len(self.corpus.token_vocabulary) + 1,
            policy="tied_looped",
            config=small_config(),
        )
        output = model(
            *batch.model_inputs(),
            candidate_task_index=batch.candidate_task_index,
            candidate_reuse_index=batch.candidate_reuse_index,
            shared_input_task_index=batch.shared_input_task_index,
        )
        factual = batch.factual_member_candidate_indices[0]
        counterfactual = batch.counterfactual_member_candidate_indices[0]
        logical_logits = output.logits.index_select(0, batch.score_reuse_index)
        self.assertFalse(
            torch.allclose(
                logical_logits[list(factual)],
                logical_logits[list(counterfactual)],
                rtol=0.0,
                atol=1e-7,
            )
        )
        loss = counterfactual_training_loss(output, batch)
        loss.total.backward()
        for parameter in (
            model.grid_encoder.convolutions[0].weight,
            model.reasoning_block.linear1.weight,
            model.candidate_encoder.embedding.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_controls_keep_exact_equal_parameter_counts(self):
        controls = build_candidate_reasoning_controls(
            candidate_token_vocabulary_size=len(self.corpus.token_vocabulary) + 1
        )
        counts = {model.unique_parameter_count() for model in controls.values()}
        self.assertEqual(counts, {298706})
        self.assertTrue(all(count < 1_500_000 for count in counts))

    def test_pair_batch_order_does_not_change_pair_logits(self):
        torch.manual_seed(277)
        selected = self.corpus.split_pairs("fit")[:2]
        first = tensorize_counterfactual_pairs(
            selected, self.corpus, output_ablated=False
        )
        second = tensorize_counterfactual_pairs(
            tuple(reversed(selected)), self.corpus, output_ablated=False
        )
        model = CandidateReasoningShaper(
            candidate_token_vocabulary_size=len(self.corpus.token_vocabulary) + 1,
            policy="tied_looped",
            config=small_config(),
        ).eval()
        with torch.no_grad():
            first_output = model(
                *first.model_inputs(),
                candidate_task_index=first.candidate_task_index,
                candidate_reuse_index=first.candidate_reuse_index,
                shared_input_task_index=first.shared_input_task_index,
            )
            second_output = model(
                *second.model_inputs(),
                candidate_task_index=second.candidate_task_index,
                candidate_reuse_index=second.candidate_reuse_index,
                shared_input_task_index=second.shared_input_task_index,
            )
        def keyed(batch, logits):
            logical_logits = logits.index_select(0, batch.score_reuse_index)
            return {
                (
                    row["pair_id"],
                    row["member"],
                    row["candidate_base_program_id"],
                ): logical_logits[index]
                for index, row in enumerate(batch.candidate_rows)
            }
        first_keyed = keyed(first, first_output.logits)
        second_keyed = keyed(second, second_output.logits)
        self.assertEqual(set(first_keyed), set(second_keyed))
        for key in first_keyed:
            torch.testing.assert_close(
                first_keyed[key], second_keyed[key], rtol=0.0, atol=1e-6
            )

    def test_shared_input_padding_is_invariant(self):
        torch.manual_seed(277)
        pair = self.corpus.split_pairs("fit")[0]
        batch = tensorize_counterfactual_pairs(
            [pair], self.corpus, output_ablated=False
        )
        model = CandidateReasoningShaper(
            candidate_token_vocabulary_size=len(self.corpus.token_vocabulary) + 1,
            policy="tied_looped",
            config=small_config(),
        ).eval()
        padded_colors = torch.nn.functional.pad(batch.colors, (0, 3, 0, 2))
        padded_mask = torch.nn.functional.pad(batch.cell_mask, (0, 3, 0, 2))
        with torch.no_grad():
            compact = model(
                *batch.model_inputs(),
                candidate_task_index=batch.candidate_task_index,
                candidate_reuse_index=batch.candidate_reuse_index,
                shared_input_task_index=batch.shared_input_task_index,
            ).logits
            padded = model(
                padded_colors,
                padded_mask,
                batch.grid_shapes,
                batch.pair_mask,
                batch.candidate_tokens,
                batch.candidate_token_mask,
                batch.candidate_flags,
                candidate_task_index=batch.candidate_task_index,
                candidate_reuse_index=batch.candidate_reuse_index,
                shared_input_task_index=batch.shared_input_task_index,
            ).logits
        torch.testing.assert_close(compact, padded, rtol=0.0, atol=1e-6)

    def test_one_optimizer_step_and_holdout_evaluation_are_finite(self):
        miniature_pairs = (
            *self.corpus.split_pairs("fit")[:2],
            self.corpus.split_pairs("calibration")[0],
            self.corpus.split_pairs("grouped_holdout")[0],
        )
        miniature = CounterfactualCorpus(
            records=self.corpus.records,
            pairs=miniature_pairs,
            token_vocabulary=self.corpus.token_vocabulary,
            registration_sha256=self.corpus.registration_sha256,
            dataset_sha256=self.corpus.dataset_sha256,
            manifest_sha256=self.corpus.manifest_sha256,
            candidate_manifest_sha256=self.corpus.candidate_manifest_sha256,
        )
        run = run_counterfactual_training(
            miniature,
            policy="tied_looped",
            seed=251,
            epochs=1,
            pair_batch_size=2,
            maximum_fit_pairs=2,
            calibration_selection=False,
            config=small_config(),
        )
        self.assertEqual(run.metrics["deterministic"]["optimizer_steps"], 1)
        self.assertTrue(run.metrics["deterministic"]["finite_gradients"])
        holdout = run.metrics["deterministic"]["grouped_holdout"]
        self.assertEqual(holdout["pairs"], 1.0)
        self.assertTrue(torch.isfinite(torch.tensor(holdout["binary_cross_entropy"])))

    def test_repeated_factual_scores_are_reused_without_dropping_loss_rows(self):
        selected = self.corpus.split_pairs("fit")[:8]
        batch = tensorize_counterfactual_pairs(
            selected, self.corpus, output_ablated=False
        )
        self.assertEqual(len(batch.labels), 320)
        self.assertLess(len(batch.candidate_task_index), len(batch.labels))
        self.assertEqual(len(batch.score_reuse_index), len(batch.labels))
        self.assertEqual(len(set(batch.shared_input_task_index.tolist())), 1)


if __name__ == "__main__":
    unittest.main()
