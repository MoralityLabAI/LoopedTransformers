import unittest
from repair import classify, dual_score


class RepairTests(unittest.TestCase):
    def test_futoshiki_certificate(self):
        q = 'Current puzzle:\n2 X\nX X\nInequality constraints:\n(1,1) < (1,2)'
        game = {'question': q, 'metadata': {'grid_size': 2, 'prefilled_coords': [[0, 0]],
                                           'constraints': [[[0, 0], [0, 1], '<']]}}
        self.assertIsNotNone(classify('futoshiki', q, game))
        game['metadata']['constraints'] = [[[0, 0], [0, 1], '>']]
        self.assertIsNone(classify('futoshiki', q, game))

    def test_dyck_null_only(self):
        for valid, pos, excluded in [(False, None, True), (True, None, False), (False, 3, False)]:
            proof = classify('dyck_language_errors', '', {'metadata': {'is_valid': valid, 'first_error_pos': pos}})
            self.assertEqual(proof is not None, excluded)
        self.assertIsNone(classify('dyck_language_errors', '', {'metadata': {'is_valid': False}}))

    def test_sorting_label_membership(self):
        for thoughts in ('Thought 1:x Thought 2:y', '思考 1:x 思考 2:y'):
            game = {'metadata': {'thoughts': thoughts}, 'answer': '3'}
            self.assertIsNotNone(classify('word_sorting_mistake', 'Prefix ' + thoughts, game))
            self.assertIsNone(classify('word_sorting_mistake', 'unrelated', game))
            game['answer'] = '2'
            self.assertIsNone(classify('word_sorting_mistake', thoughts, game))

    def test_missing_numbering_not_excluded(self):
        q = 'Thought 1:x Thought 3:y'
        self.assertIsNone(classify('word_sorting_mistake', q, {'metadata': {'thoughts': q}, 'answer': '4'}))

    def test_unregistered_task_never_excluded(self):
        self.assertIsNone(classify('cipher', '', {'metadata': {}, 'answer': 'bad'}))

    def rows(self):
        return [{'source_index': i, 'task_name': 'a', 'status': 'quarantined' if i == 1 else 'eligible',
                 'proof_id': 'checked' if i == 1 else None} for i in (0, 1, 2)]

    def test_paired_scores_keep_unfixed_failures(self):
        result = dual_score(self.rows(), {0: 1, 1: 0, 2: 0})
        self.assertEqual(result['raw']['reward'], 1/3)
        self.assertEqual(result['repaired']['reward'], 1/2)
        self.assertFalse(result['mastery_claim'])

    def test_missing_outcomes_not_success(self):
        result = dual_score(self.rows(), {0: 1})
        self.assertIsNone(result['raw']['reward'])
        self.assertIsNone(result['repaired']['reward'])

    def test_empty_repaired_task_not_success(self):
        result = dual_score([self.rows()[1]], {1: 0})
        self.assertIsNone(result['repaired']['reward'])
        self.assertFalse(result['repaired']['complete'])

    def test_invalid_inputs(self):
        for rows, outcomes in [(self.rows()*2, {}), (self.rows(), {4: 1}), (self.rows(), {0: float('nan')}),
                               (self.rows(), {0: True}), (self.rows(), {0: 0.5})]:
            with self.assertRaises(ValueError): dual_score(rows, outcomes)
        rows = self.rows()
        rows[1]['proof_id'] = None
        with self.assertRaises(ValueError): dual_score(rows, {})


if __name__ == '__main__': unittest.main()
