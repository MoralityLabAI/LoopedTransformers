import itertools
import unittest
from audit import find_witness, check_witness, enforced_givens


class CertificateTests(unittest.TestCase):
    def test_fixed_contradiction(self):
        constraints = [((0, 0), (0, 1), '<')]
        givens = {(0, 0): 2, (0, 1): 1}
        witness = find_witness(2, constraints, givens)
        self.assertTrue(check_witness(2, constraints, givens, witness))

    def test_domain_path(self):
        constraints = [((0, 0), (0, 1), '<'), ((0, 1), (1, 1), '<')]
        self.assertTrue(check_witness(2, constraints, {}, find_witness(2, constraints, {})))

    def test_cycle(self):
        constraints = [((0, 0), (0, 1), '<'), ((0, 1), (0, 0), '<')]
        self.assertTrue(check_witness(2, constraints, {}, find_witness(2, constraints, {})))

    def test_invalid_certificate(self):
        self.assertFalse(check_witness(2, [], {}, {'kind': 'strict_cycle', 'path': [[0, 0], [0, 0]]}))
        self.assertFalse(check_witness(2, [((0, 0), (0, 1), '<')], {},
                                       {'kind': 'strict_path_exceeds_bounds', 'path': [[0, 0], [0, 1]]}))

    def test_verifier_grid_line_behavior(self):
        # Complete rows terminate the pinned verifier's grid collection; do not over-enforce givens.
        text = 'Current puzzle:\n1 X\n2 1\nInequality constraints:'
        self.assertEqual(enforced_givens(text, [(0, 0), (0, 1), (1, 0)]), {(0, 0): 1})

    def test_exhaustive_small_soundness(self):
        vertices = [(0, 0), (0, 1), (1, 0)]
        possible = [(a, b, '<') for a in vertices for b in vertices if a != b]
        for selected in itertools.product([0, 1], repeat=len(possible)):
            constraints = [edge for edge, keep in zip(possible, selected) if keep]
            witness = find_witness(2, constraints, {})
            if witness:
                self.assertTrue(check_witness(2, constraints, {}, witness))
                for values in itertools.product([1, 2], repeat=3):
                    assignment = dict(zip(vertices, values))
                    self.assertFalse(all(assignment[a] < assignment[b] for a, b, _ in constraints))


if __name__ == '__main__': unittest.main()
