import unittest

import numpy as np

from research.catloop.attention import attention_backward, attention_forward
from research.catloop.examples import build_attention
from research.catloop.ir import evaluate, vjp


class AttentionTests(unittest.TestCase):
    def test_tiles_match_compiler_for_nondivisible_shapes(self):
        rng = np.random.default_rng(131)
        for dtype in ("float64", "float32"):
            feeds = {
                k: rng.normal(size=s).astype(dtype)
                for k, s in (("Q", (17, 5)), ("K", (23, 5)), ("V", (23, 7)))
            }
            cotangent = rng.normal(size=(17, 7)).astype(dtype)
            graph = build_attention(17, 23, 5, 7, dtype=dtype)
            expected = evaluate(graph, feeds)
            expected_grads = vjp(graph, feeds, cotangent)
            tol = 2e-12 if dtype == "float64" else 4e-6
            dense = attention_forward(feeds["Q"], feeds["K"], feeds["V"])
            for qtile, ktile in ((1, 1), (4, 6), (19, 29)):
                tape = attention_forward(
                    feeds["Q"], feeds["K"], feeds["V"], query_tile=qtile, key_tile=ktile
                )
                np.testing.assert_allclose(tape.output, expected, atol=tol, rtol=tol)
                for name, grad in attention_backward(tape, cotangent).items():
                    np.testing.assert_allclose(
                        grad, expected_grads[name], atol=tol, rtol=tol
                    )
                self.assertEqual(
                    dense.nbytes - tape.nbytes, 17 * 23 * np.dtype(dtype).itemsize
                )
                self.assertIsNone(tape.probabilities)

    def test_large_scores_stay_stable_and_invalid_shapes_fail(self):
        q = np.array([[1000.0, -1000.0], [-1000.0, 1000.0]])
        k, v = q.copy(), np.eye(2)
        tape = attention_forward(q, k, v, query_tile=1, key_tile=1)
        np.testing.assert_array_equal(tape.output, np.eye(2))
        for g in attention_backward(tape, np.ones((2, 2))).values():
            self.assertTrue(np.isfinite(g).all())
        with self.assertRaises(ValueError):
            attention_forward(q, k, v, query_tile=0, key_tile=1)
        with self.assertRaises(ValueError):
            attention_forward(q, k[:, :1], v)


if __name__ == "__main__":
    unittest.main()
