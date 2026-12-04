"""Independent numerical oracles for replay and tiled attention.

The fixtures exercise finite implementations and numerical tolerances. Their
purpose is software correctness, with no statistical claim about model quality.
"""

from __future__ import annotations

import importlib.util
import math
import unittest

import numpy as np

from research.catloop.attention import attention_backward, attention_forward
from research.catloop.checkpoint import loop_vjp
from research.catloop.examples import recurrent_feeds

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "independent torch oracle unavailable")
class IntegrationTests(unittest.TestCase):
    def test_replay_strategies_against_torch_with_explicit_noise(self):
        import torch

        torch.set_num_threads(1)
        seen = set()
        for dtype in ("float32", "float64"):
            for depth in (1, 2, 4, 19):
                feeds = {
                    k: v
                    for k, v in recurrent_feeds(3, 5, seed=51, dtype=dtype).items()
                    if k != "mask"
                }
                pristine = {k: v.copy() for k, v in feeds.items()}
                cotangent = np.random.default_rng(29).normal(size=(3, 5)).astype(dtype)
                tensors = {
                    k: torch.tensor(v, requires_grad=True) for k, v in feeds.items()
                }
                current = tensors["h"]
                for visit in range(depth):
                    generator = np.random.Generator(
                        np.random.PCG64(np.random.SeedSequence([123, visit, 0xCA7100]))
                    )
                    mask = (generator.binomial(1, 0.65, (3, 5)) / 0.65).astype(dtype)
                    current = torch.tanh(
                        (current * torch.tensor(mask)) @ tensors["W"]
                        + tensors["x"]
                        + tensors["b"]
                    )
                current.backward(torch.tensor(cotangent))
                expected = {k: t.grad.numpy() for k, t in tensors.items()}
                tol = 8e-6 if dtype == "float32" else 4e-12
                slots_to_check = {min(depth, 2), min(depth, 9), depth}
                for slots in sorted(slots_to_check):
                    with self.subTest(dtype=dtype, depth=depth, slots=slots):
                        output, gradients, receipt = loop_vjp(
                            feeds,
                            depth,
                            cotangent,
                            budget_bytes=slots * feeds["h"].nbytes,
                            seed=123,
                            keep_probability=0.65,
                        )
                        seen.add(receipt["strategy"])
                        np.testing.assert_allclose(
                            output, current.detach().numpy(), rtol=tol, atol=tol
                        )
                        for name in feeds:
                            np.testing.assert_allclose(
                                gradients[name], expected[name], rtol=tol, atol=tol
                            )
                            np.testing.assert_array_equal(feeds[name], pristine[name])
                        self.assertEqual(receipt["initial_forward_calls"], depth)
                        self.assertEqual(receipt["vjp_primal_calls"], depth)
                        self.assertEqual(receipt["reverse_calls"], depth)
                        self.assertEqual(
                            receipt["total_primal_calls"],
                            2 * depth + receipt["replay_forward_calls"],
                        )
                        self.assertLessEqual(
                            receipt["observed_peak_retained_state_slots"], slots
                        )
        self.assertEqual(seen, {"prefix", "segments", "full"})

    def test_larger_nondivisible_attention_against_torch(self):
        import torch

        torch.set_num_threads(1)
        nq, nk, width, value_width = 129, 193, 17, 19
        for dtype in ("float32", "float64"):
            rng = np.random.default_rng(307)
            q = (3 * rng.normal(size=(nq, width))).astype(dtype)
            k = (3 * rng.normal(size=(nk, width))).astype(dtype)
            v = rng.normal(size=(nk, value_width)).astype(dtype)
            seed = rng.normal(size=(nq, value_width)).astype(dtype)
            tq, tk, tv = [torch.tensor(a, requires_grad=True) for a in (q, k, v)]
            expected = torch.softmax((tq @ tk.T) / math.sqrt(width), dim=-1) @ tv
            expected.backward(torch.tensor(seed))
            expected_grads = {
                "Q": tq.grad.numpy(),
                "K": tk.grad.numpy(),
                "V": tv.grad.numpy(),
            }
            tol = 7e-5 if dtype == "float32" else 8e-12
            for query_tile, key_tile in ((31, 37), (7, 29)):
                with self.subTest(
                    dtype=dtype, query_tile=query_tile, key_tile=key_tile
                ):
                    tape = attention_forward(
                        q, k, v, query_tile=query_tile, key_tile=key_tile
                    )
                    np.testing.assert_allclose(
                        tape.output, expected.detach().numpy(), rtol=tol, atol=tol
                    )
                    for name, result in attention_backward(tape, seed).items():
                        np.testing.assert_allclose(
                            result, expected_grads[name], rtol=tol, atol=tol
                        )
                    self.assertIsNone(tape.probabilities)
                    self.assertEqual(
                        tape.largest_score_block_elements, query_tile * key_tile
                    )
                    arrays = [
                        x for x in vars(tape).values() if isinstance(x, np.ndarray)
                    ]
                    self.assertEqual(tape.nbytes, sum(a.nbytes for a in arrays))
                    self.assertEqual(
                        len({a.__array_interface__["data"][0] for a in arrays}),
                        len(arrays),
                    )
                    for a in arrays:
                        self.assertFalse(a.flags.writeable)

    def test_tiled_attention_joint_directional_difference(self):
        rng = np.random.default_rng(41)
        values = {
            "Q": rng.normal(size=(13, 7)),
            "K": rng.normal(size=(21, 7)),
            "V": rng.normal(size=(21, 5)),
        }
        direction = {k: rng.normal(size=v.shape) for k, v in values.items()}
        cotangent = rng.normal(size=(13, 5))

        def run(feeds):
            return attention_forward(
                feeds["Q"], feeds["K"], feeds["V"], query_tile=4, key_tile=6
            )

        gradients = attention_backward(run(values), cotangent)
        expected = sum(float((gradients[k] * direction[k]).sum()) for k in values)
        epsilon = 1e-6
        plus = run({k: v + epsilon * direction[k] for k, v in values.items()}).output
        minus = run({k: v - epsilon * direction[k] for k, v in values.items()}).output
        measured = float(((plus - minus) * cotangent).sum() / (2 * epsilon))
        self.assertAlmostEqual(measured, expected, delta=3e-8)


if __name__ == "__main__":
    unittest.main()
