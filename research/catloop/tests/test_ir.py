"""Numerical correctness checks against independent torch and finite differences.

These test small development fixtures. Counts denote verification fixtures,
without an inference about task generalization or neural-model performance.
"""

from __future__ import annotations

import importlib.util
import json
import unittest

import numpy as np

from research.catloop.examples import (
    build_attention,
    build_step,
    build_unrolled,
    recurrent_feeds,
)
from research.catloop.ir import (
    Builder,
    Node,
    Program,
    TensorType,
    compile_reverse,
    evaluate,
    evaluate_with_tape,
    vjp,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class GraphTests(unittest.TestCase):
    def assertGradientClose(self, actual, expected, atol=2e-12, rtol=2e-11):
        self.assertEqual(set(actual), set(expected))
        for name in actual:
            with self.subTest(input=name):
                np.testing.assert_allclose(
                    actual[name], expected[name], atol=atol, rtol=rtol
                )

    def test_roundtrip_is_canonical_and_reverse_is_inspectable(self):
        program = build_unrolled(2, 3, 4)
        copy = Program.from_dict(json.loads(json.dumps(program.to_dict())))
        self.assertEqual(copy.sha256, program.sha256)
        plan = compile_reverse(copy)
        payload = json.loads(json.dumps(plan.to_dict()))
        self.assertEqual(payload["primal_sha256"], program.sha256)
        self.assertTrue(any(i["op"] == "add" for i in payload["instructions"]))
        self.assertEqual(set(payload["gradients"]), set(program.inputs))
        self.assertGreater(plan.tape_nbytes, 0)

    def test_shape_and_primitive_validation(self):
        invalid = [
            lambda: TensorType((0, 2)),
            lambda: TensorType((True, 2)),
            lambda: TensorType((2,), "int64"),
            lambda: Program(
                {"x": TensorType((2,))}, (Node("bad", "exp", ("x",)),), "bad"
            ),
            lambda: Program({"x": TensorType((2,))}, (Node("x", "tanh", ("x",)),), "x"),
            lambda: Program(
                {"x": TensorType((2,))}, (Node("z", "add", ("future", "x")),), "z"
            ),
        ]
        for construct in invalid:
            with self.assertRaises((TypeError, ValueError)):
                construct()
        b = Builder()
        x, y = b.input("x", (2, 3)), b.input("y", (4, 2))
        with self.assertRaises(ValueError):
            b.op("matmul", x, y)
        with self.assertRaises(ValueError):
            b.op("transpose", x, axes=(0, 0))
        with self.assertRaises(ValueError):
            b.op("sum", x, axis=(1, 1))
        with self.assertRaises(ValueError):
            b.op("softmax", x, axis=2)
        with self.assertRaises(ValueError):
            b.op("scale", x, factor=float("nan"))

    def test_strict_feed_and_seed_validation(self):
        p = build_step(2, 3)
        feeds = recurrent_feeds(2, 3)
        with self.assertRaises(ValueError):
            evaluate(p, {**feeds, "unregistered": np.zeros(())})
        with self.assertRaises(ValueError):
            evaluate(p, {**feeds, "h": np.zeros((3, 2))})
        with self.assertRaises(TypeError):
            evaluate(p, {**feeds, "h": feeds["h"].astype("float32")})
        with self.assertRaises(ValueError):
            evaluate(p, {**feeds, "b": np.array([0.0, float("nan"), 0.0])})
        with self.assertRaises(ValueError):
            vjp(p, feeds, np.ones((1, 3)))
        with self.assertRaises(TypeError):
            vjp(p, feeds, np.ones((2, 3), dtype="float32"))

    def test_no_mutation_and_snapshot_tape(self):
        p = build_step(2, 3)
        feeds = recurrent_feeds(2, 3)
        before = {k: v.copy() for k, v in feeds.items()}
        seed = np.ones((2, 3))
        output, tape = evaluate_with_tape(p, feeds)
        expected = vjp(p, feeds, seed)
        for key in feeds:
            np.testing.assert_array_equal(feeds[key], before[key])
        feeds["W"][:] = 100
        np.testing.assert_array_equal(output, evaluate(p, before))
        self.assertGradientClose(compile_reverse(p).run_with_tape(tape, seed), expected)
        with self.assertRaises(ValueError):
            compile_reverse(p).run_with_tape({}, seed)

    def test_directional_difference_joint_shared_parameters_and_masks(self):
        p = build_unrolled(2, 3, 5)
        feeds = recurrent_feeds(2, 3, 5, seed=56)
        rng = np.random.default_rng(30)
        seed = rng.normal(size=p.output_type.shape)
        direction = {k: rng.normal(size=v.shape) for k, v in feeds.items()}
        grads = vjp(p, feeds, seed)
        analytical = sum(float(np.sum(grads[k] * direction[k])) for k in feeds)
        epsilon = 1e-6
        plus = {k: v + epsilon * direction[k] for k, v in feeds.items()}
        minus = {k: v - epsilon * direction[k] for k, v in feeds.items()}
        finite = float(
            np.sum((evaluate(p, plus) - evaluate(p, minus)) * seed) / (2 * epsilon)
        )
        self.assertAlmostEqual(analytical, finite, delta=2e-8)

    def test_fanout_same_operand_accumulates_both_paths(self):
        b = Builder()
        x = b.input("x", (2, 3))
        square = b.op("multiply", x, x)
        y = b.op("add", square, square)
        p = b.finish(y)
        value = np.arange(6, dtype="float64").reshape(2, 3)
        gradient = vjp(p, {"x": value}, np.ones((2, 3)))["x"]
        np.testing.assert_array_equal(gradient, 4 * value)

    def test_zero_visit_and_unused_input(self):
        p = build_unrolled(2, 3, 0)
        feeds = recurrent_feeds(2, 3, 0)
        seed = np.arange(6, dtype="float64").reshape(2, 3)
        gradients = vjp(p, feeds, seed)
        np.testing.assert_array_equal(gradients["h"], seed)
        for key in ("x", "W", "b"):
            np.testing.assert_array_equal(gradients[key], np.zeros_like(feeds[key]))

    def test_broadcast_scalar_and_multiaxis_reduce(self):
        b = Builder()
        x, a, c = b.input("x", (2, 3, 4)), b.input("a", (1, 3, 1)), b.input("c", ())
        mul = b.op("multiply", x, a)
        add = b.op("add", mul, c)
        transposed = b.op("transpose", add, axes=(2, 0, 1))
        reduction = b.op("sum", transposed, axis=(0, 1), keepdims=False)
        p = b.finish(reduction)
        values = {
            "x": np.arange(24, dtype="float64").reshape(2, 3, 4),
            "a": np.array([[[2.0], [3.0], [4.0]]]),
            "c": np.array(0.5),
        }
        seed = np.array([1.0, 2.0, 3.0])
        grads = vjp(p, values, seed)
        np.testing.assert_allclose(
            grads["x"], np.broadcast_to(values["a"] * seed[None, :, None], (2, 3, 4))
        )
        np.testing.assert_allclose(
            grads["a"],
            values["x"].sum(axis=(0, 2), keepdims=True) * seed[None, :, None],
        )
        self.assertEqual(float(grads["c"]), 8 * seed.sum())

    def test_relu_scalar_sum_and_dtype(self):
        for dtype in ("float32", "float64"):
            b = Builder()
            x = b.input("x", (2, 3), dtype)
            relu = b.op("relu", x)
            reshaped = b.op("reshape", relu, shape=(6,))
            output = b.op("sum", reshaped)
            p = b.finish(output)
            value = np.array([[-2, 0, 1], [2, -4, 3]], dtype=dtype)
            seed = np.array(2.0, dtype=dtype)
            self.assertEqual(evaluate(p, {"x": value}).dtype, np.dtype(dtype))
            gradient = vjp(p, {"x": value}, seed)["x"]
            self.assertEqual(gradient.dtype, np.dtype(dtype))
            np.testing.assert_array_equal(gradient, 2 * (value > 0))

    @unittest.skipUnless(HAS_TORCH, "independent torch oracle unavailable")
    def test_recurrent_torch_parity_all_inputs(self):
        import torch

        torch.set_num_threads(1)
        for depth in (0, 1, 2, 7, 16):
            for dtype in ("float32", "float64"):
                with self.subTest(depth=depth, dtype=dtype):
                    p = build_unrolled(2, 4, depth, dtype)
                    feeds = recurrent_feeds(2, 4, depth, seed=97, dtype=dtype)
                    seed = np.random.default_rng(5).normal(size=(2, 4)).astype(dtype)
                    tensors = {
                        k: torch.tensor(v, requires_grad=True) for k, v in feeds.items()
                    }
                    h = tensors["h"]
                    for step in range(depth):
                        h = torch.tanh(
                            (h * tensors[f"mask_{step}"]) @ tensors["W"]
                            + tensors["x"]
                            + tensors["b"]
                        )
                    h.backward(torch.tensor(seed))
                    expected = {
                        k: np.zeros_like(feeds[k])
                        if tensor.grad is None
                        else tensor.grad.numpy()
                        for k, tensor in tensors.items()
                    }
                    tolerance = 3e-6 if dtype == "float32" else 3e-12
                    np.testing.assert_allclose(
                        evaluate(p, feeds),
                        h.detach().numpy(),
                        atol=tolerance,
                        rtol=tolerance,
                    )
                    self.assertGradientClose(
                        vjp(p, feeds, seed), expected, atol=tolerance, rtol=tolerance
                    )

    @unittest.skipUnless(HAS_TORCH, "independent torch oracle unavailable")
    def test_attention_torch_parity(self):
        import torch

        torch.set_num_threads(1)
        for nq, nk, width, value_width in ((2, 3, 4, 2), (5, 2, 3, 4), (1, 1, 2, 3)):
            with self.subTest(queries=nq, keys=nk, width=width):
                p = build_attention(nq, nk, width, value_width)
                rng = np.random.default_rng(9)
                feeds = {k: rng.normal(size=spec.shape) for k, spec in p.inputs.items()}
                seed = rng.normal(size=p.output_type.shape)
                tensors = {
                    k: torch.tensor(v, requires_grad=True) for k, v in feeds.items()
                }
                scores = (tensors["Q"] @ tensors["K"].T) / np.sqrt(width)
                out = torch.softmax(scores, dim=-1) @ tensors["V"]
                out.backward(torch.tensor(seed))
                np.testing.assert_allclose(
                    evaluate(p, feeds), out.detach().numpy(), atol=2e-12, rtol=2e-11
                )
                self.assertGradientClose(
                    vjp(p, feeds, seed), {k: v.grad.numpy() for k, v in tensors.items()}
                )

    @unittest.skipUnless(HAS_TORCH, "independent torch oracle unavailable")
    def test_softmax_axis_zero_and_keepdim_sum(self):
        import torch

        b = Builder()
        x = b.input("x", (2, 3))
        probability = b.op("softmax", x, axis=0)
        squared = b.op("multiply", probability, probability)
        result = b.op("sum", squared, axis=-1, keepdims=True)
        p = b.finish(result)
        value = np.array([[1000.0, -1000.0, 2.0], [999.0, -999.0, 0.0]])
        seed = np.array([[2.0], [3.0]])
        tensor = torch.tensor(value, requires_grad=True)
        probs = torch.softmax(tensor, dim=0)
        out = (probs * probs).sum(dim=-1, keepdim=True)
        out.backward(torch.tensor(seed))
        np.testing.assert_allclose(
            evaluate(p, {"x": value}), out.detach().numpy(), atol=2e-12
        )
        np.testing.assert_allclose(
            vjp(p, {"x": value}, seed)["x"], tensor.grad.numpy(), atol=2e-12
        )


if __name__ == "__main__":
    unittest.main()
