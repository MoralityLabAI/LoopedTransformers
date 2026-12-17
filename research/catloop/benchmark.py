"""CPU reproduction of shared-loop checkpoint and tiled-attention parity."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

from .attention import attention_backward, attention_forward
from .checkpoint import loop_vjp, mask_for_visit
from .examples import build_step, recurrent_feeds
from .ir import compile_reverse


def _check(actual: np.ndarray, reference: np.ndarray, dtype: str) -> float:
    tolerance = 8e-5 if dtype == "float32" else 3e-11
    np.testing.assert_allclose(actual, reference, rtol=tolerance, atol=tolerance)
    return float(np.max(np.abs(actual - reference)))


def benchmark() -> dict:
    import torch

    torch.set_num_threads(1)
    rows = []
    config = {
        "depths": [16, 64, 128],
        "dtypes": ["float64", "float32"],
        "batch": 4,
        "width": 32,
        "keep_probability": 0.8,
        "attention_queries": 257,
        "attention_keys": 513,
        "attention_width": 32,
        "attention_value_width": 24,
        "attention_tiles": [32, 64],
    }
    for dtype in config["dtypes"]:
        feeds = {
            k: v
            for k, v in recurrent_feeds(4, 32, seed=20261204, dtype=dtype).items()
            if k != "mask"
        }
        seed = np.random.default_rng(83).normal(size=(4, 32)).astype(dtype)
        for depth in config["depths"]:
            tensors = {
                k: torch.tensor(v.copy(), requires_grad=True) for k, v in feeds.items()
            }
            state = tensors["h"]
            for t in range(depth):
                mask = torch.tensor(mask_for_visit((4, 32), 123, t, 0.8, dtype))
                state = torch.tanh(
                    (state * mask) @ tensors["W"] + tensors["x"] + tensors["b"]
                )
            (state * torch.tensor(seed)).sum().backward()
            reference_output = state.detach().numpy()
            reference_grads = {k: t.grad.detach().numpy() for k, t in tensors.items()}
            slot_budgets = [
                ("full", depth),
                ("budgeted", int(np.ceil(2 * np.sqrt(depth)))),
            ]
            if depth == 16:
                slot_budgets.append(("prefix", 2))
            for label, slots in slot_budgets:
                output, grads, receipt = loop_vjp(
                    feeds,
                    depth,
                    seed,
                    budget_bytes=slots * feeds["h"].nbytes,
                    seed=123,
                    keep_probability=0.8,
                )
                output_error = _check(output, reference_output, dtype)
                gradient_errors = {
                    k: _check(grads[k], reference_grads[k], dtype) for k in feeds
                }
                rows.append(
                    {
                        "label": label,
                        "dtype": dtype,
                        "depth": depth,
                        "batch": 4,
                        "width": 32,
                        "output_max_absolute_error": output_error,
                        "gradient_max_absolute_error": gradient_errors,
                        "parity_passed": True,
                        **receipt,
                    }
                )
    attention_rows = []
    rng = np.random.default_rng(181)
    for dtype in config["dtypes"]:
        arrays = {
            k: rng.normal(size=shape).astype(dtype)
            for k, shape in (("Q", (257, 32)), ("K", (513, 32)), ("V", (513, 24)))
        }
        cotangent = rng.normal(size=(257, 24)).astype(dtype)
        tensors = {
            k: torch.tensor(v.copy(), requires_grad=True) for k, v in arrays.items()
        }
        value = (
            torch.softmax(tensors["Q"] @ tensors["K"].T / np.sqrt(32), dim=-1)
            @ tensors["V"]
        )
        (value * torch.tensor(cotangent)).sum().backward()
        for label in ("dense", "tiled_recompute"):
            started = time.perf_counter()
            tape = (
                attention_forward(arrays["Q"], arrays["K"], arrays["V"])
                if label == "dense"
                else attention_forward(
                    arrays["Q"], arrays["K"], arrays["V"], query_tile=32, key_tile=64
                )
            )
            grads = attention_backward(tape, cotangent)
            attention_rows.append(
                {
                    "label": label,
                    "dtype": dtype,
                    "persistent_tape_bytes_including_inputs_output": tape.nbytes,
                    "saved_quadratic_elements": 0
                    if tape.probabilities is None
                    else tape.probabilities.size,
                    "largest_score_block_elements": tape.largest_score_block_elements,
                    "output_max_absolute_error": _check(
                        tape.output, value.detach().numpy(), dtype
                    ),
                    "gradient_max_absolute_error": {
                        k: _check(grads[k], tensors[k].grad.detach().numpy(), dtype)
                        for k in arrays
                    },
                    "wall_seconds": time.perf_counter() - started,
                    "timing_scope": "forward_and_backward",
                    "parity_passed": True,
                }
            )
    source_dir = Path(__file__).parent
    return {
        "schema": "catloop.cpu_benchmark.v1",
        "configuration": config,
        "evidence_class": "numerical_development_reproduction",
        "loop_rows": rows,
        "attention_rows": attention_rows,
        "source_sha256": {
            str(p.relative_to(source_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source_dir.rglob("*.py"))
        },
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
            "device": "cpu",
            "peak_runner_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        "scope": "Retained-state budget and tensor tape bytes; score blocks are separate from total RSS.",
        "speedup_claim": False,
        "gpu_measurement": False,
        "llm_calls": 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != "1":
            parser.error(f"run with {name}=1 to keep the CPU budget reproducible")
    resource.setrlimit(resource.RLIMIT_AS, (6 * 1024**3, 6 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    args.out.mkdir(parents=True, exist_ok=False)
    result = benchmark()
    (args.out / "benchmark.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    step = build_step(4, 32)
    (args.out / "step_forward.json").write_text(
        json.dumps(step.to_dict(), indent=2, sort_keys=True) + "\n"
    )
    (args.out / "step_reverse.json").write_text(
        json.dumps(compile_reverse(step).to_dict(), indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "loop_cases": len(result["loop_rows"]),
                "attention_cases": len(result["attention_rows"]),
                "all_parity_passed": True,
                "runtime": result["runtime"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
