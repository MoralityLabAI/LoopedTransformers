#!/usr/bin/env python3
"""Qualify the repository's tiny untrained looped decoder on the CPU.

Usage:
    python qualify_native.py --repo /path/to/LoopedTransformers --out native.json

This command imports an existing checkout and the installed PyTorch package.
It never downloads weights or loads a checkpoint. Its fixed token prompts are
public execution fixtures; their outputs are not benchmark measurements.
An external process wrapper must supply any required hard resource limits.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


DEFAULT_DEPTHS = (1, 2, 3, 4, 6)
PROMPTS = (
    (1, 7, 3, 9, 2, 5),
    (1, 4, 6, 2, 8, 5),
    (1, 9, 2, 4, 7, 5),
    (1, 6, 8, 3, 4, 5),
)
SOURCE_PATHS = (
    "research_gym/neural/looped_decoder.py",
    "research_gym/neural/schedule_executor.py",
    "lsa/topology.py",
    "lsa/canonical.py",
)
SCHEMA = "lbf21_ncri.native_untrained_qualification.v1"


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _tensor_bytes(value: Any, torch: Any) -> bytes:
    """Preserve native tensor bytes without requiring NumPy."""
    tensor = value.detach().cpu().contiguous().reshape(-1)
    return bytes(tensor.view(torch.uint8).tolist())


def _tensor_digest(value: Any, torch: Any) -> str:
    digest = hashlib.sha256()
    header = _canonical({"dtype": str(value.dtype), "shape": list(value.shape)})
    payload = _tensor_bytes(value, torch)
    digest.update(len(header).to_bytes(8, "big"))
    digest.update(header)
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)
    return digest.hexdigest()


def state_dict_digest(model: Any, torch: Any) -> str:
    """Hash every named state tensor, binding its shape, dtype and exact value."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        header = _canonical(
            {"name": name, "dtype": str(value.dtype), "shape": list(value.shape)}
        )
        payload = _tensor_bytes(value, torch)
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _git_head(repo: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def validate_arguments(repo: Path, depths: tuple[int, ...], max_seconds: float) -> Path:
    if not depths or any(type(depth) is not int or not 1 <= depth <= 64 for depth in depths):
        raise ValueError("depths must be integers from 1 to 64")
    if len(depths) != len(set(depths)):
        raise ValueError("depths must be unique")
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("max_seconds must be finite and positive")
    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f"LoopedTransformers checkout is absent: {repo}")
    missing = [path for path in SOURCE_PATHS if not (repo / path).is_file()]
    if missing:
        raise FileNotFoundError("required repository source is absent: " + ", ".join(missing))
    return repo


def qualify(
    repo: Path,
    depths: tuple[int, ...] = DEFAULT_DEPTHS,
    *,
    max_seconds: float = 30.0,
) -> dict[str, Any]:
    """Run one frozen random model twice per depth and retain public receipts."""
    started = time.monotonic()
    repo = validate_arguments(repo, depths, max_seconds)
    source_hashes = {
        path: hashlib.sha256((repo / path).read_bytes()).hexdigest()
        for path in SOURCE_PATHS
    }

    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError("PyTorch is unavailable; install it separately before qualification") from exc

    torch.set_num_threads(2)
    # The CLI runs in a fresh interpreter, before any parallel work is launched.
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    sys.path.insert(0, str(repo))
    try:
        module = importlib.import_module("research_gym.neural.looped_decoder")
    except ImportError as exc:
        raise RuntimeError(f"existing repository module could not be imported: {exc}") from exc
    loaded_path = Path(module.__file__).resolve()
    expected_path = (repo / SOURCE_PATHS[0]).resolve()
    if loaded_path != expected_path:
        raise RuntimeError("import resolved outside the supplied checkout")

    config = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_heads": 2,
        "physical_modules": 1,
        "expanded_visits": 1,
        "tying": "fully_tied",
        "parameter_visits": frozenset({0}),
        "retained_state_edges": frozenset(),
        "supervision_points": (0,),
        "alpha": 1.0,
        "beta": 1.0,
        "normalization": "pre",
        "carry_policy": "reset",
        "attention": "explicit",
    }
    model = module.LoopedDecoderLM(**config).cpu().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    tokens = torch.tensor(PROMPTS, dtype=torch.long, device="cpu")
    before = state_dict_digest(model, torch)
    rows: list[dict[str, Any]] = []

    def deadline() -> None:
        if time.monotonic() - started > max_seconds:
            raise TimeoutError("cooperative qualification deadline exceeded")

    for depth in depths:
        deadline()
        repetitions: list[dict[str, Any]] = []
        first_logits = None
        for repeat in range(2):
            trace: list[dict[str, Any]] = []

            def record_visit(_block: Any, _inputs: Any, output: Any) -> None:
                if not isinstance(output, torch.Tensor):
                    raise RuntimeError("native block returned a non-tensor state")
                trace.append(
                    {
                        "visit": len(trace) + 1,
                        "physical_module": 0,
                        "shape": list(output.shape),
                        "dtype": str(output.dtype),
                        "state_sha256": _tensor_digest(output, torch),
                    }
                )

            handle = model.blocks[0].register_forward_hook(record_visit)
            began = time.monotonic()
            try:
                with torch.inference_mode():
                    output = model(tokens, depth_visits=depth)
                    logits = output.logits[:, -1, :].detach().clone()
            finally:
                handle.remove()
            seconds = time.monotonic() - began
            deadline()
            if len(trace) != depth or len(output.visit_outputs) != depth:
                raise RuntimeError(f"native visit count differs from requested depth {depth}")
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError("native model produced nonfinite logits")
            if repeat == 0:
                first_logits = logits
            elif not torch.equal(first_logits, logits):
                raise RuntimeError(f"repeated CPU logits differ at depth {depth}")
            current = state_dict_digest(model, torch)
            if current != before:
                raise RuntimeError("model state changed during the depth sweep")
            repetitions.append(
                {
                    "repeat_index": repeat,
                    "observed_block_calls": len(trace),
                    "reported_visit_outputs": len(output.visit_outputs),
                    "logits_sha256": _tensor_digest(logits, torch),
                    "predicted_token_ids": logits.argmax(dim=-1).tolist(),
                    "wall_seconds": seconds,
                    "state_dict_sha256": current,
                    "visit_trace": trace,
                }
            )
        if repetitions[0]["visit_trace"] != repetitions[1]["visit_trace"]:
            raise RuntimeError(f"native visit traces differ at depth {depth}")
        rows.append({"depth": depth, "repetitions": repetitions, "bitwise_repeat_passed": True})

    after = state_dict_digest(model, torch)
    serialized_config = {
        key: sorted(value) if isinstance(value, frozenset) else value
        for key, value in config.items()
    }
    return {
        "schema_version": SCHEMA,
        "experiment_id": "LBF-21-NCRI",
        "evidence_class": "native_untrained_qualification",
        "verdict": "qualification_passed",
        "scientific_benchmark_result": False,
        "model_trained": False,
        "checkpoint_loaded": False,
        "model_downloads": 0,
        "network_calls": 0,
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "initialization_seed": 0,
        "tensor_byte_order": sys.byteorder,
        "repository_path": str(repo),
        "repository_head": _git_head(repo),
        "source_sha256": source_hashes,
        "configuration": serialized_config,
        "parameter_counts": model.parameter_breakdown(),
        "state_dict_sha256_before": before,
        "state_dict_sha256_after": after,
        "parameters_preserved": before == after,
        "prompt_kind": "public synthetic token fixtures without task labels",
        "prompt_token_ids": PROMPTS,
        "prompt_count": len(PROMPTS),
        "prompt_sha256": hashlib.sha256(_canonical(PROMPTS)).hexdigest(),
        "depths": depths,
        "repetitions_per_depth": 2,
        "model_forward_calls": 2 * len(depths),
        "total_observed_block_calls": 2 * sum(depths),
        "generated_answer_tokens": 0,
        "rows": rows,
        "cooperative_deadline_seconds": max_seconds,
        "hard_resource_limits": "supplied by the external process wrapper, if required",
        "wall_seconds": time.monotonic() - started,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="existing LoopedTransformers checkout")
    parser.add_argument("--out", type=Path, required=True, help="new JSON receipt; existing files are rejected")
    parser.add_argument("--depths", type=int, nargs="+", default=list(DEFAULT_DEPTHS))
    parser.add_argument("--max-seconds", type=float, default=30.0, help="cooperative deadline including imports")
    args = parser.parse_args()
    try:
        if args.out.exists():
            raise FileExistsError(f"output already exists: {args.out}")
        report = qualify(args.repo, tuple(args.depths), max_seconds=args.max_seconds)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        print(
            json.dumps(
                {
                    "verdict": report["verdict"],
                    "evidence_class": report["evidence_class"],
                    "depths": report["depths"],
                    "prompt_count": report["prompt_count"],
                    "parameters_preserved": report["parameters_preserved"],
                    "out": str(args.out.resolve()),
                },
                sort_keys=True,
            )
        )
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(
            json.dumps(
                {
                    "schema_version": SCHEMA,
                    "verdict": "qualification_failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "scientific_benchmark_result": False,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
