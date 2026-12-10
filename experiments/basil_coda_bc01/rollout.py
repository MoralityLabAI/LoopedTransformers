"""One-block CPU ancestral rollouts for the BC01 Basil coda study.

The posterior, categorical draw, x0 distribution, and top-p filter are loaded
verbatim by AST from the pinned Rhine-AI-Lab/basil ``samplers.py``. Only those
four pure functions execute; the upstream CUDA/Triton engine is never imported.
Upstream attribution:
https://github.com/Rhine-AI-Lab/basil/blob/e3a743a21e294576e3daacb8799cbf51a4f2185c/src/basil_infer/samplers.py

At temperature zero, the official x0 distribution is a one-hot argmax.
Intermediate posterior draws still contain randomness. The final draw defaults
to greedy, matching ``generate_ancestral``. A saved final trace describes the
input to that final draw, rather than a fresh forward call on its output.

Every initial block position is uniform token noise independent of any answer.
The function accepts no gold labels. The prefix is supplied by the caller and
must contain only prompt text plus any fixed, gold-free output-format prefill.
All RNG streams are call-local and indexed by step, enabling matched draws
across counterfactual prompts and coda depths at a common seed.

For coda_keep=k, the logits and next-step loophole signal use states[k]. Later
coda blocks cannot alter the earlier cached prompt keys, so retaining the full
prefill cache leaves the selected prefix computation unchanged. Instrumentation
still executes every coda block on each call. Its wall time does not benchmark
the runtime of a deployed shortened coda.
"""

from __future__ import annotations

import ast
import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import torch
import torch.nn.functional as F

UPSTREAM_REVISION = "e3a743a21e294576e3daacb8799cbf51a4f2185c"
SAMPLER_SHA256 = "7f2b9f4662f7c9df6f8d7b46de59828a834797a80feebaed4b02093ccc304a10"
_FUNCTIONS = (
    "sample_categorical",
    "x0_distribution",
    "top_p_filter",
    "sample_uniform_posterior",
)


@lru_cache(maxsize=4)
def load_sampler_functions(upstream_dir: str | Path) -> SimpleNamespace:
    """Load the four official pure functions after checking the source hash."""
    path = Path(upstream_dir).resolve() / "src" / "basil_infer" / "samplers.py"
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != SAMPLER_SHA256:
        raise ValueError(f"Sampler source hash mismatch: expected {SAMPLER_SHA256}, got {actual}")
    parsed = ast.parse(raw.decode("utf-8"), filename=str(path))
    nodes = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in _FUNCTIONS]
    if {node.name for node in nodes} != set(_FUNCTIONS) or len(nodes) != len(_FUNCTIONS):
        raise RuntimeError("Pinned sampler did not contain each required pure function exactly once")
    isolated = ast.Module(body=nodes, type_ignores=[])
    namespace: dict[str, Any] = {"torch": torch, "F": F}
    exec(compile(isolated, str(path), "exec"), namespace)
    provenance = {
        "upstream_revision": UPSTREAM_REVISION,
        "source_path": "src/basil_infer/samplers.py",
        "source_sha256": actual,
        "functions": list(_FUNCTIONS),
        "loading": "AST extraction of exact upstream functions; CUDA imports excluded",
    }
    return SimpleNamespace(**{name: namespace[name] for name in _FUNCTIONS}, provenance=provenance)


@dataclass
class RolloutResult:
    token_ids: list[int]
    initial_token_ids: list[int]
    step_records: list[dict[str, Any]]
    final_trace: Any
    traces: tuple[Any, ...]
    sampler_provenance: dict[str, Any]


def _seed(seed: int, offset: int) -> int:
    return (int(seed) + offset) % (2**63 - 1)


@torch.inference_mode()
def rollout(
    m: Any,
    prompt_ids: Sequence[int],
    *,
    seed: int,
    steps: int = 4,
    coda_keep: int = 7,
    loops: int = 4,
    temperature: float = 0.0,
    top_p: float = 1.0,
    greedy_final: bool = True,
    return_traces: bool = False,
) -> RolloutResult:
    """Generate one complete 32-token block through ``BasilCPU``.

    The return includes all sampled token IDs and JSON-compatible step records.
    ``final_trace`` always retains the last forward trace for local patching.
    ``traces`` contains every forward trace only when return_traces=True.
    Core noise uses seed+2+2*step; posterior draws use seed+3+2*step. Initial
    token noise uses seed and clean-prefix prefill uses seed+1. Seeds are
    reduced modulo 2**63-1. No global RNG state escapes the call.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not isinstance(coda_keep, int) or not 0 <= coda_keep <= 7:
        raise ValueError("coda_keep must be an integer in 0..7")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError("temperature must be finite and nonnegative")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    if m.block_size != 32:
        raise ValueError("BC01 expects the released 32-token Basil block size")
    sampler = load_sampler_functions(m.upstream_dir)
    cache = m.prefill(prompt_ids, seed=_seed(seed, 1), loops=loops)
    generator = torch.Generator(device="cpu").manual_seed(_seed(seed, 0))
    xt = torch.randint(0, m.vocab_size, (1, m.block_size), generator=generator)
    initial_ids = xt[0].tolist()
    ts = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32, device="cpu")
    use_f64 = bool(m.cfg.sampling_use_float64)
    latent = None
    records: list[dict[str, Any]] = []
    traces: list[Any] = []
    final_trace = None

    for step in range(steps):
        alpha_t = m.model.noise.alpha_t(ts[step]).reshape(1, 1)
        alpha_s = m.model.noise.alpha_t(ts[step + 1]).reshape(1, 1)
        core_seed = _seed(seed, 2 + 2 * step)
        posterior_seed = _seed(seed, 3 + 2 * step)
        input_ids = xt[0].tolist()
        trace = m.trace(xt, cache, alpha=float(alpha_t.item()), seed=core_seed,
                        latent=latent, loops=loops)
        logits = m.readout(trace, stage=coda_keep, positions=None)
        probs = sampler.top_p_filter(sampler.x0_distribution(logits, temperature), top_p)
        if use_f64:
            probs = probs.to(torch.float64)
        if not torch.isfinite(probs).all() or not (probs >= 0).all():
            raise RuntimeError("Sampler received an invalid probability distribution")
        final_greedy = bool(greedy_final and step == steps - 1)
        if final_greedy:
            drawn = probs.argmax(dim=-1)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(posterior_seed)
                drawn = sampler.sample_uniform_posterior(probs, xt, alpha_s, alpha_t, m.vocab_size)
        xt = drawn
        latent = trace.states[coda_keep] if m.cfg.loophole else None
        records.append({
            "step": step,
            "t": float(ts[step]),
            "alpha_t": float(alpha_t.item()),
            "alpha_s": float(alpha_s.item()),
            "input_token_ids": input_ids,
            "predicted_x0_token_ids": probs.argmax(dim=-1)[0].tolist(),
            "output_token_ids": xt[0].tolist(),
            "core_seed": core_seed,
            "posterior_seed": None if final_greedy else posterior_seed,
            "draw": "greedy_final" if final_greedy else "official_uniform_posterior",
            "coda_keep": coda_keep,
            "loophole_source_stage": coda_keep if m.cfg.loophole else None,
        })
        if return_traces:
            traces.append(trace)
        final_trace = trace

    provenance = dict(sampler.provenance)
    provenance.update({
        "temperature": float(temperature),
        "top_p": float(top_p),
        "sampling_use_float64": use_f64,
        "steps": steps,
        "greedy_final": bool(greedy_final),
        "initial_noise_seed": _seed(seed, 0),
        "prefill_seed": _seed(seed, 1),
        "all_initial_block_positions_uniform": True,
        "executed_coda_blocks_per_step": 7,
        "readout_and_feedback_coda_blocks": coda_keep,
        "runtime_interpretation": "instrumented full execution; no shortened-coda speed claim",
    })
    return RolloutResult(xt[0].tolist(), initial_ids, records, final_trace,
                         tuple(traces), provenance)


@torch.inference_mode()
def sampler_self_check(upstream_dir: str | Path) -> dict[str, Any]:
    """Check exact function loading and posterior draws on normalized toy laws.

    The probability vectors describe a three-category synthetic distribution.
    They contain no model answers. A fixed Monte Carlo check compares observed
    posterior draws with the mixture probabilities in the official formula.
    """
    sampler = load_sampler_functions(upstream_dir)
    logits = torch.tensor([[0.3, -0.5, 0.9], [1.0, 2.0, -1.0]], dtype=torch.float64)
    p0 = sampler.x0_distribution(logits, 0.0)
    p1 = sampler.x0_distribution(logits, 1.0)
    assert torch.equal(p0.sum(-1), torch.ones(2, dtype=torch.float64))
    assert torch.equal(p0.argmax(-1), logits.argmax(-1))
    assert torch.equal(p1, torch.softmax(logits, dim=-1))
    filtered = sampler.top_p_filter(p1, 0.8)
    assert torch.allclose(filtered.sum(-1), torch.ones(2, dtype=torch.float64))

    draws = 32768
    base_probs = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    probs = base_probs.unsqueeze(0).expand(draws, -1)
    xt = torch.ones(draws, dtype=torch.long)
    a_t = torch.tensor(0.2, dtype=torch.float64)
    a_s = torch.tensor(0.65, dtype=torch.float64)
    global_state = torch.random.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(88101)
        same_time = sampler.sample_uniform_posterior(probs, xt, a_t, a_t, 3)
        sampled = sampler.sample_uniform_posterior(probs, xt, a_s, a_t, 3)
    assert torch.equal(global_state, torch.random.get_rng_state())
    assert torch.equal(same_time, xt)
    denominator = a_t * 3 * base_probs[1] + (1 - a_t)
    a_ts = a_t / a_s
    uniform_mass = (1 - a_ts) * (1 - a_s) / denominator
    keep_mass = (a_t * 3 * base_probs[1] + a_ts - a_t) / denominator
    expected = uniform_mass / 3 + (1 - uniform_mass - keep_mass) * base_probs
    expected[1] += keep_mass
    observed = torch.bincount(sampled, minlength=3).to(torch.float64) / draws
    error = float((expected - observed).abs().max())
    assert torch.allclose(expected.sum(), torch.tensor(1.0, dtype=torch.float64))
    assert error < 0.015, (expected.tolist(), observed.tolist())
    return {
        "passed": True,
        "sampler_provenance": sampler.provenance,
        "temperature_zero_is_one_hot": True,
        "temperature_one_matches_softmax": True,
        "top_p_normalized": True,
        "same_time_posterior_preserves_xt": True,
        "global_rng_restored": True,
        "posterior_draws": draws,
        "posterior_expected": expected.tolist(),
        "posterior_observed": observed.tolist(),
        "posterior_max_abs_error": error,
        "posterior_check_tolerance": 0.015,
    }
