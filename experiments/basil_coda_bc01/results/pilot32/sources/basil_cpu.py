"""CPU instrumentation of the pinned, unmodified Basil DuoDiT backbone.

This module imports the upstream Python model without importing its CUDA/Triton
engines. All transformer blocks, attention, input writes, time conditioning and
normalization come from the upstream implementation. Coda interventions apply
to the current noisy block while retaining the original clean-prefix KV cache.
They therefore measure local computational effects, not a deployed compressed
model's end-to-end quality or speed.

``BlockTrace.states[k]`` is the raw state after k coda blocks, with k=0 denoting
the last core output. A readout always applies the checkpoint's time-conditioned
final normalization before its vocabulary projection.
"""
from __future__ import annotations

import hashlib
import importlib
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F


@dataclass
class PrefixCache:
    """Clean-prefix keys indexed by executed step, including repeated core steps."""

    slots: list[tuple[torch.Tensor, torch.Tensor]]
    length: int
    loops: int
    token_ids: tuple[int, ...]
    seed: int


@dataclass
class BlockTrace:
    """One noisy-block forward pass with all coda boundaries preserved."""

    states: tuple[torch.Tensor, ...]
    output: torch.Tensor
    cond: torch.Tensor
    positions: torch.Tensor
    rotary: tuple[torch.Tensor, torch.Tensor]
    cache: PrefixCache
    alpha: float
    seed: int
    loops: int
    xt: torch.Tensor
    input_latent: torch.Tensor | None

    @property
    def latent(self) -> torch.Tensor:
        """The upstream loophole signal, before final normalization."""
        return self.states[-1]


def _load_source(upstream_dir: str | Path) -> Any:
    source = Path(upstream_dir).resolve() / "src" / "basil_infer"
    if not (source / "model.py").is_file():
        raise FileNotFoundError(f"Basil source missing: {source / 'model.py'}")
    # A private namespace preserves relative imports and skips __init__.py,
    # whose eager engine imports require Triton and CUDA.
    name = "_bc01_basil_" + hashlib.sha256(str(source).encode()).hexdigest()[:12]
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(source)]
        package.__package__ = name
        sys.modules[name] = package
    return importlib.import_module(f"{name}.model")


class BasilCPU:
    """Frozen Basil weights, instrumented with native PyTorch CPU operations."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        upstream_dir: str | Path,
        *,
        threads: int = 8,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from safetensors.torch import load_file

        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.upstream_dir = Path(upstream_dir).resolve()
        self.source = _load_source(self.upstream_dir)
        self.cfg = self.source.BasilConfig.from_json(self.checkpoint_dir / "config.json")
        self.config = self.cfg
        if self.cfg.loop_layers != [2, 3, 4, 5, 6] or self.cfg.n_layers != 14:
            raise ValueError("BC01 requires Basil's 2 + 5r + 7 layer layout")
        self.tokenizer = self.source.ChatTokenizer(
            str(self.checkpoint_dir / "tokenizer"), self.cfg.special_tokens
        )
        # Meta construction avoids allocating a temporary 4 GB FP32 model.
        with torch.device("meta"):
            self.model = self.source.BasilModel(self.cfg)
        weights = load_file(str(self.checkpoint_dir / "model.safetensors"), device="cpu")
        self.model.load_state_dict(weights, strict=True, assign=True)
        del weights
        # Preserve the dtype conversion order of load_basil_checkpoint.
        self.model.to(device="cpu", dtype=dtype)
        self.bb = self.model.backbone
        self.backbone = self.bb
        self.bb.rotary_emb.inv_freq.data = self.bb.rotary_emb.inv_freq.data.float()
        self.model.eval()
        self.model.requires_grad_(False)
        self.dtype = dtype
        self.block_size = self.cfg.block_size
        self.vocab_size = self.cfg.vocab_size
        self.pad_id = self.cfg.pad_token_id
        self.parameter_count = sum(p.numel() for p in self.model.parameters())

    def source_hashes(self) -> dict[str, str]:
        files = ("dit.py", "model.py", "formatting.py")
        folder = self.upstream_dir / "src" / "basil_infer"
        return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in files}

    def prompt_ids(
        self, prompt: str, *, think: bool = False, answer_prefix: str = ""
    ) -> list[int]:
        """Build the chat prefix, then left-pad its complete contents to a block.

        ``answer_prefix`` is task-independent assistant text, such as ``The
        answer is ``. It enters after the empty think block and before padding.
        The caller is responsible for excluding the fixture's answer from it.
        """
        context = self.tokenizer.prompt_ids(prompt)
        block = self.block_size if self.cfg.align_prompt_to_block else None
        if answer_prefix:
            if not think:
                context += self.tokenizer.no_think_prefill()
            context += self.tokenizer.encode_text(answer_prefix)
            if block:
                context = [self.pad_id] * (-len(context) % block) + context
            return context
        return self.tokenizer.generation_prompt(context, think, block)

    def _conditioning(self, sigma: float, batch: int, length: int) -> torch.Tensor:
        time = torch.full((batch, 1), float(sigma), dtype=torch.float32)
        return self.bb.conditioning(time).expand(batch, length, -1)

    @torch.inference_mode()
    def prefill(
        self, token_ids: Sequence[int], *, seed: int = 0, loops: int = 4
    ) -> PrefixCache:
        ids = tuple(int(i) for i in token_ids)
        if not ids or len(ids) % self.block_size:
            raise ValueError("Clean prefix must be a nonempty multiple of block_size")
        if loops < 1:
            raise ValueError("loops must be positive")
        x0 = torch.tensor([ids], dtype=torch.long)
        positions = torch.arange(len(ids), dtype=torch.long).unsqueeze(0)
        if self.cfg.causal_x0:
            mask = positions[0, :, None] >= positions[0, None, :]
        else:
            blocks = positions[0] // self.block_size
            mask = blocks[:, None] >= blocks[None, :]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            hidden = self.bb.tok_embeddings(x0)
            _, kvs = self.bb(
                hidden,
                positions,
                self._conditioning(0.0, 1, len(ids)),
                mask[None, None],
                collect_kvs=True,
                n_loops=loops,
            )
        return PrefixCache(kvs, len(ids), loops, ids, int(seed))

    def _prepare_block(
        self,
        xt_block: torch.Tensor | Sequence[int],
        cache: PrefixCache,
        alpha: float,
        latent: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xt = torch.as_tensor(xt_block, dtype=torch.long, device="cpu")
        if xt.ndim == 1:
            xt = xt.unsqueeze(0)
        if xt.shape != (1, self.block_size):
            raise ValueError(f"BC01 expects one {self.block_size}-token block; got {tuple(xt.shape)}")
        if not 0.0 < float(alpha) <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        hidden = self.bb.tok_embeddings(xt)
        if latent is not None:
            if latent.shape != hidden.shape:
                raise ValueError("Loophole latent must match the block's hidden shape")
            hidden = self.bb.add_latent(hidden, latent)
        positions = torch.arange(cache.length, cache.length + self.block_size).unsqueeze(0)
        # Use torch.log in FP32, matching the upstream block_hidden boundary.
        sigma = float(-torch.log(torch.tensor(float(alpha), dtype=torch.float32)))
        raw_cond = self._conditioning(sigma, 1, self.block_size)
        return xt, hidden, positions, raw_cond

    def _noisy_mask(self, cache: PrefixCache) -> torch.Tensor | None:
        if not self.cfg.causal_xt:
            return None
        within = torch.arange(self.block_size)
        local = within[:, None] >= within[None, :]
        prefix = torch.ones(self.block_size, cache.length, dtype=torch.bool)
        return torch.cat([prefix, local], dim=1)[None, None]

    @torch.inference_mode()
    def trace(
        self,
        xt_block: torch.Tensor | Sequence[int],
        cache: PrefixCache,
        *,
        alpha: float,
        seed: int,
        latent: torch.Tensor | None = None,
        loops: int | None = None,
    ) -> BlockTrace:
        loops = cache.loops if loops is None else int(loops)
        if loops != cache.loops:
            raise ValueError("Noisy loop count must match clean-prefix cache loop count")
        xt, hidden, positions, raw_cond = self._prepare_block(xt_block, cache, alpha, latent)
        captured: dict[int, torch.Tensor] = {}

        def capture(stage: int):
            def hook(module: Any, args: Any, output: torch.Tensor) -> None:
                # Stage 0 is overwritten on each visit, retaining the final core.
                captured[stage] = output.detach()
            return hook

        handles = [self.bb.layers["6"].register_forward_hook(capture(0))]
        handles.extend(
            self.bb.layers[str(layer)].register_forward_hook(capture(layer - 6))
            for layer in range(7, 14)
        )
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                output, last_hidden = self.bb(
                    hidden,
                    positions,
                    raw_cond,
                    self._noisy_mask(cache),
                    past_kvs=cache.slots,
                    return_latent=True,
                    n_loops=loops,
                )
        finally:
            for handle in handles:
                handle.remove()
        if set(captured) != set(range(8)):
            raise RuntimeError(f"Incomplete coda trace: stages {sorted(captured)}")
        if not torch.equal(captured[7], last_hidden):
            raise RuntimeError("Trace end does not match upstream loophole latent")
        return BlockTrace(
            states=tuple(captured[k] for k in range(8)),
            output=output,
            cond=F.silu(raw_cond),
            positions=positions,
            rotary=self.bb.rotary_emb(positions, dtype=hidden.dtype),
            cache=cache,
            alpha=float(alpha),
            seed=int(seed),
            loops=loops,
            xt=xt.clone(),
            input_latent=latent,
        )

    @torch.inference_mode()
    def logits(
        self,
        hidden: torch.Tensor,
        cond: torch.Tensor,
        *,
        positions: Sequence[int] | None = (0,),
    ) -> torch.Tensor:
        """Normalize raw states and project selected positions; None reads all 32."""
        # Preserve the full-block normalization/projection shape used upstream.
        # Slicing before adaLN can select a different CPU GEMM kernel and change
        # BF16 rounding, even though normalization is mathematically per token.
        normalized = self.bb.norm(hidden, cond, None)
        if positions is not None:
            normalized = normalized[:, list(positions), :]
        return self.bb.output(normalized)

    @torch.inference_mode()
    def readout(
        self,
        trace: BlockTrace,
        *,
        stage: int = 7,
        positions: Sequence[int] | None = (0,),
    ) -> torch.Tensor:
        if not 0 <= stage <= 7:
            raise ValueError("stage must be in 0..7")
        return self.logits(trace.states[stage], trace.cond, positions=positions)

    @torch.inference_mode()
    def resume(
        self,
        trace: BlockTrace,
        *,
        stage: int = 0,
        donor: torch.Tensor | None = None,
        patch_positions: Sequence[int] | None = (0,),
        strength: float = 1.0,
        coda_layers: Iterable[int] | None = None,
    ) -> torch.Tensor:
        """Resume from a coda boundary, optionally patching matched donor states.

        ``coda_layers`` contains physical indices 7..13 in increasing order.
        Leaving it unset executes all remaining blocks. An empty iterable reads
        the chosen boundary directly. This never changes clean-prefix caches.
        """
        if not 0 <= stage <= 7:
            raise ValueError("stage must be in 0..7")
        layers = list(range(7 + stage, 14) if coda_layers is None else coda_layers)
        if layers != sorted(set(layers)) or any(i < 7 + stage or i > 13 for i in layers):
            raise ValueError("coda_layers must be unique ordered remaining physical coda indices")
        hidden = trace.states[stage].clone()
        if donor is not None:
            if donor.shape != hidden.shape:
                raise ValueError("Donor must have the same shape as the receiver state")
            if patch_positions is None:
                if strength == 1.0:
                    hidden.copy_(donor)
                elif strength != 0.0:
                    hidden.add_(float(strength) * (donor - hidden))
            else:
                indices = list(patch_positions)
                if any(i < 0 or i >= hidden.shape[1] for i in indices):
                    raise ValueError("Patch positions fall outside the noisy block")
                if strength == 1.0:
                    hidden[:, indices, :] = donor[:, indices, :]
                elif strength != 0.0:
                    hidden[:, indices, :] += float(strength) * (
                        donor[:, indices, :] - hidden[:, indices, :]
                    )
        coda_start_step = 2 + 5 * trace.loops
        for layer in layers:
            hidden = self.bb.layers[str(layer)](
                hidden,
                trace.rotary,
                c=trace.cond,
                attn_mask=self._noisy_mask(trace.cache),
                cond_index=None,
                past_kv=trace.cache.slots[coda_start_step + layer - 7],
                return_kv=False,
            )
        return hidden

    @torch.inference_mode()
    def replay_parity(self, trace: BlockTrace) -> dict[str, float | bool]:
        """Replay the coda from an unchanged core state against the upstream pass."""
        replay = self.resume(trace, stage=0)
        self_patch = self.resume(trace, stage=0, donor=trace.states[0])
        replay_output = self.bb.norm(replay, trace.cond, None)
        logits_ref = self.bb.output(trace.output[:, :1])
        logits_replay = self.logits(replay, trace.cond)
        return {
            "raw_hidden_bitwise_equal": bool(torch.equal(replay, trace.latent)),
            "same_state_patch_bitwise_equal": bool(torch.equal(self_patch, trace.latent)),
            "normalized_hidden_bitwise_equal": bool(torch.equal(replay_output, trace.output)),
            "max_abs_hidden": float((replay.float() - trace.latent.float()).abs().max()),
            "max_abs_logits": float((logits_replay.float() - logits_ref.float()).abs().max()),
            "argmax_equal": bool(torch.equal(logits_replay.argmax(-1), logits_ref.argmax(-1))),
        }

    @torch.inference_mode()
    def upstream_trace_parity(
        self,
        xt_block: torch.Tensor | Sequence[int],
        cache: PrefixCache,
        *,
        alpha: float,
        seed: int,
        latent: torch.Tensor | None = None,
    ) -> dict[str, float | bool]:
        """Also compare instrumented execution with a fresh unhooked upstream call."""
        trace = self.trace(xt_block, cache, alpha=alpha, seed=seed, latent=latent)
        _, hidden, positions, raw_cond = self._prepare_block(xt_block, cache, alpha, latent)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            reference, reference_latent = self.bb(
                hidden,
                positions,
                raw_cond,
                self._noisy_mask(cache),
                past_kvs=cache.slots,
                return_latent=True,
                n_loops=cache.loops,
            )
        report = self.replay_parity(trace)
        report.update(
            instrumented_output_bitwise_equal=bool(torch.equal(trace.output, reference)),
            instrumented_latent_bitwise_equal=bool(torch.equal(trace.latent, reference_latent)),
            instrumentation_max_abs=float((trace.output.float() - reference.float()).abs().max()),
        )
        return report
