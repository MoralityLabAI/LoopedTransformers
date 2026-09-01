"""Candidate-conditioned tied-looped ARC compatibility verifier v0.2."""

from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:  # pragma: no cover
    raise ImportError("CandidateReasoningShaper requires the optional 'neural' extra") from exc


SUPPORTED_POLICIES = ("tied_looped", "single_visit", "demo_output_ablated")


@dataclass(frozen=True)
class CandidateReasoningConfig:
    d_model: int = 96
    nhead: int = 4
    dim_feedforward: int = 192
    loop_visits: int = 6
    dropout: float = 0.0
    maximum_pairs: int = 10
    maximum_height: int = 32
    maximum_width: int = 32
    maximum_candidate_tokens: int = 16
    number_of_colors: int = 10
    color_channels: int = 24
    convolution_channels: int = 48
    auxiliary_visits: tuple[int, ...] = (2, 4)

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.d_model % self.nhead:
            raise ValueError("d_model must be positive and divisible by nhead")
        if self.loop_visits <= 0:
            raise ValueError("loop_visits must be positive")
        if min(
            self.maximum_pairs,
            self.maximum_height,
            self.maximum_width,
            self.maximum_candidate_tokens,
        ) <= 0:
            raise ValueError("tensor bounds must be positive")
        if any(visit <= 0 or visit >= self.loop_visits for visit in self.auxiliary_visits):
            raise ValueError("auxiliary visits must precede the final visit")


@dataclass(frozen=True)
class CandidateReasoningOutput:
    logits: Tensor
    auxiliary_logits: tuple[Tensor, ...]
    confidence: Tensor


class SpatialGridEncoder(nn.Module):
    """Preserve color-position and local-neighborhood interactions before pooling."""

    def __init__(self, config: CandidateReasoningConfig) -> None:
        super().__init__()
        self.config = config
        self.color = nn.Embedding(config.number_of_colors, config.color_channels)
        self.role = nn.Embedding(2, config.color_channels)
        input_channels = config.color_channels + 3
        channels = config.convolution_channels
        self.convolutions = nn.ModuleList(
            (
                nn.Conv2d(input_channels, channels, kernel_size=3, padding=1),
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                nn.Conv2d(channels, config.d_model, kernel_size=3, padding=1),
            )
        )
        self.pool_projection = nn.Sequential(
            nn.Linear(2 * config.d_model, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
        )
        self.shape_projection = nn.Sequential(
            nn.Linear(2, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
        )

    def forward(
        self,
        colors: Tensor,
        cell_mask: Tensor,
        grid_shapes: Tensor,
        *,
        role: int,
    ) -> Tensor:
        if colors.ndim != 4 or cell_mask.shape != colors.shape:
            raise ValueError("colors and cell_mask must have shape [batch, pairs, height, width]")
        if grid_shapes.shape != colors.shape[:2] + (2,):
            raise ValueError("grid_shapes must have shape [batch, pairs, 2]")
        if role not in (0, 1):
            raise ValueError("role must be input (0) or output (1)")
        if colors.shape[-2] > self.config.maximum_height or colors.shape[-1] > self.config.maximum_width:
            raise ValueError("padded grid exceeds configured spatial bounds")
        active_colors = colors.masked_fill(~cell_mask, 0)
        if cell_mask.any():
            selected = active_colors[cell_mask]
            if selected.min().item() < 0 or selected.max().item() >= self.config.number_of_colors:
                raise ValueError("active color is outside configured vocabulary")
        heights, widths = grid_shapes.unbind(dim=-1)
        if (heights < 0).any() or (heights > self.config.maximum_height).any():
            raise ValueError("grid height is outside configured bounds")
        if (widths < 0).any() or (widths > self.config.maximum_width).any():
            raise ValueError("grid width is outside configured bounds")

        batch, pairs, padded_height, padded_width = colors.shape
        embedded = self.color(active_colors)
        role_embedding = self.role.weight[role].view(1, 1, 1, 1, -1)
        embedded = embedded + role_embedding
        row_denominator = (heights - 1).clamp_min(1).to(dtype=torch.float32)
        column_denominator = (widths - 1).clamp_min(1).to(dtype=torch.float32)
        row = torch.arange(padded_height, device=colors.device, dtype=torch.float32)
        column = torch.arange(padded_width, device=colors.device, dtype=torch.float32)
        row = row.view(1, 1, padded_height, 1) / row_denominator[:, :, None, None]
        column = column.view(1, 1, 1, padded_width) / column_denominator[:, :, None, None]
        row = row.expand(batch, pairs, padded_height, padded_width)
        column = column.expand(batch, pairs, padded_height, padded_width)
        mask_channel = cell_mask.to(dtype=embedded.dtype)
        state = torch.cat(
            (
                embedded,
                row.unsqueeze(-1),
                column.unsqueeze(-1),
                mask_channel.unsqueeze(-1),
            ),
            dim=-1,
        ).permute(0, 1, 4, 2, 3)
        state = state.reshape(batch * pairs, state.shape[2], padded_height, padded_width)
        flat_mask = cell_mask.reshape(batch * pairs, 1, padded_height, padded_width)
        state = state * flat_mask.to(dtype=state.dtype)
        for convolution in self.convolutions:
            state = torch.nn.functional.gelu(convolution(state))
            state = state * flat_mask.to(dtype=state.dtype)
        denominator = flat_mask.sum(dim=(-2, -1)).clamp_min(1).to(dtype=state.dtype)
        mean_pool = state.sum(dim=(-2, -1)) / denominator
        maximum_pool = state.masked_fill(~flat_mask, torch.finfo(state.dtype).min).amax(
            dim=(-2, -1)
        )
        has_cells = flat_mask.any(dim=(-2, -1))
        maximum_pool = torch.where(has_cells, maximum_pool, torch.zeros_like(maximum_pool))
        pooled = self.pool_projection(torch.cat((mean_pool, maximum_pool), dim=-1))
        normalized_shapes = torch.stack(
            (
                heights.to(torch.float32) / self.config.maximum_height,
                widths.to(torch.float32) / self.config.maximum_width,
            ),
            dim=-1,
        ).reshape(batch * pairs, 2)
        pooled = pooled + self.shape_projection(normalized_shapes)
        pooled = pooled * has_cells.to(dtype=pooled.dtype)
        return pooled.reshape(batch, pairs, self.config.d_model)


class CandidateTokenEncoder(nn.Module):
    def __init__(
        self, config: CandidateReasoningConfig, *, candidate_token_vocabulary_size: int
    ) -> None:
        super().__init__()
        if candidate_token_vocabulary_size <= 1:
            raise ValueError("candidate token vocabulary must include padding and tokens")
        self.config = config
        self.embedding = nn.Embedding(candidate_token_vocabulary_size, config.d_model, padding_idx=0)
        self.position = nn.Embedding(config.maximum_candidate_tokens, config.d_model)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.flag_projection = nn.Sequential(
            nn.Linear(2, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
        )
        self.final_norm = nn.LayerNorm(config.d_model)

    def forward(self, tokens: Tensor, token_mask: Tensor, flags: Tensor) -> Tensor:
        if tokens.ndim != 2 or token_mask.shape != tokens.shape:
            raise ValueError("candidate tokens and mask must have shape [batch, tokens]")
        if flags.shape != (tokens.shape[0], 2):
            raise ValueError("candidate flags must have shape [batch, 2]")
        if tokens.shape[1] > self.config.maximum_candidate_tokens:
            raise ValueError("candidate token sequence exceeds configured bound")
        if not token_mask.any(dim=1).all():
            raise ValueError("every candidate requires at least one active token")
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        state = self.embedding(tokens) + self.position(positions)[None, :, :]
        state = self.encoder(state, src_key_padding_mask=~token_mask)
        weights = token_mask.unsqueeze(-1).to(dtype=state.dtype)
        pooled = (state * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.final_norm(pooled + self.flag_projection(flags.to(state.dtype)))


class CandidateReasoningShaper(nn.Module):
    """Score one task/candidate pair using a tied recurrent reasoning block."""

    def __init__(
        self,
        *,
        candidate_token_vocabulary_size: int,
        policy: str = "tied_looped",
        config: CandidateReasoningConfig | None = None,
    ) -> None:
        super().__init__()
        if policy not in SUPPORTED_POLICIES:
            raise ValueError(f"unknown candidate reasoning policy: {policy}")
        self.config = config or CandidateReasoningConfig()
        self.policy = policy
        self.grid_encoder = SpatialGridEncoder(self.config)
        self.pair_projection = nn.Sequential(
            nn.Linear(2 * self.config.d_model, self.config.d_model),
            nn.GELU(),
            nn.LayerNorm(self.config.d_model),
        )
        self.pair_position = nn.Embedding(self.config.maximum_pairs, self.config.d_model)
        self.candidate_encoder = CandidateTokenEncoder(
            self.config,
            candidate_token_vocabulary_size=candidate_token_vocabulary_size,
        )
        self.task_state = nn.Parameter(torch.zeros(1, 1, self.config.d_model))
        self.reasoning_block = nn.TransformerEncoderLayer(
            d_model=self.config.d_model,
            nhead=self.config.nhead,
            dim_feedforward=self.config.dim_feedforward,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.final_norm = nn.LayerNorm(self.config.d_model)
        self.compatibility_head = nn.Linear(self.config.d_model, 1)
        self.confidence_head = nn.Linear(self.config.d_model, 1)

    @property
    def visits(self) -> int:
        return 1 if self.policy == "single_visit" else self.config.loop_visits

    def unique_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self,
        colors: Tensor,
        cell_mask: Tensor,
        grid_shapes: Tensor,
        pair_mask: Tensor,
        candidate_tokens: Tensor,
        candidate_token_mask: Tensor,
        candidate_flags: Tensor,
        *,
        candidate_task_index: Tensor | None = None,
        candidate_reuse_index: Tensor | None = None,
        pair_positions: Tensor | None = None,
        shared_input_task_index: Tensor | None = None,
    ) -> CandidateReasoningOutput:
        if colors.ndim != 5 or colors.shape[2] != 2:
            raise ValueError("colors must have shape [batch, pairs, roles, height, width]")
        if cell_mask.shape != colors.shape:
            raise ValueError("cell_mask must match colors")
        if grid_shapes.shape != colors.shape[:3] + (2,):
            raise ValueError("grid_shapes must have shape [batch, pairs, roles, 2]")
        if pair_mask.shape != colors.shape[:2]:
            raise ValueError("pair_mask must have shape [batch, pairs]")
        task_batch, pairs = pair_mask.shape
        if pairs > self.config.maximum_pairs:
            raise ValueError("demonstration count exceeds configured bound")
        encoded_candidate_batch = candidate_tokens.shape[0]
        if candidate_task_index is None:
            if encoded_candidate_batch != task_batch:
                raise ValueError(
                    "candidate batch must match task batch when candidate_task_index is absent"
                )
            candidate_task_index = torch.arange(task_batch, device=colors.device)
        candidate_batch = candidate_task_index.shape[0]
        if candidate_task_index.shape != (candidate_batch,):
            raise ValueError("candidate_task_index must have one entry per candidate")
        if candidate_reuse_index is None:
            if encoded_candidate_batch != candidate_batch:
                raise ValueError(
                    "encoded candidate batch must match scored candidates without reuse"
                )
            candidate_reuse_index = torch.arange(candidate_batch, device=colors.device)
        if candidate_reuse_index.shape != (candidate_batch,):
            raise ValueError("candidate_reuse_index must have one entry per candidate")
        if candidate_reuse_index.numel() and (
            candidate_reuse_index.min().item() < 0
            or candidate_reuse_index.max().item() >= encoded_candidate_batch
        ):
            raise ValueError("candidate reuse index references an unknown encoding")
        if candidate_task_index.numel() and (
            candidate_task_index.min().item() < 0
            or candidate_task_index.max().item() >= task_batch
        ):
            raise ValueError("candidate_task_index references an unknown task")
        if pair_positions is None:
            pair_positions = torch.arange(pairs, device=colors.device).expand(
                task_batch, pairs
            )
        if pair_positions.shape != pair_mask.shape:
            raise ValueError("pair_positions must match pair_mask")

        if shared_input_task_index is None:
            inputs = self.grid_encoder(
                colors[:, :, 0], cell_mask[:, :, 0], grid_shapes[:, :, 0], role=0
            )
        else:
            if shared_input_task_index.shape != (task_batch,):
                raise ValueError("shared_input_task_index must have one entry per task")
            if shared_input_task_index.numel() and shared_input_task_index.min().item() < 0:
                raise ValueError("shared input index cannot be negative")
            group_count = (
                int(shared_input_task_index.max().item()) + 1
                if shared_input_task_index.numel()
                else 0
            )
            if set(shared_input_task_index.tolist()) != set(range(group_count)):
                raise ValueError("shared input groups must be contiguous")
            representatives = []
            for group in range(group_count):
                members = torch.nonzero(
                    shared_input_task_index == group, as_tuple=False
                ).flatten()
                representative = int(members[0].item())
                representatives.append(representative)
                for member in members[1:].tolist():
                    if not (
                        torch.equal(colors[representative, :, 0], colors[member, :, 0])
                        and torch.equal(
                            cell_mask[representative, :, 0], cell_mask[member, :, 0]
                        )
                        and torch.equal(
                            grid_shapes[representative, :, 0],
                            grid_shapes[member, :, 0],
                        )
                        and torch.equal(pair_mask[representative], pair_mask[member])
                    ):
                        raise ValueError("shared input group contains different inputs")
            representative_index = torch.tensor(
                representatives, dtype=torch.long, device=colors.device
            )
            shared_inputs = self.grid_encoder(
                colors.index_select(0, representative_index)[:, :, 0],
                cell_mask.index_select(0, representative_index)[:, :, 0],
                grid_shapes.index_select(0, representative_index)[:, :, 0],
                role=0,
            )
            inputs = shared_inputs.index_select(0, shared_input_task_index)
        if self.policy == "demo_output_ablated":
            outputs = torch.zeros_like(inputs)
        else:
            outputs = self.grid_encoder(
                colors[:, :, 1], cell_mask[:, :, 1], grid_shapes[:, :, 1], role=1
            )
        pair_state = self.pair_projection(torch.cat((inputs, outputs), dim=-1))
        pair_state = pair_state + self.pair_position(pair_positions)
        pair_state = pair_state * pair_mask.unsqueeze(-1).to(dtype=pair_state.dtype)
        pair_state = pair_state.index_select(0, candidate_task_index)
        candidate_pair_mask = pair_mask.index_select(0, candidate_task_index)
        candidate_state = self.candidate_encoder(
            candidate_tokens, candidate_token_mask, candidate_flags
        ).index_select(0, candidate_reuse_index).unsqueeze(1)
        state = torch.cat(
            (
                self.task_state.expand(candidate_batch, -1, -1),
                candidate_state,
                pair_state,
            ),
            dim=1,
        )
        padding_mask = torch.cat(
            (
                torch.zeros(
                    candidate_batch, 2, dtype=torch.bool, device=pair_mask.device
                ),
                ~candidate_pair_mask,
            ),
            dim=1,
        )
        auxiliary = []
        for visit in range(1, self.visits + 1):
            state = self.reasoning_block(state, src_key_padding_mask=padding_mask)
            if visit in self.config.auxiliary_visits and visit < self.visits:
                auxiliary.append(
                    self.compatibility_head(self.final_norm(state[:, 0])).squeeze(-1)
                )
        task = self.final_norm(state[:, 0])
        return CandidateReasoningOutput(
            logits=self.compatibility_head(task).squeeze(-1),
            auxiliary_logits=tuple(auxiliary),
            confidence=self.confidence_head(task).squeeze(-1),
        )


def build_candidate_reasoning_controls(
    *,
    candidate_token_vocabulary_size: int,
    config: CandidateReasoningConfig | None = None,
) -> dict[str, CandidateReasoningShaper]:
    selected = config or CandidateReasoningConfig()
    controls = {
        policy: CandidateReasoningShaper(
            candidate_token_vocabulary_size=candidate_token_vocabulary_size,
            policy=policy,
            config=selected,
        )
        for policy in SUPPORTED_POLICIES
    }
    if len({model.unique_parameter_count() for model in controls.values()}) != 1:
        raise AssertionError("candidate reasoning controls differ in parameter count")
    return controls


__all__ = [
    "CandidateReasoningConfig",
    "CandidateReasoningOutput",
    "CandidateReasoningShaper",
    "SUPPORTED_POLICIES",
    "SpatialGridEncoder",
    "build_candidate_reasoning_controls",
]
