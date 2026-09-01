"""Small tied-looped ARC program ranker with a fail-closed exact gate.

The neural component only ranks stable symbolic program identifiers from
visible demonstrations.  It never generates grids and never bypasses the
symbolic executor's exact replay check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:  # pragma: no cover
    raise ImportError("ReasoningShaper requires the optional 'neural' extra") from exc


REFUSE_PROGRAM_ID = "REFUSE"
SUPPORTED_POLICIES = ("tied_looped", "single_visit", "demo_output_ablated")


@dataclass(frozen=True)
class ReasoningShaperConfig:
    d_model: int = 96
    nhead: int = 4
    dim_feedforward: int = 192
    loop_visits: int = 6
    dropout: float = 0.0
    maximum_pairs: int = 10
    maximum_height: int = 32
    maximum_width: int = 32
    number_of_colors: int = 10
    auxiliary_visits: tuple[int, ...] = (2, 4)

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.d_model % self.nhead:
            raise ValueError("d_model must be positive and divisible by nhead")
        if self.loop_visits <= 0:
            raise ValueError("loop_visits must be positive")
        if min(self.maximum_pairs, self.maximum_height, self.maximum_width) <= 0:
            raise ValueError("tensor bounds must be positive")
        if any(visit <= 0 or visit >= self.loop_visits for visit in self.auxiliary_visits):
            raise ValueError("auxiliary visits must precede the final loop visit")


@dataclass(frozen=True)
class ReasoningShaperOutput:
    logits: Tensor
    auxiliary_logits: tuple[Tensor, ...]
    confidence: Tensor


@dataclass(frozen=True)
class ExactGateResult:
    selected_program_id: str
    output_grid: Any | None
    verified: bool
    attempted_program_ids: tuple[str, ...]


class GridEncoder(nn.Module):
    """Encode a padded batch of grids using shared cell and shape embeddings."""

    def __init__(self, config: ReasoningShaperConfig) -> None:
        super().__init__()
        width = config.d_model
        self.config = config
        self.color = nn.Embedding(config.number_of_colors, width)
        self.row = nn.Embedding(config.maximum_height, width)
        self.column = nn.Embedding(config.maximum_width, width)
        self.height = nn.Embedding(config.maximum_height + 1, width)
        self.width = nn.Embedding(config.maximum_width + 1, width)
        self.role = nn.Embedding(2, width)
        self.cell_projection = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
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
        if colors.shape[-2] > self.config.maximum_height or colors.shape[-1] > self.config.maximum_width:
            raise ValueError("padded grid exceeds configured spatial bounds")
        if role not in (0, 1):
            raise ValueError("role must be input (0) or output (1)")
        active_colors = colors.masked_fill(~cell_mask, 0)
        if cell_mask.any():
            selected = active_colors[cell_mask]
            if selected.min().item() < 0 or selected.max().item() >= self.config.number_of_colors:
                raise ValueError("active cell color is outside the configured vocabulary")
        heights, widths = grid_shapes.unbind(dim=-1)
        if (heights < 0).any() or (heights > self.config.maximum_height).any():
            raise ValueError("grid height is outside configured bounds")
        if (widths < 0).any() or (widths > self.config.maximum_width).any():
            raise ValueError("grid width is outside configured bounds")

        row_ids = torch.arange(colors.shape[-2], device=colors.device)
        column_ids = torch.arange(colors.shape[-1], device=colors.device)
        state = self.color(active_colors)
        state = state + self.row(row_ids)[None, None, :, None, :]
        state = state + self.column(column_ids)[None, None, None, :, :]
        state = state + self.height(heights)[:, :, None, None, :]
        state = state + self.width(widths)[:, :, None, None, :]
        role_ids = torch.full_like(heights, role)
        state = state + self.role(role_ids)[:, :, None, None, :]
        weights = cell_mask.unsqueeze(-1).to(dtype=state.dtype)
        denominator = weights.sum(dim=(-3, -2)).clamp_min(1.0)
        pooled = (state * weights).sum(dim=(-3, -2)) / denominator
        return self.cell_projection(pooled)


class ReasoningShaper(nn.Module):
    """Rank program IDs with one physical Transformer block reused over visits."""

    def __init__(
        self,
        *,
        number_of_programs: int,
        policy: str = "tied_looped",
        config: ReasoningShaperConfig | None = None,
    ) -> None:
        super().__init__()
        if number_of_programs <= 0:
            raise ValueError("number_of_programs must be positive")
        if policy not in SUPPORTED_POLICIES:
            raise ValueError(f"unknown reasoning-shaper policy: {policy}")
        self.config = config or ReasoningShaperConfig()
        self.number_of_programs = int(number_of_programs)
        self.policy = policy
        self.grid_encoder = GridEncoder(self.config)
        self.pair_projection = nn.Sequential(
            nn.Linear(2 * self.config.d_model, self.config.d_model),
            nn.GELU(),
            nn.LayerNorm(self.config.d_model),
        )
        self.pair_position = nn.Embedding(self.config.maximum_pairs, self.config.d_model)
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
        self.classifier = nn.Linear(self.config.d_model, self.number_of_programs)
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
        *,
        pair_positions: Tensor | None = None,
    ) -> ReasoningShaperOutput:
        if colors.ndim != 5 or colors.shape[2] != 2:
            raise ValueError("colors must have shape [batch, pairs, roles, height, width]")
        if cell_mask.shape != colors.shape:
            raise ValueError("cell_mask must match colors")
        if grid_shapes.shape != colors.shape[:3] + (2,):
            raise ValueError("grid_shapes must have shape [batch, pairs, roles, 2]")
        if pair_mask.shape != colors.shape[:2]:
            raise ValueError("pair_mask must have shape [batch, pairs]")
        if colors.shape[1] > self.config.maximum_pairs:
            raise ValueError("demonstration count exceeds configured bound")
        batch, pairs = pair_mask.shape
        if pair_positions is None:
            pair_positions = torch.arange(pairs, device=colors.device).expand(batch, pairs)
        if pair_positions.shape != pair_mask.shape:
            raise ValueError("pair_positions must match pair_mask")
        if pair_positions.numel() and (
            pair_positions.min().item() < 0
            or pair_positions.max().item() >= self.config.maximum_pairs
        ):
            raise ValueError("pair position exceeds configured bound")

        inputs = self.grid_encoder(colors[:, :, 0], cell_mask[:, :, 0], grid_shapes[:, :, 0], role=0)
        outputs = self.grid_encoder(colors[:, :, 1], cell_mask[:, :, 1], grid_shapes[:, :, 1], role=1)
        if self.policy == "demo_output_ablated":
            outputs = torch.zeros_like(outputs)
        pairs_state = self.pair_projection(torch.cat((inputs, outputs), dim=-1))
        pairs_state = pairs_state + self.pair_position(pair_positions)
        pairs_state = pairs_state * pair_mask.unsqueeze(-1).to(dtype=pairs_state.dtype)
        state = torch.cat((self.task_state.expand(batch, -1, -1), pairs_state), dim=1)
        padding_mask = torch.cat(
            (
                torch.zeros(batch, 1, dtype=torch.bool, device=pair_mask.device),
                ~pair_mask,
            ),
            dim=1,
        )

        auxiliary = []
        for visit in range(1, self.visits + 1):
            state = self.reasoning_block(state, src_key_padding_mask=padding_mask)
            if visit in self.config.auxiliary_visits and visit < self.visits:
                auxiliary.append(self.classifier(self.final_norm(state[:, 0])))
        task = self.final_norm(state[:, 0])
        return ReasoningShaperOutput(
            logits=self.classifier(task),
            auxiliary_logits=tuple(auxiliary),
            confidence=self.confidence_head(task).squeeze(-1),
        )


def build_reasoning_shaper_controls(
    *, number_of_programs: int, config: ReasoningShaperConfig | None = None
) -> dict[str, ReasoningShaper]:
    """Build the three matched policies used by the registered experiment."""

    selected = config or ReasoningShaperConfig()
    controls = {
        policy: ReasoningShaper(
            number_of_programs=number_of_programs,
            policy=policy,
            config=selected,
        )
        for policy in SUPPORTED_POLICIES
    }
    counts = {model.unique_parameter_count() for model in controls.values()}
    if len(counts) != 1:
        raise AssertionError("matched reasoning-shaper controls differ in parameter count")
    return controls


def execute_ranked_programs(
    ranked_program_ids: Sequence[str],
    *,
    candidate_programs: Mapping[str, Callable[[Any], Any]],
    visible_pairs: Sequence[tuple[Any, Any]],
    held_input: Any,
    top_k: int = 5,
) -> ExactGateResult:
    """Replay ranked candidates on all demos before any held-input execution.

    A candidate that raises, is unknown, or disagrees with one visible output is
    rejected.  The held input is passed only to the first fully verified
    candidate.  If no candidate verifies, the gate returns REFUSE.
    """

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    attempted: list[str] = []
    for program_id in ranked_program_ids[:top_k]:
        if program_id == REFUSE_PROGRAM_ID:
            continue
        attempted.append(program_id)
        candidate = candidate_programs.get(program_id)
        if candidate is None:
            continue
        try:
            demonstrations_exact = all(
                candidate(input_grid) == expected_output
                for input_grid, expected_output in visible_pairs
            )
        except Exception:
            demonstrations_exact = False
        if not demonstrations_exact:
            continue
        try:
            output = candidate(held_input)
        except Exception:
            continue
        return ExactGateResult(program_id, output, True, tuple(attempted))
    return ExactGateResult(REFUSE_PROGRAM_ID, None, False, tuple(attempted))


__all__ = [
    "ExactGateResult",
    "REFUSE_PROGRAM_ID",
    "ReasoningShaper",
    "ReasoningShaperConfig",
    "ReasoningShaperOutput",
    "SUPPORTED_POLICIES",
    "build_reasoning_shaper_controls",
    "execute_ranked_programs",
]
