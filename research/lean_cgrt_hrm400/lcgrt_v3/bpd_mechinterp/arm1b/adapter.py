"""Authentic BPD adapter for Arm 1B (`LSA-02K` Equality Transport v2) looped checkpoints.

Mirrors ``mechinterp.bpd.adapters.looped_chase`` while respecting Arm 1B's exact
architecture:
  - Tied shared core linear layers inside ``SandwichBlock``:
      ``core.attn.qkv``, ``core.attn.o``, ``core.mlp.w12``, ``core.mlp.w3``
  - Per-pass behavioral readouts ``readouts[tau]`` = legal-masked move logits
    ``[B, 1, MAX_CANDS]`` compatible with ``kl_divergence_logits``
  - Loop-boundary states ``boundary_states[tau]`` = post-pass ``s_{tau+1}``
  - Strict head-rowspace visible projections ``visible_states[tau]`` via
    ``compute_head_projector_f64`` on ``model.readout.head_proj.weight`` applied
    to ``model.readout.out_norm(s_tau)`` — strictly blind to ``ker(P_head)``
  - Pre-adapter ``radial_scale`` support (Huginn Probe 3 radial dial) and
    ``LCGRTv3BCarry`` prelude anchor support.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch
from torch import Tensor, nn

from lcgrt_v3.arm1b_eq_transport_v2.dataset import _hydrate_dataset
from lcgrt_v3.arm1b_eq_transport_v2.models import (
    LCGRTv3BCarry,
    LoopedEqBase,
    _edge_onehot,
    build_model,
)
from ppt_gym.equality_suite import SUITE_SEED


def ensure_bpd_on_path() -> Path | None:
    """Resolve the external ``BPD`` package root without hardcoding host paths.

    Resolution order:
      1. Already importable ``mechinterp.bpd`` on ``sys.path``.
      2. ``$BPD_REPO_ROOT`` environment variable.
      3. Standard sibling/home GitHub checkout fallback via ``Path.home()``.
    """
    try:
        import mechinterp.bpd as _bpd  # noqa: F401

        return Path(_bpd.__file__).resolve().parents[2]
    except ImportError:
        pass

    candidates: list[Path] = []
    env_root = os.environ.get("BPD_REPO_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root))
    home = Path.home()
    candidates.extend(
        [
            home / "OneDrive" / "Documents" / "GitHub" / "BPD",
            home / "Documents" / "GitHub" / "BPD",
            home / "GitHub" / "BPD",
            home / "BPD",
        ]
    )
    for cand in candidates:
        if (cand / "mechinterp" / "bpd" / "__init__.py").is_file():
            s = str(cand.resolve())
            if s not in sys.path:
                sys.path.insert(0, s)
            return cand.resolve()
    raise ImportError(
        "Could not locate real `mechinterp.bpd` package. Set `BPD_REPO_ROOT` to the BPD repo root."
    )


def resolve_run_root() -> Path:
    """Resolve ``$LCGRT_V3_RUN_ROOT`` without hardcoding user-home strings."""
    env_root = os.environ.get("LCGRT_V3_RUN_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    return Path.home() / "lcgrt-v3-runs"


ensure_bpd_on_path()

from mechinterp.bpd.adapters.trm import compute_head_projector_f64  # noqa: E402
from mechinterp.bpd.components import BPDModel, RolloutTrajectory  # noqa: E402
from mechinterp.bpd.config import AblationConfig  # noqa: E402


TIED_CORE_MODULES: tuple[str, ...] = (
    "core.attn.qkv",
    "core.attn.o",
    "core.mlp.w12",
    "core.mlp.w3",
)


def default_arm1b_c_per_module(model: LoopedEqBase, c: int = 16) -> dict[str, int]:
    """Return component allocation map over the 4 tied linear layers in ``model.core``."""
    out: dict[str, int] = {}
    for mod_path in TIED_CORE_MODULES:
        mod = model.get_submodule(mod_path)
        if not isinstance(mod, nn.Linear):
            raise TypeError(f"Expected nn.Linear at {mod_path!r}, got {type(mod).__name__}")
        out[mod_path] = int(c)
    return out


def load_arm1b_checkpoint(
    arch: str,
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> LoopedEqBase:
    """Instantiate an Arm 1B looped architecture and load saved state_dict cleanly."""
    model = build_model(arch)
    if not isinstance(model, LoopedEqBase):
        raise TypeError(f"Architecture {arch!r} is not a looped Arm 1B model")
    sd = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def wrap_arm1b_bpd_model(
    model: LoopedEqBase,
    *,
    c_per_mod: int = 16,
    max_passes: int = 16,
    ablation: AblationConfig | None = None,
    init_svd: bool = True,
) -> BPDModel:
    """Wrap Arm 1B's tied ``SandwichBlock`` linear layers in a real ``BPDModel``."""
    c_map = default_arm1b_c_per_module(model, c=c_per_mod)
    abl = ablation if ablation is not None else AblationConfig(mode="pass_mean", sphere_rescale=True)
    return BPDModel(
        model,
        c_map,
        max_passes=max_passes,
        ablation=abl,
        init_svd=init_svd,
    )


def load_arm1b_dev_dataset(arm1b_run_dir: Path) -> dict[str, Any]:
    """Load saved seal-safe ``dev_dataset.json`` (asserts sealed ``SUITE_SEED`` untouched)."""
    ds_path = Path(arm1b_run_dir) / "dev_dataset.json"
    if not ds_path.is_file():
        raise FileNotFoundError(f"Saved Arm 1B dev dataset not found at {ds_path}")
    raw = json.loads(ds_path.read_text(encoding="utf-8"))
    if int(raw.get("seed", -1)) == int(SUITE_SEED):
        raise ValueError("Refusing to load sealed SUITE_SEED dataset")
    return _hydrate_dataset(raw)


def move_tensor_dict(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    """Move collated Arm 1B frame tensors to ``device`` cleanly."""
    return {k: (v.to(device) if isinstance(v, Tensor) else v) for k, v in batch.items()}


@dataclass
class Arm1BBPDBatch:
    """Collated Arm 1B batch with optional cached pre-loop boundary states ``s_tau``."""

    tensors: dict[str, Tensor]
    clean_states: list[Tensor] | None = None
    radial_scale: float = 1.0
    zero_carry: bool = False


class Arm1BBPDAdapter:
    """Connects Arm 1B looped checkpoints to ``BPDTrainer`` and ``mechinterp.bpd`` diagnostics."""

    def __init__(
        self,
        model: LoopedEqBase,
        *,
        default_radial_scale: float = 1.0,
    ) -> None:
        self.model = model
        self.default_radial_scale = float(default_radial_scale)

        # Exact float64 SVD rowspace projector of Arm 1B's head_rank=16 head_proj
        v_head, p_head, p_perp = compute_head_projector_f64(model.readout.head_proj.weight)
        self.v_head = v_head  # [d_model, 16]
        self.p_head = p_head  # [d_model, d_model]
        self.p_perp = p_perp  # [d_model, d_model]

        # Also store effective head_readout_matrix projector for dark-fiber cross-checks
        v_eff, p_eff, p_perp_eff = compute_head_projector_f64(model.head_readout_matrix())
        self.v_head_eff = v_eff
        self.p_head_eff = p_eff
        self.p_perp_eff = p_perp_eff

        self.visible_dim = int(v_head.shape[1])
        self.prompt_dim = int(model.d_model)

    @property
    def device(self) -> torch.device:
        return self.model.readout.head_proj.weight.device

    def _compute_prelude(
        self,
        batch_dev: dict[str, Tensor],
        *,
        zero_carry: bool = False,
    ) -> Tensor:
        e = self.model.prelude(batch_dev)
        if isinstance(self.model, LCGRTv3BCarry):
            trans = batch_dev["trans"].to(e.device, dtype=e.dtype)
            has_trans = bool((trans.abs().sum() > 0).item())
            if has_trans and not zero_carry:
                m_step, _ = self.model.update_carry(None, None, trans, zero_carry=False)
                return e + self.model.carry_read(m_step)
        return e

    def _visible_state(self, s: Tensor) -> Tensor:
        """Project ``out_norm(s)`` onto ``rowspace(head_proj)`` -> ``[B, 23, head_rank]``.

        Strictly invariant to any ``fiber_preserving_dark_patch`` in ``ker(P_head)``.
        """
        vh = self.v_head.to(device=s.device, dtype=torch.float32)
        normed = self.model.readout.out_norm(s).float()
        return normed @ vh

    @torch.no_grad()
    def make_batch_with_clean_cache(
        self,
        tensors: dict[str, Tensor],
        n_passes: int,
        *,
        radial_scale: float | None = None,
        zero_carry: bool = False,
        bpd_model: BPDModel | None = None,
    ) -> Arm1BBPDBatch:
        """Run clean target weights to cache pre-pass boundary states ``s_0..s_{T-1}``."""
        dev = self.device
        batch_dev = move_tensor_dict(tensors, dev)
        eff_radial = self.default_radial_scale if radial_scale is None else float(radial_scale)

        if bpd_model is not None:
            bpd_model.clear_schedules()
            bpd_model.reset_wrappers(pass_offset=0)

        e_eff = self._compute_prelude(batch_dev, zero_carry=zero_carry)
        eo = _edge_onehot(batch_dev)
        mask = self.model.core.attn.make_edge_bias(eo, batch_dev["nonedge"])
        s = torch.zeros_like(e_eff)
        states: list[Tensor] = []
        for _ in range(n_passes):
            states.append(s.detach().clone())
            u = self.model.adapter(s, e_eff, radial_scale=eff_radial)
            s = self.model.core(u, attn_mask=mask)

        return Arm1BBPDBatch(
            tensors=batch_dev,
            clean_states=states,
            radial_scale=eff_radial,
            zero_carry=zero_carry,
        )

    def sample_clean_window_state(self, batch: Arm1BBPDBatch, tau0: int) -> Tensor:
        if batch.clean_states is None:
            raise ValueError("Arm1BBPDBatch has no cached clean_states for clean_window sampling")
        return batch.clean_states[tau0].clone()

    def rollout(
        self,
        batch: Arm1BBPDBatch | dict[str, Tensor],
        n_passes: int,
        pass_offset: int = 0,
        init_state: Tensor | None = None,
        radial_scale: float | None = None,
    ) -> tuple[dict[int, Tensor], dict[int, Tensor], dict[int, Tensor], Tensor]:
        """Execute ``n_passes`` tied core steps starting at ``pass_offset``.

        Returns ``(readouts, boundary_states, visible_states, prompt_features)``:
          - ``readouts[tau]``: ``[B, 1, MAX_CANDS]`` legal-masked move logits
          - ``boundary_states[tau]``: ``[B, 23, d_model]`` post-pass loop state ``s_{tau+1}``
          - ``visible_states[tau]``: ``[B, 23, 16]`` pre-pass ``out_norm(s_tau) @ V_head``
          - ``prompt_features``: ``[B, 23, d_model]`` prelude anchor ``e_eff``
        """
        dev = self.device
        if isinstance(batch, Arm1BBPDBatch):
            batch_dev = move_tensor_dict(batch.tensors, dev)
            eff_radial = batch.radial_scale if radial_scale is None else float(radial_scale)
            zero_carry = batch.zero_carry
        else:
            batch_dev = move_tensor_dict(batch, dev)
            eff_radial = self.default_radial_scale if radial_scale is None else float(radial_scale)
            zero_carry = False

        e_eff = self._compute_prelude(batch_dev, zero_carry=zero_carry)
        eo = _edge_onehot(batch_dev)
        mask = self.model.core.attn.make_edge_bias(eo, batch_dev["nonedge"])
        s = torch.zeros_like(e_eff) if init_state is None else init_state.to(dev, dtype=e_eff.dtype)

        readouts: dict[int, Tensor] = {}
        boundary_states: dict[int, Tensor] = {}
        visible_states: dict[int, Tensor] = {}

        for local_k in range(n_passes):
            tau = pass_offset + local_k
            visible_states[tau] = self._visible_state(s)
            u = self.model.adapter(s, e_eff, radial_scale=eff_radial)
            s = self.model.core(u, attn_mask=mask)
            ro = self.model.readout(s, batch_dev)
            readouts[tau] = ro["move_logits"].unsqueeze(1)  # [B, 1, MAX_CANDS]
            boundary_states[tau] = s

        return readouts, boundary_states, visible_states, e_eff.float()


def make_recording_rollout_fn(
    bpd_model: BPDModel,
    adapter: Arm1BBPDAdapter,
    batch: Arm1BBPDBatch | dict[str, Tensor],
    n_passes: int,
    *,
    radial_scale: float | None = None,
):
    """Build a rollout closure that records *perturbed* per-pass ``module_inputs``.

    Essential for ``compute_transition_operator`` and ``compose_interventional_path``,
    which inspect ``pert_traj.module_inputs[dst][:, tau + 1]`` under ``bpd_model.intervene``
    or ``bpd_model.masked_components``.
    """

    def _run() -> RolloutTrajectory:
        for w in bpd_model.wrappers.values():
            w.record_inputs = True
            w.detach_recorded_inputs = True
            w.recorded_inputs = []
        try:
            ro, bs, vis, prm = adapter.rollout(
                batch, n_passes, 0, None, radial_scale=radial_scale
            )
            mod_in = bpd_model.collect_recorded_inputs(expected_passes=n_passes)
        finally:
            for w in bpd_model.wrappers.values():
                w.record_inputs = False
        return RolloutTrajectory(
            readouts=ro,
            boundary_states=bs,
            module_inputs=mod_in,
            visible_states=vis,
            prompt_features=prm,
        )

    return _run
