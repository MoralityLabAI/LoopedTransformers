"""Authentic BPD Adapter for Arm 3B (`LCGRTv3LoopReasoner`) on Structured Mathlib Graphs.

Mirrors `mechinterp.bpd.adapters.looped_chase.LoopedChaseBPDAdapter`:
  - Wraps the 4 weight-tied core linear layers (`core.attn.qkv`, `core.attn.o`,
    `core.mlp.w12`, `core.mlp.w3`) via real `mechinterp.bpd.components.BPDModel`.
  - Exposes per-pass joint tactic-family + candidate-premise readouts `[B, 2, 29]`
    directly compatible with `mechinterp.bpd.losses.kl_divergence_logits`:
      * pos 0: 9 tactic-family logits (slots `0..8`; unused slots masked to `-1e4`),
      * pos 1: 28 candidate-premise logits masked by `cand_mask` plus a `0.0`
        calibration anchor in slot `28` (preserving both candidate ranking and
        absolute sigmoid threshold calibration with zero NaNs even when `cand_mask`
        is empty).
  - Exposes exact loop-boundary graph states `s_tau` `[B, N=28, D=96]`.
  - Exposes exact head-rowspace visible projections `V_tau` `[B, N=28, 16]` via
    `compute_head_projector_f64(model.readout.head_proj.weight)` applied to
    `model.readout.out_norm(s)`, strictly blind to `ker(P_head)` (the 80D dark fiber).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from lcgrt_v3.arm3b_mathlib_local_v2.data_graph import (
    GraphBatchArrays,
    N_NODES,
    NUM_FAMILIES,
)
from lcgrt_v3.arm3b_mathlib_local_v2.models import (
    LCGRTv3LoopReasoner,
    build_edge_tensors,
)

CORE_BPD_MODULES: tuple[str, ...] = (
    "core.attn.qkv",
    "core.attn.o",
    "core.mlp.w12",
    "core.mlp.w3",
)
JOINT_READOUT_CLASSES: int = N_NODES + 1  # 28 candidate slots + 1 zero calibration anchor
MASK_FILL_LOGIT: float = -1e4


def resolve_bpd_repo_root() -> Path:
    """Resolve the read-only BPD repository root strictly from env or portable home fallback."""
    env_val = os.environ.get("BPD_REPO_ROOT")
    if env_val:
        p = Path(env_val)
        if p.exists():
            return p
    candidates = [
        Path.home() / "OneDrive" / "Documents" / "GitHub" / "BPD",
        Path.home() / "Documents" / "GitHub" / "BPD",
        Path.home() / "GitHub" / "BPD",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "Could not locate BPD repo. Set environment variable BPD_REPO_ROOT to the BPD checkout."
    )


def ensure_bpd_on_path() -> Path:
    """Ensure `mechinterp.bpd` is importable on `sys.path` and return its repo root."""
    root = resolve_bpd_repo_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def default_arm3b_c_per_module(model: LCGRTv3LoopReasoner, c: int = 16) -> dict[str, int]:
    """Shared tied linear projections inside `LCGRTv3LoopReasoner.core`."""
    out: dict[str, int] = {}
    for path in CORE_BPD_MODULES:
        _ = model.get_submodule(path)
        out[path] = int(c)
    return out


def load_arm3b_checkpoint(
    path: str | Path,
    *,
    arch: str = "lcgrt_v3b_loop",
    device: torch.device | str = "cpu",
) -> LCGRTv3LoopReasoner:
    """Load a saved Arm 3B `LCGRTv3LoopReasoner` checkpoint (`state_dict` or dict wrapper)."""
    if arch == "lcgrt_v3b_loop":
        model = LCGRTv3LoopReasoner(
            d=96,
            heads=4,
            head_rank=16,
            exec_depth=16,
            init_mode="identity",
            ws_init_scale=0.75,
            we_init_scale=0.50,
        )
    elif arch == "lcgrt_v3_haar":
        model = LCGRTv3LoopReasoner(
            d=96,
            heads=4,
            head_rank=16,
            exec_depth=16,
            init_mode="orthogonal",
            ws_init_scale=0.65,
            we_init_scale=0.80,
        )
    else:
        raise ValueError(f"Unsupported Arm 3B looped arch={arch!r}")

    payload = torch.load(Path(path), map_location=device, weights_only=True)
    state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state_dict)
    return model.to(device).eval()


@dataclass
class Arm3BBatch:
    """Structured Mathlib 28-node graph batch with optional cached pre-pass loop states `s_tau`."""

    node_feats: Tensor  # [B, 28, 120] float32
    node_types: Tensor  # [B, 28] long
    edge_types: Tensor  # [B, 28, 28] uint8
    cand_mask: Tensor   # [B, 28] bool
    clean_states: list[Tensor] | None = None  # list of T tensors [B, 28, 96]

    def to(self, device: torch.device | str) -> "Arm3BBatch":
        dev = torch.device(device)
        cs = [s.to(dev) for s in self.clean_states] if self.clean_states is not None else None
        return Arm3BBatch(
            node_feats=self.node_feats.to(dev),
            node_types=self.node_types.to(dev),
            edge_types=self.edge_types.to(dev),
            cand_mask=self.cand_mask.to(dev),
            clean_states=cs,
        )


def batch_from_dataset(
    ds: GraphBatchArrays,
    indices: Sequence[int] | np.ndarray,
    *,
    device: torch.device | str = "cpu",
) -> Arm3BBatch:
    """Slice a `GraphBatchArrays` into an `Arm3BBatch` on `device`."""
    idx = np.asarray(indices, dtype=np.int64)
    dev = torch.device(device)
    return Arm3BBatch(
        node_feats=torch.from_numpy(ds.node_feats[idx]).float().to(dev),
        node_types=torch.from_numpy(ds.node_types[idx]).long().to(dev),
        edge_types=torch.from_numpy(ds.edge_types[idx]).to(dev),
        cand_mask=torch.from_numpy(ds.cand_mask[idx]).bool().to(dev),
        clean_states=None,
    )


def pack_joint_readout_logits(
    fam_logits: Tensor,
    prem_logits: Tensor,
    cand_mask: Tensor,
) -> Tensor:
    """Pack `(fam_logits [B, 9], prem_logits [B, 28])` into `[B, 2, 29]` for `kl_divergence_logits`.

    - Position 0 (`[:, 0, :]`): tactic family logits in `0..8`, masked to `-1e4` elsewhere.
      `kl_per_pos[:, 0]` equals exact `KL(softmax(fam_clean) || softmax(fam_pred))`.
    - Position 1 (`[:, 1, :]`): valid candidate premise logits in `0..27` (`~cand_mask -> -1e4`)
      plus a fixed `0.0` anchor logit in slot `28`, preserving both candidate ranking and
      absolute sigmoid-threshold calibration while remaining well-defined even if `cand_mask` is empty.
    """
    bsz = fam_logits.shape[0]
    dev = fam_logits.device
    dt = fam_logits.dtype

    pos0 = torch.full((bsz, JOINT_READOUT_CLASSES), MASK_FILL_LOGIT, device=dev, dtype=dt)
    pos0[:, :NUM_FAMILIES] = fam_logits

    masked_prem = prem_logits.masked_fill(~cand_mask.bool(), MASK_FILL_LOGIT)
    anchor = torch.zeros((bsz, 1), device=dev, dtype=dt)
    pos1 = torch.cat([masked_prem, anchor], dim=-1)  # [B, 29]

    return torch.stack([pos0, pos1], dim=1)  # [B, 2, 29]


class Arm3BBPDAdapter:
    """Connects `LCGRTv3LoopReasoner` to real `mechinterp.bpd` (`BPDTrainer`, CI variants, analysis)."""

    def __init__(self, model: LCGRTv3LoopReasoner) -> None:
        ensure_bpd_on_path()
        from mechinterp.bpd.adapters.trm import compute_head_projector_f64

        self.model = model
        # Exact rank-16 head-rowspace projector on Arm 3B's `readout.head_proj` (strictly blind to ker(P_head))
        v_head, p_head, p_perp = compute_head_projector_f64(model.readout.head_proj.weight)
        self.v_head = v_head        # [96, 16] float32
        self.p_head = p_head        # [96, 96] float32
        self.p_perp = p_perp        # [96, 96] float32
        self.visible_dim = int(v_head.shape[1])
        self.prompt_dim = int(model.d)

    def _device(self) -> torch.device:
        return self.model.readout.head_proj.weight.device

    def _visible_proj(self, s: Tensor) -> Tensor:
        """Project `out_norm(s)` strictly onto `rowspace(head_proj)` -> `[B, N, 16]`.

        Because `head_proj(out_norm(s)) = (s / rms(s)) @ eff_head_weight.T`, any dark-fiber
        rotation preserving `||s||_2` and `s @ eff_head_weight.T` leaves `out_norm(s) @ V_head`
        invariant to `< 1e-6`, making `visible_only` CI strictly blind to the 80D `ker(P_head)`.
        """
        vh = self.v_head.to(device=s.device, dtype=torch.float32)
        normed = self.model.readout.out_norm(s).float()
        return normed @ vh

    def _joint_readout_logits(self, s: Tensor, node_types: Tensor, cand_mask: Tensor) -> Tensor:
        ro = self.model.readout(s, node_types, return_phi=False)
        return pack_joint_readout_logits(ro["fam_logits"], ro["prem_logits"], cand_mask)

    @torch.no_grad()
    def make_batch_with_clean_cache(
        self,
        batch: Arm3BBatch,
        n_passes: int,
    ) -> Arm3BBatch:
        """Run clean target rollout once to cache pre-pass loop states `s_0..s_{T-1}`."""
        dev = self._device()
        nf = batch.node_feats.to(dev)
        nt = batch.node_types.to(dev)
        et = batch.edge_types.to(dev)
        cm = batch.cand_mask.to(dev)

        onehot, nonedge = build_edge_tensors(et)
        e = self.model.prelude(nf, nt)
        core_mask = self.model.core.attn.make_edge_bias(onehot, nonedge)
        s = torch.zeros_like(e)

        states: list[Tensor] = []
        for _ in range(n_passes):
            states.append(s.detach().clone())
            a = self.model.adapter(s, e, radial_scale=1.0)
            s = self.model.core(a, attn_mask=core_mask)

        return Arm3BBatch(
            node_feats=nf,
            node_types=nt,
            edge_types=et,
            cand_mask=cm,
            clean_states=states,
        )

    def sample_clean_window_state(self, batch: Arm3BBatch, tau0: int) -> Tensor:
        if batch.clean_states is None:
            raise ValueError("Arm3BBatch has no cached clean_states for clean_window sampling")
        return batch.clean_states[tau0].clone()

    def rollout(
        self,
        batch: Arm3BBatch,
        n_passes: int,
        pass_offset: int = 0,
        init_state: Tensor | None = None,
    ) -> tuple[dict[int, Tensor], dict[int, Tensor], dict[int, Tensor], Tensor]:
        """Execute `n_passes` tied core iterations starting at `pass_offset`.

        Returns:
          - `readouts[tau]`: `[B, 2, 29]` joint tactic-family + candidate-premise logits.
          - `boundary_states[tau]`: `[B, 28, 96]` post-pass graph node state `s_{tau+1}`.
          - `visible_states[tau]`: `[B, 28, 16]` pre-pass visible projection strictly in `im(P_head)`.
          - `prompt_features`: `[B, 28, 96]` 0-hop prelude representation `e`.
        """
        dev = self._device()
        nf = batch.node_feats.to(dev)
        nt = batch.node_types.to(dev)
        et = batch.edge_types.to(dev)
        cm = batch.cand_mask.to(dev)

        onehot, nonedge = build_edge_tensors(et)
        e = self.model.prelude(nf, nt)
        core_mask = self.model.core.attn.make_edge_bias(onehot, nonedge)
        s = init_state.to(dev) if init_state is not None else torch.zeros_like(e)

        readouts: dict[int, Tensor] = {}
        boundary_states: dict[int, Tensor] = {}
        visible_states: dict[int, Tensor] = {}

        for local_k in range(n_passes):
            tau = pass_offset + local_k
            visible_states[tau] = self._visible_proj(s)
            a = self.model.adapter(s, e, radial_scale=1.0)
            s = self.model.core(a, attn_mask=core_mask)
            readouts[tau] = self._joint_readout_logits(s, nt, cm)
            boundary_states[tau] = s

        return readouts, boundary_states, visible_states, e.float()


@torch.no_grad()
def calibrate_ood_pass_means(
    bpd_model,
    adapter: Arm3BBPDAdapter,
    train_batch: Arm3BBatch,
    *,
    n_passes_train: int,
    n_passes_ood: int,
) -> None:
    """Calibrate clean pass-mean buffers strictly for unseen OOD passes `tau >= n_passes_train`
    using a file-disjoint `train` batch, preserving all trained `tau < n_passes_train` buffers
    and leaving `(V, U)` and CI weights completely untouched.
    """
    if n_passes_ood <= n_passes_train:
        return
    saved: dict[str, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
    for name, w in bpd_model.wrappers.items():
        w._ensure_pass_capacity(n_passes_ood - 1)
        saved[name] = (
            w.mean_comp_acts[:n_passes_train].clone(),
            w.mean_delta_out[:n_passes_train].clone(),
            w.mean_write_rms[:n_passes_train].clone(),
            w.calibrated_passes[:n_passes_train].clone(),
        )
    with bpd_model.target_capture(pass_offset=0, update_means=True, detach_inputs=True):
        adapter.rollout(train_batch, n_passes_ood, 0, None)
    for name, w in bpd_model.wrappers.items():
        mc, md, mr, cal = saved[name]
        w.mean_comp_acts[:n_passes_train].copy_(mc)
        w.mean_delta_out[:n_passes_train].copy_(md)
        w.mean_write_rms[:n_passes_train].copy_(mr)
        w.calibrated_passes[:n_passes_train].copy_(cal)
