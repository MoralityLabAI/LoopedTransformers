"""Authentic `mechinterp.bpd` adapter and pure-carry probe helpers for Arm 2 checkpoints.

Mirrors `mechinterp/bpd/adapters/looped_chase.py`:
  - Wraps the 4 tied core linear layers (`core.attn.qkv`, `core.attn.o`, `core.mlp.w12`, `core.mlp.w3`)
    with `BPDModel(..., ablation=AblationConfig(mode="pass_mean", sphere_rescale=True), init_svd=True)`.
  - Exposes per-pass legal-candidate logits `readouts[tau]` (`[B, 1, N]`, masked to `-1e4` on `~legal`),
    post-pass loop-boundary states `boundary_states[tau]` (`[B, N, D]`),
    pre-pass exact head-rowspace projections `visible_states[tau]` (`[B, N, 16]`, strictly blind to `ker(P_head)`),
    and prelude/carry prompt anchor `prompt_features` (`[B, N, D]`).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def resolve_bpd_repo_root() -> Path:
    """Resolve the read-only external BPD repository via `BPD_REPO_ROOT` env var."""
    env = os.environ.get("BPD_REPO_ROOT")
    if env:
        p = Path(env)
        if p.exists():
            return p
    candidates = [
        Path.home() / "OneDrive" / "Documents" / "GitHub" / "BPD",
        Path.home() / "Documents" / "GitHub" / "BPD",
        Path.home() / "GitHub" / "BPD",
        REPO_ROOT.parent / "BPD",
    ]
    for cand in candidates:
        if (cand / "mechinterp" / "bpd" / "__init__.py").exists():
            return cand
    raise FileNotFoundError(
        "Could not locate BPD repository; set BPD_REPO_ROOT to the repo containing mechinterp/bpd."
    )


def ensure_bpd_on_path() -> Path:
    """Insert `BPD_REPO_ROOT` onto `sys.path` if not already present."""
    root = resolve_bpd_repo_root()
    s_root = str(root)
    if s_root not in sys.path:
        sys.path.insert(0, s_root)
    return root


def resolve_run_root() -> Path:
    """Resolve heavy-artifact run root via `LCGRT_V3_RUN_ROOT` (never hardcodes home paths)."""
    env = os.environ.get("LCGRT_V3_RUN_ROOT")
    if env:
        return Path(env)
    return Path.home() / "lcgrt-v3-runs"


ensure_bpd_on_path()

from mechinterp.bpd.adapters.trm import compute_head_projector_f64  # noqa: E402
from mechinterp.bpd.components import BPDModel, TiedComponentLinear  # noqa: E402
from mechinterp.bpd.config import AblationConfig  # noqa: E402

from lcgrt_v3.arm2_cross_step_cgrt.models import (  # noqa: E402
    N_EDGE_TYPES,
    N_TRANS_FEATS,
    Arm2Example,
    LCGRTv3CarryNet,
    ResetLoopV3Net,
    build_model,
    collate_arm2,
)
from lcgrt_v3.arm2_cross_step_cgrt.train_eval import BacktrackEpisode  # noqa: E402

ARM2_CORE_MODULES: tuple[str, ...] = (
    "core.attn.qkv",
    "core.attn.o",
    "core.mlp.w12",
    "core.mlp.w3",
)


def default_arm2_c_per_module(model: nn.Module, c: int = 16) -> dict[str, int]:
    """Return component-count map for the 4 tied linear projections inside Arm 2's `core`."""
    out: dict[str, int] = {}
    for path in ARM2_CORE_MODULES:
        mod = model.get_submodule(path)
        if not isinstance(mod, (nn.Linear, TiedComponentLinear)):
            raise TypeError(f"Expected nn.Linear at {path!r}, got {type(mod).__name__}")
        out[path] = int(c)
    return out


def load_arm2_checkpoint(
    arch: str,
    seed: int,
    *,
    ckpt_dir: Path | None = None,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Load a saved Arm 2 checkpoint strictly read-only into eval mode."""
    base_dir = ckpt_dir if ckpt_dir is not None else (resolve_run_root() / "arm2")
    ckpt_path = base_dir / f"{arch}_seed{seed}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Saved Arm 2 checkpoint not found: {ckpt_path}")
    model = build_model(arch).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(sd)
    return model.eval()


def build_arm2_bpd_model(
    model: nn.Module,
    *,
    c_per_mod: int = 16,
    max_passes: int = 24,
    ablation: AblationConfig | None = None,
    init_svd: bool = True,
) -> BPDModel:
    """Wrap Arm 2 tied core linears with `BPDModel` using authentic `pass_mean` + `sphere_rescale`."""
    c_map = default_arm2_c_per_module(model, c=c_per_mod)
    abl = ablation if ablation is not None else AblationConfig(mode="pass_mean", sphere_rescale=True)
    return BPDModel(model, c_map, max_passes=max_passes, ablation=abl, init_svd=init_svd)


def _move_carry(carry: Any, device: torch.device) -> Any:
    if carry is None:
        return None
    if isinstance(carry, Tensor):
        return carry.to(device)
    if isinstance(carry, tuple):
        return tuple(_move_carry(x, device) for x in carry)
    if isinstance(carry, list):
        return [_move_carry(x, device) for x in carry]
    return carry


@dataclass
class Arm2BPDBatch:
    """Collated Arm 2 graph batch with optional cross-step carry and cached pre-pass states."""

    batch_dict: dict[str, Tensor]
    prev_carry: Any = None
    zero_carry: bool = False
    clean_states: list[Tensor] | None = None

    def to(self, device: str | torch.device) -> "Arm2BPDBatch":
        dev = torch.device(device)
        return Arm2BPDBatch(
            batch_dict={k: v.to(dev) for k, v in self.batch_dict.items()},
            prev_carry=_move_carry(self.prev_carry, dev),
            zero_carry=self.zero_carry,
            clean_states=[s.to(dev) for s in self.clean_states] if self.clean_states is not None else None,
        )


@contextmanager
def _temporary_clean_target_mode(model: nn.Module):
    """Temporarily run wrapped `TiedComponentLinear` modules in pure target mode without mutating state."""
    saved: list[tuple[TiedComponentLinear, tuple]] = []
    for mod in model.modules():
        if isinstance(mod, TiedComponentLinear):
            state = (
                mod.mode,
                mod.schedule,
                mod.intervention,
                mod.record_inputs,
                mod.update_running_means,
                mod.calls,
                mod.pass_offset,
                list(mod.recorded_inputs),
            )
            saved.append((mod, state))
            mod.mode = "target"
            mod.schedule = None
            mod.intervention = None
            mod.record_inputs = False
            mod.update_running_means = False
            mod.calls = 0
            mod.pass_offset = 0
            mod.recorded_inputs = []
    try:
        yield
    finally:
        for mod, state in saved:
            (
                mod.mode,
                mod.schedule,
                mod.intervention,
                mod.record_inputs,
                mod.update_running_means,
                mod.calls,
                mod.pass_offset,
                mod.recorded_inputs,
            ) = state


class Arm2BPDAdapter:
    """Connects Arm 2 looped models (`LCGRT-v3-Carry`, `Naive-WarmStart-Carry`, `Reset-Loop-v3`)
    to `BPDTrainer`, `train_ci_heads_on_frozen_components`, and loop-specific BPD diagnostics.
    """

    def __init__(self, model: nn.Module) -> None:
        if not isinstance(model, ResetLoopV3Net):
            raise TypeError(f"Arm2BPDAdapter expects ResetLoopV3Net/LCGRTv3CarryNet, got {type(model).__name__}")
        self.model = model
        # Exact rank-16 head rowspace projector on `readout.head_proj.weight` (`[16, D]`),
        # strictly blind to `ker(P_head)` after `readout.norm(s)`.
        v_head, p_head, p_perp = compute_head_projector_f64(model.readout.head_proj.weight)
        self.v_head = v_head
        self.p_head = p_head
        self.p_perp = p_perp
        self.visible_dim = int(v_head.shape[1])
        self.prompt_dim = int(model.d)

    @property
    def device(self) -> torch.device:
        return self.model.readout.head_proj.weight.device

    def visible_projection(self, s: Tensor) -> Tensor:
        """Project `readout.norm(s)` onto `rowspace(head_proj)` -> `[B, N, head_rank]`."""
        vh = self.v_head.to(device=s.device, dtype=torch.float32)
        h = self.model.readout.norm(s).float()
        return h @ vh

    def _prepare_batch(
        self,
        batch: Arm2BPDBatch | dict[str, Tensor],
    ) -> tuple[dict[str, Tensor], Tensor, Tensor, Tensor]:
        dev = self.device
        if isinstance(batch, Arm2BPDBatch):
            b = {k: v.to(dev) for k, v in batch.batch_dict.items()}
            prev_carry = _move_carry(batch.prev_carry, dev)
            zero_carry = batch.zero_carry
        else:
            b = {k: v.to(dev) for k, v in batch.items()}
            prev_carry = None
            zero_carry = False

        e = self.model.prelude(b["x"], b["ttype"])
        if isinstance(self.model, LCGRTv3CarryNet):
            m_prev, h_prev = prev_carry if prev_carry is not None else (None, None)
            has_trans = bool((b["x"][..., -N_TRANS_FEATS:].abs().sum() > 0).item())
            if prev_carry is not None or has_trans:
                m_step, _ = self.model.update_carry(m_prev, h_prev, b["x"], zero_carry=zero_carry)
            else:
                m_step = torch.zeros_like(e)
            e_eff = e if zero_carry else (e + self.model.carry_read(m_step))
            s0 = torch.zeros_like(e)
        else:
            e_eff = e
            if getattr(self.model, "warm_start", False) and prev_carry is not None and not zero_carry:
                s0 = prev_carry.detach()
            else:
                s0 = torch.zeros_like(e)

        onehot = torch.nn.functional.one_hot(b["etype"], N_EDGE_TYPES).to(e_eff.dtype)
        mask = self.model.core.attn.make_edge_bias(onehot, b["etype"] == 0)
        return b, e_eff, s0, mask

    @torch.no_grad()
    def make_batch_with_clean_cache(
        self,
        batch_or_exs: Arm2BPDBatch | dict[str, Tensor] | Sequence[Arm2Example],
        n_passes: int,
        *,
        prev_carry: Any = None,
        zero_carry: bool = False,
    ) -> Arm2BPDBatch:
        """Cache clean pre-pass recurrent states `s_tau` (`tau=0..n_passes-1`) for hybrid BPD training."""
        dev = self.device
        if isinstance(batch_or_exs, Arm2BPDBatch):
            base_batch = batch_or_exs.to(dev)
        elif isinstance(batch_or_exs, dict):
            base_batch = Arm2BPDBatch(
                batch_dict={k: v.to(dev) for k, v in batch_or_exs.items()},
                prev_carry=_move_carry(prev_carry, dev),
                zero_carry=zero_carry,
            )
        else:
            b_dict = collate_arm2(list(batch_or_exs), device=str(dev))
            base_batch = Arm2BPDBatch(
                batch_dict=b_dict,
                prev_carry=_move_carry(prev_carry, dev),
                zero_carry=zero_carry,
            )

        with _temporary_clean_target_mode(self.model):
            _, e_eff, s, mask = self._prepare_batch(base_batch)
            states: list[Tensor] = []
            for _ in range(n_passes):
                states.append(s.detach().clone())
                a = self.model.adapter(s, e_eff)
                s = self.model.core(a, attn_mask=mask)

        return Arm2BPDBatch(
            batch_dict=base_batch.batch_dict,
            prev_carry=base_batch.prev_carry,
            zero_carry=base_batch.zero_carry,
            clean_states=states,
        )

    def sample_clean_window_state(self, batch: Arm2BPDBatch, tau0: int) -> Tensor:
        if batch.clean_states is None:
            raise ValueError("Arm2BPDBatch has no cached clean_states for clean_window sampling")
        return batch.clean_states[tau0].clone()

    def rollout(
        self,
        batch: Arm2BPDBatch | dict[str, Tensor],
        n_passes: int,
        pass_offset: int = 0,
        init_state: Tensor | None = None,
    ) -> tuple[dict[int, Tensor], dict[int, Tensor], dict[int, Tensor], Tensor]:
        """Run `n_passes` core passes returning `(readouts, boundary_states, visible_states, prompt_features)`."""
        b, e_eff, default_s0, mask = self._prepare_batch(batch)
        s = init_state.to(self.device) if init_state is not None else default_s0

        readouts: dict[int, Tensor] = {}
        boundary_states: dict[int, Tensor] = {}
        visible_states: dict[int, Tensor] = {}

        for local_k in range(n_passes):
            tau = pass_offset + local_k
            visible_states[tau] = self.visible_projection(s)
            a = self.model.adapter(s, e_eff)
            s = self.model.core(a, attn_mask=mask)
            ro = self.model.readout(s, b["main"], b["legal"])
            readouts[tau] = ro["logits"].unsqueeze(1)  # [B, 1, N]
            boundary_states[tau] = s

        return readouts, boundary_states, visible_states, e_eff.float()


class ResettingBPDModelProxy(nn.Module):
    """Forwards calls to an Arm 2 model wrapped by `BPDModel`, resetting pass counters every step.

    Essential when evaluating multi-step proof search (`search_theorem`) or multi-step carry
    episodes under an active `bpd_model.intervene(...)` context so `tau` restarts at 0 on
    each new proof step instead of accumulating across search expansions.
    """

    def __init__(self, bpd_model: BPDModel) -> None:
        super().__init__()
        self.bpd_model = bpd_model
        self.model = bpd_model.target_model
        self.name = getattr(self.model, "name", "Arm2BPD")
        self.d = getattr(self.model, "d", 80)
        self.warm_start = getattr(self.model, "warm_start", False)

    def make_core_mask(self, etype: Tensor) -> Tensor:
        return self.model.make_core_mask(etype)

    def forward(self, *args, **kwargs):
        self.bpd_model.reset_wrappers(pass_offset=0)
        return self.model(*args, **kwargs)


def _zero_transient_example(ex: Arm2Example) -> Arm2Example:
    """Return a copy of `ex` with all 5 transient transition-feedback channels zeroed."""
    x_clean = ex.x.copy()
    x_clean[:, -N_TRANS_FEATS:] = 0.0
    return Arm2Example(
        ag=ex.ag,
        x=x_clean,
        ttype=ex.ttype,
        etype=ex.etype,
        main=ex.main,
        legal=ex.legal,
        optimal=ex.optimal,
        atom_label=ex.atom_label,
        depth=ex.depth,
        tid=ex.tid,
    )


@torch.no_grad()
def build_carry_probe_batches(
    model: nn.Module,
    bt_episodes: Sequence[BacktrackEpisode],
    *,
    K_roll: int = 8,
    max_episodes: int = 32,
    zero_transient_at_probe: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[Arm2BPDBatch, Arm2BPDBatch]:
    """Roll steps `0..3` of `val_backtrack` episodes to collect real `m_step` / warm-start carry
    at Step 4 (zero-transient-shortcut pure carry) and return `(batch_with_carry, batch_zero_carry)`.
    """
    dev = torch.device(device)
    model.eval()
    eps = [ep for ep in bt_episodes if len(ep.steps) >= 5][:max_episodes]
    if not eps:
        raise ValueError("No length>=5 backtrack episodes supplied")

    probe_exs: list[Arm2Example] = []
    carries_m: list[Tensor] = []
    carries_h: list[Tensor] = []
    carries_s: list[Tensor] = []

    is_protected = isinstance(model, LCGRTv3CarryNet)
    is_warm = bool(getattr(model, "warm_start", False))

    with _temporary_clean_target_mode(model):
        for ep in eps:
            carry = None
            for t in range(4):
                bt = collate_arm2([ep.steps[t]], device=str(dev))
                out = model(bt, K=K_roll, prev_carry=carry)
                carry = out.get("carry_detached", out.get("carry"))
            probe_ex = _zero_transient_example(ep.steps[4]) if zero_transient_at_probe else ep.steps[4]
            probe_exs.append(probe_ex)
            if is_protected and carry is not None:
                m_t, h_t = carry
                carries_m.append(m_t[0].detach().clone())
                carries_h.append(h_t[0].detach().clone())
            elif is_warm and carry is not None:
                carries_s.append(carry[0].detach().clone())

    b_dict = collate_arm2(probe_exs, device=str(dev))
    B, N = b_dict["x"].shape[:2]
    D = int(model.d)

    if is_protected:
        m_pad = torch.zeros((B, N, D), device=dev, dtype=torch.float32)
        h_pad = torch.zeros((B, N, D), device=dev, dtype=torch.float32)
        for i, (m_i, h_i) in enumerate(zip(carries_m, carries_h)):
            n_i = m_i.shape[0]
            m_pad[i, :n_i] = m_i
            h_pad[i, :n_i] = h_i
        prev_carry: Any = (m_pad, h_pad)
    elif is_warm:
        s_pad = torch.zeros((B, N, D), device=dev, dtype=torch.float32)
        for i, s_i in enumerate(carries_s):
            n_i = s_i.shape[0]
            s_pad[i, :n_i] = s_i
        prev_carry = s_pad
    else:
        prev_carry = None

    batch_with = Arm2BPDBatch(batch_dict=b_dict, prev_carry=prev_carry, zero_carry=False)
    batch_zero = Arm2BPDBatch(batch_dict=b_dict, prev_carry=prev_carry, zero_carry=True)
    return batch_with, batch_zero


@torch.no_grad()
def evaluate_pure_carry_audit(
    model: nn.Module,
    bt_episodes: Sequence[BacktrackEpisode],
    *,
    ks: Sequence[int] = (8, 16, 24),
    max_episodes: int = 40,
    device: str | torch.device = "cpu",
) -> dict[str, dict[str, float]]:
    """Zero-transient-shortcut pure cross-step memory audit (exact parity with Arm 2 Section 4A).

    Tests:
      1. `true_hub_recall`: roll Steps 0..3 -> zero all 5 transient channels at Step 4 ->
         accuracy picking the unique true hub (exact S_5 stateless chance = 20.0%).
      2. `dead_hub_avoid`: roll Steps 0..1 (two dead hubs A & B), run an intervening neutral
         Step 4 with transient zeroed, then test Step 1's stage with transient zeroed ->
         accuracy avoiding BOTH dead hubs A & B (exact S_5 stateless chance = 60.0%).
    """
    dev = torch.device(device)
    model.eval()
    eps = [ep for ep in bt_episodes if len(ep.steps) >= 5][:max_episodes]
    results: dict[str, dict[str, float]] = {}

    for K in ks:
        rec_hits: list[int] = []
        rec_zero_hits: list[int] = []
        rec_deltas: list[float] = []
        dead_hits: list[int] = []
        dead_zero_hits: list[int] = []
        dead_deltas: list[float] = []

        for ep in eps:
            # --- 1. True-Hub Recall (Step 4, zero transient) ---
            carry = None
            for t in range(4):
                bt = collate_arm2([ep.steps[t]], device=str(dev))
                out = model(bt, K=K, prev_carry=carry)
                carry = out.get("carry_detached", out.get("carry"))
            ex4 = _zero_transient_example(ep.steps[4])
            b4 = collate_arm2([ex4], device=str(dev))
            leg4 = b4["legal"][0]
            opt4 = b4["optimal"][0]
            y_with = model(b4, K=K, prev_carry=carry, zero_carry=False)["logits"][0]
            y_zero = model(b4, K=K, prev_carry=None, zero_carry=True)["logits"][0]
            rec_deltas.append(float((y_with[leg4] - y_zero[leg4]).abs().mean().item()))
            if opt4.any():
                rec_hits.append(int(bool(opt4[y_with.argmax()].item())))
                rec_zero_hits.append(int(bool(opt4[y_zero.argmax()].item())))

            # --- 2. Multi-Dead-Hub Avoidance (Steps 0..1 -> intervening neutral step -> Step 1 zero-trans) ---
            carry_d = None
            for t in (0, 1):
                bt = collate_arm2([ep.steps[t]], device=str(dev))
                out = model(bt, K=K, prev_carry=carry_d)
                carry_d = out.get("carry_detached", out.get("carry"))
            # Intervening neutral step (zero transient) matching Arm 2 multi-step retention test
            neutral_ex = _zero_transient_example(ep.steps[4])
            b_neut = collate_arm2([neutral_ex], device=str(dev))
            out_n = model(b_neut, K=K, prev_carry=carry_d)
            carry_d = out_n.get("carry_detached", out_n.get("carry"))

            # Probe Stage S_n with zero transient feedback: `optimal` on Step 1 marks all non-dead hubs!
            ex1_zt = _zero_transient_example(ep.steps[1])
            b1 = collate_arm2([ex1_zt], device=str(dev))
            leg1 = b1["legal"][0]
            opt1 = b1["optimal"][0]
            yd_with = model(b1, K=K, prev_carry=carry_d, zero_carry=False)["logits"][0]
            yd_zero = model(b1, K=K, prev_carry=None, zero_carry=True)["logits"][0]
            dead_deltas.append(float((yd_with[leg1] - yd_zero[leg1]).abs().mean().item()))
            if opt1.any():
                dead_hits.append(int(bool(opt1[yd_with.argmax()].item())))
                dead_zero_hits.append(int(bool(opt1[yd_zero.argmax()].item())))

        results[str(K)] = {
            "n_episodes": len(eps),
            "true_hub_recall": round(float(np.mean(rec_hits)), 4) if rec_hits else 0.0,
            "true_hub_recall_zero_carry": round(float(np.mean(rec_zero_hits)), 4) if rec_zero_hits else 0.0,
            "true_hub_logit_delta": round(float(np.mean(rec_deltas)), 5) if rec_deltas else 0.0,
            "dead_hub_avoid": round(float(np.mean(dead_hits)), 4) if dead_hits else 0.0,
            "dead_hub_avoid_zero_carry": round(float(np.mean(dead_zero_hits)), 4) if dead_zero_hits else 0.0,
            "dead_hub_logit_delta": round(float(np.mean(dead_deltas)), 5) if dead_deltas else 0.0,
        }

    return results
