"""Master authentic BPD mechanistic interpretability runner for Arm 2 saved checkpoints.

Runs strictly with real `mechinterp.bpd` primitives (`BPDModel`, `BPDTrainer`,
`train_ci_heads_on_frozen_components`, `extract_schedule`, `classify_transient_sustaining`,
`compute_transition_operator`, `compose_interventional_path`, `rank_sustaining_checkpoint_diffs`,
`apply_sustaining_weight_edit`, `apply_norm_matched_sham_weight_edit`) plus real standalone
Lean 4.19.0 `#print axioms` certification (`lcgrt.certify`).

Heavy artifacts (`bpd_*.pt`, `Cert_bpd_arm2.lean`) are stored strictly under
`$LCGRT_V3_RUN_ROOT/bpd_arm2/`. Zero user-home paths or usernames are ever written to disk.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("LCGRT_LEAN_HOME", r"D:\lean_cgrt\toolchains\lean-4.19.0-windows")
_lean_bin = str(Path(os.environ["LCGRT_LEAN_HOME"]) / "bin")
if _lean_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _lean_bin + os.pathsep + os.environ.get("PATH", "")

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

torch.set_num_threads(2)

from lcgrt import certify  # noqa: E402
from lcgrt_v3.arm2_cross_step_cgrt.benchmark import build_benchmark  # noqa: E402
from lcgrt_v3.arm2_cross_step_cgrt.train_eval import (  # noqa: E402
    build_backtrack_episodes,
    build_single_step_examples,
)
from lcgrt_v3.bpd_mechinterp.arm2.adapter import (  # noqa: E402
    ensure_bpd_on_path,
    load_arm2_checkpoint,
    resolve_run_root,
)
from lcgrt_v3.bpd_mechinterp.arm2.study import (  # noqa: E402
    analyze_taxonomy_carry_and_circuits,
    run_seed17_causal_ablations,
    run_seed17_to_seed29_gate_b4,
    train_and_audit_checkpoint,
)

ensure_bpd_on_path()

OUT_DIR = Path(__file__).resolve().parent


def get_rss_mb() -> tuple[float, float]:
    """Return `(current_rss_mb, peak_rss_mb)` on 64-bit Windows via psapi."""
    if os.name != "nt":
        return 0.0, 0.0

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        ctypes.c_ulong,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return (
            round(pmc.WorkingSetSize / (1024 * 1024), 1),
            round(pmc.PeakWorkingSetSize / (1024 * 1024), 1),
        )
    return 0.0, 0.0


def _pct(x: float) -> str:
    return f"{100.0 * float(x):.1f}%"


def write_report(summary: dict[str, Any], path: Path) -> None:
    """Render concise, high-signal mechanistic interpretability report from verified JSON metrics."""
    rt = summary["runtime"]
    bm = summary["benchmark"]
    cert = summary["certification"]
    p1 = summary["phase1_bpd_and_gaps"]
    p2 = summary["phase2_taxonomy_carry_circuits"]
    abl = summary["phase3_seed17_causal_ablations"]
    b4 = summary["phase3_gate_b4_seed17_to_seed29"]

    ckpts = list(p1.keys())

    lines: list[str] = [
        "# Authentic BPD Mechanistic Interpretability Study — Arm 2 (Deep Proof-Graph Extrapolation & Cross-Step Carry)",
        "",
        "## 1. Execution Receipt & Protocol",
        f"- **Compute & Resource Envelope:** `{rt['device']}` (`{rt['gpu_name']}`), peak CUDA allocated `{rt['peak_cuda_mib']} MiB`, peak host RSS `{rt['peak_rss_mb']} MB` (baseline after torch `{rt['baseline_rss_mb']} MB`, incremental `{rt['incremental_peak_rss_mb']} MB`), total wall time `{rt['timings_s']['total_s']}s`.",
        f"- **Benchmark Discipline (Zero Sealed Overlap):** Deterministically regenerated Arm 2 dev-only splits (`seed=20261217`): `train_dev={bm['splits']['train_dev']['count']}`, `val_id={bm['splits']['val_id']['count']}`, `val_deep_ood={bm['splits']['val_deep_ood']['count']}` (depths 10–14), `val_backtrack={bm['splits']['val_backtrack']['count']}` (exact $S_5$-automorphic POMDP). `{bm['total_unique_wl_hashes']}/{bm['total_theorems']}` unique canonical WL hashes (`strictly_disjoint={bm['strictly_disjoint']}`). All BPD training and pass-mean calibrations used strictly `train_dev`.",
        f"- **Authentic `mechinterp.bpd` Decomposition:** Wrapped all 4 tied core linears (`core.attn.qkv`, `core.attn.o`, `core.mlp.w12`, `core.mlp.w3`) with `BPDModel(..., c_per_mod=16, max_passes=24, ablation=AblationConfig(mode='pass_mean', sphere_rescale=True), init_svd=True)` (`64` shared components/model), trained with `BPDTrainer` (`n_passes=8`, `n_steps=160`, `batch_size=16`, `ci.d_model=64`, hybrid clean-window + closed-loop + `PassSharedPersistentPGD` + Haar rotation null tolerance calibration). `visible_states` projected `readout.norm(s)` onto the exact float64 `head_rank=16` rowspace of `readout.head_proj` (strictly blind to `ker(P_head)`).",
        f"- **Lean 4.19.0 Standalone Certification (`lcgrt/certify.py` + `#print axioms`):** **`{cert['passed']}/{cert['declarations']}` PASSED** (`returncode={cert['returncode']}`, `rejected={cert['n_rejected']}`, `source_sha256={cert['source_sha256']}`, artifact: `$LCGRT_V3_RUN_ROOT/bpd_arm2/Cert_bpd_arm2.lean`).",
        "",
        "---",
        "",
        "## 2. Phase 1: BPD Faithfulness, Zero-Shot OOD Pass Extrapolation (`8 -> 16, 24`), Clock Gap & Visible Gap",
        "",
        "### 2A. BPD Training Convergence & Zero-Shot Pass Extrapolation (`val_deep_ood`, Depths 10–14)",
        "| Checkpoint | Arm 2 OOD `K=24` (`b1/b2`) | Faith Loss | `K=8` Recon / Final KL (Top-1 Agr) | Zero-Shot `K=16` KL (Top-1 Agr) | Zero-Shot `K=24` KL (Top-1 Agr) | Active/Pass (`K=8 -> 24`) | PGD Amp (`shared` vs `per_pass`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    arm2_ood_ref = {
        "LCGRT-v3-Carry_seed17": "100.0% / 100.0%",
        "LCGRT-v3-Carry_seed29": "12.5% / 27.5%",
        "Naive-WarmStart-Carry_seed17": "100.0% / 100.0%",
        "Reset-Loop-v3_seed29": "85.0% / 100.0%",
    }
    for ck in ckpts:
        r = p1[ck]
        e8 = r["ood_pass_generalization_calibrated"]["8"]
        e16 = r["ood_pass_generalization_calibrated"]["16"]
        e24 = r["ood_pass_generalization_calibrated"]["24"]
        pgd = r["pgd_stability"]
        lines.append(
            f"| `{ck}` | {arm2_ood_ref.get(ck, '—')} | `{r['final_train_step']['faith_loss']:.5f}` | "
            f"`{e8['recon_loss']:.4f}` / `{e8['final_kl']:.4f}` ({_pct(e8['top1_agreement'])}) | "
            f"`{e16['final_kl']:.4f}` ({_pct(e16['top1_agreement'])}) | "
            f"`{e24['final_kl']:.4f}` ({_pct(e24['top1_agreement'])}) | "
            f"`{e8['mean_active_per_pass']:.1f} -> {e24['mean_active_per_pass']:.1f}` | "
            f"`{pgd['shared_amplification']:.2f}x` vs `{pgd['per_pass_amplification']:.2f}x` |"
        )

    lines += [
        "",
        "### 2B. Frozen-`(V, U)` Clock Gap (`state_only - state_plus_clock`) & Visible Gap (`visible_only - state_only`)",
        "Positive **Clock Gap** = explicit pass clock improves reconstruction over state alone (clock-addressed computation). Positive **Visible Gap** = `ker(P_head)` dark-fiber state carries causal routing information inaccessible from `(e_eff, V_tau)` alone.",
        "",
        "| Checkpoint | Regime | `state_only` Recon (KL) | `state_plus_clock` Recon (KL) | `visible_only` Recon (KL) | **Clock Gap** (Recon / Final KL) | **Visible Gap** (Recon / Final KL) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ck in ckpts:
        regs = p1[ck]["ci_gaps_by_regime"]
        for reg_name in ("val_id_K8", "val_deep_ood_K8", "val_deep_ood_K16", "val_deep_ood_K24", "val_backtrack_carry_K8"):
            if reg_name not in regs:
                continue
            rg = regs[reg_name]
            v = rg["variants"]
            g = rg["gaps"]
            lines.append(
                f"| `{ck}` | `{reg_name}` | "
                f"`{v['state_only']['recon_loss']:.4f}` (`{v['state_only']['final_kl']:.4f}`) | "
                f"`{v['state_plus_clock']['recon_loss']:.4f}` (`{v['state_plus_clock']['final_kl']:.4f}`) | "
                f"`{v['visible_only']['recon_loss']:.4f}` (`{v['visible_only']['final_kl']:.4f}`) | "
                f"`{g['clock_gap_recon']:+.4f}` / `{rg['clock_gap_final_kl']:+.4f}` | "
                f"`{g['visible_gap_recon']:+.4f}` / `{rg['visible_gap_final_kl']:+.4f}` |"
            )

    lines += [
        "",
        "---",
        "",
        "## 3. Phase 2: Loop-Specific BPD Taxonomy, POMDP Carry Localization & Wave-Propagation Circuits",
        "",
        "### 3A. Component Role Distribution (`64` Shared Components = `4 × 16`, `n_rotations=4` Haar Null)",
        "| Checkpoint | Eval Split (`K`) | Canonical (`min_eff=1e-2, r=2.0`): Sust / Trans / Bottl / Inert | Sensitivity (`1e-3, r=1.5`): Sust / Trans / Bottl / Inert | Stationary Frac | Mean Duty | Switch Rate |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ck in ckpts:
        t = p2[ck]
        for sp_key, sch_key in [
            ("val_deep_ood_K16", "val_deep_ood_K16"),
            ("val_deep_ood_K8", "val_deep_ood_K8"),
            ("val_backtrack_carry_K8", "val_backtrack_with_carry_K8"),
        ]:
            rc = t["role_counts_canonical_1e2"][sp_key]
            rs = t["role_counts_sensitivity_1e3_r1.5"][sp_key]
            sc = t["schedule_summary"][sch_key]
            lines.append(
                f"| `{ck}` | `{sp_key}` | "
                f"{rc['sustaining']} / {rc['transient']} / {rc['bottleneck']} / {rc['inert']} | "
                f"{rs['sustaining']} / {rs['transient']} / {rs['bottleneck']} / {rs['inert']} | "
                f"{_pct(sc['stationary_fraction'])} | `{sc['mean_duty_cycle']:.3f}` | `{sc['mean_switch_rate']:.4f}` |"
            )

    lines += [
        "",
        "### 3B. POMDP Carry (`m_step` vs `zero_carry`) vs Deep Wave Propagation Localization (`LCGRT-v3-Carry_seed17`)",
    ]
    t17 = p2["LCGRT-v3-Carry_seed17"]
    c17 = t17["carry_vs_deep_correlations"]
    lines += [
        f"- **Cross-Component Correlations (64 components, `Seed 17`):** Spearman(`deep_KL_K16`, `carry_KL_K8`) = `{c17['spearman_deep_kl_vs_carry_kl']:+.4f}` (Pearson = `{c17['pearson_deep_kl_vs_carry_kl']:+.4f}`), Spearman(`deep_KL_K16`, `carry_act_shift_rms`) = `{c17['spearman_deep_kl_vs_carry_act_shift']:+.4f}`, Spearman(`deep_duty_K16`, `carry_gate_shift_L1`) = `{c17['spearman_deep_duty_vs_carry_gate_shift']:+.4f}`.",
        "",
        "**Top Deep-Wave Sustaining/Active Components (`val_deep_ood`, `K=16`):**",
        "| Component | Deep Role (`K=16`) | Deep Net KL | Deep Raw KL | Sustain Amp | Deep Duty | Carry Gate Shift `L1` | Carry Act RMS | Carry Ablation KL | Carry Selectivity |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in t17["top_deep_components_k16"][:6]:
        lines.append(
            f"| `{row['module']}[{row['component']}]` | `{row['deep_role_k16']}` | `{row['deep_net_all_kl_k16']:.5f}` | "
            f"`{row['deep_raw_all_kl_k16']:.5f}` | `{row['deep_sustain_amp_k16']:.2f}x` | `{row['deep_duty_k16']:.3f}` | "
            f"`{row['carry_gate_shift_l1']:.5f}` | `{row['carry_act_shift_rms']:.4f}` | `{row['carry_ablation_raw_kl']:.5f}` | `{row['carry_selectivity']:+.2f}` |"
        )

    lines += [
        "",
        "**Top Carry-Selective Components (`val_backtrack`, `m_step` Active vs Zeroed):**",
        "| Component | Deep Role (`K=16`) | Carry Role (`K=8`) | Carry Ablation KL | Carry Gate Shift `L1` | Carry Act RMS | Deep Raw KL (`K=16`) | Carry Selectivity |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in t17["top_carry_selective_components"][:6]:
        lines.append(
            f"| `{row['module']}[{row['component']}]` | `{row['deep_role_k16']}` | `{row['carry_role_k8']}` | "
            f"`{row['carry_ablation_raw_kl']:.5f}` | `{row['carry_gate_shift_l1']:.5f}` | `{row['carry_act_shift_rms']:.4f}` | "
            f"`{row['deep_raw_all_kl_k16']:.5f}` | `{row['carry_selectivity']:+.2f}` |"
        )

    lines += [
        "",
        "### 3C. Transition Operator & Nonlinear Interventional Path Mediation (`compose_interventional_path`)",
        "| Checkpoint | Circuit Path | Start Pass | Direct Source Effect | Interventional Mediated | First-Order Chain Product | **Transport Discrepancy** |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ck in ("LCGRT-v3-Carry_seed17", "LCGRT-v3-Carry_seed29", "Naive-WarmStart-Carry_seed17", "Reset-Loop-v3_seed29"):
        if ck not in p2:
            continue
        for pr in p2[ck]["transition_circuit"]["interventional_paths"]:
            p_str = " → ".join(f"`{x}`" for x in pr["path"])
            lines.append(
                f"| `{ck}` | {p_str} | {pr['start_pass']} | `{pr['direct_source_effect']:.5f}` | "
                f"`{pr['interventional_mediated_effect']:.5f}` | `{pr['first_order_chain_product']:.5f}` | "
                f"**`{pr['transport_discrepancy']:.5f}`** |"
            )

    lines += [
        "",
        "---",
        "",
        "## 4. Phase 3: Gate B4 on Lean — Causal Ablations, Double Dissociation & Sustaining Weight Edit (`Seed 17 → Seed 29`)",
        "",
        "### 4A. Causal Component Ablations & Carry-vs-Depth Double Dissociation on `LCGRT-v3-Carry_seed17`",
        "| Condition | Components Ablated | `val_deep_ood` `K=16` (`b1/b2`) | `val_deep_ood` `K=24` (`b1/b2`) | Pure Carry Recall `K=16 / K=24` (Chance 20%) | Pure Dead-Hub Avoid `K=16 / K=24` (Chance 60%) | `val_backtrack` DFS `K=24` `b2` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    base17 = abl["baseline"]
    lines.append(
        f"| **Baseline (Clean Seed 17)** | — | "
        f"**{_pct(base17['val_deep_ood']['16']['b1'])} / {_pct(base17['val_deep_ood']['16']['b2'])}** | "
        f"**{_pct(base17['val_deep_ood']['24']['b1'])} / {_pct(base17['val_deep_ood']['24']['b2'])}** | "
        f"**{_pct(base17['val_backtrack_pure_carry']['16']['true_hub_recall'])} / {_pct(base17['val_backtrack_pure_carry']['24']['true_hub_recall'])}** | "
        f"**{_pct(base17['val_backtrack_pure_carry']['16']['dead_hub_avoid'])} / {_pct(base17['val_backtrack_pure_carry']['24']['dead_hub_avoid'])}** | "
        f"**{_pct(base17['val_backtrack_dfs_Kmax']['b2'])}** |"
    )
    for k_str, k_dict in abl["by_k"].items():
        for gname in ("sustaining", "transient", "inert", "carry_selective", "carry_top"):
            if gname not in k_dict:
                continue
            gd = k_dict[gname]
            ev = gd["eval"]
            comps_s = ", ".join(f"`{c}`" for c in gd["components"])
            lines.append(
                f"| `k={k_str}` `{gname}` (wt-ablate) | {comps_s} | "
                f"{_pct(ev['val_deep_ood']['16']['b1'])} / {_pct(ev['val_deep_ood']['16']['b2'])} | "
                f"{_pct(ev['val_deep_ood']['24']['b1'])} / {_pct(ev['val_deep_ood']['24']['b2'])} | "
                f"{_pct(ev['val_backtrack_pure_carry']['16']['true_hub_recall'])} / {_pct(ev['val_backtrack_pure_carry']['24']['true_hub_recall'])} | "
                f"{_pct(ev['val_backtrack_pure_carry']['16']['dead_hub_avoid'])} / {_pct(ev['val_backtrack_pure_carry']['24']['dead_hub_avoid'])} | "
                f"{_pct(ev['val_backtrack_dfs_Kmax']['b2'])} |"
            )
        sh = k_dict["norm_matched_sham"]["agg"]
        lines.append(
            f"| `k={k_str}` `norm_matched_sham` (3 seeds) | Random rank-{k_str} (`||ΔW||_F` matched) | "
            f"{_pct(sh['val_deep_ood']['16']['b1_mean'])} / {_pct(sh['val_deep_ood']['16']['b2_mean'])} | "
            f"{_pct(sh['val_deep_ood']['24']['b1_mean'])} / {_pct(sh['val_deep_ood']['24']['b2_mean'])} | "
            f"{_pct(sh['val_backtrack_pure_carry']['16']['true_hub_recall_mean'])} / {_pct(sh['val_backtrack_pure_carry']['24']['true_hub_recall_mean'])} | "
            f"{_pct(sh['val_backtrack_pure_carry']['16']['dead_hub_avoid_mean'])} / {_pct(sh['val_backtrack_pure_carry']['24']['dead_hub_avoid_mean'])} | "
            f"{_pct(sh['val_backtrack_dfs_Kmax_b2_mean'])} |"
        )
        if "online_pass_mean_sphere_ablation" in k_dict:
            for gname, ev in k_dict["online_pass_mean_sphere_ablation"].items():
                lines.append(
                    f"| `k={k_str}` `{gname}` (pass-mean+sphere) | Online `BPDModel.intervene` | "
                    f"{_pct(ev['val_deep_ood']['16']['b1'])} / {_pct(ev['val_deep_ood']['16']['b2'])} | "
                    f"{_pct(ev['val_deep_ood']['24']['b1'])} / {_pct(ev['val_deep_ood']['24']['b2'])} | "
                    f"{_pct(ev['val_backtrack_pure_carry']['16']['true_hub_recall'])} / {_pct(ev['val_backtrack_pure_carry']['24']['true_hub_recall'])} | "
                    f"{_pct(ev['val_backtrack_pure_carry']['16']['dead_hub_avoid'])} / {_pct(ev['val_backtrack_pure_carry']['24']['dead_hub_avoid'])} | "
                    f"{_pct(ev['val_backtrack_dfs_Kmax']['b2'])} |"
                )

    lines += [
        "",
        "### 4B. Gate B4 Sustaining Checkpoint Diff & Weight Edit (`Seed 17 → Seed 29`) + Procrustes Gauge Audit",
        f"- **Strict Sustaining Diffs (`rank_sustaining_checkpoint_diffs`):** `{b4['strict_sustaining_diff_count']}` sustaining components ranked from `Seed 17` against `Seed 29`.",
        "",
        "| Edit on `LCGRT-v3-Carry_seed29` | `val_id` `K=8` (`b1/b2`) | `val_deep_ood` `K=16` (`b1/b2`) | `val_deep_ood` `K=24` (`b1/b2`) |",
        "|---|---:|---:|---:|",
    ]
    bs29 = b4["baseline_seed29"]
    lines.append(
        f"| **Unchanged `Seed 29` Baseline** | {_pct(bs29['val_id_K8']['b1'])} / {_pct(bs29['val_id_K8']['b2'])} | "
        f"{_pct(bs29['val_deep_ood_K16']['b1'])} / {_pct(bs29['val_deep_ood_K16']['b2'])} | "
        f"{_pct(bs29['val_deep_ood_K24']['b1'])} / {_pct(bs29['val_deep_ood_K24']['b2'])} |"
    )
    for ename, ed in b4["direct_weight_edits"].items():
        ev = ed["eval"]
        lines.append(
            f"| `{ename}` (Direct BPD Edit) | {_pct(ev['val_id_K8']['b1'])} / {_pct(ev['val_id_K8']['b2'])} | "
            f"{_pct(ev['val_deep_ood_K16']['b1'])} / {_pct(ev['val_deep_ood_K16']['b2'])} | "
            f"{_pct(ev['val_deep_ood_K24']['b1'])} / {_pct(ev['val_deep_ood_K24']['b2'])} |"
        )
    if b4["reverse_sign_k4"] is not None:
        ev = b4["reverse_sign_k4"]
        lines.append(
            f"| `reverse_sign_k4` (`α = -1.0`) | {_pct(ev['val_id_K8']['b1'])} / {_pct(ev['val_id_K8']['b2'])} | "
            f"{_pct(ev['val_deep_ood_K16']['b1'])} / {_pct(ev['val_deep_ood_K16']['b2'])} | "
            f"{_pct(ev['val_deep_ood_K24']['b1'])} / {_pct(ev['val_deep_ood_K24']['b2'])} |"
        )
    if b4["norm_matched_sham_k4"] is not None:
        sh = b4["norm_matched_sham_k4"]
        lines.append(
            f"| `norm_matched_sham_k4` (3 seeds) | {_pct(sh['val_id_K8']['b1_mean'])} / {_pct(sh['val_id_K8']['b2_mean'])} | "
            f"{_pct(sh['val_deep_ood_K16']['b1_mean'])} / {_pct(sh['val_deep_ood_K16']['b2_mean'])} | "
            f"{_pct(sh['val_deep_ood_K24']['b1_mean'])} / {_pct(sh['val_deep_ood_K24']['b2_mean'])} |"
        )
    pg = b4["procrustes_gauge_audit"]
    for pname, ped in pg["procrustes_aligned_weight_edits"].items():
        ev = ped["eval"]
        lines.append(
            f"| `{pname}` (Procrustes-Gauge-Aligned) | {_pct(ev['val_id_K8']['b1'])} / {_pct(ev['val_id_K8']['b2'])} | "
            f"{_pct(ev['val_deep_ood_K16']['b1'])} / {_pct(ev['val_deep_ood_K16']['b2'])} | "
            f"{_pct(ev['val_deep_ood_K24']['b1'])} / {_pct(ev['val_deep_ood_K24']['b2'])} |"
        )

    lines += [
        "",
        "**Cross-Seed Representation & Sustaining-Subspace Procrustes Audit (`Seed 17 ↔ Seed 29`):**",
        f"- Final residual state alignment on `train_dev` (`K=8`): raw unaligned $R^2$ = **`{pg['state_r2_unaligned']:.4f}`** → Orthogonal Procrustes aligned $R^2$ = **`{pg['state_r2_procrustes_aligned']:.4f}`**.",
        "",
        "| Module | Input $R^2$ (Raw → Procrustes) | Output $R^2$ (Raw → Procrustes) | Top-4 Read `V` Overlap (Raw → Procrustes) | Top-4 Write `U` Overlap (Raw → Procrustes) |",
        "|---|---:|---:|---:|---:|",
    ]
    for mod_name, ov in pg["subspace_overlap_by_module"].items():
        io = pg["module_io_r2"][mod_name]
        lines.append(
            f"| `{mod_name}` | `{io['input_r2_unaligned']:.3f}` → `{io['input_r2_procrustes']:.3f}` | "
            f"`{io['output_r2_unaligned']:.3f}` → `{io['output_r2_procrustes']:.3f}` | "
            f"`{ov['raw_read_V_overlap']:.3f}` → **`{ov['procrustes_read_V_overlap']:.3f}`** | "
            f"`{ov['raw_write_U_overlap']:.3f}` → **`{ov['procrustes_write_U_overlap']:.3f}`** |"
        )

    lines += [
        "",
        "---",
        "",
        "## 5. Standalone Lean 4.19.0 Certification Receipt",
        f"- **Lean Version:** `{cert['lean_version']}`",
        f"- **Declarations Certified:** **`{cert['passed']}/{cert['declarations']}` PASSED** (`returncode={cert['returncode']}`, `timed_out={cert['timed_out']}`, `rejected={cert['n_rejected']}`, zero axioms via `#print axioms`).",
        f"- **Source SHA-256:** `{cert['source_sha256']}`",
        "- **Artifact Locations:** code, unit tests, `summary.json`, and `REPORT.md` in `lcgrt_v3/bpd_mechinterp/arm2/`; heavy BPD checkpoints and `Cert_bpd_arm2.lean` in `$LCGRT_V3_RUN_ROOT/bpd_arm2/`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--n-passes", type=int, default=8)
    ap.add_argument("--c-per-mod", type=int, default=16)
    ap.add_argument("--n-steps", type=int, default=160)
    ap.add_argument("--ci-head-steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-rotations", type=int, default=4)
    args = ap.parse_args()

    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    baseline_rss_mb, _ = get_rss_mb()

    run_root = resolve_run_root()
    ckpt_dir = run_root / "arm2"
    heavy_out_dir = run_root / "bpd_arm2"
    heavy_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[BPD-Arm2] Starting authentic BPD study on device={device} ({gpu_name}) | RSS={baseline_rss_mb} MB", flush=True)

    # 1. Regenerate exact deterministic seed=20261217 dev splits (zero sealed overlap)
    t0 = time.perf_counter()
    bm = build_benchmark(20261217)
    train_single_exs = build_single_step_examples(bm.records["train_dev"])
    train_bt_eps = build_backtrack_episodes(bm.records["train_dev"], seed=20261217, obs_radius=0)
    val_id_exs = build_single_step_examples(bm.records["val_id"])
    val_deep_exs = build_single_step_examples(bm.records["val_deep_ood"])
    val_bt_eps = build_backtrack_episodes(bm.records["val_backtrack"], seed=2026, obs_radius=0)
    timings["benchmark_s"] = round(time.perf_counter() - t0, 2)

    thm_by_tid = {t.tid: t for sp_thms in bm.splits.values() for t in sp_thms}
    certified_pool: dict[tuple[str, tuple[str, ...]], tuple[str, Any, list[str]]] = {}
    print(
        f"[BPD-Arm2] Splits ready in {timings['benchmark_s']}s: "
        f"train_exs={len(train_single_exs)}, val_deep_exs={len(val_deep_exs)}, val_bt_eps={len(val_bt_eps)}",
        flush=True,
    )

    # 2. Phase 1 + Phase 2 across the killer-contrast checkpoints (+ Reset-Loop-v3_seed29)
    specs = [
        ("LCGRT-v3-Carry_seed17", "LCGRT-v3-Carry", 17),
        ("LCGRT-v3-Carry_seed29", "LCGRT-v3-Carry", 29),
        ("Naive-WarmStart-Carry_seed17", "Naive-WarmStart-Carry", 17),
        ("Reset-Loop-v3_seed29", "Reset-Loop-v3", 29),
    ]

    phase1_reports: dict[str, Any] = {}
    phase2_reports: dict[str, Any] = {}
    kept_bundles: dict[str, Any] = {}
    kept_tax: dict[str, Any] = {}
    clean_models: dict[str, torch.nn.Module] = {}

    t_p12 = time.perf_counter()
    for label, arch, sd in specs:
        print(f"\n[BPD-Arm2] === Checkpoint: {label} ===", flush=True)
        m_clean = load_arm2_checkpoint(arch, sd, ckpt_dir=ckpt_dir, device="cpu")
        if label in ("LCGRT-v3-Carry_seed17", "LCGRT-v3-Carry_seed29"):
            clean_models[label] = m_clean
        m_work = load_arm2_checkpoint(arch, sd, ckpt_dir=ckpt_dir, device=device)

        bundle = train_and_audit_checkpoint(
            m_work,
            label=label,
            train_single_exs=train_single_exs,
            train_bt_episodes=train_bt_eps,
            val_id_exs=val_id_exs,
            val_deep_exs=val_deep_exs,
            val_bt_episodes=val_bt_eps,
            n_passes=args.n_passes,
            ood_passes=(16, 24),
            c_per_mod=args.c_per_mod,
            n_steps=args.n_steps,
            ci_head_steps=args.ci_head_steps,
            batch_size=args.batch_size,
            ci_d_model=64,
            ci_n_blocks=2,
            pgd_steps_grid=(0, 2, 5, 20, 80),
            device=device,
            seed=sd,
        )
        phase1_reports[label] = bundle["report"]

        # Save heavy BPD decomposition & CI weights off-repo
        torch.save(
            {
                "label": label,
                "bpd_wrappers": bundle["bpd_model"].state_dict(),
                "ci_net": bundle["trainer"].ci_net.state_dict(),
                "frozen_ci_nets": {k: v.state_dict() for k, v in bundle["trained_ci_nets"].items()},
            },
            heavy_out_dir / f"bpd_{label}.pt",
        )

        g_tr = bundle["report"]["ci_gaps_by_regime"][f"val_deep_ood_K{args.n_passes}"]["gaps"]
        g16 = bundle["report"]["ci_gaps_by_regime"]["val_deep_ood_K16"]["gaps"]
        o24 = bundle["report"]["ood_pass_generalization_calibrated"]["24"]
        print(
            f"  [Phase 1] {label}: {bundle['report']['train_seconds']}s | "
            f"OOD K24 KL={o24['final_kl']:.4f} (agr={o24['top1_agreement']*100:.1f}%) | "
            f"K{args.n_passes} ClockGap={g_tr['clock_gap_recon']:+.4f} VisGap={g_tr['visible_gap_recon']:+.4f} | "
            f"K16 ClockGap={g16['clock_gap_recon']:+.4f} VisGap={g16['visible_gap_recon']:+.4f}",
            flush=True,
        )

        tax = analyze_taxonomy_carry_and_circuits(
            bundle,
            k_deep=16,
            k_bt=args.n_passes,
            n_rotations=args.n_rotations,
            min_effect=1e-2,
            sustain_ratio=2.0,
            top_k_per_mod_transition=2,
            seed=sd,
        )
        phase2_reports[label] = tax["report"]
        rc16 = tax["report"]["role_counts_canonical_1e2"]["val_deep_ood_K16"]
        rs16 = tax["report"]["role_counts_sensitivity_1e3_r1.5"]["val_deep_ood_K16"]
        corr = tax["report"]["carry_vs_deep_correlations"]
        print(
            f"  [Phase 2] {label}: {tax['report']['elapsed_s']}s | "
            f"Roles K16 (1e-2)={rc16} | (1e-3)={rs16} | "
            f"Spearman(deep,carry)={corr['spearman_deep_kl_vs_carry_kl']:+.3f} | "
            f"TransOp max={tax['report']['transition_circuit']['matrix_max']:.4f}",
            flush=True,
        )

        if label in ("LCGRT-v3-Carry_seed17", "LCGRT-v3-Carry_seed29"):
            kept_bundles[label] = bundle
            kept_tax[label] = tax
        else:
            del bundle, tax, m_work
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    timings["phase1_and_2_s"] = round(time.perf_counter() - t_p12, 2)

    # 3. Phase 3A: Causal Ablations & Double Dissociation on LCGRT-v3-Carry_seed17
    print("\n[BPD-Arm2] === Phase 3A: Seed 17 Causal Ablations & Carry-vs-Depth Double Dissociation ===", flush=True)
    t0 = time.perf_counter()
    abl_res = run_seed17_causal_ablations(
        clean_models["LCGRT-v3-Carry_seed17"],
        kept_bundles["LCGRT-v3-Carry_seed17"]["bpd_model"],
        kept_tax["LCGRT-v3-Carry_seed17"]["comp_table"],
        bm.records["val_deep_ood"],
        bm.records["val_backtrack"],
        val_bt_eps,
        thm_by_tid,
        certified_pool,
        ks_ablate=(2, 4),
        eval_K_list=(16, 24),
        sham_seeds=(101, 202, 303),
        device=device,
    )
    timings["phase3a_ablations_s"] = round(time.perf_counter() - t0, 2)
    b17_d24 = abl_res["baseline"]["val_deep_ood"]["24"]
    s4_d24 = abl_res["by_k"]["4"]["sustaining"]["eval"]["val_deep_ood"]["24"]
    i4_d24 = abl_res["by_k"]["4"]["inert"]["eval"]["val_deep_ood"]["24"]
    c4_d24 = abl_res["by_k"]["4"]["carry_selective"]["eval"]["val_deep_ood"]["24"]
    sh4_d24 = abl_res["by_k"]["4"]["norm_matched_sham"]["agg"]["val_deep_ood"]["24"]
    print(
        f"  [Phase 3A] Done in {timings['phase3a_ablations_s']}s | val_deep_ood K24 b1/b2: "
        f"Base={b17_d24['b1']*100:.1f}/{b17_d24['b2']*100:.1f}% | "
        f"Sust-4={s4_d24['b1']*100:.1f}/{s4_d24['b2']*100:.1f}% | "
        f"Inert-4={i4_d24['b1']*100:.1f}/{i4_d24['b2']*100:.1f}% | "
        f"CarrySel-4={c4_d24['b1']*100:.1f}/{c4_d24['b2']*100:.1f}% | "
        f"Sham-4={sh4_d24['b1_mean']*100:.1f}/{sh4_d24['b2_mean']*100:.1f}%",
        flush=True,
    )

    # 4. Phase 3B: Gate B4 Sustaining Weight Edit (Seed 17 -> Seed 29) + Procrustes Audit
    print("\n[BPD-Arm2] === Phase 3B: Gate B4 Sustaining Diff/Edit (Seed 17 -> Seed 29) + Procrustes ===", flush=True)
    t0 = time.perf_counter()
    b4_res = run_seed17_to_seed29_gate_b4(
        clean_models["LCGRT-v3-Carry_seed17"],
        clean_models["LCGRT-v3-Carry_seed29"],
        kept_bundles["LCGRT-v3-Carry_seed17"]["bpd_model"],
        kept_bundles["LCGRT-v3-Carry_seed29"]["bpd_model"],
        kept_tax["LCGRT-v3-Carry_seed17"]["roles_deep_k16"],
        kept_tax["LCGRT-v3-Carry_seed29"]["roles_deep_k16"],
        train_single_exs,
        bm.records["val_id"],
        bm.records["val_deep_ood"],
        thm_by_tid,
        certified_pool,
        sham_seeds=(101, 202, 303),
        device=device,
    )
    timings["phase3b_gate_b4_s"] = round(time.perf_counter() - t0, 2)
    bs29 = b4_res["baseline_seed29"]["val_deep_ood_K24"]
    pg = b4_res["procrustes_gauge_audit"]
    print(
        f"  [Phase 3B] Done in {timings['phase3b_gate_b4_s']}s | Seed 29 Base K24={bs29['b1']*100:.1f}/{bs29['b2']*100:.1f}% | "
        f"State R2 raw={pg['state_r2_unaligned']:.3f} -> Procrustes={pg['state_r2_procrustes_aligned']:.3f}",
        flush=True,
    )

    # 5. Standalone Real Lean 4.19.0 Certification (Single-Process, Zero Axioms)
    print(f"\n[BPD-Arm2] === Phase 4: Real Lean 4.19.0 Certification of {len(certified_pool)} Unique Proofs ===", flush=True)
    t0 = time.perf_counter()
    cert_items = [
        (f"{tid}_bpd_{idx:04d}", thm, script)
        for idx, (tid, thm, script) in enumerate(certified_pool.values())
    ]
    cert_receipt = certify.certify(cert_items, timeout=300, keep=heavy_out_dir / "Cert_bpd_arm2.lean")
    timings["lean_cert_s"] = round(time.perf_counter() - t0, 2)
    timings["total_s"] = round(time.perf_counter() - t_start, 2)

    rss_end, peak_rss = get_rss_mb()
    peak_cuda_mib = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )

    print(
        f"[BPD-Arm2] Lean Certification: {cert_receipt['passed']}/{cert_receipt['declarations']} PASSED "
        f"(rc={cert_receipt['returncode']}, rejected={len(cert_receipt['rejected'])}, "
        f"sha256={cert_receipt['source_sha256'][:16]}...) | "
        f"Total={timings['total_s']}s | Peak RSS={peak_rss} MB | Peak CUDA={peak_cuda_mib} MiB",
        flush=True,
    )

    summary = {
        "campaign": "Authentic BPD Mechanistic Interpretability — Lean-CGRT v3 Arm 2",
        "runtime": {
            "device": device,
            "gpu_name": gpu_name,
            "peak_cuda_mib": peak_cuda_mib,
            "baseline_rss_mb": baseline_rss_mb,
            "rss_end_mb": rss_end,
            "peak_rss_mb": peak_rss,
            "incremental_peak_rss_mb": round(max(0.0, peak_rss - baseline_rss_mb), 1),
            "timings_s": timings,
        },
        "benchmark": bm.summary(),
        "phase1_bpd_and_gaps": phase1_reports,
        "phase2_taxonomy_carry_circuits": phase2_reports,
        "phase3_seed17_causal_ablations": abl_res,
        "phase3_gate_b4_seed17_to_seed29": b4_res,
        "certification": {
            "lean_version": cert_receipt["lean_version"],
            "returncode": cert_receipt["returncode"],
            "timed_out": cert_receipt["timed_out"],
            "source_sha256": cert_receipt["source_sha256"],
            "declarations": cert_receipt["declarations"],
            "passed": cert_receipt["passed"],
            "n_rejected": len(cert_receipt["rejected"]),
            "cert_lean_path": "$LCGRT_V3_RUN_ROOT/bpd_arm2/Cert_bpd_arm2.lean",
        },
    }

    summary_path = OUT_DIR / "summary.json"
    summary_text = json.dumps(summary, indent=2)
    summary_path.write_text(summary_text + "\n", encoding="utf-8")
    (heavy_out_dir / "summary.json").write_text(summary_text + "\n", encoding="utf-8")

    report_path = OUT_DIR / "REPORT.md"
    write_report(summary, report_path)
    print(f"[BPD-Arm2] Wrote {summary_path.name} and {report_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
