"""Generate formatted Pareto tables and integrity checks from receipts/results_summary.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _fmt(v: float | None, nd: int = 3) -> str:
    if v is None:
        return "—"
    if abs(v) >= 1e5:
        return f"{v:.2e}"
    if nd == 0:
        return f"{v:,.0f}"
    if abs(v) >= 1000:
        return f"{v:,.1f}"
    return f"{v:.{nd}f}"


def _build_md(data: dict) -> str:
    lines: list[str] = []
    lines.append("# BD-COMPACT-01 Pareto Tables & Diagnostics")
    lines.append("")
    lines.append(f"- **Schema:** `{data['schema']}` · **Device:** `{data['device']}` · **Seeds:** `{data['seeds']}` · **Elapsed:** `{data['elapsed_s']}s`")
    lines.append(f"- **Pins:** `{data['pinned_refs']['astra_kdv_07']}` | `{data['pinned_refs']['lean_cgrt_soak_02']}`")
    lines.append("")

    # Teachers
    lines.append("## 1. Teacher Competence Checks (`n = 32`)")
    lines.append("")
    lt = data["linear_teacher_info"]
    lines.append(
        f"- **`nonnormal_linear` (5 seeds):** `rho = {sum(x['rho'] for x in lt)/len(lt):.4f}`, "
        f"`max_{{t<=32}} ||W^t||_2 = {sum(x['max_pow_norm_2'] for x in lt)/len(lt):.2f}` (mean peak at `t={sum(x['t_peak'] for x in lt)/len(lt):.1f}`)."
    )
    lines.append("")
    lines.append("| Seed | `id` prim | `mid` prim | `long` prim | `long` mod8 | `long` par | `long` fsm | `long` rec | `j_disp` | `rho` | `tr_max32` | Train (s) |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for t in data["nonlinear_teachers"]:
        lines.append(
            f"| {t['seed']} | {t['primary_exact_id']:.3f} | {t['primary_exact_mid']:.3f} | {t['primary_exact_long']:.3f} | "
            f"{t['mod8_ok_long']:.3f} | {t['parity_ok_long']:.3f} | {t['fsm_ok_long']:.3f} | {t['recall_exact_long']:.3f} | "
            f"{t['jac_dispersion_rel']:.3f} | {t['rho_teacher']:.3f} | {t['transient_norm_max_32']:.2f} | {t['train_s']:.1f} |"
        )
    lines.append("")

    # Linear Pareto (show all widths!)
    lines.append("## 2. Controlled `nonnormal_linear` Regime (5-Seed Mean, Unseen `long`: `T in {12,16,24,32}`)")
    lines.append("")
    lines.append("| Width | Arm | Params | FLOPs/step | `lam` | `spec_nz` | `int_res` | `tr_max32` | `traj_long` | `logit_long` | `rec_long` | `dec_long` |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in data["linear_agg"]:
        lines.append(
            f"| {r['width']} | `{r['arm']}` | {_fmt(r.get('params_mean'),0)} | {_fmt(r.get('flops_per_step_mean'),0)} | "
            f"{_fmt(r.get('lam_mean'),3)} | {_fmt(r.get('spec_haus_topm_nonzero_mean'),4)} | {_fmt(r.get('intertwine_res_mean'),4)} | "
            f"{_fmt(r.get('transient_norm_max_32_mean'),2)} | {_fmt(r.get('traj_rmse_long_mean'),4)} | "
            f"{_fmt(r.get('logit_rmse_long_mean'),4)} | {_fmt(r.get('recall_exact_long_mean'),3)} | {_fmt(r.get('decay_rmse_long_mean'),4)} |"
        )
    lines.append("")

    # Nonlinear Pareto (all widths!)
    lines.append("## 3. Competent `nonlinear_ffn_res` Regime (5-Seed Mean, Unseen `long`: `T in {12,16,24,32}`)")
    lines.append("")
    lines.append("| Width | Arm | Params | FLOPs/step | `lam` | `spec_nz` | `nl_comm` | `tr_max32` | `id` prim | `mid` prim | `long` prim | `long` rec | `logit_long` | `dec_mse` |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in data["nonlinear_agg"]:
        lines.append(
            f"| {r['width']} | `{r['arm']}` | {_fmt(r.get('params_mean'),0)} | {_fmt(r.get('flops_per_step_mean'),0)} | "
            f"{_fmt(r.get('lam_mean'),3)} | {_fmt(r.get('spec_haus_topm_nonzero_mean'),4)} | {_fmt(r.get('nl_comm_err_long_mean'),3)} | "
            f"{_fmt(r.get('transient_norm_max_32_mean'),2)} | {_fmt(r.get('primary_exact_id_mean'),3)} | "
            f"{_fmt(r.get('primary_exact_mid_mean'),3)} | {_fmt(r.get('primary_exact_long_mean'),3)} | "
            f"{_fmt(r.get('recall_exact_long_mean'),3)} | {_fmt(r.get('logit_rmse_long_mean'),3)} | {_fmt(r.get('decay_mse_long_mean'),3)} |"
        )
    lines.append("")

    # Paired bootstrap diffs
    lines.append("## 4. Paired Seed Bootstrap Diffs (`arm_a - arm_b`, 2,000 resamples)")
    lines.append("")
    lines.append("| Width | `arm_a` vs `arm_b` | Metric | `n` | Mean Δ | 95% CI |")
    lines.append("|---:|---|---|---:|---:|---|")
    for p in data["paired_diffs"]:
        lines.append(
            f"| {p['width']} | `{p['arm_a']}` − `{p['arm_b']}` | `{p['metric']}` | {p['n_pairs']} | "
            f"{p['diff_mean']:+.4f} | [{p['ci_lo']:+.4f}, {p['ci_hi']:+.4f}] |"
        )
    lines.append("")

    # Separation suite
    sep = data["separation_suite"]
    lines.append("## 5. Spectrum-vs-Function Separation Receipts")
    lines.append("")
    lines.append("### 5.1 Isospectral Nonnormal Gauge Sweep (`nonnormal_linear`, `m=16`)")
    lines.append("| `kappa(G)` | `max |Δλ|` | `tr_max32` | `amp/ρ^t` | Schur Nonnorm | `κ(V)` | `1e-6` Amp @T=32 | `fp32` Drift @T=32 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in sep["gauge_sweep_m16"]:
        lines.append(
            f"| {g['kappa']:.0f} | {g['max_eig_diff_vs_k1']:.2e} | {g['transient_norm_max_32']:.2f} | "
            f"{g['transient_amp_over_rho_32']:.2f} | {g['schur_nonnormality']:.3f} | {g['eigvec_cond']:.2f} | "
            f"{g['max_eps_1e6_amp_t32']:.2f} | {g['max_fp32_drift_t32']:.2e} |"
        )
    lines.append("")
    lines.append("### 5.2 Shift `λ` Ablation (`nonnormal_linear`, `m=12`)")
    lines.append("| Setting | `λ` | `jac_fit_rel` | `spec_nz` | `tr_max32` | `logit_long` | `rec_long` | `dec_long` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in sep["shift_ablation_linear_m12"]:
        lines.append(
            f"| `{s['label']}` | {s['lam']:.4f} | {s['jac_fit_rel']:.4f} | {s['spec_haus_topm']:.4f} | "
            f"{s['transient_norm_max_32']:.2f} | {s['logit_rmse_long']:.4f} | {s['recall_exact_long']:.3f} | {s['decay_rmse_long']:.4f} |"
        )
    lines.append("")
    lines.append("### 5.3 Rectangular Nonnormal Spike (`A_c B_c = diag(1/2, 1/4)` fixed)")
    lines.append("| `c` | `‖A(BA) - (AB)A‖_F` | `‖AB‖_2` | `‖BA‖_2` | `‖(BA)e₃‖²` | `ρ(AB)` | `ρ(BA)` |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for rc in sep["rect_c_spike"]:
        lines.append(
            f"| {rc['c']} | {rc['intertwine_err']:.2e} | {rc['AB_op_norm_2']:.2f} | {rc['BA_op_norm_2']:.2f} | "
            f"{rc['BA_e3_norm_sq']:.2f} | {rc['rho_AB']:.2f} | {rc['rho_BA']:.2f} |"
        )
    lines.append("")
    lines.append("### 5.4 Nonlinear Local-Jacobian Match (`f₁'(0) = f₂'(0) = 0.5`) vs `T=16` Rollout")
    lines.append("| `x₀` | `tanh(x/2)` @T=16 | `x/2 + x²` @T=16 |")
    lines.append("|---:|---:|---:|")
    for nl in sep["nonlinear_local_jacobian_div"]:
        f2s = f"{nl['f2_t16']:.3e}" if nl["f2_t16"] < 1e300 else "overflow"
        lines.append(f"| {nl['x0']:.1f} | {nl['f1_t16']:.6e} | {f2s} |")
    lines.append("")
    zm = sep["zero_mode_asymmetry"]
    lines.append(
        f"**Zero-mode witness (`A_z=[[1],[0]]`, `B_z=[[0,1]]`):** "
        f"`σ(BA)\\{0} = σ(AB)\\{0} = ∅`, yet `‖BA‖_F = {zm['BA_frob']:.1f}`, "
        f"`‖AB‖_F = {zm['AB_frob']:.1f}`, `‖(AB)²‖_F = {zm['AB_sq_frob']:.1f}`."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    here = Path(__file__).resolve().parent
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else (here / "receipts" / "results_summary.json")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else (here / "receipts" / "pareto_tables.md")
    data = json.loads(src.read_text(encoding="utf-8"))
    md = _build_md(data)
    dst.write_text(md, encoding="utf-8")
    print(f"WROTE {dst} ({len(md):,} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
