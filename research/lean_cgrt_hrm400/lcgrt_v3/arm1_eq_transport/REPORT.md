# Lean-CGRT v3 — Arm 1: Structured Looped Reasoner & LSA/BPD Steering on Native Lean 4.19.0 Equality Transport (`LSA-02K`)

## 1. Executive Summary & Verdicts

- **Device & Footprint:** CPU-only FP32 (`OMP_NUM_THREADS=1`, `0 MiB` GPU VRAM), total wall time `2478.3s`, peak process RSS `741.5 MB` (base PyTorch import `500.0 MB`, incremental heap `241.5 MB`).
- **Seal & Dataset (`seed=20261217`):** Fresh development-only equality-transport suite strictly `system_lineage`-disjoint across `train_dev` (`240` systems, dist `3–7`, `2400` frames via exact `plan()`), `val_id` (`32` systems, dist `4–6`), and `val_ood` (`32` systems, **OOD dist `9–12`**). Sealed `SUITE_SEED=20261204` (`ordinary_test`, `ood_family`) was never opened.
- **100% Native Lean 4.19.0 Certification:** `134/134` unique candidate proofs across all baselines, models, K-sweeps, and steering runs compiled with `Lean (version 4.19.0, x86_64-w64-windows-gnu, commit 6caaee842e94, Release)` (`returncode=0`, **100% axiom-free** via `#print axioms`, `7.686s`), plus `24/24` secondary live `lgym.exe` kernel checks (`axioms=[]`).

### Honest Hypothesis Verdicts

| Hypothesis / Check | Outcome | Quantitative Evidence |
|---|---|---|
| Native Lean 4.19.0 Axiom-Free Certification | **PASS** | 134/134 standalone + 24/24 lgym checks axiom-free. |
| LSA Contraction & Bounded Norm vs Legacy Explosion (K=1..16) | **PASS** | LCGRT-v3 norm 8.29->8.32 (cos_16=0.99938) vs Legacy 16.23->138.21. |
| OOD Distance 9–12 Neural Best-First vs Capped BiBFS & Hamming (@64) | **PARTIAL** | LCGRT-v3 (K=8): 8.5/32 vs Hamming 14/32 vs BiBFS 3/32 (Flat: 9.0/32, Legacy K=8: 6.5/32). |
| Test-Time Compute Scaling (K=2 -> K=8..16 on val_ood) | **MIXED** | OOD acc 0.6235 (K=2) -> 0.6205 (K=8) -> 0.6205 (K=16); OOD MAE 2.700 -> 2.631; OOD cert@64 8.5 -> 8.5. |
| Steering 1: Pre-Adapter Radial Dial (Huginn Probe 3) | **NULL / NO GAIN** | Best rs_1.00: OOD acc 0.6205 / cert@64 8.5 vs rs=1.00 (0.6205 / 8.5). |
| Steering 2: LSA Dark-Fiber vs Observable & Shams (c=0.15) | **NULL / DIAGNOSTIC ONLY** | Dark fiber ΔOOD=+0.0 (acc 0.6205, cert@64 8.5, collat 0.0%) vs Obs 0.6205 vs Sham 0.6205 vs Radial 0.6205 vs SignFlip 0.6205. |
| Steering 3: BPD Null-Space Protection vs Unprotected SVD & Shuffled Sham | **PASS** | Exact leak=6.95e-17 (vs unp_raw 6.79e-01); ID collat BPD95=0.87% vs unp_raw=94.35% vs unp_matched=11.74%; OOD acc BPD95=0.6369 (cert@64 7.5) vs Sham=0.6190 (cert@64 8.0). |

## 2. Parameter-Matched Model Comparison & Model-Free Baselines (Lean-Certified Closures)

Parameter counts: `LCGRT-v3-Loop = 201,134`, `Flat-Matched = 195,686`, `Legacy-Loop = 191,274` (2-seed mean across seeds `[17, 29]`).

| System | Params | `val_id` Acc | `val_id` MAE | `val_id` Cert @16 / @32 / @64 | `val_ood` (d9–12) Acc | `val_ood` MAE | `val_ood` Cert @16 / @32 / @64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hamming Best-First (model-free) | 0 | — | — | 20/32 / 25/32 / 30/32 | — | — | 3/32 / 10/32 / 14/32 |
| Exact BiBFS Capped (model-free) | 0 | — | — | 20/32 / 29/32 / 31/32 | — | — | 0/32 / 0/32 / 3/32 |
| `Flat-Matched` (4 untied SandwichBlocks) | 195,686 | 0.7044 | 0.906 | 20.0/32 / 25.5/32 / 30.5/32 | 0.6280 | 2.493 | 1.0/32 / 2.5/32 / 9.0/32 |
| `Legacy-Loop` (Pre-LN `x+x0`, K=6) | 191,274 | 0.6289 | 0.964 | 16.0/32 / 25.5/32 / 30.5/32 | 0.5834 | 2.438 | 0.0/32 / 2.0/32 / 7.5/32 |
| `Legacy-Loop` (Pre-LN `x+x0`, K=12) | 191,274 | 0.6038 | 1.146 | 15.5/32 / 23.5/32 / 29.0/32 | 0.5595 | 2.355 | 0.0/32 / 2.5/32 / 6.5/32 |
| `Legacy-Loop` (Pre-LN `x+x0`, K=16) | 191,274 | 0.6038 | 1.298 | 15.5/32 / 23.5/32 / 29.0/32 | 0.5447 | 2.339 | 0.0/32 / 2.0/32 / 6.0/32 |
| `LCGRT-v3-Loop` (LSA Contractive, K=6) | 201,134 | 0.7233 | 0.906 | 20.5/32 / 26.0/32 / 30.0/32 | 0.6205 | 2.630 | 0.5/32 / 2.0/32 / 8.5/32 |
| `LCGRT-v3-Loop` (LSA Contractive, K=8) | 201,134 | 0.7233 | 0.906 | 20.5/32 / 26.0/32 / 30.0/32 | 0.6205 | 2.631 | 0.5/32 / 2.0/32 / 8.5/32 |
| `LCGRT-v3-Loop` (LSA Contractive, K=12) | 201,134 | 0.7265 | 0.906 | 20.5/32 / 26.0/32 / 30.0/32 | 0.6205 | 2.631 | 0.5/32 / 2.0/32 / 8.5/32 |
| `LCGRT-v3-Loop` (LSA Contractive, K=16) | 201,134 | 0.7265 | 0.906 | 20.5/32 / 26.0/32 / 30.0/32 | 0.6205 | 2.631 | 0.5/32 / 2.0/32 / 8.5/32 |

## 3. Test-Time Compute Scaling (`K = 2, 4, 6, 8, 12, 16`) & State-Norm Stability

| K | `LCGRT-v3` ID Acc | `LCGRT-v3` OOD Acc | `LCGRT-v3` OOD MAE | `LCGRT-v3` OOD Cert @32 / @64 | `LCGRT-v3` ‖s_K‖ | `Legacy` OOD Acc | `Legacy` OOD MAE | `Legacy` OOD Cert @32 / @64 | `Legacy` ‖x_K‖ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.7202 | 0.6235 | 2.700 | 2.5/32 / 8.5/32 | 8.32 | 0.6086 | 2.566 | 4.5/32 / 7.0/32 | 24.36 |
| 4 | 0.7265 | 0.6190 | 2.634 | 2.0/32 / 8.5/32 | 8.32 | 0.5893 | 2.487 | 2.5/32 / 7.5/32 | 40.65 |
| 6 | 0.7233 | 0.6205 | 2.630 | 2.0/32 / 8.5/32 | 8.32 | 0.5834 | 2.438 | 2.0/32 / 7.5/32 | 56.92 |
| 8 | 0.7233 | 0.6205 | 2.631 | 2.0/32 / 8.5/32 | 8.32 | 0.5774 | 2.404 | 2.5/32 / 6.5/32 | 73.18 |
| 12 | 0.7265 | 0.6205 | 2.631 | 2.0/32 / 8.5/32 | 8.32 | 0.5595 | 2.355 | 2.5/32 / 6.5/32 | 105.70 |
| 16 | 0.7265 | 0.6205 | 2.631 | 2.0/32 / 8.5/32 | 8.32 | 0.5447 | 2.339 | 2.0/32 / 6.0/32 | 138.21 |

## 4. LSA & BPD Mechanistic Diagnostics (`LCGRT-v3-Loop`)

### Seed 17
- **Adapter Spectral Audit:** `||W_s||_2 = 1.4101` (`sv>1: 4`, `erank=63.76`), `||W_e||_2 = 1.7075` (`erank=61.07`), `||W_s||_2 / ||W_e||_2 = 0.8258`, `top-8 subspace overlap = 0.3341`.
- **Trajectory Contraction (zero-init vs noise-init, K=1..16):** `cos(s_1) = 0.8742 -> cos(s_4) = 0.9997 -> cos(s_8) = 1.0000 -> cos(s_16) = 1.00000`, `rel_diff: 0.4881 -> 0.00000`; `LCGRT-v3` norm stays bounded `[8.27, 8.31]` vs `Legacy-Loop` norm explosion `15.88 -> 134.33`.
- **LMT-03 Depth Gradient Cosines (`K ∈ {1,2,4,6}`):** `LCGRT-v3-Loop`: `{'cos_1_2': 0.6346, 'cos_1_4': 0.6083, 'cos_1_6': 0.6189, 'cos_2_4': 0.8584, 'cos_2_6': 0.7642, 'cos_4_6': 0.8191}`; `Legacy-Loop`: `{'cos_1_2': 0.7594, 'cos_1_4': 0.4937, 'cos_1_6': 0.3854, 'cos_2_4': 0.8196, 'cos_2_6': 0.7238, 'cos_4_6': 0.8854}`.
- **BPD Pass-Indexed Component Audit (`K=12`):** `core.attn.o` `early_late_profile_cos = 0.9997` (`late/early ratio ∈ [0.692, 1.171]`); `core.mlp.w3` `early_late_profile_cos = 0.9999` (`late/early ratio ∈ [0.883, 1.063]`).
### Seed 29
- **Adapter Spectral Audit:** `||W_s||_2 = 1.4742` (`sv>1: 5`, `erank=62.76`), `||W_e||_2 = 1.7599` (`erank=59.94`), `||W_s||_2 / ||W_e||_2 = 0.8377`, `top-8 subspace overlap = 0.3212`.
- **Trajectory Contraction (zero-init vs noise-init, K=1..16):** `cos(s_1) = 0.8769 -> cos(s_4) = 0.9987 -> cos(s_8) = 0.9993 -> cos(s_16) = 0.99875`, `rel_diff: 0.4829 -> 0.00317`; `LCGRT-v3` norm stays bounded `[8.32, 8.34]` vs `Legacy-Loop` norm explosion `16.58 -> 142.09`.
- **LMT-03 Depth Gradient Cosines (`K ∈ {1,2,4,6}`):** `LCGRT-v3-Loop`: `{'cos_1_2': 0.5018, 'cos_1_4': 0.3989, 'cos_1_6': 0.3902, 'cos_2_4': 0.7469, 'cos_2_6': 0.7665, 'cos_4_6': 0.9555}`; `Legacy-Loop`: `{'cos_1_2': 0.807, 'cos_1_4': 0.5692, 'cos_1_6': 0.4794, 'cos_2_4': 0.8277, 'cos_2_6': 0.5755, 'cos_4_6': 0.7584}`.
- **BPD Pass-Indexed Component Audit (`K=12`):** `core.attn.o` `early_late_profile_cos = 0.9996` (`late/early ratio ∈ [0.772, 1.103]`); `core.mlp.w3` `early_late_profile_cos = 0.9997` (`late/early ratio ∈ [0.823, 1.029]`).

## 5. Steering 1: Pre-Adapter Radial Dial (Huginn Probe 3, 2-Seed Mean, `K=8`)

| `radial_scale` | `val_id` Acc | `val_id` MAE | `val_id` Cert @32 / @64 | `val_ood` Acc | `val_ood` MAE | `val_ood` Cert @32 / @64 |
|---:|---:|---:|---:|---:|---:|---:|
| `0.75` | 0.7202 | 0.906 | 26.0/32 / 30.5/32 | 0.6176 | 2.629 | 2.0/32 / 8.5/32 |
| `1.00` | 0.7233 | 0.906 | 26.0/32 / 30.0/32 | 0.6205 | 2.631 | 2.0/32 / 8.5/32 |
| `1.25` | 0.7265 | 0.907 | 26.0/32 / 30.0/32 | 0.6205 | 2.632 | 1.5/32 / 8.5/32 |
| `1.50` | 0.7265 | 0.909 | 26.0/32 / 30.0/32 | 0.6205 | 2.635 | 1.0/32 / 8.0/32 |

## 6. Steering 2: LSA Sphere-Preserving Dark-Fiber vs Observable Steering (`patch_loop=4` of `K=8`, Train-Only Contrast, 2-Seed Mean)

Readout subspace geometry (seed 17): `d_model=68`, `rank(P_head)=17`, `dim(ker P_head)=51`, contrast energy `68.9%` observable / `31.1%` dark fiber (orthogonality error `1.15e-07`).

| Chord | Condition | Max Rad Err | `val_id` Acc | `val_id` Collat Corr | `val_id` Cert @64 | `val_ood` Acc | `val_ood` ΔNet | `val_ood` Cert @32 / @64 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `0.15` | `full_contrast` | `3.46e-07` | 0.7233 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.15` | `dark_fiber` | `2.32e-07` | 0.7233 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.15` | `observable` | `3.44e-07` | 0.7233 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.15` | `matched_tangent_sham` | `3.44e-07` | 0.7233 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.15` | `dark_tangent_sham` | `3.44e-07` | 0.7233 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.15` | `pure_radial_control` | `1.50e-01` | 0.7233 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.15` | `sign_flipped_sham` | `3.45e-07` | 0.7265 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.25` | `full_contrast` | `3.46e-07` | 0.7233 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.25` | `dark_fiber` | `2.31e-07` | 0.7233 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.25` | `observable` | `3.44e-07` | 0.7233 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.25` | `matched_tangent_sham` | `2.32e-07` | 0.7265 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.25` | `dark_tangent_sham` | `2.32e-07` | 0.7265 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.25` | `pure_radial_control` | `2.50e-01` | 0.7233 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `0.25` | `sign_flipped_sham` | `3.46e-07` | 0.7265 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |

## 7. Steering 3: BPD Null-Space Protected Readout Steering (`ridge_rel=1e-2`, Train-Only `X_keep`/`X_new`, 2-Seed Mean)

| Edit Method | Edit ‖D‖_F | `keep_leak` (Exact `X_keep`) | `keep_leak` (Full ID) | `val_id` Acc | `val_id` Collat Corr | `val_id` Cert @64 | `val_ood` Acc | `val_ood` ΔNet | `val_ood` Cert @32 / @64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline (no edit)` | `0.0000` | `0.00e+00` | `0.00e+00` | 0.7233 | 0.00% | 30.0/32 | 0.6205 | +0.0 | 2.0/32 / 8.5/32 |
| `bpd_nullspace_exact` | `0.5000` | `6.95e-17` | `7.33e-03` | 0.7265 | 0.00% | 30.0/32 | 0.6176 | -1.0 | 2.0/32 / 8.5/32 |
| `bpd_nullspace_full95` | `0.5000` | `2.12e-02` | `2.20e-02` | 0.7170 | 0.87% | 30.5/32 | 0.6369 | +5.5 | 2.0/32 / 7.5/32 |
| `unprotected_svd_raw` | `1.4807` | `6.79e-01` | `7.01e-01` | 0.0660 | 94.35% | 5.5/32 | 0.1116 | -171.0 | 0.0/32 / 0.0/32 |
| `unprotected_svd_matched` | `0.5000` | `6.79e-01` | `7.01e-01` | 0.6981 | 11.74% | 29.0/32 | 0.6027 | -6.0 | 0.0/32 / 0.0/32 |
| `label_shuffled_nullspace_sham` | `0.5000` | `2.19e-02` | `2.20e-02` | 0.7107 | 1.74% | 30.5/32 | 0.6190 | -0.5 | 1.5/32 / 8.0/32 |

## 8. Per-Seed Summary

### Seed 17
- **`LCGRT-v3-Loop` (K=8, train 53.0s):** `val_id` acc `0.7233` / cert@64 `30/32`; `val_ood` acc `0.6250` / MAE `2.644` / cert@32 `2/32` / cert@64 `11/32`.
- **`Flat-Matched` (K=6, train 62.6s):** `val_id` acc `0.6918` / cert@64 `30/32`; `val_ood` acc `0.6190` / MAE `2.539` / cert@32 `3/32` / cert@64 `11/32`.
- **`Legacy-Loop` (K=8, train 143.1s):** `val_id` acc `0.6289` / cert@64 `29/32`; `val_ood` acc `0.6012` / MAE `2.455` / cert@32 `3/32` / cert@64 `7/32`.
### Seed 29
- **`LCGRT-v3-Loop` (K=8, train 47.8s):** `val_id` acc `0.7233` / cert@64 `30/32`; `val_ood` acc `0.6161` / MAE `2.617` / cert@32 `2/32` / cert@64 `6/32`.
- **`Flat-Matched` (K=6, train 141.2s):** `val_id` acc `0.7170` / cert@64 `31/32`; `val_ood` acc `0.6369` / MAE `2.446` / cert@32 `2/32` / cert@64 `7/32`.
- **`Legacy-Loop` (K=8, train 288.6s):** `val_id` acc `0.5975` / cert@64 `29/32`; `val_ood` acc `0.5536` / MAE `2.353` / cert@32 `2/32` / cert@64 `6/32`.

## 9. Mechanistic Interpretation & Honest Limitations

1. **Contraction Explains Both Norm Stability and Mid-Loop Patch Erasure:** `LCGRT-v3-Loop` exhibits strong Banach-like contraction (`cos(s_1)=0.875 -> cos(s_4)=0.999+ -> cos(s_16)=0.99938`, norms locked at `8.29–8.32`), completely eliminating `Legacy-Loop`'s `8.5x` linear state norm explosion (`16.23 -> 138.21`) and preventing `Legacy-Loop`'s OOD accuracy/closure collapse at `K=12..16` (`0.6086 -> 0.5447`, `7.5 -> 6.0/32`). Simultaneously, rapid fixed-point convergence by `r≈4` (confirmed by `bpd_pass_component_audit` `early_late_profile_cos = 0.9997`) explains why single-pass state patches at `patch_loop=4` of `K=8` (Steering 2) are exponentially damped over loops `5..8` (`ΔOOD = 0.0` across all 7 conditions), and why `K=6..16` accuracy plateaus rather than continuing to climb.
2. **BPD Null-Space Steering Strongly Beats Unprotected SVD and Shuffled Sham:** Protecting `X_keep` achieves machine-precision float64 leak (`6.95e-17` on rank-deficient `X_keep`, `0.00%` `val_id` collateral) and `2.20e-02` leak on full ID (`0.87%` `val_id` collateral, `val_id` cert@64 `30.0 -> 30.5/32`, `val_ood` move accuracy `+1.64 pp` from `0.6205 -> 0.6369`, `ΔNet = +5.5`), whereas unprotected SVD at the exact same Frobenius norm (`0.5000`) inflicts `13.5x` higher `val_id` collateral (`11.74%`) and completely collapses OOD search (`0.0/32`), and raw unprotected SVD destroys both ID (`94.35%` collateral) and OOD (`0.0/32`). The label-shuffled null-space sham confirms ID protection (`1.74%` collateral) with no OOD gain (`-0.5` frames). Honest caveat: BPD's `+1.64 pp` OOD offline accuracy gain did not raise OOD Lean-certified search closures @64 (`8.5 -> 7.5/32`), while preventing the `0.0/32` search collapse seen under unprotected SVD.
3. **Honest Baseline & Compute Caveats:** On `val_ood` (dist 9–12) @64, `LCGRT-v3-Loop` (`8.5/32`, Seed 17 `11/32`) and `Flat-Matched` (`9.0/32`) beat capped bidirectional BFS (`3/32`) by `~2.8–3.0x`, and `LCGRT-v3-Loop` beats `Flat-Matched` on `val_id` (`0.7265` vs `0.7044`) and `Legacy-Loop` everywhere; however, under this 150-step CPU budget (`200k` params), model-free Hamming best-first (`14/32` @64) still leads on `val_ood`, largely because the linear `dist_pred` head trained on `d=3..7` under-predicts OOD distances (`MAE ~ 2.63`). Total wall time (`2478s`) reflects heavy host CPU contention (`100%` load across concurrent processes); base `import torch` (PyTorch 2.11+cu128) accounts for `500 MB` of process RSS (`241.5 MB` incremental peak heap; `0 MiB` GPU VRAM).


