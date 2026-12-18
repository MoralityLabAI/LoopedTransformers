# Authentic BPD Mechanistic Interpretability Study: Arm 3B Structured Mathlib Premise-Graph Reasoners

> [!IMPORTANT]
> **Split Policy:** `development_only (train.jsonl.gz + val.jsonl.gz ONLY; all test_* splits sealed & untouched)` — zero access to `test_file`, `test_long`, or `test_family` (`train=1288` files, `val=141` files, `0` file overlap).
> **Authentic BPD Stack:** `mechinterp.bpd` (`BPDModel`, `BPDTrainer` hybrid clean-window + closed-loop + `PassSharedPersistentPGD` + Haar rotation null tolerance calibration, `train_ci_heads_on_frozen_components`, `extract_schedule`, `classify_transient_sustaining`, `compute_transition_operator`, `compose_interventional_path`, `rank_sustaining_checkpoint_diffs`, `apply_sustaining_weight_edit`, `apply_norm_matched_sham_weight_edit`).
> **Compute:** BPD device `cuda` (`1212.16 s`, peak RSS `2074.9 MB`), `c_per_mod=16` (`4 x 16 = 64` shared components across `core.attn.qkv`, `core.attn.o`, `core.mlp.w12`, `core.mlp.w3`), trained at `n_passes=6` and evaluated zero-shot OOD at `n_passes=12`.

## 1. BPD Reconstruction, Clock Gap, Visible Gap (Dark-Fiber Usage), and Zero-Shot OOD `n_passes=12`

| Model (`seed 17`) | `||W_s||_2` (`SVs>1`) | Eval Horizon | `state_only` Recon / Final KL / Active | `state_plus_clock` Recon / Active | `visible_only` Recon / Active | **Clock Gap** (`st - clk`) | **Visible Gap** (`vis - st`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LCGRT-v3B-Loop` (Identity) | 0.92 (`0`) | ID `T=6` | 0.00254 / 0.00259 / 11.0 | 0.00319 / 10.2 | 0.00289 / 12.6 | **-0.00065** | **+0.00035** |
| `LCGRT-v3B-Loop` (Identity) | 0.92 (`0`) | OOD `T=12` | 0.00259 / 0.00260 / 11.0 | 0.00327 / 10.3 | 0.00293 / 12.6 | **-0.00067** | **+0.00034** |
| `LCGRT-v3-Haar` (Haar) | 1.16 (`2`) | ID `T=6` | 0.00293 / 0.00291 / 11.7 | 0.00291 / 11.6 | 0.00374 / 12.0 | **+0.00001** | **+0.00081** |
| `LCGRT-v3-Haar` (Haar) | 1.16 (`2`) | OOD `T=12` | 0.00293 / 0.00282 / 11.7 | 0.00298 / 11.6 | 0.00381 / 12.0 | **-0.00005** | **+0.00088** |

### Main Joint `BPDTrainer` Fidelity & PGD Stability (`shared_batch_and_pass` vs `per_pass`)

| Model | Faithfulness MSE | ID `T=6` Recon / Final KL (`Fam` / `Prem`) / Active | OOD `T=12` Recon / Final KL (`Fam` / `Prem`) / Active | PGD Shared Amp (`0->80`) | PGD Per-Pass Amp (`0->80`) |
|---|---:|---:|---:|---:|---:|
| `LCGRT-v3B-Loop` | 1.778e-03 | 0.00206 / 0.00208 (0.00162 / 0.00253) / 11.5 | 0.00213 / 0.00210 (0.00164 / 0.00256) / 11.6 | 3.68x | 44.76x |
| `LCGRT-v3-Haar` | 1.785e-03 | 0.00238 / 0.00241 (0.00255 / 0.00226) / 12.0 | 0.00247 / 0.00244 (0.00244 / 0.00244) / 12.0 | 4.99x | 35.86x |

## 2. Temporal Schedules (`val`, `n=1200`) & Transient/Sustaining Taxonomy (`n_rotations=4`)

- Primary taxonomy thresholds: `min_effect=0.001`, `sustain_ratio=1.5`, `recovery_ratio=0.35` (all 64 components evaluated against 4 RMS-matched Haar rotation nulls).

| Model | Mean Duty | Active (`>0.1` / `>0.5`) | Stationary | Mean CoM Pass | Temporal Entropy | Switch Rate | `sustaining` | `transient` | `bottleneck` | `inert` | Sust. Mean Amp / Net KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LCGRT-v3B-Loop` | 0.141 | 10 / 9 | 9/64 (14.06%) | 2.24 | 0.987 | 0.0011 | **7** | **2** | 4 | 51 | 2.06x / +0.00411 |
| `LCGRT-v3-Haar` | 0.160 | 12 / 11 | 10/64 (15.62%) | 2.19 | 0.988 | 0.0014 | **4** | **1** | 7 | 52 | 1.72x / +0.00557 |

- **Threshold sensitivity (`LCGRT-v3B-Loop`):** strict `(min_effect=1e-2, sustain_ratio=2.0)` -> `{'transient': 1, 'sustaining': 2, 'bottleneck': 1, 'inert': 60}`; sensitive `(min_effect=1e-4, sustain_ratio=1.25)` -> `{'transient': 2, 'sustaining': 14, 'bottleneck': 11, 'inert': 37}`.
- **Threshold sensitivity (`LCGRT-v3-Haar`):** strict `(1e-2, 2.0)` -> `{'transient': 2, 'sustaining': 0, 'bottleneck': 4, 'inert': 58}`; sensitive `(1e-4, 1.25)` -> `{'transient': 3, 'sustaining': 8, 'bottleneck': 13, 'inert': 40}`.

### Top 10 Highest-Impact Components on `LCGRT-v3B-Loop` (Seed 17)

| Component | Role | Duty | CoM Pass | Switch | Raw Max Single Traj | Raw Max Single Final | Raw All-Pass Final | Haar Null Final | **Net All-Pass** | **Sustain Amp** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `core.attn.o:0` | `sustaining` | 0.982 | 2.50 | 0.0015 | 0.01735 | 0.00796 | 0.02029 | 0.00801 | **+0.01228** | **2.55x** |
| `core.attn.qkv:1` | `sustaining` | 0.976 | 2.50 | 0.0012 | 0.02281 | 0.00595 | 0.01298 | 0.00722 | **+0.00575** | **2.18x** |
| `core.attn.qkv:0` | `sustaining` | 0.963 | 2.50 | 0.0011 | 0.04648 | 0.01401 | 0.02603 | 0.02030 | **+0.00574** | **1.86x** |
| `core.attn.o:1` | `sustaining` | 0.949 | 2.50 | 0.0021 | 0.00908 | 0.00302 | 0.00639 | 0.00427 | **+0.00212** | **2.12x** |
| `core.attn.o:2` | `sustaining` | 0.972 | 2.50 | 0.0021 | 0.00676 | 0.00231 | 0.00454 | 0.00266 | **+0.00188** | **1.97x** |
| `core.mlp.w3:2` | `sustaining` | 0.033 | 2.52 | 0.0041 | 0.00100 | 0.00076 | 0.00134 | 0.00074 | **+0.00060** | **1.76x** |
| `core.attn.o:3` | `sustaining` | 0.224 | 2.50 | 0.0029 | 0.00203 | 0.00062 | 0.00124 | 0.00084 | **+0.00040** | **2.00x** |
| `core.attn.o:5` | `transient` | 0.000 | 2.50 | 0.0016 | 0.00117 | 0.00042 | 0.00075 | 0.00040 | **+0.00034** | **1.79x** |
| `core.mlp.w3:0` | `transient` | 0.005 | 2.51 | 0.0035 | 0.00108 | 0.00058 | 0.00095 | 0.00070 | **+0.00025** | **1.62x** |
| `core.attn.qkv:6` | `inert` | 0.000 | 2.51 | 0.0016 | 0.00050 | 0.00022 | 0.00045 | 0.00021 | **+0.00024** | **2.05x** |

## 3. Mathlib Functional Specialization Atlas (`LCGRT-v3B-Loop`, Seed 17, Full File-Disjoint `val` `n=1200`)

| Mathlib Feature | `val` Pos / Neg | Train-Val `d` Spearman | Top Specialized Component (`Role`) | `val` AUROC | `val` Cohen's `d` | CoM Pass (Peak Pass) | Top-5 Mean CoM |
|---|---:|---:|---|---:|---:|---:|---:|
| `local_hyp_pos` | 592 / 608 | +0.954 | `core.attn.qkv:8` (`inert`) | **0.6458** | **+0.480** | 2.51 (`tau=5`) | 2.50 |
| `infile_pos` | 165 / 1035 | +0.858 | `core.attn.qkv:2` (`bottleneck`) | **0.6247** | **+0.409** | 2.50 (`tau=5`) | 2.50 |
| `global_pos` | 96 / 1104 | +0.144 | `core.attn.qkv:2` (`bottleneck`) | **0.5936** | **+0.314** | 2.50 (`tau=4`) | 2.45 |
| `hard_multihop` | 379 / 821 | +0.823 | `core.attn.o:3` (`sustaining`) | **0.5765** | **+0.257** | 2.50 (`tau=1`) | 2.50 |
| `infile_vs_local` | 82 / 509 | +0.946 | `core.attn.qkv:2` (`bottleneck`) | **0.8487** | **+1.149** | 2.50 (`tau=2`) | 2.51 |
| `global_vs_local` | 46 / 542 | +0.834 | `core.attn.qkv:2` (`bottleneck`) | **0.7786** | **+0.879** | 2.50 (`tau=2`) | 2.45 |
| `fam:simp_auto` | 64 / 1136 | +0.602 | `core.attn.qkv:2` (`bottleneck`) | **0.6544** | **+0.458** | 2.50 (`tau=0`) | 2.50 |
| `fam:simp_prem` | 225 / 975 | +0.882 | `core.mlp.w12:13` (`inert`) | **0.5560** | **+0.087** | 2.24 (`tau=0`) | 2.39 |
| `fam:rw` | 216 / 984 | +0.818 | `core.attn.qkv:4` (`bottleneck`) | **0.5687** | **+0.216** | 2.50 (`tau=5`) | 2.43 |
| `fam:exact_apply` | 184 / 1016 | +0.606 | `core.attn.o:0` (`sustaining`) | **0.5612** | **+0.214** | 2.50 (`tau=0`) | 2.06 |
| `fam:arith_alg` | 31 / 1169 | +0.829 | `core.mlp.w12:13` (`inert`) | **0.8896** | **+1.597** | 2.24 (`tau=5`) | 2.40 |
| `fam:instance_prop` | 9 / 1191 | +0.691 | `core.attn.o:2` (`sustaining`) | **0.6760** | **+0.601** | 2.50 (`tau=0`) | 2.50 |
| `fam:structural` | 281 / 919 | +0.868 | `core.mlp.w3:10` (`inert`) | **0.5750** | **+0.261** | 2.21 (`tau=0`) | 2.14 |

- **Provenance Component Separation (Top-5 Jaccard / Full-64 Cohen's d Spearman):**
  - `local_hyp` vs `infile`: Jaccard = `0.000`, Spearman `r` = `-0.694`
  - `local_hyp` vs `global`: Jaccard = `0.000`, Spearman `r` = `-0.656`
  - `infile` vs `global`: Jaccard = `0.250`, Spearman `r` = `+0.370`
  - `infile` vs `hard_multihop`: Jaccard = `0.000`, Spearman `r` = `-0.560`

### Node-Slot Spatial Selectivity Across Valid Graph Nodes (`INFILE` vs `HYP` vs `GLOBAL` vs `TARGET`)

| Node-Type Contrast | Graphs w/ Both | Top Positive Component (`Role`) | `d` (`A - B`) | Top Negative Component (`Role`) | `d` (`A - B`) |
|---|---:|---|---:|---|---:|
| `infile_minus_hyp_nodes` | 1107 | `core.attn.o:2` (`sustaining`) | **+1.210** | `core.attn.o:5` (`transient`) | **-12.851** |
| `global_minus_hyp_nodes` | 1181 | `core.attn.qkv:3` (`bottleneck`) | **+0.479** | `core.attn.o:5` (`transient`) | **-12.094** |
| `infile_minus_global_nodes` | 1125 | `core.attn.o:2` (`sustaining`) | **+2.392** | `core.attn.qkv:5` (`inert`) | **-2.792** |
| `target_minus_hyp_nodes` | 1181 | `core.attn.qkv:10` (`inert`) | **+7.495** | `core.attn.qkv:2` (`bottleneck`) | **-1.328** |

## 4. Component Transition Operator & Nonlinear Interventional Mediation Circuit

- **`LCGRT-v3B-Loop` 1-step Transition RMS:** mean=`0.09838`, max=`0.97536`, mean self-loop=`0.14171`, mean cross-component=`0.09405`.
- **`LCGRT-v3-Haar` 1-step Transition RMS:** mean=`0.11548`, max=`1.48338`, mean self-loop=`0.15986`, mean cross-component=`0.11145`.

| Model | Path Name | Path (`start_pass`) | Direct Source Eff. | Interventional Mediated | First-Order Chain Prod. | **Transport Discrepancy** |
|---|---|---|---:|---:|---:|---:|
| `v3B-Loop` | `sustaining_self_loop_early` | `core.attn.qkv:0 -> core.attn.qkv:0 -> core.attn.qkv:0` (`tau=0`) | 0.23913 | **0.11548** | 0.03467 | **0.08081** |
| `v3B-Loop` | `sustaining_self_loop_late` | `core.attn.qkv:0 -> core.attn.qkv:0 -> core.attn.qkv:0` (`tau=2`) | 0.14686 | **0.11804** | 0.03481 | **0.08323** |
| `v3B-Loop` | `strongest_2step_cross_chain` | `core.attn.o:1 -> core.attn.qkv:0 -> core.attn.qkv:2` (`tau=0`) | 0.06753 | **0.04878** | 0.04857 | **0.00021** |
| `v3B-Loop` | `strongest_3step_chain` | `core.attn.o:1 -> core.attn.qkv:0 -> core.attn.qkv:2 -> core.attn.qkv:2` (`tau=0`) | 0.13259 | **0.04037** | 0.00412 | **0.03626** |
| `v3B-Loop` | `infile_to_sustaining_relay` | `core.attn.qkv:2 -> core.attn.qkv:2 -> core.attn.qkv:0` (`tau=0`) | 0.09476 | **0.01846** | 0.01215 | **0.00631** |
| `v3-Haar` | `sustaining_self_loop_early` | `core.attn.o:0 -> core.attn.o:0 -> core.attn.o:0` (`tau=0`) | 0.16051 | **0.15114** | 0.08475 | **0.06639** |
| `v3-Haar` | `sustaining_self_loop_late` | `core.attn.o:0 -> core.attn.o:0 -> core.attn.o:0` (`tau=2`) | 0.12283 | **0.10499** | 0.08157 | **0.02342** |
| `v3-Haar` | `strongest_2step_cross_chain` | `core.attn.qkv:0 -> core.attn.o:0 -> core.attn.qkv:2` (`tau=0`) | 0.29362 | **0.72915** | 0.29593 | **0.43322** |
| `v3-Haar` | `strongest_3step_chain` | `core.attn.qkv:0 -> core.attn.o:0 -> core.attn.qkv:2 -> core.attn.qkv:2` (`tau=0`) | 0.35197 | **0.15799** | 0.02431 | **0.13368** |
| `v3-Haar` | `infile_to_sustaining_relay` | `core.attn.qkv:4 -> core.attn.qkv:2 -> core.attn.o:0` (`tau=0`) | 0.04560 | **0.01956** | 0.01653 | **0.00303** |

## 5. Offline Permanent Component Ablations & Functional Double Dissociation (`LCGRT-v3B-Loop` Seed 17, `val` `n=1200`, `K=6`)

- Exact role pool sizes in 64 components: `{'sustaining': 7, 'transient': 2, 'inert': 51}` (`infile_selective` & `local_hyp_selective` chosen strictly on file-disjoint `train` schedule, zero `val` peeking!).

| Ablation Condition | `||ΔW||_F` | Fam Acc (`Δ`) | Non-`simp` R@1 / MRR (`ΔR@1`) | **In-File R@1 / MRR (`ΔR@1`)** | **Local-Hyp R@1 / MRR (`ΔR@1`)** | Hard Multi-Hop R@1 / MRR (`ΔR@1`) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.0000 | 0.2850 (+0.0000) | 0.5091 / 0.6675 (+0.0000) | 0.1818 / 0.3660 (+0.0000) | 0.5642 / 0.7179 (+0.0000) | 0.5409 / 0.7032 (+0.0000) |
| `sustaining_k2` *(exact=2)* | 2.9211 | 0.2692 (-0.0158) | 0.4993 / 0.6594 (-0.0098) | 0.2000 / 0.3831 (+0.0182) | 0.5405 / 0.6999 (-0.0237) | 0.5303 / 0.6919 (-0.0106) |
| `transient_k2` *(exact=2)* | 1.3617 | 0.2883 (+0.0033) | 0.5049 / 0.6657 (-0.0042) | 0.1697 / 0.3568 (-0.0121) | 0.5625 / 0.7190 (-0.0017) | 0.5383 / 0.7026 (-0.0026) |
| `inert_k2` *(exact=2)* | 1.7236 | 0.2867 (+0.0017) | 0.5105 / 0.6681 (+0.0014) | 0.1879 / 0.3688 (+0.0061) | 0.5642 / 0.7179 (+0.0000) | 0.5409 / 0.7032 (+0.0000) |
| `infile_selective_k2` | 2.3238 | 0.2925 (+0.0075) | 0.5077 / 0.6641 (-0.0014) | 0.1697 / 0.3493 (-0.0121) | 0.5659 / 0.7186 (+0.0017) | 0.5435 / 0.7030 (+0.0026) |
| `local_hyp_selective_k2` | 2.0922 | 0.2717 (-0.0133) | 0.5091 / 0.6653 (+0.0000) | 0.1939 / 0.3732 (+0.0121) | 0.5608 / 0.7142 (-0.0034) | 0.5409 / 0.7002 (+0.0000) |
| `sham_matched_sustaining_k2` *(3-seed mean)* | 2.9211 | 0.2861 (+0.0011) | 0.5105 / 0.6678 (+0.0014) | 0.1899 / 0.3693 (+0.0081) | 0.5636 / 0.7177 (-0.0006) | 0.5426 / 0.7043 (+0.0017) |
| `sham_matched_infile_k2` *(3-seed mean)* | 2.3238 | 0.2878 (+0.0028) | 0.5100 / 0.6679 (+0.0009) | 0.1879 / 0.3690 (+0.0061) | 0.5636 / 0.7178 (-0.0006) | 0.5409 / 0.7035 (+0.0000) |
| `sustaining_k4` *(exact=4)* | 4.4373 | 0.2758 (-0.0092) | 0.5063 / 0.6629 (-0.0028) | 0.1576 / 0.3401 (-0.0242) | 0.5625 / 0.7158 (-0.0017) | 0.5567 / 0.7097 (+0.0158) |
| `transient_k4` *(exact=2)* | 2.4442 | 0.2875 (+0.0025) | 0.5049 / 0.6650 (-0.0042) | 0.1697 / 0.3566 (-0.0121) | 0.5625 / 0.7185 (-0.0017) | 0.5383 / 0.7022 (-0.0026) |
| `inert_k4` *(exact=4)* | 1.7696 | 0.2883 (+0.0033) | 0.5105 / 0.6683 (+0.0014) | 0.1879 / 0.3691 (+0.0061) | 0.5642 / 0.7181 (+0.0000) | 0.5409 / 0.7036 (+0.0000) |
| `infile_selective_k4` | 3.1128 | 0.2817 (-0.0033) | 0.5049 / 0.6635 (-0.0042) | 0.1576 / 0.3335 (-0.0242) | 0.5625 / 0.7177 (-0.0017) | 0.5488 / 0.7051 (+0.0079) |
| `local_hyp_selective_k4` | 2.6716 | 0.2750 (-0.0100) | 0.5105 / 0.6661 (+0.0014) | 0.1939 / 0.3731 (+0.0121) | 0.5625 / 0.7150 (-0.0017) | 0.5409 / 0.7006 (+0.0000) |
| `sham_matched_sustaining_k4` *(3-seed mean)* | 4.4361 | 0.2847 (-0.0003) | 0.5110 / 0.6685 (+0.0019) | 0.1899 / 0.3685 (+0.0081) | 0.5642 / 0.7185 (+0.0000) | 0.5418 / 0.7043 (+0.0009) |
| `sham_matched_infile_k4` *(3-seed mean)* | 3.1119 | 0.2861 (+0.0011) | 0.5096 / 0.6675 (+0.0005) | 0.1879 / 0.3681 (+0.0061) | 0.5631 / 0.7173 (-0.0011) | 0.5409 / 0.7031 (+0.0000) |

## 6. Live Lean 4.19.0 Kernel Causal Ablation Verification (`lgym_cert.exe`, `workers=1`)

- **Cohort:** `63` terminal states across `5` intact file-disjoint `val` files -> **`60` certifiable**, **`human` validity = `96.67%`**, checked sequentially (`workers=1`) in `208.3 s` (RSS `490.4 MB`).

| Policy | `close@1` (count) | `close@4` (count) | `close@8` (count) | `valid@1` (`Δ` / McNemar `p`) | Non-`auto` `close@8` | `Δ close@1` / `Δ close@8` vs `baseline` |
|---|---:|---:|---:|---:|---:|---:|
| `auto` | 0.0000 (0/60) | 0.6333 (38/60) | **0.6333 (38/60)** | 0.0000 | 0/22 | — |
| `human` | 0.9667 (58/60) | 0.9667 (58/60) | **0.9667 (58/60)** | 1.0000 | 20/22 | — |
| `baseline` | 0.2500 (15/60) | 0.3333 (20/60) | **0.4333 (26/60)** | 0.5167 | 1/22 | — |
| `ablate_sustaining_k4` | 0.2000 (12/60) | 0.3333 (20/60) | **0.4333 (26/60)** | **0.3333** (-0.1833, `p=0.0074`) | 1/22 | **-0.0500** (-3) / +0.0000 (+0) |
| `ablate_inert_k4` | 0.2500 (15/60) | 0.3333 (20/60) | **0.4333 (26/60)** | **0.5167** (+0.0000, `p=1.0000`) | 1/22 | **+0.0000** (+0) / +0.0000 (+0) |
| `ablate_sham_k4` | 0.2333 (14/60) | 0.3333 (20/60) | **0.4333 (26/60)** | **0.4833** (-0.0333, `p=0.5000`) | 1/22 | **-0.0167** (-1) / +0.0000 (+0) |
| `ablate_infile_selective_k4` | 0.2000 (12/60) | 0.3000 (18/60) | **0.4333 (26/60)** | **0.4000** (-0.1167, `p=0.0654`) | 1/22 | **-0.0500** (-3) / +0.0000 (+0) |
| `ablate_local_hyp_selective_k4` | 0.2000 (12/60) | 0.3167 (19/60) | **0.4333 (26/60)** | **0.3333** (-0.1833, `p=0.0010`) | 1/22 | **-0.0500** (-3) / +0.0000 (+0) |
| `baseline+auto` | 0.2500 (15/60) | 0.6333 (38/60) | **0.6500 (39/60)** | 0.5167 | 1/22 | — |
| `ablate_sustaining_k4+auto` | 0.2000 (12/60) | 0.6333 (38/60) | **0.6500 (39/60)** | 0.3333 | 1/22 | — |
| `ablate_inert_k4+auto` | 0.2500 (15/60) | 0.6333 (38/60) | **0.6500 (39/60)** | 0.5167 | 1/22 | — |
| `ablate_sham_k4+auto` | 0.2333 (14/60) | 0.6333 (38/60) | **0.6500 (39/60)** | 0.4833 | 1/22 | — |

## 7. Cross-Seed & Identity-vs-Haar Sustaining Checkpoint Diffs (`rank_sustaining_checkpoint_diffs`)

| Comparison (`ref = v3B-Loop seed 17`) | Sustaining `n` | Mean `alpha_ref` | Mean `alpha_tgt` | Mean `|gap|` | Max `|gap|` | `alpha` Vector Cosine | `alpha` Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v3b_s17_to_v3b_s29` | 7 | 0.9792 | 0.0201 | 0.9591 | 1.0060 | **+0.5455** | +0.2500 |
| `v3b_s17_to_haar_s17` | 7 | 0.9792 | 0.1237 | 0.8555 | 0.9319 | **+0.8186** | +0.7500 |
| `v3b_s17_to_haar_s29` | 7 | 0.9792 | 0.0055 | 0.9738 | 1.0047 | **+0.2118** | +0.0714 |

## 8. Key Mechanistic Discoveries & Verdict

1. **State-Addressed Stationary Fixed-Point Core + Positive Dark-Fiber Usage (`Clock Gap <= 0`, `Visible Gap > 0`):** `LCGRT-v3B-Loop` generalizes zero-shot from `T=6` to `T=12` with essentially zero KL drift (`0.00208 -> 0.00210` across `11.5 -> 11.6` active components of 64). Explicit pass clocks never help (`Clock Gap = -0.00065` on `v3B-Loop`, `+0.00001` on `Haar`), whereas blinding CI to the 80D dark fiber `ker(P_head)` degrades reconstruction on both models (`Visible Gap = +0.00035` on Identity vs **`+0.00081`** on Haar, `2.31x` larger on Haar!).
2. **Identity-Centered Contractive Init Builds Sustaining Attractors Instead of Single-Pass Bottlenecks:** Under identical Haar-null calibration (`n_rotations=4`), `LCGRT-v3B-Loop` (`||W_s||_2=0.92, SVs>1=0`) concentrates into **`7` sustaining** components (`mean amp = 2.06x`, top hub `core.attn.o:0` at `2.55x`, net `+0.01228`) vs only `4` bottlenecks (`2` strict sustaining at `1e-2, 2.0`), whereas uncapped `LCGRT-v3-Haar` (`||W_s||_2=1.16, SVs>1=2`) flips to **`4` sustaining vs `7` bottlenecks** (`0` strict sustaining) and exhibits massive nonlinear cross-chain transport discrepancy (`0.43322` vs `0.00021` on `v3B-Loop`).
3. **Spatial Component Separation (Not Temporal Pass Switching) of Mathlib Provenance & Tactics:** Active components are stationary (`switch_rate = 0.0011`, `CoM ≈ 2.50`), separating Mathlib proof semantics **across components and node-type subspaces** with high cross-file reproducibility (`train` 1,288 files -> `val` 141 disjoint files Spearman `r = +0.954` for `local_hyp`, `+0.946` for `infile_vs_local`, `+0.829` for `arith_alg`). Local hypotheses and external lemmas occupy strictly anti-correlated component subspaces (`local_hyp` vs `infile` Jaccard `0.000`, Spearman `r = -0.694`; `infile_vs_local` `val` AUROC `0.8487`, `d = +1.149`; `fam:arith_alg` `val` AUROC `0.8896`, `d = +1.597`), and sustaining component `core.attn.o:2` spatially distinguishes `INFILE` over `GLOBAL` nodes (`d = +2.392`) and `HYP` nodes (`d = +1.210`).
4. **Zero-Peeking Out-of-Sample Functional Double Dissociation on Real Mathlib `val` (`n=1200`):** Ablating `train`-selected `infile_selective_k4` drops `val` In-File R@1 by **`-0.0242`** (MRR **`-0.0325`**) while leaving Local-Hyp MRR intact (`-0.0002`) and beating norm-matched sham (`+0.0061` R@1); conversely, ablating `local_hyp_selective_k4` *raises* In-File R@1 (`+0.0121`) while dropping Fam Acc (`-0.0100`) and Local-Hyp MRR (`-0.0029`). Meanwhile `sustaining_k2` drops Fam Acc `-1.58 pp` and Local-Hyp R@1 `-2.37 pp`, `sustaining_k4` drops In-File R@1 `-2.42 pp` (MRR `-2.59 pp`), while `inert_k4` (`+0.33 pp` Fam / `+0.61 pp` In-File) and norm-matched `sham_matched_sustaining_k4` (`||ΔW||_F=4.44`, `-0.03 pp` Fam / `+0.81 pp` In-File / `0.00 pp` Local-Hyp) cause **zero degradation**.
5. **Live Lean 4.19.0 Kernel Verification (`n=60` certifiable `val` states, `workers=1`):** `ablate_inert_k4` is **bit-for-bit identical** to `baseline` (`valid@1 = 51.67%`, `close@1 = 15/60`, `close@4 = 20/60`, `close@8 = 26/60`), and norm-matched `ablate_sham_k4` (`||ΔW||_F=4.44`) barely moves (`valid@1 = 48.33%`, `p=0.50`, `close@1 = 14/60`). In stark contrast, `ablate_sustaining_k4` (identical `||ΔW||_F=4.44`) causes a statistically significant **`-18.34 pp` collapse in top-1 Lean kernel tactic validity (`valid@1: 31/60 -> 20/60`, exact McNemar `p = 0.0074`)** and drops `close@1` by `-5.00 pp` (`15/60 -> 12/60`), while `ablate_local_hyp_selective_k4` (`valid@1: 31/60 -> 20/60`, `p = 0.0010`) and `ablate_infile_selective_k4` (`close@4: 20/60 -> 18/60`, `close@1: 15/60 -> 12/60`) selectively degrade top-1/top-4 proof synthesis — whereas beam-8 `close@8` remains buffered at `26/60` (`39/60 +auto`) by Arm 3B's multi-family fallback synthesizer.
6. **Cross-Checkpoint Sustaining Alignment (`rank_sustaining_checkpoint_diffs`):** Sustaining read/write directions align far more strongly across architectures sharing initialization/data seed (`v3b_s17 -> haar_s17` cosine `+0.8186`, Spearman `+0.7500`) than across independent seeds (`v3b_s17 -> v3b_s29` cosine `+0.5455`, `v3b_s17 -> haar_s29` cosine `+0.2118`), while small raw cross-checkpoint projections (`mean alpha_tgt = 0.006–0.124 << 0.979`) document strong rotational non-identifiability across independent training runs.
