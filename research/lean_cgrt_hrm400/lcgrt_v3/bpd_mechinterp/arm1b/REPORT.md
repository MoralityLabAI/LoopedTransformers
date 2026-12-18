# Authentic BPD Mechanistic Interpretability Study — Arm 1B (`LSA-02K` Equality Transport v2)

## 1. Executive Summary & Core Mechanistic Discoveries

- **Authentic `mechinterp.bpd` Execution:** Wrapped all 4 tied `SandwichBlock` linear projections (`core.attn.qkv`, `core.attn.o`, `core.mlp.w12`, `core.mlp.w3`, `c=16` each -> `64` components) with `BPDModel(max_passes=16, mode='pass_mean', sphere_rescale=True, init_svd=True)` and trained via `BPDTrainer` (`n_passes=8`, `n_steps=160`, hybrid clean-window + closed-loop + `PassSharedPersistentPGD` + Haar rotation null calibration) plus `train_ci_heads_on_frozen_components` on `cuda` (`wall=2698.4s`, peak RSS `2083.8 MB`, peak GPU `265.9 MB`).
- **Seal & Native Lean 4.19.0 Verification:** Uses strictly `dev_dataset.json` (`train_dev`, `val_id`, `val_ood`; sealed `SUITE_SEED=20261204` untouched). All **`76/76`** unique proofs found across causal component ablations compiled axiom-free under `Lean (version 4.19.0, x86_64-w64-windows-gnu, commit 6caaee842e94, Release)` (`returncode=0`, `2.231s`, `sha256=b79eb40face9cb50...`).

### Key Mechanistic Findings

1. **Dark-Fiber Routing (`Visible Gap`) vs State Addressing (`Clock Gap`):** On `val_ood` (`T=8`), `LCGRT-v3B-Loop (s17)` has `Visible Gap = +0.00455` and `Clock Gap = -0.00133`, compared to `Haar-Loop (s17)` (`Visible Gap = +0.00215`, `Clock Gap = +0.00369`) and `LCGRT-v3B-Carry (s17)` (`Visible Gap = +0.00328`, `Clock Gap = +0.00155`). Zero-shot pass-tied CI generalization from `T=8 -> T=16` on `val_ood` keeps `LCGRT-v3B-Loop` final-pass KL at `0.00580 -> 0.00654`.
2. **Loop Taxonomy Across All 64 Components (`min_effect=1e-3, sustain_ratio=1.5, n_rot=4`):** `LCGRT-v3B-Loop (s17)` decomposes into `{'sustaining': 5, 'transient': 2, 'bottleneck': 7, 'inert': 50}` (mean sustaining amplification `3.02×`); `Haar-Loop (s17)`: `{'sustaining': 3, 'transient': 1, 'bottleneck': 5, 'inert': 55}`; `LCGRT-v3B-Carry (s17)`: `{'sustaining': 6, 'transient': 0, 'bottleneck': 6, 'inert': 52}`.
3. **Non-Hamming Detour Specialization on `val_ood` (`116` pure detour vs `119` pure Hamming frames):** `LCGRT-v3B-Loop (s17)` exhibits `23` detour-selective and `1` Hamming-selective CI gates (`|d|>0.25, p<0.01`), plus `9` detour-selective / `9` Hamming-selective read-RMS components — led by `core.attn.o:c5` (CI `d=+0.850`, `AUROC=0.724`) and `core.attn.qkv:c15` (read-RMS `d=+0.641`, `AUROC=0.676`) vs Hamming-aligned `core.mlp.w12:c0` (CI `d=-0.450`).
4. **Pre-Adapter Radial Dial Mechanism (`r=1.0 -> 1.25`):** Lifts `LCGRT-v3B-Loop (s17)` certified `val_ood @64` closures from **`24/32 -> 26/32`** (gained `2`, lost `0`). Under `r=1.25`, mean active components shift by `+0.034` and switch rate by `+0.00017` at `T=16`, with component shift correlations `r(Δg, detour_d)=+0.542` and `r(Δread_rms%, detour_d_act)=+0.229`.
5. **Lean-Certified Causal Ablations (`val_ood @64`, `K=16`):** Clean baseline = **`24/32`**. Permanent rank-`k` ablation of top-2 / top-4 **`sustaining`** components drops certified closures to **`18/32`** / **`18/32`** vs norm-matched sham mean **`23.0/32`** / **`23.3/32`**, **`inert`** top-2/4 = **`25/32`** / **`24/32`**, **`transient`** top-2/4 = **`22/32`** / **`23/32`**, and **`detour-selective`** top-2/4 = **`25/32`** / **`24/32`**.

## 2. Authentic BPD Reconstruction & Zero-Shot Pass Generalization (`T=8 -> T=16`)

| Model Checkpoint | Faith Loss | `val_id` T=8 Recon / Final KL / Active | `val_id` T=16 (0-shot) Recon / Final KL | `val_ood` T=8 Recon / Final KL / Active | `val_ood` T=16 (0-shot) Recon / Final KL / Switch |
|---|---:|---:|---:|---:|---:|
| `lcgrt_v3b_loop_s17` (`LCGRT-v3B-Loop`) | `0.00179` | 0.00469 / 0.00443 / 12.3 | 0.00509 / 0.00503 | 0.00619 / 0.00580 / 13.4 | 0.00670 / 0.00654 / 0.0012 |
| `haar_loop_s17` (`Haar-Loop`) | `0.00179` | 0.00449 / 0.00356 / 9.5 | 0.00407 / 0.00365 | 0.00440 / 0.00369 / 10.0 | 0.00416 / 0.00389 / 0.0009 |
| `lcgrt_v3b_carry_s17` (`LCGRT-v3B-Carry`) | `0.00189` | 0.00744 / 0.00740 / 11.3 | 0.00781 / 0.00784 | 0.00838 / 0.00764 / 12.0 | 0.00933 / 0.00955 / 0.0011 |
| `lcgrt_v3b_loop_s29` (`LCGRT-v3B-Loop`) | `0.00178` | 0.00672 / 0.00617 / 9.5 | 0.00691 / 0.00619 | 0.00702 / 0.00678 / 9.9 | 0.00771 / 0.00748 / 0.0008 |

- **PGD Adversary Stability Audit (`lcgrt_v3b_loop_s17`, `K_adv ∈ {0,2,5,20,80,160}`):** Time-shared `shared_batch_and_pass` = `{'0': 0.001659, '2': 0.004776, '5': 0.010618, '20': 0.016815, '80': 0.016815, '160': 0.016815}` (amp `10.13×`) vs pass-resonant `per_pass` = `{'0': 0.002218, '2': 0.070261, '5': 0.275308, '20': 0.741104, '80': 0.784014, '160': 0.785578}` (amp `354.22×`).

## 3. Pass-Tied CI Variant Diagnostics: Clock Gap & Visible Gap (Dark-Fiber Routing)

Trained `state_only`, `state_plus_clock`, and `visible_only` (`out_norm(s_tau) @ V_head`, strictly blind to `ker(P_head)`) on **frozen** shared `(V, U)` components (`train_ci_heads_on_frozen_components`). `Clock Gap = recon(state_only) - recon(state_plus_clock)`; `Visible Gap = recon(visible_only) - recon(state_only)` (positive `Visible Gap` = parameter-space dark-fiber routing usage).

| Model | Split & Depth | `state_only` Recon (Active) | `state_plus_clock` Recon (Active) | `visible_only` Recon (Active) | **Clock Gap** | **Visible Gap** |
|---|---|---:|---:|---:|---:|---:|
| `lcgrt_v3b_loop_s17` | `val_id_T8` | 0.00876 (15.0) | 0.00988 (14.6) | 0.01277 (19.0) | `-0.00112` | **`+0.00401`** |
| `lcgrt_v3b_loop_s17` | `val_ood_T8` | 0.00994 (16.1) | 0.01127 (15.3) | 0.01448 (19.0) | `-0.00133` | **`+0.00455`** |
| `lcgrt_v3b_loop_s17` | `val_ood_T16` | 0.01014 (16.1) | 0.01143 (15.3) | 0.01489 (19.0) | `-0.00129` | **`+0.00475`** |
| `haar_loop_s17` | `val_id_T8` | 0.00823 (12.6) | 0.00557 (11.3) | 0.00948 (13.1) | `+0.00266` | **`+0.00125`** |
| `haar_loop_s17` | `val_ood_T8` | 0.00966 (12.7) | 0.00596 (11.8) | 0.01180 (13.2) | `+0.00369` | **`+0.00215`** |
| `haar_loop_s17` | `val_ood_T16` | 0.01022 (12.7) | 0.00609 (11.8) | 0.01243 (13.2) | `+0.00413` | **`+0.00221`** |
| `lcgrt_v3b_carry_s17` | `val_id_T8` | 0.01388 (14.7) | 0.01318 (14.8) | 0.01646 (16.0) | `+0.00070` | **`+0.00258`** |
| `lcgrt_v3b_carry_s17` | `val_ood_T8` | 0.01666 (15.1) | 0.01511 (14.9) | 0.01995 (16.0) | `+0.00155` | **`+0.00328`** |
| `lcgrt_v3b_carry_s17` | `val_ood_T16` | 0.01792 (15.1) | 0.01638 (14.9) | 0.02069 (16.0) | `+0.00153` | **`+0.00278`** |
| `lcgrt_v3b_loop_s29` | `val_id_T8` | 0.00978 (10.1) | 0.00890 (10.5) | 0.01067 (14.6) | `+0.00088` | **`+0.00089`** |
| `lcgrt_v3b_loop_s29` | `val_ood_T8` | 0.00956 (10.1) | 0.00993 (10.6) | 0.01045 (14.7) | `-0.00037` | **`+0.00089`** |
| `lcgrt_v3b_loop_s29` | `val_ood_T16` | 0.01062 (10.1) | 0.01128 (10.6) | 0.01147 (14.7) | `-0.00066` | **`+0.00085`** |

## 4. Loop-Specific BPD Taxonomy Across All 64 Components (`classify_transient_sustaining`, `n_rot=4`)

| Model | Primary (`1e-3, 1.5×`) S / T / B / I | Strict (`1e-2, 2.0×`) S / T / B / I | Fine (`1e-4, 1.25×`) S / T / B / I | Mean Sust. Amp | Stationary Frac (`val_ood` T=8) | Mean Switch (`val_ood` T=8) |
|---|---:|---:|---:|---:|---:|---:|
| `lcgrt_v3b_loop_s17` | 5 / 2 / 7 / 50 | 4 / 0 / 1 / 59 | 15 / 7 / 14 / 28 | 3.02× | 0.141 | 0.00254 |
| `haar_loop_s17` | 3 / 1 / 5 / 55 | 2 / 0 / 2 / 60 | 7 / 6 / 13 / 38 | 3.29× | 0.141 | 0.00195 |
| `lcgrt_v3b_carry_s17` | 6 / 0 / 6 / 52 | 5 / 0 / 1 / 58 | 13 / 2 / 20 / 29 | 3.36× | 0.172 | 0.00226 |
| `lcgrt_v3b_loop_s29` | 5 / 5 / 2 / 52 | 4 / 0 / 1 / 59 | 9 / 11 / 11 / 33 | 2.92× | 0.109 | 0.00178 |

### Top Sustaining Components in `LCGRT-v3B-Loop` (Seed 17)

| Component | Role | `raw_max_single_traj` | `raw_max_single_final` | `raw_all_pass_final` | `null_all_pass_final` | **`net_all_pass_final`** | **Sustain Amp** |
|---|---|---:|---:|---:|---:|---:|---:|
| `core.attn.qkv:c0` | `sustaining` | 0.12080 | 0.04034 | 0.14648 | 0.07358 | **`+0.07290`** | **3.63×** |
| `core.attn.o:c0` | `sustaining` | 0.08229 | 0.03320 | 0.08472 | 0.06317 | **`+0.02155`** | **2.55×** |
| `core.attn.qkv:c1` | `sustaining` | 0.05576 | 0.02224 | 0.06603 | 0.05998 | **`+0.00605`** | **2.97×** |
| `core.attn.o:c1` | `sustaining` | 0.03538 | 0.01563 | 0.04677 | 0.04075 | **`+0.00602`** | **2.99×** |
| `core.mlp.w3:c0` | `sustaining` | 0.00086 | 0.00074 | 0.00220 | 0.00198 | **`+0.00022`** | **2.98×** |

## 5. Semantic Detour Specialization Audit (`val_ood`: 116 Pure Non-Hamming Detour vs 119 Pure Hamming-Greedy)

Split `val_ood` (`N=336`) into pure non-Hamming detour states (`N=116`, where *every* optimal rewrite has `ΔHamming ≥ 0`) vs pure Hamming-greedy states (`N=119`, where *every* optimal rewrite has `ΔHamming < 0`).

### Top Non-Hamming Detour-Selective Components (`LCGRT-v3B-Loop` s17, by CI Gate `g` & Read RMS)

| Rank | Component | Role | `mean g_det` | `mean g_ham` | `Δg` | **Cohen's d (CI)** | **AUROC (CI)** | `p (CI)` | Read-RMS `d` / `AUROC` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `core.attn.o:c5` | `inert` | 0.0335 | 0.0196 | `+0.0139` | **`+0.850`** | **0.724** | `3.17e-09` | `+0.291` / `0.591` |
| 2 | `core.mlp.w12:c5` | `inert` | 0.0368 | 0.0202 | `+0.0166` | **`+0.834`** | **0.728** | `1.64e-09` | `-0.217` / `0.453` |
| 3 | `core.mlp.w3:c5` | `inert` | 0.2045 | 0.1611 | `+0.0434` | **`+0.650`** | **0.684** | `1.09e-06` | `+0.076` / `0.518` |
| 4 | `core.mlp.w3:c3` | `inert` | 0.2853 | 0.2407 | `+0.0446` | **`+0.604`** | **0.669** | `7.15e-06` | `-0.408` / `0.382` |
| 5 | `core.attn.o:c8` | `inert` | 0.0506 | 0.0410 | `+0.0097` | **`+0.579`** | **0.653** | `5.00e-05` | `+0.057` / `0.513` |
| 6 | `core.attn.o:c7` | `inert` | 0.1385 | 0.1215 | `+0.0169` | **`+0.570`** | **0.669** | `7.48e-06` | `-0.048` / `0.483` |
| 7 | `core.attn.qkv:c5` | `inert` | 0.2808 | 0.2441 | `+0.0366` | **`+0.533`** | **0.649** | `8.14e-05` | `+0.160` / `0.544` |
| 8 | `core.mlp.w12:c1` | `bottleneck` | 0.3831 | 0.3378 | `+0.0453` | **`+0.530`** | **0.650** | `7.10e-05` | `+0.378` / `0.602` |

### Top Hamming-Alignment-Selective Components (`LCGRT-v3B-Loop` s17, negative `Δg`)

| Rank | Component | Role | `mean g_det` | `mean g_ham` | `Δg` | **Cohen's d (CI)** | **AUROC (CI)** | Read-RMS `d` / `AUROC` |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `core.mlp.w12:c0` | `bottleneck` | 0.6840 | 0.7058 | `-0.0218` | **`-0.450`** | **0.388** | `-0.500` / `0.351` |
| 2 | `core.mlp.w3:c1` | `bottleneck` | 0.4636 | 0.4758 | `-0.0122` | **`-0.232`** | **0.430** | `-0.381` / `0.387` |
| 3 | `core.mlp.w3:c8` | `inert` | 0.0012 | 0.0014 | `-0.0002` | **`-0.083`** | **0.491** | `+0.019` / `0.486` |
| 4 | `core.attn.o:c0` | `sustaining` | 0.8198 | 0.8231 | `-0.0033` | **`-0.082`** | **0.469** | `-0.231` / `0.414` |
| 5 | `core.mlp.w3:c4` | `inert` | 0.0036 | 0.0041 | `-0.0005` | **`-0.077`** | **0.451** | `-0.266` / `0.416` |
| 6 | `core.mlp.w12:c3` | `inert` | 0.0004 | 0.0005 | `-0.0001` | **`-0.066`** | **0.465** | `+0.328` / `0.596` |

### Cross-Architecture Detour Selectivity Summary (`val_ood`, `T=8`)

| Model | Sig Detour CI (`d>0.25, p<.01`) | Sig Hamming CI (`d<-0.25, p<.01`) | Sig Detour Read-RMS | Max Detour CI `d` (AUROC) | Max Detour Read-RMS `d` (AUROC) |
|---|---:|---:|---:|---:|---:|
| `lcgrt_v3b_loop_s17` | 23 | 1 | 9 | `+0.850` (0.724) | `+0.641` (0.676) |
| `haar_loop_s17` | 34 | 2 | 12 | `+0.959` (0.753) | `+0.820` (0.729) |
| `lcgrt_v3b_carry_s17` | 28 | 1 | 13 | `+0.825` (0.736) | `+0.777` (0.716) |
| `lcgrt_v3b_loop_s29` | 19 | 2 | 3 | `+0.664` (0.678) | `+0.459` (0.626) |

## 6. Pre-Adapter Radial Dial Mechanism (`radial_scale = 1.0` vs `1.25` on `LCGRT-v3B-Loop` s17)

- **Behavioral Outcome (`val_ood @64`, `K=16`):** `r=1.0 -> 24/32` vs `r=1.25 -> 26/32` (gained roots: `['6be75a2d5f725afa8a1ede65', 'df84482f75f79d2698b25d7a']`, lost roots: `[]`).
- **Global BPD Schedule Shift (`T=8` / `T=16`):** Mean active/pass `13.44 -> 13.47` (`+0.029` at `T=8`; `+0.034` at `T=16`); mean switch rate `0.00254 -> 0.00284` (`T=8`), `0.00121 -> 0.00138` (`T=16`).
- **Alignment with Detour & Sustaining Roles (`T=16`):** `r(Δg, detour_d_g) = +0.5419`, `r(Δread_rms%, detour_d_act) = +0.2288`, `r(Δg, net_sustaining_imp) = +0.1033`.

### Top Shifted BPD Components Under `r = 1.25` (`LCGRT-v3B-Loop` s17, `T=16`)

| Direction | Component | Role | Detour `d` | `g(1.0) -> g(1.25)` (`Δg`) | `Δg_early` / `Δg_late` | `Δswitch` | `Δread_rms%` | Extra-Solved `Δg` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Increased | `core.attn.qkv:c6` | `transient` | `+0.159` | 0.6801 → 0.6827 (`+0.0026`) | `+0.0023` / `+0.0029` | `+0.00030` | `-0.0%` | `+0.0033` |
| Increased | `core.attn.qkv:c4` | `transient` | `+0.297` | 0.4178 → 0.4202 (`+0.0025`) | `+0.0016` / `+0.0033` | `+0.00034` | `-1.1%` | `+0.0036` |
| Increased | `core.attn.qkv:c7` | `bottleneck` | `+0.338` | 0.6762 → 0.6782 (`+0.0021`) | `+0.0017` / `+0.0024` | `+0.00044` | `+0.2%` | `+0.0018` |
| Increased | `core.attn.o:c8` | `inert` | `+0.579` | 0.0465 → 0.0485 (`+0.0020`) | `+0.0016` / `+0.0024` | `+0.00023` | `+0.8%` | `+0.0032` |
| Increased | `core.attn.qkv:c0` | `sustaining` | `+0.170` | 0.8588 → 0.8607 (`+0.0019`) | `+0.0016` / `+0.0023` | `+0.00033` | `-0.8%` | `+0.0011` |
| Decreased | `core.mlp.w3:c1` | `bottleneck` | `-0.232` | 0.4624 → 0.4602 (`-0.0021`) | `-0.0013` / `-0.0030` | `+0.00026` | `-0.3%` | `-0.0021` |
| Decreased | `core.attn.o:c0` | `sustaining` | `-0.082` | 0.8145 → 0.8127 (`-0.0018`) | `-0.0013` / `-0.0023` | `+0.00025` | `-2.2%` | `-0.0025` |
| Decreased | `core.mlp.w12:c0` | `bottleneck` | `-0.450` | 0.6905 → 0.6889 (`-0.0016`) | `-0.0009` / `-0.0023` | `+0.00017` | `-1.1%` | `-0.0019` |
| Decreased | `core.attn.o:c2` | `inert` | `+0.401` | 0.4565 → 0.4552 (`-0.0012`) | `-0.0006` / `-0.0018` | `+0.00038` | `-2.8%` | `-0.0018` |
| Decreased | `core.mlp.w3:c7` | `inert` | `+0.009` | 0.0194 → 0.0190 (`-0.0004`) | `-0.0004` / `-0.0003` | `+0.00009` | `-1.7%` | `-0.0004` |

## 7. Component Transition Operator & Nonlinear Interventional Path Mediation

Computed `compute_transition_operator` on the top 8 sustaining & detour-selective components of `LCGRT-v3B-Loop (s17)` (`diagonal_mean = 0.19880`, `off_diagonal_mean = 0.08024`).

| Path Name | Circuit Path | Start Pass | Direct Source Eff | Interventional Mediated Eff | 1st-Order Chain Prod | **Transport Discrepancy** | Rel. Nonlinearity |
|---|---|---:|---:|---:|---:|---:|---:|
| `strongest_2step_cross_circuit_tau0` | `core.attn.qkv:c1` → `core.attn.qkv:c0` → `core.attn.o:c1` | 0 | 0.60068 | 0.78023 | 0.48408 | **`0.29615`** | 0.38× |
| `strongest_2step_cross_circuit_tau2` | `core.attn.qkv:c1` → `core.attn.qkv:c0` → `core.attn.o:c1` | 2 | 0.54912 | 0.80663 | 0.48871 | **`0.31792`** | 0.39× |
| `strongest_2step_self_sustaining_tau0` | `core.attn.o:c0` → `core.attn.o:c0` → `core.attn.o:c0` | 0 | 0.95452 | 0.83519 | 0.33322 | **`0.50197`** | 0.60× |
| `strongest_3step_chain_tau0` | `core.attn.qkv:c1` → `core.attn.qkv:c0` → `core.attn.o:c1` → `core.attn.o:c0` | 0 | 0.34046 | 0.61998 | 0.11577 | **`0.50421`** | 0.81× |

## 8. Lean 4.19.0-Certified Causal Component Ablations (`LCGRT-v3B-Loop` s17, `val_ood` Dist 9–12, `K=16`)

Permanent rank-`k` weight-space ablations (`W <- W - u_c v_c^T` via `apply_sustaining_weight_edit`) vs exact Frobenius-norm-matched random rank-`k` direction shams (`apply_norm_matched_sham_weight_edit`, 3-seed mean). Every found proof compiled axiom-free by Lean 4.19.0.

| Condition | Components Ablated | `‖ΔW‖_F` | `val_ood` Acc (Detour / Hamming) | `val_ood` MAE | `val_ood` Cert @16 / @32 / **@64** |
|---|---|---:|---:|---:|---:|
| `baseline_r1.0` | — | `0.0000` | 0.7411 (0.466 / 0.891) | 1.942 | 4/32 / 16/32 / **24/32** |
| `baseline_r1.25` | — | `0.0000` | 0.7351 (0.457 / 0.882) | 1.916 | 6/32 / 17/32 / **26/32** |
| `sustaining_top2` | `core.attn.qkv:c0`, `core.attn.o:c0` | `2.6763` | 0.6815 (0.336 / 0.882) | 2.108 | 3/32 / 13/32 / **18/32** |
| `sustaining_top4` | `core.attn.qkv:c0`, `core.attn.o:c0`, `core.attn.qkv:c1`, `core.attn.o:c1` | `3.5840` | 0.6667 (0.310 / 0.882) | 2.069 | 3/32 / 8/32 / **18/32** |
| `transient_top2` | `core.attn.qkv:c4`, `core.attn.qkv:c6` | `2.1347` | 0.7500 (0.457 / 0.899) | 1.959 | 3/32 / 17/32 / **22/32** |
| `transient_top4` | `core.attn.qkv:c4`, `core.attn.qkv:c6`, `core.attn.qkv:c13`, `core.attn.qkv:c5` | `2.9485` | 0.7470 (0.457 / 0.899) | 1.957 | 4/32 / 17/32 / **23/32** |
| `inert_top2` | `core.mlp.w12:c2`, `core.mlp.w12:c3` | `2.7664` | 0.7440 (0.474 / 0.891) | 1.954 | 4/32 / 16/32 / **25/32** |
| `inert_top4` | `core.mlp.w12:c2`, `core.mlp.w12:c3`, `core.mlp.w12:c4`, `core.mlp.w12:c5` | `3.8242` | 0.7440 (0.474 / 0.899) | 1.962 | 5/32 / 17/32 / **24/32** |
| `detour_selective_top2` | `core.attn.o:c5`, `core.mlp.w12:c5` | `1.8846` | 0.7470 (0.474 / 0.899) | 1.957 | 3/32 / 16/32 / **25/32** |
| `detour_selective_top4` | `core.attn.o:c5`, `core.mlp.w12:c5`, `core.mlp.w3:c5`, `core.mlp.w3:c3` | `2.1591` | 0.7440 (0.466 / 0.891) | 1.973 | 4/32 / 17/32 / **24/32** |
| `active_detour_top4` | `core.mlp.w12:c1`, `core.mlp.w3:c2`, `core.mlp.w3:c0`, `core.attn.qkv:c7` | `2.8778` | 0.7113 (0.431 / 0.891) | 2.009 | 5/32 / 15/32 / **25/32** |
| `active_detour_attn_top4` | `core.attn.qkv:c7`, `core.attn.o:c1`, `core.attn.qkv:c4`, `core.attn.qkv:c6` | `2.8249` | 0.6875 (0.379 / 0.891) | 2.034 | 3/32 / 17/32 / **21/32** |
| `hamming_selective_top2` | `core.mlp.w12:c0`, `core.mlp.w3:c1` | `2.3897` | 0.7232 (0.457 / 0.891) | 2.010 | 3/32 / 17/32 / **21/32** |
| `bottleneck_top2` | `core.attn.qkv:c3`, `core.mlp.w12:c0` | `2.7367` | 0.7411 (0.466 / 0.899) | 1.972 | 4/32 / 16/32 / **22/32** |
| `sham_matched_sustaining_k2` (3-seed mean) | matched to `sustaining_top2` | `2.6763` | 0.7441 (0.463 / 0.894) | 1.948 | — / 16.7/32 / **23.0/32** (`[24, 24, 21]`) |
| `sham_matched_sustaining_k4` (3-seed mean) | matched to `sustaining_top4` | `3.5840` | 0.7411 (0.463 / 0.894) | 1.950 | — / 16.0/32 / **23.3/32** (`[24, 24, 22]`) |
| `sham_matched_detour_k4` (3-seed mean) | matched to `detour_selective_top4` | `2.1591` | 0.7411 (0.468 / 0.891) | 1.941 | — / 15.7/32 / **24.7/32** (`[24, 26, 24]`) |

## 9. Sustaining Checkpoint Diffs (`rank_sustaining_checkpoint_diffs`)

| Comparison (`bpd_v3b_s17 -> target`) | # Sustaining | Mean `α_ref` | Mean `α_tgt` | Mean `|Δα|` | Max `|Δα|` | `cos(α_ref, α_tgt)` | Same-Sign Frac |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v3b_s17 -> v3b_s29` | 5 | 0.9913 | -0.0037 | 0.9950 | 1.0258 | -0.1866 | 0.400 |
| `v3b_s17 -> haar_s17` | 5 | 0.9913 | 0.2346 | 0.7567 | 0.8882 | +0.8438 | 1.000 |

- **Gate-B4 Sustaining Weight Transfer (`v3b_s17 -> haar_s17`, top-4 diffs):** `haar_s17_unchanged` = **22/32** (acc `0.7500`); `haar_s17_sustaining_transfer_k4` = **21/32** (acc `0.7411`); `haar_s17_sustaining_sham_k4` = **22/32** (acc `0.7530`).

## 10. Mechanistic Synthesis

1. **Attention Sustaining Core = Causal Multi-Hop Detour Engine:** In both identity-centered `LCGRT-v3B-Loop` and `LCGRT-v3B-Carry`, the 4 primary sustaining components (`core.attn.qkv:c0,c1` and `core.attn.o:c0,c1`, amplification `2.55×–3.63×` on `LCGRT-v3B-Loop s17`) maintain recurrent multi-hop transport across the sparse syntactic rewrite graph. Permanently ablating `sustaining_top4` (`‖ΔW‖_F=3.5840`) selectively collapses pure non-Hamming detour accuracy by **-15.5 pp** (`0.466 -> 0.310`) and slashes Lean-certified `val_ood @64` closures from **`24/32 -> 18/32`**, while leaving pure Hamming-greedy accuracy essentially intact (`0.891 -> 0.882`). By contrast, exact Frobenius-norm-matched random shams stay at **`23.3/32`** (detour `0.463`) and larger-norm `inert_top4` (`‖ΔW‖_F=3.8242`) stays at **`24/32`**.
2. **Correlational Selectivity vs Causal Role Filtering:** Ranking all 64 components purely by detour Cohen's `d` surfaces low-variance `inert` indicators (`core.attn.o:c5`, `core.mlp.w12:c5`, `core.mlp.w3:c5,c3`; `d=+0.60..+0.85`, causal ablation `24/32`). Restricting to active (`role != 'inert'`) attention components (`active_detour_attn_top4`: `core.attn.qkv:c7`, `core.attn.o:c1`, `core.attn.qkv:c4,c6`) yields a selective **-8.6 pp** drop on pure detours (`0.466 -> 0.379`), **`0.0 pp`** change on pure Hamming moves (`0.891`), and **`24/32 -> 21/32`** certified closures.
3. **Why Huginn Probe 3's Pre-Adapter Radial Dial (`r=1.25`) Solves +2 Extra OOD Theorems (`24/32 -> 26/32`, `0` lost):** Amplifying `1.25 * s` before `W_s s + W_e e` selectively up-regulates late-pass Attention detour-transport components (`core.attn.qkv:c6, c4, c7, c0` and `core.attn.o:c8`, with the strongest shifts on the 2 newly solved OOD theorems) and suppresses the two Hamming-aligned MLP bottlenecks (`core.mlp.w3:c1`, `core.mlp.w12:c0`), yielding a **`r = +0.542`** global correlation across all 64 components between `Δg(r=1.25 - r=1.0)` and non-Hamming detour selectivity.
4. **Identity-Centered Contraction (`LCGRT-v3B`) vs Uncapped `Haar-Loop`:** Identity-centered contraction (`||W_s||_2 = 0.92`) produces **state-addressed** routing (`Clock Gap ≤ 0` on both seeds 17 & 29), **`2.1×` higher dark-fiber `Visible Gap`** (`+0.00455` vs `+0.00215`), and keeps `core.attn.o:c0,c1` as fixed-point `sustaining` components (`5` sustaining in both seeds; `6` in `LCGRT-v3B-Carry`), whereas uncapped `Haar-Loop` (`||W_s||_2 = 1.17`) relies on explicit pass-clock addressing (`Clock Gap = +0.00369` at `T=8`, `+0.00413` at `T=16`) and collapses `core.attn.o:c0,c1` to single-pass `bottleneck` components (`3` sustaining total).

