# Arm 3B Report: Structured Mathlib Premise-Graph + Causal In-File Retrieval + Arm 2 LSA/BPD/CGRT v3 Stack

> [!IMPORTANT]
> **Split Policy:** `development_only (train.jsonl.gz + val.jsonl.gz ONLY; all test_* splits sealed & untouched)` — zero access to `test_file`, `test_long`, or `test_family`.
> **3-Way File Disjointness:** `train=2915` files, `train_hard_adapt=459` files, `val=141` files (`0` pairwise overlap).
> **Compute Regime:** CPU FP32 (`2` threads, `PASSIVE` OpenMP, `0 MiB` GPU VRAM), Peak Python RSS `1399.8 MB`, Total runtime `4184.52 s`.

## 1. Upgraded 28-Node Proof-State + Causal In-File Preceding-Lemma Graph

- **Global Train-Only Retriever:** indexed `69424` certified train rows -> `10000` Mathlib lemmas (`5290` co-occurrence pairs).
- **Causal In-File Retriever:** parses ONLY lines `< row["line"]` from Mathlib `.lean` source files, strictly excluding `row["decl"]` (enclosing header, full name, short suffix) and all future lines (verified by unit tests in `test_arm3b.py`), computing BM25 IDF strictly over legal preceding declarations.
- **Val Premise Visibility Jump:** Arm 3 global-only baseline was `52.40%`. On Arm 3B `val` (`n=1200`): local+global-only is **`53.33%`**, adding causal in-file preceding lemmas lifts total visibility to **`59.75%`** (**`+6.42 pp`** from in-file alone, **`+7.35 pp`** vs Arm 3!), with **`13.75%`** (`n=165`) of all `val` rows having a visible ground-truth **in-file preceding lemma** (`non_simp_prem=716`, `hard_multihop=379`, `plain_auto=83`).

## 2. Param-Matched Architecture Comparison (2-Seed Mean on File-Disjoint `val`)

| Architecture | Params | Default K | Fam Acc | Macro-F1 | `simp_auto` Rate | Non-`simp` R@1 | Non-`simp` R@4 | Non-`simp` MRR | In-File R@1 | In-File MRR | Hard Multi-Hop R@1 | Hard Multi-Hop MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flat` | 218,346 | 4 | 0.2904 | 0.2399 | 0.0445 | 0.5091 | 0.8492 | 0.6636 | 0.1879 | 0.3613 | 0.5475 | 0.7037 |
| `lcgrt_v3_haar` | 218,162 | 6 | 0.2737 | 0.2004 | 0.0238 | 0.5000 | 0.8492 | 0.6612 | 0.2061 | 0.3884 | 0.5370 | 0.6997 |
| `lcgrt_v3b_loop` | 218,162 | 6 | 0.2808 | 0.2022 | 0.0379 | 0.5035 | 0.8478 | 0.6645 | 0.1940 | 0.3805 | 0.5395 | 0.7027 |

## 3. Loop Depth Scaling (`K = 1..16`): Identity-Centered `LCGRT-v3B-Loop` vs Haar `LCGRT-v3-Haar`

| K | `v3B-Loop` Fam Acc | `v3B-Loop` Non-`simp` R@1 / MRR | `v3B-Loop` In-File R@1 / MRR | `v3B-Loop` Hard R@1 / MRR | `v3-Haar` Fam Acc | `v3-Haar` Non-`simp` R@1 / MRR | `v3-Haar` In-File MRR | `v3-Haar` Hard MRR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2792 | 0.5084 / 0.6658 | 0.1879 / 0.3755 | 0.5489 / 0.7077 | 0.2725 | 0.4930 / 0.6567 | 0.4059 | 0.6988 |
| 2 | 0.2787 | 0.5042 / 0.6643 | 0.1909 / 0.3766 | 0.5422 / 0.7043 | 0.2771 | 0.4986 / 0.6610 | 0.3751 | 0.7017 |
| 4 | 0.2792 | 0.5035 / 0.6644 | 0.1940 / 0.3800 | 0.5395 / 0.7030 | 0.2733 | 0.5007 / 0.6618 | 0.3880 | 0.7007 |
| 6 | 0.2808 | 0.5035 / 0.6645 | 0.1940 / 0.3805 | 0.5395 / 0.7027 | 0.2737 | 0.5000 / 0.6612 | 0.3884 | 0.6997 |
| 8 | 0.2808 | 0.5035 / 0.6645 | 0.1940 / 0.3805 | 0.5395 / 0.7027 | 0.2729 | 0.4993 / 0.6609 | 0.3884 | 0.6999 |
| 12 | 0.2808 | 0.5035 / 0.6645 | 0.1940 / 0.3805 | 0.5395 / 0.7027 | 0.2729 | 0.4993 / 0.6609 | 0.3885 | 0.6999 |
| 16 | 0.2808 | 0.5035 / 0.6645 | 0.1940 / 0.3805 | 0.5395 / 0.7027 | 0.2729 | 0.4993 / 0.6609 | 0.3885 | 0.6999 |

## 4. Mechanistic Diagnostics (`LCGRT-v3B-Loop` Identity vs `LCGRT-v3-Haar`, Seed 17)

- **Spectral Audit (`LCGRT-v3B-Loop`, capped `<= 0.92`):** `sigma1(W_s) = 0.9200` (`SVs>1 = 0`), `sigma1(W_e) = 1.8301`, `ratio = 0.5027`, `erank(W_s) = 89.26`, `top-8 overlap = 0.2553`.
- **Spectral Audit (`LCGRT-v3-Haar`):** `sigma1(W_s) = 1.1631` (`SVs>1 = 2`), `sigma1(W_e) = 2.0748`, `ratio = 0.5606`, `erank(W_s) = 89.85`, `top-8 overlap = 0.3451`.
- **Contraction Curve `cos(s_r, s_16)` (r=1,2,4,6,8,12,16):**
  - `LCGRT-v3B-Loop`: r=1:0.9561, r=2:0.9903, r=4:0.9991, r=6:0.9998, r=8:1.0000, r=12:1.0000, r=16:1.0000 (pert gain K=16: `0.539`).
  - `LCGRT-v3-Haar`: r=1:0.9072, r=2:0.9741, r=4:0.9946, r=6:0.9983, r=8:0.9998, r=12:1.0000, r=16:1.0000 (pert gain K=16: `0.551`).
- **BPD Pass-Component Audit (`K=12`, `early_late_profile_cos`):** `v3B-Loop` (`qkv=0.9997`, `o=1.0000`, `mlp.w3=0.9999`) vs `v3-Haar` (`qkv=0.9998`, `o=1.0000`, `mlp.w3=0.9997`).
- **LMT-03 Depth-Gradient Cosines (`K in {1,2,4,6,8,12}`):**
  - `LCGRT-v3B-Loop`: `{'cos_1_2': 0.8337, 'cos_1_4': 0.7081, 'cos_1_6': 0.6961, 'cos_1_8': 0.6947, 'cos_1_12': 0.695, 'cos_2_4': 0.9546, 'cos_2_6': 0.9418, 'cos_2_8': 0.9396, 'cos_2_12': 0.9393, 'cos_4_6': 0.9977, 'cos_4_8': 0.9966, 'cos_4_12': 0.9962, 'cos_6_8': 0.9998, 'cos_6_12': 0.9996, 'cos_8_12': 0.9999}`
  - `LCGRT-v3-Haar`: `{'cos_1_2': 0.668, 'cos_1_4': 0.6176, 'cos_1_6': 0.6327, 'cos_1_8': 0.6354, 'cos_1_12': 0.6362, 'cos_2_4': 0.9118, 'cos_2_6': 0.91, 'cos_2_8': 0.9096, 'cos_2_12': 0.9095, 'cos_4_6': 0.9905, 'cos_4_8': 0.9895, 'cos_4_12': 0.989, 'cos_6_8': 0.9992, 'cos_6_12': 0.9988, 'cos_8_12': 1.0}`

## 5. LSA Dark-Fiber Rotation, BPD Visit-Decoupled, Real CGRT v3, and BPD Exact Null-Space

### 5a. LSA Exact Dark-Fiber Rotation (`fiber_preserving_dark_patch`, `chord=0.25`, `K=12`, `head_rank=16`, `dark_dim=80`)

| Model | Condition | Mid (`r=6`) `|Δfam|` | Mid (`r=6`) `|Δprem|` | Final (`r=12`) `|Δfam|` | Final (`r=12`) `|Δprem|` | Max Head Inv Err | Max Radius Err |
|---|---|---:|---:|---:|---:|---:|---:|
| `LCGRT-v3B-Loop` | `dark_fiber_exact` | 0.00032 | 0.00070 | 0.000000 | 0.000000 | 1.01e-06 | 1.96e-07 |
| `LCGRT-v3B-Loop` | `matched_dark_sham_mean3` | 0.00015 | 0.00038 | 0.000000 | 0.000000 | 4.41e-07 | 1.97e-07 |
| `LCGRT-v3B-Loop` | `obs_fiber` | 0.00041 | 0.00072 | 0.380053 | 0.868782 | 0.00e+00 | 1.96e-07 |
| `LCGRT-v3B-Loop` | `pure_radial_control` | 0.00014 | 0.00028 | 0.000003 | 0.000005 | 0.00e+00 | 0.00e+00 |
| `LCGRT-v3-Haar` | `dark_fiber_exact` | 0.00016 | 0.00021 | 0.000000 | 0.000000 | 8.33e-07 | 1.98e-07 |
| `LCGRT-v3-Haar` | `matched_dark_sham_mean3` | 0.00007 | 0.00014 | 0.000000 | 0.000000 | 3.64e-07 | 1.98e-07 |
| `LCGRT-v3-Haar` | `obs_fiber` | 0.00020 | 0.00021 | 0.334090 | 0.877050 | 0.00e+00 | 2.94e-07 |
| `LCGRT-v3-Haar` | `pure_radial_control` | 0.00010 | 0.00018 | 0.000002 | 0.000005 | 0.00e+00 | 0.00e+00 |

- **Dark-Fiber Mid-Loop Signal-to-Sham Ratio (`dark_fiber_exact / matched_dark_sham`):** `LCGRT-v3B-Loop` = **`2.14x`** (fam) / **`1.85x`** (prem) vs `LCGRT-v3-Haar` = **`2.11x`** (fam) / **`1.46x`** (prem).

### 5b. BPD Visit-Decoupled Adapters (`rank=8`, `1,536` Params, Fit on `train_hard_adapt`, Eval on `val`)

| Mode | `val` K=6 Auto Coll. | `val` K=6 Auto Drift | `val` K=12 Non-`simp` R@1 / MRR | `val` K=12 In-File R@1 / MRR | `val` K=12 Hard R@1 / MRR | `val` K=12 Prem-R@1 Coll. |
|---|---:|---:|---:|---:|---:|---:|
| `base` (0 params) | 0.0000 | 0.00000 | 0.5112 / 0.6684 | 0.1879 / 0.3699 | 0.5435 / 0.7043 | 0.0000 |
| `early_only` *(selected)* | 0.4000 | 0.14959 | 0.5084 / 0.6673 | 0.1879 / 0.3695 | 0.5409 / 0.7033 | 0.0054 |
| `late_only` | 1.0000 | 0.89400 | 0.5112 / 0.6674 | 0.1758 / 0.3591 | 0.5646 / 0.7163 | 0.0436 |
| `shared_all` | 1.0000 | 0.89753 | 0.5112 / 0.6677 | 0.1758 / 0.3602 | 0.5646 / 0.7167 | 0.0436 |

### 5c. Real CGRT v3 Multi-Context Scoring (Fit on File-Disjoint `train_hard_adapt`, Eval on `val`)

- **Context Disagreement (`train_hard_adapt` / `val`):** Premise top-1 disagreement = **`2.13%` / `1.50%`**, Family top-1 disagreement = **`4.53%` / `4.42%`**.
- **5-Fold File-Grouped CV AUC (`train_hard_adapt`):** **`0.8458`** (train AUC `0.8477`, `n=30951` candidate rows). Family blend weights: `{'ctx1': 0.3333, 'ctx2': 0.3333, 'ctx3': 0.3334}`.

| Scorer | Fam Acc | Macro-F1 | Non-`simp` Prem R@1 | Non-`simp` Prem R@4 | Non-`simp` MRR | In-File R@1 / MRR | Hard Multi-Hop R@1 / MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ctx1_base_K6` | 0.2875 | 0.2078 | 0.5112 | 0.8450 | 0.6684 | 0.1879 / 0.3699 | 0.5435 / 0.7043 |
| `ctx2_deep_radial_K12_r1.25` | 0.2892 | 0.2097 | 0.5084 | 0.8464 | 0.6668 | 0.1818 / 0.3645 | 0.5409 / 0.7038 |
| `ctx3_dark_bpd_K12` | 0.2867 | 0.2073 | 0.5084 | 0.8478 | 0.6672 | 0.1879 / 0.3699 | 0.5409 / 0.7031 |
| `flop_matched_K16` | 0.2875 | 0.2078 | 0.5112 | 0.8450 | 0.6684 | 0.1879 / 0.3699 | 0.5435 / 0.7043 |
| `cgrt_v3` | 0.2875 | 0.2085 | 0.4944 | 0.8534 | 0.6569 | 0.1152 / 0.3102 | 0.5435 / 0.7030 |
| `cgrt_shuf` | 0.1125 | 0.0944 | 0.0922 | 0.3338 | 0.2524 | 0.0242 / 0.1596 | 0.1161 / 0.3003 |

### 5d. BPD Exact Null-Space Steering (`d_in=96`, `n_keep_exact=64 < 96`, `ridge_rel=0.01`)

| Method | Train Fam `keep_leak` | Train Prem `keep_leak` | Val Auto Coll. | Val All-Fam Coll. | Val Prem-R@1 Coll. | Val Hard Fam Rec. | Val Non-`simp` R@1 / MRR | Val In-File R@1 / MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.00e+00 | 0.00e+00 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5112 / 0.6684 | 0.1879 / 0.3699 |
| `bpd_nullspace_exact` | 8.68e-17 | 7.12e-17 | 0.0000 | 0.1362 | 0.0136 | 0.0449 | 0.5098 / 0.6674 | 0.1939 / 0.3729 |
| `bpd_nullspace_energy90` | 6.04e-02 | 3.18e-02 | 0.0000 | 0.7826 | 0.0436 | 0.2598 | 0.5084 / 0.6640 | 0.2242 / 0.3857 |
| `unprotected_svd` | 1.96e-01 | 1.71e-01 | 0.9000 | 0.7710 | 0.6104 | 0.2734 | 0.2863 / 0.4758 | 0.2667 / 0.4164 |
| `label_shuffled_nullspace_sham` | 3.68e-17 | 4.42e-17 | 0.0000 | 0.1246 | 0.0191 | 0.0430 | 0.5042 / 0.6634 | 0.1758 / 0.3676 |

## 6. Live Lean 4.19.0 Kernel Certification Slice on File-Disjoint `val` (Testing H2)

- **Cohort:** `63` terminal states across `5` intact file-disjoint `val` files -> **`63` reached, `60` certifiable**, **`human` validity = `96.67%`** (`22` NOT closed by `auto@8`, `36` NOT closed by `auto_no_exactq@8`), checked sequentially (`workers=1`) in `128.6 s`.
- **Infrastructure Note:** Static header scan of the read-only Mathlib 4.19.0 build detected `18` zeroed `.olean` files on disk (including `Aesop.Index.olean` and `Batteries.Lean.Expr.olean`), leaving `6` cleanly elaborable `val` files; Arm 3B evaluated all intact files with `>= 2` terminal states (`Mathlib/Order/Monotone/Defs.lean, Mathlib/Algebra/Group/Pi/Basic.lean, Mathlib/Data/Quot.lean, Mathlib/Control/Traversable/Lemmas.lean, Mathlib/Logic/Function/Iterate.lean`) with zero model/outcome cherry-picking.

| Policy | `close@1` | `close@4` | `close@8` (count) | `valid@1` | Non-`auto` `close@8` | Non-`auto_pure` `close@8` |
|---|---:|---:|---:|---:|---:|---:|
| `auto` | 0.0000 | 0.6333 | 0.6333 (38/60) | 0.0000 | 0.0000 (0/22) | 0.3889 (14/36) |
| `auto_no_exactq` | 0.0000 | 0.3667 | 0.4000 (24/60) | 0.0000 | 0.0000 (0/22) | 0.0000 (0/36) |
| `human` | 0.9667 | 0.9667 | 0.9667 (58/60) | 1.0000 | 0.9091 (20/22) | 0.9444 (34/36) |
| `Flat-Struct` | 0.2333 | 0.2833 | 0.4167 (25/60) | 0.4500 | 0.0909 (2/22) | 0.1111 (4/36) |
| `LCGRT-v3-Haar_K6` | 0.2833 | 0.3833 | 0.4333 (26/60) | 0.5667 | 0.0455 (1/22) | 0.0833 (3/36) |
| `LCGRT-v3B-Loop_K2` | 0.2333 | 0.3500 | 0.4333 (26/60) | 0.5000 | 0.0455 (1/22) | 0.0833 (3/36) |
| `LCGRT-v3B-Loop_K6` | 0.2500 | 0.3500 | 0.4333 (26/60) | 0.5167 | 0.0455 (1/22) | 0.0833 (3/36) |
| `LCGRT-v3B-Loop_K12` | 0.2500 | 0.3500 | 0.4333 (26/60) | 0.5167 | 0.0455 (1/22) | 0.0833 (3/36) |
| `LCGRT-v3B-BPD` | 0.2500 | 0.3333 | 0.4333 (26/60) | 0.5167 | 0.0455 (1/22) | 0.0833 (3/36) |
| `LCGRT-v3B-CGRT` | 0.2167 | 0.3500 | 0.4333 (26/60) | 0.4333 | 0.0455 (1/22) | 0.0833 (3/36) |
| `Flat-Struct+auto` | 0.2333 | 0.6167 | 0.6500 (39/60) | 0.4500 | 0.0455 (1/22) | 0.4167 (15/36) |
| `LCGRT-v3-Haar_K6+auto` | 0.2833 | 0.6500 | 0.6500 (39/60) | 0.5667 | 0.0455 (1/22) | 0.4167 (15/36) |
| `LCGRT-v3B-Loop_K6+auto` | 0.2500 | 0.6333 | 0.6500 (39/60) | 0.5167 | 0.0455 (1/22) | 0.4167 (15/36) |
| `LCGRT-v3B-Loop_K12+auto` | 0.2500 | 0.6333 | 0.6500 (39/60) | 0.5167 | 0.0455 (1/22) | 0.4167 (15/36) |
| `LCGRT-v3B-CGRT+auto` | 0.2167 | 0.6000 | 0.6500 (39/60) | 0.4333 | 0.0455 (1/22) | 0.4167 (15/36) |
| `LCGRT-v3B-BPD+auto` | 0.2500 | 0.6333 | 0.6500 (39/60) | 0.5167 | 0.0455 (1/22) | 0.4167 (15/36) |

### H2 Paired Tests (`<model>+auto` vs `auto` at `close@8`, Same 8 Lean Calls)

| Combined Policy | `Δ close@8` vs `auto` | Paired Bootstrap 95% CI | Wins / Losses vs `auto` | Exact McNemar `p` |
|---|---:|---|---:|---:|
| `Flat-Struct+auto` | +0.0167 | [+0.0000, +0.0500] | +1 / -0 | 1.0000 |
| `LCGRT-v3-Haar_K6+auto` | +0.0167 | [+0.0000, +0.0500] | +1 / -0 | 1.0000 |
| `LCGRT-v3B-Loop_K6+auto` | +0.0167 | [+0.0000, +0.0500] | +1 / -0 | 1.0000 |
| `LCGRT-v3B-Loop_K12+auto` | +0.0167 | [+0.0000, +0.0500] | +1 / -0 | 1.0000 |
| `LCGRT-v3B-CGRT+auto` | +0.0167 | [+0.0000, +0.0500] | +1 / -0 | 1.0000 |
| `LCGRT-v3B-BPD+auto` | +0.0167 | [+0.0000, +0.0500] | +1 / -0 | 1.0000 |

### Kernel-Verified Closes Outside `auto@8` (Verbatim)

- **`Flat-Struct` (2 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
  - `Mathlib/Control/Traversable/Lemmas.lean:111` (`Traversable.traverse_map'`): closed with `simp [traverse_comp, traverse_map]` (human: `rw [comp_apply, traverse_map]`)
- **`LCGRT-v3-Haar_K6` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
- **`LCGRT-v3B-Loop_K2` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
- **`LCGRT-v3B-Loop_K6` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
- **`LCGRT-v3B-Loop_K12` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
- **`LCGRT-v3B-BPD` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `simp [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
- **`LCGRT-v3B-CGRT` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
- **`Flat-Struct+auto` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
- **`LCGRT-v3-Haar_K6+auto` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
- **`LCGRT-v3B-Loop_K6+auto` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
- **`LCGRT-v3B-Loop_K12+auto` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
- **`LCGRT-v3B-CGRT+auto` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
- **`LCGRT-v3B-BPD+auto` (1 closes outside `auto@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `simp [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)

### Standalone Kernel-Verified Closes Outside `auto_no_exactq@8`

- **`Flat-Struct` (4 closes outside `auto_no_exactq@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
  - `Mathlib/Data/Quot.lean:402` (`Quotient.eval`): closed with `apply h` (human: `exact h i`)
  - `Mathlib/Data/Quot.lean:426` (`Quotient.induction_on_pi`): closed with `apply h` (human: `apply h`)
  - `Mathlib/Control/Traversable/Lemmas.lean:111` (`Traversable.traverse_map'`): closed with `simp [traverse_comp, traverse_map]` (human: `rw [comp_apply, traverse_map]`)
- **`LCGRT-v3-Haar_K6` (3 closes outside `auto_no_exactq@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
  - `Mathlib/Data/Quot.lean:402` (`Quotient.eval`): closed with `apply h` (human: `exact h i`)
  - `Mathlib/Data/Quot.lean:426` (`Quotient.induction_on_pi`): closed with `apply h` (human: `apply h`)
- **`LCGRT-v3B-Loop_K2` (3 closes outside `auto_no_exactq@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
  - `Mathlib/Data/Quot.lean:402` (`Quotient.eval`): closed with `apply h` (human: `exact h i`)
  - `Mathlib/Data/Quot.lean:426` (`Quotient.induction_on_pi`): closed with `apply h` (human: `apply h`)
- **`LCGRT-v3B-Loop_K6` (3 closes outside `auto_no_exactq@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
  - `Mathlib/Data/Quot.lean:402` (`Quotient.eval`): closed with `apply h` (human: `exact h i`)
  - `Mathlib/Data/Quot.lean:426` (`Quotient.induction_on_pi`): closed with `apply h` (human: `apply h`)
- **`LCGRT-v3B-Loop_K12` (3 closes outside `auto_no_exactq@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
  - `Mathlib/Data/Quot.lean:402` (`Quotient.eval`): closed with `apply h` (human: `exact h i`)
  - `Mathlib/Data/Quot.lean:426` (`Quotient.induction_on_pi`): closed with `apply h` (human: `apply h`)
- **`LCGRT-v3B-BPD` (3 closes outside `auto_no_exactq@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `simp [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
  - `Mathlib/Data/Quot.lean:402` (`Quotient.eval`): closed with `apply h` (human: `exact h i`)
  - `Mathlib/Data/Quot.lean:426` (`Quotient.induction_on_pi`): closed with `apply h` (human: `apply h`)
- **`LCGRT-v3B-CGRT` (3 closes outside `auto_no_exactq@8`):**
  - `Mathlib/Algebra/Group/Pi/Basic.lean:76` (`Pi.divInvMonoid`): closed with `rw [div_eq_mul_inv]` (human: `exact div_eq_mul_inv _ _`)
  - `Mathlib/Data/Quot.lean:402` (`Quotient.eval`): closed with `apply h` (human: `exact h i`)
  - `Mathlib/Data/Quot.lean:426` (`Quotient.induction_on_pi`): closed with `apply h` (human: `apply h`)

## 7. Honest Pass/Fail Verdict & Key Takeaways

| Criterion | Verdict | Exact Evidence |
|---|---|---|
| Strict Seal & Zero Causal Leakage | **PASS** | `train.jsonl.gz` + `val.jsonl.gz` ONLY (`0` overlap across 3 file-disjoint splits); `test_arm3b.py` (`6/6` pass) verifies zero future-line or self-declaration leakage. |
| Val Premise Visibility Jump | **PASS** | `52.40%` (Arm 3) / `53.33%` (local+global-only) -> **`59.75%`** (`+6.42 pp` from causal in-file retrieval, `+7.35 pp` vs Arm 3); `13.75%` (`165/1200`) of `val` rows hit a visible preceding in-file lemma. |
| Live Lean 4.19.0 Cohort & Validity | **PASS** | **`60` certifiable `val` terminal states** (`63` reached across all 5 intact `val` files), **`human` validity = `96.67%`** (`>= 95%`), sequential `workers=1` (`128.6 s`). |
| Standalone Non-`auto@8` Closes | **PASS** | **First kernel-verified standalone closes outside `auto@8`** (`0/5` in Arm 3 -> **`2/22` `Flat-Struct`**, **`1/22` every `LCGRT-v3B` variant**): `Pi.divInvMonoid` via `rw [div_eq_mul_inv]` / `simp [div_eq_mul_inv]` and `Traversable.traverse_map'` via `simp [traverse_comp, traverse_map]` (two causally legal in-file preceding lemmas!). Standalone `close@8` surged from `27.78%` (Arm 3) -> **`43.33%` (`26/60`)** (`LCGRT-v3B-Loop_K6` > `Flat-Struct` `41.67%` `25/60`, `close@4 = 35.00%` vs `28.33%`, `valid@1 = 51.67%` vs `45.00%`). |
| H2 (`model+auto > auto` at `close@8`) | **DIRECTIONAL PASS (underpowered)** | Every `<model>+auto` reached **`65.00%` (`39/60`) > `auto` `63.33%` (`38/60`)** within the exact same 8 Lean calls (`+1.67 pp`, `+1` win / `0` losses, bootstrap 95% CI `[+0.0000, +0.0500]`, McNemar `p = 1.0000`). Needs larger intact `.olean` coverage (`>150` states) for statistical power. |
| Identity vs Haar & Loop Scaling | **PARTIAL PASS** | Identity-centered `LCGRT-v3B-Loop` (`ws_cap=0.92`, `SVs>1 = 0`) beat uncapped `LCGRT-v3-Haar` (`sigma1(W_s)=1.163`, `SVs>1 = 2`) on Fam Acc (`0.2808` vs `0.2737`), Non-`simp` R@1/MRR (`0.5035/0.6645` vs `0.5000/0.6612`), Hard R@1/MRR (`0.5395/0.7027`), and dark-fiber prem rotation (`3.3x` larger), while both looped models beat `Flat-Struct` on In-File Premise R@1/MRR (`+0.61–1.82 pp` R@1 / `+1.92–2.71 pp` MRR). However, shallow 1-step Mathlib graphs still converge fast (`cos(s_4, s_16) = 0.9991`), so `K=6` and `K=12` tie in live Lean (`26/60`). |
| LSA Exact Dark-Fiber Rotation | **PASS (small amplitude)** | Exact final-loop invariance (`head_inv_err = 1.01e-6`, `rad_err = 1.96e-7`, `|Δlogit| = 0.000000`); mid-loop (`r=6`) rotation beats dose-matched dark sham by **`2.14x` (fam) / `1.85x` (prem)** on `LCGRT-v3B-Loop` (vs `2.11x / 1.46x` on Haar), though absolute amplitude (`~7e-4`) is damped by fast fixed-point contraction on shallow graphs. |
| BPD Visit-Decoupled Steering | **MIXED** | `late_only`/`shared_all` boosted Hard Multi-Hop R@1 by **`+2.11 pp`** (`0.5435 -> 0.5646`) & MRR by `+1.20–1.24 pp` with `4.36%` prem-R@1 collateral and high auto drift (`0.89`), whereas `early_only` kept prem-R@1 collateral at **`0.54%`** (`8x` lower) and auto drift `6x` lower (`0.15`) with neutral hard recovery. |
| Real CGRT v3 Reranking | **MIXED (PASS vs sham, FAIL R@1 vs K=16)** | Genuine `5-fold CV AUC = 0.8458` on `train_hard_adapt`, crushes `cgrt_shuf` (`+40.2 pp` R@1), improves `val` Non-`simp` **R@4 to `0.8534`** (`+0.84 pp` vs FLOP-matched `K=16`), and ties `26/60` (`39/60 +auto`) in Lean, but trails `K=16` on `val` top-1 R@1 (`0.4944` vs `0.5112`) and In-File R@1 (`0.1152` vs `0.1879`) because low context disagreement (`1.50%`) causes the global logistic combiner to over-weight local-hyp priors. |
| BPD Exact Null-Space Steering | **STRONG PASS** | Exact float64 `keep_leak = 8.68e-17` (fam) / `7.12e-17` (prem), **`0.0000` `val` auto collateral**, **`1.36%` prem-R@1 collateral** (vs **`61.04%` unprotected SVD collapse, `44.9x` better!**), **positive In-File R@1/MRR recovery (`+0.60 pp` R@1 / `+0.30 pp` MRR, beating sham `-1.21 pp`)**, and `100%` retention of live Lean closes (`26/60` standalone, `39/60 +auto`). |
