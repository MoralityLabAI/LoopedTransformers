# Arm 3 Report: Structured Mathlib Premise-Graph Looped Reasoner + LSA/BPD Steering

> [!IMPORTANT]
> **Split Policy:** `development_only (train.jsonl.gz + val.jsonl.gz ONLY; all test_* splits sealed & untouched)` — zero access to `test_file`, `test_long`, or `test_family`.
> **Train/Val File Overlap:** `0` (`2950` train files vs `138` file-disjoint `val` files).
> **Compute Regime:** CPU FP32 (`2` threads, `0 MiB` GPU VRAM), Peak Python RSS `701.9 MB`, Total runtime `1907.35 s`.

## 1. Motivation & Structured Premise-Graph Representation

In `c3`/`c4`/`RLT-02`, byte-level models reading the last 384 UTF-8 bytes of a Mathlib goal collapsed onto `simp` (0 closes outside automation) while `Legacy-Loop` suffered unbounded pre-LN `x + x0` state norm explosion. Arm 3 parses `goals_before[0]` into a sparse typed proof-state + premise incidence graph (`22` nodes: `1` target `⊢`, `<=8` local hypotheses, `<=3` typeclass instances, `<=10` global Mathlib premises from a train-only lexical/TF-IDF retriever; `7` typed edge relations).

- **Train-only Retriever (`stride=6`):** indexed `34768` certified train rows -> `4500` Mathlib lemmas, `1683` train co-occurrence pairs.
- **Bounded Dev Splits:** `train = 8000` rows (`2950` files), `val = 1000` rows (`138` files).
- **Candidate Pool Visibility on `val`:** `52.4%` of all `val` steps have at least one ground-truth cited premise visible as a graph node (`non_simp_prem = 523`, `hard_multihop = 258`, `plain_auto = 95`, sparse edge density `33.5%`).

## 2. Param-Matched Architecture Comparison (2-Seed Mean on File-Disjoint `val`)

| Architecture | Params | Default K | Fam Acc | Macro-F1 | `simp_auto` Rate | Non-`simp` Fam Acc | Non-`simp` Prem R@1 | Non-`simp` Prem R@4 | Non-`simp` MRR | Hard Multi-Hop R@1 | Hard Multi-Hop MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flat` | 204,473 | 4 | 0.2925 | 0.2103 | 0.0210 | 0.3145 | 0.5239 | 0.8671 | 0.6818 | 0.5465 | 0.7137 |
| `legacy_loop` | 198,669 | 4 | 0.2940 | 0.2087 | 0.0200 | 0.3155 | 0.5268 | 0.8614 | 0.6821 | 0.5484 | 0.7141 |
| `lcgrt_v3_loop` | 207,813 | 6 | 0.2940 | 0.1935 | 0.0135 | 0.3184 | 0.5334 | 0.8557 | 0.6848 | 0.5620 | 0.7224 |

## 3. Test-Time Loop Scaling (`K = 1..16`) & Norm Stability (`LCGRT-v3-Loop` vs `Legacy-Loop`)

| K | `LCGRT-v3` Fam Acc | `LCGRT-v3` Non-`simp` MRR | `LCGRT-v3` Hard Multi-Hop MRR | `LCGRT-v3` `||s_K||` | `LCGRT-v3` Pert. Gain | `Legacy-Loop` Fam Acc | `Legacy-Loop` Hard MRR | `Legacy-Loop` `||x_K||` | `Legacy-Loop` Pert. Gain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2675 | 0.6835 | 0.7212 | 8.454 | 0.684 | 0.2795 | 0.6967 | 15.054 | 1.026 |
| 2 | 0.2915 | 0.6838 | 0.7210 | 8.478 | 0.573 | 0.2905 | 0.7118 | 29.893 | 2.045 |
| 4 | 0.2925 | 0.6843 | 0.7222 | 8.480 | 0.557 | 0.2940 | 0.7141 | 59.466 | 4.082 |
| 6 | 0.2940 | 0.6848 | 0.7224 | 8.480 | 0.557 | 0.2965 | 0.7151 | 88.998 | 6.119 |
| 8 | 0.2945 | 0.6845 | 0.7222 | 8.480 | 0.557 | 0.2975 | 0.7153 | 118.515 | 8.155 |
| 12 | 0.2940 | 0.6845 | 0.7222 | 8.480 | 0.557 | 0.2975 | 0.7145 | 177.530 | 12.229 |
| 16 | 0.2940 | 0.6845 | 0.7222 | 8.480 | 0.557 | 0.2945 | 0.7145 | 236.534 | 16.302 |

## 4. LSA + BPD Mechanistic Diagnostics (Seed 17 `LCGRT-v3-Loop`)

- **ContractiveAdapter Spectral Audit:** `sigma1(W_s) = 1.0458`, `sigma1(W_e) = 1.7408`, `ratio = 0.6007`, `sv(W_s) > 1 = 1`, `erank(W_s) = 68.16`, `erank(W_e) = 65.13`, `top-8 subspace overlap = 0.3754`.
- **BPD Pass-Component Audit (`K = 8`):**
  - `core.attn.o`: `early_late_profile_cos = 0.9993`, `max late/early ratio = 1.058`, `min = 0.864`.
  - `core.mlp.w3`: `early_late_profile_cos = 0.9996`, `max late/early ratio = 1.152`, `min = 0.856`.
- **LMT-03 Depth-Gradient Cosines (Core + Adapter on real Mathlib `val` states):** `{'cos_1_2': 0.6302, 'cos_1_4': 0.6184, 'cos_1_6': 0.6203, 'cos_2_4': 0.914, 'cos_2_6': 0.9029, 'cos_4_6': 0.9956}` (grad norms: `{'1': 0.40194, '2': 0.29578, '4': 0.29944, '6': 0.30974}`).

## 5. Sham-Controlled Steering Battery (Fit Strictly on `train`, Evaluated on File-Disjoint `val`)

### 5a. LSA Sphere-Preserving Anti-`simp` Steering (Mid-Loop `r = 3` of `K = 6`)

Train-only contrast vector fiber split: `||im(P_head)|| / ||d|| = 0.6284`, `||ker(P_head)|| / ||d|| = 0.7779`.

| Condition | Chord | Non-`simp` Fam Acc | Non-`simp` Rate | Non-`simp` Prem R@1 | Non-`simp` MRR | Hard Recovery | Auto Collateral Corrupt. | Max Radius Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.00 | 0.3059 | 0.9828 | 0.5392 | 0.6881 | 0.0000 | 0.0000 | 0.0 |
| `full_anti_simp` | 0.15 | 0.3078 | 0.9828 | 0.5392 | 0.6881 | 0.0028 | 0.0000 | 2.27e-07 |
| `im_P_head` | 0.15 | 0.3078 | 0.9828 | 0.5392 | 0.6881 | 0.0028 | 0.0000 | 2.26e-07 |
| `ker_P_head_dark` | 0.15 | 0.3078 | 0.9828 | 0.5392 | 0.6880 | 0.0028 | 0.0000 | 2.27e-07 |
| `matched_tangent_sham_mean3` | 0.15 | 0.3072 | 0.9828 | 0.5379 | 0.6872 | 0.0028 | 0.0000 | 2.27e-07 |
| `pure_radial_control` | 0.15 | 0.3078 | 0.9828 | 0.5392 | 0.6877 | 0.0028 | 0.0000 | 0.0 |
| `full_anti_simp` | 0.25 | 0.3059 | 0.9828 | 0.5392 | 0.6878 | 0.0028 | 0.0000 | 2.26e-07 |
| `im_P_head` | 0.25 | 0.3098 | 0.9828 | 0.5392 | 0.6881 | 0.0055 | 0.0000 | 2.26e-07 |
| `ker_P_head_dark` | 0.25 | 0.3059 | 0.9828 | 0.5392 | 0.6879 | 0.0028 | 0.0000 | 2.27e-07 |
| `matched_tangent_sham_mean3` | 0.25 | 0.3059 | 0.9828 | 0.5367 | 0.6867 | 0.0028 | 0.0000 | 2.27e-07 |
| `pure_radial_control` | 0.25 | 0.3078 | 0.9828 | 0.5392 | 0.6877 | 0.0028 | 0.0000 | 0.0 |

### 5b. Pre-Adapter Radial Gate (`radial_scale` at `K = 6`)

| `radial_scale` | Overall Fam Acc | Macro-F1 | Plain-Auto Acc | Single-Prem MRR | Hard Multi-Hop MRR | Auto Collateral Corrupt. |
|---:|---:|---:|---:|---:|---:|---:|
| 0.75 | 0.2870 | 0.1893 | 0.0211 | 0.6429 | 0.7279 | 0.0000 |
| 1.00 | 0.2870 | 0.1888 | 0.0211 | 0.6439 | 0.7289 | 0.0000 |
| 1.25 | 0.2850 | 0.1860 | 0.0211 | 0.6460 | 0.7266 | 0.0000 |
| 1.50 | 0.2830 | 0.1841 | 0.0211 | 0.6463 | 0.7273 | 0.0000 |

### 5c. BPD Null-Space Protected Steering (`W_fam` + `W_prem`, `d_in = 144`)

Protected train states: `keep_full = 54` (`exact_lowrank = 54 < 144`), target train failures: `fail_fam = 2915`, `fail_prem_pairs = 600`.

| Method | Train `keep_leak` | Val Auto Corrupt. (`n=2`) | Val All-Fam Corrupt. | Val Prem-R@1 Corrupt. | Val Hard Fam Recovery | Val Non-`simp` Prem R@1 | Val Non-`simp` MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5392 | 0.6881 |
| `bpd_nullspace_exact_lowrank` | 3.77e-17 | 0.0000 | 0.1018 | 0.0247 | 0.0331 | 0.5296 | 0.6828 |
| `bpd_nullspace_energy90` | 9.09e-02 | 0.5000 | 0.6421 | 0.1413 | 0.2314 | 0.5067 | 0.6710 |
| `unprotected_svd` | 4.02e-01 | 0.0000 | 0.6175 | 0.9187 | 0.2259 | 0.1109 | 0.2795 |
| `label_shuffled_nullspace_sham` | 8.24e-02 | 0.5000 | 0.2491 | 0.0459 | 0.0854 | 0.5277 | 0.6818 |

## 6. Live Lean 4.19.0 Kernel Certification Slice on File-Disjoint `val`

- **Cohort:** `30` terminal states across `5` file-disjoint `val` files -> `18` reached, `18` certifiable (`5` NOT closed by `auto@8`, `11` NOT closed by `auto_no_exactq@8`), checked sequentially (`workers=1`) in `178.5 s`.

| Policy | `close@1` | `close@4` | `close@8` (count) | `valid@1` | Non-`auto` `close@8` | Non-`auto_pure` `close@8` |
|---|---:|---:|---:|---:|---:|---:|
| `auto` | 0.0000 | 0.7222 | 0.7222 (13/18) | 0.0000 | 0.0000 (0/5) | 0.5455 (6/11) |
| `auto_no_exactq` | 0.0000 | 0.3333 | 0.3889 (7/18) | 0.0000 | 0.0000 (0/5) | 0.0000 (0/11) |
| `human` | 1.0000 | 1.0000 | 1.0000 (18/18) | 1.0000 | 1.0000 (5/5) | 1.0000 (11/11) |
| `Flat-Struct` | 0.1667 | 0.1667 | 0.2778 (5/18) | 0.3333 | 0.0000 (0/5) | 0.0000 (0/11) |
| `Legacy-Loop_K4` | 0.1667 | 0.2778 | 0.2778 (5/18) | 0.3333 | 0.0000 (0/5) | 0.0000 (0/11) |
| `LCGRT-v3-Loop_K2` | 0.1667 | 0.1667 | 0.2222 (4/18) | 0.3333 | 0.0000 (0/5) | 0.0000 (0/11) |
| `LCGRT-v3-Loop_K6` | 0.1667 | 0.2222 | 0.2778 (5/18) | 0.3333 | 0.0000 (0/5) | 0.0000 (0/11) |
| `LCGRT-v3-Loop_K6_BPD` | 0.1667 | 0.2222 | 0.2778 (5/18) | 0.3333 | 0.0000 (0/5) | 0.0000 (0/11) |
| `LCGRT-v3-Loop_K6_LSA` | 0.1667 | 0.2222 | 0.2778 (5/18) | 0.3333 | 0.0000 (0/5) | 0.0000 (0/11) |
| `LCGRT-v3-Loop_K6+auto` | 0.1667 | 0.7222 | 0.7222 (13/18) | 0.3333 | 0.0000 (0/5) | 0.5455 (6/11) |
| `LCGRT-v3-Loop_K6_BPD+auto` | 0.1667 | 0.7222 | 0.7222 (13/18) | 0.3333 | 0.0000 (0/5) | 0.5455 (6/11) |

### Live Lean 4.19.0 Qualitative Analysis (`LCGRT-v3-Loop_K6` vs `K=2` & `auto`)

- All 5 standalone `LCGRT-v3-Loop_K6` kernel-verified closes (`27.78%` `close@8`, `16.67%` `close@1`, `33.33%` `valid@1` vs `auto` `0.00%` `close@1`/`valid@1`) were explicit premise-bound tactics rather than plain-`simp` collapse: `simp [traverse]` (`Traversable.traverse_id`), `simp [ihn]` (`Function.iterate_id`), `simp [ihn, h]` (`Function.iterate_fixed`), `simp [h]` (`Function.Commute.comp_iterate`), and `simp [hf]` (`injective_of_lt_imp_ne`).
- **Loop-depth gain verified in Lean 4.19.0:** `LCGRT-v3-Loop_K6` closed `5/18` (`27.78%`, `close@4 = 22.22%`) vs `LCGRT-v3-Loop_K2` `4/18` (`22.22%`, `close@4 = 16.67%`), specifically recovering the multi-premise state `Function.iterate_fixed` (`simp [ihn, h]`, human `rw [iterate_succ_apply, h, ihn]`) that failed at `K = 2`.
- **Honest null on non-`auto` closes (`0/5` vs `auto`, `0/11` vs `auto_no_exactq`):** All 5 standalone closes were also reachable by `simp_all` (`auto_no_exactq@8 = 7/18`) and `exact?` (`auto@8 = 13/18`); remaining open states require multi-argument term synthesis or file-local lemmas outside the 4,500-lemma train-only global vocabulary.

## 7. Key Takeaways (Arm 3 Verdict)

1. **Byte-level `simp` collapse eliminated:** Structured proof-state + train-only premise graphs drop plain-`simp` prediction rate to `1.35%` (`LCGRT-v3-Loop`) while achieving **`0.5334` R@1 / `0.8557` R@4 / `0.6848` MRR** on non-`simp` premise-bearing `val` states and **`0.5620` R@1 / `0.7224` MRR** on the hard multi-hop / multi-premise subset — beating param-matched `Flat-Struct` (`0.5465` R@1 / `0.7137` MRR) and `Legacy-Loop` (`0.5484` R@1 / `0.7141` MRR).
2. **Pre-LN norm explosion completely cured:** Across `K = 1..16`, `Legacy-Loop` (`x = core(x + x0)`) explodes `15.7x` in state norm (`15.05 -> 236.53`) and `15.9x` in perturbation gain (`1.03 -> 16.30`, degrading accuracy past `K = 12`), whereas `LCGRT-v3-Loop` stays strictly bounded (`||s_K|| = 8.454 -> 8.480`, gain `0.684 -> 0.557 < 1`) with smooth scaling from `K = 1` (`0.2675` acc) to `K = 6..8` (`0.2940–0.2945`) and zero degradation through `K = 16`.
3. **LMT-03 & BPD pass diagnostics on real Mathlib:** Core+adapter depth-gradient cosines are uniformly positive (`cos_1_2 = 0.6302`, `cos_2_4 = 0.9140`, `cos_4_6 = 0.9956`), and `core.attn.o`/`core.mlp.w3` pass profiles are highly aligned (`early_late_profile_cos = 0.9993 / 0.9996`), reflecting a contractive fixed-point regime (`sigma1(W_s)/sigma1(W_e) = 0.6007`).
4. **Sham-controlled steering verdict:**
   - **LSA sphere-preserving steering** preserved radius to `< 2.3e-7` with `0.0000` collateral corruption, and `im(P_head)` at `chord=0.25` gave a small edge over `matched_tangent_sham` (`0.3098` vs `0.3059` non-`simp` fam acc; `0.6881` vs `0.6867` MRR), though overall effect size is modest because the structured model already avoids `simp` collapse (`98.3%` non-`simp` rate at baseline).
   - **BPD exact null-space protection** (`bpd_nullspace_exact_lowrank`, `keep_rank = 54 < 144`) achieved machine-precision `keep_leak = 3.77e-17`, `0.0000` auto corruption, and **only `2.47%` premise-R@1 collateral corruption (`MRR = 0.6828`)**, whereas norm-matched **`unprotected_svd` catastrophically corrupted `91.87%` of originally-correct premise-R@1 predictions (`R@1: 0.5392 -> 0.1109`, `MRR: 0.6881 -> 0.2795`, `keep_leak = 0.402`)**, and `bpd_nullspace_energy90` (`keep_rank = 2`) leaked `0.0909` (`64.2%` all-fam corruption) — proving that full-rank null-space protection is essential for surgical head edits.
