# Lean-CGRT v3 Campaign Summary: LSA-Principled Looped Reasoning + BPD/LSA Steering

**Date:** `2026-12-17`
**Branch:** `research/lean-cgrt-v3-20261217` (from `origin/main` `f1b62fba`)
**Evidence Tier:** `development_only` — all sealed cohorts (`LSA-02K` `SUITE_SEED=20261204` `ordinary_test`/`ood_family`, `lcgrt-v1`/`lcgrt-mirror` test splits, and `mathlib-c3` `test_file`/`test_long`/`test_family`) remained strictly sealed and untouched.
**Compute:** 100% CPU FP32 (`0 MiB` GPU VRAM), **19/19 unit tests passing**, **264/264 unique Lean 4.19.0 standalone/live proofs kernel-certified axiom-free** (`Arm 1`: 134/134 standalone + 24/24 `lgym.exe`; `Arm 2`: 112/112 standalone + 324/324 verified theorems; `Arm 3`: 18/18 live Mathlib `lgym_cert.exe` slice).

---

## 1. Cross-Arm Scorecard

| Dimension | Arm 1: `LSA-02K` Equality Transport ([REPORT](arm1_eq_transport/REPORT.md)) | Arm 2: Deep Proof Graphs, Cross-Step Carry & CGRT v3 ([REPORT](arm2_cross_step_cgrt/REPORT.md)) | Arm 3: Structured Mathlib Premise-Graph ([REPORT](arm3_mathlib_structured/REPORT.md)) |
|---|---|---|---|
| **Core Bottleneck Fixed** | Non-Horn reversible rewrite planning (`dist 9–12` OOD) | Exceeds `Flat-4L` hop horizon (`depth 10–14`), $S_5$-automorphic POMDP carry, non-trivial CGRT | Structured goal/hyp/instance/premise graph eliminates blind byte-level `simp` collapse (`1.35%` `simp_auto`) |
| **Norm & Contraction vs Legacy (`x = blk(x+x0)`)** | **PASS:** `LCGRT-v3` `8.29 → 8.32` (`cos_16 = 0.99938`) vs `Legacy` **`16.23 → 138.21`** (`8.5×`, OOD acc `0.609 → 0.545`) | **PASS:** Strict `||W_s||_2 ≤ 0.92` (`0` SVs > 1), identity-centered adapter init unlocks `K=4 → 24` extrapolation | **PASS:** `LCGRT-v3` `8.45 → 8.48` (gain `0.557 < 1`) vs `Legacy` **`15.05 → 236.53`** (`15.7×`, gain `16.30`) |
| **Looped vs Param-Matched Flat** | **Mixed:** Beats `Flat` on `val_id` (`0.7265` vs `0.7044`), ties on `val_ood` (`8.5/32` vs `9.0/32` @64; `2.8×` BiBFS `3/32`, below Hamming `14/32`) | **STRONG PASS:** `Flat-4L` blind (`28.7/33.8%`) vs `Naive-WarmStart` **`86.2/92.5%`**, `Reset-Loop` **`56.2/71.2%`**, `LCGRT-v3-Carry` **`56.2/63.7%`** (`s17`: **`100/100%`**) | **PASS on multi-hop:** `LCGRT-v3` beats `Flat` on Hard Multi-Hop Premise R@1 (`0.5620` vs `0.5465`) & MRR (`0.7224` vs `0.7137`); live Lean `K=6` (`5/18`) > `K=2` (`4/18`) |
| **Cross-Step Carry (Huginn Probe 5)** | — | **STRONG PASS:** `LCGRT-v3-Carry` holds **`100.0%`** True-Hub Recall & Multi-Dead-Hub Avoidance across `K=4..24` (`Zeroed` collapses **`-82.5pp / -42.5pp`**); `Naive-WarmStart` (`||W_s||_2=0.917`) decays **`-22.5pp`** (`100% → 77.5%`) at `K=24` | — |
| **Real CGRT v3 vs FLOP-Matched & Sham** | — | **STRONG PASS:** `cgrt_v3` **`60.0/76.2%`** on `val_deep_ood` beats `best_K8` (`22.5/43.8%`), `best_K16` (`52.5/60.0%`), **FLOP-matched `best_K24` (`55.0/66.2%`, `+5.0/+10.0pp`)**, & `cgrt_shuf` (`5.0/25.0%`); `val_id` **`76.6/100.0%`** vs `best_K24` `51.6/85.9%` | — |
| **LSA Dark-Fiber & Radial Steering** | **Diagnostic Null:** `rad_err ≤ 3.5e-7`, `ΔOOD = 0.0` — fast contraction (`cos_4 = 0.999`) erases mid-loop patches over `r=5..8` | **PASS:** Exact `ker(P_head)` patch (`rad_err ≤ 3.2e-7`) has `2e-6` direct delta at `r=15`, rotates into `im(P_head)` with **`0.4286` logit delta (`6.2×` dark sham `0.0688`)** from `r=7` | **Modest / Clean:** `rad_err ≤ 2.3e-7`, `0.00%` auto collateral; `im(P_head)` `0.3098` vs `tangent_sham` `0.3059` (already `98.3%` non-`simp`) |
| **BPD Visit-Decoupled & Null-Space Steering** | **PASS:** Exact `keep_leak = 6.95e-17`; `full95` **`+1.64pp` OOD acc (`0.87%` collat)** vs dose-matched `unprotected_svd` (**`11.74%` collat, `0/32` search crash**) & shuffled sham (`-0.15pp`) | **STRONG PASS:** Visit-decoupled `late_only` **`+34.4pp` `val_id`**, `early_only` **`+17.5/+28.7pp` `val_deep_ood`** (fixing `s29` `cos_12_16 = -0.507` conflict); BPD null-space (`keep_leak = 3.6e-17`, **`36×`** lower empirical leak) **`+25.0 / +9.4 / +8.8pp`** vs `unprotected_svd` (`0 / +3.1 / +3.8pp`) & sham (`0 / 0 / +2.5pp`) | **PASS on protection:** Exact `keep_leak = 3.77e-17`, **`2.47%` prem-R@1 collat** (`0.0%` auto collat) vs dose-matched `unprotected_svd` (**`91.87%` catastrophic prem-R@1 collapse**, `R@1: 0.539 → 0.111`) |

---

## 2. Three Unified Mechanistic Discoveries Across All 3 Arms

1. **Contraction Speed Governs Both Extrapolation AND Steerability:**
   - Replacing `lcgrt/tactic_lm.py`'s pre-LN `x = core(x + x0)` with `SandwichBlock` + `ContractiveAdapter` cured the `8.5×–15.7×` norm explosion across every single arm (`Arm 1`, `Arm 2`, `Arm 3`).
   - **Critical architectural discovery from Arm 1 vs Arm 2:** Haar-random orthogonal initialization of `W_s` (Arm 1, `cos_4 = 0.999`) contracts to a static fixed point by loop 4 — killing both `K=8 → 16` OOD scaling *and* mid-loop sphere-preserving steering (`ΔOOD = 0.0`). Switching to **identity-centered contraction (`W_s = 0.75 I`, `W_e = 0.50 I`, capped `||W_s||_2 ≤ 0.92`)** in Arm 2 avoided coordinate-basis spinning across passes and unlocked **dramatic OOD extrapolation (`20–32% → 56–100%` from `K=4 → 24`) AND `6.2×` over-sham dark-fiber rotation (`r=7 → r=15`)**!
2. **Refined Huginn Probe 5 + True Cross-Step Memory:**
   - Arm 2 proved on an exact $S_5$-automorphic POMDP (`0` transient shortcuts) that contractive warm-start (`||W_s||_2 = 0.917`) **does** lose multi-item dead-branch memory as inner loops grow (`100% → 77.5%`, `-22.5pp` at `K=24`), while a **protected near-unitary slow carry register (`m_step`, learned keep gate `1 - g = 0.925`)** holds **`100.0%` flat across `K=4..24`** and collapses `-82.5pp / -42.5pp` when zeroed.
3. **BPD Null-Space & Visit-Decoupled Steering Works Across All Three Domains:**
   - Across equality transport, deep proof graphs, and real Mathlib premise graphs, exact float64 BPD null-space updates (`keep_leak ~ 10^-17`) completely prevented the catastrophic collateral destruction inflicted by dose-matched unprotected SVD (`11.7%` + `0/32` search crash in Arm 1; `36×` higher leak in Arm 2; `91.9%` premise-R@1 collapse in Arm 3).
   - When LMT-03 depth-gradient conflict appears (Arm 2 seed 29: `cos_12_16 = -0.5068`), **tiny 1,280-param BPD visit-decoupled adapters (`early_only` / `late_only`)** broke the weight-tying trade-off (`+17.5/+28.7pp` OOD and `+34.4pp` ID) — and combining `(base, deep/radial, dark-fiber + BPD late_only)` made **CGRT v3 genuinely beat FLOP-matched single-context search (`+5.0/+10.0pp`) and shuffled controls (`+55.0/+51.2pp`)** for the first time in `lean-cgrt` history.

---

## 3. Honest Limits & Next Step

- **Arm 1 (`LSA-02K`):** Identity-centered `W_s = 0.75 I` + multi-hop value training (instead of Haar-random `W_s` + linear distance head) is the immediate next fix to make `LCGRT-v3` beat Hamming best-first (`14/32`) on OOD distances `9–12`.
- **Arm 2 (Deep Horn + POMDP):** Classical forward-chaining still solves fully observable Horn at 100% (per `LSA-02J`), so the next step is porting Arm 2's **identity-centered `ContractiveAdapter` + protected `m_step` carry + CGRT v3 + BPD visit-decoupled steering** directly onto **Arm 1's `LSA-02K` equality transport** and **Arm 3's Mathlib multi-step search**.
- **Arm 3 (Mathlib):** Structured premise graphs eliminated `simp` collapse and closed explicit premise-bound tactics in live Lean 4.19.0 (`5/18` at `K=6` vs `4/18` at `K=2`), but `0/5` standalone closes were outside `auto@8` (`exact?`) — expanding the retriever beyond 4,500 train lemmas to include in-file/imported local declarations + multi-step tactic generation is required to pass H2 on Mathlib.

---

## 4. Reproduce

```powershell
# All 19 unit tests across Arms 1, 2, and 3 (~14s on CPU, 0 MiB GPU VRAM)
$env:LCGRT_LEAN_HOME = "D:\lean_cgrt\toolchains\lean-4.19.0-windows"
$env:PATH = "$env:LCGRT_LEAN_HOME\bin;$env:PATH"
$env:CUDA_VISIBLE_DEVICES = ""
python -m unittest lcgrt_v3.arm1_eq_transport.test_arm1 lcgrt_v3.arm2_cross_step_cgrt.test_arm2 lcgrt_v3.arm3_mathlib_structured.test_arm3 -v
```
