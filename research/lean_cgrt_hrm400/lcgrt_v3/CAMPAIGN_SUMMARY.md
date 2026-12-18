# Lean-CGRT v3 Campaign Summary: LSA-Principled Looped Reasoning + BPD/LSA Steering

**Date:** `2026-12-17` – `2026-12-18`
**Branch:** `research/lean-cgrt-v3-20261217` (from `origin/main` `f1b62fba`)
**Evidence Tier:** `development_only` — all sealed cohorts (`LSA-02K` `SUITE_SEED=20261204` `ordinary_test`/`ood_family`, `lcgrt-v1`/`lcgrt-mirror` test splits, and `mathlib-c3` `test_file`/`test_long`/`test_family`) remained strictly sealed and untouched.
**Compute & Verification:** 100% CPU FP32 (`0 MiB` GPU VRAM), **30/30 unit tests passing** across all 5 arms (`arm1`, `arm2`, `arm3`, `arm1b`, `arm3b`), **691/691 unique Lean 4.19.0 standalone/live proofs kernel-certified axiom-free** (`Arm 1`: 134/134 + 24/24 `lgym`; `Arm 2`: 112/112 + 324/324 verified; `Arm 3`: 18/18 live `lgym_cert`; `Arm 1B`: 367/367 + 24/24 `lgym`; `Arm 3B`: 60/60 live `lgym_cert` `val` slice, `human = 58/60 = 96.67%`).

---

## 1. Round 1 vs Round 2 Executive Scorecard (All 5 Arms, 2-Seed Means)

| Arm | Task & Core Upgrade | Primary Lean-Certified Outcome | Looped vs Flat / Classical | LSA Dark-Fiber & Radial Steering | BPD Visit-Decoupled & Null-Space Steering |
|---|---|---|---|---|---|
| **Arm 1** ([REPORT](arm1_eq_transport/REPORT.md)) | `LSA-02K` equality transport (`dist 9–12` OOD), Haar-orthogonal `W_s`, raw `dist_pred` | `134/134` axiom-free; `LCGRT-v3` **`8.5/32`** @64 (`2.8×` BiBFS `3/32`, below Hamming `14/32`) | Cures `Legacy` `8.5×` norm explosion; beats `Flat` ID (`0.727` vs `0.704`), ties OOD (`8.5` vs `9.0`) | Diagnostic null (`ΔOOD = 0`): Haar `W_s` froze by `r=4` (`cos_4 = 0.999`) | Exact `leak = 6.95e-17`; `full95` `+1.64pp` OOD acc (`0.87%` collat) vs dose-matched `unprotected_svd` (`11.74%` collat, `0/32` search crash) |
| **Arm 2** ([REPORT](arm2_cross_step_cgrt/REPORT.md)) | Deep mirrors (`d10–14` > `Flat-4L`) + $S_5$-POMDP carry + **identity-centered `W_s` (`0.75 I`, cap `0.92`) + Real CGRT v3** | `112/112` axiom-free; `LCGRT-v3-Carry` **`100%`** carry recall/avoid across `K=4..24`; **`cgrt_v3` `60.0/76.2%`** OOD (`76.6/100%` ID) | `Flat-4L` blind (`28.7/33.8%`) vs `Naive-WarmStart` **`86.2/92.5%`**, `LCGRT-v3-Carry` `56.2/63.7%` (`s17`: **`100/100%`**); `cgrt_v3` beats **FLOP-matched `best_K24`** (`+5/+10pp`) & `cgrt_shuf` (`+55/+51pp`) | **Strong win:** Exact `ker(P_head)` patch (`rad_err ≤ 3.2e-7`) has `2e-6` direct delta at `r=15`, rotates **`0.4286` logit delta (`6.2×` dark sham)** from `r=7` | **Strong win:** `late_only` **`+34.4pp`** ID, `early_only` **`+17.5/+28.7pp`** OOD (`s29` `cos_12_16 = -0.507`); null-space (`leak = 3.6e-17`, **`36×`** lower empirical leak) **`+25/+9.4/+8.8pp`** vs `unprotected_svd` & sham |
| **Arm 3** ([REPORT](arm3_mathlib_structured/REPORT.md)) | Structured Mathlib graph (4.5k global train retriever, Haar `W_s`) | `18/18` live `lgym_cert` (`human 18/18`); `LCGRT-v3` `K=6` `5/18` (`27.8%`) > `K=2` `4/18`, `0/5` outside `auto` | Cures `Legacy` `15.7×` norm explosion; beats `Flat` Hard Multi-Hop R@1 (`0.562` vs `0.547`); kills `simp` collapse (`1.35%`) | Clean (`rad_err ≤ 2.3e-7`, `0%` auto collat); small edge `im(P_head)` `0.310` vs sham `0.306` | Exact `leak = 3.77e-17`; **`2.47%`** prem-R@1 collat vs **`91.87%` catastrophic collapse** for norm-matched `unprotected_svd` |
| **Arm 1B** ([REPORT](arm1b_eq_transport_v2/REPORT.md)) | **Arm 2 stack ported onto `LSA-02K`** (identity-centered `W_s`, `m_step` carry, Hamming-residual detour head, CGRT v3) on exact Arm 1 `val_ood` | **`367/367` axiom-free** + 24/24 `lgym`; `LCGRT-v3B-Loop` **`24.0/32`** (`75.0%`); **`+Radial Dial (r=1.25)` `24.5/32`** (`76.6%`, s17 **`26/32`**) | **Decisively clears Hamming Best-First (`14/32`, `+10.5` proofs / `+32.8pp`), Hamming A* (`0/32`), & BiBFS (`3/32`, `8.2×`)**; beats `Flat` (`23.0/32`); `Carry` beats `Carry_Zeroed` `+3.0` proofs on Pure Policy BF (`11` vs `8/32`) & `+7.8pp` backtrack avoid | **Unlocked vs Arm 1:** Exact `ker(P_head)` (`|Δ|=0.000000` at `r=15`, `head_err=1.08e-6`) rotates **`4.0×` over dark sham** (`1.44×` over Haar) from `r=12`; **Radial Dial `r=1.25` achieves overall best `24.5/32`** (`26/32` s17) | **Strong win:** `late_only` cuts OOD MAE `2.03 → 1.72` (`-0.313`) & lifts OOD acc **`+1.78pp`** (`0.729 → 0.747`); null-space (`leak = 9.90e-17`) **`1.23%`** ID collat (`4.3×` < matched SVD, `31×` < raw), OOD cert **`23.5/32`** vs `21.5/32` matched & `11.0/32` raw |
| **Arm 3B** ([REPORT](arm3b_mathlib_local_v2/REPORT.md)) | **Arm 2 stack + Causal In-File Preceding-Lemma Retrieval (`< row["line"]`) + 10k global + expanded synth** on Mathlib `val` | **`60` certifiable live `lgym_cert` states (`human 58/60 = 96.7%`)**: standalone `close@8` surged `27.8% → 43.3%` (`26/60`); **first closes outside `auto@8`** (`Pi.divInvMonoid`, `Traversable.traverse_map'` via 2 in-file lemmas); **directional H2 pass `39/60 (65.0%)` vs `auto 38/60 (63.3%)`** (`+1` win / `0` losses) | Visibility `+7.35pp` (`52.4% → 59.8%`); `LCGRT-v3B` beats `Flat` on live Lean (`26/60` vs `25/60`, `close@4 35.0%` vs `28.3%`, `valid@1 51.7%` vs `45.0%`) & In-File Premise R@1/MRR (`+0.6–1.8pp` / `+1.9–2.7pp`), beats `Haar` on Fam/F1/Hard with `SVs>1 = 0` | Exact `ker(P_head)` (`head_err=1.01e-6`, `|Δ|=0` at final loop) rotates **`2.14×` (fam) / `1.85×` (prem) over dark sham** (`3.3×` stronger prem rotation than Haar) | **Strong win:** `late_only` boosts Hard Multi-Hop R@1 **`+2.11pp`** (`0.544 → 0.565`); null-space (`leak = 7.12e-17`) **`0.00%`** auto / **`1.36%`** prem-R@1 collat vs **`61.04%` dose-matched `unprotected_svd` collapse (`44.9×` better)**, positive In-File R@1 **`+0.60pp`** vs sham, `100%` Lean close retention (`26/60`, `39/60 +auto`) |

---

## 2. Four Unified Scientific Takeaways

1. **Identity-Centered Contractive Loops (`W_s = 0.75 I`, `W_e = 0.50 I`, `||W_s||_2 ≤ 0.92`) Solve Both Stability and Steerability:**
   - Across all 5 arms, replacing `lcgrt/tactic_lm.py`'s pre-LN `x = core(x + x0)` with `SandwichBlock` + `ContractiveAdapter` cured the `8.5×–15.7×` norm explosion permanently (`SVs > 1 = 0`, bounded norms across `K=1..24`).
   - Replacing Haar-random orthogonal `W_s` with **identity-centered contraction** prevented coordinate-basis spinning across passes — unlocking `K=4 → 24` depth extrapolation (`Arm 2`), **`4.0×` over-sham dark-fiber rotation (`Arm 1B`, `1.44×` > Haar)**, **`3.3×` stronger Mathlib dark-fiber premise rotation (`Arm 3B`)**, and **`6.2×` over-sham dark-fiber rotation (`Arm 2`)**.
   - In `Arm 1B`, Huginn Probe 3's **Pre-Adapter Radial Dial (`radial_scale = 1.25`)** produced the single highest Lean-certified OOD score in the entire equality-transport benchmark (**`24.5/32`**, Seed 17 **`26/32 = 81.25%`**, beating Hamming Best-First `14/32` by `+10.5` proofs and BiBFS `3/32` by `8.2×`).
2. **Protected Cross-Step Carry (`m_step`) Solves Huginn Probe 5's Contraction-Memory Trade-Off:**
   - Contractive warm-start (`||W_s||_2 = 0.917 < 1`) loses multi-item dead-branch memory across inner loops (`100% → 77.5%` at `K=24`, `Arm 2`), while a gated near-unitary carry register (`m_step`, `1 - g ≈ 0.90–0.925`) injected via `W_e` retains **`100.0%` across `K=4..24`** (`-82.5pp / -42.5pp` when zeroed in `Arm 2`) and transfers cleanly to `LSA-02K` (`+7.8pp` backtrack avoidance, `+3.0` proofs on Pure Policy BF in `Arm 1B`).
3. **BPD Exact Null-Space Protection & Visit-Decoupled Adapters Work Across Every Domain Tested:**
   - Across equality transport (`Arm 1`/`1B`), deep proof graphs (`Arm 2`), and real Mathlib (`Arm 3`/`3B`), float64 Tikhonov null-space edits (`keep_leak ~ 10^-17`) prevented catastrophic collateral collapse (`4.3×` to `44.9×` lower collateral than dose-matched `unprotected_svd`) while yielding consistent OOD / hard / in-file recovery gains that beat label-shuffled null-space shams.
   - Tiny `rank=8` BPD visit-decoupled adapters (`1.2k–1.5k` params) cleanly resolved shallow-vs-deep trade-offs (`+17.5/+28.7pp` OOD in `Arm 2`, `-0.313` OOD MAE / `+1.78pp` OOD acc in `Arm 1B`, `+2.11pp` Hard Multi-Hop R@1 in `Arm 3B`).
4. **Honest Remaining Gaps (Where Scaling / Next Stage Is Needed):**
   - **Real CGRT v3** beats FLOP-matched `best_K24` cleanly when contexts have high genuine disagreement (`Arm 2`: `73.6%` disagreement → `+5/+10pp`), but trails single-context `K=16/24` when disagreement is low (`Arm 1B`: `8.8%`; `Arm 3B`: `1.5%`) — proving CGRT needs *high-diversity* contexts (e.g. distinct reasoning regimes or calibrated uncertainty) rather than near-identical trajectories.
   - **Mathlib H2 (`Arm 3B`)** reached its first directional win (`39/60` vs `38/60`, `+1` win / `0` losses, with two genuine non-`auto` standalone rescues including a 2-lemma causal in-file close), but statistical power at `n=60` (`p = 1.0`, only 5 intact uncorrupted `val` `.olean` files on disk) requires repairing the `18` zeroed `.olean` files in the local Mathlib 4.19.0 cache (`lake exe cache get`) and scaling to a multi-hundred-state prospective `val` cohort (plus multi-step search) before opening any sealed `test_*` split.

---

## 3. Reproduce All 30 Unit Tests (~25 s, CPU FP32, `0 MiB` GPU VRAM)

```powershell
$env:LCGRT_LEAN_HOME = "D:\lean_cgrt\toolchains\lean-4.19.0-windows"
$env:PATH = "$env:LCGRT_LEAN_HOME\bin;$env:PATH"
$env:OMP_NUM_THREADS = "2"
$env:OMP_WAIT_POLICY = "PASSIVE"
$env:KMP_BLOCKTIME = "0"
$env:CUDA_VISIBLE_DEVICES = ""
python -m unittest `
  lcgrt_v3.arm1_eq_transport.test_arm1 `
  lcgrt_v3.arm2_cross_step_cgrt.test_arm2 `
  lcgrt_v3.arm3_mathlib_structured.test_arm3 `
  lcgrt_v3.arm1b_eq_transport_v2.test_arm1b `
  lcgrt_v3.arm3b_mathlib_local_v2.test_arm3b -v
```

---

## 4. Authentic BPD Mechanistic Interpretability & Gleaned Kit Extensions

- **Cross-Arm BPD Synthesis:** [`bpd_mechinterp/BPD_MECHINTERP_SUMMARY.md`](bpd_mechinterp/BPD_MECHINTERP_SUMMARY.md) — authentic unmodified `mechinterp.bpd` decomposition (`64` shared components across all 4 tied `SandwichBlock` projections) on saved checkpoints from [Arm 1B](bpd_mechinterp/arm1b/REPORT.md), [Arm 2](bpd_mechinterp/arm2/REPORT.md), and [Arm 3B](bpd_mechinterp/arm3b/REPORT.md), verified with `76/76` + `112/112` Lean 4.19.0 standalone proofs, `60` live `lgym_cert.exe` Mathlib `val` states (`ablate_sustaining_k4` live `valid@1 -18.3 pp`, McNemar `p=0.0074` vs norm-matched sham `p=0.50` and bit-for-bit identical `inert`), and `17/17` BPD unit tests.
- **v4 Architecture Primitives (Gleaned Kit):** [`gleaned_kit.py`](gleaned_kit.py) + [`test_gleaned_kit.py`](test_gleaned_kit.py) (`6/6` tests passing) — bug-fixed `NonNegativePUPolicyLoss`, `PerNodeOrthogonalCarry`, `backward_with_depth_conflict_projection` + `late_angular_coherence_loss`, `UnboundedLyapunovLoss`, `run_adaptive_loop` + `SoftQuarantineFrontier`, and child-conditioned `SafeKernelNegativeMiner`.
- **LeanDojo-v2 + PyPantograph Multi-Step Gym Bridge & Research Corpora:** [`leandojo_gym/README.md`](leandojo_gym/README.md) (`bridge.py`, `wsl_worker.py`, `resolutions_slice.py`, `twingold_slice.py`, `test_leandojo_gym.py`, `9/9` offline + live WSL2 tests passing) — stateful multi-step Lean 4 proof-state gym over WSL2 implementing `gleaned_kit.KernelClient`, `AntiCheatFilter`, `SealGuard`, standalone `#print axioms` certification, `LeanDojo-v2` `DynamicDatabase` import, plus two live-certified multi-step dev corpora:
  - **Bhatt & Kollár "Resolutions" pure-leaf slice (`Lean v4.33.1`):** [`leandojo_gym/resolutions_leaf_slice.json`](leandojo_gym/resolutions_leaf_slice.json) (`12` leaf modules, `265` tasks, `78.1%` causal in-file lemma usage, `67.6%` multi-step) — **`8/8` live Pantograph replay + `#print axioms` certified** ([`resolutions_live_verify.json`](leandojo_gym/resolutions_live_verify.json)).
  - **`patrickdugan/TwinGoldFqt` 48-layer DAG slice (`Lean v4.35.0`):** [`leandojo_gym/twingold_fqt_slice.json`](leandojo_gym/twingold_fqt_slice.json) (`73` modules / `48` DAG layers, `583` tactic theorems, `94.3%` multi-step, `88.7%` project-internal causal premise usage across in-file & upstream cross-module lemmas, `0` `sorry`/`axiom`) — **`12/12` live Pantograph v4.35.0 replay + `#print axioms` certified** across `L00 Pole` → `L47 ExpansionAssembly.split_expansion_proved` (`23/23` interactive steps, [`twingold_live_verify.json`](leandojo_gym/twingold_live_verify.json)).
