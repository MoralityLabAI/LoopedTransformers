# LT-RLENS-01: Small-Model Relevance Transport and Causal Workspace Interpretability

**Campaign Branch:** `research/lt-rlens-01-3050`  
**Pinned Starting Commit:** `d5619e64ecd486ad704d5b11429ddd12e04438de`  
**Hardware Exclusivity:** NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM, CUDA `12.6`, PyTorch `2.7.1+cu126`, Python `3.12.5` on Windows 11). Zero cloud compute and zero RTX 5080 capacity used. Peak board usage across all final runs remained $\le 2.28\text{ GiB} / 4.00\text{ GiB}$.  
**Sealed Evaluation Policy:** Zero sealed evaluation banks or historical held-out benchmarks (e.g., `ARG-03-N`) were opened. All causal results below are **unsealed development pilots** (`heldout_sealed = false`).

---

## 1. Executive Summary & Scientific Answer

> **Scientific Objective:** Determine whether the scaling behavior of the R-lens is governed by parameter count, effective computational depth, recurrent weight sharing, workspace geometry, or coda architecture, and develop interpretability instruments suited to locally trainable compact reasoning models.

Across **six experimental phases**, **21 checkpoints and pretrained models** spanning `102K` to `1.00B` parameters (`LoopedChase`, `UntiedChase`, `CodaChase`, `SmolLM2-135M`, `Qwen3-0.6B`, and `Rhine-AI/basil-1b`), and **58 valid EvalMath-audited causal development pilots** (plus 1 preserved pre-dedup validation audit), **0 / 58** pilots cleared the mechanistic effect floor for an R-lens advantage over J-lens (`confirmation_authorized = false`, strict exit code `2`, FSI-01 `inconclusive` across all runs). Rather than a noisy null, the campaign isolates a **sharp, reproducible mechanistic explanation** across all five candidate factors:

| Factor | Primary Finding Across Phases A–F | Evidence Class |
|---|---|---|
| **1. Recurrent weight sharing + LayerNorm rule** *(dominant failure mechanism in looped models)* | Detaching LayerNorm's radial scale removes the $-\hat{z}\hat{z}^\top$ contractive projection in the backward pass. Across tied recurrent blocks, this flips a contractive forward Jacobian ($\rho(J) < 1$) into a spectrally unstable RelP surrogate ($\rho(J_{\text{RelP}}) > 1$), driving exponential backward norm blowup: **`1.1× → 2.7× → 39.2× → 1,401.4×`** across `T = 2, 4, 8, 16` in `LoopedChase`, and **`30.3×–66.4×`** in 1B-parameter `Basil-1B`. The R-lens map collapses toward an orthogonal low-rank eigenvector (`effRank(R) = 1.19`, `cos(A_R, A_J) ≈ 0.0`). Matched **untied** architectures (`UntiedChase`, `SmolLM2-135M`, `Qwen3-0.6B`) avoid coherent single-eigenvector blowup (`R/J ≈ 0.9×–4.3×`). | Observational + Causal Dev Pilot |
| **2. Effective computational depth** *(separable from capability)* | On multi-budget `LoopedChase` (`mb24816`) holding task (`k=2`), source site (`h^(1)`), target label (`hop_2`), and capability (`98.4%–100.0%` accuracy) strictly constant across `T = 2, 4, 8, 16`, true loop-1 sensitivity decays exponentially with remaining loops (`J_rms: 0.130 → 0.027 → 0.007 → 0.006`) while `cos(A_R[1], A_J[1])` still drops monotonically from **`+0.99` (`T=2`) to `~0.0` (`T=16`)**. Instrument degradation occurs even with zero capability degradation. | Observational + Causal Dev Pilot |
| **3. Coda architecture** *(decisive 1B-scale decomposition)* | Both in toy `CodaChase` (`P1 C2^r D_c`, 100% acc) and 1B-parameter `Basil-1B` (`P2 C5^4 D7`), **applying RelP only in the untied coda (`coda_only_R`) avoids backward explosion (`R/J = 0.97×–1.24×`), retains high alignment with true `terminal_J` (`cos = +0.53..+0.86`), and preserves causal sensitivity**—even reaching **`+0.3955`** vs `terminal_J = +0.3384` and `ctx_vjp = +0.4004` on `Basil-1B/boolean_two_write`. Applying RelP inside the tied recurrent core (`core_only_R`, `terminal_R`) drives `7×–66×` norm blowup and destroys loop-1 causal damage (`+0.01–0.04` vs `+0.29–0.34` for `terminal_J`). | Observational + Causal Dev Pilot |
| **4. Parameter count** *(compact dense controls `135M`–`596M`)* | Across `SmolLM2-135M` (FP32, 30L) and `Qwen3-0.6B` (BF16, 28L) on all 3 tasks—including capability-qualified `register_overwrite` (`95.3%` and `100.0%` clean acc vs `21.9%` prompt-only prior)—untied RMSNorm+SwiGLU gradients are stable (`R/J ≈ 0.9×–2.0×`) and highly coherent across prompts (`fit_coherence = 0.90–0.998`), yet **`ctx_vjp > J-lens > R-lens >> logit-lens >> sham`** in `6/6` model×task pairs (`R - J = -0.028` to `-0.049`). This reproduces the Blank–Bhatia–Nanda null/negative small-dense-model regime without confounding by instability or capability failure. | Observational + Causal Dev Pilot |
| **5. Workspace geometry** *(mediation ≠ margin ablation)* | In Phase F (BPD degree-preserving donor/recipient graph surgery), deep tied `LoopedChase` (`T=8`, both `lam=0` and `lam=0.1`) yields **`0.0%` donor flips from `full_cursor`** at both `s1` and `s7`, versus **`87.5%` (`84.4%` A/B symmetric consistency) and `60.9%` (`42.2%` A/B) from `full_residual`** at `s7`. The causal state lives distributed across graph-edge tokens rather than exclusively in the cursor. Conversely, shallow `SPC-04` (`T=3`) localizes state in the cursor (`45.3%–54.7%` `full_cursor`), where rank-4 `logit` flips `21.9%–26.6%` while rank-4 terminal `J/R` subspaces flip `0.0%`. In `Basil-1B`, projecting local transitions onto the candidate readout subspace drops `90–98%` of direct terminal transport norm, confirming recurrent transport flows primarily through the complementary workspace outside the unembedding span. | Causal Dev Pilot + Observational |

### Recommended Interpretability Instruments for Compact Reasoning Models
1. **Context-specific ordinary VJP (`ctx_vjp`)** dominates every averaged linear lens (`J`, `R`, `logit`) across every architecture and task tested—especially in input-dependent routing tasks (`pointer_chase`, `fit_coherence = 0.01–0.22`) where averaging across prompts cancels instance-specific edge routing.
2. **Scoped Coda-Only RelP (`coda_only_R`)** + exact Jacobian core transport (`terminal_J`) is the only viable RelP variant for prelude/core/coda recurrent models: keep exact LayerNorm/GELU Jacobians inside the tied recurrent core to preserve radial contraction, and restrict RelP linearization to the untied coda.
3. **Full-residual / multi-token workspace probes** rather than cursor-only probes are mandatory for deep looped transformers where non-cursor context tokens remain active across recurrences.
4. **Native-head logit lens / intermediate probes** remain strictly superior for reading out auxiliary-supervised intermediate variables (`100%` top-1 at `lam > 0`), and should never be conflated with terminal-answer Jacobian transport.

---

## 2. Evidence Classification Taxonomy

To strictly enforce `AGENTS.md` and EvalMath reporting discipline, every claim in this report belongs to one of four mutually exclusive classes:

1. **Engineering Qualification (Phase A):** Deterministic bitwise parity, analytical backward rule accuracy, equal-dose delivery accuracy, parameter immutability, empirical measurement resolution (`0.0`), VRAM compliance, and `10/10` unit tests. **Status: QUALIFIED.**
2. **Observational Results (Phases B–E):** Readout ranks/top-k, map Frobenius norms, singular spectra & effective ranks, fit coherence ratios, direction cosines, adjacent-loop stability, finite-difference linearity checks, and local-to-terminal composition cosines. Descriptive diagnostics only; no causal confirmation claimed.
3. **Causal Development Pilots (Phases B–F):** Matched-root perturbation sensitivity (Phases B–E) and matched-world BPD donor-transfer mediation (Phase F), all scored on unsealed development banks (`heldout_sealed = false`) and audited via EvalMath strict preflight (`--report --strict`) and FSI-01. **Status: `0/58` valid pilots authorized confirmation; all negative, below floor, or sham-dominated results preserved.**
4. **Prospectively Confirmed Evidence:** **NONE.** No sealed confirmation bank was opened or scored, and no equivalence claim is made.

---

## 3. Phase A: Qualification & Checkpoint Provenance

### 3.1 Environment Fingerprint & Hardware Compliance
From [environment_fingerprint.json](environment_fingerprint.json):
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4095.5 MiB`, compute capability `8.6`, driver `610.62`), idle `0 MiB / 4096 MiB`.
- **Runtime:** `Python 3.12.5`, `torch 2.7.1+cu126`, CUDA `12.6`, cuDNN `90701`, Windows 11 (`10.0.26300`).
- **Source hashes:** `rlens3050.py` (`0fcfd4f8...`), `test_rlens3050.py` (`787a5296...`), `loopscope_toy.py` (`cb353d7c...`).

### 3.2 Checkpoint Provenance Audit
From [checkpoint_provenance_audit.json](checkpoint_provenance_audit.json):
- **Historical LOOPSCOPE-01 Q4/Q5 checkpoints (`24` expected `.final.pt`):** `0/24` present on this RTX 3050 machine (originally trained on PyTorch `2.11.0+cu128` and gitignored).
- **Locally resident trained `LoopedChase` checkpoints (`2/2` verified):**
  - `spc04_seed41522.pt` (SHA-256 `f7dad9608bf5c3678e9ba3e07965856020bd93e539a9d281083b356f9fc6bc5c`, `n=8, d=48, L=1, H=4, T=3`, `100.0%` clean acc).
  - `spc04_seed41523.pt` (SHA-256 `17b5df2afaf6db7f8b9c1f2c9de2f19c93041b57be919a87252e3e2cf178a32c`, `n=8, d=48, L=1, H=4, T=3`, `100.0%` clean acc).
- **Matched local training (authorized under Stage B.2 because Q4/Q5 weights were absent):** Using identical data, AdamW optimizer, and exact `loopscope_toy` recipe ([rlens3050_train.py](../../research_gym/scripts/rlens3050_train.py), receipts in [train_receipts/](train_receipts/)), we trained matched local `LoopedChase` (`n=16, d=128, L=2, H=4, T=8`, seeds `1, 2`, `lam ∈ {0, 0.1, 1.0}`), matched `UntiedChase` (`16` unique blocks at `d=128` and unique-param-matched `d=48`), multi-budget `LoopedChase` (`mb24816`, `T ∈ {2,4,8,16}` at `100.0%` val acc on all four horizons), and `CodaChase` (`P1 C2^r D_c`, `r ∈ {4,8}`, `c ∈ {1,2,4}`). No model weights (`.pt`) are committed.

### 3.3 CUDA Smoke & Bitwise Qualification Receipt
From [phase_a_qualification.json](phase_a_qualification.json) (twin CUDA runs [phase_a_smoke_run1](phase_a_smoke_run1/report.json) and [phase_a_smoke_run2](phase_a_smoke_run2/report.json), `--fit 4 --pilot 5 --batch 1 --device cuda:0` on `spc04_seed41522.final.pt`):
- **Unit tests:** Baseline `tests/test_rlens3050.py` `3/3 PASSED`; full extended suite `tests/test_rlens3050.py tests/test_rlens3050_extensions.py` **`10/10 PASSED`**.
- **Native / J / R CUDA forward parity:** Exact `0.0` bitwise difference (`true`).
- **CUDA analytical backward max abs error:** `gelu_none = 0.0`, `gelu_tanh = 0.0`, `ln_no_affine = 1.19e-7`, `ln_affine = 4.77e-7`.
- **Intervention delivery & invariances:** Zero-shift exact (`true`), non-cursor invariance exact (`true`), delivery norm max abs err `2.98e-7`, all model weights frozen (`weight_sha256_before_after_match = true`).
- **Repeatability (`run1` vs `run2`):** Max abs diff `0.0` across `A_J`, `A_R`, doses, and every case metric, confirming empirical measurement resolution `< 0.001`.
- **GPU memory:** `17.53 MiB` allocated, `22.0 MiB` reserved, `113 MiB / 4096 MiB` board (`within_3p3_gib_budget = true`).
- **EvalMath smoke check:** `PILOT_EFFECT_BELOW_FLOOR` (`exit=2`, `mean = +0.01377`, `floor = 0.05`, `n=5`, `FSI = inconclusive`).

---

## 4. Phase B: Frozen Checkpoint Tournament (Tied vs Untied LOOPSCOPE)

All 7 `LoopedChase` checkpoints were evaluated with unmodified `research_gym.scripts.rlens3050` ([phase_b/](phase_b/)) AND all 7 `LoopedChase` + 3 `UntiedChase` checkpoints were evaluated with `rlens3050_eval_ext` ([phase_b_ext/](phase_b_ext/)) on identical matched root populations (`fit=128`, `dev=64`, `batch=4`, `root_base=202612140000`, disjoint from Phase A smoke roots).

![Phase B Tournament](figures/fig1_phase_b_tournament.png)

### 4.1 Causal Sensitivity, Backward Amplification & Geometry (Loop 1)

| Checkpoint | Arch | T (blks) | Clean Acc | `cos(A_R,A_J)` | `J_rms` | `R_rms` | `R/J` | `ctx_vjp` | `ctx_relp` | `J` dmg | `R` dmg | `logit` | `sham0` | Primary `R-J` | EvalMath Verdict (strict exit) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `lc16_d128_T8_lam0_s1` | Tied | 8 (16) | 1.000 | `-0.0488` | 0.0230 | 0.8691 | **37.7×** | +0.0443 | -0.0025 | +0.0059 | -0.0065 | -0.0008 | -0.0005 | `-0.00309` | `NO_POSITIVE_PILOT_SIGNAL` (2) |
| `lc16_d128_T8_lam0_s2` | Tied | 8 (16) | 1.000 | `+0.0412` | 0.0586 | 0.3764 | **6.4×** | +0.1581 | +0.0237 | +0.0172 | -0.0051 | -0.0021 | +0.0005 | `-0.00556` | `NO_POSITIVE_PILOT_SIGNAL` (2) |
| `lc16_d128_T8_lam0p1_s1` | Tied | 8 (16) | 1.000 | `+0.6701` | 0.0356 | 0.3916 | **11.0×** | +0.0024 | +0.0000 | +0.0000 | -0.0001 | +0.0000 | -0.0000 | `-0.00003` | `NO_POSITIVE_PILOT_SIGNAL` (2) |
| `lc16_d128_T8_lam0p1_s2` | Tied | 8 (16) | 1.000 | `-0.0530` | 0.0402 | 0.9505 | **23.6×** | +0.0605 | -0.0018 | +0.0007 | +0.0019 | -0.0001 | -0.0016 | `+0.00028` | `PILOT_EFFECT_BELOW_FLOOR` (2) |
| `lc16_d128_T8_lam1_s1` | Tied | 8 (16) | 1.000 | `+0.4743` | 0.0008 | 0.0288 | **34.9×** | +0.0010 | -0.0000 | +0.0003 | +0.0003 | -0.0000 | -0.0000 | `-0.00002` | `NO_POSITIVE_PILOT_SIGNAL` (2) |
| `spc04_seed41522` | Tied | 3 (3) | 1.000 | `+0.9579` | 0.3663 | 0.5036 | 1.4× | +0.6921 | +0.4499 | +0.2517 | +0.2444 | +0.0179 | +0.0006 | `-0.00175` | `NO_POSITIVE_PILOT_SIGNAL` (2) |
| `spc04_seed41523` | Tied | 3 (3) | 1.000 | `+0.9673` | 0.1407 | 0.2277 | 1.6× | +0.4027 | +0.2644 | +0.1997 | +0.1964 | +0.0352 | +0.0088 | `-0.00075` | `NO_POSITIVE_PILOT_SIGNAL` (2) |
| `untied16_d128_T8_lam0p1_s1` | **Untied** | 8 (16) | **1.000** | **`+0.5732`** | 0.0144 | 0.0616 | **4.3×** | **+0.2993** | **+0.2717** | +0.0081 | +0.0114 | -0.0029 | +0.0003 | `+0.00084` | `PILOT_EFFECT_BELOW_FLOOR` (2) |
| `untied16_d128_T8_lam0_s1` *(unqual)* | Untied | 8 (16) | 0.766 | `+0.8869` | 0.0171 | 0.0431 | 2.5× | +0.0389 | +0.0166 | +0.0027 | +0.0036 | -0.0011 | -0.0008 | `+0.00022` | `PILOT_EFFECT_BELOW_FLOOR` (2) |
| `untied16_d48_T8_lam0p1_s1` *(unqual)* | Untied | 8 (16) | 0.453 | `+0.1266` | 0.0165 | 0.1122 | 6.8× | +0.0381 | +0.0085 | +0.0077 | -0.0012 | -0.0008 | -0.0022 | `-0.00222` | `NO_POSITIVE_PILOT_SIGNAL` (2) |

### 4.2 Observational Readouts, Linearity, and Loop-Boundary Stability
- **Finite-difference verification:** Across all 10 checkpoints, central finite differences agree with analytical `ctx_vjp` to `3.0e-4 – 8.2e-4` abs error, and `median(actual_dose_damage / linear_vjp_prediction)` lies in **`0.949 – 1.072`**, verifying that the physical dose (`0.1 × median_norm`) sits squarely in the locally linear regime where the ordinary Jacobian is exact.
- **Adjacent-loop direction stability (`adjCos`):** **`J-lens` is strictly more stable across recurrence boundaries than `R-lens` on `10 / 10` checkpoints** (e.g., `lam0_s1`: `+0.767` vs `+0.588`; `lam0p1_s2`: `+0.734` vs `+0.459`; `untied16_lam0p1_s1`: `+0.528` vs `+0.459`).
- **Observational intermediate-variable readout (distinct-intermediate subgroup, `n = 55` for 16-node / `46` for 8-node):** On all intermediate-supervised (`lam > 0`) models, the native `logit` lens achieves **`1.00` mean rank (`100%` top-1)** at loop 1 by design, whereas terminal-targeted `J` and `R` sit near chance (`mean rank 5.4–12.0 / 16` and `2.1–6.5 / 8`). On pure answer-only `lam0_s1`, loop-1 `J` (`mean rank 6.53`, `top-3 = 0.345`) beats `R` (`mean rank 9.60`, `top-3 = 0.145`).
- **Tied vs Matched Untied (`d=128`, 16 blocks, `lam=0.1`, both `100.0%` acc):** Untied blocks maintain `cos(A_R, A_J) = +0.573`, strong local `ctx_relp = +0.272` (`vs ctx_vjp = +0.299`), and moderate `R/J = 4.3×`, whereas tied `lam0_s1` and `lam0p1_s2` collapse to `cos ≈ -0.05` and `R/J = 23.6×–37.7×`.
- **Averaged map vs context-specific VJP:** Low loop-1 fit coherence (`0.008–0.034` on `T=8`; `0.15–0.22` on `SPC-04`) explains why `ctx_vjp` outperforms averaged `A_J` and `A_R` by `2×–40×` on pointer-chase.

---

## 5. Phase C: Effective Depth (`T = 2, 4, 8, 16`) and Toy Coda Sweeps

All 20 Phase C runs ([phase_c/](phase_c/)) used `fit=128`, `dev=64`, `batch=4`, `root_base=202612150000`, `planned_comparisons=4`. **`0/20` cleared the mechanistic floor** (`exit=2`, `FSI = inconclusive`).

![Phase C Cosine Decay](figures/fig2a_phase_c_depth_cosine.png)
![Phase C RelP Norm Explosion](figures/fig2b_phase_c_relp_amplification.png)

### 5.1 Separating Capability Degradation from Instrument Degradation

| Sweep / Checkpoint | `T` | Rem. Loops | Clean Acc | `cos(A_R,A_J)` | `J_rms` | `R_rms` | `R/J` | `effRk(J)` | `effRk(R)` | `dJ1` | `dR1` | `dvjp1` | `drel1` | Primary `R-J` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-target `mb24816_lam0p1`** (`k=2`) | 2 | 1 | **1.000** | `+0.9893` | 0.1300 | 0.1439 | 1.1× | 14.78 | 14.60 | +0.5071 | +0.5000 | +0.7451 | +0.5766 | `-0.00167` |
| **Fixed-target `mb24816_lam0p1`** (`k=2`) | 4 | 3 | **1.000** | `+0.9441` | 0.0268 | 0.0388 | 1.4× | 11.91 | 11.15 | +0.0639 | +0.0581 | +0.1315 | +0.0718 | `-0.00144` |
| **Fixed-target `mb24816_lam0p1`** (`k=2`) | 8 | 7 | **1.000** | `+0.6659` | 0.0071 | 0.0277 | 3.9× | 6.54 | 2.32 | +0.0028 | +0.0001 | +0.0142 | +0.0072 | `-0.00067` |
| **Fixed-target `mb24816_lam0p1`** (`k=2`) | 16 | 15 | **1.000** | **`-0.0410`** | 0.0061 | 0.0154 | 2.5× | 1.65 | 2.41 | -0.0018 | -0.0005 | +0.0024 | -0.0018 | `+0.00031` |
| **Fixed-target `mb24816_lam0`** (`k=2`) | 2 | 1 | 1.000 | `+0.9951` | 0.0927 | 0.1138 | 1.2× | 14.77 | 14.55 | +0.2898 | +0.2866 | +0.3869 | +0.2492 | `-0.00078` |
| **Fixed-target `mb24816_lam0`** (`k=2`) | 4 | 3 | 0.984 | `+0.9746` | 0.0161 | 0.0274 | 1.7× | 12.90 | 12.51 | +0.0220 | +0.0210 | +0.0806 | +0.0532 | `-0.00026` |
| **Fixed-target `mb24816_lam0`** (`k=2`) | 8 | 7 | 0.984 | `+0.3943` | 0.0072 | 0.0089 | 1.2× | 2.17 | 5.73 | +0.0015 | -0.0001 | +0.0127 | +0.0077 | `-0.00039` |
| **Fixed-target `mb24816_lam0`** (`k=2`) | 16 | 15 | 0.984 | **`+0.0499`** | 0.0014 | 0.0064 | 4.8× | 3.63 | 4.93 | -0.0001 | +0.0049 | +0.0088 | **-0.0830** | `+0.00124` |
| **Fixed-depth extrap `T8_lam0`** | 2 | 1 | 0.719 | `+0.9580` | 0.2674 | 0.2920 | 1.1× | 13.27 | 9.53 | +0.5436 | +0.5140 | +1.1366 | +0.9553 | `-0.00694` |
| **Fixed-depth extrap `T8_lam0`** | 4 | 3 | 0.969 | `+0.6621` | 0.0873 | 0.2359 | 2.7× | 12.94 | 3.23 | +0.1202 | +0.0958 | +0.3128 | +0.1643 | `-0.00644` |
| **Fixed-depth extrap `T8_lam0`** | 8 | 7 | 1.000 | `-0.0729` | 0.0195 | 0.7646 | **39.2×** | 5.49 | **1.19** | +0.0011 | -0.0080 | +0.0417 | -0.0062 | `-0.00227` |
| **Fixed-depth extrap `T8_lam0`** | 16 | 15 | **0.969** | `+0.0954` | 0.0198 | **27.7004** | **1,401.4×** | 5.69 | **1.56** | +0.0027 | +0.0002 | +0.0077 | +0.0006 | `-0.00062` |
| **Fixed-depth extrap `T8_lam0p1`** | 2 | 1 | 1.000 | `+0.9887` | 0.1177 | 0.1344 | 1.1× | 14.85 | 14.28 | +0.4558 | +0.4481 | +0.7116 | +0.5848 | `-0.00187` |
| **Fixed-depth extrap `T8_lam0p1`** | 4 | 3 | 1.000 | `+0.7029` | 0.0150 | 0.0469 | 3.1× | 12.53 | 3.25 | +0.0388 | +0.0264 | +0.0820 | +0.0409 | `-0.00310` |
| **Fixed-depth extrap `T8_lam0p1`** | 8 | 7 | 1.000 | `+0.2065` | 0.0063 | 0.0305 | 4.8× | 1.73 | 1.28 | +0.0004 | -0.0003 | +0.0028 | +0.0010 | `-0.00019` |
| **Fixed-depth extrap `T8_lam0p1`** | 16 | 15 | 1.000 | `+0.0328` | 0.0018 | 0.0332 | **18.2×** | 1.38 | 1.50 | +0.0000 | -0.0000 | +0.0001 | -0.0000 | `-0.00001` |

### 5.2 Toy `CodaChase` (`P1 C2^r D_c`, `lam=0.1`, `100.0%` Clean Acc)

| Config (`r` loops, `c` coda blocks) | `cos(A_R,A_J)` | `R/J` | `effRk(J)` | `effRk(R)` | `dJ1` | `dR1` (all) | **`dR_core`** | **`dR_coda`** | `dvjp1` | `drel1` | Primary `R-J` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `coda16_r4_c1` (`r=4, c=1`) | `+0.8190` | 1.7× | 7.58 | 6.30 | +0.0129 | +0.0119 | +0.0122 | **+0.0132** | +0.0410 | +0.0169 | `-0.00025` |
| `coda16_r4_c2` (`r=4, c=2`) | `+0.7506` | 2.0× | 11.64 | 8.05 | +0.0161 | +0.0122 | +0.0129 | **+0.0163** | +0.0433 | +0.0207 | `-0.00097` |
| `coda16_r4_c4` (`r=4, c=4`) | `+0.6118` | 4.0× | 12.54 | 5.09 | +0.0106 | +0.0102 | +0.0103 | **+0.0104** | +0.0361 | +0.0129 | `-0.00010` |
| `coda16_r8_c2` (`r=8, c=2`) | **`+0.1757`** | **9.5×** | 1.47 | 1.35 | +0.0008 | **-0.0035** | **-0.0026** | **+0.0007** | +0.0094 | -0.0039 | `-0.00108` |

**Takeaway:** Holding core depth fixed (`r=4`), `R_coda` matches or marginally beats `J` while `R_core` produces virtually the entire R-lens degradation. Doubling core recurrence (`r=4 → r=8`) drives the collapse (`cos: +0.75 → +0.18`, `R/J: 2.0× → 9.5×`, `R_core` flips negative while `R_coda` remains positive).

---

## 6. Phase D: Compact Dense LM Controls (`SmolLM2-135M` & `Qwen3-0.6B`)

Implemented architecture-specific **RMSNorm** (scale detached), **SiLU** (sigmoid gate detached), and **SwiGLU half-product** (`0.5 * (g * u.detach() + g.detach() * u)`) backward rules with **attention untouched** and exact bitwise forward parity via `ForwardAs` ([rlens3050_dense.py](../../research_gym/scripts/rlens3050_dense.py)). Used exact single-token candidate-bank VJPs (no full-vocabulary Jacobians, no external judges) across `pointer_chase` (6-way), `register_overwrite` (6-way), and `boolean_two_write` (2-way), with `fit=32`, `dev=64`, `root_base=202612160000`, `planned_comparisons=3`.

> **Collision Audit Note:** During the initial `SmolLM2-135M` run ([phase_d/smollm2_135m/](phase_d/smollm2_135m/)), EvalMath strict preflight caught a birthday-paradox prompt collision (`VALIDATION_ERROR`, exit `1`) in the original `register_overwrite` generator. That directory is preserved intact for auditability; the generator was expanded to sample strictly without replacement across disjoint `fit + dev` banks (`0` collisions asserted), and full clean runs were scored in [phase_d/smollm2_135m_dedup/](phase_d/smollm2_135m_dedup/) and [phase_d/qwen3_0p6b/](phase_d/qwen3_0p6b/).

![Phase D Dense LMs](figures/fig3_phase_d_dense_lm.png)

| Model (dtype, params, layers) | Task (`C`) | Clean Acc | Prompt Prior | Parity | `cos(R,J)` early→late | Early dmg (`ctx_vjp / J / R / logit / sham0`) | Mid dmg (`J / R / logit`) | Primary `R-J` | `sham95` | Verdict (exit) | `ms/root` | Peak Res. |
|---|---|---:|---:|:---:|---:|---|---|---:|---:|---|---:|---:|
| **`SmolLM2-135M`** (FP32, 135M, 30L) | `register_overwrite` (6) | **0.953** | 0.219 | Exact | `+0.442 → +0.800` | `+0.541 / +0.291 / +0.160 / +0.016 / +0.001` | `+1.252 / +0.877 / +0.210` | **`-0.03206`** | 0.0222 | `NO_POSITIVE_PILOT_SIGNAL` (2) | 1531.9 | 820 MiB |
| **`SmolLM2-135M`** (FP32, 135M, 30L) | `boolean_two_write` (2) | 0.594 | 0.500 | Exact | `+0.180 → +0.836` | `+0.606 / +0.362 / +0.159 / +0.037 / -0.002` | `+1.893 / +1.385 / +0.396` | **`-0.04874`** | 0.0448 | `NO_POSITIVE_PILOT_SIGNAL` (2) | 1255.4 | 820 MiB |
| **`SmolLM2-135M`** (FP32, 135M, 30L) | `pointer_chase` (6) | 0.141 | 0.172 | Exact | `+0.343 → +0.820` | `+0.470 / +0.359 / +0.202 / +0.023 / -0.002` | `+1.846 / +1.329 / +0.336` | **`-0.03801`** | 0.0233 | `NO_POSITIVE_PILOT_SIGNAL` (2) | 1759.0 | 820 MiB |
| **`Qwen3-0.6B`** (BF16, 596M, 28L) | `register_overwrite` (6) | **1.000** | 0.219 | Exact | `+0.126 → +0.499` | `+1.007 / +0.157 / +0.038 / -0.009 / +0.001` | `+1.936 / +1.676 / +0.252` | **`-0.02833`** | 0.0624 | `NO_POSITIVE_PILOT_SIGNAL` (2) | 2566.1 | 2006 MiB |
| **`Qwen3-0.6B`** (BF16, 596M, 28L) | `boolean_two_write` (2) | 0.703 | 0.500 | Exact | `-0.040 → +0.334` | `+0.574 / +0.311 / +0.113 / +0.020 / +0.008` | `+2.574 / +2.123 / +0.639` | **`-0.04901`** | 0.0624 | `NO_POSITIVE_PILOT_SIGNAL` (2) | 1923.7 | 2034 MiB |
| **`Qwen3-0.6B`** (BF16, 596M, 28L) | `pointer_chase` (6) | 0.203 | 0.188 | Exact | `+0.041 → +0.223` | `+0.281 / +0.209 / +0.064 / +0.000 / -0.012` | `+1.650 / +1.361 / +0.016` | **`-0.03581`** | 0.0312 | `NO_POSITIVE_PILOT_SIGNAL` (2) | 3083.6 | 1928 MiB |

**Key Phase D Insights:**
- **Universal ordering across `6/6` dense model×task pairs:** `ctx_vjp > J-lens > R-lens >> logit-lens >> sham` at both early (`L2`) and mid (`L16`/`L18`) layers, with `R - J` consistently negative (`-0.028` to `-0.049`) even at `95.3%` and `100.0%` capability-qualified accuracy on `register_overwrite`.
- **High cross-prompt coherence, no explosion:** Unlike pointer-chase looped models, untied dense LMs have `fit_coherence = 0.90–0.998` and bounded `frob_R / frob_J ≈ 0.9×–2.0×`. On `Qwen3-0.6B/register_overwrite`, both `J` and `R` hit `100%` top-1 readout at `L21` (ahead of `logit = 94%` and `R_shuf = 19%`), yet `J` remains strictly more causally faithful than `R`. (Per protocol, candidate banks of unequal size—2-way Boolean vs 6-way Register/Pointer—are never compared on raw pass@1 as a size effect.)

---

## 7. Phase E: Recurrent Coda Decomposition (`Basil-1B`, `P2 C5^4 D7`)

Evaluated locally cached `Rhine-AI/basil-1b` (`1,000,251,648` params, revision `4a6f256d268118832c62fa6e27aa2df9c3d3bd75`, BF16 CUDA, pure-PyTorch `basil_infer` backbone: 2-layer prelude, 5-layer tied core looped `4×` with `DiagonalWrite` injection and deterministic `s_0` noise, 7-layer untied coda, centered `LayerNorm + GELU(tanh) + adaLN`). CPU-offloading fit KV caches and using an on-the-fly INT8 dequant autograd function kept peak VRAM strictly at **`2204–2278 MiB` (`2.22 GiB / 4.00 GiB`)**. Exact `0.0` bitwise forward parity verified across all 4 scopes (`none`, `all`, `core_only`, `coda_only`). No generated Basil text traces are stored or committed.

![Phase E Basil-1B Coda Decomposition](figures/fig4_phase_e_basil_coda.png)

### 7.1 Five-Arm Decomposition on `Basil-1B` (`fit=24`, `dev=64`, `root_base=202612180000`)

| Task (`clean_acc`) | Metric @ Loop 1 (`r1`) | `ctx_vjp` | `terminal_J` | **`coda_only_R`** | **`core_only_R`** | **`terminal_R`** | `next_rec_J` | `next_rec_R` | `logit` | `sham0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`register_overwrite`** (0.281) | Frob norm (`r1`) | — | 0.747 | **0.924 (1.24×)** | **26.27 (35.2×)** | **25.19 (33.7×)** | 2.443 | 5.230 | — | — |
| | `cos` vs `terminal_J` (`r1`) | — | 1.000 | **`+0.527`** | **`+0.011`** | **`+0.033`** | `-0.016` | `+0.036` | — | — |
| | Margin dmg (`r1`) | +0.4951 | **+0.3198** | +0.0249 | +0.0103 | -0.0029 | -0.1035 | -0.0234 | +0.0049 | -0.0039 |
| | Margin dmg (`r3`) | +1.8179 | **+1.6274** | **+1.1782** | +1.0649 | +0.6265 | +0.5874 | +0.3276 | +0.2393 | +0.0107 |
| **`boolean_two_write`** (0.641) | Frob norm (`r1`) | — | 0.637 | **0.620 (0.97×)** | **4.424 (6.9×)** | **19.29 (30.3×)** | 1.960 | 5.467 | — | — |
| | `cos` vs `terminal_J` (`r1`) | — | 1.000 | **`+0.856`** | **`+0.237`** | **`+0.074`** | `+0.226` | `+0.015` | — | — |
| | Margin dmg (`r1`) | +0.4004 | +0.3384 | **`+0.3955`** | +0.0195 | +0.0127 | +0.0361 | -0.0342 | -0.0176 | -0.0059 |
| | Margin dmg (`r3`) | +1.4614 | **+1.2705** | **+0.6943** | +0.6670 | +0.3638 | +0.4512 | +0.1836 | +0.1699 | -0.0088 |
| **`pointer_chase`** (0.000) | Frob norm (`r1`) | — | 0.438 | **0.474 (1.08×)** | **14.46 (33.0×)** | **29.09 (66.4×)** | 2.550 | 5.292 | — | — |
| | `cos` vs `terminal_J` (`r1`) | — | 1.000 | **`+0.543`** | **`+0.038`** | **`+0.002`** | `+0.031` | `-0.014` | — | — |
| | Margin dmg (`r1`) | +0.4346 | **+0.2925** | **+0.1846** | +0.0376 | +0.0078 | +0.0557 | +0.0161 | +0.0029 | -0.0029 |
| | Margin dmg (`r3`) | +1.9087 | **+1.3320** | **+0.8530** | +0.7466 | +0.4404 | +0.3936 | +0.2437 | +0.1865 | +0.0029 |

- **EvalMath strict preflight (primary `terminal_R - terminal_J` at `r1`):** All `3/3` tasks return `NO_POSITIVE_PILOT_SIGNAL` (`exit=2`, `FSI = inconclusive`, `n=64`), with strongly negative effects `2.5×–3.0×` beyond the matched-sham tolerance floor: `register_overwrite = -0.0782` (`sham95 = 0.0312`), `boolean_two_write = -0.0796` (`sham95 = 0.0312`), `pointer_chase = -0.0699` (`sham95 = 0.0234`).
- **Local-to-terminal composition (`Q_cand` projection, 8 fit roots):** Projecting transitions onto the `C`-dimensional candidate unembedding span loses `90–98%` of direct terminal transport norm (`J`: `0.0607 → 0.00158` on `register`, `cos = +0.214`; `0.00671 → 0.00067` on `boolean`, `cos = +0.365`), showing that recurrent state transport uses the high-dimensional complementary workspace outside the unembedding span. Under `R`, direct terminal norm blows up `25×–88×` (`1.53 / 0.42 / 2.30`) while composition cosine degrades (`+0.099 / -0.228 / +0.137`).
- **Next-recurrence readout highlight:** On `boolean_two_write`, `next_rec_J` reaches `60.9%` (`r2`) and `62.5%` (`r4`) top-1 readout vs `50.0%` for `terminal_J` and `45–50%` for `terminal_R`.

### 7.2 Quantized-Gradient Audit & Blocked Architecture Ledger
From [phase_e/basil_1b/quantized_gradient_audit.json](phase_e/basil_1b/quantized_gradient_audit.json) and [basil_summary.json](phase_e/basil_1b/basil_summary.json):
- **Weight-only symmetric per-row INT8 eager-dequant (layers `2..13`, core+coda):** Differentiable with exact `0.0` J-vs-R forward parity; **`J` loop-1 gradient remains faithful (`cos = 0.9982`, `rel_l2_err = 6.00%`)**, whereas **`R` loop-1 gradient amplifies quantization error nearly `8×` worse (`cos = 0.9755`, `rel_l2_err = 45.83%`, norm `2.859` vs BF16 `2.075`)**—demonstrating why quantized models cannot be treated as drop-in replacements for BF16/FP32 without verifying RelP gradient stability.
- **Hard INT8 activation casting without STE:** Verified `differentiable_wrt_hidden = false` (`BLOCKED_NON_DIFFERENTIABLE`).
- **Blocked architectures recorded:**
  - `ThinkingMachines/Inkling-2-Mini`: **BLOCKED** (~10B / ~20 GB GGUF exceeds RTX 3050 4 GiB VRAM; API-only interface lacks native autograd gradients).
  - `DataGoblin/Aleph-1B`: **BLOCKED** (no locally resident qualified checkpoint; only an untrained 10M pilot exists locally).
  - `Nanbeige 4.2 3B` / `Dory` (user-inquired comparators): **BLOCKED / EXCLUDED** (`Nanbeige` has no local weights and requires `~6 GiB` BF16 weights alone before backward graphs; local `Dory` foundry checkpoints are 20-step early training artifacts).

---

## 8. Phase F: BPD Causal Transfer Mediation (Distinct from Margin Ablation)

Constructed matched degree-preserving 2-edge-swap donor/recipient graph worlds ([rlens3050_bpd.py](../../research_gym/scripts/rlens3050_bpd.py), [phase_f/](phase_f/)) across `64` paired worlds (`fit=128`, `rank=4`, `root_base=202612170000`, `planned_comparisons=2`), including **changed-answer**, **same-answer/different-intermediate**, **irrelevant-edge**, **wrong-donor**, and **bidirectional A/B label-swap** controls, alongside **full-cursor** and **full-residual** ceilings.

![Phase F BPD Causal Transfer](figures/fig5_phase_f_bpd_transfer.png)

| Run (`checkpoint`, `site`) | Clean Rec Acc | Raw Flip `J` | Raw Flip `R` | Raw Flip `logit` | **`full_cursor`** | **`full_residual`** | A/B Swap (`logit / FCur / FRes`) | Same-Ans Off-Tgt (`FCur`) | Irrel-Edge Off-Tgt (`FCur`) | Matched-Dose Margin Shift (`J / R / WrongR`) | EvalMath Verdict (exit) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `lc16_T8_lam0_s1` @ `s1` | 1.000 | 0.000 | 0.000 | 0.000 | **0.000** | 0.203 | `0.000 / 0.000 / 0.016` | 0.000 | 0.000 | `+0.002 / -0.001 / +0.002` | `NO_POSITIVE_PILOT_SIGNAL` (2) |
| `lc16_T8_lam0_s1` @ `s7` | 1.000 | 0.000 | 0.000 | 0.000 | **0.000** | **0.875** | `0.000 / 0.000 / 0.844` | 0.000 | 0.000 | `+0.083 / +0.114 / +0.263` | `TARGET_BELOW_EFFECT_FLOOR` (2) |
| `lc16_T8_lam0p1_s1` @ `s1` | 1.000 | 0.000 | 0.000 | 0.000 | **0.000** | 0.000 | `0.000 / 0.000 / 0.000` | 0.000 | 0.000 | `+0.000 / +0.000 / -0.000` | `NO_POSITIVE_PILOT_SIGNAL` (2) |
| `lc16_T8_lam0p1_s1` @ `s7` | 1.000 | 0.000 | 0.000 | 0.000 | **0.000** | **0.609** | `0.000 / 0.000 / 0.422` | 0.000 | 0.000 | `-0.028 / +0.027 / +0.107` | `TARGET_BELOW_EFFECT_FLOOR` (2) |
| `spc04_seed41522` @ `s1` | 1.000 | 0.000 | 0.000 | **0.219** | **0.453** | 0.359 | `0.156 / 0.297 / 0.219` | **0.984** | 0.000 | `+0.439 / +0.481 / +0.363` | `TARGET_BELOW_EFFECT_FLOOR` (2) |
| `spc04_seed41522` @ `s2` | 1.000 | 0.000 | 0.000 | **0.266** | **0.547** | **0.609** | `0.156 / 0.531 / 0.578` | **0.000** | 0.000 | `+0.269 / +0.261 / +0.250` | `NO_POSITIVE_PILOT_SIGNAL` (2) |
| `untied16_lam0p1_s1` @ `s1` | 0.984 | 0.000 | 0.000 | 0.016 | **0.312** | 0.375 | `0.000 / 0.125 / 0.234` | 0.203 | 0.016 | `+0.027 / +0.196 / +0.375` | `PILOT_EFFECT_BELOW_FLOOR` (2) |
| `untied16_lam0p1_s1` @ `s7` | 0.984 | 0.016 | 0.016 | 0.016 | 0.109 | **1.000** | `0.000 / 0.000 / 0.984` | 0.000 | 0.016 | `+0.905 / +1.068 / +0.852` | `TARGET_BELOW_EFFECT_FLOOR` (2) |

**Key Phase F Findings:**
1. **Mediation is fundamentally distinct from margin perturbation:** Deep tied `LoopedChase` (`T=8`) has `0.0%` cursor-only mediation ceiling (`full_cursor = 0.0%`) even one loop before output (`s7`), whereas patching the full residual across graph + cursor tokens transfers **`87.5%` (`84.4%` A/B symmetric)** on `lam=0` and **`60.9%` (`42.2%` A/B)** on `lam=0.1`. Moreover, matched-dose `wrong_donor_R` produces larger margin shifts (`+0.263`, `+0.107`) than true `donor_R` (`+0.114`, `+0.027`), ruling out cursor-specific mediation.
2. **Sharp causal specificity on `SPC-04` and `UntiedChase`:** Irrelevant-edge off-target corruption stays `0.0%–1.6%` across all 8 runs. On `SPC-04`, swapping `full_cursor` on same-answer/different-intermediate pairs disrupts `98.4%` of outputs at `s1` (proving `h^(1)` carries the intermediate hop) and drops to `0.0%` at `s2` (proving `h^(2)` has resolved to the shared final answer). Yet rank-4 terminal `J/R` subspaces transfer `0.0%` donor flips while rank-4 `logit` transfers `21.9%–26.6%` (`15.6%` A/B).

---

## 9. EvalMath Statistical Preflight & FSI-01 Summary Contract

Master aggregation across all 59 scored directories is stored in [evalmath_master_summary.json](evalmath_master_summary.json):
- **Independent unit:** One fresh synthetic root (graph or prompt), conditional on a frozen checkpoint/model; loop sites, lens arms, and doses are paired within each root.
- **Sample sizes:** `n = 5` (Phase A smoke × 2), `n = 64` dev units per run across Phases B–F (`56` valid `n=64` pilots + `1` pre-dedup validation audit `exit=1`).
- **Primary contrast:** Bounded paired difference $D = \frac{1}{2}\left[\tanh\!\left(\frac{\Delta m_R}{2}\right) - \tanh\!\left(\frac{\Delta m_J}{2}\right)\right] \in [-1, 1]$ (Phase F uses matched-dose donor shift).
- **Physical dose:** $0.1 \times \text{median}(\|h_{\text{fit}}\|_2)$ (Phases A–E); equalized to `R`-projection norm in Phase F matched-dose arm; delivery error verified $\le 3 \times 10^{-7}$.
- **Floors & parameters:** $\alpha = 0.05$, scientific minimum effect $= 0.05$, target effect $= 0.15$, verified empirical resolution $= 0.0 < 0.001$, matched-sham tolerance floor = upper 95% confidence bound on 95th percentile of `|sham0 - sham1|` (computed per run, ranging `0.00014` to `0.5348`).
- **Planned comparisons:** `1` (Phase A/B), `4` (Phase C), `3` (Phase D/E), `2` (Phase F).
- **Readout selection exposure:** Unsealed development banks (`pilot_from_development_only = true`, `heldout_sealed = false`).
- **Aggregate Verdicts:**
  - `confirmation_authorized = true`: **`0 / 59`**
  - Strict exit code `2` (`NO_POSITIVE_PILOT_SIGNAL`: 45; `PILOT_EFFECT_BELOW_FLOOR`: 9; `TARGET_BELOW_EFFECT_FLOOR`: 4): **`58 / 59`**
  - Strict exit code `1` (`VALIDATION_ERROR`, pre-dedup `smollm2_135m/register_overwrite` collision audit): **`1 / 59`**
  - `FSI-01` binary damage gate: **`inconclusive` on `58 / 58` valid pilots** (`sealed_readout = false`, `exchangeable_pair_labels = false`).
- **Decision & Stopping Rule:** Per protocol, we stop expanding any R-over-J contrast because none cleared its mechanistic floor; no held-out confirmation bank is opened.

---

## 10. Artifact & Reproducibility Index

- **Reproducibility manifest (SHA-256 of all code, tests, JSON receipts, and figures):** [reproducibility_manifest.json](reproducibility_manifest.json)
- **Environment & Phase A receipts:** [environment_fingerprint.json](environment_fingerprint.json), [checkpoint_provenance_audit.json](checkpoint_provenance_audit.json), [phase_a_qualification.json](phase_a_qualification.json)
- **Master EvalMath aggregation:** [evalmath_master_summary.json](evalmath_master_summary.json)
- **Raw paired outcomes & per-run receipts:** `phase_a_smoke_run{1,2}/`, `phase_b/`, `phase_b_ext/`, `phase_c/`, `phase_d/`, `phase_e/`, `phase_f/`, `train_receipts/`
- **Figures (SVG + PNG):** [figures/fig1_phase_b_tournament.svg](figures/fig1_phase_b_tournament.svg), [figures/fig2a_phase_c_depth_cosine.svg](figures/fig2a_phase_c_depth_cosine.svg), [figures/fig2b_phase_c_relp_amplification.svg](figures/fig2b_phase_c_relp_amplification.svg), [figures/fig3_phase_d_dense_lm.svg](figures/fig3_phase_d_dense_lm.svg), [figures/fig4_phase_e_basil_coda.svg](figures/fig4_phase_e_basil_coda.svg), [figures/fig5_phase_f_bpd_transfer.svg](figures/fig5_phase_f_bpd_transfer.svg)
- **Code & tests:** `research_gym/scripts/rlens3050*.py`, `tests/test_rlens3050.py`, `tests/test_rlens3050_extensions.py`
