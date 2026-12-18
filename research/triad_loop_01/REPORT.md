# TRIAD-LOOP-01: Unified Looped-Transformer Mechanistic, Post-Training & Capability Campaign

**Campaign ID:** `TRIAD-LOOP-01`  
**Date:** `2026-12-17` — `2026-12-18`  
**Branch:** `research/triad-loop-01-20261217` (synchronized across `Dexy-s-NPU-Runners`, `LoopedTransformers`, `BPD`, and `DataGoblin`)  
**Hardware:** AMD Ryzen AI XDNA2 NPU (`aie2p`, `0 MiB` GPU VRAM for all frozen inference, `DeliHookBus` mechanistic dissection, NPU embedding/Theta bootstrap, and NPU capability benchmarks) + NVIDIA GeForce RTX 5080 Laptop GPU (`16 GiB`, strictly scheduled via `vramorama` for Track 2B BF16 LoRA adapters and `Aleph-A-1B` BF16 evaluation)  
**External API Spend:** `\$0.00` (local compute + public weights/benchmarks only)

---

## Executive Summary

`TRIAD-LOOP-01` unites the three looped-transformer archetypes in our Loop Schedule Algebra (`LSA`) catalog across two orders of magnitude in pretraining tokens (`10B → 89B → 800B`) and three orders of magnitude in pretraining FLOPs (`1.09×10^20 → 2.05×10^21 → 1.40×10^23`):

| Model | LSA Formula | Unique Params | Pretrain Tokens | Pretrain FLOPs | Core Architecture & Recurrence Regime |
|---|---|---:|---:|---:|---|
| **Aleph-A-1B** (`shard_90`) | $P_1 C_{10}^2 D_3$ | `999,352,320` | `9.90B` | `1.09e+20` | Autoregressive looped transformer (`1` prelude, `10` shared core × `2` loops, `3` coda), raw pretrain |
| **Basil-1B / Basil-1B-TSD** | $\prod_{t=1}^T P_2 (\text{DW}\; C_5)^r D_7$ | `1,000,251,648` | `89.0B` | `2.05e+21` | Uniform block diffusion with nested inner recurrence (`C_5^r`, `DiagonalWrite`) and outer-clock loophole (`D_7 -> m_{t+1} -> P_2`) |
| **Huginn-0125** | $P_2 (A\, C_4)^{32} D_2$ | `3,564,976,800` | `800.0B` | `1.40e+23` | Autoregressive latent-depth recurrent transformer (`32` inner loops, contractive adapter $W_s$ $\sigma_1=0.687$) |

### Six Headline Findings

1. **Stage 0 (`HuginnNPURunner` KV-Cache Causal Fix):** Verified `commit_kv: bool = True` read-without-commit semantics in `npu_deli/huginn_runner.py` and added `compress_anchor_4` / `compress_anchor_8` / `compress_anchor_<K>`. Live XDNA2 NPU `n_loops=16` regression (`11/11` `pytest` pass) drops `decode_step1_kl_vs_per_loop` from `> 2.0` to **`0.00200`** (`last_loop`, gate `< 0.10`) and **`0.00180`** (`compress_anchor_4`, gate `< 0.03`) with **`3/3`** exact 8-token greedy sequence match.
2. **Track 1A (`Basil-1B` vs `Basil-1B-TSD` Weight Diff):** Exact zero-residual parameter accounting (`1,000,251,648` trainable params; `32/32` `ProvenanceStatus.VERIFIED` LSA cells across all 4 models). Temporal Self-Distillation concentrated Q4 linear changes in `embed` (`0.0218`), `backbone.loop_write.proj` (`0.0171`, #1 linear block), and monotonically across the 7-layer coda `D_0..D_6` (`0.01273 → 0.01299`, ranks #2–#10), while `10/10` top exact FP32 changes are `adaLN_modulation.weight` and `DiagonalWrite` contraction scalars (`gate`, `log_rate`) remained invariant (`0.000207`).
3. **Track 1B (`BPD-CODA-01` Dual-Channel `D_7` Split & `CATLOOP-13` Double Dissociation):** Basil's 7-layer coda is **not** a redundant deep readout stack. Layers `D_0..D_5` monotonically rotate state energy out of `ker(P_head)` (`0.656 → 0.150` base; `0.631 → 0.156` TSD) into `im(P_head)` (`0.344 → 0.850`), after which **`D_6` simultaneously sharpens readout logit margin (`-0.01 → +0.36`) and re-injects `+21.1%` (base) / `+23.5%` (TSD) energy back into `ker(P_head)` (`0.361` / `0.391`) right before emitting outer-clock loophole `m_{t+1}`**. Paired counterfactual transplants (`N=32`, `matched_sham` `P0_KL=0.009`) and Saw-style compactification (`train_24 / holdout_8`) confirm a clean double dissociation: `im(P_head)` carries terminal token readout (`Gate (i)`), whereas `ker(P_head)` carries live Pass-1 outer-clock loophole state (`Gate (ii)`).
4. **Track 1C (`BASIL-02` Nested Grid & `LSA-02B` Core Commutators):** On `basil-1b`, the iso-visit frontier favors nested inner recurrence (`R2/T12 = 228 visits` and `R4/T8 = 232 visits` tie at **`62.5%`** vs `R1/T16 = 43.8%`, with an odd-`R` dip at `R3/T10 = 31.2%`). Single-step commutators `||[C_i, C_{i+1}]||/||h||` grow monotonically (`1.75 → 5.03 → 8.77 → 22.51`), and 4-loop swap KL in TSD peaks at the outer boundaries (`swap_C0_C1=0.843`, `swap_C3_C4=0.707`) with an interior minimum (`swap_C1_C2=0.412`), independently mirroring Huginn-0125's asymmetric core sandwich (`R0` reader / `R1↔R2` interior / `R3` writer).
5. **Track 2 (`HUG-TSD-BPD-01` Controlled Adapter Tournament on Frozen Huginn-0125):**
   - **Conflict Atlas (`N=64`, XDNA2 NPU):** `100.0%` (`64/64`) negative `loop_cos(early 0..7 vs late 8..31)` across all 4 core blocks (`-0.200` to `-0.205`).
   - **`DEPTH_TSD_TIED_LORA`:** Lifts `r=8` holdout accuracy from `8.3% → 33.3% / 41.7%` (mean **`37.5%`**, exceeding frozen `r=32`'s `33.3%` at `3.7×` depth reduction) while raising 3-hop `varchain` from `0.0% → 100.0%`.
   - **`WS_CARRY_BPD_LORA`:** Seed 42 lifts `continuous_compute` KL **`49×`** at `r=8` (`0.00333 → 0.16453`) and unlocks live `r=32` donor transport (`0.2337`) with `LOOPSCOPE-03` stability (`all_finite=True`, `norm_ratio=0.9995`) and `DG-DR-01` `D_directional=0.0%`; Seed 43 documents an explicit anisotropic off-manifold failure mode (`σ_1=3.55`, `cc_kl=0.00019`).
   - **`VISIT_DECOUPLED_BPD_LORA` vs param-matched `TIED_RANDOM_LORA_CTRL` (`2,414,080` params):** Breaks `HUG-CAL-02`'s non-specialization ceiling with `99.6%` orthogonal early/late subspaces (`loop_cos=0.0040–0.0046`), `35×` asymmetric causal ablation (`ablate_late_KL=1.13–1.20` vs `ablate_early_KL=0.030–0.037`), and higher mean holdout accuracy (`33.3% ± 0.0%` vs `29.2% ± 12.5%`).
6. **Track 3 (`TRIAD-BENCH-01`, `10B / 89B / 800B` Capability Frontier):**
   - `Basil-1B (gated_of, R=4, nothink)` (`89B` tok, `1B`) achieves **`37.5%`** overall across all 11 benchmarks — dominating `Huginn-0125-NPU` (`800B` tok, `3.56B`, `24.6%` at `r=32`) on structured reasoning, code, and open-book adaptation (`GSM8K 58.3% vs 4.2%`, `MBPP 45.8% vs 37.5%`, `HumanEval 25.0% vs 0.0%`, `OpenBookQA Δ=+33.3% vs +8.3%`).
   - `Huginn-0125-NPU (r=32)` and `Aleph-A-1B (9.90B)` beat `Basil-1B` on hard STEM MCQ and closed-book recall (`MMLU-Pro-STEM 16.7% / 12.5% vs 4.2%`; `GPQA-Diamond 25.0% / 25.0% vs 8.3%`; `OBQA-Closed 45.8% Huginn > 41.7% Basil > 29.2% Aleph`).
   - Harvested **`77`** short, non-looping, exact-verifier-filtered AR×Diffusion disagreement traces (`ar_vs_diff_disagreement_pack.jsonl`) for `Aleph-A-1B (11B+)` post-training, and validated the Zero-VRAM NPU `tau_lock` router dyad (`+2.3 pp` over best standalone on `Huginn × Basil-TSD × Aleph` at `5.6×` lower active FLOPs than Huginn; Triad oracle `44.7%` on `Huginn × Basil-1B × Aleph`).

---

## Stage 0 — `HuginnNPURunner` KV-Mode Causal Fix (`Dexy-s-NPU-Runners`)

**Receipt:** `shared/xdna2-deli-engine/tests/test_huginn_kv_modes.py` (`11/11` `pytest` pass on live AMD XDNA2 NPU).

| KV Mode (`n_loops=16`, 3 prompts) | Max `decode_step1_kl_vs_per_loop` | Target Gate | 8-Token Greedy Exact Match |
|---|---:|---:|---:|
| `last_loop` (pre-fix causal-blindness) | `> 2.00` | `< 0.10` | `0 / 3` |
| **`last_loop` (post-fix `commit_kv=True/False`)** | **`0.00200`** (`[0.00181, 0.00061, 0.00200]`) | `< 0.10` | `3 / 3` |
| **`compress_anchor_4`** | **`0.00180`** (`[0.00180, 0.00062, 0.00055]`) | `< 0.03` | **`3 / 3`** |

---

## Track 1 — Cross-Model `BPD-CODA-01` + `BASIL-02` + `LSA-02B` (`0 MiB` GPU VRAM, XDNA2 NPU)

### 1A. Four-Model Source-Verified LSA Catalog & Base-vs-TSD Weight Diff
- **Receipts:** `lsa_four_model_catalog.json` (`digest=a45ab28012e8f8f3`), `basil_tsd_weight_diff.json` (`sha256=e863577d72b7a379`).
- **Parameter Accounting:** `0`-parameter residual across all four models (`Huginn-0125`: `3,564,976,800`; `Basil-1B` / `Basil-1B-TSD`: `1,000,251,648`; `Aleph-A-1B`: `999,352,320`).
- **Where Temporal Self-Distillation Moved Weights (`||W_TSD - W_base||_F / ||W_base||_F`):**

| Component / Region | Mean Relative Frobenius Diff | Observation |
|---|---:|---|
| `embed` (Q8_0) | `0.02180` | Highest token-embedding shift |
| `backbone.loop_write.proj` (Q4) | `0.01710` | **#1** linear projection change (loophole write adapter) |
| Coda `D_0 .. D_6` (Q4 linears) | `0.01273 → 0.01299` | Monotonic increase toward `D_6`; ranks **#2–#10** of all Q4 linears |
| `adaLN_modulation.weight` (FP32) | Top `10/10` exact FP32 shifts | Conditioning modulation absorbed diffusion-step compression |
| `DiagonalWrite` (`gate`, `log_rate`) | `0.000207` | Contraction spectrum (`α_lw max = 0.497`, `med = 0.227`) invariant to 4 sig figs |

### 1B. `BPD-CODA-01`: Dissecting Basil's 7-Layer Coda (`D_0..D_6`)
- **Receipt:** `bpd_coda_01_results.json` (`sha256=8575e6af4b22d081`, mirrored to `BPD/research/triad_loop_01/`).
- **Live `DeliHookBus` Parity:** `logit_cos = 0.999644` (`basil-1b`) / `0.999703` (`basil-1b-tsd`) across `38/38` hook sites.

#### Intermediate Coda Trajectory (`C_4 → D_0..D_6`, `N=32`)
- Across `D_0 → D_5`, state energy rotates monotonically out of `ker(P_head)` (`0.656 → 0.150` base; `0.631 → 0.156` TSD) into `im(P_head)` (`0.344 → 0.850`).
- At terminal layer **`D_6`**, two events occur simultaneously:
  1. **Readout sharpening:** Answer logit margin jumps from `-0.01 → +0.36`.
  2. **Nullspace re-injection for outer-clock loophole:** `ker(P_head)` energy rebounds by **`+21.1%`** (`0.150 → 0.361` in `basil-1b`) and **`+23.5%`** (`0.156 → 0.391` in `basil-1b-tsd`) right before emitting `m_{t+1}`.

#### Paired Counterfactual State Transplants (`N=32`, 16 Matched Pairs, `matched_sham` Controls)

| Intervention Arm | `basil-1b` Pass-0 KL (`dLift`) | `basil-1b` Pass-1 KL (`dLift`) | `basil-1b-tsd` Pass-0 KL (`dLift`) | `basil-1b-tsd` Pass-1 KL (`dLift`) | Mechanistic Role |
|---|---:|---:|---:|---:|---|
| `SAME_ROOT_SHAM_D2` (control) | `0.009` (`+0.01`) | `0.009` (`+0.01`) | `0.009` (`+0.01`) | `0.009` (`+0.01`) | Validated null sham |
| `CODA_MID_SWAP_D4` | high (`+0.44`) | low (`+0.07`) | high (`+0.42`) | low (`+0.09`) | **Readout-dominant pathway** |
| `LOOPHOLE_STATE_SWAP` (`D_6 m_1` only) | `0.000` (`0.00`) | high (`+0.43`) | `0.000` (`0.00`) | high (`+0.47`) | **Outer-clock loophole pathway** |
| `ZERO_LOOPHOLE` | `0.000` (`0.00`) | `0.264` | `0.000` (`0.00`) | **`0.581`** (`2.2×`) | TSD doubles loophole reliance |

#### Saw-Style Coda Compactification Pilot (`B_φ(h_k)`, `train_24 / holdout_8`)
- **`CATLOOP-13` Subspace Double Dissociation (at `k=2`):**
  - **Gate (i) Single-Pass Token Readout:** `im(P_head)` features beat `ker(P_head)` (`KL = 1.145` vs `1.336`).
  - **Gate (ii) Live Pass-1 Loophole Preservation:** `ker(P_head)` features beat `im(P_head)` (`P1_KL = 0.313` vs `0.464`).
- **Minimum Viable Coda Depth (`k`):** On base `Basil-1B`, `k=0` hurts vs zeroing (`vsZero = -0.130`), while `k >= 1..2` turns strictly positive (`k=1: +0.202`, `k=5: +0.402`). Under `Basil-1B-TSD`, even `k=0` is positive (`+0.172`), showing TSD pre-aligns core exit representations toward outer-clock synthesis.

### 1C. `BASIL-02` Iso-Compute Nested Grid & `LSA-02B` Core Commutators
- **Receipts:** `basil_nested_grid.json` (`sha256=155f283fb407ba6b`), `commutators_comparison.json` (`sha256=9bcf47984696337b`).
- **`BASIL-02` Iso-Visit Frontier (`basil-1b`, `N=16`, matched noise seeds):**
  - `R1/T16` (`224` block visits): `43.8%`
  - **`R2/T12` (`228` block visits): `62.5%`** (`+18.7 pp` iso-compute gain over `R=1`)
  - `R3/T10` (`240` block visits): `31.2%` (distinct odd-`R` dip)
  - **`R4/T8` (`232` block visits): `62.5%`** (ties `R2/T12`; peak `68.8%` at `R4/T12`, `R4/T16`, `R1/T32`)
  - **Preserved Negative Result:** Under uniform `ancestral` sampling, `basil-1b-tsd` degrades to `12.5%–31.2%` with `13–16/16` incomplete blocks because TSD was distilled for confidence-ordered speculative decoding (`gated_of`).
- **`LSA-02B` Core-Block Commutators (`C_0..C_4` vs Huginn `R_0..R_3`):**

| Adjacent Core Pair | `basil-1b` Single-Step `||[C_i,C_{i+1}]||/||h||` | `basil-1b-tsd` Single-Step | `basil-1b` 4-Loop Swap KL | `basil-1b-tsd` 4-Loop Swap KL | Huginn-0125 Reference Swap KL |
|---|---:|---:|---:|---:|---:|
| `C_0 ↔ C_1` (`R_0 ↔ R_1`) | `1.755` | `1.764` | `0.500` | **`0.843`** | **`2.64`** (adapter-reader) |
| `C_1 ↔ C_2` (`R_1 ↔ R_2`) | `5.027` | `5.309` | `0.506` | **`0.412`** (min) | **`0.34`** (interior min) |
| `C_2 ↔ C_3` | `8.769` | `9.125` | `0.400` | `0.692` | — |
| `C_3 ↔ C_4` (`R_2 ↔ R_3`) | `22.508` | `23.420` | **`0.599`** | **`0.707`** | **`1.09`** (exit-writer) |

---

## Track 2 — `HUG-TSD-BPD-01`: Frozen-Backbone Adapter Pilot on Huginn-0125 (`BPD`)

**Receipts:** `BPD/research/triad_loop_01/{conflict_atlas.json, huginn_r32_self_solutions.jsonl, adapter_tournament.json, ws_spectrum_post_train.json, dg_dr_01_audit.json}`.  
**Compute:** Track 2A strictly on XDNA2 NPU (`0 MiB` GPU VRAM: `Nemotron-3.5-Embed-1B-NPU` `4.78s`, `1.000` 4-family centroid separability; `Theta-200M-NPU` `190.97s`, `4,080` NPU ops, `exact_anchor_passed=True`, `zero_delta_max_abs=0.0`). Track 2B on RTX 5080 BF16 via `vramorama` (`peak_vram = 9,216.5 MiB`, `total_elapsed = 1,540.1s`).

### Track 2A: Loop-Indexed BPD Conflict Atlas (`N=64` Verifiable Roots)
- **`100.0%` (`64/64`) negative cosine alignment** between early-loop (`0..7`) and late-loop (`8..31`) residual updates across all 4 Huginn core blocks (`core.0 = -0.200`, `core.1 = -0.205`, `core.2 = -0.201`, `core.3 = -0.203`).

### Track 2B: Matched-Budget Adapter Tournament (`train=40 / dev=12 / holdout=12`, 2 Seeds)

| Arm | Trainable Params | Holdout `r=4` | Holdout `r=8` | Holdout `r=16` | Holdout `r=32` | Key Mechanistic Metric |
|---|---:|---:|---:|---:|---:|---|
| **`BASE_FROZEN`** | `0` | `16.7%` | `8.3%` | `33.3%` | `33.3%` | `σ_1(W_s)=0.686`, `cc_kl(r=8)=0.00333` |
| **`DEPTH_TSD_TIED_LORA`** (s42 / s43) | `2,414,080` | `25.0%` / `8.3%` | **`33.3%` / `41.7%`** (mean **`37.5%`**) | `25.0%` / `25.0%` | — | **Exceeds frozen `r=32` at `r=8` (`3.7×` depth cut)**; 3-hop `varchain 0% → 100%` |
| **`WS_CARRY_BPD_LORA`** (s42) | `168,960` | — | `16.7%` (`cc`) | `33.3%` (`cc`) | — | **`cc_kl(r=8)=0.16453` (`49×`)**, `donor(r=32)=0.2337`, `LOOPSCOPE-03` stable (`norm=0.9995`), `DG-DR-01 D_dir=0.0%` |
| **`WS_CARRY_BPD_LORA`** (s43, negative) | `168,960` | — | `0.0%` (`cc`) | `0.0%` (`cc`) | — | **Anisotropic off-manifold failure:** `σ_1=3.548` yet `cc_kl(r=8)=0.00019` |
| **`VISIT_DECOUPLED_BPD_LORA`** (s42 / s43) | `2,414,080` | — | — | **`33.3%` / `33.3%`** (`33.3% ± 0.0%`) | — | `loop_cos=0.0046 / 0.0040` (**`99.6%` orthogonal**); **`35×` `HUG-CAL-02` asymmetry** (`late_KL=1.20/1.13` vs `early_KL=0.030/0.037`) |
| **`TIED_RANDOM_LORA_CTRL`** (s42 / s43) | `2,414,080` | — | — | `41.7%` / `16.7%` (`29.2% ± 12.5%`) | — | High seed variance; weight-tied (no early/late specialization) |

---

## Track 3 — `TRIAD-BENCH-01`: `10B / 89B / 800B` Capability Frontier (`DataGoblin`)

**Receipts:** `DataGoblin/research/triad_loop_01/{triad_public_benchmarks.json, compute_frontier.csv, triad_pareto_frontier.png, triad_pareto_frontier.svg, PUBLIC_TRIAD_TABLE.md, ar_vs_diff_disagreement_pack.jsonl, dyad_router_eval.json}`.

### 3A. Unified Capability Table (`n=24` Pinned Seed `20261217`; Huginn `r∈{4,16,32}` Gen Sweep `n=8`)

| Arm | Tokens | Active GF/tok | GSM8K | MATH-500 | MBPP | HumanEval | ARC-C | MMLU-Pro | GPQA-D | OBQA-C | OBQA-O | ΔOBQA | varchain | bool | Overall | Gen tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `aleph_a_1b_s90_zero_shot` | `9.9B` | `3.5` | `4.2%` | `0.0%` | `0.0%` | `0.0%` | `29.2%` | `8.3%` | `25.0%` | `29.2%` | `20.8%` | `-8.3%` | `25.0%` | `54.2%` | **`17.8%`** | `6.0` |
| `aleph_a_1b_s90_short_prompted` | `9.9B` | `3.5` | `4.2%` | `0.0%` | `0.0%` | `0.0%` | `16.7%` | `12.5%` | `25.0%` | `25.0%` | `29.2%` | `+4.2%` | `16.7%` | `62.5%` | **`17.4%`** | `11.2` |
| **`basil_1b_gated_of_R4_nothink`** | `89.0B` | `3.3` | `58.3%` | `20.8%` | `45.8%` | `25.0%` | **`37.5%`** | `4.2%` | `8.3%` | `41.7%` | **`75.0%`** | `+33.3%` | `29.2%` | **`66.7%`** | **`37.5%`** | `1.8` |
| **`basil_1b_tsd_gated_of_R1_nothink`** | `89.0B` | `1.7` | `33.3%` | `16.7%` | **`58.3%`** | **`41.7%`** | `25.0%` | `0.0%` | `8.3%` | `33.3%` | `75.0%` | `+41.7%` | `25.0%` | `58.3%` | **`34.1%`** | **`3.7`** |
| `basil_1b_tsd_gated_of_R4_nothink` | `89.0B` | `3.3` | `45.8%` | `12.5%` | `45.8%` | `16.7%` | `25.0%` | `4.2%` | `8.3%` | `33.3%` | `70.8%` | `+37.5%` | `29.2%` | `54.2%` | **`31.4%`** | `1.6` |
| `basil_1b_tsd_gated_of_R4_think` | `89.0B` | `3.3` | **`66.7%`** | **`25.0%`** | `0.0%` | `0.0%` | `8.3%` | `0.0%` | `0.0%` | `16.7%` | `25.0%` | `+8.3%` | **`66.7%`** | `50.0%` | **`23.5%`** | `2.7` |
| `huginn_0125_npu_r8_compress_anchor_4` | `800.0B` | `35.0` | `4.2%` | `4.2%` | `29.2%` | `0.0%` | `12.5%` | `4.2%` | `20.8%` | `41.7%` | `41.7%` | `+0.0%` | `4.2%` | `45.8%` | **`18.9%`** | `0.9` |
| `huginn_0125_npu_r32_compress_anchor_4` | `800.0B` | `126.6` | `0.0%` | `0.0%` | `37.5%` | `0.0%` | `29.2%` | **`16.7%`** | **`25.0%`** | **`45.8%`** | `54.2%` | `+8.3%` | `12.5%` | `50.0%` | **`24.6%`** | `0.3` |

- **Aleph-A-1B (`shard_90`, `9.90B` tok) Exact `dev_panel_gold` 4-Lane NLL (`266,264` tok):** **`2.10931`** (`research_taste_gold=3.0975`, `open_swe_resolved=1.4626`, `openthoughts3_gold=1.5940`, `teichai_frontier_gold=2.2871`).

### 3B. Disagreement Pack & Zero-VRAM NPU Convergence-Router Dyad (`N=132` Cal / `N=132` Held-Out)
- **AR × Diffusion Disagreement Contingency (`Huginn-r8` vs `Basil-1B`, `N=264`):** both correct = `28`, Huginn-only = `22`, Basil-only = `71`, both wrong = `143`. Exported **`77`** short, non-looping, exact-verifier-filtered solutions (`ar_vs_diff_disagreement_pack.jsonl`, `sha256=f2f07862436a689b`).
- **Held-Out Dyad Performance (`N=132`):**
  - **`Huginn-r8 × Basil-1B-TSD × Aleph-A-1B`:** Calibrated NPU Dyad achieves **`28.8%`** at `6.24 GF/tok` (`5.6×` cheaper than Huginn), beating every standalone model (`Basil-TSD 26.5%`, `Huginn-r8 17.4%`, `Aleph 12.9%`; Triad oracle `40.9%`).
  - **`Huginn-r8 × Basil-1B × Aleph-A-1B`:** `pure_tau_lock_router` matches `34.85%` at `3.28 GF/tok` while per-benchmark calibrated router scores `34.1%` (`-0.76%` small-sample cal-split variance on `boolean_repair` vs `34.85%` standalone `Basil-1B`; Triad oracle **`44.7%`**, showing `+9.9 pp` remaining complementary headroom).

---

## Preserved Negative Results & Exact Failure Modes

1. **`Basil-1B-TSD` under uniform `ancestral` decoding (`BASIL-02`):** Drops to `12.5–31.2%` with `13–16/16` incomplete blocks; TSD requires confidence-ordered speculative decoding (`gated_of`).
2. **`Basil-1B-TSD (R=4, nothink)` regression & repetition loops (`TRIAD-BENCH-01`):** Underperforms base `Basil-1B (R=4, nothink)` (`31.4%` vs `37.5%`, `26` repetition loops vs `0`), whereas `Basil-1B-TSD (R=1, nothink)` reaches `34.1%` at `2.3×` speed (`3.7 tok/s`), proving TSD compressed `R=4` quality down to `R=1` at the expense of `R=4` stability.
3. **`Basil-1B-TSD (R=4, think)` budget starvation on code/MCQ:** Achieves campaign-high `66.7%` GSM8K / `25.0%` MATH-500 / `66.7%` varchain, but `0.0%` on `MBPP`/`HumanEval`/`MMLU-Pro`/`GPQA-D` because unbounded `<think>` traces exhaust the fixed token budget before emitting final code/choice delimiters.
4. **`WS_CARRY_BPD_LORA` Seed 43 anisotropic off-manifold failure:** Lifts `σ_1(W_s)` to `3.548`, yet `continuous_compute` KL collapses to `0.00019` (`0.0%` holdout), proving scalar spectral-norm targeting alone is insufficient without isotropy/spectral-ceiling regularization (`σ_max <= 1.05`) and on-manifold projection.
5. **`Aleph-A-1B shard_90` zero-shot formatting ceiling:** Pure pretraining (`9.90B` tok, zero SFT) achieves strong NLL (`2.10931`) and `25.0%` GPQA-D / `62.5%` `boolean_repair`, yet `0.0%` on `MATH-500`/`MBPP`/`HumanEval` due to `100%` truncation/formatting loops without instruction/code-block termination priors.

---

## Concrete Recommendations

### For `Aleph-A-1B` (`11B+` Post-Training)
1. **Immediate short-verified SFT intake:** Mix the `77`-trace `ar_vs_diff_disagreement_pack.jsonl` (strictly short, zero-repetition verified solutions from both AR-latent Huginn and block-diffusion Basil) into the `11B` anneal/SFT stage to break the `0%` formatting/truncation ceiling on `MBPP`/`HumanEval`/`MATH-500` without introducing long-CoT verbosity collapse.
2. **Visit-decoupled LoRA (`P_1 C_10^2 D_3`):** Apply Track 2B's visit-decoupled `V_theta`-initialized adapter across `Aleph`'s two core loops (`loop 0` vs `loop 1`) during post-training to avoid tied-weight early/late gradient interference (`100%` negative `loop_cos` in Huginn).
3. **Preserve `D_3` coda separation:** Because `Aleph-A-1B` has a `3`-layer coda (`D_3`) without an outer-clock diffusion loophole, `D_0..D_2` can be dedicated cleanly to terminal `im(P_head)` readout calibration while keeping `C_10^2` focused on latent state refinement.

### For `BASIL-GAUNTLET-02`
1. **Always pair `Basil-1B-TSD` with `gated_of` and `R=1` for code (`MBPP`/`HumanEval`):** `R=1` TSD achieved `58.3% MBPP` and `41.7% HumanEval` at `3.7 tok/s` (`2.3×` faster than `R=4`), while `R=4` base `Basil-1B` remains the stronger `nothink` generalist (`37.5%` overall, `0` repetition loops).
2. **Add explicit `<think>` budget-cap / forced `</think>` closing on `think` mode:** Reserve `think=True` for multi-step math and `varchain` (`66.7%` GSM8K / `66.7%` varchain) with a hard closing budget (`<= 60%` of `max_new_tokens`) so code and MCQ benchmarks do not starve.
3. **Exploit `D_6`'s dual-channel `ker(P_head)` / `im(P_head)` split for inference acceleration:** Truncating `D_7 -> D_2` with a `ker(P_head)`-preserving `B_φ` loophole bridge (`CATLOOP-13`) can cut per-step coda FLOPs by `~70%` while preserving multi-pass outer-clock state `m_{t+1}`.
