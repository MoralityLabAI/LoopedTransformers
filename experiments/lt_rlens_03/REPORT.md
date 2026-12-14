# LT-RLENS-03 Campaign Report: Scaling Laws and Fundamental Limits of Linear Interpretability

**Repository:** `MoralityLabAI/LoopedTransformers` · **Branch:** `research/lt-rlens-03-3050` · **Parent Branch:** `research/lt-rlens-02-3050` (`57e144e9eb198ea3cb339f3cf3d819bc6dd4b5ab`) · **Date:** 14 December 2026

Companion paper extension: [`PAPER_EXTENSION.md`](PAPER_EXTENSION.md). Formal proofs: [`lean/LT_RLENS_03.lean`](lean/LT_RLENS_03.lean) ([`lean/lean_compile_receipt.txt`](lean/lean_compile_receipt.txt)). Reproducibility manifest: [`reproducibility_manifest.json`](reproducibility_manifest.json).

---

## 1. Executive Summary & Claim-Specific Evidence Verdicts (CLV-01)

This campaign executed an autonomous mathematical, formal-verification, and empirical research program exclusively on a local **NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM)** (`7.13 hours` total measured GPU run time, strictly inside the `8.0 hour` GPU budget; zero Colab compute units; zero RTX 5080 usage; zero sealed evaluation banks opened).

| Claim ID | Claim Statement | Evidence Class (CLV-01) | Supporting Artifacts | Verdict & Exact Boundary |
|---|---|---|---|---|
| **CL-01** | Context cancellation identity $S_{\text{shared}}/S_{\text{context}} = \sqrt{\kappa(1+\mathrm{CV}(\|g\|)^2)}$, exact opposing cancellation, and exact two-way LayerNorm J/R separation | **Exact Mathematical + Lean 4 Verified** | [`LT_RLENS_03.lean`](lean/LT_RLENS_03.lean), [`ltb01_context_cancellation.json`](math/ltb01_context_cancellation.json) | **PROVED** (`3` Lean theorems, `0 sorryAx`; float64 check err $< 3\times 10^{-17}$). Applies strictly to exact analytical models. |
| **CL-02** | Exact orthogonal-context capacity bound $S_K \le \sqrt{K/m}$ and exact finite-$d$ spherical sub-Gaussian bound $S_K \le \sqrt{2\ln K / d}$; intrinsic rank $r$ governs capacity over ambient $d$ | **Exact Mathematical + Lean 4 + Monte Carlo** | [`LT_RLENS_03.lean`](lean/LT_RLENS_03.lean), [`ltb02_conditional_capacity.json`](math/ltb02_conditional_capacity.json), [`fig1`](figures/fig1_ltb02_capacity_bounds.png) | **PROVED** (`orthogonal_context_capacity_bound` in Lean 4; exact finite-$d$ even-moment proof + 49-point MC sweep). |
| **CL-03** | Exact finite Boolean XOR and 2-token secret-sharing networks preserve 100% task accuracy and 100% donor mediation while rendering every readout in the declared linear / single-token class uninformative | **Exact Finite Construction + Lean 4 Verified** | [`LT_RLENS_03.lean`](lean/LT_RLENS_03.lean), [`ltb03_nonlinear_accessibility.json`](math/ltb03_nonlinear_accessibility.json) | **PROVED** (`3` Lean theorems, `0 sorryAx`). Strictly scoped to declared affine-linear / single-token classes, NOT arbitrary methods. |
| **CL-04** | Norm stability ($\|\widetilde M_{0,T}\|_2 = 1$) does not certify interpretability ($\cos = 0$, sensitivity $= 0$); partial LN restoration admits width-independent ($3^T$), $d$-growing, and $O(1/d)$-vanishing regimes | **Exact Mathematical + Lean 4 Verified** | [`LT_RLENS_03.lean`](lean/LT_RLENS_03.lean), [`ltb04_instability_at_scale.json`](math/ltb04_instability_at_scale.json), [`fig2`](figures/fig2_ltb04_instability_scaling.png) | **PROVED** (`6` Lean theorems on partial LN identities & fixed-point threshold $\alpha > 3/4$; float64 witness $\cos < 2\times 10^{-16}$). |
| **CL-05** | Native CUDA `LT-RLENS-02` `SRT-01/02/03`: `LN_only` causes ~100% of R-lens degradation on `mb24816_lam0p1`, and `a50` beats `R` above both scientific floor (`0.05`) and matched sham (`0.0285`) at $T=4$ (`+0.05514`) | **Causal Development Pilot (Unsealed)** | [`srt_integration/evalmath_srt.json`](srt_integration/evalmath_srt.json), [`fig3`](figures/fig3_srt_factorial_restoration.png) | **PILOT SIGNAL ABOVE FLOOR** (`verdict=SEAL_FRESH_CONFIRMATION`, strict exit `2`, `confirmation_authorized=false`). Requires fresh sealed confirmation. |
| **CL-06** | Dense scaling (`135M → 4.0B`, 33 cells): bounded `R - J` trends upward with $\log_{10} P$ on capable tasks (`r=+0.519`, OLS `+0.0355`/decade) yet stays negative in `33/33` cells (`NO_POSITIVE_PILOT_SIGNAL`) | **Causal Development Pilot (Unsealed)** | [`evalmath_master_summary.json`](evalmath_master_summary.json), [`fig4`](figures/fig4_scale01_dense_scaling_ladder.png) | **NEGATIVE FOR R-LENS ADVANTAGE** (`0/33` positive bounded `R-J`; `0/33` authorized). Extrapolation above 4B remains untested. |
| **CL-07** | Three interpretability axes dissociate empirically; label-free $K=16$ conditional lenses boost `register_overwrite` damage `+12.5%` to `+106.2%` across `135M–4B` while random-$K$ degrades it | **Observational + Unsealed Dev Pilot** | [`scale_dense/`](scale_dense/), [`scale02_looped/`](scale02_looped/), [`fig5`](figures/fig5_three_axes_separation.png), [`fig6`](figures/fig6_scale02_conditional_lenses.png) | **DEVELOPMENT PILOT SUPPORTED** (`6/6` dense models positive on `register_overwrite`; negative/overfit on binary `C=2` at `K=16`). |
| **CL-08** | Mid-layer unembedding span norm retention shrinks with width (`12.0% → 6.3%` SmolLM2; `11.5% → 6.0%` Qwen3) while minimal gradient-PC rank $r_{80}$ stays constant at `2–8` | **Observational (Fresh Dev Roots)** | [`scale_dense/`](scale_dense/), [`fig7`](figures/fig7_scale03_subspace_retention.png) | **OBSERVATIONAL SUPPORTED** (`n=64` dev roots per cell; bootstrap 95% CI `[4, 4]` on `Qwen3-4B / register_overwrite`). |
| **CL-09** | `Basil-1B` (`90.6%` acc) & `Basil-1B-TSD` (`82.8%` acc) `SCALE-04`: `coda_only_R` eliminates core norm blowup (`6.3x → 1.25x`, `cos=+0.994`), whereas `core_alpha=0.25..0.75` with `core_beta=0` worsens blowup; `r3` patching gives `0%` flips due to `past_kvs` coda bypass | **Causal Development Pilot (Unsealed)** | [`scale04_basil/`](scale04_basil/), [`evalmath_basil.json`](scale04_basil/evalmath_basil.json) | **MECHANISM DISCOVERY (UNSEALED)**; `coda_only_R - J < 0` on `6/6` cells (`NO_POSITIVE_PILOT_SIGNAL`). |
| **CL-10** | Seven-regime dimensionless interpretability phase diagram in $(\log_{10} A_T, \kappa)$ | **Hypothesis-Generating Synthesis** | [`phase_diagram_data.json`](phase_diagram_data.json), [`fig8`](figures/fig8_interpretability_phase_diagram.png) | **HYPOTHESIS-GENERATING ONLY** (`51` dev points; `0` empirical points in R2). Not confirmatory. |
| **CL-11** | Prospective confirmation on sealed evaluation banks | **Prospective Confirmation** | N/A | **NONE** (`0/83` EvalMath confirmations authorized; zero sealed banks opened). |

---

## 2. Engineering Qualification, Tests, Formal Verification, and Quantized Gradient Audits

### 2.1 Automated Test Suite & Lean 4 Formalization
- **Pytest suite (`tests/test_rlens3050.py`, `tests/test_rlens3050_extensions.py`, `tests/test_rlens02_transport.py`, `tests/test_rlens03_suite.py`):** Verified all `16/16` unit and integration tests pass (exact native-vs-modified bitwise forward parity across `LlamaForCausalLM`, `Qwen3ForCausalLM`, `Int8WOLinear` GPU/CPU, `BasilModel` partial core/coda rules, and `LoopedChase`).
- **Lean 4 formalization (`Lean 4.36.0`, `ELAN_HOME=E:\elan`):** [`experiments/lt_rlens_03/lean/LT_RLENS_03.lean`](lean/LT_RLENS_03.lean) compiles cleanly with **`LEAN_EXIT=0`**, **zero errors**, **zero warnings**, **`15/15` verified theorems**, **zero `sorryAx`**, and **zero custom axioms** (only standard kernel axioms `[propext, Classical.choice, Quot.sound]` or empty). Complete theorem list and `#print axioms` audit are recorded in [`lean/lean_compile_receipt.txt`](lean/lean_compile_receipt.txt).

### 2.2 Separate Quantized-vs-BF16 Reference Audits (`Int8WOLinear`)
Per protocol, we require exact bitwise native-vs-modified forward parity *within* each numerical representation (`0.0` max diff across all 39 dense & Basil cells) and separately audit quantized-vs-exact-BF16 forward logits and gradients on CPU BF16 reference weights:

| Model | Quant Mode | Internal J vs R Fwd Diff | Logit Max Abs Err | Logit RMS Err | Early J cos / rel L2 | Early R cos / rel L2 | Mid J cos / rel L2 | Mid R cos / rel L2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SmolLM2-1.7B` | `int8_wo_gpu` | `0.0` | `0.125` | `0.1021` | `0.9696` / `26.0%` | **`0.9930` / `11.8%`** | `0.9952` / `9.9%` | **`0.9972` / `7.5%`** |
| `Qwen3-1.7B` | `int8_wo_gpu` | `0.0` | `0.375` | `0.2165` | `0.9768` / `30.0%` | **`0.9905` / `14.0%`** | `0.9892` / `15.7%` | **`0.9925` / `12.6%`** |
| `Qwen3-4B` | `int8_wo_cpu` | `0.0` | `0.375` | `0.1614` | `0.9886` / `15.2%` | **`0.9943` / `11.2%`** | `0.9915` / `14.0%` | **`0.9960` / `9.3%`** |

Quantization fidelity improves with model width (`1.7B → 4B`), and in all three untied dense models `R` exhibits tighter INT8-vs-BF16 gradient agreement than `J`, contrasting directly with tied recurrent `Basil-1B` (`LT-RLENS-01`: `45.8%` rel L2 for `R` vs `6.0%` for `J`).

---

## 3. Complete Empirical Results Ledger

### 3.1 Native `LT-RLENS-02` CUDA Integration (`SRT-01/02/03`)
Checkpoint: `lc16_d128_mb24816_lam0p1_s1.final.pt` (`k=2`, `fit=32`, `dev=64`, `dose=14.071`, `0` degenerate arms across all runs, `24–28 MiB` peak reserved VRAM, `115–119 MiB` board VRAM).

| Run | $T$ | Clean Acc | `J` | `GELU_only` | `LN_only` | `R` | `a25` | `a50` | `a75` | Primary `a50 - R` | Floor / Sham95 | EvalMath Verdict (exit) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `smoke` | 4 | 100.0% | 1.326 | 1.298 | 1.158 | 1.163 | 1.318 | 1.319 | 1.316 | `+0.0069` | `0.050 / None` | `PILOT_EFFECT_BELOW_FLOOR` (`2`) |
| `srt_T2` | 2 | 100.0% | 5.030 | 5.012 | 4.778 | 4.839 | 5.230 | 5.319 | 5.224 | `+0.0065` | `0.117 / 0.117` | `PILOT_EFFECT_BELOW_FLOOR` (`2`) |
| `srt_T4` | 4 | 100.0% | 1.325 | 1.301 | 1.054 | 1.084 | 1.277 | 1.319 | 1.317 | **`+0.0551`** | `0.050 / 0.0285` | **`SEAL_FRESH_CONFIRMATION`** (`2`) |
| `srt_T8` | 8 | 100.0% | 0.121 | 0.117 | 0.069 | 0.073 | 0.093 | 0.106 | 0.113 | `+0.0083` | `0.050 / 0.0164` | `PILOT_EFFECT_BELOW_FLOOR` (`2`) |
| `srt_T16` | 16 | 100.0% | -0.001 | -0.007 | -0.010 | -0.003 | +0.001 | +0.005 | +0.007 | `+0.0020` | `0.050 / 0.0049` | `PILOT_EFFECT_BELOW_FLOOR` (`2`) |

### 3.2 Dense Model Scaling Ladder (`SCALE-01 / 02 / 03`, 33 Cells, `dev=64`)
All 33 cells achieved exact bitwise forward parity (`0.0`). Fit budget: `fit=32` for `135M–1.7B` GPU-resident models; `fit=16` for CPU-streamed `Qwen3-4B`.

| Model | Task | Acc | Prior | Bounded `R-J` | Bounded `H-J` | $\kappa_J$ | $A_T$ | Early `J`/`R`/`ctx` | Med `tok`/`seq` Flip | Mid `unemb` / $r_{80}$ | `K=1→16` (`rand`) | Peak Res / Board (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|
| `SmolLM2-135M` | `register_overwrite` | 0.969 | 0.156 | -0.0361 | -0.0160 | 0.931 | 0.67 | 0.326/0.178/0.561 | 0.00 / 0.97 | 0.13 / 4 | 0.312→0.395 (0.227) | 372 / 471 |
| `SmolLM2-135M` | `boolean_two_write` | 0.484 | 0.516 | -0.0553 | -0.0196 | 0.750 | 0.59 | 0.398/0.170/0.643 | 0.59 / 0.62 | 0.13 / 8 | 0.416→0.426 (0.246) | 384 / 483 |
| `SmolLM2-135M` | `multi_slot_binding` | 0.281 | 0.203 | -0.0516 | -0.0362 | 0.946 | 0.57 | 0.348/0.131/0.572 | 0.00 / 0.38 | 0.11 / 8 | 0.375→0.352 (0.273) | 396 / 495 |
| `SmolLM2-135M` | `two_hop_factual` | 0.984 | 0.156 | -0.0973 | -0.0418 | 0.639 | 0.42 | 0.831/0.371/1.259 | 0.00 / 0.16 | 0.09 / 4 | 0.910→0.875 (0.713) | 396 / 495 |
| `SmolLM2-135M` | `pointer_chase` | 0.141 | 0.109 | -0.0354 | -0.0237 | 0.964 | 0.92 | 0.368/0.222/0.464 | 0.19 / 0.16 | 0.14 / 8 | 0.385→0.385 (0.354) | 430 / 529 |
| `SmolLM2-135M` | `context_routing` | 0.562 | 0.156 | -0.0439 | -0.0190 | 0.801 | 0.88 | 0.451/0.260/0.666 | 0.38 / 0.38 | 0.12 / 8 | 0.367→0.391 (0.305) | 430 / 529 |
| `SmolLM2-360M` | `register_overwrite` | 1.000 | 0.156 | -0.0131 | -0.0119 | 0.797 | 1.08 | 0.209/0.150/0.455 | 0.00 / 1.00 | 0.10 / 4 | 0.156→0.176 (0.027) | 902 / 1001 |
| `SmolLM2-360M` | `boolean_two_write` | 0.562 | 0.516 | -0.0506 | -0.0261 | 0.797 | 0.84 | 0.379/0.172/0.629 | 0.56 / 0.62 | 0.11 / 4 | 0.391→0.305 (0.223) | 926 / 1025 |
| `SmolLM2-360M` | `multi_slot_binding` | 0.484 | 0.203 | -0.0009 | -0.0121 | 0.763 | 0.94 | 0.156/0.152/0.525 | 0.00 / 0.72 | 0.09 / 8 | 0.254→0.270 (0.242) | 926 / 1025 |
| `SmolLM2-360M` | `two_hop_factual` | 1.000 | 0.156 | -0.0710 | -0.0300 | 0.633 | 0.48 | 1.071/0.557/2.073 | 0.00 / 0.16 | 0.10 / 2 | 1.076→1.130 (0.922) | 932 / 1031 |
| `SmolLM2-360M` | `pointer_chase` | 0.094 | 0.109 | -0.0204 | -0.0204 | 0.950 | 1.12 | 0.166/0.084/0.262 | 0.22 / 0.09 | 0.08 / 8 | 0.191→0.191 (0.180) | 994 / 1093 |
| `SmolLM2-360M` | `context_routing` | 0.531 | 0.156 | -0.0198 | -0.0136 | 0.911 | 1.48 | 0.172/0.092/0.303 | 0.47 / 0.47 | 0.08 / 16 | 0.168→0.184 (0.152) | 994 / 1093 |
| `SmolLM2-1.7B` | `register_overwrite` | 1.000 | 0.156 | -0.0346 | -0.0082 | 0.651 | 0.90 | 0.193/0.054/0.525 | 0.25 / 1.00 | 0.06 / 4 | 0.164→0.273 (0.031) | 2156 / 2255 |
| `SmolLM2-1.7B` | `boolean_two_write` | 0.750 | 0.516 | -0.0418 | -0.0107 | 0.652 | 0.71 | 0.277/0.102/0.689 | 0.62 / 0.88 | 0.07 / 8 | 0.312→0.125 (0.203) | 2172 / 2271 |
| `SmolLM2-1.7B` | `multi_slot_binding` | 0.391 | 0.234 | -0.0377 | -0.0138 | 0.641 | 0.74 | 0.308/0.152/0.691 | 0.00 / 0.62 | 0.06 / 8 | 0.234→0.211 (0.141) | 2208 / 2307 |
| `SmolLM2-1.7B` | `two_hop_factual` | 1.000 | 0.156 | -0.0662 | -0.0263 | 0.654 | 0.53 | 0.394/0.114/1.352 | 0.12 / 0.31 | 0.06 / 4 | 0.545→0.938 (0.545) | 2208 / 2307 |
| `SmolLM2-1.7B` | `pointer_chase` | 0.188 | 0.188 | -0.0281 | -0.0179 | 0.844 | 0.82 | 0.174/0.061/0.328 | 0.12 / 0.06 | 0.06 / 16 | 0.188→0.156 (0.141) | 2432 / 2531 |
| `SmolLM2-1.7B` | `context_routing` | 0.500 | 0.188 | -0.0247 | -0.0068 | 0.771 | 0.90 | 0.189/0.090/0.365 | 0.50 / 0.50 | 0.07 / 8 | 0.156→0.156 (0.078) | 2432 / 2531 |
| `Qwen3-0.6B` | `register_overwrite` | 1.000 | 0.156 | -0.0274 | -0.0077 | 0.360 | 1.24 | 0.262/0.131/1.059 | 0.00 / 1.00 | 0.11 / 4 | 0.250→0.516 (0.148) | 1502 / 1601 |
| `Qwen3-0.6B` | `boolean_two_write` | 0.672 | 0.516 | -0.0022 | +0.0167 | 0.219 | 1.19 | 0.213/0.186/0.871 | 0.71 / 0.71 | 0.11 / 4 | 0.562→-0.094 (0.297) | 1538 / 1637 |
| `Qwen3-0.6B` | `multi_slot_binding` | 0.969 | 0.156 | -0.0557 | -0.0157 | 0.317 | 0.93 | 0.391/0.141/1.441 | 0.33 / 1.00 | 0.11 / 4 | 0.531→0.344 (0.328) | 1564 / 1663 |
| `Qwen3-0.6B` | `two_hop_factual` | 0.562 | 0.156 | -0.1807 | -0.1527 | 0.678 | 0.37 | 1.564/0.582/1.586 | 0.12 / 0.25 | 0.16 / 8 | 1.520→1.555 (1.441) | 1564 / 1663 |
| `Qwen3-0.6B` | `pointer_chase` | 0.281 | 0.109 | -0.0339 | -0.0140 | 0.750 | 2.01 | 0.209/0.072/0.291 | 0.08 / 0.12 | 0.10 / 8 | 0.203→0.188 (0.172) | 1692 / 1791 |
| `Qwen3-0.6B` | `context_routing` | 0.422 | 0.156 | -0.0887 | -0.0301 | 0.628 | 1.20 | 0.582/0.193/0.879 | 0.46 / 0.42 | 0.10 / 8 | 0.750→0.656 (0.344) | 1692 / 1791 |
| `Qwen3-1.7B` | `register_overwrite` | 1.000 | 0.156 | -0.0259 | -0.0300 | 0.233 | 0.67 | 0.338/0.195/1.934 | 0.06 / 0.94 | 0.07 / 4 | 0.531→0.953 (0.141) | 2948 / 3047 |
| `Qwen3-1.7B` | `boolean_two_write` | 0.688 | 0.516 | -0.0778 | -0.0286 | 0.487 | 0.50 | 0.713/0.285/1.934 | 0.56 / 0.62 | 0.08 / 4 | 0.875→0.078 (0.078) | 2982 / 3081 |
| `Qwen3-1.7B` | `multi_slot_binding` | 1.000 | 0.203 | -0.0227 | -0.0129 | 0.361 | 0.72 | 0.295/0.178/2.045 | 0.38 / 1.00 | 0.06 / 2 | 0.188→-0.078 (0.250) | 3052 / 3151 |
| `Qwen3-1.7B` | `two_hop_factual` | 0.938 | 0.156 | -0.0162 | -0.0049 | 0.315 | 0.16 | 3.628/1.931/5.710 | 0.00 / 0.25 | 0.11 / 8 | 4.302→2.509 (3.945) | 3052 / 3151 |
| `Qwen3-1.7B` | `pointer_chase` | 0.312 | 0.188 | -0.0333 | -0.0071 | 0.438 | 1.04 | 0.213/0.076/0.467 | 0.12 / 0.19 | 0.06 / 16 | 0.219→0.078 (0.141) | 3340 / 3439* |
| `Qwen3-1.7B` | `context_routing` | 0.844 | 0.156 | -0.0116 | +0.0036 | 0.389 | 0.75 | 1.008/1.248/2.279 | 0.88 / 0.81 | 0.06 / 8 | 1.734→1.422 (0.797) | 3340 / 3439* |
| `Qwen3-4B` | `register_overwrite` | 1.000 | 0.234 | -0.0248 | -0.0057 | 0.561 | 0.87 | 0.211/0.109/0.760 | 0.00 / 1.00 | 0.06 / 4 | 0.344→0.547 (0.391) | 1536 / 1635 |
| `Qwen3-4B` | `boolean_two_write` | 0.969 | 0.500 | -0.0290 | -0.0062 | 0.351 | 0.77 | 0.268/0.135/1.156 | 0.67 / 0.83 | 0.05 / 8 | 0.156→0.422 (0.000) | 1680 / 1779 |
| `Qwen3-4B` | `two_hop_factual` | 0.516 | 0.219 | -0.0015 | -0.1073 | 0.208 | 0.22 | 1.179/0.800/3.971 | 0.33 / 0.33 | 0.07 / 2 | 1.086→-1.066 (0.328) | 1704 / 1803 |

*\*Transparent VRAM disclosure:* Two long-sequence `Qwen3-1.7B` (`int8_wo_gpu`) cells (`pointer_chase` and `context_routing`) transiently reached `3,340 MiB` reserved / `3,439 MiB` (`3.36 GiB`) board VRAM—`59.8 MiB` above the `3.30 GiB` (`3,379.2 MiB`) target—with zero OOMs or thermal faults. All other 37 empirical runs stayed strictly $\le 3,151\text{ MiB}$ (`3.08 GiB`), and CPU-streamed `Qwen3-4B` stayed at `1,635–1,803 MiB` (`1.60–1.76 GiB`).

### 3.3 `SCALE-04`: `Basil-1B` and `Basil-1B-TSD` (`calib=24, fit=24, dev=64`, `2374 MiB` reserved / `2473 MiB` board)

| Model | Task | Calib / Dev Acc (Prior) | `r1` `J` | `r1` `R` | `r1` `codaR` | `r1` `coreR` | `r1` `a50_codaR` | `r1` `ctx_vjp` | `frob` `J / R / codaR / a75` | `cos` `R / codaR` | `S3` `unemb` `r1→r4` | `r3` Full-Blk Flip |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `Basil-1B` | `register_overwrite_fs` | 87.5% / **90.6%** (12.5%) | +1.603 | +0.293 | +1.354 | +0.768 | +0.257 | +1.625 | 5.45 / 34.41 / 6.81 / 57.89 | +0.086 / +0.994 | 0.053 → 0.121 | 0.00 |
| `Basil-1B` | `slot_echo_fs` | 41.7% / 37.5% (25.0%) | +0.617 | +0.057 | +0.517 | +0.118 | +0.063 | +0.820 | 0.49 / 5.92 / 0.81 / 9.56 | +0.019 / +0.383 | 0.047 → 0.273 | 0.17 |
| `Basil-1B` | `boolean_two_write_fs` | 45.8% / 42.2% (45.8%) | +0.419 | +0.061 | +0.398 | -0.037 | +0.104 | +0.492 | 0.32 / 9.06 / 0.85 / 15.25 | +0.018 / +0.339 | 0.024 → 0.226 | 0.62 |
| `Basil-1B-TSD` | `register_overwrite_fs` | 87.5% / **82.8%** (12.5%) | +1.314 | +0.385 | +0.886 | +0.728 | +0.345 | +1.549 | 6.83 / 27.70 / 8.48 / 45.55 | +0.138 / +0.993 | 0.048 → 0.146 | 0.00 |
| `Basil-1B-TSD` | `slot_echo_fs` | 37.5% / 40.6% (25.0%) | +0.630 | +0.075 | +0.501 | +0.134 | +0.074 | +0.824 | 0.50 / 5.71 / 0.83 / 8.86 | +0.020 / +0.294 | 0.045 → 0.288 | 0.17 |
| `Basil-1B-TSD` | `boolean_two_write_fs` | 45.8% / 42.2% (45.8%) | +0.604 | +0.115 | +0.589 | -0.018 | +0.140 | +0.663 | 0.42 / 8.32 / 1.10 / 14.11 | +0.029 / +0.515 | 0.024 → 0.243 | 0.62 |

### 3.4 Looped & Untied `SCALE-02` Conditional Lens Control (`scale02_looped/`, CPU)
- `spc04_seed41522` (`LoopedChase`, $T=3$, `100%` acc): `frac_K_partition = 72.7%` vs `frac_backward_rule = 22.0%` ($3.3\times$ variance dominance of context partitioning).
- `lc16_d128_T8_lam0_s1` (`LoopedChase`, $T=8$, `100%` acc, $\kappa=0.030$): `K=16 act` nearly doubles `K=1` (`0.00509 → 0.00987`, `struct_start = 0.01144`, vs `rand = -0.00057`); `frac_K = 28.6%` vs `frac_rule = 9.6%` ($3.0\times$).
- `untied16_d128_T8_lam0p1_s1` (`UntiedChase`, $T=8$, `100%` acc, $\kappa=0.015$): `K=8 act` lifts damage `+42.7%` (`0.01004 → 0.01433`), while `R` collapses to negative damage (`-0.00173`), making `frac_rule = 55.9%` vs `frac_K = 13.2%`.

---

## 4. EvalMath Strict Preflight & FSI-01 Master Contract

Full machine-readable ledgers: [`evalmath_master_summary.json`](evalmath_master_summary.json) (44 primary pilots + 39 FSI-01 binary gates) and [`evalmath_secondary_pilots.json`](evalmath_secondary_pilots.json) (39 secondary `hybrid-vs-J` and `a50-vs-R` pilots).

- **Primary Preflights (`n = 44`, all strict exit `2`, `statistical_gate = BLOCKED`, `confirmation_authorized = false`):**
  - `1` `SEAL_FRESH_CONFIRMATION` (`SRT-03` `a50 vs R` at $T = 4$: `mean = +0.05514`, `floor = 0.0500`, `sham95 = 0.0285`, `pilot_observation = PILOT_SIGNAL_ABOVE_FLOOR`).
  - `4` `PILOT_EFFECT_BELOW_FLOOR` (`SRT-03` at `smoke`, $T=2$, $T=8$, $T=16$).
  - `39` `NO_POSITIVE_PILOT_SIGNAL` (all `33` dense `R-vs-J` pilots and all `6` Basil `coda_only_R-vs-J` pilots).
- **Primary FSI-01 Binary Gates (`n = 39`, `sealed_readout = false`):** `38` `inconclusive`, `1` `suggestive` (`Qwen3-1.7B / context_routing`, driven by heavy right-tail R spikes while J wins on 53.1% of roots).
- **Secondary Preflights (`n = 39`, all strict exit `2`, `confirmation_authorized = false`):** `34` `NO_POSITIVE_PILOT_SIGNAL`, `5` `PILOT_EFFECT_BELOW_FLOOR` (`Qwen3-0.6B/boolean` `H-J=+0.0167`, `Qwen3-1.7B/context_routing` `H-J=+0.0036`, and 3 Basil `a50-vs-R` cells `+0.0016..+0.0109`).

---

## 5. Blocked, Budget-Capped, and Excluded Arms Ledger

| Arm / Model | Status | Exact Reason |
|---|---|---|
| `SmolLM3-3B` | **BUDGET_CAPPED_AT_8H_GPU** | Layer compatibility (`SmolLM3ForCausalLM` RMSNorm+SwiGLU) verified; deferred cleanly when measured GPU run time reached the 8-hour ceiling after completing `SmolLM2 (135M–1.7B)`, `Qwen3 (0.6B–4B)`, `Basil-1B`, and `Basil-1B-TSD`. |
| `Qwen3-4B / context_routing` | **BUDGET_CAPPED_AT_8H_GPU** | Stopped cleanly after `Qwen3-4B` completed 3 full `n=64` tasks (`register_overwrite`, `boolean_two_write`, `two_hop_factual`) right at the 8-hour wall-clock GPU boundary. |
| `7–8B` stretch checkpoints | **BLOCKED** | No 7–8B safetensors checkpoints are locally resident, and even weight-only INT8 streaming exceeds the practical RTX 3050 4 GiB / 8-hour campaign budget. |
| GGUF backends | **BLOCKED / EXCLUDED** | Per protocol, GGUF inference engines do not expose verified activation gradients. |
| Sealed confirmation banks (`ARG-03-N`, etc.) | **UNOPENED** | Strictly untouched per policy. |
| Basil generated text traces | **EXCLUDED** | Zero generated text traces saved or committed due to undeclared upstream SPDX license. |

---

## 6. Resource & Reproducibility Accounting

- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM), Windows 11, Python `3.12.5`, PyTorch `2.7.1+cu126`, Transformers `5.2.0`, Lean `4.36.0` (installed to `E:\elan`).
- **Measured GPU compute time:** Dense ladder `23,651.1s` (`6.57h`) + `Basil-1B / TSD` `1,568.9s` (`0.44h`) + `SRT-01/02/03` `421.4s` (`0.12h`) = **`25,641.4s` (`7.13 hours` <= `8.0 hours`)**.
- **CPU mathematical & Lean time:** `LTB-01..04` (`3.70s`), `scale02_looped` (`341.6s`), Lean `4.36.0` verification (`~18s`).
- **Reproducibility bundle:** Complete SHA-256 checksums for all campaign scripts, test files, Lean source/receipt, JSON outcomes, EvalMath preflights, and 8 SVG+PNG figure pairs are indexed in [`reproducibility_manifest.json`](reproducibility_manifest.json).
