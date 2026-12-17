# Loop Schedule Algebra (LSA) Analysis of Huginn-0125 & Mechanistic Interpretability / NPU-Dyad Blueprint

**Date:** `2026-12-17`  
**Target Model:** [`tomg-group-umd/huginn-0125`](https://huggingface.co/tomg-group-umd/huginn-0125) @ commit `bb6621b65e90b6a4b9b29ef88dc83866d450470c`  
**Technical Report:** Geiping et al. (2025), [*Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*](https://arxiv.org/abs/2502.05171) (`arXiv:2502.05171`)  
**Verified Artifact:** [`data/benchmarks/huginn_0125_lsa_extraction_20261217.json`](../data/benchmarks/huginn_0125_lsa_extraction_20261217.json) (SHA-256 payload digest `d9d6f51e1850501d59ebde851ac07ca9a2bdcbdb23643857cf36a1d9debf07a6`)  
**Verifier & Unit Tests:** [`scripts/lsa_huginn_0125_analysis.py`](../scripts/lsa_huginn_0125_analysis.py) · [`tests/test_huginn_0125_lsa.py`](../tests/test_huginn_0125_lsa.py) (`4/4` passing)

> **Scope & Epistemic Boundary:** Sections 1–4 are exact, source-verified structural extractions and analytical calculations over the pinned `tomg-group-umd/huginn-0125` source files using the repository's `lsa` package ([LSA v0](looped_transformer_algebra_v0.md) and [LSA-02](../docs/lsa_typed_architecture_calculus_v0.md)). Section 5 synthesizes prior committed empirical measurements on `huginn-0125` from this repository (`HUG-CAL-02`, `LOOPSCOPE-01`, `LOOPSCOPE-03`). Section 6 defines concrete, preregisterable mechanistic-interpretability and NPU-dyad experiments; no new neural measurements are claimed here.

---

## 1. Source-Verified LSA Extraction: $A = (S, \Phi, w, \rho, g, \sigma, \pi)$

Following [`lsa/instances.py`](../lsa/instances.py) and [`docs/lsa_typed_architecture_calculus_v0.md`](../docs/lsa_typed_architecture_calculus_v0.md), every cell is `ProvenanceStatus.VERIFIED` against pinned upstream files:

- `config.json` — SHA-256 `e9fe79df06a783ca33a76038c59a715b6a62f15c4a5b17b9681e697fea46c79c`
- `raven_config_minimal.py` — SHA-256 `98d6bf35eeef7314adbc471e82e44131c511b0de9eb76ef101720ea05d2de363`
- `raven_modeling_minimal.py` — SHA-256 `10dfdb4a7eba2e631a62ca611fbd175cbea76f54f4315ca23b02818e6388ec2b`

| LSA Cell | Source-Verified Specification | Exact Source Locator |
| :--- | :--- | :--- |
| **`S`** *(registers)* | `\{e, s, h, kv\}`: fixed prelude anchor $e \in \mathbb{R}^{S \times 5280}$, mutable recurrent latent $s \in \mathbb{R}^{S \times 5280}$, coda stream $h \in \mathbb{R}^{S \times 5280}$, and indexed KV bank $\mathrm{KV}_{\text{stage}, r, i}$ (`2 + 4r + 2` slots, `55` full MHA heads, `head_dim = 96`) | `raven_modeling_minimal.py:148-159,666-700,736-779` |
| **`Phi`** *(physical modules)* | `2` prelude blocks (`P0, P1`), `1` linear concat adapter `A: R^{2E} -> R^E` (`55.76M`), `4` tied recurrent core blocks (`R0..R3`), `2` coda blocks (`C0, C1`), `1` shared `ln_f` (`5,280`, invoked twice), and tied `wte`/`lm_head` (`65,536 × 5,280`). Every block is a `SandwichBlock` ($J=2$ residual sublayers, `4` RMSNorms, fused `Wqkv` + `qk_bias`, complex RoPE $\theta=50{,}000$, SwiGLU `I=17,920`). | `raven_modeling_minimal.py:512-576`; `raven_config_minimal.py:14-41` |
| **`w`** *(schedule word)* | `P0.P1.(A.R0.R1.R2.R3)^r.N_mid.C0.C1.N_out` where $N_{\text{mid}}, N_{\text{out}}$ both alias `ln_f`. In training, $r = p \sim \text{Poisson}(\text{LogNormal}(\mu, 0.5)) + 1$ with $\mathbb{E}[r]=32$; at inference, $r \in \mathbb{Z}_{\ge 1}$ is elastic or early-exited per token (`PerIterationExitEvaluator`). | `raven_modeling_minimal.py:677-700,749-780,782-800` |
| **`input`** *(injection)* | $e = P_1(P_0(\sqrt{E}\,\mathrm{wte}(x)))$ ($\sqrt{E} \approx 72.664$). Default $s_0 \sim \text{trunc\_normal}(0, \sqrt{2/(5E)}) \cdot \sqrt{E}$ (RMS $\approx \sqrt{2/5} \approx 0.632$). At every recurrent visit, `A` reads `[s_{r-1}, e]` without a residual bypass: $s \leftarrow W_s s_{r-1} + W_e e$. | `raven_modeling_minimal.py:665-680,736,774,802-811` |
| **`g`** *(gradient visibility)* | **Non-contiguous `ExplicitGradient` + split state-edge graph:** prelude `{P0, P1}` (and `wte`) remain **live** via non-detached $e$ re-injected into the last $k = \min(8, r)$ core visits; first $n = \max(r - 8, 0)$ cycles run under `torch.no_grad()` (cutting $s_0 \to \dots \to s_n$ edges); last $k$ cycles `(A.R0.R1.R2.R3)^k` + `N_mid.C0.C1.N_out` are live. | `raven_modeling_minimal.py:677-680,744-760,774,784-800`; `raven_config_minimal.py:36` |
| **`sigma`** *(supervision)* | Terminal token cross-entropy at `N_out -> lm_head` only (`visit_position = L - 1`). No intermediate deep supervision across $r$. | `raven_modeling_minimal.py:695-710` |
| **`pi`** *(carry rule)* | Default: `kv` carried across tokens per `(stage, r, i)` slot; `s` re-initialized from truncated normal per token. Under `continuous_compute=True`: `s` is carried across tokens and explicitly detached (`latent_states = x.clone().detach()`, passed into next token's `input_states`). | `raven_modeling_minimal.py:148-274,692,1179-1204` |
| **`rho`** *(residual rule)* | `NormSpec(placement=SANDWICH, applications=4, affine=True)`: $x' = \mathrm{RMSNorm}_2(\mathrm{Attn}(\mathrm{RMSNorm}_1(x)) + x)$, $x'' = \mathrm{RMSNorm}_4(\mathrm{MLP}(\mathrm{RMSNorm}_3(x')) + x')$. Nominal $\alpha = \beta = 1$, projected back to a learned RMS-ellipsoid after every sublayer; initialized via Takase depth scaling `out_proj_std = std / sqrt(2 * 132)` ($\approx 0.0615\,\sigma_{\text{std}}$). | `raven_modeling_minimal.py:26-34,94-112,512-537`; `raven_config_minimal.py:24-30,83-91` |

---

## 2. Exact Parameter, Buffer, Depth & Recurrence-Sweep Accounting

Exact element-level reconciliation against Hugging Face safetensors metadata (`3,911,400,096` elements, **residual = `0`**):

| Component | Formula | Exact Elements | Share of Unique |
| :--- | :--- | ---: | ---: |
| `wte` (tied with `lm_head`) | $65{,}536 \times 5{,}280$ | `346,030,080` | `9.71%` |
| `prelude` (`2` `SandwichBlock`s) | $2 \times 395{,}398{,}080$ | `790,796,160` | `22.18%` |
| `adapter` (`2E -> E`, no bias) | $10{,}560 \times 5{,}280$ | `55,756,800` | `1.56%` |
| `core_block` (`4` `SandwichBlock`s) | $4 \times 395{,}398{,}080$ | `1,581,592,320` | `44.36%` |
| `coda` (`2` `SandwichBlock`s) | $2 \times 395{,}398{,}080$ | `790,796,160` | `22.18%` |
| `ln_f` (shared across `N_mid` and `N_out`) | $5{,}280$ | `5,280` | `< 0.01%` |
| **Unique parameters (`P_unique`, tied)** | **Sum above** | **`3,564,976,800`** | **`100.00%`** |
| Stored `lm_head` copy in safetensors | $65{,}536 \times 5{,}280$ | `346,030,080` | *(weight-tied copy)* |
| Persistent `freqs_cis` RoPE buffer | $4{,}096 \times 96$ | `393,216` | *(buffer)* |
| **Total safetensors elements** | **Exact sum (`residual = 0`)** | **`3,911,400,096`** | — |

Per `SandwichBlock` (`395,398,080`): Attention = `111,524,160` (`Wqkv` `83.64M` + `proj` `27.88M` + `qk_bias` `10,560`), SwiGLU MLP = `283,852,800` (`fc` `189.24M` + `proj` `94.62M`), RMSNorms (`norm_1..4`) = `21,120`.

### LSA Invariants Across Elastic Recurrence $r \in \{1, 4, 8, 16, 32, 64\}$ ($k = 8$, $S = 4096$)

| $r$ | $k_{\text{live}}$ | Executed Blocks | $M(A)$ | $M_g(A)$ | KV Slots | $P_{\text{applied}}$ | $P_{\text{grad-applied}}$ | Fwd GFLOP/tok | $B_{\text{decor}}$ | $B_{\text{LSA v0.1}}$ | $B_{\max}$ | $B_{\text{decor, init}}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `1` | `8` | `16` | `16` | `8` | `3.56B` | `3.56B` | `7.82` | `16.0` | `16.0` | `16.0` | `0.0606` |
| `4` | `4` | `20` | `40` | `40` | `20` | `8.48B` | `8.48B` | `18.68` | `40.0` | `65.5` | `136.0` | `0.1515` |
| `8` | `8` | `36` | `72` | **`72`** | `36` | `15.03B` | **`15.03B`** | `33.16` | **`72.0`** | **`164.2`** | **`520.0`** | **`0.2727`** |
| `16` | `8` | `68` | `136` | **`72`** | `68` | `28.13B` | **`15.03B`** | `62.13` | **`72.0`** | **`164.2`** | **`520.0`** | **`0.2727`** |
| **`32`** | **`8`** | **`132`** | **`264`** | **`72`** | **`132`** | **`54.32B`** | **`15.03B`** | **`120.06`** | **`72.0`** | **`164.2`** | **`520.0`** | **`0.2727`** |
| `64` | `8` | `260` | `520` | **`72`** | `260` | `106.72B` | **`15.03B`** | `235.91` | **`72.0`** | **`164.2`** | **`520.0`** | **`0.2727`** |

*Note:* $B_{\text{LSA v0.1}}$ plugs in our empirical small-scale tied $\kappa_g(8) = 2.4407$ from LSA v0.1 as a reference envelope (not a measured $\kappa_g$ of Huginn-0125 itself). $B_{\text{decor, init}}$ applies Takase's initial branch variance ratio $(\beta_{\text{init}}/\alpha)^2 = 1/(2 \cdot 132) = 1/264$.

---

## 3. Five Non-Obvious Structural Findings Exposed by LSA

### Finding 1 — Non-Contiguous Gradient Visibility & Split State-Edge Topology
Huginn's training gradient mask is **not** `LastKGradient`. Because `input_embeds` ($e$) is computed outside `torch.no_grad()` (`raven_modeling_minimal.py:677-680`) and concatenated into `adapter([s, e])` on every step (`line 774`), **`P0`, `P1`, and `wte` remain gradient-visible through $k = \min(8, r)$ parallel skip-injection taps** even when all warmup cycles `1..r-8` run under `torch.no_grad()`. In `lsa/gradient_policy.py` terms, Huginn splits its state-edge graph by register:
- **$s$-register edges:** severed across `s_0 -> ... -> s_{r-8}`, live only across the final $k = 8$ iterations;
- **$e$-register edges:** live from `P1` straight into `A_{r-7} .. A_r` (fanout degree `8`).

**Mechanistic consequence:** Gradient descent cannot directly reward storing long-horizon algorithmic state in $s$ across $> 8$ iterations unless that information is either (a) encoded directly in the static prelude anchor $e$, or (b) captured by an attractive fixed point of the recurrent step operator $F_e(s)$ with mixing time $\tau_{\text{mix}} \lesssim 8$.

### Finding 2 — Truncation Horizon $k = 8$ Caps $B(A)$ Below the LSA v0.1 High-Loop Cliff
In LSA v0.1 ([`papers/loop_schedule_alignment_v0_1/main.tex`](../papers/loop_schedule_alignment_v0_1/main.tex)), full-backprop tied loops saw $\kappa(R)$ peak at $R=16$ (`2.551`) and enter an elevated gradient-norm regime by $R=64$ (`149–166` vs. untied $\le 1.565$). In Huginn, $R_g(R_j) = \min(8, r)$ freezes $M_g(A) = 72$, $P_{\text{grad-applied}} = 15.03\text{B}$, and $B(A)$ for **all $r \ge 8$**, regardless of whether forward execution runs to $r=32$ (`M=264`) or $r=64$ (`M=520`). Combined with Takase `out_proj` attenuation ($B_{\text{decor, init}} = 0.273$ at $r \ge 8$) and Sandwich Post-RMSNorm, Huginn avoids the unnormalized high-$R$ gradient cliff altogether — at the cost of a constant-LR, unannealed, $k=8$-horizon optimization bias.

### Finding 3 — `SandwichBlock` Ellipsoid Projection + No-Skip `adapter([s, e])` Bottleneck
Every Huginn sublayer ends in Post-RMSNorm (`norm_2`, `norm_4`), forcing the recurrent state $s_r$ onto a compact learned RMS-ellipsoid at every sublayer. Crucially, `adapter` (`raven_modeling_minimal.py:774`) has **no residual skip around $s_{r-1}$**:
$$s_r = \mathcal{C}\big(W_s s_{r-1} + W_e e\big), \qquad W_{\text{adapter}} = [W_s, W_e] \in \mathbb{R}^{5280 \times 10560}.$$
This turns each recurrent step into a **forced contraction on a compact sphere** (LSA-02 Proposition P5). Two immediate implications:
1. The singular spectrum of $W_s$ vs. $W_e$ directly bounds the linear retention vs. input-overwrite ratio before `core_block.0` even runs.
2. Any causal activation intervention on $s_r$ **must** be sphere-preserving (tangent chordal patch preserving $\|s_r\|_2$); radial perturbations are projected right back out by `norm_1`/`norm_2`/`norm_4`.

### Finding 4 — Cross-Boundary `ln_f` Parameter Tie in the Partition Lattice
In `lsa/partition_lattice.py`, Huginn's `166`-visit schedule at $r=32$ collapses to **`10` unique physical modules** (`tied_pair_distance_vs_untied = 2,481`). One of those `2,481` ties is subtle: `transformer.ln_f` (`raven_modeling_minimal.py:569`, `# used twice :>`) is shared between **`N_mid`** (`line 760`, core-to-coda boundary) and **`N_out`** (`line 699`, coda-to-`lm_head` boundary). Decoupling `N_mid != N_out` strictly refines Huginn's partition (`decoupled_ln_f_refines_huginn = True`, `tied_pair_distance = 1`), tying the coordinate gauge of the recurrent latent manifold to the coordinate gauge of the unembedding head.

### Finding 5 — 132-Slot Full-MHA KV Bank & a Compact-Runner Causal-Blindness Hazard
At $r=32$, Huginn allocates **`132` independent KV cache layers** (`55` Q = `55` KV heads, zero GQA) indexed by `(stage, r, i)` (`HuginnDynamicCache`, `raven_modeling_minimal.py:148-274`). At loop $r$, token $t$ attends to the **loop-$r$-synchronized keys/values** of prior tokens $\tau < t$ — creating a **horizontal cross-token loop-phase synchronization channel** absent from state-only recurrence diagrams.

> [!WARNING]
> **Critical Implementation Check for Compact NPU / GPU Runners (`kv_mode="last_loop"`):** In `HuginnDynamicCache` (`compress-s4`/`latest-m4`), compact KV sharing still **reads** past tokens' cached KV on every loop `0..r-1` and overwrites only the current token's slot on each loop. If a compact runner instead sets `kv_cache=None` for loops `r = 0 .. loops-2` and only enables the cache on `r == loops-1`, single-token decode (`S=1`) becomes **completely blind to all prior prompt/context tokens for `loops - 1` of `loops` iterations** (`31/32` loops at `r=32`)! Always keep past-token KV reads enabled during `r < loops - 1` and only defer *committing* (or overwrite in place) the new token's `(k, v)` slot.

---

## 4. Unified LSA Triangle: Aleph-A-1B vs. Basil-1B vs. Huginn-0125

| Property | **Aleph-A-1B (DataGoblin)** | **Basil-1B (`Rhine-AI/basil-1b`)** | **Huginn-0125 (`tomg-group-umd`)** |
| :--- | :--- | :--- | :--- |
| **LSA Word `w` (blocks)** | `B0.(B1..B10)^2.B11.B12.B13` | `B0.B1.(B2..B6)^4.B7..B13` | `P0.P1.(A.R0..R3)^32.N_mid.C0.C1.N_out` |
| **Unique / Executed Blocks** | `14` / `24` (`1.00B` unique) | `14` / `29` (`1.00B` unique) | `8` (+`A`,`ln_f`) / `132` (`3.565B` unique) |
| **Block Geometry** | `d=2048`, GQA `16:4`, Pre-RMSNorm | `d=2048`, `32` heads, uniform block diff. (`B=32`) | `d=5280`, MHA `55:55`, Sandwich-RMSNorm (`4`/blk) |
| **Gradient Policy `g`** | `FullGradient` (`M = M_g = 48`) | `FullGradient` (`R~U{1..4}`, `M = M_g = 58` @ `R=4`) | Split non-contiguous (`M = 264`, `M_g = 72`, `k=8`) |
| **Input Injection** | Stream init only (no core re-injection) | Prelude re-fed into core + loophole self-cond. | Concat `adapter([s, e])` at every core step |
| **`ScheduleDescriptors`** (`H_trans` / `gap` / `ret_cv` / `rev_sym` / `bal`) | `0.9816` / `0.0919` / `0.3450` / `0.9167` / `0.500` | `0.9190` / `0.0604` / `0.7550` / `0.4828` / `0.250` | `0.7081` / `0.1953` / `2.7414` / `1.0000` / `0.031` |
| **Tokens** | **`~11B`** (`shard_90` -> `10B` + `1B` anneal + post) | **`89B`** (`43.7B` pre + `45.3B` SFT) + RL | **`800B`** (constant LR, unannealed; `103B..700B` ckpts) |
| **Compute (FLOPs)** | **`~1.1 × 10²⁰`** (`1×` ref) | **`~2.05 × 10²¹`** (`~19×`) | **`~1.3–1.5 × 10²³`** (`~1,200×`) |
| **Published 4-Bench Avg** (`GSM8K/MATH/MBPP/HE`) | In flight | **`49.7–50.9%`** (GPQA-D `26–31%`) | **`~26–27%`** (`180B` ckpt: `9–10%` GSM8K, `29.2%` ARC-C) |

Notice the structural geometry revealed by `lsa/topology.py`:
- **Huginn** sits at the extreme low-balance (`0.031`), high-return-CV (`2.74`), exact-palindrome (`rev_sym = 1.00`) corner: massive core dominance (`128/132` executed blocks) with tiny unrolled shells (`2+2`).
- **Basil-1B** is heavily coda-asymmetric (`rev_sym = 0.483`, `7` coda blocks vs. `2` prelude blocks) to absorb parallel block-diffusion denoising into a thick decoding head.
- **Aleph-A-1B** is near-balanced (`bal = 0.50`, `H_trans = 0.982`, `rev_sym = 0.917`, full BPTT) — giving the cleanest contrast against Huginn's `k=8` truncated deep contraction.

---

## 5. What This Lab Has Already Established on Huginn-0125 (Do Not Redo — Build On)

1. **`HUG-CAL-02` (Silico, Nov 2026) & `LOOPSCOPE-01` Q1/Q2 ([`mechinterp/loopscope01/docs/interim_report.md`](../mechinterp/loopscope01/docs/interim_report.md)):**
   - Transported Component Attribution (**TCA**) validates against 480 measured ablations on 2-hop variable-copy chains (`Spearman = 0.75`, `93%` sign agreement on `|Δ| ≥ 0.05`).
   - **Late-iteration damage is fragility, not read specificity:** late iterations (`9–16`) are `2.3×` more fragile than early ones (`1–8`), and matched activation-distribution rotations reproduce the full late ablation drop (`-0.37` vs. `-0.37` nats; `±0.0065` nats across 8 frozen SVD factors). Only core layer `3` shows notable read specificity (`25%` early and late).
2. **`LOOPSCOPE-03` ([`mechinterp/loopscope03/results/huginn_cache_and_fork.json`](../mechinterp/loopscope03/results/huginn_cache_and_fork.json)):**
   - Exact stationarity transplant (`linf_diff = 0.0`), **`99.94%` path-variance contraction** from `r=0` to `r=32` (`1.0068 -> 0.0895 @ r=4 -> 0.0291 @ r=8 -> 0.00057 @ r=32`), cross-fork cosine `0.0013 -> 0.9433 (r=4) -> 0.9829 (r=8) -> 0.9997 (r=32)`.
   - `step_8_cache_mean_next_top1_match_rate = 1.000`, `step_8_donor_R_swap_top1_flip_rate = 3.1%`, and `t=4` `Resume` saves `2.5` accrued cache loops (`mean_tau_fresh = 5.69` vs. `mean_tau_full = 2.69`, `price_R = 0.5` loops).
   - **Direct LSA explanation:** The `r=4..8` contraction knee (`91% -> 97.1%`) matches Huginn's `k=8` BPTT truncation horizon and Sandwich+`adapter` forced-contraction geometry.

---

## 6. High-Leverage MechInterp Angles & Zero-VRAM NPU Dyad Plan

With `HuginnNPURunner` running on AMD XDNA2 NPU (`0 MiB` discrete GPU VRAM) exposing `DeliHookBus` (`SliceSite` at every `prelude`, `core(i, r)`, `coda`, `final_norm`), `make_sphere_preserving_patch`, elastic `n_loops`, `kv_mode`, `init_scale`, and `input_states`, seven concrete angles open up immediately:

### Angle 1 — `adapter` (`W_s` vs. `W_e`) Spectral Contraction & Overwrite Audit
- **Hypothesis (from Finding 3):** Because `adapter` has no skip around $s_{r-1}$, Huginn's `k=8` mixing knee is governed by the singular-value ratio $\sigma(W_s) / \sigma(W_e)$ and principal-angle alignment between $\mathrm{col}(W_s)$ and $\mathrm{col}(W_e)$ inside `transformer.adapter.weight` (`[5280, 10560]`).
- **Execution:** Zero-cost static SVD on the checkpoint's `adapter` weights (including across all 8 intermediate checkpoints `103B -> 800B`!), followed by NPU `DeliHookBus` sphere-preserving ablations scaling or rotating the $W_s$-dominant vs. $W_e$-dominant subspaces at `core(i=0, r)` for $r \in \{1..32\}$.

### Angle 2 — Sphere-Preserving Dark-Fiber & Readout-Blind-Spot Scan (`DeliHookBus` + `lsa/observability.py`)
- **Hypothesis (extending `LOOPSCOPE-03` & `LOOPSCOPE-04`):** On real multi-step math/code/logic prompts (not just 2-hop variable copies), Huginn's `r=8..32` tail should contain a non-trivial **dark fiber** in $\ker(P_{\text{head}})$ that drives late answer flips despite `99.94%` mean contraction.
- **Execution:** On `HuginnNPURunner` (`0 MiB` GPU VRAM), capture `core(i=3, r)` trajectories for $r=0..31$, split perturbations into $\mathrm{im}(P_{\text{head}})$ vs. $\ker(P_{\text{head}})$, deliver exact chordal-L2 tangent doses via `make_sphere_preserving_patch`, and pair every treatment with an `observability.matched_sham` control (preserving exact signed $O d$, chordal dose, and sphere radius).

### Angle 3 — Horizontal Cross-Token Loop-Phase Synchronization (`KV_{r,i}` Ablations)
- **Hypothesis (from Finding 5):** Huginn's `132`-slot KV bank enables cross-token phase-locked attention (loop $r$ of token $t$ querying loop $r$ of earlier tokens).
- **Execution:** Compare 4 KV regimes on identical prompts & seeds:
  1. Exact `per_loop` (`HuginnDynamicCache` `full`);
  2. Proper shared-slot `compress-s4` / `compress-s16` (reading past tokens' latest KV on every loop);
  3. `compress-anchor` (exact KV for loops `0..7`, single recycled 4-layer KV for loops `8..31` — directly testing whether loops `> k=8` need fresh horizontal KV synchronization!);
  4. `randomized-m4` (shuffled loop-index KV control) and fixed-cache `last_loop` read-only.

### Angle 4 — `continuous_compute` Inter-Token State Carry & `DG-DR-01` Faithfulness Probe
- **Hypothesis:** Turning on `continuous_compute=True` (`s_{t,0} := \mathrm{detach}(s_{t-1, r^*})`) changes Huginn's LSA `CarrySpec` from noise-reset to persistent latent carry across emitted tokens — creating a **covert inter-token dark fiber** that bypasses verbalized chain-of-thought.
- **Execution:** Run `predict_from_latents(s_r)` at every loop $r$ on `HuginnNPURunner` under noise-init (`init_scale=1.0`), zero-init (`init_scale=0.0`), and warm-start (`continuous_compute=True`), plus `DG-DR-01` directional dissociation ($z_r$ vs. emitted $y$) and cross-prompt `input_states` donor transport (with sham controls).

### Angle 5 — Longitudinal Emergence Across Huginn's 8 Pretraining Checkpoints (`103B -> 800B` + `180B` Non-Recurrent Control)
- **Hypothesis:** Tracking `W_s/W_e` spectral ratio, `ln_f` dual-role alignment, cross-fork contraction curves (`LOOPSCOPE-03`), and `F_1/F_32` fragility across `step-00006144` (`103B`), `step-00010752` (`180B`, paired with `step-00010720-baseline_2_0`), ..., `step-00041728` (`700B`), `huginn-0125` (`800B`), and `huginn_swa_*` reveals **when** iterative contraction and latent reasoning crystallize — directly comparable to Aleph-A-1B's `shard_20..101` (`2.8B..11B`) trajectory.

### Angle 6 — `LSA-02B` Core Commutator Geometry & `ln_f` Dual-Role Decoupling
- **Hypothesis (from Finding 4 & LSA-02 Proposition P2):**
  1. Measuring exact commutator norms $\|[R_i, R_j]s_r\|_2$ across the 4 physical core blocks (`R0..R3`) and permuting core execution order `(R0.R1.R2.R3)` vs. adjacent swaps on NPU calibration states directly executes the **LSA-02B order-geometry test** on a competent 3.5B looped LM.
  2. Decoupling `N_mid` vs. `N_out` scale parameters (`ln_f` gauge split) tests whether the cross-boundary tie creates readout-vs-latent friction at high $r$.

### Angle 7 — Zero-VRAM NPU Dyads & `Recinterp` Visit-Decoupled BPD Post-Training
Because `Huginn-0125`, `Basil-1B`, `Dory-1.0-4B`, `Inkling-2-Mini`, `Qwen3-Embedding-8B`, `Nemotron-3.5-Embed-1B`, and `Theta-200M/1B` all run on XDNA2 NPU (`0 MiB` discrete GPU VRAM), three dyad designs are immediately executable without contending for GPU training/eval leases:
1. **Dyad A — Latent-Convergence Router (`Huginn-0125-NPU` × `Aleph-A-1B` / `Basil-1B` / `Inkling-2-Mini`):** Use Huginn's per-token adaptive exit count $\tau(x_t)$ (`KL`, `latent-diff`, `argmax-stability` at `r=4..32`) as a zero-training intrinsic difficulty & confidence oracle inside Goose/Recinterp: fast/converged tokens stay on the lightweight partner (`Aleph-A-1B` or `Basil-1B`), while slow-converging / high-$\tau$ reasoning states trigger deeper recurrence or dyad handoff.
2. **Dyad B — `Recinterp` Loop-Decoupled BPD on Huginn (`NPU` Bootstrap + `GPU` BF16 Adapter):** Keep `Huginn-0125-NPU` + `Nemotron-3.5-Embed-1B-NPU` + `Theta-200M/1B-NPU` on NPU (`0 MiB` GPU VRAM), harvest a **loop-indexed BPD Conflict Atlas** (`loop_cos` between early loops `0..7` and late loops `8..31` via `DeliHookBus`), and compare **tied LoRA** vs. **visit-decoupled BPD LoRA** (instantiating LSA-02's parameter-incidence hypergraph $I \subseteq \text{visits} \times \text{params}$) on Huginn's `adapter` + `core_block`. This directly tests whether breaking weight-tying with tiny loop-specific adapters breaks Huginn's `HUG-CAL-02` non-specialization ceiling *and* unlocks the missing post-training/cooldown gain!
3. **Dyad C — Triadic Disagreement Mining (`Huginn-0125-NPU` AR-Looped × `Basil-1B-NPU` Diffusion-Looped -> `Aleph-A-1B` Post-Training):** Run `Huginn-0125-NPU` and `Basil-1B-NPU` side by side on XDNA2 NPU over verifier-checked math/code/science/Lean prompts to mine the exact disagreement frontier between AR latent-depth and uniform block-diffusion priors as high-signal post-training fuel for `Aleph-A-1B` (`11B+`).

---

## 7. Reproducibility

```bash
python scripts/lsa_huginn_0125_analysis.py
python -m pytest tests/test_huginn_0125_lsa.py -v
```
