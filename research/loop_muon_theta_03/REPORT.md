# LMT-03: Theta-Conditioned Recurrent Optimization

**Campaign ID:** `LMT-03`  
**Repository / Branch:** `MoralityLabAI/LoopedTransformers` · `research/loop-muon-theta-03`  
**Starting Commit:** `250ceb3520d0a0f0fe1b4655a02fbcfe2796bfc6` (Draft PR `#497`)  
**Pinned Upstream Theta Source:** `weightspacelabs/theta` @ `c9470aa79ac184383f16e84f5997c61d884c8668`  
**Native Checkpoint Qualified:** `weightspacelabs/theta-200M` @ `0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5` (`model.safetensors` SHA-256 `b0cf54a408762e83673edb3308c3c2f752a840911eecf8090d5d78cdd1c12bbc`)  
**Evidence Tier:** `development_only_protected_data_sealed` (`confirmation_authorized = false`, `protected_cohorts_accessed = false`, `colab_cus_used = 0`)  
**Hardware:** Local NVIDIA GeForce RTX 5080 Laptop GPU (CUDA 12.8, `torch 2.11.0+cu128`, scheduled via `vramorama`), Host CPU, and AMD Ryzen AI XDNA2 NPU (`aie2p`, `0 MiB` discrete GPU VRAM for `Qwen3-Embedding-8B` LAPE generation).

---

## Executive Answer

**Does pretrained weight-space geometry (`Theta-200M`) reduce the cost of learning effective optimization directions for recurrent neural computation on this benchmark?**  
**No — not on the 16×16 recurrent toy target, for two distinct and cleanly isolated reasons:**
1. **As a cross-checkpoint prior (`z_Theta` retrieval or conditioning in Phases A, D, E):** Pretrained `Theta-200M` representations provide **zero incremental value** (`-0.0008` to `-0.0025` normalized worst-depth gain across `k=0, 2, 4` history regimes; `theta_conditioned_short4 = 0.1477` vs `short_random16 = 0.1435`, `+0.0042`). Even the oracle 3-nearest-neighbor ceiling over the 12-root SVD-transported prior bank is only `+0.0096` (`5×` below the `+0.05` floor).
2. **As a differentiable anchored decoder chart (Phase D):** Native FP32 `Theta-200M` **does** pass all derivative, adjoint, and finite-difference gates (CPU & RTX 5080 CUDA), and anchored pullback-metric maximin (`0.3013`) strongly outperforms latent Euclidean optimization (`+0.0945 / +0.1218`, `24/24` roots, `3.7×` lower curvature residual) and raw unanchored decoding (`-5.952` catastrophic baseline distortion from `34.4%` reconstruction error). However, on a `16×16` target (`256` weights), `Theta-200M`'s padded 2048-token window allocates **`2,048` latent coordinates (`8×` overcomplete, NOT compressed!)** and costs **`16.55 s/root`** (`46` JVPs + `42` VJPs, `4,009 MiB` VRAM) to recover the exact full-space Frobenius solution (`0.3011`) available in `<5 ms`.

**What DOES work — and clears the `+0.05` scientific floor on `24/24` held-out checkpoints at `<2 ms` cost:**
- **Gauge-equivariant local geometry + compact learned tangent predictor $\Phi_\psi(W_t, A_t, G_{t-k:t})$ (Phase E):** Replacing noisy SVD-sign transport with exact $O(d)$-equivariant matrix atoms built from current weights $W_t$, per-depth activation covariances $A_t, B_t$, and Muon polar transforms $\text{polar}(G_j)$ lifts `k=4` scalar history to **`0.2184`** (`+0.0749` over `short_random16`, **`24/24` positive**, `p_Holm = 1.31e-6`, `1.96 ms`, `43.3K` params) and `k=2` depth-specific history to **`0.2280`** (**`75.7%` of full Frobenius gain**, `+0.0845` over `short_random16`, matching `local_last16 = 0.2291` with **8× fewer history steps** in `1.99 ms`, `31.5K` params). Learned $\Phi_\psi$ adds **`+0.0257` to `+0.0277`** (`20/24` to `22/24`, `p_Holm <= 0.0077`) over unlearned SVD of the exact same equivariant atoms, while $z_\Theta$ adds **`-0.0008` to `-0.0025`** (null).
- **In multi-step moving-weight recurrent training (Phase B & B2):** Normalized moving-weight EMA (`mean_ema = 0.3727` nats) decisively beats **`robust_ema` (`0.3560` nats, `-0.0217`, `0/24` positive for robust**, `p_Holm = 8.35e-7`, `9.6×` cheaper oracle), `raw_ns_ema` (`0.3531`, `+0.0196`, `24/24`), and `mean_now` (`0.3419`, `+0.0307`, `24/24`). Depth-gradient covariance reveals the exact cause: Depth-1 gradients oppose Depths 2/3 (`cos_12 = -0.488`, `cos_13 = -0.354`, negative cosine on `99.0%` of steps), so unit-nuclear normalization causes maximin to put `39.0%` weight on already-99.7%-solved Depth 1 at the expense of `27.8%` weight on unsolved Depth 3 (`-0.0176` nats on `24/24` roots).

---

## Strict Separation of Evidence Classes

| Evidence Class | Scope in LMT-03 | Artifacts |
|---|---|---|
| **1. Mathematical / Exact Unit Proofs** | Minimax spectral duality witness (`1/7`), exact cached pullback-metric dual bracket, exact $O(16)\times O(16)$ gauge-equivariance verification of Phase E atoms (`test_lmt03.py`), and overcomplete Jacobian inversion analysis (`256 ← 2,048`). | `gym.py`, `tangent_cached.py`, `test_lmt03.py` (`7/7` pass) |
| **2. Synthetic Development Evidence** | Phases A (`charts-dev`), A2 (conditioning signals), B (`moving-dev` CPU + CUDA smoke), B2 (depth-gradient covariance), and E (`Phi_psi` predictor) on `24` disjoint development checkpoints (`3300..3323`) with prior/train bank `1200..1211`. No sealed confirmation partition. | `receipts/phase_a_*`, `receipts/phase_b_*`, `receipts/phase_e_*` |
| **3. Native Checkpoint Measurements** | Phase C (`Theta-200M` FP32 derivative preflight on CPU & RTX 5080 CUDA, unmodified `transformers 5.11.0` failure log, AMD XDNA2 NPU `Qwen3-Embedding-8B` LAPE generation & parity audit) and Phase D (all `24` roots anchored pullback-metric Muon on native FP32 `Theta-200M` on RTX 5080 CUDA). | `receipts/phase_c_*`, `receipts/phase_d_*` |

---

## Phase A & A2: Conditioned Optimization Geometry (Synthetic Development, `n = 24` Roots)

Executed unmodified `gym.py --lane charts` (`FP64 CPU`, `65.51 s`, `RECEIPT_AUDIT_PASSED`, `receipts/phase_a_charts_summary.json`). All `9` comparator arms preserved at fixed physical Frobenius dose `0.01` on `2,048`-example separate gradient/eval batches:

| Arm | Coordinates / History | Mean Worst-Depth Normalized Gain | % of Full | Paired Delta vs `short_random16` (95% CI, pos/24) |
|---|---|---:|---:|---|
| `full` | 256-d full Frobenius maximin | `0.301112` | `100.0%` | — |
| `local_all16` | 16-d PCA of all `64` local warmup grads | `0.243893` | `81.0%` | `+0.100409` |
| `local_last16` | 16-d PCA of latest `16` local grads | `0.229078` | `76.1%` | `+0.085594` (`24/24` vs `short_conditioned16`, `p_Holm = 7.15e-7`) |
| `short_global16` | 4 local + global SVD-aligned bank | `0.148997` | `49.5%` | `+0.005514` (`[-0.0001, +0.0114]`, `17/24`, `p_Holm = 0.320`) |
| **`short_conditioned16` (Primary)** | **4 local + 3-NN weight-spectrum bank** | **`0.147808`** | **`49.1%`** | **`+0.004324`** (`[-0.0021, +0.0117]`, `13/24`, `p = 0.839`, **`p_Holm = 1.0`**) |
| `short_random16` | 4 local + random QR completion | `0.143484` | `47.7%` | `0.000000` (ref) |
| `aligned_global16` | Pure global SVD-aligned bank | `0.080558` | `26.8%` | — |
| `conditioned16` | Pure 3-NN weight-spectrum bank | `0.078647` | `26.1%` | `+0.012177` vs `random16` (`16/24`, `p_Holm = 0.606`) |
| `random16` | Pure random 16-d QR | `0.066471` | `22.1%` | — |

- **Primary Phase A verdict:** `short_conditioned16 - short_random16 = +0.004324` (SD `0.01751`), **more than 11× below the `+0.05` floor**, and `short_conditioned16 - short_global16 = -0.001189` (`10/24`). Weight-spectrum conditioning adds no value over global SVD transport.
- **Separately Registered Phase A2 (Complementary Conditioning Signals, `receipts/phase_a2_conditioning_summary.json`):** Tested all `7` subsets of `(weight spectrum, activation statistics, recurrent-depth gradient covariance)` plus an oracle best-3-neighbor ceiling from the 12-root bank:
  - Even **`short_oracle_knn3_ceiling`** reaches only **`0.153096`** (`+0.009612` over `short_random16`, `+0.004099` over `short_global16`).
  - Within that small range, **`short_act_only` (`0.154387`, `+0.010904`, `19/24`)** outperforms `short_spec_only` (`+0.004324`) and `short_gcov_only` (`+0.004815`), and low pairwise neighbor Jaccard (`0.18–0.21`) confirms the signals select different neighbors — but **SVD-frame transport itself caps kNN transfer far below `+0.05`**.

---

## Phase B & B2: Recurrent Muon Moving-Weight Tournament (Synthetic Development, `n = 24` Roots)

Executed unmodified `gym.py --lane moving --device cpu` (`378.44 s`, `RECEIPT_AUDIT_PASSED`, `receipts/phase_b_moving_summary.json`) plus CUDA qualification smoke under VRAMorama (`moving-cuda-smoke`, RTX 5080, CUDA 12.8, deterministic mode, `RECEIPT_AUDIT_PASSED`, `receipts/phase_b_cuda_smoke_receipt.json`). All arms ran `128` steps × `128` examples (`16,384` samples, `512` gradient calls, identical streams, spectral cap `1.0`, `LR = 0.005`, no target WD, AdamW `0.003` on non-target params):

| Arm | Depth 1 CE (Acc) | Depth 2 CE (Acc) | Depth 3 CE (Acc) | Mean Min-Depth Improvement (nats) | Mean Train / Oracle Time per Root |
|---|---:|---:|---:|---:|---:|
| *Warm Baseline* | `1.5886` (`39.5%`) | `1.5066` (`39.9%`) | `1.4339` (`43.3%`) | `0.0000` | — |
| `raw_ns_ema` | `0.2737` (`99.65%`) | `0.8375` (`68.13%`) | `1.0768` (`57.65%`) | `0.353102` | `2.67 s` / `0.089 s` |
| `mean_now` | `0.2582` (`99.64%`) | `0.8480` (`67.44%`) | `1.0887` (`57.21%`) | `0.341946` | `2.78 s` / `0.091 s` |
| `robust_now` | `0.2564` (`99.64%`) | `0.8499` (`67.35%`) | `1.0939` (`57.05%`) | `0.337035` | `3.37 s` / `0.821 s` |
| **`mean_ema`** | `0.2706` (`99.71%`) | **`0.8182` (`69.10%`)** | **`1.0567` (`58.31%`)** | **`0.372686`** | **`2.70 s` / `0.088 s`** |
| **`robust_ema`** | **`0.2642`** (`99.70%`) | `0.8217` (`68.84%`) | `1.0743` (`57.64%`) | `0.355985` | `3.42 s` / `0.841 s` |

- **Primary Phase B verdict (`min_l (CE(mean_ema) - CE(robust_ema))`):** **`-0.021661` nats** (95% CI `[-0.02987, -0.01484]`, SD `0.01954`, **`0/24` positive roots**, exact sign `p = 1.19e-7`, `p_Holm = 8.35e-7`) — **decisively negative** against the `+0.02` nats floor (`NO_POSITIVE_PILOT_SIGNAL`), while costing **`9.6×` more oracle compute** (`0.841 s` vs `0.088 s`).
- **Secondary EMA & normalization findings:** `mean_ema` beats `mean_now` by **`+0.030740` nats** (`24/24`, `p_Holm = 8.35e-7`) and beats unnormalized `raw_ns_ema` by **`+0.019584` nats** (`24/24`, `p_Holm = 8.35e-7`).
- **Phase B2 Depth-Gradient Covariance Mechanism (`receipts/phase_b2_covariance_summary.json`):**
  - Across all `128` steps × `24` roots, pairwise EMA depth-gradient cosines are strongly negative between Depth 1 and deeper steps: **`cos(G_1, G_2) = -0.4880`**, **`cos(G_1, G_3) = -0.3543`**, **`cos(G_2, G_3) = -0.0148`** (`99.02%` of steps have a negative pairwise cosine!).
  - Because unit-nuclear normalization strips away the fact that Depth 1 is already `99.7%` solved, the maximin game puts **`39.01%`** weight on Depth 1, `33.19%` on Depth 2, and only **`27.80%`** on Depth 3 — driving positive step alignment on Depth 1 (`+0.172`, `CE` improved `+0.0064` on `21/24` roots) at the direct cost of negative alignment on Depth 3 (`-0.131`, `CE` degraded `-0.0176` on **`24/24` roots**).
  - Across the 24 roots, `nuc_ratio(D2/D1)` correlates `r = -0.6831` with Depth-1 robust gain (`r = +0.2724` with primary min) and `cos(G_2, G_3)` correlates `r = +0.4872` with Depth-1 gain (`r = -0.3060` with primary min). **Actionable rule:** robust minimax mixing must never equalize already-saturated shallow depths against unsolved deep depths.

---

## Phase C: Native Theta-200M FP32 Derivative Preflight

Full receipts: `receipts/phase_c_theta200m_manifest.json`, `receipts/phase_c_lape_provenance.json`, `receipts/phase_c_unmodified_transformers5_failure.json`, `receipts/phase_c_theta200m_preflight_cpu.json`, `receipts/phase_c_theta200m_preflight_cuda.json`.

- **Upstream pin & checkpoint verification:** Verified `theta` git `HEAD = c9470aa79ac184383f16e84f5997c61d884c8668` (clean working tree) and SHA-256 of all `8` local files in `weightspacelabs/theta-200M@0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5` (`5/5` core files match `verified.json` exactly).
- **LAPE provenance (reused cache + AMD XDNA2 NPU `Qwen3-Embedding-8B`, `0 MiB` GPU VRAM):** Reused `1/13` exact hit (`head.bias`, shape `(6,)`) directly from official `theta-200M/preprocessing/lape.safetensors` and computed the remaining `12/13` keys with local AMD Ryzen AI XDNA2 NPU `Qwen3-Embedding-8B` (revision `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`, `dim=512`, `31.3 s`, `0 MiB` GPU VRAM; independent parity check on 4 official `LAPEStore` keys `cos = 0.9643–0.9693`; `lape_sha256 = 7dc5d67856a6af9c70a3863b042d8381a12d48950ca4fb700a75c91a25c1c1e2`).
- **Retained unmodified failure under `transformers 5.11.0`:** Running unmodified `theta_preflight.py` against clean `c9470aa` raised `TypeError: ThetaConfig.__init__() missing 2 required positional arguments: 'd_model' and 'num_layers'` inside `transformers.PretrainedConfig.to_diff_dict()` (called during `logger.info` formatting). Setting the non-mutating in-memory attribute `ThetaConfig.has_no_defaults_at_init = True` in `phase_c_native_preflight.py` leaves `c9470aa` and `theta_preflight.py` byte-untouched and changes zero weights or math.
- **FP32 Native Qualification Results (BOTH CPU and RTX 5080 CUDA PASSED):**

| Metric | Native FP32 CPU (`1` thread) | Native FP32 CUDA (`RTX 5080`, `vramorama`) | Gate |
|---|---:|---:|---|
| Status | **`NATIVE_PREFLIGHT_PASSED`** | **`NATIVE_PREFLIGHT_PASSED`** | Pass |
| `public_decode_relative_error` | **`0.0`** | **`0.0`** | `<= 1e-5` |
| `jvp_norm` / `vjp_norm` | `0.03534` / `0.09014` | `0.03184` / `0.09721` | `> 1e-7` |
| `adjoint_relative_error` | **`1.11e-07`** | **`9.30e-06`** | `<= 0.1` |
| `finite_difference_relative_error` | **`0.00224`** (`0.22%`) | **`0.00311`** (`0.31%`) | `<= 0.1` |
| `deterministic` / `anchored_zero_exact` | `true` / `true` | `true` / `true` | `true` |
| `reconstruction_relative_error` | `0.3363` (`33.6%`) | `0.3363` (`33.6%`) | Measured |
| `target_weights` / `target_latent_coords` / `window` | `256` / `2,048` / `262,144` | `256` / `2,048` / `262,144` | Overcomplete (`8×`) |
| Wall Time / RSS / Peak CUDA VRAM | `142.0 s` / `3,468 MiB` / `0 MiB` | **`16.24 s`** / `1,697 MiB` / **`3,536.3 MiB`** | Measured |

---

## Phase D: Native Theta-200M Anchored Pullback-Metric Muon (`n = 24` Roots on RTX 5080 CUDA)

Full receipts: `receipts/phase_d_theta_muon_summary.json`, `receipts/phase_d_theta_muon_roots.json`. Executed on all `24` development roots (`3300..3323`) in native FP32 on RTX 5080 CUDA (`vramorama --vram 6000M`, `ridge = 1e-3`, `cg_steps = 12`, total wall `397.23 s`, `16.55 s/root`, peak `4,009.4 MiB` VRAM, `46` JVPs + `42` VJPs + `39` metric products + `4.2` line-search decodes/root). Every arm was matched to exact physical Frobenius displacement `0.0100` (`0.00991–0.01002`):

| Arm | Mean Worst-Depth Gain (`24` roots) | SD | Physical Fro | Curvature Residual | Paired Delta vs Ref (95% CI, pos/24) |
|---|---:|---:|---:|---:|---|
| *Unanchored Zero-Edit `f_Theta(z)`* | **`-5.951615`** | — | — | (`34.4%` recon err) | Proves anchoring is mandatory |
| `full_fro_maximin` (256-d) | `0.301112` | `0.0583` | `0.00998` | `0` (linear) | Full-space ceiling |
| `history_pca16` (all 64 local) | `0.243893` | `0.0621` | `0.00996` | `0` (linear) | — |
| `matched_random16` | `0.066471` | `0.0211` | `0.00996` | `0` (linear) | — |
| `theta_latent_euclidean_mean` | `0.179480` | `0.0730` | `0.01002` | `0.00946` | `-0.121788` vs `pb_maximin` (`0/24`) |
| `theta_latent_euclidean_maximin` | `0.206788` | `0.0559` | `0.01001` | `0.00897` | `-0.094480` vs `pb_maximin` (`0/24`) |
| `theta_pullback_mean` | `0.255389` | `0.0778` | `0.01000` | **`0.00254`** | `-0.045879` vs `pb_maximin` (`2/24`, `p = 3.59e-5`) |
| **`theta_pullback_maximin`** | **`0.301268`** | `0.0588` | `0.01001` | **`0.00254`** | **`+0.000156` vs `full` (`12/24`); `+0.234797` vs `rand` (`24/24`)** |
| `theta_conditioned_short4` (`z_Theta` kNN + `short4`) | `0.147671` | `0.0686` | `0.00991` | `0` (linear) | `+0.081200` vs `rand` (`24/24`), `+0.004187` vs `short_random16` |
| `theta_tangent_short4` (`[short4, Jx_l]` + `z_Theta` kNN) | `0.300626` | `0.0584` | `0.00998` | `0` (linear) | `+0.152955` vs `theta_conditioned_short4` (`24/24`) |

- **Critical Scope Finding (Overcomplete Chart vs Compression):**
  1. **Pullback metric geometry matters dramatically inside Theta's latent space:** `theta_pullback_maximin` beats `theta_latent_euclidean_maximin` by **`+0.094480`** (`24/24`, `p = 1.19e-7`), beats `theta_pullback_mean` by **`+0.045879`** (`22/24`, `p = 3.59e-5`), and cuts nonlinear finite-step curvature error **3.7×** (`0.00254` vs `0.00946`).
  2. **NOT a compression or cost win on `16×16`:** Because `out.weight` (`256` weights) expands into `16` padded weight tokens × `128` latent dims = **`2,048` latent coordinates (`8×` overcomplete)**, `H^{-1} q_l = (J^\top J + \lambda I)^{-1} J^\top g_l` simply inverts the overcomplete Jacobian back to full 256-d weight space (`0.3013` vs `0.3011`), at **`16.55 s/root`** and **`4,009 MiB` VRAM** vs `<5 ms` direct Frobenius. True sub-dimensional Theta compression requires wide matrices (`in_features >= 512`, where `256` weights map to `128` latent dims = `2×` compression).

---

## Phase E: Compact Learned Equivariant Tangent Predictor & DataGoblin Integration

Full receipts: `receipts/phase_e_learned_optimizer_summary.json`, `receipts/phase_e_learned_optimizer_roots.json`. Trained exclusively on `60` trajectory snapshots from the `12` prior roots (`1200..1211`); evaluated on all `24` independently initialized held-out development roots (`3300..3323`):

| Predictor / Baseline | Params | History | Infer (ms) | Mean Gain (`24` roots) | % of Full | vs `short_random16` (95% CI, pos/24, `p_Holm`) |
|---|---:|---|---:|---:|---:|---|
| `full` / `local_all16` / `local_last16` | — | `—` / `64` / `16` | — | `0.3011` / `0.2439` / `0.2291` | `100%` / `81.0%` / `76.1%` | Structural ceilings |
| `short_random16` / `short_conditioned16` | `0` | `4` | — | `0.1435` / `0.1478` | `47.7%` / `49.1%` | Ref / `+0.0043` (`13/24`) |
| `unlearned_k0_W_A_svd16` | `0` | `0` | `1.86` | `0.119559` | `39.7%` | `-0.0239` (`7/24`; `+0.0531` vs `random16`) |
| `phi_k0_W_A` | `34,480` | `0` | `1.56` | `0.139104` | `46.2%` | `-0.0044` (`+0.0195` over unlearned, `22/24`) |
| `phi_k0_W_A_zTheta` | `35,008` | `0` | `1.52` | `0.136631` | `45.4%` | `-0.0069` (`z_Theta`: `-0.0025`, `10/24`, `p_Holm = 1`) |
| `phi_k4_G_only` | `19,040` | `4` | `1.62` | `0.168619` | `56.0%` | `+0.0251` (`18/24`) |
| `unlearned_k4_W_A_G_svd16` | `0` | `4` | `2.35` | `0.190707` | `63.3%` | `+0.0472` (`20/24`) |
| **`phi_k4_W_A_G`** | **`43,280`** | **`4`** | **`1.96`** | **`0.218368`** | **`72.5%`** | **`+0.074884` (`[+0.0594, +0.0903]`, `24/24`, `p_Holm = 1.31e-6`)** |
| `phi_k4_W_A_G_zTheta` | `43,808` | `4` | `1.96` | `0.216739` | `72.0%` | `+0.073256` (`23/24`; `z_Theta`: `-0.0016`, `11/24`, `p_Holm = 1`) |
| `unlearned_k2_depth_W_A_G_svd16` | `0` | `2×3` | `1.92` | `0.202285` | `67.2%` | `+0.0588` (`21/24`) |
| **`phi_k2_depth_W_A_G`** | **`31,520`** | **`2×3`** | **`1.99`** | **`0.227965`** | **`75.7%`** | **`+0.084481` (`23/24`; vs `local_last16`: `-0.0011`, `13/24`)** |
| `phi_k2_depth_W_A_G_zTheta` | `32,048` | `2×3` | `1.99` | `0.227191` | `75.5%` | `+0.083708` (`23/24`; `z_Theta`: `-0.0008`, `12/24`, `p_Holm = 1`) |

- **Causal isolation:**
  1. `W+A` equivariant activation-covariance coupling adds **`+0.049748`** (`22/24`, `p_Holm = 2.51e-4`) over `G_only`.
  2. Learning $\Phi_\psi$ on 12 prior trajectories adds **`+0.027660`** at `k=4` (`20/24`, `p_Holm = 0.0077`) and **`+0.025680`** at `k=2_depth` (`22/24`, `p_Holm = 2.51e-4`) over unlearned SVD of the exact same atoms.
  3. Native `Theta-200M` latent $z_\Theta$ adds **`-0.0025` / `-0.0016` / `-0.0008`** (`p_Holm = 1.0` in all 3 regimes) — confirming local gauge-equivariant geometry completely subsumes `z_Theta` on this task.

### DataGoblin `DG-MUON-01` & GDK Hillclimb Integration Analysis (Read-Only Audit — Zero Production Changes)
Inspected `DataGoblin/AGENTS.md`, `DataGoblin-dg-muon-01/training/aleph_next/muon01/{optimizer_placement.py, probe.py}`, and `DataGoblin-gdk/{gdk/skills/datagoblin-hillclimb/SKILL.md, configs/hillclimb/lanes.json}`:
- **Existing DataGoblin contracts:** `DG-MUON-01` places PyTorch native `torch.optim.Muon(lr=2.5e-4, momentum=0.95, adjust_lr_fn="match_rms_adamw", wd=0.1)` strictly on the 98 hidden 2D matrices (`core`, `input_shell`, `answer`, `output_shell`) while pinning `embed.weight` and 1D norms to `AdamW` (hashed by `assignment_sha256`). `GDK` hillclimb (`schema: datagoblin.hillclimb.lanes.v1`) governs moves through allowlisted typed `Recipe` definitions, immutable ledger entries, `vramorama` resource specs, and calibration-only selection (`looped_modules` climbs `rlt_success_rate` with `min_delta = 0.02` on pinned seeds `7, 19, 91`; `research_loop` has `metric: null`, no promotion).
- **Integration verdict:** **No promotion into `looped_modules` or `DG-MUON-01` is justified by LMT-03.** Do NOT port `robust_ema` (refuted `0/24`) or `Theta-200M` latent conditioning (null `z_Theta` ablation; `8×` overcomplete cost on small layers). Any future DataGoblin test must enter first as a reviewed offline `research_loop` recipe (`tier: "offline"`, `metric: null`, `resources: {"ram": "3G"}`, `OMP_NUM_THREADS=1`) comparing (a) depth-normalized `mean_ema` vs `DG-MUON-01` Nesterov Muon on `core` recurrent blocks (`blocks.1..10`) and (b) gauge-equivariant $(W_t, A_t, G_{t-2:t})$ subspace preconditioning — preserving existing `AdamW` non-matrix placement and leaving `ordinary_test` / `ood_test` sealed.

---

## Pinned EvalMath Strict Preflight Verdicts (`bc45006d675378ab963aae42dd3270939e25e150`)

All 4 preflight reports executed via `preflight.py --strict --report` (`receipts/evalmath_report_*.json`; all gates remain strictly `BLOCKED` and `confirmation_authorized = false`):

| Preflight Report | Exit | Verdict | Gate | Mean Pilot Effect | Var. Floor | Min Sign Roots | Verbatim Reasons |
|---|---:|---|---|---:|---:|---:|---|
| `evalmath_report_phase_a_charts.json` | `2` | `PILOT_EFFECT_BELOW_FLOOR` | `BLOCKED` | `+0.00432` | `0.0500` | `7` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `pilot_effect_not_above_mechanistic_variation_floor` |
| `evalmath_report_phase_b_moving.json` | `2` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `-0.02166` | `0.0200` | `8` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `pilot_effect_not_above_mechanistic_variation_floor` |
| `evalmath_report_phase_d_theta.json` | `2` | `CALIBRATE_SHAMS` | `BLOCKED` | `+0.23480` | `0.0500` | `8` | `heldout_unsealed`, `sham_quantile_uncalibrated` |
| `evalmath_report_phase_e_predictor.json` | `2` | `CALIBRATE_SHAMS` | `BLOCKED` | `+0.07488` | `0.0500` | `8` | `heldout_unsealed`, `sham_quantile_uncalibrated` |

*Why `sham_quantile_uncalibrated` appears on all 4:* Per EvalMath `SKILL.md`, a nonparametric 95th-percentile / 95%-confidence sham tolerance bound requires at least **`59` independent sham roots**, whereas LMT-03 has `24` development roots and no sealed confirmation partition.

---

## Resource Measurements & Reproducibility

Full measurements: `RESOURCE_MEASUREMENTS.json`, `SOURCE_MANIFEST.json`, `SHA256SUMS.txt`.
- **Wall-clock & hardware:** Phase A `65.5 s` (CPU FP64), Phase A2 `~22 s` (CPU), Phase B `378.4 s` (CPU FP32) + CUDA smoke (`vramorama`, RTX 5080), Phase B2 `~20 s` (CPU), Phase C LAPE `31.3 s` (AMD XDNA2 NPU, `0 MiB` GPU VRAM), Phase C preflight `142.0 s` CPU (`3,468 MiB` RSS) / `16.24 s` RTX 5080 CUDA (`3,536 MiB` VRAM), 36-root FP32 `Theta-200M` encode `105.7 s` (12-thread CPU), Phase D 24-root native `Theta-200M` `397.2 s` on RTX 5080 CUDA (`4,009 MiB` peak VRAM), Phase E `~95 s` (CPU). **`0` Colab CUs.**
- **Regression tests:** `python -m unittest test_lmt03.py -v` (`7/7` pass, covering LMT-01/02/03 self-tests, Phase A2 descriptors, Phase C synthetic, Phase D anchored dose-matching, Phase E predictor + exact $O(16)\times O(16)$ gauge-equivariance proof, and audit scrub guards).
- **Replay commands (from `research/loop_muon_theta_03/`):**
  ```bash
  python gym.py --test-only
  python -m unittest test_lmt03.py -v
  python gym.py --lane charts --out /tmp/lmt03-charts-dev && python gym.py --audit /tmp/lmt03-charts-dev
  python gym.py --lane moving --device cpu --out /tmp/lmt03-moving-dev && python gym.py --audit /tmp/lmt03-moving-dev
  python phase_a2_conditioning.py --out /tmp/lmt03-a2
  python phase_b2_covariance.py --moving-dev /tmp/lmt03-moving-dev --out /tmp/lmt03-b2
  python phase_c_native_preflight.py --theta-src THETA_SRC_C9470AA --checkpoint THETA_200M_DIR --manifest THETA_MANIFEST --lape LAPE_SAFETENSORS --lape-sha256 LAPE_SHA --device cuda --out /tmp/lmt03-c.json
  python phase_d_theta_muon.py --theta-src THETA_SRC_C9470AA --checkpoint THETA_200M_DIR --manifest THETA_MANIFEST --lape LAPE_SAFETENSORS --lape-sha256 LAPE_SHA --latents-pt /tmp/lmt03-latents.pt --out /tmp/lmt03-d --device cuda --n-roots 24 --ridge 0.001 --cg-steps 12
  python phase_e_learned_optimizer.py --latents-pt /tmp/lmt03-latents.pt --charts-dev /tmp/lmt03-charts-dev --out /tmp/lmt03-e
  ```

---

## Next Justified Research Decision

1. **Pursue a `>=59`-root prospective confirmation design ONLY for the gauge-equivariant $(W_t, A_t, G_{t-2:t})$ compact predictor $\Phi_\psi$ (Phase E, zero Theta dependency) and depth-normalized `mean_ema` (Phase B)**, scaling up to a wide-matrix looped model (`d_model >= 512`, e.g., `512×512`) where (a) `Theta-200M` actually compresses weights (`2:1` instead of `8×` expansion) if a final wide-matrix Theta check is desired, and (b) multi-step training wall time compares $\Phi_\psi$ against full production Muon with matched step budgets.
2. **Retire** weight-spectrum kNN SVD transport (Phase A, `+0.0043`) and unweighted/unit-normalized depth maximin `robust_ema` (Phase B, `-0.0217`, `0/24` roots) from further scaling without loss-aware depth weighting.
