# RFW-04H Execution Report (Hydrogen)

## Status Verdicts

| Lane | Verdict | Summary |
|---|---|---|
| CPU Qualification & Resume | `CPU_PARITY_PASS` | 6/6 `test_hybrid` unit tests pass; parent `rfw04/gym.py --test-only` passes; 1,248-row smoke matches parent `rfw04` line-by-line and tensor-for-tensor; removing shard `19_control_82001.jsonl` and resuming reproduces identical `rows.jsonl` SHA-256. |
| GPU Lease Controller (RTX 5080) | `GPU_LEASE_BLOCKED` | No explicit owner-controlled `--permit-dir` grant or active OpenSilico RFW-04H admission controller on host (`vramorama` shows 0 leases, 0 MiB used). No grants manufactured; 0 s GPU lease time consumed; 0% primary-job interference. |
| Native AMD XDNA2 NPU | `NPU_NATIVE_DISPATCH_VERIFIED` / `NPU_NATIVE_PARITY_FAIL` / `NPU_HRX_MCDM_ABSENT_LOCAL` | HRX/MCDM runtime package (`hrx-release.zip` / `hrx-native.exe` / `hrx.dll`) absent locally. Live physical AMD XDNA2 (`[00c7:00:01.1] NPU Strix`) executed via installed `xdna2_deli_npu.dll` + `mm.xclbin` + Windows XRT 2.19.0 (`288/288` hardware completions across 6 dev checkpoints, `Err=0`, `0 MiB` VRAM). Strict FP32 parity gate (`atol=1e-3, rtol=1e-2, cos>=0.999`) fails under native AIE2P block-8 BFP16 arithmetic (`min_cos=0.99794..0.99904`, `max_abs=0.019..0.095`), and CPU is 6.6x–10.1x faster on transfer-inclusive latency. CPU remains scientific authority. |
| RFW-04 Development Grid | `RFW04H_DEV_COMPLETE` | Complete 479,232-row grid (`3 fits x 2 writers x 64 roots x 16 episodes x 13 interventions x 3 horizons x 2 stages`) completed on CPU in 342.43 s (335.61 s session) with `rfw04/report.py` PASS. |
| Scientific & Engineering Gates | `PILOT_SIGNAL_ABOVE_FLOOR` / `ENGINEERING_FAIL` / `EVALMATH_BLOCKED` (`SEAL_FRESH_CONFIRMATION`) | Primary retention H3 suffix flip `44.34%` (+41.31 pp over worst matched sham, 95/95 sham upper bound `8.33 pp`), clearing 10 pp floor & 30 pp target. Engineering gate fails: `editor - margin` root mean `+4.30 pp` (< 5.0 pp) and H3 collateral `2.84% / 2.95% / 3.04%` (> 2.0% ceiling). EvalMath strict preflight exits 2 (`heldout_unsealed`, confirmation remains sealed). |

---

## 1. Host, Resource Controller, and Telemetry (Hydrogen)

- **Host:** Windows 11 Home (NT 26300, x86_64), AMD Ryzen AI 9 365 w/ Radeon 880M (20 logical cores), 48,248 MiB physical RAM (23,209 MiB available at start), 96,002 MiB commit limit (38,396 MiB committed at start).
- **Discrete GPU:** NVIDIA GeForce RTX 5080 Laptop GPU (`GPU-6c499b52-b2a0-9846-0494-02333e4d10ee`, 16,003 MiB VRAM, driver 621.47 / `32.0.16.2147`).
- **NPU:** AMD NPU Strix (`PCI\VEN_1022&DEV_17F0`, BDF `00c7:00:01.1`, PnP status `OK`, XRT `2.19.0`, NPU driver `32.0.203.314`, firmware `1.0.21.43`).
- **GPU Controller Inspection (`vramorama` & OpenSilico):**
  - `vramorama ps` / `vramorama leases`: `0 MiB` used of `16,003 MiB`, `15,491 MiB` available (after 512 MiB headroom), `0` active leases, `0` compute processes (`primary_gpu_workload_present = false`).
  - `opensilico`: static checkout only; no active RFW-04H lease server or owner-controlled `--permit-dir` grant present on host.
  - Per policy, no synthetic grant was issued and no CUDA worker was launched (`gpu_reserved_seconds = 0`, `degradation_pct = 0.0`).
- **Memory & Wall Budget Compliance:** Measured smoke peak RSS `590.63 MiB` (limit `4,096 MiB` / 4 GiB); full dev run duration `342.43 s` (limit 4 hours).

See [host_environment.json](receipts/host_environment.json) and [gpu_controller_receipt.json](receipts/gpu_controller_receipt.json).

---

## 2. CPU Qualification, Resume Test, and Path Benchmarks

1. **Unit & Parent Tests:**
   - `test_hybrid.py`: 6/6 tests passed in both `torch 2.11.0+cu128` (`3.386 s`) and `torch 2.15.0+cpu` (`5.334 s`).
   - `rfw04/gym.py --test-only`: PASS (labels, suffix parity, geometry, gradients, gauge, matched-dose controls).
2. **Smoke Replay & Resume:**
   - `hybrid.py run --smoke --chunk 1` completed in `8.56 s`, `rfw04/report.py` passed (`1,248` rows).
   - Output `rows.jsonl` matched parent `rfw04` line-for-line (`1,248/1,248` lines identical) and `19_control.pt` matched exact tensor equality; LF-normalized `summary.json` matched `QUALIFICATION.md` SHA-256 `ba4070de91bdb5cc6def68aedc7b7b397a4e8a086b5b533a5e5ad068a0e80ecb`.
   - Deleting `19_control_82001.jsonl` + `rows.jsonl` and resuming reproduced identical `rows.jsonl` SHA-256 (`8DE6BAFACDBB854EBCB9DEB1E992D7BDB5838F8FAEECDA951939BA9BBFA70CDB` on Windows CRLF).
3. **Backend Benchmarks (see [benchmarks.json](receipts/benchmarks.json)):**

| Backend Path | Workload | Measured Timing | Notes |
|---|---|---|---|
| CPU (`--threads 1`, FP32) | 4-step writer / editor / 1-root audit | `2.74 s` / `0.44 s` / `0.32 s` | Full dev grid completed in `342.43 s` (`5.71 min`). |
| CPU (`--threads 4`, FP32) | 4-step writer / editor / 1-root audit | `0.25 s` / `0.39 s` / `0.31 s` | Estimated full dev grid `~3.2 min`. |
| CPU (`--threads 1`, FP32) | Frozen editor 12x (`64x25` MLP) | `4.56 ms` (`0.16–1.37 ms/call`) | Exact FP32 scientific authority. |
| AMD XDNA2 NPU (`mm.xclbin` BFP16) | Frozen editor 12x (`64x25` padded `256x512x512`) | `30.0–46.0 ms` (+ `166–206 ms` init, `5–11 ms` pack/sync) | `0 MiB` GPU VRAM; host-NPU DMA & tile padding overhead makes CPU `6.6x–10.1x` faster. |
| RTX 5080 CUDA Lease (`20 s`, `512 MiB`) | 4-step chunk | Not invoked (`GPU_LEASE_BLOCKED`) | Subprocess spawn + `torch.save`/`load` + shadow check + 20 s lease cooldown (`200 s` interval) exceeds `0.25–2.74 s` CPU chunk time. |

---

## 3. Native AMD XDNA2 NPU Qualification

- **HRX/MCDM Blocker:** Local workspace `dg-xdna-windows-hrx/Agonist/xdna_loop` contains `windows_qualify.py` and `hrx_native.cc`, but the CI package `xdna-windows-operator` (`hrx-release.zip`, `hrx-native.exe`, `hrx.dll`) is not present on Hydrogen.
- **Equivalent Native Windows XDNA2 Dispatch:** Tested installed `xdna2_deli_npu.dll` + FLM `mm.xclbin` over Windows XRT `2.19.0` on `[00c7:00:01.1] NPU Strix` (`npu_bridge.py` inputs kept isolated from `reference_cpu.json`).
  - **Operator Placement:** Dense linear projections (`enc.0`, `enc.2`, `response`, `predict`) zero-padded to `[256, 512, 512]` and tiled `[N/8, 8, K/8, 8]` executed on physical XDNA2 AIE2P tiles via `xdna2_run_gemm_bf16`; biases, exact `erf` GELU, L2 normalization, and concatenation executed on CPU FP32.
  - **Physical Hardware Evidence:**
    - Smoke (`19_control.pt`): `49` `mm_calls`, `46.02 ms` transfer-inclusive (`12` editor calls), `gpu_vram = 0, 0`. `min_cos = 0.99981..0.99989 >= 0.999`, `response_max_abs = 0.0034..0.0047` (fails `atol=1e-3`).
    - Full-run 6 checkpoints (`19/29/39` x `control/retention`): Live `xrt-smi examine -r aie-partitions` captured during open context showed `PID 49576`, `Ctx ID 117`, `Active`, `Instr BO 352 KB`, `Columns [0..7]`, `Sub = 288`, `Compl = 288`, `Err = 0`, `gpu_vram = 0, 0`. Transfer-inclusive 12-call latency: `30.02–35.01 ms`.
  - **Numeric Parity Across All 6 Dev Checkpoints (see [npu_dev_receipt.json](receipts/npu_dev_receipt.json)):**
    - `19_control`: `min_cos = 0.999019`, `max_resp_abs = 0.022498`, `max_pred_abs = 0.049473`, `numeric_pass = false`
    - `19_retention`: `min_cos = 0.998707`, `max_resp_abs = 0.022209`, `max_pred_abs = 0.049290`, `numeric_pass = false`
    - `29_control`: `min_cos = 0.997940`, `max_resp_abs = 0.038585`, `max_pred_abs = 0.081461`, `numeric_pass = false`
    - `29_retention`: `min_cos = 0.998630`, `max_resp_abs = 0.028210`, `max_pred_abs = 0.094981`, `numeric_pass = false`
    - `39_control`: `min_cos = 0.999041`, `max_resp_abs = 0.025709`, `max_pred_abs = 0.039534`, `numeric_pass = false`
    - `39_retention`: `min_cos = 0.998714`, `max_resp_abs = 0.019267`, `max_pred_abs = 0.040983`, `numeric_pass = false`
  - **Root Cause:** AIE2P `mm.xclbin` uses hardware block-8 BFP16 (7 magnitude bits shared per 8 K-elements) and BF16 output accumulation, confirmed by isolated hardware probes (`2^-8` alongside `1.0` inside an 8-element K-block rounds to `0.0`).

---

## 4. Full RFW-04 Development Grid & Scientific Findings

- **Complete Grid:** `479,232` unique rows (`3 fits: 19/29/39`, `2 writers: control/retention`, `64 roots: 82000..82063`, `16 episodes/fit`, `13 arms`, `3 horizons: 1/3/6`, `2 stages: immediate/suffix`), `rfw04/report.py` PASS.
- **Physical Doses (matched within each fit):** fit 19 `10.9087`, fit 29 `11.5247`, fit 39 `11.4655`.

### Suffix-Stage Results (Mean Across 3 Fits)

| Writer | Horizon | `editor` Flip / Joint / Collat | `jepa` Flip / Joint / Collat | `margin` Flip / Collat | `future_grad` Flip / Collat | Worst Matched Sham (`random2` / `editor_wrong`) |
|---|---|---|---|---|---|---|
| `retention` | H1 | 68.07% / 55.37% / 1.93% | 67.94% / 55.14% / 1.98% | 66.67% / 1.76% | 74.15% / 2.23% | 2.73% (`random2`) |
| `retention` | **H3 (Primary)** | **44.34%** / 30.40% / **2.94%** | 44.08% / 30.14% / 2.95% | **40.04%** / 2.74% | 49.19% / 3.45% | **2.12%** (`random2`) |
| `retention` | H6 | 25.23% / 15.98% / 2.99% | 25.07% / 15.85% / 3.02% | 22.88% / 2.73% | 28.68% / 3.55% | 1.33% (`random2`) |
| `control` | H1 | 62.27% / 54.92% / 1.29% | 62.17% / 54.85% / 1.28% | 62.60% / 1.15% | 70.70% / 1.34% | 1.76% (`random2`) |
| `control` | H3 | 37.70% / 29.56% / 1.93% | 37.86% / 29.59% / 1.93% | 35.58% / 1.71% | 44.08% / 2.23% | 1.69% (`random2`) |
| `control` | H6 | 20.70% / 14.97% / 1.96% | 20.74% / 15.07% / 1.96% | 19.66% / 1.86% | 24.93% / 2.35% | 1.46% (`random2`) |

### Engineering & EvalMath Mechanistic-Power Preflight Contract

- **Experimental Unit (`unit`):** Dictionary root averaged over 3 fixed fits (16 episodes/fit = 48 episodes/unit).
- **`n_units` / `n_cases`:** `64` independent development roots (`82000..82063`); `3,072` scored cases per arm-horizon-writer (`479,232` total grid rows).
- **Primary Contrast:** Retention writer, ordinary suffix-trained `editor`, horizon 3, suffix stage vs strongest matched sham (`max(editor_wrong, random1, random2)` per root).
- **Physical Dose:** Per-fit median capped natural-donor norm (`10.9087`, `11.5247`, `11.4655`), rank-one protected subspace (`rho=10`, protection residual `< 5e-5`).
- **Scientific Variation Floor & Sham Floor:** Scientific floor `10.0 pp` (`0.10`), target `30.0 pp` (`0.30`), measurement resolution `1/48` (`0.02083`). Nonparametric 95/95 upper sham tolerance bound at order statistic rank `64/64` = `8.33 pp` (`0.08333`).
- **Planned & Actual Comparisons:** `4` planned comparisons; all `13` intervention arms and `3` horizons retained and archived.
- **Measured Effect & Resolution/Power:** `mean_pilot_effect = +41.31 pp` (`0.4130859375`), `pilot_world_sigma = 0.1000`, `approx_resolvable_effect = 12.95 pp`, `minimum_exact_sign_test_roots = 7`, `approx_worlds_for_80pct_power = 7`, `confirm_units_planned = 128`.
- **Readout Selection Exposure:** Development-only roots (`82000..82063`), `heldout_sealed = false`, no sealed ARG or confirmation data opened.
- **Causal Controls:** Matched-dose `editor_wrong` (`0.75%`), `random1` (`1.69%`), `random2` (`2.12%`), `margin` (`40.04%`), `margin_wrong` (`2.60%`), `future_grad` (`49.19%`), `future_wrong` (`0.98%`), `oracle` (`39.94%`), `natural` (`41.41%`), `identity` (`0.00%`).
- **Engineering Gate Verdict:** **FAIL** — `editor_vs_margin_root_mean = +4.30 pp` (`0.04296875 < 0.05` target), H3 retention collateral = `2.84%` (fit 19), `2.95%` (fit 29), `3.04%` (fit 39), all exceeding `2.0%` ceiling.
- **EvalMath Preflight Verdict (`--strict --report`, exit 2):** `verdict = SEAL_FRESH_CONFIRMATION`, `pilot_observation = PILOT_SIGNAL_ABOVE_FLOOR`, `statistical_gate = BLOCKED`, `reasons = ["heldout_unsealed"]`, `confirmation_authorized = false`.
- **Further Data Needed:** Confirmation cannot be authorized until (a) an independent sealed confirmation population (`>= 128` fresh roots) is registered, and (b) editor/dose/collateral design is improved to clear both `editor - margin >= 5.0 pp` and `collateral <= 2.0%` per fit (or engineering gates are revised prior to registration).

---

## 5. Deliverables & Provenance

- Compact receipts, schedule, parity logs, compressed raw rows (`rows.jsonl.gz`, 6.20 MB), and `rfw04h_replay_bundle.zip` are committed in `experiments/rfw04h/`.
- Uncompressed `rows.jsonl` (`123,607,346` bytes > 100 MB) and companion receipts are hosted on Hugging Face (`AlephFunk/moralitylab-public-receipts/manifests/rfw04h_dev_20261214/`), indexed in [hf_manifest.json](receipts/hf_manifest.json).
- All artifact checksums are recorded in [SHA256SUMS](SHA256SUMS).
