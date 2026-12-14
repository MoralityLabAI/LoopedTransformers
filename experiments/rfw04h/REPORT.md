# RFW-04H Execution Report (Hydrogen)

## Status Verdicts

| Lane | Verdict | Summary |
|---|---|---|
| CPU Qualification & Resume | `CPU_PARITY_PASS` | 7/7 `test_hybrid` unit tests pass (`torch 2.11.0+cu128` and `2.15.0+cpu`); parent `rfw04/gym.py --test-only` passes; 1,248-row smoke matches parent `rfw04` line-by-line and tensor-for-tensor; removing shard `19_control_82001.jsonl` and resuming reproduces identical `rows.jsonl` SHA-256. |
| GPU Lease Controller (RTX 5080) | `GPU_LEASE_QUALIFIED` | Under explicit owner authorization and `vramorama run` admission (`5` leases, `80 s` cumulative RFW reserved time vs `1,200 s` budget, `0%` primary-job degradation), both **writers** (`rfw04h-cuda-qual-v3`, `6.359 s`, `24.0 MiB` PyTorch reserve, `262 MiB` whole-card VRAM, CPU shadow `1.95e-4 <= 2e-4`) and **editors** (`rfw04h-cuda-editors-smoke`, `7.766 s`, `22.0 MiB` reserve, CPU shadow `3.87e-7 <= 2e-4`) were physically accepted on RTX 5080 with seamless CPU fallback and optimizer continuity. |
| Native AMD XDNA2 NPU | `NPU_NATIVE_DISPATCH_VERIFIED` / `NPU_NATIVE_PARITY_FAIL` / `NPU_HRX_MCDM_ABSENT_LOCAL` | HRX/MCDM runtime package (`hrx-release.zip` / `hrx-native.exe` / `hrx.dll`) absent locally. Live physical AMD XDNA2 (`[00c7:00:01.1] NPU Strix`) executed via installed `xdna2_deli_npu.dll` + `mm.xclbin` + Windows XRT 2.19.0 (`288/288` hardware completions across 6 dev checkpoints, `Err=0`, `0 MiB` VRAM). Strict FP32 parity gate (`atol=1e-3, rtol=1e-2, cos>=0.999`) fails under native AIE2P block-8 BFP16 arithmetic (`min_cos=0.99794..0.99904`, `max_abs=0.019..0.095`), and CPU is 6.6x–10.1x faster on transfer-inclusive latency. CPU remains scientific authority. |
| RFW-04 Development Grid | `RFW04H_DEV_COMPLETE` | Complete 479,232-row grid completed in **both** pure-CPU (`rfw04h-dev`, `342.43 s`) and hybrid CUDA+CPU (`rfw04h-cuda-qual-v3`, `222.41 s` supervised / `213 s` hybrid), each passing `rfw04/report.py`. |
| Scientific & Engineering Gates | `PILOT_SIGNAL_ABOVE_FLOOR` / `ENGINEERING_FAIL` / `EVALMATH_BLOCKED` (`SEAL_FRESH_CONFIRMATION`) | Primary retention H3 suffix flip `44.34%` (+41.31 pp over worst matched sham, 95/95 sham upper bound `8.33 pp`), clearing 10 pp floor & 30 pp target. Engineering gate fails: `editor - margin` root mean `+4.30 pp` (`+4.33 pp` hybrid) (< 5.0 pp) and H3 collateral `2.84% / 2.95% / 3.04%` (`2.86%` fit 19 hybrid) (> 2.0% ceiling). EvalMath strict preflight exits 2 (`heldout_unsealed`, confirmation remains sealed). |

---

## 1. Host, Resource Controller, and Telemetry (Hydrogen)

- **Host:** Windows 11 Home (NT 26300, x86_64), AMD Ryzen AI 9 365 w/ Radeon 880M (20 logical cores), 48,248 MiB physical RAM (23,209 MiB available at start), 96,002 MiB commit limit (38,396 MiB committed at start).
- **Discrete GPU:** NVIDIA GeForce RTX 5080 Laptop GPU (`GPU-6c499b52-b2a0-9846-0494-02333e4d10ee`, 16,003 MiB VRAM, driver 621.47 / `32.0.16.2147`).
- **NPU:** AMD NPU Strix (`PCI\VEN_1022&DEV_17F0`, BDF `00c7:00:01.1`, PnP status `OK`, XRT `2.19.0`, NPU driver `32.0.203.314`, firmware `1.0.21.43`).
- **GPU Controller & Lease Telemetry (`vramorama`):**
  - Pre/post `vramorama ps` / `vramorama leases`: `0 MiB` used of `16,003 MiB`, `15,491 MiB` available (after 512 MiB headroom), `0` primary GPU workloads present (`0.0%` interference).
  - Under owner authorization, `vramorama run --vram 512M` admitted five bounded runs (`6b77447f`, `1006478a`, `072f4017`, `f3b46377`, `3ea1e8c2`), enforcing commit-charge (`<= 92%`) and power-cap gating (`106-110 W` enforced vs `80 W` default, `ok`).
- **Memory & Wall Budget Compliance:** Measured smoke peak RSS `590.63 MiB` (limit `4,096 MiB` / 4 GiB); full dev runs completed in `342.43 s` (CPU) and `222.41 s` (hybrid CUDA+CPU) vs 4-hour budget.

See [host_environment.json](receipts/host_environment.json), [gpu_controller_receipt.json](receipts/gpu_controller_receipt.json), and [cuda_qualification.json](receipts/cuda_qualification.json).

---

## 2. RTX 5080 CUDA Lease Qualification & Hardware Findings

1. **PyTorch 2.11 `weights_only=True` Serialization Fix (`hybrid.py`):**
   - First physical CUDA run (`rfw04h-cuda-qual`, `vramorama` lease `6b77447f`, RFW lease `b8a40bcc-...`) ran on RTX 5080 (peaking at `262 MiB` whole-card VRAM over `~14.2 s`), then `Manager.chunk()` rejected `gpu_result.pt` because `worker()` serialized `torch.__version__` (`torch.torch_version.TorchVersion` subclass) under `torch.load(..., weights_only=True)`.
   - `Manager.chunk()` quarantined the cooperative lock, fell back to CPU, and completed all 479,232 rows cleanly.
   - Fixed `hybrid.py` (`str(torch.__version__)`) and added `test_torch_version_weights_only_roundtrip` in `test_hybrid.py` (`7/7` pass).
2. **4-Step Recurrent Writer Divergence Boundary (`rfw04h-cuda-qual-v2`):**
   - Under `vramorama` lease `1006478a` (`e84b5b99-...`), `writers` `--chunk 4` on RTX 5080 (`sm_120`, `allow_tf32=False`) diverged from CPU by `max_abs = 4.27e-4` (`> 2e-4` shadow gate), triggering `gpu_disabled_owner_review` and clean CPU fallback across 479,232 rows.
   - Direct diagnostic (`vramorama` lease `072f4017`) isolated the exact boundary: `writers stop=1` passes (`max_abs = 1.95e-4`), `writers stop=4` diverges (`4.21e-4` model, `7.52e-6` optimizer), `editors stop=1` (`4.37e-5`) and `editors stop=4` (`4.37e-5`) both pass.
3. **Accepted Writers & Editors Physical CUDA Leases:**
   - **Writers (`rfw04h-cuda-qual-v3`, `chunk=1`):** `vramorama` lease `f3b46377` / RFW lease `2febf84c-e874-4f22-a360-cac869682d32` (`fit=19`, `step 0->1`): **`status = "accepted"`**, `elapsed_s = 6.359 s`, `peak_reserved = 24.0 MiB` (`25,165,824` bytes), external watchdog peak whole-GPU VRAM `262 MiB` (`<= 1,024 MiB`), `cpu_shadow_max_abs = 1.9504e-4 <= 2e-4`, `after.free_mib = 16003`. Seamlessly continued on CPU for 191 writer steps and all 479,232 rows (`report.py` PASS).
   - **Editors (`rfw04h-cuda-editors-smoke`, `chunk=1`):** `vramorama` lease `3ea1e8c2` / RFW lease `6f5efc4c-f21b-4d7d-bee5-d37e25cc352e` (`fit=19`, `step 0->1`, all 4 editor arms): **`status = "accepted"`**, `elapsed_s = 7.766 s`, `peak_reserved = 22.0 MiB` (`23,068,672` bytes), `cpu_shadow_max_abs = 3.874e-7 <= 2e-4`, `after.free_mib = 16003`. Seamlessly continued on CPU to `1,248`-row smoke PASS.

---

## 3. CPU Qualification, Resume Test, and Backend Benchmarks

| Backend Path | Workload | Measured Timing | Notes |
|---|---|---|---|
| CPU (`--threads 1`, FP32) | 1-step / 4-step writer | `0.778 s` / `0.320–2.74 s` | Full dev grid `342.43 s` (`5.71 min`). |
| CPU (`--threads 1`, FP32) | 1-step / 4-step editor | `0.090 s` / `0.483 s` | Exact FP32 scientific authority. |
| CPU (`--threads 4`, FP32) | 4-step writer / editor / 1-root audit | `0.25 s` / `0.39 s` / `0.31 s` | Estimated full dev grid `~3.2 min`. |
| CPU (`--threads 1`, FP32) | Frozen editor 12x (`64x25` MLP) | `4.56 ms` (`0.16–1.37 ms/call`) | Exact FP32 parity. |
| RTX 5080 CUDA (`512 MiB` lease) | 1-step writer / 1-step editor worker | `6.359 s` (`2.607 s` in-proc) / `7.766 s` (`4.528 s` in-proc) | `24 MiB` PyTorch reserve, `262 MiB` whole-card VRAM; 4-step in-proc `0.648 s` writer / `1.111 s` editor vs CPU `0.320 s` / `0.483 s`. CPU is `2.0x–3.3x` faster even without subprocess/lease overhead. |
| AMD XDNA2 NPU (`mm.xclbin` BFP16) | Frozen editor 12x (`64x25` padded `256x512x512`) | `30.0–46.0 ms` (+ `166–206 ms` init, `5–11 ms` pack/sync) | `0 MiB` GPU VRAM; CPU `6.6x–10.1x` faster on tiny-MLP forward pass. |

See [benchmarks.json](receipts/benchmarks.json).

---

## 4. Native AMD XDNA2 NPU Qualification

- **HRX/MCDM Blocker:** Local workspace `dg-xdna-windows-hrx/Agonist/xdna_loop` contains `windows_qualify.py` and `hrx_native.cc`, but the CI package `xdna-windows-operator` (`hrx-release.zip`, `hrx-native.exe`, `hrx.dll`) is not present on Hydrogen (`README.md`: no runtime/model download).
- **Equivalent Native Windows XDNA2 Dispatch:** Tested installed `xdna2_deli_npu.dll` + FLM `mm.xclbin` over Windows XRT `2.19.0` on `[00c7:00:01.1] NPU Strix` (`npu_bridge.py` inputs isolated from `reference_cpu.json`).
  - **Operator Placement:** Dense linear projections (`enc.0`, `enc.2`, `response`, `predict`) zero-padded to `[256, 512, 512]` and tiled `[N/8, 8, K/8, 8]` executed on physical XDNA2 AIE2P tiles via `xdna2_run_gemm_bf16`; biases, exact `erf` GELU, L2 normalization, and concatenation executed on CPU FP32.
  - **Physical Hardware Evidence:**
    - Smoke (`19_control.pt`): `49` `mm_calls`, `46.02 ms` transfer-inclusive (`12` editor calls), `gpu_vram = 0, 0`, `min_cos = 0.99981..0.99989 >= 0.999`, `response_max_abs = 0.0034..0.0047`.
    - Full-run 6 checkpoints (`19/29/39` x `control/retention`): Live `xrt-smi examine -r aie-partitions` captured during open context showed `PID 49576`, `Ctx ID 117`, `Active`, `Instr BO 352 KB`, `Columns [0..7]`, `Sub = 288`, `Compl = 288`, `Err = 0`, `gpu_vram = 0, 0`. Transfer-inclusive 12-call latency: `30.02–35.01 ms`; `min_cos = 0.99794..0.99904`, `max_abs = 0.0193..0.0950`, `numeric_pass = false` due to hardware AIE2P block-8 BFP16 arithmetic (`2^-8` alongside `1.0` inside an 8-element K-block rounds to `0.0`). See [npu_dev_receipt.json](receipts/npu_dev_receipt.json).

---

## 5. Full RFW-04 Development Grid & Scientific Findings

- **Complete Grid:** `479,232` unique rows (`3 fits: 19/29/39`, `2 writers: control/retention`, `64 roots: 82000..82063`, `16 episodes/fit`, `13 arms`, `3 horizons: 1/3/6`, `2 stages: immediate/suffix`), `rfw04/report.py` PASS.
- **Physical Doses (matched within each fit):** fit 19 `10.9087`, fit 29 `11.5247`, fit 39 `11.4655`.

### Suffix-Stage Results (CPU Baseline, Mean Across 3 Fits)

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
- **Engineering Gate Verdict:** **FAIL** — CPU baseline `editor_vs_margin_root_mean = +4.30 pp` (`0.04296875`), hybrid `rfw04h-cuda-qual-v3` `+4.33 pp` (`0.04329427`), both `< 0.05` target; H3 retention collateral = `2.84%` (`2.86%` hybrid fit 19), `2.95%`, `3.04%`, all exceeding `2.0%` ceiling.
- **EvalMath Preflight Verdict (`--strict --report`, exit 2):** `verdict = SEAL_FRESH_CONFIRMATION`, `pilot_observation = PILOT_SIGNAL_ABOVE_FLOOR`, `statistical_gate = BLOCKED`, `reasons = ["heldout_unsealed"]`, `confirmation_authorized = false`.
- **Further Data Needed:** Confirmation cannot be authorized until (a) an independent sealed confirmation population (`>= 128` fresh roots) is registered, and (b) editor/dose/collateral design is improved to clear both `editor - margin >= 5.0 pp` and `collateral <= 2.0%` per fit (or engineering gates are revised prior to registration).

---

## 6. Deliverables & Provenance

- Shareable source, compact receipts, schedule, CUDA/NPU receipts, compressed raw rows (`rows.jsonl.gz`, 6.20 MB), and `rfw04h_replay_bundle.zip` are committed in `experiments/rfw04h/`.
- Uncompressed `rows.jsonl` (`123,607,346` bytes) and `rows_cuda_hybrid_v3.jsonl` (`123,607,346` bytes) plus receipts are hosted on Hugging Face (`AlephFunk/moralitylab-public-receipts/manifests/rfw04h_dev_20261214/`), indexed in [hf_manifest.json](receipts/hf_manifest.json).
- All artifact checksums are recorded in [SHA256SUMS](SHA256SUMS).
