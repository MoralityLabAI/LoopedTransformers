# RFW-04H Execution Journal (Hydrogen)

All timestamps local (`+08:00`, 2026-12-14).

## 15:47–15:52 — Host Inspection, Worktree Setup & CPU Qualification Replay
- Inspected host hardware and GPU/NPU controllers:
  - GPU: NVIDIA GeForce RTX 5080 Laptop GPU (`GPU-6c499b52-b2a0-9846-0494-02333e4d10ee`), `vramorama ps/leases` showed `0 MiB` used, `0` active leases, `0` compute processes, `sw_power_cap` clock event idle at 21 W.
  - OpenSilico: static checkout present; no active RFW-04H admission controller or `--permit-dir` grant directory exists on host.
  - NPU: AMD NPU Strix (`PCI\VEN_1022&DEV_17F0`, BDF `00c7:00:01.1`), status `OK`, XRT `2.19.0`, NPU driver `32.0.203.314`, firmware `1.0.21.43`.
  - HRX/MCDM check: `dg-xdna-windows-hrx/Agonist/xdna_loop` contains `windows_qualify.py` and `hrx_native.cc`, but `hrx-release.zip` / `hrx-native.exe` / `hrx.dll` are absent locally.
  - Equivalent NPU runtime check: `Dexy-s-NPU-Runners/shared/xdna2-deli-engine/native/build/xdna2_deli_npu.dll` + FLM `xclbins` present and opened live XDNA2 device cleanly.
- Created clean worktree on `research/rfw-04h` at pinned commit `8149961794c4d9bd9f6760dbe81774c284cdda34`.
- Ran `python -m unittest -v test_hybrid`: 6/6 passed in `laco-venv` (`torch 2.11.0+cu128`, `3.386 s`) and default Python (`torch 2.15.0+cpu`, `5.334 s`).
- Ran `hybrid.py run --smoke --chunk 1` (`8.56 s`) and `rfw04/report.py`: `PASS: 1248 unique rows`. Verified line-for-line equality with `rfw04/gym.py --smoke` and exact tensor equality on `19_control.pt`; LF-normalized `summary.json` matched `QUALIFICATION.md` (`ba4070de91bdb5cc6def68aedc7b7b397a4e8a086b5b533a5e5ad068a0e80ecb`).

## 15:53–15:56 — Resume Verification, Benchmarks & Smoke NPU Dispatch
- Deleted shard `19_control_82001.jsonl` + `rows.jsonl`, resumed `hybrid.py run --smoke --chunk 1`: exact SHA-256 match (`8DE6BAFACDBB854EBCB9DEB1E992D7BDB5838F8FAEECDA951939BA9BBFA70CDB`) and `report.py` PASS.
- Benchmarked CPU 1-thread vs 4-thread on dev chunk (`batch=16, chunk=4`):
  - 1 thread: writer 4 steps `2.74 s`, editor 4 steps `0.44 s`, 1-root audit `0.32 s` (est. full grid `9.3 min`).
  - 4 threads: writer 4 steps `0.25 s`, editor 4 steps `0.39 s`, 1-root audit `0.31 s` (est. full grid `3.2 min`).
- Probed `mm.xclbin` (`xdna2_run_gemm_bf16`) weight tile layout `[N/8, 8, K/8, 8]` via `dequant.xclbin` output mapping and verified hardware BFP16 block-8 quantization behavior (`2^-8` alongside `1.0` within an 8-element K-block rounds to `0.0`).
- Ran smoke NPU export + CPU fixture (`numeric_pass=true`) + live AMD XDNA2 NPU execution (`49` `mm_calls`, `46.02 ms` transfer-inclusive vs `4.56 ms` CPU 1-thread, `0 MiB` GPU VRAM, `cos=0.99981..0.99989`, `max_abs=0.0034..0.0047`, `numeric_pass=false` at `atol=1e-3`).

## 15:56–16:03 — Full RFW-04 Development Grid & Gates
- Verified `rfw04/gym.py --test-only` PASS.
- Captured pre-run VRAMorama / `nvidia-smi` / `xrt-smi` telemetry; confirmed `GPU_LEASE_BLOCKED` (no owner permit/admission).
- Executed full `hybrid.py run --out rfw04h-dev --run-id rfw04h-dev --chunk 4 --hours 3.5 --threads 1`:
  - Completed all 3 fits (`19/29/39`), 64 roots, 13 interventions, 3 horizons, 2 stages in `342.43 s` (`335.61 s` session).
- Executed `rfw04/report.py --run rfw04h-dev`: `PASS: 479232 unique rows, complete paired grid, checkpoint hashes, endpoint and matched dose/protection`.
- Observed `development_gate.json`: `editor_vs_margin_root_mean = 0.04296875` (< `0.05`), `collateral_by_fit = {19: 0.02842, 29: 0.02947, 39: 0.03037}` (> `0.02`), `engineering_pass = false`.
- Executed EvalMath `preflight.py --pilot pilot.json --strict --report`: exit code `2` (expected on unsealed confirmation), `verdict = SEAL_FRESH_CONFIRMATION`, `pilot_observation = PILOT_SIGNAL_ABOVE_FLOOR`, `mean_pilot_effect = 0.4130859375`, `upper_sham_quantile = 0.08333333333333333`.

## 16:03–16:08 — Full-Checkpoint NPU Dispatch, HF Upload & Replay Bundle
- Exported all 6 full-run checkpoints (`19/29/39` x `control/retention`) via `npu_bridge.py` and executed all 6 on live AMD XDNA2 NPU (`mm.xclbin`):
  - Captured live `xrt-smi examine -r aie-partitions` during open context: `PID 49576`, `Ctx ID 117`, `Active`, `Instr BO 352 KB`, `Sub 288`, `Compl 288`, `Err 0`, `gpu_vram = 0, 0`.
  - Transfer-inclusive 12-call latency: `30.02–35.01 ms` per checkpoint; `min_cos = 0.99794..0.99904`, `max_abs = 0.0193..0.0950`, `numeric_pass = false`.
- Measured smoke peak RSS: `590.63 MiB` (well within 4 GiB limit).
- Uploaded uncompressed `rows.jsonl` (`123,607,346` bytes) + compact receipts to Hugging Face dataset `AlephFunk/moralitylab-public-receipts/manifests/rfw04h_dev_20261214/`.
- Packaged compact reproducibility bundle `rfw04h_replay_bundle.zip`, generated `SHA256SUMS`, committed and pushed to `research/rfw-04h`, and updated draft PR #492.
