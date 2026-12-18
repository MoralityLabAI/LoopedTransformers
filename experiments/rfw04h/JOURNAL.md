# RFW-04H Execution Journal (Hydrogen)

All timestamps local (`+08:00`, 2026-12-14).

## 15:47–15:52 — Host Inspection, Worktree Setup & CPU Qualification Replay
- Inspected host hardware and GPU/NPU controllers:
  - GPU: NVIDIA GeForce RTX 5080 Laptop GPU (`GPU-6c499b52-b2a0-9846-0494-02333e4d10ee`), `vramorama ps/leases` showed `0 MiB` used, `0` active leases, `0` compute processes, idle at 21 W.
  - OpenSilico: static checkout present; no active RFW-04H admission service or `--permit-dir` grant directory on host.
  - NPU: AMD NPU Strix (`PCI\VEN_1022&DEV_17F0`, BDF `00c7:00:01.1`), status `OK`, XRT `2.19.0`, NPU driver `32.0.203.314`, firmware `1.0.21.43`.
  - HRX/MCDM check: `dg-xdna-windows-hrx/Agonist/xdna_loop` contains `windows_qualify.py` and `hrx_native.cc`, but `hrx-release.zip` / `hrx-native.exe` / `hrx.dll` are absent locally.
  - Equivalent NPU runtime check: `Dexy-s-NPU-Runners/shared/xdna2-deli-engine/native/build/xdna2_deli_npu.dll` + FLM `xclbins` opened live XDNA2 device cleanly.
- Created clean worktree on `research/rfw-04h` at pinned commit `8149961794c4d9bd9f6760dbe81774c284cdda34`.
- Ran `python -m unittest -v test_hybrid`: 6/6 passed in `laco-venv` (`torch 2.11.0+cu128`, `3.386 s`) and default Python (`torch 2.15.0+cpu`, `5.334 s`).
- Ran `hybrid.py run --smoke --chunk 1` (`8.56 s`) and `rfw04/report.py`: `PASS: 1248 unique rows`. Verified line-for-line equality with `rfw04/gym.py --smoke` and exact tensor equality on `19_control.pt`; LF-normalized `summary.json` matched `QUALIFICATION.md` (`ba4070de91bdb5cc6def68aedc7b7b397a4e8a086b5b533a5e5ad068a0e80ecb`).

## 15:53–15:56 — Resume Verification, Benchmarks & Smoke NPU Dispatch
- Deleted shard `19_control_82001.jsonl` + `rows.jsonl`, resumed `hybrid.py run --smoke --chunk 1`: exact SHA-256 match (`8DE6BAFACDBB854EBCB9DEB1E992D7BDB5838F8FAEECDA951939BA9BBFA70CDB`) and `report.py` PASS.
- Benchmarked CPU 1-thread vs 4-thread on dev chunk (`batch=16, chunk=4`):
  - 1 thread: writer 4 steps `2.74 s`, editor 4 steps `0.44 s`, 1-root audit `0.32 s`.
  - 4 threads: writer 4 steps `0.25 s`, editor 4 steps `0.39 s`, 1-root audit `0.31 s`.
- Probed `mm.xclbin` (`xdna2_run_gemm_bf16`) weight tile layout `[N/8, 8, K/8, 8]` via `dequant.xclbin` and verified hardware BFP16 block-8 quantization (`2^-8` alongside `1.0` within an 8-element K-block rounds to `0.0`).
- Ran smoke NPU export + CPU fixture (`numeric_pass=true`) + live AMD XDNA2 NPU execution (`49` `mm_calls`, `46.02 ms` transfer-inclusive vs `4.56 ms` CPU 1-thread, `0 MiB` GPU VRAM, `cos=0.99981..0.99989`, `max_abs=0.0034..0.0047`, `numeric_pass=false` at `atol=1e-3`).

## 15:56–16:10 — Full CPU RFW-04 Development Grid, NPU Dev Checkpoints & Initial Push
- Executed full `hybrid.py run --out rfw04h-dev --run-id rfw04h-dev --chunk 4 --hours 3.5 --threads 1`: completed `479,232` rows in `342.43 s`; `rfw04/report.py` PASS; `development_gate.json` (`engineering_pass=false`, `editor - margin = 0.04297`, collateral `2.84–3.04%`); EvalMath `preflight.py --strict --report` exit 2 (`SEAL_FRESH_CONFIRMATION`).
- Exported and executed all 6 full-run checkpoints on live AMD XDNA2 NPU (`mm.xclbin`): live `xrt-smi examine -r aie-partitions` showed `PID 49576`, `Ctx ID 117`, `Active`, `Instr BO 352 KB`, `Sub 288`, `Compl 288`, `Err 0`, `gpu_vram = 0, 0`; `min_cos = 0.99794..0.99904`, `max_abs = 0.0193..0.0950`.
- Measured smoke peak RSS: `590.63 MiB`. Uploaded uncompressed `rows.jsonl` (`123,607,346` bytes) + receipts to HF and pushed initial commit `aa6254cb`.

## 16:23–16:41 — Owner-Approved RTX 5080 CUDA Qualification (`vramorama run`)
- Owner granted explicit authorization to qualify RTX 5080 leases (`GPU-6c499b52-b2a0-9846-0494-02333e4d10ee`) via `vramorama run --vram 512M --max-commit 92`.
- **v1 (`rfw04h-cuda-qual`, `vramorama` lease `6b77447f`):** Physical RTX 5080 worker executed (`~14.2 s`, peak whole-GPU VRAM `262 MiB`) and exposed PyTorch 2.11 `weights_only=True` rejection of `torch.torch_version.TorchVersion` in `gpu_result.pt`. Manager cleanly quarantined lock, fell back to CPU, and completed all `479,232` rows PASS.
- Fixed `hybrid.py` (`str(torch.__version__)`) and added `test_torch_version_weights_only_roundtrip` to `test_hybrid.py` (`7/7` pass in both environments).
- **v2 (`rfw04h-cuda-qual-v2`, `vramorama` lease `1006478a`):** Writers `--chunk 4` on RTX 5080 (`sm_120`, `allow_tf32=False`) diverged from CPU by `max_abs = 4.27e-4` (`> 2e-4` shadow gate), triggering `gpu_disabled_owner_review` and clean CPU fallback across `479,232` rows (`226.0 s`, `report.py` PASS).
- **Direct CUDA vs CPU Diagnostic (`vramorama` lease `072f4017`):** `writers stop=1` passes (`1.95e-4`), `writers stop=4` diverges (`4.21e-4`), `editors stop=1/4` pass (`4.37e-5`); peak PyTorch CUDA reserved `24.0 MiB`; CPU 4-step is `2.0x–2.3x` faster than in-proc GPU (`0.320 s` vs `0.648 s` writers; `0.483 s` vs `1.111 s` editors).
- **v3 (`rfw04h-cuda-qual-v3`, `chunk=1`, `vramorama` lease `f3b46377`):** `19_writers` step `0->1` **accepted** on RTX 5080 (`6.359 s`, `24.0 MiB` PyTorch reserve, `262 MiB` whole-card VRAM, `cpu_shadow_max_abs = 1.9504e-4`), followed by 191 CPU steps and full `479,232`-row grid (`222.41 s`, `report.py` PASS, `EvalMath` exit 2).
- **Editors Smoke (`rfw04h-cuda-editors-smoke`, `chunk=1`, `vramorama` lease `3ea1e8c2`):** `19_editors` (`control/retention` x `editor/jepa`) step `0->1` **accepted** on RTX 5080 (`7.766 s`, `22.0 MiB` PyTorch reserve, `cpu_shadow_max_abs = 3.874e-7`), followed by CPU step `1->2` and `1,248`-row smoke PASS.
- Updated `receipts/`, `REPORT.md`, `JOURNAL.md`, `rfw04h_replay_bundle.zip`, `SHA256SUMS`, HF dataset, pushed to `research/rfw-04h`, and updated draft PR #492.
