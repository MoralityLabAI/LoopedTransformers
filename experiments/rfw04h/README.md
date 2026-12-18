# RFW-04H: CPU-first, lease-bounded heterogeneous execution

Status: PREPARED_CPU_PARITY_PASS; physical CUDA/NPU qualification pending. Parent RFW-04 at 6da51be1870a6a13d2579e62c6d80df2bd76e085. This is an execution backend variant of the original development protocol. Read AGENTS.md, RFW-04 README, EvalMath power skill and FSI-01. No sealed ARG data.

## Architecture

- CPU/RAM authoritative: generation, fixed-dose geometry, full causal audit, state, optimizer moments, checkpoints, statistics. FP32, one CPU thread default, maximum four. Atomic stage checkpoint and completed root shards; reconstruct aggregate and resume with same config. Crash may require manual lock inspection. Local scratch is trusted, not adversarially authenticated.
- Optional CUDA worker receives paired CPU state group, trains next chunk, returns CPU tensors and exits. Control/retention writers use identical backend per chunk; all four editors share their backend per chunk. Failed/denied chunk runs entirely on CPU from last accepted state. First physical CUDA group of each type CPU-shadowed (parameters and optimizer, atol 2e-4/rtol 2e-3). Complete backend history recorded; cross-device numerical trajectories may differ.
- Native Windows NPU qualification: npu_bridge.py exports two frozen editors' weights and six batches of 64 x 25 features each, independent qualification seed 9000000. Graph specifies exact Linear/GELU/L2/concat, weight layout and dtype. Native installed AMD XDNA2 HRX/MCDM or equivalent runner is an external dependency; API is not pinned, no automatic device dispatch in this repo. Dense kernels may run on NPU with CPU nonlinearities, disclose placement. Keep CPU reference separate. CPU is scientific authority. No NPU training.

## Ownership and budgets

CPU default. Explicit owner authorization to train on the 5080 AND real owner-controlled admission from existing primary-job/VRAMorama/OpenSilico controller required for any CUDA worker. No API calls to acquire/release those reservations in this wrapper. Local owner-controlled grant is cooperative contract, not cryptographic admission. Never generate grants from worker. A local free-memory check is not permission. Do not commit private grants or controller state.

| Limit | Default |
|---|---|
| GPU worker duration | 20 s (15-30 s allowed) |
| Cumulative reserved lease time | 1200 s, even failures charged |
| Duty | one initial burst; next start >= previous start + 10 x reserved duration |
| PyTorch allocator reserve | 512 MiB; maximum 1024 MiB |
| Free VRAM before lease | >=3072 MiB plus owner headroom |
| Whole incremental VRAM incl context | watchdog target <=1 GiB, independently measure |
| RAM | RSS <=4 GiB, available >=4 GiB; check Windows physical/commit separately |
| Wall | 3.5h internal/session, 4h external campaign including resume, audit, NPU |

Grant example placeholders; actual file from owner, unique lease UUID:
```json
{"run_id":"<run-id>","gpu_uuid":"<exact GPU UUID>","lease_id":"<unique lowercase UUID>","previous_lease_id":null,"owner_approved":true,"prior_release_verified":true,"primary_ok":true,"not_before_unix":0,"expires_unix":0,"max_seconds":20,"max_reserved_mib":512}
```
Subsequent grants must attest prior release and previous lease ID. Expired/invalid grants ignored; no grant means CPU. Failed worker disables GPU and quarantines local lock pending owner reconciliation. No stale unlock. A hard process/driver kill may defeat local cleanup: external process-tree watchdog and independent release checks required. Local lock only coordinates participants who honor it; allocator cap excludes context and cannot guarantee isolation. Owner compares primary throughput before/during/after; stop on alarm or >5% sustained slowdown, no measurable baseline, no reliable broker, or uncertain release. External controller must enforce overall duty and wall accounting including clock changes/resumes.

## Run

From experiments/rfw04h; requires sibling rfw04 and rfw02, installed Python/PyTorch/psutil:
```bash
python -m unittest -v test_hybrid
python hybrid.py run --smoke --out /scratch/rfw04h-smoke --run-id rfw04h-smoke --chunk 1
python ../rfw04/report.py --run /scratch/rfw04h-smoke
python hybrid.py run --out /scratch/rfw04h-dev --run-id rfw04h-dev --chunk 4 --hours 3.5
python ../rfw04/report.py --run /scratch/rfw04h-dev
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot /scratch/rfw04h-dev/pilot.json --strict --report --out /scratch/rfw04h-dev/evalmath_gate.json
```
Only with owner authorization and actual admission, add `--permit-dir <owner-controlled-dir> --gpu-uuid <exact-uuid> --lease-lock <shared-cooperative-lock> --lease-seconds 20 --cap-mib 512 --min-free-mib 3072`. Never invoke worker directly. Keep config for resume. CPU report may use significant RAM; monitor externally. Full grid remains three fits, two writer objectives, two editor objectives, 64 roots, 13 interventions, three horizons, 479232 rows. Partial is partial. Pinned report and original scientific gates unchanged, strict preflight blocked on unsealed data. No Theta/Muon in this campaign.

NPU lane:
```bash
python npu_bridge.py export --checkpoint /scratch/rfw04h-smoke/19_control.pt --out /scratch/rfw04h-npu
python npu_bridge.py fixture --inputs /scratch/rfw04h-npu/inputs.json --out /scratch/rfw04h-npu/fixture.json
python npu_bridge.py compare --folder /scratch/rfw04h-npu --result /scratch/rfw04h-npu/fixture.json
```
Send only inputs.json to native Windows runner. Return native.json with inputs_sha256, backend, execution_device and outputs keyed editor/h1_desired, etc., each response and future_read [64,16]. Keep physical dispatch/operator assignment receipts, native runtime version, transfer-inclusive timings, exact adapter source and CPU fallback attribution. Compare with npu_bridge.py compare --folder ... --result .../native.json. Numeric gates atol 1e-3, rtol 1e-2, minimum response cosine >=.999, exact shape/hash. Tool deliberately leaves physical_npu_verified=false; independent local device review required. Repeat for full-run checkpoints if supported. No runtime/model download. CPU fixture is contract test, never NPU qualification. Native support absent -> CPU and exact blocker.

See NEON_PROMPT.md and QUALIFICATION.md. Full local archive includes code, expanded equivalent workorder, smoke checkpoints, CPU fixture and all member checksums.
