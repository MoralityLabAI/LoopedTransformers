# LRES-12: native campaign execution and restart qualification

Status: synthetic orchestration qualification, not Inkling accuracy evidence. LRES-11's native model blocker remains. Local preflight: torch 2.10.0+cpu, safetensors 0.7.0, psutil 7.2.2; Transformers and Accelerate absent, official snapshot absent at checked path, pinned upstream checkout absent. Available RAM at measurement 4,963,725,312 bytes. No weights loaded, downloads, paid requests or checkpoint edits.

## Restart contract
A new native run creates a canonical manifest, per-cell journal and single-writer Linux/WSL advisory lock. Each complete generation/prefill cell is atomically installed after file and directory fsync, bound to the manifest SHA-256 and its record SHA-256. The manifest includes weights, snapshot JSON metadata, source code and loader/root-generator hashes, upstream commit, software versions, device, platform, threads, CUDA budget, exact roots, depth, arms and generation limits. Resume requires exact manifest equality; completed cells are not regenerated. An interrupted, uncommitted cell is replayed. On partial root/depth completion, recompute the plain prefill, verify its exact fingerprint, and use it to compare remaining interventions. R3 parity is rerun and must agree exactly with the original receipt. A changed runtime, source, metadata, prefill fingerprint or parity aborts resume; use a new campaign directory for changed conditions. Exact parity/fingerprinting may reject nondeterministic CUDA execution; no looser fallback. Final records.jsonl is assembled in planned order only after all cells complete, then complete.json binds count and hash. An already complete resumed campaign validates journal and records without generation. Failure receipt records the most recent caught error; it may remain after successful resume, so use complete.json for completion. Journal protects against accidental corruption and configuration drift, not a malicious party able to rewrite all files and hashes. POSIX flock/fsync requires Linux/WSL and a compatible local filesystem. No migration of old pre-journal receipts.

## Local checks
From the repository root:
```bash
P=experiments/lres_cpu_pilot/lres10
python "$P/test_journal.py"
python "$P/test_native_resume.py"
python "$P/test_selection.py"
python "$P/preflight.py" --snapshot "$SNAPSHOT" --upstream "$RSE" --out runs/lres12_preflight.json
```
Journal test: interrupted vs uninterrupted byte parity, duplicate rejection, incomplete rejection, concurrent writer exclusion, manifest mismatch, R3 parity drift, record hash mismatch, wrong cell identity, missing cell, completed records corruption. Native orchestration mock test: 2 roots x 11 calibration arms. Generation attempt 4 intentionally fails, leaving 3 committed cells; resume completes 19 remaining cells; 23 total generation attempts, 22 successful cells. Selector returns no-op because fake answers are uniformly correct. Further completed resume causes zero generation calls. Mock loader/tokenizer/wrapper use a synthetic decoder; this does not validate actual HF model execution or native reasoning. Existing synthetic selection checks and syntax compilation also pass. Full repository CI not run.

History cap 128 MiB, batch 1, 12 readers, four streams, width 2304: BF16 retains 221184 bytes/token (606 tokens maximum); FP32 442368 bytes/token (303 maximum). These bounds count retained messages only, not total model/temporary memory. Check actual prompt length plus generated tokens; if 128 generated tokens are allowed, conservative FP32 prompt maximum is 175 tokens. Native dtype and headroom remain unmeasured. Preflight checks metadata and dependencies, not the full checkpoint hash; native runner still validates hash and parity.

## Run native on a qualified local host
Set SNAPSHOT and RSE to actual local paths. First execute LRES-10 prefill on fresh directory (two roots, R3/R4). Only after native parity and reader contract pass, start registered LRES-11 calibration. No network or paid fallback:
```bash
export PYTHONPATH=.
P=experiments/lres_cpu_pilot/lres10
python "$P/native_runner.py" --snapshot "$SNAPSHOT" --upstream "$RSE" --out runs/lres12_native_prefill --device cpu --threads 2 --roots 2 --depths 3 4 --mode prefill --run
python "$P/native_campaign.py" calibration --snapshot "$SNAPSHOT" --upstream "$RSE" --out runs/lres12_cal --roots 8 --run
```
If interrupted, rerun the identical command with --resume (do not change any option or source). Then use LRES-11 selection and independent test protocol, adding --resume on interruption. CPU default. FP-Solve runs use separate directories and verified edited checkpoint SHA. Native model accuracy, actual resource costs and CI remain outstanding.
