# LRES-13: offline branch qualification and local handoff

2026-11-30. Verified source head: 2e16bbe22864983177e6c1e8cd0a8c5f89e36199.

All twelve native-campaign Python files were reconstructed locally with exact Git blob SHA-1 agreement against that head. Seven files differed from previous local copies only in comments/blank lines. Python 3.13.5, torch 2.10.0+cpu, no CUDA. Five offline scripts passed on the exact branch sources; compilation and two dry runs passed. This is not repository-wide CI or actual native model qualification.

| Check | Result |
|---|---|
| test_native_hooks.py | 30 paired fixture cells |
| test_matched.py | 768 paired fixture cells |
| test_selection.py | six synthetic selection/integrity checks |
| test_journal.py | interrupt/resume, locking, hash and manifest integrity |
| test_native_resume.py | 22 committed mock cells; 23 attempts including deliberate interruption; completed resume makes no new generations |

A dedicated offline workflow is included in the PR. Its remote execution status is separate from these local results. No checkpoint or GPU is needed for these five tests.

## Evidence index

18 distinct experimental receipt files, 952 heterogeneous rows/cells (not independent samples). Also retained two experimental protocols, the LRES-12 preflight, qualification log and the 12 verified native source files. The two duplicate receipt copies from LRES-12 were excluded by identical SHA-256. The ZIP was opened, CRC checked and every archived evidence file matched its manifest hash.

- Evidence ZIP SHA256: 1a73f9de5272902e1f103bb79474093f6fdcc43dc88bc945d33dda109288a62c
- Evidence manifest SHA256: bd8f9a937833ec0b0b24e4c892ab6614bea07a60631656519725671e2089caa4

The ZIP and manifest are conversation artifacts, not stored in this repository.

## Scientific status

LRES-01–06: synthetic control experiments; competence, endpoint, robustness and compute gates frequently failed. LRES-07: latent artificial fault repair, partial success. LRES-08: tied transformer natural depth extrapolation, partial pass. LRES-09/09B/10: fixed-prompt learned attention transducer, scale control reproducible on fresh roots; not an Inkling replication. LRES-10/11/12: normalization-aware reader intervention, matched-dose fixtures and restartable native campaign. Native checkpoint, pinned Transformers and upstream wrapper unavailable in this environment.

## Local execution gate

Check out the current PR branch in a dedicated WSL worktree. Locate the existing official checkpoint and pinned wrapper locally, do not download another checkpoint or use a paid endpoint. Set SNAPSHOT and RSE explicitly. Verify offline preflight, then run two-root R3/R4 prefill qualification. Only on parity and hook-contract success launch calibration, select once, and test on the fresh roots if selection permits. See lres10/RESUME.md and lres10/MATCHED_RESULTS.md. Keep base and FP-Solve checkpoints immutable; use separate run directories and verified hashes. Stop on missing dependencies, resource constraints, parity failure, or unexpected hook layout. Preserve failures and committed cells. No native correctness or mechanism claim until actual receipts are available. 
