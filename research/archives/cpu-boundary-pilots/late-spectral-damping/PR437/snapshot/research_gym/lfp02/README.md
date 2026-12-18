# LFP-02: reversible Inkling boundary surgery

Engineering continuation of LFP-01 in PR #437. The adapter inserts exactly two AST-level boundary callbacks into the upstream wrapper pinned by Git blob 3e47229929c3ddbd08d256d1a4fae559f56a3cc5 at commit 765453d13878804c49876a656f39b57a4384dca4. No upstream source vendored. It updates the carried block summaries and exit hidden state after pass four and later, before the next reader or suffix. The excluded prefix is required to be bitwise invariant. Checkpoint weights are untouched; the context restores the bound forward and loop config on exit. Cache-free, one unpadded prompt, depth <=8 only.

Each token bundle is a concatenation of the carried block vectors and exit hidden. The left/right rank-one projector is fitted by SVD-reduced secants and applied tokenwise. It is a proxy for the full sequence recurrence, not a measured Jacobian. Cross-token coupling, nonlinear activation trajectories, nonnormal transients and BF16 rounding can defeat it. The prefill smoke checks observed R5 raw perturbation against the R4 realized displacement times the fitted eigenvalue, before interpreting any outcome. It stops on parity, conditioning, residual, mode, memory or perturbation failure.

## Local tests and command

    cd research_gym/lfp02
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v test_boundary.py

Five synthetic fixture tests passed locally. Python compile passed for all three modules. Native smoke runner has not been executed: no checkpoint, no installed Transformers in this environment. The upstream AST layout was inspected; actual pinned wrapper installation and restoration still need native qualification. Tests use a simplified wrapper fixture and do not exercise cached generation, actual model loading or the full CI suite.

From repo root with existing pinned upstream checkout and local base snapshot:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research_gym.lfp02.native_smoke --snapshot PATH --upstream PATH --out runs/lfp02_smoke

The packed-loader, exact base and tokenizer hashes and version gate are inherited from INK-FP-AUDIT-01. Pre-load free RAM must exceed packed file size plus 6 GiB; the additional 6 GiB headroom gate is sampled before each prefill, not a hard process limit. No downloads, no GPU, no training. Ten public development roots (4 calibration, 4 separate secant diagnostic, 2 intervention probes). Rank 8 by default, max 16; samples eight token positions per root per pass. Calibration and diagnostic token rows are correlated within roots. Default relative secant residual limit 0.25, minimum negative eigenvalue magnitude 1.05, condition cap 1e4, perturbation relative error limit 0.5. Native R3 logit tolerance 0.05 and same top-1; exact R1-R3 bundle preservation between R5 control and active arms. All choices are engineering gates, selected for this smoke without data-dependent tuning.

Receipt records mode hash, root IDs, parity, realized displacement, perturbation disagreement, timings and status after initialization. Failures prior to receipt creation are CLI errors. The full sequence mode and actual model correctness remain unknown. No sealed evaluation, matched sham, significance claim, decode evaluation or power estimate. Unit is source mapping root; planned causal comparisons none at this stage; future primary correctness contrast against a matched-dose sham requires independent sham calibration, preregistration, and EvalMath power/FSI gate as specified in LFP-01.

SHA256 of locally tested files:
- boundary.py: 83a573d7f4a43af9f790199fe99abc2d8279a846c546e558d7117c59b76f6422
- native_smoke.py: 5caac1345914fe5d4d3d6818a95523f50eee945ff7d3fd38b6bde1dbb3e6e938
- test_boundary.py: bbb0beb03b84cd5d1e9244a80b6891469b262d79011caf5fec24379965ec3be6
