# Reproducing the development run

Use a fresh checkout with LF newlines. Run from this directory. Supply Python 3.12 with PyTorch 2.10.0 and NumPy 2.3.5 for fitting. The reference runtime is Windows x86-64 with CPU FP32. Linux Lean subprocesses can share the checkout. Set EVALMATH to a checkout of [6410885](https://github.com/MoralityLabAI/EvalMath/tree/641088594873f15eb01d3880449c56867b6d788a). All paths below are shell examples. Use a disposable second checkout for regeneration to preserve the original measurements.

```sh
export PYTHONPATH="$PWD/../..:$PWD/../../../..:$EVALMATH/src"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
export LEAN_NUM_THREADS=2 RAYON_NUM_THREADS=2
python -B -m unittest -v test_godel
python -B verify.py
```

Rebuild in this order. Use a pristine copy without generated results when repeating compiler measurements. The runner resumes existing rows only if their source hashes match. To repeat an existing proof, compile its generated source with the exact corresponding env as below. No credentials, cloud resources, original checkpoint or NPU are required for the refits.

```sh
python -B study.py
python -B policy.py
python -B diagnose.py
lake env lean Obstruction.lean > results/Obstruction.log
python -B minimal.py
```

For the standalone checks use separate clean source checkouts of Mathlib at the exact revisions in the two development slices. From each checkout use its pinned Lean release, run `lake exe cache get` and set G to the absolute directory containing replay.py. The runner writes dependency sources into that temporary Mathlib checkout, with object files under .lake/godel01. It never imports a root's own module. Missing or mismatched dependencies are fatal. Run each command only in the indicated checkout.

```sh
# TwinGoldFqt, Lean 4.35.0, mathlib4 56a005855ea17e0b0958f73ec801ae140b0a1679
python3 -B "$G/replay.py" twingold
python3 -B "$G/receipts.py" twingold --folder .lake/godel01
python3 -B "$G/audit.py" --oracle twingold
python3 -B "$G/bind_probe.py"
python3 -B "$G/reduce.py"
# Resolutions, Lean 4.33.1, mathlib4 0df444a360eaa60ab8c11dca51a86af692955474
python3 -B "$G/replay.py" resolutions
python3 -B "$G/receipts.py" resolutions --folder .lake/godel01
python3 -B "$G/audit.py" --oracle resolutions
# Optional independent recheck in the matching project, one file per process
export LEAN_PATH="$PWD/.lake/godel01:$LEAN_PATH"
lake env lean "$G/results/certificates/$corpus/$certificate.lean"
```

On a slow Linux disk the alternative used here is an isolated cache per pinned checkout. Set MATHLIB_CACHE_DIR to the absolute cache path and run `lake exe cache get-` to skip disk unpacking. Then use `python3 -B "$G/ram_stage.py" twingold --cache "$MATHLIB_CACHE_DIR"` in the checkout or substitute resolutions. This wraps the replay, receipt, oracle and binding steps above. It calls the bundled leantar with two workers, keeps the original objects in temporary memory, warms the import with an empty theorem environment and runs each standalone source separately. Allow roughly 8 GiB of temporary space, plus working memory. TwinGold used the equivalent separate commands after a disk-cache build and retained the original status on two residual-goal diagnostics. A fresh run with the corrected parser will report those directly as rejections.

Return to this directory. Decision scoring computes all policy rankings before cost replay. The optional oracle scripts are scoring-only. They never provide tactics, feedback or labels to the learned policy. Use one exact version per corpus.

```sh
python -B decision.py
python -B bit.py
python -B sensitivity.py
python -B bounds.py
python -B audit.py
lake env lean results/Replay.lean > results/Replay.log
lake env lean results/Bounds.lean > results/Bounds.log
python -B verify.py --record
python -B verify.py
```

A strict preflight exit of 2 is required by the driver on this reused sample. This is an expected evidence rejection. Compiler failures and test failures are separate. Expect different timings and potentially different FP32 predictions across libraries or CPUs. Raw weight fingerprints and the parent inputs support diagnosing drift. The manifest binds source and receipts. It does not self-certify the truth of the receipt contents. For an independent check repeat every standalone process and compare success sets and axiom outputs.
