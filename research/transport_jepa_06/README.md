# TRANSPORT-JEPA-06

Start with [REPORT.md](REPORT.md), [mixer results](MIXER.md), [execution journal](JOURNAL.md) and [DataGoblin design](DATAGOBLIN.md). The registered files are [PROTOCOL.md](PROTOCOL.md), [FSI manifest](fsi.json), [TRANSFER.md](TRANSFER.md), [transfer grid](transfer.json) and [normalization sensitivity](SENSITIVITY.md).

## Verify without training

Run from `research/transport_jepa_06` in this checkout or the extracted bundle. Keep Python assertions enabled. The stdlib-only check uses Python 3.12.10. It replays analysis of all masks and contracts without installing PyTorch. It also checks both TJ05 replays against sibling TJ05 evidence. No model checkpoints are loaded.

```sh
python bundle.py
python verify.py
python replays.py evidence
python audit05.py evidence/tj05-1.json.gz
```

The bundle checker normalizes text to LF and verifies SHA-256 against the included manifest. Use `python bundle.py --zip ../../TJ06.zip` to rebuild and recheck the portable ZIP. To check a distribution, keep its manifest unchanged.

An original TJ05 JSON, if recovered, can be passed directly to audit05.py. Require `original_bytes` true to establish historical byte identity. An exit of zero alone means the published compact outcomes reproduced.

The research bundle includes the TJ02 and TJ05 source and TJ05 reference bytes, plus the LoopedTransformers FSI bridge. EvalMath is separate, pinned at `814bc8f4bdac895f13c2811a204ba711503b8516`. Get that source at [EvalMath](https://github.com/MoralityLabAI/EvalMath/tree/814bc8f4bdac895f13c2811a204ba711503b8516). Substitute its checkout path in the final command. This regenerates raw cases, strict planning and the finite-sample report in scratch storage.

```sh
python analyse.py evidence/mixer.jsonl.gz ../../tmp/audit
python gates.py /path/to/EvalMath ../../tmp/audit
```

Both underlying strict tools must return 2 and their reports must deny confirmation. The wrapper returns success when these expected blocks are verified. File digest comparisons use LF. For figures install matplotlib 3.11.2 and NumPy 2.5.4, then run `python figures.py` in a disposable copy. Fonts and image bytes may differ.

## Reproduce the fits

For TJ05 use Linux Python 3.13.5 with CPU PyTorch 2.10.0 and NumPy 2.5.4. Copy the two sibling directories `transport_jepa_02` and `transport_jepa_05` unchanged into a clean scratch parent. In the latter run each command below. Repeat in a second clean copy. From TJ06 run `python replays.py ../../tmp/check05 /path/to/first/receipt.json /path/to/second/receipt.json`.

```sh
python pilot.py --checks-only
python pilot.py --calibrate-only
python pilot.py --resume
```

For TJ06 the measured environment was Windows Python 3.12.10, CPU PyTorch 2.15.0, NumPy 2.5.4, psutil 7.2.2. The local study used four independent single-thread processes. Logs and optimizer checkpoints stay in scratch. Use a fresh path per build/device. Rerun the same command to resume after an interruption. The last atomic checkpoint is restored, including optimizer history and random streams. Completed output files are skipped. Never reuse a scratch directory after a code, config or selection change. Reconstruct and check the archived selection before comparing to a retimed rerun. For direct replay, the commands below pin the observed selection to avoid timing-dependent reranking. Replacing `evidence/selection.json` with a newly computed selection defines a new study and would require updating arm-specific analysis if a different recipe wins.

```sh
python -m unittest -v
python blocks.py ../../tmp/mixer
python analyse.py ../../tmp/mixer ../../tmp/rebuilt
python campaign.py replicate ../../tmp/tiers/replicate --selection evidence/selection.json
python campaign.py 96 ../../tmp/tiers/96 --selection evidence/selection.json
python campaign.py 288 ../../tmp/tiers/288 --selection evidence/selection.json
python replication.py ../../tmp/tiers ../../tmp/rebuilt replicate 96 288 --selection evidence/selection.json
```

The optional width 648 tier uses the same two commands with `648` as the tier. Check budget first. A single CPU fit block is available via `python mixer.py --start 601 --end 601 --out ../../tmp/one`. CUDA-capable PyTorch, a visible RTX 3050 and deterministic cuBLAS configuration (set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launch) are required for the optional `--device cuda` path in mixer.py or transfer.py. Run one process per GPU. CUDA parity, timing and peak memory remain unmeasured. The four-worker wrappers are CPU-only. Do not silently select another GPU.

## Reading the evidence

For the [separate interaction extension](INTERACTION.md), use a disposable copy of TJ06 and run `python interaction.py 0 ../../tmp/interaction-0`, then repeat with 96 and 288 in place of both zeroes. These commands write derived reports under evidence and checkpoints to the distinct scratch directories. No effect estimates enter selection.

* Each gzipped JSONL line in mixer, replicate and numeric tier archives is a complete fit, including initialization and stream hashes, ordered checkpoint records and raw masks. Every mask is hexadecimal with least significant bit first in each byte. For the mixer, byte i is prefix root i and bit j its continuation j. Transformer masks encode 64 worlds per task. Cases in the FSI file identify seed, root and continuation. The cluster is the fit.
* The first step is diagnostic. Mixer checkpoint interval is 25, transformer interval 50. Scores and hashes are post-update, gradients and state probes are pre-update. `seconds` is cumulative training time. `event` distinguishes right censoring from crossing on the last step. `k_arm` and `k_ref` give the exact grid points compared at elapsed time. All rates and gains are fractions in the machine files.
* Mixer states are sampled receiver tensors, covariance spectra, local Jacobian spectra and gradients. Transformer probes retain samples, covariance spectra and gradient flow. Every fit includes measured matrix update spectra at the probed steps. Static recipes use a diagnostic shadow only. Raw CUDA fields are null on CPU. `rss` is a checkpoint sample of process memory in bytes.
* The primary.csv and screen.csv files overlap by design. Count each unique fit once. There are no sealed data, private checkpoints, credentials or automated training launches in the bundle.
