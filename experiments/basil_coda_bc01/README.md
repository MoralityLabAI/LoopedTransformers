# BASIL-CODA-BC01

CPU experiments on the released Basil-1B checkpoint, conducted on 2026-12-10.

The coda changes answer decisions and carries state into later denoising steps.
The harder arithmetic suite contains four saved cases where its last block
overwrites a correct answer. That block repairs eleven other cases in the same
suite. Removing coda blocks without training reduces aggregate accuracy there.

Read [REPORT.md](REPORT.md) for the measured results and
[AUDIT.md](AUDIT.md) for the independent audit. The
[distillation plan](DISTILLATION_PLAN.md) describes how to train the recurrent
core to support a smaller coda. No Basil weights were trained in BC01.

## Pinned inputs

| Input | Revision |
|---|---|
| Rhine-AI/basil-1b | `4a6f256d268118832c62fa6e27aa2df9c3d3bd75` |
| Rhine-AI-Lab/basil | `e3a743a21e294576e3daacb8799cbf51a4f2185c` |
| LoopedTransformers starting main | `68eb6f1c2cca99809e83142f6802c429decb6d3a` |
| EvalMath | `814bc8f4bdac895f13c2811a204ba711503b8516` |

Checkpoint SHA-256:
`6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92`.
The weights contain 2,000,519,952 bytes and remain outside this repository.

## Environment

The measured run used Python 3.12.16, PyTorch 2.15.0+cpu,
tokenizers 0.23.3, safetensors 0.8.0, and eight CPU threads on an AMD EPYC
9V74 with AVX512 BF16. The model uses BF16 weights and the upstream PyTorch
blocks. The largest recorded process RSS was 4,494,980 KiB, approximately
4.29 GiB. GPU kernels and GPU parity were outside this run.

Install the tested core dependencies in a Python 3.12 environment:

```bash
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install tokenizers==0.23.3 safetensors==0.8.0 numpy matplotlib
git clone https://github.com/Rhine-AI-Lab/basil.git ../basil-upstream
git -C ../basil-upstream checkout e3a743a21e294576e3daacb8799cbf51a4f2185c
python experiments/basil_coda_bc01/download_checkpoint.py ../basil-model
```

The upstream package currently pins a different Torch version for its CUDA
engine. BC01 imports its plain model source through a private namespace and
checks the resulting CPU instrumentation against that source at fixed RNG.

## Replay

Run these commands from the LoopedTransformers repository. Each output
directory must be new, which protects the recorded results from accidental
replacement.

```bash
python experiments/basil_coda_bc01/run_pilot.py \
  --checkpoint ../basil-model --upstream ../basil-upstream \
  --output experiments/basil_coda_bc01/results/replay_elementary \
  --n 32 --seed 20261210 --threads 8 --single-drop \
  --answer-prefix 'The answer is '

python experiments/basil_coda_bc01/run_pilot.py \
  --checkpoint ../basil-model --upstream ../basil-upstream \
  --output experiments/basil_coda_bc01/results/replay_stress \
  --n 32 --seed 912610 --threads 8 --single-drop --suite stress \
  --answer-prefix 'The answer is '

python experiments/basil_coda_bc01/run_rollouts.py \
  --checkpoint ../basil-model --upstream ../basil-upstream \
  --fixtures experiments/basil_coda_bc01/results/pilot32/fixtures.json \
  --output experiments/basil_coda_bc01/results/replay_rollout_elementary \
  --n 16 --steps 4 --keep 3 6 7

python experiments/basil_coda_bc01/run_rollouts.py \
  --checkpoint ../basil-model --upstream ../basil-upstream \
  --fixtures experiments/basil_coda_bc01/results/stress32/fixtures.json \
  --output experiments/basil_coda_bc01/results/replay_rollout_stress \
  --n 16 --steps 4 --keep 3 6 7
```

The two initial calibration runs used `--n 4 --seed 712610 --patch-stages
--calibration`, first with an empty answer prefix, then with `The answer is `.
Both remain in `results/calibration*`. Their prompts were reused for format
selection. Four of those prompt strings also occur in the elementary suite.

## Verification and saved analysis

```bash
python experiments/basil_coda_bc01/test_basil_cpu.py --upstream ../basil-upstream -v
python -m unittest discover -s experiments/basil_coda_bc01 -p 'test_evidence.py' -v
python experiments/basil_coda_bc01/analyze_results.py
python experiments/basil_coda_bc01/readout_probe.py \
  --datasets experiments/basil_coda_bc01/results/pilot32 experiments/basil_coda_bc01/results/stress32 \
  --output experiments/basil_coda_bc01/results/replay_probes
```

Five adapter tests and six evidence tests pass. Native checkpoint parity and
all 384 identity interventions across the two suites preserve hidden states
exactly. Each rollout folder includes a sampler check against the analytical
posterior law. The probe folder preserves its folds and every prediction.

To replay the statistical evidence adapter, obtain the pinned EvalMath
repository and run:

```bash
python experiments/basil_coda_bc01/prepare_evidence.py \
  --raw experiments/basil_coda_bc01/results/pilot32/raw.jsonl \
  --evalmath-root ../EvalMath \
  --out experiments/basil_coda_bc01/results/replay_evidence
```

The saved FSI result is `inconclusive`. Strict preflight records absent
deletion-matched shams; these development receipts cannot authorize a
confirmation claim. The raw model runs and engineering checks remain usable.

`BUNDLE_MANIFEST.json` records SHA-256 hashes for the shareable files.
`bc01_replay.zip` contains the code and receipts without model weights.
Main run folders keep source snapshots matching their recorded hashes.
