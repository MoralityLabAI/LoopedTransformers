# Intellect-3 Logic Solver Prototype Checkpoint

Date: 2026-08-30  
Canonical repository: `C:\projects\LoopedTransformers`  
Solver tranche: `v0.23`  
Latest measured iteration: `153`

## Deliverable

This repository contains a working, refusal-safe prototype for learning ARC-style logic programs from the visible demonstrations in Intellect-3 Logic tasks.

The prototype is not yet a mastered model. It is a deterministic program synthesizer with a growing library of guarded reasoning modules. For each task it:

1. parses the visible input/output demonstrations;
2. enumerates candidate reasoning programs;
3. accepts a program only when it reproduces every visible demonstration exactly;
4. applies that program to the held input; and
5. refuses when no supported program is proven by the demonstrations.

This produces a useful experimental substrate for studying “chain of thought as a logic-gate protocol”: each module is an explicit transformation primitive, while synthesis selects a compatible composition from demonstrated behavior.

## Proven checkpoint

The authoritative receipt is:

`data/benchmarks/intellect3_logic_solver_tranche_v0_23_training_iteration_153.json`

| Measure | Result |
| --- | ---: |
| Training rows | 313 |
| Correct | 182 |
| Safe refusals | 131 |
| Wrong non-refusals | 0 |
| Training reward | 0.5814696485623003 |
| Router accuracy | 1.0 |
| Evaluation-target leakage | false |
| Focused regressions | 151 passing |
| First unsupported training row | 2441 |

The training coverage at this checkpoint is 58.15%. Every non-correct row is still a refusal, not an incorrect attempted answer.

The protected evaluation split remains sealed and has not been used for implementation or model selection.

## Main artifacts

- Solver and synthesis library: `research_gym/benchmarks/intellect3_logic_solver_tranche_v0_23.py`
- Focused regression suite: `tests/test_intellect3_logic_solver_tranche_v0_23.py`
- Registration and dataset lock: `configs/intellect3_logic_solver_tranche_v0_23.json`
- Latest benchmark receipt: `data/benchmarks/intellect3_logic_solver_tranche_v0_23_training_iteration_153.json`

## Reproduce the checkpoint

From `C:\projects\LoopedTransformers`:

```powershell
.venv\Scripts\python.exe -c "import runpy; ns=runpy.run_path(r'tests\test_intellect3_logic_solver_tranche_v0_23.py'); tests=[(n,f) for n,f in ns.items() if n.startswith('test_') and callable(f)]; [f() for n,f in tests]; print(f'{len(tests)} passed')"
```

Expected result: `151 passed`.

```powershell
.venv\Scripts\python.exe -m research_gym.scripts.bench_intellect3_logic_solver_tranche_v0_23 --split training --output data\benchmarks\intellect3_logic_solver_tranche_v0_23_training_iteration_153_recheck.json
```

Expected aggregate: 182 correct, 131 safe refusals, reward `0.5814696485623003`, no evaluation-target leakage.

## Recent verified capabilities

The latest atomic checkpoints added modules for:

- filling framed holes from uniquely matching colored shapes;
- broadcasting a payload across divider-defined panels;
- expanding rectangle markers using an external drawing glyph;
- projecting aligned markers below an arch;
- assembling four rotations into a pinwheel;
- classifying uniform rows;
- extending sparse seeds downward; and
- completing a panel lattice from its densest motif.

Each implementation step has its own Git commit and benchmark receipt.

## Remaining work and completion gate

The next training instance is source row `2441`. Continue one unsupported row at a time, adding a guarded module, a transfer regression, official training-only verification, a full training receipt, and an atomic commit.

Do not unseal evaluation until all 313 training rows are mastered and the solver is frozen. Final completion requires running the sealed evaluation after the freeze and proving all 29 required official solver tasks. Until those gates pass, this artifact should be described as a functioning prototype and experimental reasoning-module library, not a mastered Intellect-3 Logic system.
