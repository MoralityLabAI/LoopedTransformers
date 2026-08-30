# Intellect-3 Reasoning Shaper v0.1 — Terra Execution Plan

Status: executable experiment specification  
Date: 2026-08-30  
Canonical workspace: `C:\projects\LoopedTransformers`  
Recommended executor: `gpt-5.6-terra`, reasoning effort `high`  
Parent checkpoint: commit `8b46f8f`, training iteration `153`

## 1. Objective

Test whether a small weight-shared looped Transformer, trainable entirely in ordinary system RAM, can learn to rank the symbolic ARC reasoning programs already codified in the Intellect-3 Logic solver and thereby recover most of the current teacher's verified 58.15% training coverage without introducing wrong non-refusals.

The neural model is a **reasoning shaper**, not the final executor:

1. it reads the visible demonstrations;
2. it ranks stable symbolic program identifiers plus `REFUSE`;
3. the existing exact gate runs proposed programs on every visible demonstration;
4. the first proposal that reproduces all demonstrations exactly is allowed to execute on the held input; and
5. if no proposal passes, the system refuses.

This experiment does not claim that a neural model has already scored 58%, learned the symbolic transformations internally, mastered Intellect-3 Logic, or generalized to the protected evaluation split.

## 2. Frozen evidence and boundaries

Treat these as immutable inputs to the experiment:

- Teacher solver: `research_gym/benchmarks/intellect3_logic_solver_tranche_v0_23.py`
- Teacher registration: `configs/intellect3_logic_solver_tranche_v0_23.json`
- Teacher receipt: `data/benchmarks/intellect3_logic_solver_tranche_v0_23_training_iteration_153.json`
- Teacher checkpoint summary: `INTELLECT3_LOGIC_PROTOTYPE_CHECKPOINT.md`
- Current teacher result: 182 correct, 131 safe refusals, 0 wrong non-refusals, reward `0.5814696485623003`
- Focused teacher regressions: 151 passing
- Protected evaluation split: sealed

Hard boundaries:

- Do not inspect, materialize, summarize, train on, tune on, or run the evaluation split.
- Do not put official held-output grids into neural training examples.
- Official training rows may supply visible demonstrations and teacher program identifiers. Their held inputs and verifier outcomes are development measurements only.
- Preserve `synthesize_arc()` and `solve_arc_agi()` behavior byte-for-byte unless a separately tested compatibility wrapper is added.
- A demo-exact gate is necessary but not proof that the selected program is correct on the held input; report official training verifier results honestly.
- Every implementation phase ends in its own atomic Git commit. Never mix a failed run with the next implementation change.

## 3. Primary hypotheses

### H1 — teacher recovery

A tied looped program ranker plus the exact gate recovers at least 95% of the 182 teacher-correct official training rows after final refitting, corresponding to at least 173 recovered rows.

### H2 — useful looped computation

At equal parameter count and data exposure, the tied six-visit ranker improves grouped-holdout top-5 program recall by at least 5 percentage points over a one-visit control, or reaches the same gated coverage while evaluating at least 20% fewer candidate programs.

### H3 — refusal safety

On all 313 official training rows, the hybrid model produces zero wrong non-refusals. Unsupported or uncertain rows must remain refusals.

### H4 — RAM feasibility

Every training run completes on CPU with two threads, no CUDA requirement, no swap-induced failure, peak resident set size no greater than 4 GiB, and no more than 1.5 million unique trainable parameters. The target, distinct from the hard cap, is peak RSS below 2 GiB.

## 4. Why this architecture

The repository already provides:

- weight-shared recurrent execution in `research_gym/neural/looped_decoder.py`;
- explicit schedule execution in `research_gym/neural/schedule_executor.py`;
- deterministic bounded training and checkpoint conventions in `research_gym/neural/training.py`;
- matched-control, multi-seed, exact-gate, and receipt conventions in `research_gym/benchmarks/verified_reasoning_typed_bank_transformer_v0_5.py`;
- a successful 434,114-parameter typed-bank Transformer baseline in `data/benchmarks/verified_reasoning_typed_bank_transformer_v0_5.json`.

Reuse those conventions. Do not build a second training framework.

The v0.1 model should classify programs rather than autoregressively emit full grids. This isolates the question “can looped neural computation shape reasoning search?” and retains the symbolic executor's inspectability and exact demonstration gate.

## 5. Required artifacts

Create these files:

- `configs/intellect3_reasoning_shaper_v0_1.json`
- `research_gym/neural/reasoning_shaper.py`
- `research_gym/benchmarks/intellect3_reasoning_shaper_v0_1.py`
- `research_gym/scripts/build_intellect3_reasoning_shaper_dataset_v0_1.py`
- `research_gym/scripts/bench_intellect3_reasoning_shaper_v0_1.py`
- `tests/test_intellect3_reasoning_shaper_v0_1.py`
- `data/manifests/intellect3_reasoning_shaper_v0_1.json`
- `data/benchmarks/intellect3_reasoning_shaper_v0_1.json`
- `reports/intellect3_reasoning_shaper_v0_1.md`
- `experiments/intellect3_reasoning_shaper_v0_1/resource_receipt.json`

Checkpoints belong in `experiments/intellect3_reasoning_shaper_v0_1/checkpoints/`. Commit them only if repository policy and file size make that appropriate; always commit their hashes and sizes in the result receipt.

## 6. Phase 0 — preflight and seals

### Work

1. Confirm the worktree is clean and HEAD contains `8b46f8f`.
2. Run the 151 focused teacher regressions.
3. Re-read iteration 153 and assert:
   - split is `training`;
   - rows are 313;
   - correct is 182;
   - unsafe/refusal count is 131;
   - correct plus refusals equals 313;
   - evaluation leakage is false.
4. Hash the teacher solver, config, receipt, and parquet registration inputs into the new manifest.
5. Add a guard test that fails if any dataset builder requests the evaluation split.

### Commands

```powershell
git status --short
git log -1 --oneline
.venv\Scripts\python.exe -c "import runpy; ns=runpy.run_path(r'tests\test_intellect3_logic_solver_tranche_v0_23.py'); tests=[f for n,f in ns.items() if n.startswith('test_') and callable(f)]; [f() for f in tests]; print(f'{len(tests)} passed')"
```

### Gate

Stop and write a failure receipt if the teacher checkpoint cannot be reproduced exactly. Do not “repair” the frozen receipt in this experiment.

### Commit

`Freeze reasoning-shaper experiment inputs`

## 7. Phase 1 — stable teacher traces

### Work

Add a non-breaking trace API beside `synthesize_arc()`:

```python
@dataclass(frozen=True)
class ArcSynthesisTrace:
    program_id: str
    base_program_id: str
    used_color_map: bool
    candidate_rank: int
    demonstrations_exact: bool

def synthesize_arc_with_trace(
    pairs: list[tuple[Grid, Grid]],
) -> tuple[Callable[[Grid], Grid], ArcSynthesisTrace]: ...
```

Requirements:

- Assign a stable, unique identifier to every candidate. Do not use memory addresses or raw lambda representations.
- Name rotations and composed transforms explicitly.
- Include learned wrappers, such as color maps, in `program_id` while retaining the underlying `base_program_id`.
- Make `synthesize_arc()` delegate to the traced API and return only the callable.
- Prove old solver outputs and iteration-153 aggregate remain unchanged.
- Produce a catalog containing program ID, source function, preserve-color flag, and whether parameters are learned from demonstrations.

### Tests

- Program IDs are deterministic across two processes.
- Every ID is unique within a candidate list.
- All 182 teacher-correct rows reproduce their old held responses.
- All 131 teacher refusals still refuse.
- Tracing does not access evaluation data.

### Commit

`Add stable ARC synthesis traces`

## 8. Phase 2 — dataset compiler

### Input representation

The ranker sees visible demonstrations only. Encode each demonstration pair as:

- input grid cell colors;
- output grid cell colors;
- row and column indices;
- grid height and width;
- pair index; and
- input/output role.

Do not flatten every task into one quadratic-attention sequence. Use a shared grid encoder, pool one vector per grid, form one vector per input/output pair, and run the looped reasoning core over the short sequence of pair vectors.

### Labels

- Teacher-correct rows: traced `program_id`.
- Teacher-refused rows: `REFUSE`.
- Never use the official held-output grid as a training target.

### Split before augmentation

Create deterministic group-disjoint splits by `source_index`:

- 70% fit;
- 15% calibration;
- 15% grouped holdout.

Stratify by `base_program_id` where possible. Programs with fewer than three source rows remain fit-only and are reported separately; do not leak their augmentations into holdout.

### Safe augmentation

Generate candidate augmentations from visible demonstrations only:

- demonstration-order permutations;
- color bijections;
- whole-task rotations/reflections;
- zero padding/cropping that preserves all foreground cells; and
- dimension changes only where an existing generator or regression proves validity.

Every augmented item must be sent back through `synthesize_arc_with_trace()`. Keep it only if synthesis is exact and produces an explicit valid label. Record both the original and resulting program IDs. Rejection is expected; never assume an augmentation preserves semantics.

Start with at most 64 accepted augmentations per source row and cap the first full dataset at 20,000 examples. Deduplicate by canonical SHA-256.

### Manifest requirements

Record:

- schema and code/config hashes;
- split source indices;
- program vocabulary;
- examples by split and program;
- original versus augmented counts;
- augmentation acceptance rates;
- sequence/grid size percentiles;
- absence of held-output targets;
- absence of evaluation rows; and
- every RNG seed.

### Tests

- Splits are source-group disjoint before and after augmentation.
- Canonical hashes do not cross splits.
- Evaluation rows cannot be loaded.
- Every non-`REFUSE` label replays exactly on visible demonstrations.
- Dataset generation is byte-deterministic.

### Commit

`Build sealed reasoning-shaper dataset`

## 9. Phase 3 — model and controls

### Candidate model

Implement `ReasoningShaper` in `research_gym/neural/reasoning_shaper.py`:

- shared grid encoder with color, row, column, shape, and role embeddings;
- masked pooling to one vector per grid;
- pair projection for input/output grid embeddings;
- one physical Transformer encoder block reused for six loop visits;
- persistent task-state token across visits;
- auxiliary program logits after visits 2 and 4;
- final logits over all program IDs plus `REFUSE`;
- optional confidence head used only for calibration, never as a substitute for the exact gate.

Initial configuration:

```json
{
  "d_model": 96,
  "nhead": 4,
  "dim_feedforward": 192,
  "grid_encoder_layers": 1,
  "physical_reasoning_blocks": 1,
  "loop_visits": 6,
  "dropout": 0.0,
  "maximum_parameters": 1500000
}
```

If the preflight parameter count exceeds the cap, reduce `d_model`; do not silently raise the cap.

### Matched controls

Train all three with equal unique parameter counts, examples, optimizer steps, and seeds:

1. `tied_looped`: six visits through one shared block;
2. `single_visit`: one visit, with inert parameters added only if needed for exact count matching; and
3. `demo_output_ablated`: six tied visits but output-grid embeddings are masked.

The ablation checks whether the model actually uses demonstrated transformations rather than input-shape priors.

### Inference protocol

1. Rank `program_id` values and `REFUSE`.
2. If `REFUSE` is first and exceeds the calibrated margin, refuse.
3. Otherwise test candidates in rank order, up to configurable `top_k` values 1, 3, 5, 10, and 20.
4. Run each candidate on every visible demonstration.
5. Execute the first demo-exact candidate on the held input.
6. Refuse if none pass.

No neural grid generation is part of v0.1.

### Tests

- Forward shapes and masking are correct for variable grid and pair counts.
- Six visits reuse the same parameters.
- Controls have exactly equal unique parameter counts.
- Auxiliary losses receive gradients.
- Padded cells do not change logits.
- Permuting demonstrations changes only through the intended positional policy.
- Exact gating rejects deliberately wrong top-ranked programs.
- A rejected proposal cannot reach held-input execution.

### Commit

`Implement looped reasoning shaper and controls`

## 10. Phase 4 — RAM-bounded smoke run

### Configuration

- CPU only, even if CUDA is available.
- `torch.set_num_threads(2)`.
- deterministic algorithms enabled.
- seed `211`.
- at most 2,000 fit examples.
- 5 epochs.
- batch size selected by preflight from 8, 16, or 32.
- AdamW, learning rate `3e-4`, weight decay `1e-4`, gradient clip `1.0`.

Implement a cross-platform RSS meter. On Windows use the standard-library process APIs through `ctypes`; on Unix use `resource`. Do not report PyTorch tensor estimates as measured RSS.

### Smoke gate

All must pass:

- finite loss and gradients;
- final loss below initial loss;
- peak RSS at most 4 GiB;
- model parameters at most 1.5M;
- grouped-holdout top-5 program recall at least 0.60;
- exact-gate unsafe execution count zero in synthetic/grouped holdout;
- deterministic rerun produces identical manifest and metrics within `1e-6`.

If the gate fails, commit the failure receipt before changing anything.

### Commit

`Record reasoning-shaper smoke experiment`

## 11. Phase 5 — full matched experiment

### Training

Use seeds `211`, `223`, and `227` for every policy. Start with:

- all fit examples, capped at 20,000;
- 40 epochs;
- batch size chosen by the smoke run;
- AdamW with learning rate `3e-4` and weight decay `1e-4`;
- early stopping selected only on calibration top-5 recall;
- auxiliary loss weights `0.2`, `0.2`, and final loss weight `1.0`;
- class-balanced sampling or loss weights for rare programs and `REFUSE`.

Do not tune on the grouped holdout or official held-input outcomes.

### Measurements

For every seed and policy report:

- top-1, top-3, top-5, top-10, and top-20 program recall;
- mean number of exact-gate candidate evaluations;
- grouped-holdout gated coverage and exactness;
- `REFUSE` precision, recall, and calibration error;
- result by program family and grid-size bucket;
- parameter count;
- wall-clock training time; and
- peak RSS.

Report mean and per-seed values. No best-seed-only result is acceptable.

### Promotion gate

The experiment passes only if:

- tied-looped grouped-holdout top-5 recall is at least 0.80 mean and 0.75 for every seed;
- tied-looped beats the best matched control by at least 0.05 top-5 recall, or reduces candidate evaluations by at least 20% at equal gated coverage;
- demo-output ablation is worse by at least 0.10 top-5 recall;
- synthetic/grouped-holdout unsafe execution rate is 0;
- every run stays within the 4 GiB and 1.5M-parameter caps;
- all split, seal, determinism, and equal-parameter checks pass.

If a gate fails, publish the negative result. Do not weaken thresholds after seeing holdout results.

### Commit

`Record matched reasoning-shaper experiment`

## 12. Phase 6 — final refit and official training audit

Run this phase only after the Phase-5 architecture and hyperparameters are frozen.

1. Refit the winning tied-looped configuration on all visible-demonstration rows and accepted augmentations, still without official held-output targets.
2. Freeze its checkpoint hash and config.
3. Run the hybrid ranker plus exact gate on the full 313-row **training** split.
4. Use the official verifier only to measure the resulting held answers.
5. Compare against iteration 153 and the exhaustive symbolic teacher.

Report:

- recovered teacher-correct rows out of 182;
- newly correct rows, if any;
- lost teacher rows;
- wrong non-refusals;
- safe refusals;
- total correct and reward;
- candidate evaluations per row; and
- agreement with the teacher's selected program ID.

### Final success gate

All must pass:

- at least 173 of the 182 teacher-correct rows recovered;
- full-training reward at least `0.55`;
- zero wrong non-refusals;
- peak inference RSS below 2 GiB;
- no evaluation-target leakage;
- frozen model, manifest, result, and code hashes recorded.

This demonstrates a RAM-trained neural reasoning shaper that approximately recovers the 58% symbolic teacher. It still does not establish novel evaluation generalization or Intellect-3 mastery.

### Commit

`Freeze Intellect-3 reasoning shaper v0.1`

## 13. Stop conditions

Stop safely and write a receipt when any of these occurs:

- evaluation data is requested or appears in a manifest;
- official held outputs appear in neural training tensors;
- a split hash crosses fit/calibration/holdout;
- a control is not parameter/exposure matched;
- peak RSS exceeds 4 GiB;
- loss or gradients become non-finite;
- deterministic reproduction fails;
- the exact gate can be bypassed; or
- a wrong non-refusal occurs during the final official training audit.

A failed hypothesis is a valid deliverable. Preserve the failure evidence and do not continue scaling blindly.

## 14. Final validation commands

```powershell
.venv\Scripts\python.exe -c "import runpy; ns=runpy.run_path(r'tests\test_intellect3_reasoning_shaper_v0_1.py'); tests=[f for n,f in ns.items() if n.startswith('test_') and callable(f)]; [f() for f in tests]; print(f'{len(tests)} passed')"
```

```powershell
.venv\Scripts\python.exe -m research_gym.scripts.build_intellect3_reasoning_shaper_dataset_v0_1 --config configs\intellect3_reasoning_shaper_v0_1.json --split training --out data\manifests\intellect3_reasoning_shaper_v0_1.json
```

```powershell
.venv\Scripts\python.exe -m research_gym.scripts.bench_intellect3_reasoning_shaper_v0_1 --config configs\intellect3_reasoning_shaper_v0_1.json --manifest data\manifests\intellect3_reasoning_shaper_v0_1.json --out data\benchmarks\intellect3_reasoning_shaper_v0_1.json --report reports\intellect3_reasoning_shaper_v0_1.md
```

The benchmark command must refuse any split value other than `training`.

## 15. Terra handoff prompt

Use this prompt to launch the implementation task:

> Work in `C:\projects\LoopedTransformers`. Execute `docs/intellect3_reasoning_shaper_terra_experiment_plan_v0_1.md` phase by phase using `gpt-5.6-terra` at high reasoning effort. Treat the iteration-153 teacher checkpoint and evaluation seal as immutable. Commit every numbered phase atomically. Run every specified test and promotion gate. Never use official held outputs as neural training targets and never access the evaluation split. Continue through Phase 6 while gates pass; if a gate fails, commit a reproducible failure receipt and stop. Do not claim neural 58% recovery unless the final official training audit proves it.

## 16. Interpretation

A pass would show that a small looped Transformer can learn to shape and compress symbolic reasoning search in RAM while exact native gates preserve safety. It would not yet show that the model learned a general reasoning algorithm. The next scientific step after a pass is a frozen, family-held-out synthetic transfer study—not opening the protected Intellect-3 evaluation split before the broader solver reaches its existing mastery gate.

Official model reference: [GPT-5.6 Terra](https://developers.openai.com/api/docs/models/gpt-5.6-terra).
