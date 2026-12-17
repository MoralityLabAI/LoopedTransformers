# Native NoCoT diagnostics for BPD gyms

This suite trains and executes the registered native models, then scores their terminal task answers at fixed input and checkpoint across recurrence depths. The default matrix contains 12 gyms, seeds `151` and `163`, and depths `1, 2, 3, 4`. Its outputs are public development measurements for engineering review.

**Official NCRI and NCKI remain pending.** These models expose symbolic vocabularies or task-specific heads. Their receipts set official benchmark eligibility to false and leave both indices null. A language-model evaluation requires a qualified checkpoint and tokenizer, the registered benchmark bank, and an audited capture and grading path. The separate `lbf21.py` contract and pinned placer support that later path.

## Registered models and controls

`registry.py` owns the expected gyms, arms, source pins and physical execution rules.

| Group | Gyms | Model and comparison |
| --- | --- | --- |
| LT | `lt_rmp_pointer_chase`, `lt_rmp_gated_pointer_chase`, `lt_rmp_reachability`, `lt_rmp_sudoku4`, `lt_aux_masked_pointer_chase`, `lt_aux_modular_recurrence` | Tiny native LOOP-T teachers. Every family fits native BPD factors and evaluates trained dense, wrapped clean, learned reconstruction, component ablation and identity-sham arms. |
| BPD TRM | `bpd_trm_sudoku4`, `bpd_trm_arc_style`, `bpd_trm_storyworld` | The repository's shared attention TRM task models, with native continuation and a latent-state reset control. Sparse factor fitting is marked unfitted in these companion receipts. |
| BPD routing | `bpd_inkling_router` | A learned recurrent routing control with native and state-reset arms. Its architecture is a small routing network. |
| BPD SLM | `bpd_loop_slm` | Native LoopedDecoderLM trained with trace SFT and a separate final-only SFT recipe. The final-only model receives an actual BPDTrainer fit, full reconstruction, sham and component-ablation checks. |
| DataGoblin | `dg_native_aleph` | Tiny native Aleph with terminal synthetic tasks. The backend compares its calibrated BPD-selective path with baseline, ordinary SVD, random-subspace and shuffled-mask controls. Its factor estimator is a utility-weighted SVD of loop deltas. |

The LT factor interface originates in `research_gym.interp.aux_gym_v2_native_bpd`; metadata identifies its extension to the four RMP families. Each fit freezes the teacher and learns factors at `blocks.0.mlp.2`. The component chosen for ablation comes from fitted weight norms before development evaluation.

The SLM recipes each receive `1,600` optimizer updates by default. Trace SFT supervises three response tokens per example; final-only SFT supervises one. Every scored NoCoT row reads a single first response token against the final task answer. Trace-enabled reference scores are retained separately with their emitted reasoning-token count. SLM full reconstruction retains the fitted residual; LT reconstruction masks the residual to zero. The receipts record these distinct interventions.

`bpd_ncg02` is outside the default recurrence registry because its axis changes the number of NOOP input delays in a GRU. Inventories under `sources/` document pretrained language checkpoints and memory companions that need separate adapters, assets or evaluation contracts.

## What a passing run establishes

Task roots are generated independently of scored model outputs. Training, factor calibration and development inputs follow each adapter's recorded split policy. A given development root keeps its prompt and target across the registered arm/depth matrix, while checkpoint identity remains fixed within each arm. The contract rejects missing cells, repeated receipts, changed parameters, unsupported answer interfaces and unexpected physical execution counts.

Forward hooks witness the native computation. LOOP-T uses one shared block per requested depth; the TRM registration counts two physical block calls per outer step. Routing counts writer calls. Aleph checks its own repeated-core schedule. These clocks appear in the receipts because a depth label alone cannot establish equal compute.

The scored answer can be a scalar class or a complete task-class array. `text_cot_tokens=0` records the terminal-answer policy. Weights remain frozen throughout a scored recurrence sweep; a state hash binds every named tensor, dtype and shape. Interventions have their own arm identities and preserve the same underlying checkpoint within that arm.

`native_contract.py` reports correctness and latency by arm/depth, plus paired depth effects relative to the smallest registered depth. Root-level bootstrap intervals are descriptive, and conservative bounds retain the registered comparison count. Repeated depths, variants and model seeds do not become independent task evidence merely by adding rows. Reports keep `scientific_confirmation=false`; CI success establishes the execution and receipt contracts. Task competence, causal effects and population-level claims require their own frozen criteria and sufficient independent evidence.

## Source revisions

The active LoopedTransformers checkout supplies this harness and records its commit and source-file hashes. Auxiliary checkouts must match `SOURCE_PINS` in `registry.py`.

| CLI source argument | Repository | Required commit |
| --- | --- | --- |
| `--bpd-native-root` | `MoralityLabAI/BPD` | `722613a80d80af0e80bb9f5ac1ce83eef111e4f7` |
| `--bpd-root` | `MoralityLabAI/BPD` | `25c31aa0dfc2f1a6525de11fea47d299bc221ecc` |
| `--bpd-slm-root` | `MoralityLabAI/BPD` | `42ecc8e8dc3675a839167a588767f53fba1224ff` |
| `--looped-slm-root` | `MoralityLabAI/LoopedTransformers` | `68eb6f1c2cca99809e83142f6802c429decb6d3a` |
| `--dg-root` | `MoralityLabAI/DataGoblin` | `82b88c8592c69fa209b57ef4dac2040db127f278` |

The historical SLM decoder needs its own pinned checkout because the active harness has a different commit. The upstream placer audit in `lbf21.py` binds benchmark commit `2956bd1b987a019ec673aac148b87da12f18dae9` and exact grader/placer hashes. Native task accuracy never supplies an official placement.

## Run the CI groups

Use Linux with Python 3.12. The workflow installs CPU PyTorch `2.10.0` and the dependencies in `requirements-ci.txt`. Prepare clean auxiliary checkouts at the revisions above. Run these commands from the active LoopedTransformers repository root, replacing the source paths with those checkouts. Each output directory must be fresh.

```bash
python -m research_gym.nocot_recurrence_01.ci_group \
  --group lt --out /tmp/nocot-lt \
  --seeds 151 163 --steps 64 --eval-cases 32 \
  --depths 1 2 3 4 --threads 2 --require-clean-sources \
  --bpd-native-root /path/to/BPD-native

python -m research_gym.nocot_recurrence_01.ci_group \
  --group bpd --out /tmp/nocot-bpd \
  --seeds 151 163 --steps 64 --slm-steps 1600 --eval-cases 32 \
  --depths 1 2 3 4 --threads 2 --require-clean-sources \
  --bpd-root /path/to/BPD-current \
  --bpd-slm-root /path/to/BPD-SLM \
  --looped-slm-root /path/to/LoopedTransformers-SLM

python -m research_gym.nocot_recurrence_01.ci_group \
  --group dg --out /tmp/nocot-dg \
  --seeds 151 163 --steps 64 --eval-cases 32 \
  --depths 1 2 3 4 --threads 2 --require-clean-sources \
  --dg-root /path/to/DataGoblin
```

`ci_group` launches each gym/seed in its own bounded subprocess and retains failures. The GitHub workflow at `.github/workflows/nocot-bpd-gyms.yml` runs every group on pull requests that touch this package. Its manual dispatch also runs the full matrix:

```bash
gh workflow run nocot-bpd-gyms.yml --ref YOUR_BRANCH
```

The group output contains `group-summary.json` and `group-summary.md`. Per-run captures live under `captures/GYM/seed-SEED/` and include the frozen registration, `rows.jsonl`, `report.json`, `summary.md`, checkpoints and factor artifacts where applicable. Logs and failure receipts support inspection of failed cells. Artifact hashes bind the files used for the report.

## Resource supervision and checks

Each worker receives a 600-second wall deadline, an 8-GiB per-process address-space hard limit and a 4-GiB aggregate RSS limit for its owned process group. `bounded_run.py` creates a new session and process group, applies `RLIMIT_AS` before executing the worker, and samples `/proc` every 0.1 seconds. RSS is summed across group members, including children whose original leader has exited. Shared resident pages are charged in each process that maps them.

Workers and their descendants must retain that inherited process group. Termination signals target only the owned group, with escalation for surviving members. Any grace period fits inside the remaining wall budget. Wall/RSS violations return status `124`; the address-space limit can produce an allocation failure with the worker's own exit status. The RSS check is sampled, while `RLIMIT_AS` is enforced by the kernel for each process.

```bash
python -m pytest -q research_gym/nocot_recurrence_01 \
  --ignore=research_gym/nocot_recurrence_01/vendor
python -m ruff check research_gym/nocot_recurrence_01 --exclude vendor
```

The bounded-run tests cover finite positive limit validation, aggregate group accounting, child RSS, a descendant that ignores SIGTERM, continued supervision after leader exit, and the inherited address-space cap.
