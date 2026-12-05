# SLT-BPD-03 — InkyMini behavioral credit for adapter training

This development experiment measures whether supervision weighted by finite, verifier-grounded changes to visible reasoning states improves exact correctness after adapting `thinkingmachines/Inkling-2-Mini:peft:65536:free`. The primary contrast is causal-credit-weighted versus within-root shuffled-credit SFT at reasoning effort 0.2. The provisional meaningful gain is five percentage points. Existing confirmation cohorts are outside the experiment.

SLT-BPD-01 found that proxy component selection lost 2.083 points to full-gradient selection even though it improved immediate audit steps. SLT-BPD-02 found a 0.434-point correct-phase advantage over time-shift with a stronger full-gradient comparator. Those results motivate the weight permutation and the full downstream readout. The finite continuation target follows the delayed verifier returns in BPD's loop-reinforcement work. LCD-12 supplies the exact model identity, Boolean oracle, tokenizer parity check, and LoRA settings. LCD-13 supplies the compact verified SFT precedent and LCD-14 the certificate and replay contract. The portable training export uses their `rlt_gym.aleph_corpus.v1` shape. [SLT-BPD-01/02](https://github.com/MoralityLabAI/LoopedTransformers/pull/452) · [BPD loop reinforcement](https://github.com/MoralityLabAI/BPD/pull/212) · [LCD-12/13/14](https://github.com/MoralityLabAI/LoopedTransformers/pull/439) · [GDK recipes](https://github.com/MoralityLabAI/DataGoblin/pull/289)

## Data and estimand

Each fresh training root has two ordered state labels and one final label. Pointer chasing uses fresh marked permutation structures. Affine composition uses independently checked modular prefixes. Boolean repair uses a compact live-candidate mask for the first and second target constraints, checked by independent bitwise and scalar evaluators. Lean proof construction uses generated closed `Nat` arithmetic goals. The Lean 4.34.1 kernel checks each intermediate numeral, its perturbation, and the final proof term. This pilot covers restricted proof terms over closed goals. Development includes longer generated chains, plus freshly generated recurrent-stopping and nullspace tasks from the LCD curriculum. On the two latter families, base-correct to adapter-wrong transitions measure retention of the capabilities the base demonstrates in this suite.

For each root and state, use four complete continuations with equal prompt lengths, completion cap, and sampling seed. Correct uses the verified initial and current state. Perturbed replaces both numeric tokens with an invalid state. Sham instead replaces two unused tag tokens. Repaired restores the verified current state and retains the perturbed initial token. Independent verification scores the state report and the final result. A missing state report contributes zero to observed restoration and is tracked separately. A change to a visible provisional input state identifies a behavioral effect under this continuation policy. Reasoning effort is the API request setting. Native BPD requires a separately exposed and validated pass-indexed physical intervention.

Let \(Y_C,Y_P,Y_S,Y_R\) be final correctness and let \(g=\tfrac12(Y_S+Y_R)-Y_P\) be the signed downstream target. The two terms contrast a matched placebo record and a restored record with the corrupted state. Report them individually along with \(Y_C-Y_S\), the sham contrast. Fit a family-and-stage mean on training roots, shrinking each cell toward the pooled training mean by four pseudo-observations. Freeze the values and training-row digest before creating the matched adapters. Compare predictions with measured interventions on separate development roots using MAE, a constant-prior reference, and direction accuracy. Evaluate inference at root level, averaging the two repeated states for the preflight. The development confidence and power checks do not open a confirmation readout. [EvalMath preflight](https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power) · [FSI-01](https://github.com/MoralityLabAI/EvalMath/blob/main/paper/finite_sample_inference.md)

## Matched updates and readout

The first four arms consume identical verified prompts, response tokens, initializations, and minibatch order. Inkling's rendered verified state values each occupy a single supervised token. For paired state scores \(s_1,s_2\), set \(d=\operatorname{clip}((s_1-s_2)/2,-1/2,1/2)\) and round to a binary grid of width \(2^{-10}\). Set the two detached token weights to \(1+d\) and \(1-d\). All other supervised tokens have weight one, so every root and every batch has exactly the same effective float32 loss mass across the first four arms. The shuffled arm swaps the two weights, preserving the exact distribution. The difficulty arm uses the frozen reference sampler's token NLLs at the same positions. Uniform SFT uses one throughout the response. Final-only SFT uses the same tasks with the final answer as the whole target and consequently has fewer supervised tokens.

Rank is 8, Adam learning rate is \(1.5\times 10^{-4}\), batch size is 8 and the budget is 30 optimizer steps per arm per seed. The runner calls native `forward_backward` and `optim_step` and saves both optimizer state and a sampler checkpoint. It checks the saved adapter's base and rank and the loaded sampler's exact path. Evaluation uses a paired seed and fixed generation cap at efforts 0.2 and 0.7. Report exact accuracy, base-conditioned repairs and regressions, correct answers per generated token, absolute accuracy gain per million training tokens, and token totals for every phase, including reference-loss scoring and causal measurement. Failed or truncated calls remain in the receipts.

Run Stage D only after a complete seed clears the five-point causal-versus-shuffle floor, beats uniform SFT, and retains accuracy within five points of the base on the retention slice. Collect fresh, completely verified trajectories from the resulting sampler. Measure its credit again on new training roots and compare old and new estimators against finite interventions on the same independent root cohort at their respective source revisions. Both continuations inherit the same successful sampler's training state and optimizer, with the same verified trajectories and budgets. Use a distinct subsequent development cohort to read out causal versus ordinary verified SFT. The new bank is specific to the new source checkpoint.

## Reproduce

Run from this checkout. Use a separate LoopedTransformers worktree at `a2557f83c5cdf170d33f358fc537b52d4a83886c` for the LCD verifier, the Lean 4.34.1 binary, and an EvalMath checkout. Keep all output directories, private root seeds, raw responses, receipts, and checkpoint contents outside Git. Offline build and audit require Python and Lean. Live execution additionally uses `tinker==0.41.0`, `tml-renderers==0.5.0`, and CPU PyTorch for the tokenizer wheel. It does not fetch model weights. Use the environment's Tinker credential configuration. The exact `:free` model is mandatory. The HTTP guard stops on rate or billing responses.

```sh
python -m experiments.slt_bpd03.run smoke --out "$SLT_PRIVATE/smoke"
python -m experiments.slt_bpd03.run build \
  --lcd "$SLT_LCD_SOURCE" --lean "$SLT_LEAN" --out "$SLT_PRIVATE/roots" --revision
python -m experiments.slt_bpd03.run audit \
  --lcd "$SLT_LCD_SOURCE" --lean "$SLT_LEAN" --input "$SLT_PRIVATE/roots" --out "$SLT_PRIVATE/audit"
python -m experiments.slt_bpd03.run collect \
  --lcd "$SLT_LCD_SOURCE" --lean "$SLT_LEAN" --evalmath "$SLT_EVALMATH" \
  --input "$SLT_PRIVATE/roots" --out "$SLT_PRIVATE/credit"
python -m experiments.slt_bpd03.run train \
  --lcd "$SLT_LCD_SOURCE" --lean "$SLT_LEAN" --evalmath "$SLT_EVALMATH" \
  --input "$SLT_PRIVATE/roots" --credit "$SLT_PRIVATE/credit" --out "$SLT_PRIVATE/train" \
  --revision --second-seed
```

The `audit` phase also accepts `--credit` and `--training` to recheck provider-ledger outcomes, split membership, and effective training budgets from saved receipts. Preserve each output directory. A failed launch gets a fresh journal. Training uses waves of up to two concurrent arms and closes each wave’s session after its checkpoints are saved. After a trainer timeout or interrupted output stream, `train --resume-training <prior-run>` reuses only arms with a complete optimizer ledger and matching save receipts. Failed arms start from the same base and seed with the recorded control weights. Repeat `--resume-training` to supply multiple saved journals. A recorded rate or billing stop blocks this recovery path. The live registration records the exact settings and source digests used, including changes made during instrument qualification. Public fixture seeds belong in offline GDK runs. Use fresh private roots for model experiments.

### Replay the archived evaluation without Tinker

```sh
python -m experiments.slt_bpd03.readout_audit --receipts "$SLT_PRIVATE/training-final" \
  --out "$SLT_PRIVATE/readout-audit-local.json"
```

This standard-library command uses the first seed's evaluation export, run journal, training receipt, summary, and FSI-01 input and output. It checks the registered runner hashes, loaded checkpoint identities, journal/export parity, paired denominators, and saved metrics. Its output keeps per-root completion lengths and classifications, without copying response text. Store the report outside Git. The `dev` and `retention` results each have separate reports for both efforts.

The audit tracks provider termination and visible answer validity separately. A cap hit requires both `length` and the recorded cap. An under-cap stop is an observed provider termination. The answer classification uses the saved last text segment, the task-family output contract, and the archived verifier bit. The archive omits token IDs and other generated segments, so it cannot resolve the internal reason for stopping or replay token-level decoding. The audit needs no root-generation bundle, Lean invocation, model client, or credentials.
