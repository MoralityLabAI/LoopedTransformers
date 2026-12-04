# WORKSPACE-01: horizon-conditioned causal workspace lens

Development protocol, 2026-12-04. Motivated by Anthropic's
[interpretability priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html).
This pilot joins existing SPC-03J full-state recurrence, SPC-04 native
training and the EvalMath FSI-01 evidence policy. Read the repository
AGENTS.md, [mechanistic-power skill](https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power)
and [FSI-01](https://github.com/MoralityLabAI/EvalMath/blob/main/paper/finite_sample_inference.md).

## Hypothesis and frozen development design

A linear observer fitted to the correct first hop may identify a direction
whose physical intervention affects a later answer on the original model.
Let h_r be the complete token state, F_e the native recurrence and L the
native readout. For final gold/foil margin m, the horizon-conditioned
directional sensitivity is D(m∘L∘F_e^(R-r))(h_r)v. Autograd and central
finite differences must agree at a small fraction of the registered dose.
We separately measure the nonlinear effect at the registered dose.
This is our recurrent margin lens, not a reproduction of Anthropic's
text-decoding Jacobian lens.

- Native eight-node LoopedChase, SPC-04 three-hop training recipe, one
  new training seed 541201, 1200 training steps, CPU only.
- Source-only seed registry begins at 541202. 512 distinct graph
  permutations for observer fit; 64 other permutations for development.
  Rejection uses permutation identity only, never model scores.
  Training-graph overlap is not audited, and distinct permutations do
  not imply independence of all task observations. No structural OOD claim.
- Observe after loop 1, answer after loop 3. Fit centered ridge against
  first-hop labels; freeze weights before evaluating development.
- Current gold vs highest competing probe class selects the direction.
  The final gold vs clean highest competing final class defines a
  fixed margin across all arms. Both labels come from the task oracle:
  this is an oracle-assisted diagnostic, not a deployable monitor.
- Intervene at 5% of the complete state's Euclidean norm, using the same
  positive and negative doses. Primary development contrasts compare the
  probe plus arm with each of a shuffled-label ridge direction and a
  Gaussian sham, matching the candidate's norm separately at every token.
  Current-head and final-margin gradients are global-dose comparators;
  their support need not match the candidate. The latter is an oracle
  comparator and cannot independently establish mediation.
- Report all roots, all five arms, no intervention selection on dev,
  raw logits, correctness, signed margins, token doses, derivative errors,
  source and checkpoint hashes. Derivative and forward checks fail closed.
- Scientific minimum: 0.20 final-margin units, with a provisional floor
  equal to max(0.20, largest absolute development plus-sham margin
  change). Descriptive pilot only; the floor is not a validated
  population tolerance bound. Accuracy is secondary.
- The trained checkpoint is shared by all dev roots; checkpoint count=1.
  No p-values or confirmation verdict. Smoke tests use a separate
  untrained instrument run, not evidence for trained reasoning.
  A future confirmation requires a new frozen model cohort, independently
  generated roots, resolved effect floor and power preflight, a frozen
  complete comparison family, and FSI-01 for paired binary correctness.
  No confirmation partition is generated or accessed by this package.

## Reproduction

    python -m pip install numpy==2.3.5
    python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
    python -m mechinterp.workspace01.run --smoke --out /tmp/workspace01/smoke.json
    python -m mechinterp.workspace01.run --out /tmp/workspace01/development.json

The hosted workflow executes the smoke test before the trained pilot and
archives both receipts. A green workflow means engineering checks passed,
not that the hypothesis survived. No API keys, GPU or remote LLM inference.

## Next stages (not implemented here)

WS-01B: cross-loop subspace persistence, held-out temporal transport,
matched-rank controls. WS-01C: preregistered repair and necessity on
competent frozen checkpoints. WS-01D: transfer to independently verified
NEC Boolean worlds, Storyworld and Lean task families. WS-01E: semantic
bottleneck descriptions with verifier and causal reconstruction losses.
WS-01F: compare text-only and activation-based detection of benign
synthetic latent policy-state violations with fixed false-positive budgets.
WS-01G: agent-driven intervention search restricted to development.
WS-01H: train on verified receipts, evaluate on untouched task families.
No new claim about frontier systems or global workspaces follows from this
miniature model.
