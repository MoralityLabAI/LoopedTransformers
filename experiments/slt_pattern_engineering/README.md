# SLT pattern engineering: six linked experiments (development protocol)

Source: [Timaeus position paper, 2025-02-08](https://timaeus.co/research/2025-02-08-position).
Upstream references: [DevInterp](https://github.com/timaeus-research/devinterp), [Structural Inference with Susceptibilities](https://arxiv.org/abs/2504.18274), [EvalMath mechanistic-resolution preflight](https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power), [FSI-01](https://github.com/MoralityLabAI/EvalMath/blob/main/paper/finite_sample_inference.md).

## Run the finite reference

Node 20+; no package downloads, model weights, APIs, or GPUs.
```sh
node experiments/slt_pattern_engineering/pilot.mjs --summary
node experiments/slt_pattern_engineering/pilot.mjs --out /tmp/slt-public-development.json
```

The CLI retains all public development root outcomes, all acquisition candidates, counterexamples and regime outcomes. Output creation is exclusive: use a fresh destination per run. The executable has built-in invariants for the covariance derivative, mixture mass, congruence, trajectory inclusion and probability normalization. No generated receipts belong in git.

The 32 machines have state (q,z) in {0,1}², binary input x, and five binary parameters. q' = a*q XOR b*x XOR c*z XOR d; z' is x or z XOR x. Model 3 is the target. The Gibbs energy is sum_j h_j times shard-average terminal 0/1 loss. The finite prior is uniform. This is a synthetic Gibbs model, not a neural posterior or an LLC estimate. Shard labels are analogies to DataGoblin lanes, not sampled documents. Development seeds are public; none of these results are prospective confirmation.

## Mathematical contract

For p_h(w) proportional to exp(-sum_j h_j L_j(w)) with a fixed prior, the derivative of E_h[phi_r] is -Cov_h(phi_r,L_j). Finite reference checks all 5 depths x 4 shards x 12 worlds by central differences. For a localized neural posterior exp(-beta n L - gamma ||w-w0||²/2), include beta*n if h acts inside the normalized training loss; if h changes effective sample count or the localization, differentiate those terms too. Use a fixed denominator, explicit unit conventions, and an identifiable simplex tangent. Never call local rank, Hessian trace, or finite Gibbs complexity an LLC.

## Six preregistration candidates (not frozen confirmation)

| ID | Training / intervention | Primary endpoint | Matched controls / falsification |
|---|---|---|---|
| DG-SLT-01 | Fixed token budget; static mixture vs curriculum vs susceptibility-selected simplex step; branch same checkpoint with optimizer and token schedule paired. | Independently verified exact reasoning accuracy at equal tokens and FLOPs. | Equal-L2 random simplex directions, opposite direction, static; sign/dose calibration. Reject if the gain is inside sham floor. |
| LT-SLT-01 | Shared-block trajectory at R=1,2,4,8,16; estimate response tensor at each checkpoint. | Prediction error and held-out directional concordance for actual small shard-weight retraining perturbations. | Finite differences on exact Gibbs reference; matched untied depth/parameter and compute controls, equal-dose shams, intervention on shared block. Probe correlations do not establish mediation. |
| RT-SLT-01 | Rank candidate train documents by target susceptibility; compare with existing research-taste scores, length-matched random and diversity selection. | Verifier-accepted experimental decisions / 1k training tokens on new root families. | Same token, license, duplication, source and difficulty strata; dev only for acquisition; negative effects retained. |
| CT-SLT-01 | Exact finite state partition refinement; test neural approximate transition congruence with oracle observations and causal interventions. | Class-transition agreement and multi-step behavioural error on novel roots. | Construct counterexamples to readout-only equivalence; compare random equal-size partitions. Bound errors explicitly before extrapolating. No theorem equating quotient size and LLC is claimed. |
| LCD-SLT-01 | Equal student architecture and token/compute budget: answer-only vs verified trace vs trace+transported internal observables. | Exact transfer to unseen depths and families; trajectory intervention transfer as secondary. | Teacher/student coordinate alignment trained only on train; rank-matched sham, no teacher traces on confirm, compare at matched accuracy. |
| SM-SLT-01 | Hidden regime task; memoryless, fixed mixture, adaptive controller, and oracle. | Exact success and cost under regime changes. | Matched history, token/action budget, shuffled context, static optimal mixture, change-point stress; measure adaptation cost and calibration. |

For the finite pilot, CT exhaustively checks all four states and both inputs for every machine; LCD enumerates every binary sequence of length 1 through 4 and all starting states. These are exact finite-domain checks with floating-point descriptive rates. The 12 corpus worlds and 128 regime roots support development diagnostics only. The minimum meaningful accuracy gain of five percentage points is provisional, not a completed power calculation. The initial fixed sham lacks a calibrated tail. Real confirmation must use the repository's FSI bridge, independent root counts and a matched-sham floor, with a registered primary contrast and multiplicity budget. Never open existing sealed confirmation data to design these experiments.

## Real-model execution ladder

1. Audit the model/checkpoint and corpus manifests; preserve code/data hashes, deduplication, licensing and split custody. Reuse existing gym adapters for Boolean repair, pointer chase, BPD and Storyworld; treat source family as cluster. Establish independent training seeds where comparing training arms.
2. Implement a PyTorch adapter with explicit checkpoint, shard loss, loop observable and optional activation intervention hooks. Start on a small CPU recurrent network, then operator-provided 100M checkpoint. Keep inference no-grad except posterior-gradient sampling. No automatic downloads.
3. Estimate local covariance and LLC separately. Use DevInterp pinned to a reviewed revision; log beta, sample size, localization, step size, chain count, burn-in, trace, chain ESS and between-chain diagnostic. Reject a sampler whose estimates change materially across step size or initialization. For LLC calibrate against an analytically known singular toy; report estimates as local and estimator-dependent.
4. Run paired finite retraining steps at equal token/FLOP budgets; store predictions before evaluating interventions. Report signed prediction errors, actual paired gains and all controls; adapt only on development. For the inverse problem, constrain weights to nonnegative simplex, use ridge/trust region, and shrink dose when residual grows.
5. Use at least 59 independent matched-sham development roots if claiming a distribution-free 95th percentile upper bound at 95% confidence; run EvalMath preflight with actual pilot root effects, not the hoped-for effect. Freeze the independent confirmation population, physical dose, selection history, hypotheses, test family, stopping rules and manifest hash; require explicit operator resource cap before real checkpoint work. If the floor or power gate fails, stay pilot-only.
6. Export only independently verified train examples for distillation; never promote synthetic diagnostics to real benchmark results. Run on locally configured model endpoints; resource caps and no external model downloads. Preserve raw paired outcomes outside git.

## Ownership and handoff

The canonical reference code lives here. DataGoblin's research_loop lane may invoke the finite pilot as a non-promoting offline recipe, with a local checkout of this branch and Node available. CT, LCD and SM work use the same receipt and future backend protocol to avoid duplicating datasets. The real checkpoints, qualified neural sampler, actual corpus mixture optimization, held-out evaluation, and formal Lean proof beyond the finite enumeration are separate outstanding implementation work. No person should be tagged or requested as reviewer by this program.


## Trained CPU development probe

`python experiments/slt_pattern_engineering/neural.py --seed 42 --out /tmp/slt-neural-42.json`
requires a locally installed CPU PyTorch (development run used 2.10.0+cpu). It trains a 553-parameter shared GRU on cumulative parity, evaluates at depths 1,2,4,8,16, then computes local covariance from four full-batch unadjusted Langevin chains (not a qualified equilibrium sampler). It branches the checkpoint into four equal-compute SGD continuations with weighted losses. The smooth posterior observable is negative log loss at the specified depth; the SGD comparison is a distinct estimand. This is not an LLC estimator. Seeds 42–45 are public development seeds; all arms tied in readout accuracy, selected loss was lower than fixed sham on 4/4 seeds, mean selected-minus-sham loss approximately -1.63e-5, and maximum unsplit R-hat across seeds ranged 1.10–1.23. The direction selection and readout are disjoint within each public run, but there is no sealed confirmation or sampler ESS/step-size sensitivity test. Accuracy ceiling and tiny continuous effect mean that this run is suitable only for wiring and redesign. Do not commit generated receipts. The four seeds are independent training runs for descriptive development; their loop depths and chain draws are not independent experimental units.
