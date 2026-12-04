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


## SLT-02: graph pointer chasing and continuous learning control

CPU-only public development commands (locally installed PyTorch; SciPy for the analytic reference). Choose fresh output paths.

```sh
python experiments/slt_pattern_engineering/pointer.py --seeds 51 52 53 --train-steps 25 --mala-steps 240 --out /tmp/pointer-early.json
python experiments/slt_pattern_engineering/pointer.py --seeds 51 52 53 --train-steps 100 --mala-steps 120 --out /tmp/pointer-late.json
python experiments/slt_pattern_engineering/stages.py --out /tmp/stages.json
python experiments/slt_pattern_engineering/control.py --out /tmp/control.json
python experiments/slt_pattern_engineering/llc_reference.py --out /tmp/llc-reference.json
```

All four probes ran on CPU. The pointer pilot uses a 1,342-parameter tied attention/GRU model; train/dev/readout graphs are distinct within each seed, with the training target trajectory length four. The early three-seed mean R8 accuracy is 23.70% before continuation. After 30 equal-compute fixed-batch updates, susceptibility 22.66%, direct gradient 22.66%, sham 22.40%, static 22.14%, opposite 21.61%. The 100-update starting checkpoints saturate (R8 100%, R16 99.74%). The initial late run preceded addition of the extra direct-gradient arm; the four existing arms are unchanged by that source addition. MALA uses full-batch energy, a fixed local quadratic and the forward/reverse proposal ratio. Four chains at each of two step sizes are only a development diagnostic. Early max split R-hat 2.43, min approximate ESS 4.99, tangent cosine range 0.617–0.882; 0/3 pass. No posterior or LLC estimate qualifies.

The dense sweep (seeds 61–63) measures every five updates, including 384 one-edge counterfactual pairs (one per graph) and off-path equal-Hamming sham changes. R1 reaches 96.09% at step 60, R8 57.03%, paired original-and-counterfactual correctness 28.91%. At step 75 all 384 pairs are correct. This is observed behavioral transition-following on a public development suite, not identification of the hidden circuit. Selection of the changed edge is deterministic and not position-balanced. Graphs are nested within independently initialized training runs; repeated checkpoint scores and manipulated variants are correlated. No sealed readout was accessed.

For online control, seeds 71–73 begin at 45 Adam updates; 40 equal-compute SGD continuation updates use 32 fresh graphs per step. At fixed current theta, define T_w(theta)=theta-eta*sum_j w_j grad L_j(theta). The exact derivative of V(T_w(theta)) with respect to w_j is -eta*<grad V(T_w(theta)),grad L_j(theta)>. Center the four scores on the simplex tangent; compare equal-L2 response, opposite and sham directions, plus uniform. The code computes all instrumentation in every arm. Double precision central differences at the first step agree within 3.03e-11. Final readout R8 accuracy: static 31.51%, response 29.43%, opposite 29.43%, sham 30.73%; corresponding cross-entropy 1.96137, 1.94527, 1.97879, 1.96647. The surrogate improved while exact accuracy did not. This is descriptive negative evidence; three seeds and uncalibrated sham floors preclude confirmation or equivalence claims. The direction is the derivative of one update around a uniform step, not a long-horizon gradient.

The analytic reference integrates a uniform prior for K=x², K=x²+y² and K=x²y². Their asymptotic RLCTs are 1/2, 1 and 1/2 (product pole multiplicity two). With beta=1e3 the product's beta E[K] is 0.38728; at beta=1e12 it is still 0.46621. These deterministic quadrature checks illustrate slow logarithmic convergence, and cannot certify the uninstalled DevInterp package or the neural sampler.

CT-SLT: Quotient.lean states transition commutation, trace preservation with factored observables, and equivalence of one-step congruence with congruence for all finite action words. The standalone pinned Lean 4.19 workflow checks these three theorems and prints their axioms. The hosted workflow passed all three axiom-free proofs at commit 4216066b76b1e9661f4c74627ecd3e7a857393c5 after removing a propext dependency.

Next gate: compare margin/verified counterfactual objectives and multi-step control around the developmental transition; use independently sampled training runs, random matched shams and predeclared primary endpoint with effect floor and prospective split custody. Actual DataGoblin documents, Inkling checkpoints and licensed compute remain outside this pilot.


## SLT-03: finite-horizon curriculum control and evaluation coverage

Run with local CPU PyTorch and NumPy (no downloads):
```sh
python experiments/slt_pattern_engineering/horizon.py --out /tmp/horizon.json
python experiments/slt_pattern_engineering/horizon.py --seeds 85 86 87 88 --blocks 5 --out /tmp/horizon-short.json
python experiments/slt_pattern_engineering/horizon_analysis.py /tmp/horizon.json /tmp/horizon-short.json --out /tmp/horizon-analysis.json
```

At fixed future mixture choices, the exact response of V at horizon H to the first mixture weight w_j is the contraction of the terminal eval gradient with the ordered product of intervening SGD Jacobians (I-eta Hessian of the future loss), applied to -eta grad L_j. Differentiation through the four-update functional SGD rollout implements this expression. Adaptive future feedback and momentum would require additional derivatives/state. In the exact convex two-dimensional counterexample, first-step losses are squared distance to +/- a with a=(1,-9/10), eta=1, theta0=0, mixture (1/2+z,1/2-z). The next loss is 9*x^2/20 and V=x+y. The immediate derivative is 1/5; the two-step derivative is -8/5. Even convex losses and a stable subsequent step permit sign reversal.

The seven arms share the initialization and all training batches per seed. Each of 12 blocks uses four SGD updates (eta=.5), applies a zero-sum weight shift of L2 norm .2 at the first step (uniform for static), and holds the later weights uniform. Every arm computes all four response gradients and all seven candidate continuations at each decision, so nominal candidate rollout and model-update budgets match. The discrete verifier search may choose the uniform candidate or the opposite pair direction; ties use the smooth pair margin. One extra finite-difference audit is performed at the first static state, and does not affect weights. This is a deliberately compute-matched comparison with known future train batches, not a demonstration of acquisition efficiency or online prediction of unknown data. The first derivative audit at epsilon 1e-4 failed its 1e-6 absolute tolerance (1.52e-5 truncation error); the smaller epsilon 1e-6 smoke and both full runs passed, worst error 1.66e-9. No threshold was relaxed.

Development and readout contain 48 and 128 graph roots per seed, each with a random valid on-path answer-changing edit and random valid off-path answer-preserving edit. Every variant is reserved before training. Exact correctness means both original and changed answer match the oracle; sham stability is separate. The pair surrogate is a smooth minimum of the two correct-class log odds. All arms finish 55 common Adam initialization updates plus 48 continuation updates in the long run (seeds 81–84). They tie at 99.609% pair accuracy. Within the static trajectory, four-step CE beats one-step CE on the four-step development objective at 43/48 checkpoints; pair-margin at 44/48. Centered direction cosine is negative at 12/48 and 9/48 respectively. These are descriptive, repeated measurements on four training seeds.

The shortened run (20 continuation updates, new seeds 85–88; selected after observing the ceiling in the long pilot) yields final paired accuracy: static 93.9453%, one CE 94.1406%, horizon CE 94.3359%, one pair 94.3359%, horizon pair 94.9219%, random sham 93.75%, verifier search 94.3359%. Horizon pair's gain over static is 0.9766 pp and over sham 1.1719 pp, under the provisional 5 pp floor. Per-seed gain versus static: 0.78125, 0, 3.125, 0 pp. No independent confirmation or superiority/equivalence claim. Long and short runs took 37.5 and 16.4 seconds in the local CPU environment, peak RSS under 326 MiB (internal elapsed timer excludes imports; RSS measured by the time wrapper). Generated receipts are kept outside git.

Evaluation coverage: on the mixture simplex tangent U={delta:sum delta=0}, let E stack centered response covectors of available evals, and c be a centered response of a target future capability. Then E delta determines c dot delta for all delta in U iff c lies in row(E). Necessity follows by choosing delta in ker(E) with nonzero projection of c; sufficiency follows by expressing c as a linear combination of rows. Under a radius rho trust region the largest hidden linear target change along ker(E) is rho times ||Proj_ker(E)c||. This is local first-order geometry; it gives no global reachability or learning guarantee. Adding horizons/evals can improve coverage, but scale and noise must be considered before numerical rank becomes an empirical certificate.

The auditor rechecks all graph edit labels, uniqueness among evaluation variants and raw readout predictions, and computes normalized response row geometry. Long pilot: four rows span the three-dimensional simplex tangent numerically at 48/48 checkpoints (SVD relative to unit rows, absolute cutoff 1e-6). The fraction of the unit future-pair covector lying outside the two immediate eval rows averages 0.280, max 0.968. Short pilot: rank three at 20/20 checkpoints, mean missing norm 0.297, max 0.977. Median third singular values 0.169 and 0.172. These are not noise-qualified ranks, and the checkpoints are clustered. Next: select new evals by target projection residual and noise-calibrated singular values, add an intermediate stopping-cost endpoint, register new independent root populations and matched controls, and test whether a larger dose/horizon produces effects above the scientific floor.


## SLT-04: automatic evaluation discovery with independent response splits

Run on local CPU PyTorch and NumPy; fresh output paths; no downloads:
```sh
python experiments/slt_pattern_engineering/discover.py --out /tmp/discovery.json
python experiments/slt_pattern_engineering/discovery_resolution.py --out /tmp/discovery-resolution.json
```

### Local geometry and an uncertainty-aware action rule

On the orthonormal simplex tangent, write P=E^dagger E, r=(I-P)c, b=(I-P)a for existing eval response rows E, target c and new row a. If b!=0 the squared projection-residual reduction is (r dot b)^2/(b dot b), by adjoining the orthogonal projection onto span(b). If b=0, reduction is zero. With four data lanes and two independent base rows, every third independent row spans the entire tangent, so exact coverage reduction ties. The geometric control breaks such ties by largest orthogonal row norm. This can still amplify error and does not imply a well-conditioned measurement.

If the true response satisfies ||c-c_hat||<=epsilon and the target's Hessian in the trust region has operator norm <=M, then a perturbation delta of norm rho in the direction c_hat has target gain at least rho*(||c_hat||-epsilon)-M*rho^2/2. For M>0 the maximizing certified radius is min(rho_max,max(0,||c_hat||-epsilon)/M), with rho_max chosen to preserve simplex feasibility. This follows from Cauchy-Schwarz and Taylor's bound. The statement is conditional on valid bounds; ordinary split agreement or an empirical standard error alone does not certify epsilon. No empirical controller here claims this guarantee.

### Generated families and experiment custody

Twelve generator specifications are the Cartesian product of graph structure (random mappings, permutations, single cycles, concentrated destination pool) and evaluation depth (2,4,8). Every root carries one random valid on-path answer-changing edit and an off-path answer-preserving edit. The target has depth 12 and at least five distinct preterminal visited nodes. The generator rejects duplicates across all evaluation variants and excludes the reserved graph set from later training. These are public development distributions; disjoint graph tuples do not establish independence of graph-isomorphism families.

Each seed reserves A/B/C response splits and a separate 128-root final readout before training. A and B each contain 12 roots per candidate, 24 base roots and 36 target roots. Existing rows are immediate R4 CE and pair margin; candidates and target are four-update future pair margin. A/B select and fit a scaled ridge reconstruction (ridge .10); C candidate/base rows produce the proxy control vector, while C target is used for diagnostic scoring only. Candidate cross-fit selection minimizes symmetric A-to-B and B-to-A normalized prediction error. The direct-anchor control uses the mean A/B target derivative. All seven arms compute the same response atlas and adopt one four-update trajectory per block. Static is uniform; the other arms use a .2 L2 shift at the first update and uniform weights for the remaining three. No arm has access to final readout for decisions. The policy is permitted small target anchors, so this is not target-free evaluation discovery. It uses known future training batches and equal nominal instrument work, not an acquisition efficiency benchmark.

### Results and limits

Seeds 91-94, 50 Adam updates then five four-update continuation blocks (SGD eta=.5), 512 final readout graph roots nested within four trained seeds. Final R12 paired correctness: static 31.0547%, base 30.4688%, geometry 31.2500%, crossfit 30.8594%, random 30.6641%, maxnorm 30.8594%, direct anchor 31.0547%. Geometry's +0.1953 pp versus static is below the provisional 5 pp effect floor. All outcomes, including failures, retained in the receipt. Maximum finite-difference discrepancy against sampled autodiff endpoints 1.96e-10. The matched geometry audit occurs only at the first static checkpoint. Mean relative prediction error at 20 nested static checkpoints: base 2.674, geometry 3.041, crossfit 2.426, random 10.806, maxnorm 2.791, direct anchor 1.747. Near-zero target norms inflate this metric. It is descriptive rather than a confirmation statistic.

Resolution study uses four new public seeds 101-104, each with five static trajectory checkpoints. Generate 48 candidate, 96 base and 144 target roots per response split. A/B use nested prefixes of 12/24/48 candidate roots (2x base and 3x target); C stays full and fixed for every comparison. Per-root FD response vectors are retained. Random pooled squared error averages all 12 possible random choices; random cosine in the raw summary is the fixed index-zero candidate, not an averaged random-policy cosine. Crossfit mean cosine rises from .151 to .173 to .436; direct target anchor .335/.377/.426; base .072/.043/.078; geometric .125/.125/.077. Pooled relative RMSE for crossfit 1.125/2.491/1.322. Direct target signal norm divided by root-level estimated standard error averages 1.39 and 1.36 on full A/B and 1.29 on C. The extra roots improve the descriptive cosine but not all error measures. Sampled target directions remain poorly resolved, and no candidate has a noise-qualified coverage certificate. Root-level SE is a development diagnostic, not an independence proof or prospective confidence bound. No powered result or real-model promotion is claimed.

Local execution for the first pilot (four independent invocations) took ~33 seconds wall time and <339 MiB peak RSS; the nested study (two invocations) ~15 seconds wall time and <334 MiB. Locally executed source git blobs: discover.py 9f61b4d84f362cc12bf607167af459d53ac347d9; discovery_resolution.py a96f00b6fa13137a5b7dbbb6ac94be1b55efdd93. Generated raw receipts stay out of git.

Next experimental gate: test variance-reducing paired generator strata and a noise-aware abstaining curriculum controller; predefine effect size and dose, calibrate matched sham variation, check error/conditioning on independent development roots, then use EvalMath FSI-01 on prospective heldout training seeds. Increasing response matrix rank alone is inadequate. Actual corpus data and Inkling remain outside this pilot.
