# LMT-01: loop-depth robust Muon and decoder-tangent optimization

Status: exact-arithmetic derivations, CPU unit checks, and a small development-only neural pilot. No production optimizer change, native Theta checkpoint, Lean proof, or confirmation claim. Created 2026-12-14 against LoopedTransformers base 68eb6f1c2cca99809e83142f6802c429decb6d3a.

## Depth-indexed geometry

For a tied matrix W and distinct endpoint losses L_l, let G_l = dL_l/dW, including every occurrence of W on the path to endpoint l. This is a depth-indexed order-three tensor of gradients. Occurrence-wise contributions to one terminal loss are a different object. Ordinary Muon's exact spectral oracle polarizes the aggregate gradient or momentum matrix. Given a chosen normalization g_l = G_l / s_l, s_l > 0, define a common descent score for W_new = W - eta D:

    rho = max_{||D||_op <= 1} min_l <g_l, D>
        = min_{p in simplex} ||sum_l p_l g_l||_*.

Proof: the pointwise minimum equals minimization of a linear function over the probability simplex. Both strategy sets are compact convex; the payoff is bilinear. Finite-dimensional minimax exchanges max and min. Spectral/nuclear norm duality evaluates the inner maximum. For a fixed mixture, the SVD polar factor is a maximizing response. At a singular optimum, one arbitrary polar factor need not realize the maximin solution. The primal average of response directions is feasible and supplies a lower bound; the smallest mixture nuclear norm supplies an upper bound. Exponentiated weights on the minimizing depth player provide a cheap-to-state convergent oracle; with scores bounded in [-B,B], exact responses, T rounds and learning rate sqrt(2 log(L)/T)/B, the average-game gap is at most B sqrt(2 log(L)/T) in exact arithmetic. The implementation keeps the best bounds. Floating-point brackets are numerical estimates, not directed-rounding certificates.

Explicit witness: g_1 = diag(1,0), g_2 = diag(-3/4,1/4). Equal-weight polar is I and scores (1,-1/2). The maximin score is 1/7, attained by D = diag(1/7,1). Indeed D_22 <= 1 and the two inequalities D_11 >= rho and -3 D_11/4 + D_22/4 >= rho imply rho <= 1/7. Opposite nonzero gradients have optimal score zero. A positive score is a first-order common descent guarantee on these losses. For a finite step, if L_l has local Hessian operator bound M_l in Frobenius geometry, the gain is at least eta <G_l,D> - eta^2 M_l ||D||_F^2 / 2. No generalization or trajectory guarantee follows from the local score. Momentum changes which gradients the certificate addresses.

## Theta tangent geometry

The released Theta model is a conditional weight-space autoencoder; its authors report Muon on matrix parameters. See https://weightspacelabs.ai/theta/ and https://github.com/weightspacelabs/theta. We use its decoder as a possible future nonlinear coordinate chart. For a deterministic differentiable decoder f at z, J = df/dz, q_l = J^T vec(g_l), H = J^T J + lambda I with lambda > 0:

    rho_z = max_{d^T H d <= 1} min_l q_l^T d
          = min_{p in simplex} sqrt(q_p^T H^-1 q_p), q_p = sum_l p_l q_l.

The same minimax argument applies to the ellipsoid. The constraint bounds physical Frobenius displacement plus a latent ridge penalty. It differs from the full-weight spectral constraint. H times a vector uses JVP followed by VJP and a ridge term, with no explicit Jacobian. For any approximate solve x and r = q - Hx,

    q^T H^-1 q = 2 q^T x - x^T Hx + r^T H^-1 r
                <= 2 q^T x - x^T Hx + ||r||^2 / lambda.

This gives an exact-arithmetic dual upper bound even for truncated conjugate gradient. Normalize x in the H metric for a feasible primal direction. A zero lower bound and nonzero upper bound means the solver has not resolved positive common descent. A tight zero upper bound identifies a first-order obstruction under the stated chart/metric, not a global weight-space impossibility.

Cached variant: solve H x_l = q_l once per depth, approximately if necessary. Put q_l, x_l, Hx_l in rows of Q, X, Y. Define C = Q X^T, S = (X Y^T + Y X^T)/2, R = Q-Y, B = C+C^T-S+RR^T/lambda. For a mixture p, x(p) = X^T p; energy = p^T S p and upper squared score <= p^T B p (i.e., the true squared dual norm is bounded by this expression). The response scores are C p / sqrt(energy). All game rounds use only depth-by-depth matrices after the initial L solves. The final direction is synthesized in latent space and its physical metric norm rechecked. In exact arithmetic with exact solves this is equivalent to the uncached game. With inexact solves the returned primal/dual bracket remains valid in exact arithmetic but may be wide. The implementation stores O(L dim(z)) vectors and performs at most L(cg_steps+1) metric products plus the initial depth VJPs and final JVP. Native memory and forward-AD support remain unverified.

Use anchored edits W_new = W + f(z - eta d) - f(z) rather than replacing W by f(z - eta d): a lossy reconstruction otherwise changes the baseline. Recheck realized norm and endpoint losses, use backtracking and compare against anchored zero-edit. Tied parameter aliases must share one canonical physical tensor. A nonlinear decoder can move outside its local tangent; measure the finite-difference residual and do not transfer a local certificate to finite edits without checking curvature. In a real checkpoint, freeze exact LAPE key/shape metadata, checkpoint hashes, dtype and decoder mode; do not include private checkpoints or credentials in Git.

## CPU development pilot

Independent unit: independently initialized/trained synthetic checkpoint (12 seeds 1200-1211), with its own generator stream. Three endpoints correspond to one, two and three hops on six-node random successor graphs. Model: 2,454 parameters, one attention/MLP block shared across three loops; 64 AdamW warmup steps on batches of 32, then one edited 16x16 attention-output matrix. Gradients on a fresh 128-example batch; evaluation on a separately generated 256-example batch per root (3,072 scored graph examples, with possible repeated finite graph instances; depths and arms within a root are correlated). No sealed holdout. All ten arms use the same initial weights and batch per root. Dose eta = 0.01. Spectral arms use unit spectral cap; Frobenius and latent arms use unit Frobenius cap. These two families have different physical geometry and should not be directly compared as equal-dose. No optimizer momentum or production Muon scaling; raw_mean_ns uses five FP64 Newton-Schulz iterations and explicit spectral rescaling. Per-depth normalization s_l = max(||G_l||_*,1e-14); report mean over roots of min over three normalized gains. The denominator is estimated on the update batch. Scores are dimensionless normalized loss gains, not accuracy or percentage points. History16 is top 16 right singular vectors of 64 prior normalized warmup gradients (16/256 directions); random16 is matched dimension QR basis. Neither is Theta. All arms retained.

| Arm | Linear | Actual update batch | Separate eval batch | All eval depths improve (roots/12) |
| --- | ---: | ---: | ---: | ---: |
| mean_polar | .629616 | .617524 | .300539 | 12 |
| raw_mean_polar | .449718 | .442417 | .248840 | 12 |
| raw_mean_ns | .342690 | .337762 | .189061 | 11 |
| spectral_robust | .706108 | .691721 | .304610 | 12 |
| fro_mean | .305426 | .300547 | .165496 | 11 |
| fro_robust | .352402 | .347345 | .166391 | 11 |
| history16_mean | .232243 | .226260 | .146326 | 11 |
| history16_robust | .287945 | .282377 | .149534 | 11 |
| random16_mean | .056769 | .056188 | .033348 | 9 |
| random16_robust | .081770 | .081246 | .033810 | 9 |

Spectral maximin mean linear lower/upper = .706108/.711309, maximum root bracket width .008683. Against normalized mean polar, the mean in-batch linear increase is .076492; separate-batch gain .004071, SD .031679, positive in 7/12 roots. Against raw mean polar the separate-batch gain is .055770, but this comparison conflates normalization and robust mixing. The Frobenius robust increment is .000896 over Frobenius mean. History16 robust exceeds random16 robust by .115723 (11/12 roots), but trails full Frobenius robust by .016858 and exceeds history16 mean by only .003207. The aligned linear tangent captures about 90% of full Frobenius robust's mean eval score with 6.25% of coordinates; this is a surrogate development observation, not a native Theta result. The largest empirical lead is explained by the choice of subspace, while incremental robust mixing fails to produce a substantial separate-batch gain in this pilot.

The primary follow-on contrast is spectral_robust versus mean_polar with matched normalization and spectral cap. This study is retrospective development, all ten arms and endpoints exposed; no registered scientific effect floor or matched-sham confidence bound, no valid prospective power estimate or population claim. A proposed next meaningful difference is .05 in the normalized worst-depth loss gain, to be checked with fresh independent calibration roots and physically matched shams under the EvalMath skill before allocating a confirmation campaign. The observed .004071 is below that proposed floor. Verdict: development diagnostic, redesign/calibrate before scaling. Exact witness and oracle checks are separate evidence classes. See EvalMath skills/evalmath-mechinterp-power/SKILL.md and paper/finite_sample_inference.md.

## Reproduce

From this directory, with Python 3.13.5, PyTorch 2.10.0+cpu, Linux x86_64, one CPU thread for pilot:

    python pilot.py --test-only
    python pilot.py > pilot_v1.json
    python tangent.py
    python tangent_cached.py

All three scripts passed their embedded assertions locally. Full pilot rerun matched the original JSON byte-for-byte on this environment. The JSON holds every root/arm/endpoint linear, actual update and separate eval score, all norms, scales and bounds. receipt_eval_v1.csv is the rounded 6-decimal separate-eval review receipt, all ten arms, all 12 roots, all three depths. Exact full JSON SHA-256 (same-environment replay): 83e8e064c84ad3cd7a4e8a89f85c5283f0deffe641f3fef3d94993e734585695. Python source hashes (Git blob): pilot.py 49012fc7003a17a230cd8c3300ff006c853298aa; tangent.py a31e6ef5375b519da9a228ccd01efa4fa89f97e8; tangent_cached.py 5f6c5ac3426b70881178e4983976f82fe2c9fc6d; CSV a1bf39e4b315eaa7edad513e3506bfc747e9712a. Cross-host floating-point equality is not guaranteed. Source-level full repository suite was unavailable because DNS for github.com fails in the execution container; connector used for publication. Native Theta execution not attempted and no external checkpoints downloaded. The uncached nonlinear test's exact two-depth value .793048851 lies in [.788867574,.793048851]; cached [.790092423,.793048851] using eight metric products, and truncated one-CG cached [.788423545,1.382461328] using four. Bounds are numerical, checked against an explicit Jacobian. The cached test also checks a zero-Jacobian case.

## LMT-02 proposed worker

Start from this study as a read-only baseline. Pre-register the next development contrasts, use disjoint roots, and leave all current protected data untouched. First assess whether larger gradient batches, EMA depth gradients and matched noise controls close the linear/separate-batch gap. Compare normalized aggregate polar, raw production Muon, robust polar, and equal-compute approximate NS; log actual optimizer time, JVP/VJP costs, singular values, per-depth outcomes and wall-clock/token budgets. On DataGoblin, read the GDK hillclimb skill and use existing lane/recipe/ledger interfaces, not a standalone live driver. Reuse the proven Muon implementation and keep nonmatrix AdamW groups unchanged. Do not mix spectral/Frobenius cap comparisons. For real Theta use the smallest explicitly authorized SHA-verified local checkpoint (200M first), test deterministic decoding, native differentiation, tied-key aliasing and anchored finite differences on a tiny target before considering a larger model. Compare aligned history, random subspaces, latent Euclidean, pullback-regularized mean and cached maximin; compare reconstruction versus zero-anchored baseline separately. Test recurrent transfer on an unseen task family only after EvalMath preflight and frozen candidate selection. Do not claim a mechanistic effect from local optimization. Beyond Bayes BB-CQ-08 already has a separate native Theta/Qwen gym; any continuation must preserve its protected roots and information contract. No GPU job is authorized by this note.
