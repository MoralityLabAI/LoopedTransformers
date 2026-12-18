# RFW-01: Recurrent fast-weight looped transformer

Status: **CPU development complete; REDESIGN_INTERVENTION / confirmation blocked.**
This folder is a self-contained reproduction of an isolated write-operator experiment
and a tiny learned-writer feasibility test. It does not establish a trained-model
advantage for either Muon or recurrence.

Sources: Irie et al., [Going Beyond Linear Transformers with Recurrent Fast Weight
Programmers](https://arxiv.org/abs/2106.06295), NeurIPS 2021; Schlag et al.,
[Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html),
ICML 2021. Also see Irie et al., [A Modern Self-Referential Weight Matrix](https://arxiv.org/abs/2202.05780).
The following tests are new, source-inspired constructions, not replications of
those papers' models.

## A. Isolated write geometry

Let K be the matrix of active key columns, P the protected key columns, and
E = V - WK the desired residual. The objective is to minimize ||DK-E||_F^2
over ||D||_F <= B, with B=||EK^T||_F. In the protected problem impose DP=0.
All nine operators share the residual and budget cap. Only raw and equal-norm
polar necessarily spend the same norm. Line searches and oracle solves may
spend less; the oracle sees K, E and (when protected) P.

**Exact statement.** For orthonormal K and nonzero E of rank r with singular
values s_i, the raw update EK^T writes E exactly. The ideal partial polar of EK^T
scaled to the same Frobenius norm has squared relative residual
2 - 2 sum(s_i)/(sqrt(r) sqrt(sum(s_i^2))). This follows by writing the compact
SVD E=U S V^T; then the prediction of the polar update is
||E||_F/sqrt(r) U V^T. Equality to the raw write requires equal positive
singular values (including rank one). Exact Frobenius-matched rank-one
polarization leaves the update unchanged. These are analytical claims for ideal
polar; the numerical experiment uses twelve classical Newton-Schulz iterations,
which approximate it and are distinct from a production Muon optimizer.

**Protected trust region.** Let Q=I-PP^+ and A=QK. Every feasible D satisfies
D=DQ. The constrained least-squares solution has the form
D_lambda = E A^T (A A^T + lambda I)^(-1) on the range of A, with lambda=0
interpreted using a pseudoinverse. Equivalently, for lambda>0,
D_lambda = E (A^T A + lambda I)^(-1) A^T. The SVD makes the norm a continuous
nonincreasing function of lambda; choose zero when the minimum-norm
unconstrained solution is feasible, otherwise choose lambda by scalar bisection
to meet B. Since A^T P=0, DP=0. Convexity and the multiplier condition prove
optimality. The implemented oracle thresholds numerically tiny singular values.
The compact Gram solve motivates a differentiable, packet-size ridge writer
without matrix-wide polar operations.

### CPU development results

PyTorch 2.10.0+cpu, FP64, one thread, keys dimension 16, values dimension 8,
four active and four protected keys. Seeds 1000..1063 generate 64 paired
worlds per stratum; strata reuse seeds. 1,728 rows in total, nine arms, three
strata. Treat the 64 seed groups as the independent units if pooling.
Residual and collateral are squared norms divided by ||E||_F^2. Lower is better.

| arm | orthogonal residual | correlated residual | conflict residual | conflict collateral |
| --- | ---: | ---: | ---: | ---: |
| raw | 0 | 1.624042 | 1.885264 | 0.778290 |
| raw_line | 0 | 0.623136 | 0.661806 | 0.092559 |
| polar_equal | 0.451275 | 0.629814 | 0.672969 | 0.230382 |
| polar_line | 0.398613 | 0.531946 | 0.563169 | 0.102800 |
| dual_cap | 0 | 0.207969 | 0.252805 | 0.019284 |
| trust_region | 0 | 0.154540 | 0.206704 | 0.060232 |
| shield_line | 0 | 0.623136 | 0.317556 | <1e-28 |
| shield_dual_cap | 0 | 0.207969 | 0.317556 | <1e-28 |
| shield_trust_region | 0 | 0.154540 | 0.317556 | <1e-28 |

Polar line-search versus raw line-search: paired residual differences are
+0.398613 (SD 0.064953; polar worse 64/64), -0.091190 (SD 0.046336;
polar better 63/64), -0.098637 (SD 0.036648; polar better 64/64).
The trust-region oracle beats polar line-search in each of the 64 worlds of
each stratum. These are exposed development diagnostics, not prospective
confirmation; the operators are structurally specified and the oracle is a
ceiling at the stipulated norm cap, not a deployable learned controller.
Polar line-search mean dose fractions in the three strata are 0.774362,
0.692706 and 0.673456; raw line-search fractions are 1, 0.391130 and 0.351779.
The protection tradeoff in the conflict family is expected: the protected
oracle pays +0.110851 mean residual versus the unprotected optimum.

## B0. Learned packet writer

The small model has a shared TransformerEncoderLayer acting on a packet of two
distinct address/value writes. A mutable per-episode matrix W is zero-initialized.
Learned address keys are reused at final readout; each loop conditions the
controller on W times its current keys. Target vectors and write gates come
from the controller, then raw, normalized polar or ridge updates modify W.
Output logits depend on W. The optional trace contains W, delta, keys, packet and
loop. It is an interface for a future weight-space decoder; no Theta checkpoint
or Theta adapter is used.

Four arms, 10,777 parameters each, one fit seed (19), 128 AdamW steps, batch 32,
4,096 training episodes per arm, eight address symbols/eight value symbols,
four packets in training. Query labels are the last value assigned to an address.
Unwritten addresses are masked. Both development sets contain 256 episodes.
Training and development generator seeds are disjoint. The two-loop arms spend
twice the number of controller passes and write operations; no FLOP-matched claim.

| arm | loops | dev binding accuracy | eight-packet dev binding accuracy | dev CE | eight-packet dev CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| delta | 1 | 100% | 100% | 0.000379 | 0.000604 |
| delta | 2 | 100% | 100% | 0.000329 | 0.000537 |
| polar | 2 | 100% | 100% | 0.000704 | 0.000835 |
| ridge | 2 | 100% | 100% | 0.000354 | 0.000559 |

All arms saturate the task. Accuracy cannot resolve the architecture contrast;
loss ordering is descriptive for one fit seed. No outer Muon, full transformer
baseline, JEPA, pretrained Theta, causal transfer or GPU benchmark has run.
No checkpoints or per-binding B0 predictions were retained; the aggregate receipt
and deterministic recipe are retained. The stage-A full raw receipt is supplied
in the local handoff archive and can be regenerated from the committed script.

## Reproduce

From this folder, with Python and PyTorch:

    python preflight.py --test-only
    python preflight.py --out receipt.json
    python learned_writer.py --test-only
    python learned_writer.py --steps 128 --seed 19 --device cpu --out learned_receipt.json

Both test suites passed in the local CPU environment (algebraic invariants,
budgets, protection, rank-one and zero, gradients; overwrite oracle, reset,
trace reconstruction and all-arm gradient delivery). Remote CI and full
repository tests not run. The raw stage-A receipt SHA-256 is
266bc5cc6a1d09332d80e1f1f93d78dcdf2e47b7ba66f7d7fb23486943cc582e
and the learned aggregate receipt SHA-256 is
aabaecee724fb6b48d4d20d8fed6d032ea6d7ea2c2b5adcb10f0dfc927dac011.
These hashes describe the local bytes, not promised cross-platform parity.

## B1: next bounded gym

Start with 16--64 addresses, 8--32-dimensional keys, latent key aliases,
3--8 writes per packet, distractors, role/variable remapping and a hidden
reassignment rule. Sweep load, alias conditioning and packet length in
development only. Retain all arms, including standard causal transformer,
tied transformer with read-only memory, delta, polar-equal and polar-line,
ridge with fixed/learned lambda, and protected ridge with learned protection.
Keep a separate oracle row; no oracle protection in ordinary model arms.
Test all write operators with identical slow-weight optimizer and initialization;
compare AdamW versus a pinned Muon implementation in a separate factor with
identical data and separately matched FLOPs. Match the loop count first;
report 1/2/4 loops and compare wall time and forward/backward FLOPs.
Start CPU or a small RTX 3050 smoke with 10--100k parameters; expand toward
5--20M only after a non-saturated development contrast. Do not launch GPU
training or open the repository's sealed ARG data as part of this preparation.

For the Theta path, export detached W and delta with checkpoint hash, root ID,
packet, loop and operator, and exact symbolic binding labels as a separate
supervision stream. Freeze the writer; fit a linear decoder and a small
nonlinear decoder as baselines, then a Theta-compatible adapter once the
actual checkpoint interface is pinned. Split by source world and fit seed,
and audit coordinate changes W -> T W S^-1 with aligned key/read transforms.
Probes observe, they do not prove mediation. Causal test: transplant the
donor-specific rank-one write projected onto the complement of protected keys,
compare with matched random-direction, wrong-donor, identity and full-state
controls at the same Frobenius dose; report donor transfer plus unrelated-key
damage. Verify delivery and reject the claim if matched controls perform alike.

### Evidence and compute gate

Follow AGENTS.md, EvalMath mechanistic-power and FSI-01. A: 64 paired generated
seed groups; 1,728 scored rows, not independent. B0: one trained fit seed, 256
development episodes per length, 1,416/1,848 correlated binding outcomes.
Primary prospective B1 contrast: donor-targeted strict binding transfer gain
over the strongest equal-dose sham with proposed scientific floor +10 pp and
unrelated binding accuracy damage at most 2 pp. Physical dose: per-world fixed
Frobenius norm chosen in development, same layer and loop. The actual measured
sham floor, measurement resolution and power are absent; calibrate on at least
59 independent development worlds for a 95%-confidence nonparametric upper
sham-tail envelope, then run the EvalMath preflight. Proposed comparison family:
three pre-registered target-vs-sham contrasts with Bonferroni adjustment;
freeze exact family and sample size before generating sealed evaluation worlds.
Plan independent fit seeds and roots separately; evaluate with the existing
research_gym/scripts/evalmath_fsi_gate.py on paired correctness outcomes and
retain separate root-level collateral summaries. No sealed readout used here.
No significance claim, no formal Lean verification, no positive causal evidence.
The synthetic algebra is analytical, the A sweep is exposed numerical
development, and B0 is a feasibility smoke with a ceiling. Next action is a
harder gym, with confirmation still unauthorized.
