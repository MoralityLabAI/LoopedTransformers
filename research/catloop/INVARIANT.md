# CATLOOP-12: all-depth transition invariants and synthetic observable quotients

This public synthetic study uses the restricted five-operator normalization grammar from CATLOOP-11. The exact oracle bit tracks whether the outermost normalized operator is transpose. Each paired seed uses 1,536 training observations of local (previous oracle bit, operator, next oracle bit) from generated train prefixes. This is stronger supervision than CATLOOP-11 terminal labels. The ten-cell transition table is inferred by majority from these observations; missing/tied cells fail closed. Its correctness is subsequently checked against the independent symbolic oracle. No language model or native BPD checkpoint is used.

Three arms use the same local endpoint cross-entropy updates (96 SGD updates, 16 examples per update). The unconstrained arm learns sigmoid endpoint probabilities. The sign-constrained arm projects each transition onto the inferred sign-preserving form: keep/flip endpoints symmetric around 1/2, nonzero slope with inferred orientation, and reset endpoints strictly on the indicated side. The restored arm additionally imposes keep/flip slope magnitude at least 3/4 and reset endpoints within the appropriate outer quarter, then deploys the cubic R(p)=3p^2-2p^3 after each affine step. Projection already supplies the invariant before SGD once the table is inferred; this experiment separates structural certification from gradient learning, and does not claim that SGD discovered the representation. The local training loss is evaluated on affine endpoints, without the restoration operator.

## Exact all-depth proof

For exact rational affine dynamics, a symmetric keep or flip map has p' - 1/2 = k(p - 1/2) with nonzero k of the prescribed sign. Reset maps strictly enter their destination half. Starting at p=0, induction preserves the strict sign for every finite word. Repeated neutral maps can nevertheless contract toward the threshold; exact sign correctness alone gives no uniform numerical margin.

For the restored deployment, use integer fixed-point states 0..M with M=1,000,000. Round each affine update and cubic restoration to nearest integer, ties upward. Define I0=[0,M/4], I1=[3M/4,M]. Affine maps followed by monotone rounding are monotone or antitone; cubic smoothstep is nondecreasing on [0,M], followed by monotone rounding. The implementation additionally checks its monotonicity on all M+1 input grid points. Thus the image of any source interval is bounded by its two endpoint images. For each operator and each source bit, check that both mapped endpoints lie in the oracle destination interval. Starting at zero, induction yields exact classification for all finite words over the five operators with no depth cap, under the specified integer arithmetic. This is a mathematical induction plus exact executable finite premise checks, not a Lean theorem or a floating-point implementation certificate.

## Executed development result

| Arm | Exact sign certificates (of 8) | All-depth integer margin certificates (of 8) | Random length-512 accuracy | Adversarial neutral-repeat accuracy | Endpoint CE |
|---|---:|---:|---:|---:|---:|
| unconstrained | 0 | 0 | 95.90% | 33.33% | 0.12908 |
| sign_projected | 8 | 0 | 100.00% | 100.00% | 0.13251 |
| restored | 8 | 8 | 100.00% | 100.00% | 0.07795 |

The sign certificate is for exact rational affine arithmetic. The margin certificate is for the actual rounded fixed-point deployment, with or without restoration as specified by the arm. The stress panel includes runs of 16, 64, 256, 1024 and 4096 neutral operations and two transpose contexts. It is a deterministic diagnostic, not independent population inference. Missing cell and corrupted-table controls fail closed. No compute parity across deployment variants is claimed.

## Observable quotient extraction: exact constructed BPD analogue

Sixteen independent deterministic integer fixtures mix a signed behavioral coordinate with two nuisance coordinates by an integer unimodular transformation P. Operator dynamics are affine with a known reset operation of behavioral rank zero and invertible nuisance block. A primitive integer left null vector of the reset matrix extracts the behavioral readout q up to scale, calibrated by one labelled positive representative. For every operator, verify q A_o = k_o q and q b_o = c_o exactly. These equalities imply q(A_o x+b_o)=k_o q(x)+c_o on the entire hidden space, yielding an exact commuting quotient for the constructed affine fixture. A hidden-to-readout leakage perturbation must fail the verifier. All 16 fixtures passed; all leakage controls were rejected. This is exact linear algebra in a constructed setting where the reset rank and affine operator access are available, not native BPD extraction or evidence of a discovered transformer mechanism.

Run `node research/catloop/invariant.mjs > invariant.json`. See the checked-in receipt for inferred tables, transition coverage, endpoint certificates, readout bits and quotient operators. All work CPU-only, no model APIs. Native transfer requires a separately registered BPD development experiment and matched intervention controls.
