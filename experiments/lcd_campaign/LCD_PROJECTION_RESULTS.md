# LCD-11 projection routing and completed LCD-08B kernel replay

## Formal evidence

Strict CI run 46352646482 succeeded on the original five and all seven vector theorems. The second vector run 46350480098 printed permitted axioms for all seven proofs but failed strict lint on three unnecessary sequence-focus combinators. Commit 9afa91f2c3865af65fe3cdbde28a7d0d3762f735 removed those combinators without changing statements. The successful replay printed 5/5 scalar and 7/7 vector axiom audits passed. All twelve depend only on propext, Classical.choice and Quot.sound; no sorryAx. Lean 4.34.1, pinned Mathlib d13f23b723b8a846827a245b89c10fc7d3f11612. Verified VectorResidual.lean SHA256 3b04189fdf4555a3e7919319b3d47d421f0060dff852d620374decbf14879f11.
https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/46352646482/artifacts/15347181833

## LCD-11
Run:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lcd_campaign/projection_gate.py --out /tmp/lcd_projection

Fit 152..159, calibration 160..167, test 168..187 (six families, 7680 cases). Shift 188..207 (four new families, 5120 cases). All use 64 cases per seed/family. Ridge predicts per-action exact-completion gain and norm harm from target-blind geometry, sign margin, dose and coefficient agreement features. Three interventions plus abstention; 35 threshold pairs considered on calibration, selecting best exact accuracy with observed harm <=.005. Selected predicted risk cap .1, predicted gain floor .025, observed calibration harm .004883. Model then frozen. These are conditional synthetic studies; not native causal evidence, no external preregistration.

| Arm | ID exact | ID harm | ID ratio | Shift exact | Shift harm |
|---|---:|---:|---:|---:|---:|
| Base | .325781 | 0 | 1 | .423047 | 0 |
| Terminal | .571094 | .007031 | .63608 | .425391 | .055273 |
| Augmented | .418099 | .004427 | .84923 | .425195 | .046680 |
| Half terminal | .471354 | .001693 | .79389 | .425195 | .035156 |
| Learned | .572917 | .004688 | .65328 | .425586 | .045508 |
| Oracle | .590365 | .000260 | .63251 | .428125 | .000195 |

Learned vs terminal exact: ID 29 wins /15 losses, +.001823, descriptive seed-block bootstrap [.000391,.003385]; shift 3 wins /2 losses, +.000195, interval [-.000781,.001367]. Near-neutral shifted harm .145313 learned. The oracle sees targets and is diagnostic only. No robust risk control established. The learned arm is not promoted. Note that an improvement in exact completion does not imply lower norm error.

## Observational identifiability limit

Exact scalar example (algebraic argument, not an additional Lean replay):
Observed exits (0,1,3/2) arise under stationary f(x)=1+x/2, whose fixed point is 2. They also arise under successive maps g(x)=1+x/3 and h(x)=3/2, sharing fixed point 3/2. All maps are Lipschitz with constants <=1/2. The same signed terminal coefficient gives omega=1 and candidate 2. This recovers the stationary target exactly but increases error from 0 to 1/2 on the phase-dependent system. Since the second system already reaches its fixed point, any nonzero edit worsens its error. Thus a universal no-harm guarantee based solely on these three observed values, even with a common contraction upper bound, requires abstention for that observation unless additional assumptions or information exclude the competing system.

## Receipts
Executed source git blob 97c18b52499ec1ad7ea4474e420c9f3e3e2c068b (verified identical to repo source). Python syntax checked. Unique case IDs verified in both test splits. Local raw receipt SHA256:
- ID gzip d1070fac0a522a460e1fc915a5e74c32db903d7bc95d69d6ca56f135c93f6b6c
- shifted gzip ae0b30c3fedd0ec6d2199d4affe4199561f8cb067aaa96f5e8687eb8656f000b
- summary c408cdf90197af6cd2874712b39b664f06d3a8f13e82b8981589510cfb048958
Reproduce using commands; gzip timestamps may vary. Native checkpoint execution, multi-token evaluation and FP-Solve remain blocked in this environment. Keep the simpler signed terminal arm as experimental baseline only; no deployment approval.
