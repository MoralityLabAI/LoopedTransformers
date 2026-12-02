# LRES-15: installed message-gate sensitivity

2026-11-30. **Installed-class synthetic contract passed; pretrained-model validation remains blocked.** Verified GitHub Actions run 46353608256, job 141632495453, head 036f59e032c8a3cdb5fe589f12323fbfefb09709. Full CPU qualification passed, including the previous 798 reader-fixture cells, 30 installed-reader cells, selection/journal/mock-resume checks, FP32 context boundary and the 192 new reader/gate/normalization cells. See installed_gate_ci_receipt.json for the original test-emitted measurements captured from the successful job log.

## Experiment

Transformers 5.24.0, width 2304, synthetic gate rank 16, eight seeds, four Q/K/V/MoE streams, FP32 or BF16 input banks, doses 0.1, 0.25 and 0.5. Random queries, random synthetic gate weights, synthetic hidden states; actual installed Inkling2LoopMessageAttentionResidual, Inkling2LoopMessageGate and Inkling2LoopRMSNorm. The delivered reader output is FP32 in both input-precision regimes. The post-gate RMSNorm output is FP32. The measured effect is mean relative L2 change of the normalized output, compared to the unmodified output. The two sites before reader normalization and after gate mixing but before normalization are negative controls. Disabled-gate control yields exact equality; direct expansion of the installed gate equation passes numerical comparison. These are not independent pretrained model samples or behavioral scores.

Mean of 32 cells for each precision and dose, in unitless relative L2:

| Bank dtype | Dose | Pre-reader bank scale | Post-reader message scale | Post-gate scale |
|---|---:|---:|---:|---:|
| FP32 | .10 | 1.22491e-7 | .02613796 | 1.20900e-7 |
| FP32 | .25 | 1.70074e-7 | .06601321 | 3.42233e-7 |
| FP32 | .50 | 4.02982e-7 | .13393223 | 1.22714e-6 |
| BF16 | .10 | .00107262 | .02613637 | 1.10745e-7 |
| BF16 | .25 | .00107486 | .06600866 | 3.33903e-7 |
| BF16 | .50 | .00002676 | .13392203 | 1.22374e-6 |

At dose .25, mean absolute forget/message coefficient changes are respectively 1.81764e-7 and 1.82527e-7 for FP32 banks, 3.24474e-5 and 3.24335e-5 for BF16 banks. Nearly fixed coefficients coexist with a measurable downstream change from scaling the delivered message. Finite epsilon and quantized projections prevent exact scale invariance.

## Analytical diagnostic for the native checkpoint

In the fixed-gate, zero-epsilon idealization, write a=(1-f)⊙h, b=g⊙m, y=a+b, y_beta=a+beta*b. The normalized directional displacement is

    ||N(y_beta)-N(y)|| / ||N(y)|| = sqrt(2 - 2 cos(y_beta,y)),

for unweighted RMS normalization and nonzero y and y_beta. Its infinitesimal gain at beta=1 is

    ||(I - y*y^T/||y||²)b|| / ||y||.

The component of the message branch orthogonal to the mixed state is the first-order control signal. If b is parallel to y, scaling can be locally cancelled by normalization; if b contributes an orthogonal component, it survives. A learned diagonal RMSNorm weight and nonzero epsilon alter the normalized metric; native gate coefficients can also change when the message is scaled. This identity therefore motivates a diagnostic, not a universal contraction or behavioral guarantee.

The highest-value next experiment is the existing cache-free native R3/R4 prefill qualification, followed by the registered R4 behavioral grid on locally available base and FP-Solve snapshots. Prefer recording per-stream actual gate/normalized-input displacement if instrumentation is available; do not infer it from this synthetic mean. Compare prebank scaling with post-reader scaling and norm-preserving directional/sham edits. Keep native weights immutable. No checkpoint, native gate coefficients, native reasoning, Jacobian or FP-Solve evidence was produced here. Additional synthetic fixtures alone cannot resolve the remaining behavioral gate.
