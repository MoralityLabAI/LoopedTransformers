# CATLOOP-09: goal-gradient acquisition on a recurrent student

The first pilot selected a family and delegated action construction to a fixed exact executor. This follow-up learns a restricted symbolic normalization decision directly with a shared-weight tanh recurrent network (no symbolic executor at inference). It is a synthetic diagnostic, not a transformer or Baby Goblin fit.

Each word represents unary operations on a square formal matrix: add zero, right multiply by identity, transpose, add a general formal matrix, right multiply by a general formal matrix. The target asks whether the outermost operator after removing neutral operations and cancelling adjacent transpose pairs is a transpose. Other operations are opaque barriers. This is a syntactic normal form for the restricted rules, not a claim of general matrix semantic equivalence. Two independent algorithms (stack reduction and reverse suffix parity) agree over all words of length at most six.

Four policies use identical candidate batches and development goal batches within a seed. They compute all four candidate gradients and hypothetical goal losses per step in every arm, even when the policy ignores them. Fixed cycles through families; max-loss uses development cross-entropy; alignment uses the dot product of the goal gradient and candidate training gradient; lookahead uses the measured one-step decrease in development goal loss. The goal distribution emphasizes long neutral/transpose suffixes. Final generated goal roots and a longer-word shift never guide the policies. The public generator and five seed/corpus pairs limit this result to exploratory evidence.

All arms take 48 updates with 12 selected roots per update. Candidate banks are independently generated from calibration banks. The manually implemented shared-weight BPTT gradient is checked against central finite differences. No model APIs or external dependencies. The standalone Node implementation is deliberately separate from the existing Python verifier: it does not silently alter the v1 trajectory schema or source-pinned DataGoblin intake.

Run `node research/catloop/alignment.mjs > alignment.json`. The checked-in summary records individual binary readouts and acquisition decisions; the command additionally emits all candidate loss, alignment, and lookahead traces. No sealed readout, sham envelope, or prospective power calculation exists for this diagnostic. No promotion or model transfer claim.

## Executed portable CPU result

| Policy | Mean exact accuracy | Longer-word accuracy | Mean goal cross-entropy |
|---|---:|---:|---:|
| fixed | 53.23% | 51.88% | 0.69091 |
| max_loss | 50.31% | 51.04% | 0.69321 |
| alignment | 53.33% | 56.56% | 0.69078 |
| lookahead | 52.92% | 56.46% | 0.69087 |

The finite oracle audit covered 19531 words; the maximum gradient finite-difference discrepancy was 7.1884e-12. There were 121 trainable parameters and five paired seed/corpus units. See alignment_summary.json for the individual paired outcomes. This is a new diagnostic generated independently of the first pilot; its public readout is not a confirmatory holdout.
