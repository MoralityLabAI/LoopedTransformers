# PLATO-DYN-05D–G: topology holdout, sparse reconstruction and policy expansion

Executed exploratory CPU screen, PyTorch 2.10.0+cpu. Eight new models across four two-seed regimes, plus the frozen eight-model DYN-04G cohort for neural composition. See summary.json for all counts and source/receipt hashes. Source blob hashes match the executed local source.

## Reproduce

From the repository root:

    for kind in six strict final attention; do
      for seed in 510 511; do
        python experiments/plato_dyn_05_next/scale.py "$kind" --seed "$seed" --out ./plato05-next/output
      done
      python experiments/plato_dyn_05_next/scale.py "$kind" --out ./plato05-next/output
    done
    python experiments/plato_dyn_05_next/gate.py --quotient experiments/plato_dyn_05 --out ./plato05-next/gate.json

For compose.py, --base is a staging directory containing plato-dyn-04g/run.py, plato-dyn-04g/output/model-{340..347}.pt, and plato-dyn-05/quotient.py. --out is the directory containing the newly generated output/ subdirectory. The downloadable bundle uses this layout directly. The old checkpoints can also be regenerated from the DYN-04G instructions.

## Design

Six-node dense GRU width 64, 600 updates; four-node dense and final-pointer-only GRUs width 64, 600 updates; four-node attention width 48, 250 updates. Each arm uses seeds 510,511, 64 examples per batch, AdamW, one CPU thread per process, and no test-based selection. One dyad per training regime, so no population-level significance claim.

Strict training rejects entry into topologies with successor sum congruent to 1 modulo 4, including every intermediate graph after any operation. Initial all-zero graph is permitted. The training check covered 844800 states in each four-node GRU regime and 352000 in the attention regime. All observed training residues were 0,2,3. The six-node model had unrestricted base training; its test residue class is excluded from map fitting only. Calibration samples 512 distinct states; test uses 512 six-node states or all 256 four-node held-out graph-pointer states. Fixed seeded initialization order and oracle-generated labels. Independent reference checks passed all 21504 four-node transitions and 30000 sampled six-node transitions. Both map directions reuse the same cases.

Evaluation patches a target model with a source donor activation and scores exact eight-FOLLOW trace recovery, with or without a prior rewrite at the initial pointer. There is no distinct factual-recipient contrast in this screen; native target continuation, shuffled maps, semantic encoders, and oracle orbit replay are controls. The competent subset requires correct native source and target donor traces. Privileged oracle reconstruction uses true state labels. All other reconstruction methods decode labels from calibration-fitted probes; in particular final-only supervision during base training does not imply label-free posthoc alignment. Graph-state information alone does not guarantee correct continuation.

## Selected results

| Regime | n | Native | Ridge | Full replay | Orbit replay | Sparse orbit replay |
|---|---:|---:|---:|---:|---:|---:|
| Six-node | 1024 | 271 | 260 | 284 | 77 | 352 |
| Strict four-node | 512 | 417 | 405 | 422 | 407 | 482 |
| Final-only | 512 | 287 | 278 | 295 | 312 | not run |
| Attention | 512 | 254 | 242 | 244 | 213 | not run |

Read-only exact trace counts. All mutation counts and competent subsets in summary.json. The native six-node network is undertrained; its decoded orbit is exact on all 1024 cases, while oracle and decoded full canonical orbit replay recover only 77 traces. Sparse replay writes only reachable edges, grouping by orbit length, then resets the pointer. Mean 3.8164 versus 7 recurrent initialization operations in the six-node test, and 3.21875 versus 5 for the strict four-node test. This is an exploratory posthoc reconstruction intervention, to be confirmed with independent seeds and predeclared controls. No wall-time advantage claimed. Attention budget and width differ from GRU, so the attention screen is not a fair architecture comparison.

## Gate and composition

Enumerate all 1024 four-node states and the six existing action languages. For each nested pair, project the fine partition onto the coarse partition. Expansion with only a coarse ID is allowed exactly for a singleton fiber; otherwise return None. A trusted fine-class ID can complete expansion if consistent with the coarse class. Membership is not authentication and does not certify an untrusted model's semantic prediction. The implementation assumes dense class IDs and a valid projection from the exact partition solver. Every compatible fine ID was checked (14420), plus an incompatible example per coarse class where one exists. Every ambiguous fiber has a distinguishing word. All 36 nested chains passed composition on all 1024 full states (36864 state-chain combinations). FOLLOW to full permits expansion without additional evidence on 96 full states, and requires evidence on 928.

The orbit catalog exhaustively enumerates all full states at n=4 and n=6, checks representative IDs and exact class sizes. Uniform-state fixed-length orbit IDs require 8 and 14 bits. The proposed variable-length prefix code lengths average 7.125 and 10.5895 bits; these are calculated code lengths, not a serialized network protocol or achieved throughput.

Three-model chain: source graph decoded, contracted to RESET0 quotient, reconstructed in intermediate model by canonical history, decoded again, contracted to FOLLOW quotient, reconstructed in final model, then followed for eight steps. Frozen DYN-04G seeds 340–347; intermediary (i+2)%8 and recipient i^1. Direct and composed both recover 12288/12288 traces; all final class IDs agree. Same cohort and same topology test partition, not independent replication.

## Formalization

Draft: https://github.com/patrickdugan/MathCan/pull/311. Lean compiler unavailable locally, so no kernel acceptance or axiom audit claimed. Source states observational equivalence, transition compatibility, surjective projection, nested composition and obstruction to global inversion through an ambiguous fiber.

## Confirmation gates

Repeat six-node training to a predeclared native competence threshold, with eight fresh seeds per regime, matched budgets and independent topology partitions. Freeze sparse reconstruction as a predeclared arm; compare sparse full-state writes, matched-length histories, alternative orbit representatives and a graph-code encoder. Add explicit contrastive factual recipients, arbitrary multi-rewrite tests and policy expansion with calibrated abstention or independently verified source evidence. Test actual packed wire formats and wall-clock/CPU costs, including decode and reconstruction. Confirm neural composition on fresh independently trained cohorts. Compile and audit the Lean draft; formalize finite partition-refinement minimality and the orbit-counting theorem. Repository CI and native Baby Goblin integration remain outstanding.
