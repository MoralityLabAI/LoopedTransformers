# LT-MECHSCALE-01: development results and handoff

Protocol frozen in 267067979747573d62a8761244c73665bc57173e before execution. Source and raw receipt pinned at 62c900df0193e399c8ac4cdacc0a5ffd3dc8c047. Verdict: REDESIGN_OR_PILOT_ONLY. This is a synthetic calibration, not a measured scaling law or a trained-transformer mechanism.

## Replay

From repository root with Node.js 18+:

```sh
node experiments/lt_mechscale_01/run.mjs > /tmp/lt-mechscale-01-replay.json
cmp experiments/lt_mechscale_01/receipt.json /tmp/lt-mechscale-01-replay.json
```

Executed the same JS function in an isolated V8 runtime; fetched both remote blobs at the pinned receipt commit and executed the fetched source core again. Receipt replay was byte-identical (250459 characters including LF). Independent receipt inspection found 1536 held-out paired cases, zero acquisition-state overlaps and zero malformed outcomes or full-active-arm checks failed. The in-run assertions checked interpolation, exact coefficients at active >=79 and all 262144 finite-domain comparisons. Git blob IDs: run.mjs ab2a2fe9c4b56a017b757ef4f4f9ea5c13f3ba; receipt.json 547844e527421d08f433732a9c32dd49c89296cc; PROTOCOL.md 21e6c9f76bfd0e28733971086bac84fff68495c8. Node wrapper and repository-wide tests have not been run.

## Result

Exact next-state intervention delta, percent:

| Query budget | Structured active | Random acquisition |
|---:|---:|---:|
| 13 | 38.09 | 0.72 |
| 25 | 47.92 | 1.63 |
| 40 | 60.42 | 3.58 |
| 60 | 78.84 | 14.84 |
| 79 | 100 | 91.41 |
| 96 | 100 | 100 |

Primary contrast at 60: +0.6399739583 root-macro, root SD 0.12341749, descriptive SE 0.01542719, 63 wins/0 losses/1 tie. Scientific floor 0.10. Unit: 64 seeded generated wiring roots; 24 paired cases/root; n_cases=1536 per arm/budget, repeated cases across arms. One-bit Hamming intervention. Planned primary comparisons 1; 12 acquisition cells and one sham cell retained. Readout exposed during pilot; no confirmation allocated. The active label-shift sham at budget 79 averaged 2.34% with maximum root rate 20.83%; this is an observed negative-control rate, not a calibrated matched-sham floor for the 60-query primary contrast. Prospective power/resolution and matched sham calibration remain required. No population inference from this pilot.

At 60 queries, 4-step full-state fidelity is 11.98% active vs 2.73% random; both recover only 1/64 complete coefficient matrices. At 79, active recovers 64/64 and random 52/64; active full-state rollout fidelity 100%. At 96 both recover 64/64. The matched sham recovers 0/64. At 79, active mean elimination row XOR count 210 and substitution RHS XOR count 0; random 1421.11 and 1440.09 respectively. These operation counts have different work units and exclude acquisition, feature generation, scanning, scoring, wall time and agent inference. Do not sum them into a FLOP or dollar measure.

## Exact explanation

If f is an output-vector polynomial over GF(2) of degree <=2, its constant coefficient is f(0), its singleton coefficient is f(e_i) XOR f(0), and its pair coefficient is f(e_i XOR e_j) XOR f(e_i) XOR f(e_j) XOR f(0). This gives a universal complete-state 79-query design for the declared class. All 64 generated roots were verified on all 4096 states at that budget; the source independently evaluates teacher gates. The algebra is a known finite-difference identity; no novelty claim or lower bound for sparse teachers.

## Limitations and next stage

The query oracle gives fully observable, freely assignable internal state and a public degree-two hypothesis class. Random acquisition also actively queries the oracle; it is not an observational trace baseline. Xorshift with modulo selection is deterministic pseudorandom sampling; statistical independence of the generated roots is an assumption, not established by these seeds. Free-variable-zero interpolation is a weak sparse-structure baseline; an exact sparse hypothesis-class solver can exploit the known two-linear/one-AND form. Full-state interventions may be unreachable in a learned recurrent network; rollout paths can revisit acquisition states. Coefficient recovery has a fixed coordinate basis, unlike neural mechanisms with basis symmetry. Query count is a proxy, not autonomous research compute. No neural weights, SAEs, or research agents were evaluated. Do not fit a power law from this saturating six-point curve.

LT-MECHSCALE-02: add a matched sparse solver (enumerate disjoint linear/interaction pairs and bias independently per output), random query and natural trajectory baselines, and active disagreement-based acquisition. Track wall time, candidate evaluations and oracle queries separately. Randomly conjugate teacher states with invertible GF(2) maps, then distinguish causal transition fidelity from coordinate-dependent recovery. Calibrate equal-dose shams at each budget on development roots, then freeze a fresh confirmation generator and use EvalMath preflight and FSI-01. After that, move to a small trained weight-tied TRM with native activation intervention hooks, comparing native, sparse-dictionary, dense and executable-program reconstructions under matched research compute. Keep all failures, receipts and exposed-root bookkeeping.
