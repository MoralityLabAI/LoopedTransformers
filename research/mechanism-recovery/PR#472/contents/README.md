# LT-MECHSCALE-02: structural version spaces and hidden basis changes

Status: REDESIGN_OR_PILOT_ONLY. Protocol registered in 2f983075309f985d2b37f440a46efa9e7eca7e17; complete source and receipts at 00d62a2e1cd7776dfa9c366661316e223ce4ca35. Parent: LT-MECHSCALE-01, 03a68b67f71995babe68a0df6236f4187a29d62f.

## Result

Direct-coordinate exact causal delta fidelity (percent):
| Queries | Random sparse | Trajectory sparse | Adaptive sparse |
|---:|---:|---:|---:|
| 9 | 1.76 | 0.59 | 1.56 |
| 13 | 25.59 | 21.68 | 50.46 |
| 17 | 85.68 | 80.34 | 100 |
| 25 | 99.80 | 99.22 | 100 |

At 17, complete transition recovery is 23/64 random, 17/64 trajectory, 64/64 adaptive. Every adaptive output has exactly one surviving sparse hypothesis. Four-step fidelity is 47.85%, 37.83%, 100% respectively. At 25, random recovers 62/64 and trajectory 60/64, adaptive 64/64. All budgets including 5 and all shams retained in summary/receipts.

At 13, primary direct adaptive-minus-random effect is 0.2486979167, root SD 0.23346660, descriptive SE 0.02918333, 52 wins/8 losses/4 ties; 0.10 scientific floor. Unit: 64 new seeded wiring roots; two coordinate views of the same wiring, 24 paired intervention edges per root/view, 1536 edges per cell/view; 3072 edges overall. Single observed-coordinate bit flip. Different coordinate views need not represent identical latent interventions. One planned primary comparison, 76 retained cells across both views, development readout exposed; no sealed confirmation roots. Conditional label-shift controls at 13 have zero valid roots for all sparse direct arms; mean and max absolute sham contrast zero because of abstention. This degeneracy cannot establish a matched mechanistic null floor; prospective valid shams and power/resolution planning remain necessary. No population inference.

## Basis-change results

A random invertible GF(2) linear transformation hides the original coordinates. Random sparse has 0/64 valid hypotheses at 13 queries and all larger budgets. That is an explicit model-class rejection, not a claim that the underlying mechanism is dense or unrecoverable. Structured generic degree-two interpolation remains exact at 79 queries for both views.

| Query budget | Direct structured dense | Conjugated structured dense | Conjugated random dense |
|---:|---:|---:|---:|
| 13 | 35.16% | 3.45% | 0.26% |
| 60 | 76.76% | 43.23% | 0.07% |
| 79 | 100% | 100% | 69.60% |

Exact finite audit: 64 roots x 2 views x 4096 states = 524288/524288 passed at structured budget 79. The quadratic class is closed under invertible linear conjugation, so finite differences identify the complete transition in the observed basis. That is separate from recovering the hidden sparse coordinate system.

## Cost and reproducibility

At 13 queries random sparse averages 143162 candidate filter evaluations; adaptive averages 142613 filter + 2281816 selection evaluations (about 16.94x total). The adaptive 17-query result therefore demonstrates query efficiency and exact recovery, not an end-to-end compute advantage. Shared lazy prediction-row generation, candidate iteration overhead, state sampling and scoring are excluded from these counters. Dense GF(2) elimination/substitution counters have different units. The executed V8 pilot took 36959 ms and a replay 36073 ms in this runtime, including all arms and audits; these are environment-specific full-suite timings, not per-arm costs.

Run from repo root (Node 18+):
```sh
node experiments/lt_mechscale_02/run.mjs > /tmp/lt-mechscale-02.json
node --input-type=module -e 'import fs from "node:fs"; const r=JSON.parse(fs.readFileSync("/tmp/lt-mechscale-02.json","utf8")); for (const k of ["summary","direct","conjugated"]) { if(JSON.stringify(r[k])+"\n"!==fs.readFileSync("experiments/lt_mechscale_02/"+k+".json","utf8")) throw Error(k); } console.log("all three receipts match");'
```

Fetched remote blobs at the pinned receipt commit and re-executed the fetched core in an isolated V8 runtime: summary, direct and conjugated receipts each byte-identical. Separate remote audit: 3072 intervention edges, 4864 arm-root rows, zero acquisition overlaps or malformed outcomes, unique sparse recovery 64/64 at 17. Blob IDs: run.mjs 5575aeb40c6f9fa9ff2c0c3b43bd52b4b85b37c3; summary.json 460d45ee714061a017562cf4840aec5d309b7773; direct.json 1af163db21a01b3a64962ce4140ea373156a5eae; conjugated.json d5fd2fd4b16f89534a0d3df552d84399a0523362; PROTOCOL.md 3fb73ff891abaa52f63cd3e82e4cea32b51be6c2. Core replay passed; standalone Node wrapper and repository-wide tests not run.

Limitations: synthetic generator and sparse fitter share the candidate truth-row implementation; dense interpolation is a separate implementation, but an independent teacher audit would improve confidence. Seeded pseudorandom roots are not a certified iid sample. Full observable state assignment, known hypothesis class, noiseless outputs, fixed output coordinates in the direct view, and restart-on-conflict trajectory acquisition are idealizations. Shuffled sparse labels mainly demonstrate consistency rejection, not causal specificity. Counts exclude agent tokens, real-world FLOPs and hardware costs. No trained transformer, activation dictionary or autonomous research agent was evaluated; no scaling-law exponent.

## LT-MECHSCALE-03: discover the hidden basis

Work in observed coordinates. Construct B(u,v)=f(u+v)+f(u)+f(v)+f(0), the alternating bilinear polar map. For each nonzero output covector w, calculate the GF(2) rank of w B over 12 input dimensions (4095 covectors). The planted output covectors are rank two because each latent output has one quadratic interaction; extra rank-two combinations can occur. Enumerate and audit candidate rank-two covectors, recover candidate input interaction planes, and test whether an invertible simultaneous input/output basis yields the sparse transition. Gauge-equivalent executable mechanisms count as valid; report planted basis agreement separately. Compare exact dense interpolation, random conjugation search, rank-guided recovery, and a structural ceiling with the latent basis supplied. Track all oracle calls, candidate scans, explicit algebra operations, ambiguity and runtime. Make the teacher evaluator independent of the learner implementation; add nondegenerate matched controls that preserve the hypothesis class and prospective confirmation design. First test this on fresh synthetic roots before neural transfer. 
