# LT-MECHSCALE-04: radical-panel enumeration, width 8–24

Development pilot; REDESIGN_OR_PILOT_ONLY. Frozen protocol: b6fe7efe50d7e1eadb82ae88118461db8d562d86. Source: 6a2e0345ebe75b2a76123f9d4693d109800be38f. Complete receipt commit: 8584e619d10de52c11aaf835c5cb796f758aa33e. Parent: LT-MECHSCALE-03, 1acce02fa8708b08a21cc89c762c46902969ee7e.

## Rank-test budget

12 fresh generated roots per width, 60 roots overall. All algorithms receive the same degree-two transcript within each root.

| Width | Queries | Full scan size | One-probe complete | Two-probe complete | Mean two-probe rank tests | Savings vs scan size | Max two-probe kernel dimension |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 37 | 255 | 12/12 | 12/12 | 56.67 | 77.7778% | 5 |
| 12 | 79 | 4095 | 12/12 | 12/12 | 213.75 | 94.7802% | 9 |
| 16 | 137 | 65535 | 11/12 | 12/12 | 734.33 | 98.8795% | 11 |
| 20 | 211 | 1048575 | 10/12 | 12/12 | 1388.58 | 99.8676% | 11 |
| 24 | 301 | 16777215 | 5/12 | 12/12 | 3393.92 | 99.9798% | 12 |

Both engineering gates pass: two-probe candidate sets agree with exhaustive scans on all 36 roots at widths 8,12,16; at width 24 every root saves more than 90% of rank tests, with complete panel enumeration. Width-24 min/max rank tests 320/14975, mean ratio full size / mean tests about 4943x. This is a rank-test count ratio, not a runtime speedup. Full scans at widths 20 and 24 were not executed. One-probe caps skip 1,2,9 panels at widths 16,20,24 respectively; completeness and planted recall are lost on those roots. All failed arms retained.

## Exact sparse-program recovery

| Width | Guided full constraints | Plane-only first solution | Rank-filtered random (256 attempts) | Guided planted row set | Mean guided DFS nodes |
|---:|---:|---:|---:|---:|---:|
| 8 | 12/12 | 4/12 | 0/12 | 12/12 | 21.92 |
| 12 | 12/12 | 5/12 | 0/12 | 12/12 | 7.75 |
| 16 | 12/12 | 4/12 | 0/12 | 11/12 | 9.83 |
| 20 | 12/12 | 2/12 | 0/12 | 12/12 | 13.25 |
| 24 | 12/12 | 7/12 | 0/12 | 12/12 | 14.00 |
| Total | 60/60 | 22/60 | 0/60 | 59/60 | |

No DFS caps hit. Every guided, dense and privileged model has exact transition function (same degree-two polynomial by unisolvent transcript); each scored 100% at both immediate intervention delta and four-step state. At widths 8 and 12 each of these three arms separately passed all 52224 full-domain evaluations. The 36 larger roots were certified by transcript equality in the degree-two class and sampled held-out rollouts, not full state enumeration. All valid plane-only models are likewise exact; invalid bases abstain. Plane-only intentionally stops at its first plane-consistent basis, so this is an ablation, not an exhaustive alternative solver. Random samples independent bases greedily from the same complete rank-two candidate set; all 256 attempts/root fail, but the distribution is not uniform over independent bases and remains a weak search baseline.

Primary development contrast: +1.0 exact sparse recovery, 60 wins, zero losses/ties, root SD zero, scientific floor 0.10. 60 wiring roots stratified across widths, 24 distinct one-bit edges/root, 1440 paired cases per arm; no confirmation roots. The privileged one-input mutation yields immediate delta fidelity means 55.21,47.57,59.03,45.83,51.04 percent and four-step fidelity 3.82,5.21,7.29,8.33,8.68 percent by width. This nondegenerate sensitivity control is not a valid calibrated matched sham for the discovery comparison. No population claim; prospective control calibration and power planning remain outstanding. One primary contrast and descriptive secondary endpoints.

## Why the panels cover rank two

For rank-two M on an n-dimensional binary space, rad(M) has dimension n-2. If U has dimension four, dim(U intersection rad(M)) >=2. Every two-plane in U has three nonzero elements; canonical ordered representatives (a,b), a<b<a+b in integer bit encoding, enumerate the 35 two-planes. At least one of these planes is contained in rad(M). For each plane, w -> (M_w a,M_w b) is linear, so its nullspace contains every contraction covector killing that plane. Exhaust each kernel, deduplicate nonzero w, test rank exactly. The union contains every rank-two covector; rank filtering removes all false positives. The one-probe analogue uses seven lines of a three-dimensional probe space. Any skipped panel makes the certificate incomplete unless another independent proof repairs coverage. This is a finite combinatorial argument, not a Lean proof.

The algorithm can still be exponential: each kernel of dimension d costs up to 2^d enumeration steps; both panel methods use an exponential-size deduplication bitmap (2^n bytes), and the full gate option stage can scale quadratically in candidate count. At width 24 mean two-probe enumeration steps including duplicates are 4444.75, mean rank tests 3393.92, mean rank-two candidates 179.33, mean full option scans 23074.08, mean guided DFS nodes 14. Full cost also includes nullspace construction, tensor assembly and rank tests. No polynomial time or memory claim, and no autonomous-research scaling exponent.

## Replay and provenance

Run with Node.js 18+ from repository root:

    node experiments/lt_mechscale_04/run.mjs > /tmp/lt-mechscale-04.json

Compare the summary and per-width records after parsing the combined JSON; each stored receipt is compact JSON plus one LF. The original V8 suite ran in 25766 ms; fetched remote source replay and receipt audit took 26325 ms. All six receipts (summary and five widths) reproduced byte for byte. Independent audit: 1440 edges, no queried endpoint overlaps, no malformed outcomes. Node wrapper and repository-wide tests pending. Full-suite times are environment-specific and do not isolate per-arm costs.

Blob IDs:
- run.mjs f4d308ef4629b685d43eb3d3ffcafb70b6fad440
- PROTOCOL.md e07c854cf62a300b68e3859d814c51816e1ced79
- summary.json c07a88728e41ac5e30cc5760455124e10810292c
- width8.json 37b41e52b4576a1a5e0f143ab70dbdc2786c484f
- width12.json 0d03628d6df338f7fd40bc3a8d8075651dcee0f5
- width16.json f84419e010bb3ba58d88cb7821bdccaec3e38a90
- width20.json 4be1cdf8dc4ac37d9816bbce4258e4e19c66e6a8
- width24.json 78ec0ad139deebd3d16a19fb0d1e74d31e952381

Teacher separately evaluates direct bit gates in planted coordinates. Learner uses finite differences and observed-coordinate contraction constraints. Both use shared parity and invertible-matrix utilities. Linear conjugation, exact quadratic sparse class, noiseless full state assignment, fixed probe coordinates and deterministic pseudorandom roots are idealizations. The dense transcript is quadratic in width; each response has n bits, so transcript bit size is cubic. No learned network results.

## LT-MECHSCALE-05: memory-safe, certified recursive panels

Replace dense dedup bitmaps with sparse sets or sorted runs, use BigInt/multiword covectors to support widths 32–64, and avoid enumerating a huge panel when its kernel is over cap. Given a panel P of dimension d killed by a rank-two form, adjoin a three-dimensional complement to P; its image under M has dimension at most two. At least one of the seven nonzero complement vectors lies in rad(M). Thus recursively replace each over-cap kernel by seven child panels imposing M_w u=0 in addition to prior constraints. Stop on complete enumeration, a certified rank impossibility, or an explicit budget/width cap. Record incomplete leaves; completeness requires none. Deduplicate subspaces, track nullspace dimensions, quotient by common contraction kernel where possible, preserve distinct lifted covectors and account for lift multiplicity. Compare against fixed panels, rank-filtered random, plane-only with bounded retries, and complete scan at small widths. Include high-duplicate-edge and deliberately degenerate workloads to expose worst cases. Track real peak storage and per-stage CPU time. After algebraic scaling, introduce measurement noise and model mismatch before transferring to learned recurrent models.
