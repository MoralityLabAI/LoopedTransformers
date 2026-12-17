# LRES-01/02/03: exploratory CPU pilot, 2026-11-30

Status: competence gate failed; no native Inkling or transformer result. Motivation: LoopRes (arXiv:2611.31094). This is a one-block recurrent MLP proxy with a known graph-transition proposal available to all arms. It is not the paper architecture.

## Reproduce
From the repository root with torch installed:
```sh
python experiments/lres_cpu_pilot/pilot.py --seeds 8 --steps 200 --out lres_receipts.json
python experiments/lres_cpu_pilot/pilot.py --seeds 4 --steps 250 --deep --out lres_deep_receipts.json
```
CPU, PyTorch 2.10.0+cpu, width 32, four training passes, batch 64, paired initialization and sample indices. Per seed: train 8192, calibration 1024, test 2048, longer-hop test 2048. Groups are disjoint whole transition maps, including affine maps removed from the permutation family. Within-partition repeated examples are possible; the root/seed is the statistical unit. Eight-seed disjoint-map assertions passed locally. Train hops 1–4; long-hop evaluation 5–8 on held-out maps. Last trained structural phase reused for later passes. Equal optimizer steps and core sizes, not matched CPU time; routing parameters allocated in all arms but active only where applicable. Content arm includes fixed positional bias. No frozen-key, shuffled-key or compute-reinvestment control yet.

## Final-only supervision, eight seeds

Mean accuracy (%), held-out maps, hops 1–4:

| Arm | 4 | 8 | 16 |
|---|---:|---:|---:|
| plain | 28.08 | 25.78 | 20.92 |
| structural | 28.03 | 25.94 | 21.57 |
| content | 28.09 | 25.91 | 21.47 |
| full | 28.08 | 25.99 | 22.31 |

Full minus plain at 16: +1.39 pp, 7/8 roots; longer-hop +2.94 pp, 8/8. Longer-hop accuracy at 16: plain 23.71, structural 25.22, content 25.13, full 26.65. Plain norm 12.53 vs full 9.31 at 16 (ordinary tasks). One-step heuristic 41.97%, return-start 29.72%; neural arms below gate. On longer hops, return-start is 40.05%, due in part to permutation cycles. Total measured training CPU time 11.41s; excludes evaluation.

## Intermediate-state supervision, four seeds, 250 steps (post-hoc)

| Arm | 4 | 8 | 16 | Longer-hop at 16 |
|---|---:|---:|---:|---:|
| plain | 42.94 | 38.90 | 35.13 | 32.09 |
| structural | 42.49 | 38.66 | 34.86 | 33.17 |
| content | 43.09 | 38.79 | 34.48 | 32.19 |
| full | 42.94 | 38.71 | 36.02 | 34.79 |

One-step heuristic on these four seeds is 43.59%; return-start on longer hops 42.19%. The competence gate remains unmet. The originally attempted eight-seed 500-step run timed out before writing receipts and is excluded. Total training CPU time for the completed four-seed run 8.50s. The consolidated runner was smoke-tested in both modes; receipt-generating runs used separate versions with equivalent loss branches.

## LRES-03 closed-form repair

Calibration-only teacher-logit ridge fits alpha in [0,1] on ordinary-core transitions at passes 5–8. Objective is the squared discrepancy to the four-pass logit plus a small ridge prior toward 0.5. All eight final-only and all four intermediate-supervision seeds choose alpha=0; this is the stop-at-four control. Final-only ordinary depth16: plain 20.92, fixed damping 0.5 24.73, 0.25 26.24, ridge/stop4 28.08. Deep-supervised longer-hop depth16: plain 32.09, damping 0.5 35.17, 0.25 35.35, ridge/stop4 33.36. No evidence of productive additional reasoning.

## Next gate: LRES-03B
Train a competent shared core first, with random map holdouts and intermediate supervision; use non-permutation pointer chains with distinct traversed states as a separately registered task family, preventing return-start shortcuts. Require at least 90% exact held-out task accuracy at trained depth and superiority to one-step and return-start heuristics. Compare frozen fixed near-identity mixer, learned phase-only and content routing at matched CPU budget. Fit calibration on *progressing* exact intermediate state labels or a phase-matched teacher at depth 5–8, with a stop control and shuffled targets; compare against oracle and actual held-out unseen-depth accuracy. Require positive paired gain over the strongest fixed damping/stop comparator, report root-level confidence intervals, per-family results and norm/Jacobian estimates. Only proceed to Inkling FP-Solve integration after passing. No GPU access required for this gate.
