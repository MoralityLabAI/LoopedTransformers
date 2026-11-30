# CED-LOOP-04 / 04B: depth-width allocation and expert coverage

Reproduce from repo root with standard-library Python and assertions enabled:
```sh
python research_gym/ced_loop_01/joint.py --roots 32 --out joint_receipt.json
python research_gym/ced_loop_01/coverage.py --pilot joint_receipt.json --out coverage_receipt.json
```

## Design and scope

96 independent generated graph worlds (32 roots for each of cycle, shortcut, noisy), 32 binary variables with four true anchors and consistent signed edges. Eight disjoint four-node experts perform simultaneous relaxed Jacobi updates. Router sees state uncertainty and anchor locations, not hidden labels. Each intermediate assignment can be scored; labels are used only by the evaluator. Modelled budget is 2 per pass plus 1 per selected expert. This cost model is provisional; actual edge reads and CPU seconds are recorded, but CPU time is not matched and includes scoring overhead. Graph propagation has an exact specialized solver, so this is synthetic algorithm evidence, not a learned neural mechanism.

Primary contrast joint vs width3 at budget 80, provisional 5-point exact-accuracy floor. 2,016 arm-world-budget records; 29,039 integer feasibility checks passed; zero budget overruns. Width budgets 40/80/120, arms full width, fixed 6/3/2, adaptive, same-mask schedule replay with renormalization, same-count random sham. Replayed schedules are offline diagnostics. Native and renormalized states may diverge, hence their native scores may subsequently differ; clipping and relaxation also influence the treatment. No sealed readout, power or matched-sham floor; PILOT_ONLY.

| Arm | Exact/96 @40 | @80 | @120 |
|---|---:|---:|---:|
| Full width | 80 | 96 | 96 |
| Width 6 | 27 | 46 | 66 |
| Width 3 | 2 | 19 | 24 |
| Width 2 | 1 | 12 | 14 |
| Adaptive | 27 | 46 | 63 |
| Renorm | 27 | 46 | 63 |
| Random | 56 | 92 | 95 |

## Post-hoc coverage intervention (04B)

Replay the adaptive width sequence on each of the same 96 roots, preserving expert counts and number of passes. Native uncertainty weights retained for selected experts. Five selection rules; 1,440 arm-world-budget records, exact rank replay verified, round-robin visit counts differ by at most one.

| Selector | Exact/96 @40 | @80 | @120 | Mean never-visited experts @80 |
|---|---:|---:|---:|---:|
| Rank | 27 | 46 | 63 | 1.094 |
| Random | 56 | 92 | 95 | 0.010 |
| Round robin | 65 | 96 | 96 | 0 |
| Oldest first | 66 | 96 | 96 | 0 |
| Age + uncertainty | 65 | 93 | 96 | 0 |

At budget 80 the original joint policy consumes 58.52 expert calls and 10.74 passes on average; coverage arms preserve those counts, whereas full width consumes 64 calls and eight passes. Full-width and round-robin exact accuracy both reach 96/96. Equal modeled cost, not equivalent latency. The coverage policy was conceived after inspecting these roots. Primary exploratory contrast age+uncertainty vs rank at budget 80, provisional floor .05, 12 arm comparisons across budgets, no calibrated sham threshold or power. Reused roots are not new independent units. POST_HOC_DEVELOPMENT_ONLY.

Next: causal online coverage-aware allocator on fresh generated development roots, varied topology/anchor count/noise, stronger residual-prioritized and fixed fair-width baselines, ablate starvation age and selector jointly, separately match CPU time. Use independent development-only preflight and a frozen sealed readout before claiming confirmation. For frozen Inkling experts, group coverage is an analogy: their semantic relevance may differ across layers/tokens. Avoid forcing irrelevant expert execution without measured benefit.

## Source identities and receipts

- joint.py git blob f9afd835f75dd6e2a372d4e966665084329af62e, SHA256 f2da10afeae267a37b3acbcb9c7058654fb975488abca59ace72173b738c3d3c
- coverage.py git blob efcd22da04c95106378f40b33dfe1f10c315f92d, SHA256 94a6f517d49d31d9be397b974567d188638a70b4e2818f8832cb03c3e07d0385
- joint_receipt.json SHA256 79fa63cc548050d4471061ab2114ab75f51f0d214b61e83cb13adfe65688e7a2
- coverage_receipt.json SHA256 02a45c8ac4d75f7357dc4c90489790c1d6a767761d3c094d070df15567c79449

Receipt hashes identify the actual local runs; CPU timings change on reproduction. Raw receipts are distributed in session archive rather than committed. CI and live checkpoint qualification remain outstanding.
