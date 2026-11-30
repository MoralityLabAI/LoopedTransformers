# CED-LOOP-05 / 05B: marginal value, coverage, and actual CPU time

Development pilots on the anchored parity-graph simulator. Run from repo root:

```sh
python research_gym/ced_loop_01/value.py --roots 48 --out value_receipt.json
python research_gym/ced_loop_01/timed.py --roots 32 --repeats 3 --out timed_receipt.json
```

## 05: modeled budget

192 fresh graph roots, four families with 2/4/8 anchors, shortcuts, irregular degree or noisy initialization. 6,336 arm/world/budget records. Exact modeled budget = 2 per pass + 1 per evaluated expert, including discarded residual candidates. Fixed-width arms share the exact per-root width schedule. Lazy value estimates use previously observed mean absolute update magnitude divided by per-expert edge cost; age bonus 0.18 is a provisional choice. These are local change proxies, not learned or verified marginal solution values.

| Arm | Exact/192 @40 | @80 | @120 |
|---|---:|---:|---:|
| rank4 | 19 | 53 | 63 |
| random4 | 75 | 101 | 119 |
| round4 | 96 | 112 | 148 |
| age4 | 96 | 108 | 148 |
| lazy4 | 32 | 54 | 65 |
| lazy_age4 | 96 | 112 | 148 |
| full | 96 | 106 | 138 |
| fair_joint | 96 | 106 | 139 |
| lazy_joint | 34 | 55 | 62 |
| lazy_age_joint | 95 | 102 | 136 |
| charged_residual4 | 49 | 97 | 101 |

29,039 budget-feasibility checks. All actual modeled budgets exact. Primary contrast lazy_age4 vs age4 @80: 6 wins / 2 losses, +4/192 = +2.08 pp (below provisional 5 pp floor). At @120, round robin wins in aggregate by 10 roots over full width under the modeled cost, with no marginal-value advantage over round robin. Expensive all-candidate residual scanning is charged even when only some candidates are committed. No sealed readout; planned 30 comparisons, no calibrated sham floor or power. PILOT_ONLY.

## 05B: CPU deadline

128 separate graph roots, three randomized-order timing repeats, five arms and two deadlines, 3,840 records. Single-process Python process CPU time. Includes selection and updates, excludes common per-world setup and final score. Non-preemptive pass: last completed state within deadline is scored, next attempted pass discarded, overshoot and discarded work reported. Deadlines are provisional. Timing repeats are nested within roots, not independent roots.

| Arm | Exact fraction @400 us | @800 us | Mean completed calls @800 us |
|---|---:|---:|---:|
| full | .911458 | .971354 | 325.40 |
| rank4 | .416667 | .507812 | 229.97 |
| round4 | .872396 | .968750 | 257.49 |
| age4 | .872396 | .960938 | 231.27 |
| lazy_age4 | .835938 | .960938 | 224.57 |

Mean overshoot at 800 us is 14.3–20.3 us depending on arm. These are score-at-deadline comparisons, not a hard preemptive runtime guarantee. Full width has the best observed exact accuracy at both deadlines. Round robin spends fewer expert updates with very similar accuracy at the longer deadline; do not infer equivalence or significant differences. Machine-specific timings may vary. Primary contrast round4 vs full @800 us; provisional 5 pp floor; eight planned comparisons, no power analysis or calibrated sham floor, unsealed development readout.

## Interpretation and next gate

Coverage is a strong control. In this synthetic graph task a fair schedule prevents starving information-propagation paths. A local update-magnitude score does not reliably predict ultimate solution improvement. Equal modeled cost can reverse the ordering observed under actual CPU deadlines.

A frozen MoE does not have the same graph-expert semantics. Keep its native top-k support as a hard constraint, and test a coverage/staleness signal only where meaningful across repeated visits. Measure selection overhead, packed logical bytes, actual I/O, resident memory and task readout. Live checkpoint qualification remains outstanding; no claim about learned neural mechanisms or hardware speedup.

## Provenance

- value.py Git blob 352cced5e0d9fbe3d768124af6676d6f20277ced; SHA256 923bb0c2378db444e4e6a8212133cdaa0dc3882ceef59dc9a4d36a61a6b73fd0
- timed.py Git blob 5bdd799f9dc49b7cc28400eede78d1a493e9bb82; SHA256 a050c0a1eae16b0f2970c640c5c88628bf64354981a3418f03de1a0db6748e98
- value_receipt.json SHA256 e6e279daf3dce886d9df363a4cc2ec4ba4e4520e844fb4895fec75d365ef05d9
- timed_receipt.json SHA256 55324c695b52988ed2b389c0ec18b1c0f23d2d684fc90b64db7f1626532a2cea

Raw receipts in session archive. CI unverified.
