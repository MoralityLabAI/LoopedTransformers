# CATLOOP-18–20: finite goal relevance and the end of the development tail

[Frozen protocol](TAIL_PROTOCOL.md), 8a6278998b066d3c5dbe8f3e9fdfdc58cdd9ccef. Eight independent corpus/initialization pairs, 64 matched CPU fits, 684 parameters. Prefix dynamics learn from final goal and optional oracle bit targets. No latent-state representation imposed. Independent state-machine oracles agree on 7381 words. Exact state/goal balancing and full-word exclusion across train/cal/test checked.

## 18: finite information contract

| Channel | Total hidden MI (bits) | B goal MI | C goal MI | XOR goal MI |
|---|---:|---:|---:|---:|
| B | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| C | 1.000000 | 0.000000 | 1.000000 | 0.000000 |
| XOR | 1.000000 | 0.000000 | 0.000000 | 1.000000 |
| D | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| A | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| invB | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| noisyB | 0.188722 | 0.188722 | 0.000000 | 0.000000 |

## 19: neural supervision results

| Arm | B accuracy at 96 | C accuracy at 96 | XOR accuracy at 96 |
|---|---:|---:|---:|
| terminal | 86.91% | 78.71% | 63.67% |
| B | 99.80% | 68.55% | 67.19% |
| C | 66.80% | 100.00% | 64.84% |
| XOR | 82.42% | 87.30% | 69.14% |
| D | 75.98% | 69.34% | 52.93% |
| A | 77.15% | 65.63% | 52.34% |
| invB | 99.80% | 68.95% | 64.84% |
| noisyB | 99.41% | 67.58% | 64.84% |

## 20: selection and shifted goal mixtures

| Goal profile | Updates | Relevance | Full-MI tie average | H4 | Terminal | Nuisance |
|---|---:|---:|---:|---:|---:|---:|
| B | 48 | 89.36% | 73.57% | 74.22% | 77.01% | 59.77% |
| B | 96 | 93.42% | 82.23% | 80.39% | 83.77% | 73.01% |
| C | 48 | 86.00% | 70.76% | 69.12% | 69.49% | 64.69% |
| C | 96 | 93.16% | 77.94% | 73.40% | 78.03% | 68.36% |
| XOR | 48 | 59.79% | 58.48% | 58.79% | 60.33% | 53.48% |
| XOR | 96 | 72.29% | 67.41% | 67.64% | 67.50% | 56.88% |

Primary mean relevance minus uniform full-MI tie accuracy: 10.430 pp; paired effects: 11.615, 14.115, 13.698, 8.854, 9.010, 10.417, 4.062, 11.667. Descriptive floor +5pp. The goal mixture is reweighting of independently scored cells, not online adaptation. H4 selects by calibration CE, not readout accuracy.

Cost per decision: `{"relevance":{"updates":96,"forward":10431.625,"reverse":10431.625,"calForward":0},"h4":{"updates":124,"forward":13464.375,"reverse":13464.375,"calForward":15327}}`. Historical matched fit work: `{"trainUpdates":6144,"trainForward":667624,"trainReverse":667624,"calForward":122616,"testForward":493168}`. Finite relevance assumes the correct oracle transition and goal profile are already available; their discovery cost is not measured. All labels come from a synthetic oracle, not a native BPD teacher. No sealed confirmation, no runtime advantage established.

Run `node research/catloop/tail.mjs > tail.json`. The retained receipt preserves every arm, calibration and test outcome, gradient checks, and integer information tables. Close the exploratory sequence here. See the subsequent tail gym for exact verified exercises.
