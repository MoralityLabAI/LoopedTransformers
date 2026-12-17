# LT-ENGRAM-02 / 03

CPU development pilots. Three shared-weight attention/FFN recurrences and independent conditional memory gates. Three seeded fits, six arms each, 100 optimizer steps. Synthetic next-token classification, not a language-model benchmark.

```sh
python engram02.py --steps 100 --out engram02-replay.json
python engram03.py --steps 100 --out engram03-replay.json
```

| Arm | 02 recall | 02 composition | 03 recall | 03 composition |
|---|---:|---:|---:|---:|
| Small | 32.52% | 7.93% | 35.49% | 10.83% |
| Dense | 45.94% | 6.64% | 53.21% | 7.21% |
| Hash | 69.79% | 3.76% | 70.63% | 9.69% |
| Shared gate | 68.64% | 3.68% | 68.94% | 11.16% |
| Shuffled | 34.25% | 9.30% | 36.16% | 10.06% |
| Collision | 54.95% | 8.19% | 56.69% | 9.04% |

02 confounds compositional extrapolation with absent shift values in training. 03 separates shift symbols and holds out key-shift pairs while covering every shift globally; the correction was motivated by 02 and is not independent confirmation. Neither variant establishes compositional reasoning benefit. Near-parameter-matched dense comparison, not FLOP matched; wall timings recorded but not used to match training. No superiority of separate gates over shared gates established.

Full original and new raw receipts and reconstruction instructions: https://github.com/MoralityLabAI/BPD/tree/774715b0bedbaa87b7730655eef5149e064458ff/mechinterp/bpd/experiments/voltron_pto. Each archive segment verified against the local Git blob hash.

Next native gate: frozen baseline checkpoint, new key/operation splits, parameter- and wall/FLOP-matched arms, causal gate/lookup ablation and actual token NLL. The DataGoblin branch provides a separate causal prefix memory and bounded inverse-temperature module; native training and LT-THERMO-01/02 fits remain open.
