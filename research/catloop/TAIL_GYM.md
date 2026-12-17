# CATLOOP-TG-01: exact continuous-learning research gym

This closes the CATLOOP-01–20 exploratory program. The original five-family
`gym.py` and its verifier pin are unchanged. This additional gym turns the
results of the later studies into six bounded JSON-action families:

| Family | Goal | Exact verifier |
|---|---|---|
| goal_budget | Select complementary task-relevant signals with a cost budget | Enumerated state groups and Bayes majority, vs GF(2) span solver |
| alias_witness | Find a shortest future distinguishing sequence, or prove equivalence in the finite graph | All-pair distinguishability distances and witness replay |
| observable_quotient | Recover the coarsest observation-compatible closed partition | Independent pair-distinguishability partition |
| rounded_invariant | Certify all integer region images and locate first violation | Exhaustive source-interval replay, vs endpoint solver |
| depth_boundary | Find maximum contiguous universally correct depth and shortest failing word | Exact integer extrema recurrence and independent witness replay |
| horizon_budget | Choose a conservative feasible forecast or abstain | Enumerated integer feasibility and utility dominance |

The grammar is generated deterministically by split and index. Train/dev/test
use distinct structural widths 4/5/6; root IDs hash the family and problem
content (without split or index), and duplicate problems are removed. These
are public synthetic development partitions, not sealed confirmation.
Gold and near-miss proposals are separately verified; a fabricated pass flag
is a negative control. No candidate code is executed. Every record includes
the source SHA-256, task hash and replay result.

## CPU use

```bash
python -m research.catloop.tail_gym fixture --per-family 64 --out runs/catloop-tail
python -m research.catloop.tail_gym stage --split train --count 24 --out runs/catloop-stage
python -m research.catloop.tail_gym score --tasks runs/catloop-stage/tasks.jsonl \
  --responses replies.jsonl --out runs/catloop-score
```

External replies are JSONL objects with `root_id`, `proposal`, optional
`attempt` (0 or 1). Their origin is external_unattested, so generic scoring
does not authorize training intake. For real bounded Inkling capture, reuse
the existing route allowlist:

```bash
python -m research.catloop.proposer --gym tail --split train --count 12 \
  --max-tokens 2048 --out runs/catloop-inkling
```

This permits only the documented free Inkling-2-Mini or explicitly configured
loopback Inkling route; one repair and at most 24 calls for that command.
Missing credentials/configuration fail closed. No credentials are stored.
The DataGoblin bridge independently replays the pinned verifier, curates only
train roots and leaves training_ready=false. Live model access is operator
supplied, and actual Baby Goblin fits remain a separate resource-gated step.

The tail verifier uses the standard library only; the CATLOOP package initializer imports NumPy. The default fixture panel has
6 families × 64 roots × 3 splits = 1,152 roots, with 2,304 rejected controls.
The suite preserves exact finite semantics and is not a proxy for unrestricted
transformer interpretability or native causal claims.
