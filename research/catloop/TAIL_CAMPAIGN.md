# CATLOOP-TG-01 Inkling campaign

The live campaign uses the public exact tasks and verifier from CATLOOP-TG-01.
It starts from LoopedTransformers `45c7ecf0`. The verifier source SHA-256 is
`5e184bb96ee112af169cbefb04a20e1da881cd95d2be7a52dbf044cf344f2aca`.
The hosted runner requests and verifies the identity of
`thinkingmachines/Inkling-2-Mini:peft:65536:free`. Thinking Machines
lists zero-price sampling for this model ID. [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/)

## Arms and split custody

| Arm | Visible input |
|---|---|
| Direct | Public task and JSON response instruction |
| Repair | Direct solution and, if it failed verification, one additional proposal with the prior submitted action and verifier failure |
| Mechanism | Public task and a family-specific procedure from `tail_skills.json` |
| Mechanism with checks | The same procedure plus a family-specific validation step |

The smoke covers two training roots per family. These attempts are reused in
the train panel, including the transport and truncation failures. The smoke
used the documented proposer first, then HTTPX against the same route. The
main run sets temperature 0.2, the provider's `none` effort preset, a 4,096-token
completion cap and a 60-second HTTP timeout. The smoke used a 2,048-token
cap for its first successful HTTP response and 4,096 tokens with minimum effort
for the remaining requests. The per-request records retain actual settings.

The train and test panels each contain 64 roots per family. The 36 development
roots contain six per family. Development compares both mechanism variants
alongside direct and repair. Ranking uses exact verified root count, with
reported tokens and arm name as tie-breaks. The resulting freeze records the
winning arm, the mechanism variant for the test comparison, model settings,
development input and output digests, and source digests. The held-out model
panel starts after this freeze. These are public synthetic root partitions.

Each panel uses batches of at most 20 tasks. A rejected direct attempt with
HTTP 200 can trigger one repair for that root.
The mechanism arm has its own initial proposal. Provider failures and partial
or unparsable replies count as unsuccessful in the root denominator. HTTP timeout
records carry no token-usage estimate. Scoring reports usage coverage alongside
tokens per verified solution.

## Skills and structural comparators

- Goal-budget scoring uses the complementary XOR information identified in CATLOOP-18–20. It maximizes goal coverage under cost, including the half-correct contribution of unobserved parity goals. [CATLOOP-18–20](TAIL.md)
- Alias witnesses and canonical quotients use successor distinguishability, partition refinement, and the reachable swap component where table probes support it. [CATLOOP-13](QUOTIENT.md) · [CATLOOP-14](TRANSFER.md)
- Rounded invariant and depth tasks use endpoint images and an exact rational extremum recurrence with a replayable shortest counterexample. [CATLOOP-10](PROCESS.md) · [CATLOOP-11](COUNTEREXAMPLE.md) · [CATLOOP-12](INVARIANT.md)
- Horizon selection charges forward work, reverse work, and calibration before comparing feasible conservative gains. [CATLOOP-01–08](README.md) · [CATLOOP-15](INFORMATION.md) · [CATLOOP-16](HORIZON.md) · [CATLOOP-17](VALUATION.md)

The structural solvers are exact, family-specific comparators. For the alias
family, the existing FIFO and fixed local-flow heuristics also run at 128,
512 and 2,048 transition-table reads. Their CPU cost and table reads use
different units from hosted inference tokens and client request time.

## Replay

With NumPy and HTTPX installed, set the operator-provided `TINKER_API_KEY`
and pass the archived 12-root smoke JSONL to the train phase.

```bash
python -m research.catloop.tail_campaign --phase train --out runs/tg01 --smoke /path/to/smoke-httpx.jsonl
python -m research.catloop.tail_campaign --phase dev --out runs/tg01
python -m research.catloop.tail_campaign --phase test --out runs/tg01
```

The output includes append-only proposal records with the actual request,
bounded provider response and exact-verification result. Run the DataGoblin
tail intake on the train split alone. It replays the pinned verifier before
one candidate per root enters the curation output with `training_ready=false`.

The evidence measures prompt-time changes on these exact tasks and preserves
the finite checks described in the [gym](TAIL_GYM.md) and
[student qualification](TAIL_STUDENT.md). No checkpoint fits are part of
the campaign.

The [run results](results/tg01/RESULTS.md) include held-out accuracy by family
and compositional depth. The [freeze](results/tg01/freeze.json) and
[run receipt](results/tg01/receipt.json) bind the prompt and verifier sources
and record the intake and baseline metrics.
