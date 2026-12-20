# What happens when the Lean mesh can chain local facts?

**A seven-step proof closed one previously missed development theorem.** The small recurrent model and a deterministic planner produced the same Lean source. The planner needed fewer deductions and led on a separate procedural comparison. Use it first for this restricted rule language.

## One recovered proof in 48 development statements

The target `sameBall_of_close_of_close_isAdmissiblePoint` comes from a reconstructed Desingularization environment. Both earlier 27B retrieval policies made 20 Lean attempts without a proof. Their controllers proposed `exact hb`. That hypothesis relates `Q` to `Q'`, while the goal relates `Q` to `Q''`.

The new worker reads the local structure and starts with four hypotheses. It reverses a closeness fact and uses reflexivity to place the admissible point `Q₀` in its own ball. The closure rule then connects `Q₀` to `Q`. Transitivity reaches `Q'`, and a second use of closure reaches `Q''`. Symmetry and transitivity give the required endpoints.

```lean
have chain1 : X.b1 Q₀ Q₀ := X.b1_equiv.refl Q₀
have chain2 : X.Close Q₀ Q := X.close_symm Q Q₀ hc
have chain3 : X.b1 Q₀ Q := X.b1_ball Q₀ Q₀ Q h₀ chain1 chain2
have chain4 : X.b1 Q Q₀ := X.b1_equiv.symm chain3
have chain5 : X.b1 Q₀ Q' := X.b1_equiv.trans chain3 hb
have chain6 : X.b1 Q₀ Q'' := X.b1_ball Q₀ Q' Q'' h₀ chain5 hc'
exact X.b1_equiv.trans chain4 chain6
```

The compiler produced 104 ground rules. The planner used seven, the linear ranker nine, the recurrent ranker ten, the feed-forward and overlap rankers eleven each, and the first-enabled rule thirteen. This comparison recorded up to 24 deductions per worker. In live MCP runs, the planner had a budget of eight and the recurrent worker had twelve. **At eight, the recurrent worker missed this theorem.** After pruning unused deductions both live runs returned identical source files. Lean 4.33.1 reported only `propext` and `Quot.sound`. Both runs made zero language model calls.

Removing each starting fact in turn prevented the planner from deriving the target in this graph. That test says nothing about alternative Lean proofs using other rules. The compiler skipped the other 47 statements. The earlier failure motivated the rule compiler, so the recovered proof is an exploratory example of an existing theorem. The old trial remains unchanged. A forward deduction has a different cost from a Lean tactic attempt.

A second live test exercised the fallback on `iInf_span_pow_eq_bot`. The relation parser abstained, the earlier typed worker proposed an instance-based proof, and Lean accepted it without a controller call. This reproduces a previously known result.

## Procedural comparison

Each family contributes 48 solvable statements. Path and Mark use fresh examples of training templates. Fork requires two propagating facts to meet. Reverse changes the direction of path construction. Random edges can create shortcuts and cycles. Exact statement bodies were checked for duplicates after removing the theorem name. These checks do not exclude equivalent graphs under renaming.

| Worker | Path | Mark | Fork | Reverse | Solved / 192 | Deductions | Search time |
|---|---:|---:|---:|---:|---:|---:|---:|
| First enabled | 15 | 43 | 13 | 5 | 76 | 1,329 | 936 ms |
| Goal overlap | 46 | 48 | 18 | 48 | 160 | 965 | 740 ms |
| Linear, 23 parameters | 48 | 48 | 18 | 48 | 162 | 778 | 1,089 ms |
| Feed-forward, 2,925 parameters | 48 | 48 | 25 | 48 | 169 | 756 | 1,464 ms |
| Recurrent, 2,953 parameters | 48 | 48 | 36 | 44 | 176 | 812 | 4,360 ms |
| Additive-cost planner | 48 | 48 | 48 | 48 | 192 | 638 | 549 ms |

All workers had eight committed deductions per case. The planner can scan the entire grounded graph repeatedly before committing an action. It minimizes additive proof-tree cost and shares repeated facts in the emitted proof. It also generated the training labels. The other policies take the target immediately if enabled, otherwise they rank distinct reachable facts for the next deduction. First enabled uses fixed rule order and is recorded as `fifo`.

Search time is the sum of one local CPU pass with rotated policy order, including policy setup on each graph, lattice checks and witness reconstruction. It excludes model loading, prefix parsing, MCP startup, Lean compilation and training. Timing is descriptive and subject to machine load. An action limit does not equalize total computation.

The recurrent model had 12 unique successes against five unique successes for the feed-forward model. Its net gain of 7/192, or 3.65 percentage points, came from 11 additional Fork cases and four fewer Reverse cases. It also used more deductions and time. **FSI-01 was inconclusive.** The four template families are the clusters. The exploratory cluster interval spans −6.25 to +17.19 percentage points. The five-point effect floor was unmet, the readout was unsealed, and independence and exchangeability were unverified. There was one training seed. This cannot establish a general advantage for recurrence, superiority over a reference TRM, or progress on an open mathematical problem.

## What was trained and checked

- Lean checked all 256 generated teacher programs and all 267 distinct successful evaluation programs. Every one used `import Init` and reported no axioms. One proof of a given statement could serve several policies. Each distinct witness for the same statement received a separate declaration. The generated files disable the unused-variable linter because the distractors are intentional.
- The 256 teacher proofs provided 449 nontrivial choices. The three learned rankers saw the same 22 structural features, including goal overlap, relaxed backwards distance and newly enabled facts. All trained for 14 epochs at seed 74031. The looped model uses two shared latent updates per answer update, repeated twice with pooling across the current options. It resets its neural state per decision. The symbolic fact store persists.
- The LDT-style component records the possible truth values of each ground fact. The verifier permits a single refinement when the chosen rule exists and all its premises are established. A model can change priority. It cannot declare a fact true, rule out unvisited branches or certify its own proof. The final check is Lean.
- The language covers simple predicates, named points and a limited set of forward rules. It has no general unifier for dependent types. For broader problems, the next useful comparison would measure how often retrieval supplies the missing rules and how often they compose into a checked proof on new modules.

The bundle includes `chains/train.lean`, `chains/eval.lean`, compiler logs in `*.check.json`, model weights and losses, raw decisions in `runs.json`, paired results in `paired.jsonl`, the gate report in `fsi.json`, the coverage scan in `panel.json` and live receipts under `plan-mcp/`, `loop-mcp/` and `hausdorff/`. The usage guide includes replay commands.
