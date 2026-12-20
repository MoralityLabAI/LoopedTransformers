# Fourteen additional Lean proofs on the development panel

**The combined system proved 18 of 52 statements (34.6%), up from 4 of 52 (7.7%).** It kept all four earlier successes and added 14 across 12 modules. The number of attempts in a three-attempt replay fell from 147 to 119. One context failed to load and counts as unsolved throughout.

I designed and revised the rules after inspecting these development statements, earlier declarations, retrieval packets and Lean diagnostics. This measures how many known gaps the new code closes. It does not estimate accuracy on unseen mathematics. The 14 new proofs used 14 different winning strategies. The new worker triggered on only two of 219 statements in the earlier training partition and proved one. The training partition also informed development.

## What changed

The earlier router could rank 15 tactics. Even trying every available tactic on every loaded development statement solved just four. A new worker recognizes narrow mathematical patterns and constructs small proof programs before the old router fills the remaining slots. Each distinct complete script occupies one slot. A successful check ends the attempt sequence. The new worker neither trains additional weights nor calls the 27B selector.

A useful example is the ultrametric inequality for a completion. Direct instance synthesis failed. The new proof reduces the claim to the original space by induction on a dense subset of triples. Continuity makes the inequality closed. Lean also checked the same body for an arbitrary ultrametric pseudometric space, dropping the field assumption and all preceding project declarations.

```lean
theorem completion_ultrametric (X : Type*) [PseudoMetricSpace X] [IsUltrametricDist X] :
    IsUltrametricDist (UniformSpace.Completion X) := by
  constructor
  intro x y z
  induction x, y, z using UniformSpace.Completion.induction_on₃
  · apply isClosed_le <;> fun_prop
  · rename_i a b c
    simpa only [UniformSpace.Completion.dist_eq] using dist_triangle_max a b c
```

The accompanying `Examples.lean` also proves the difference bound for a seminormed additive group and a finite-sum degree bound for multivariate polynomials over a commutative semiring. All three are post-hoc generalizations. They add zero cases to the table and carry no claim of mathematical novelty.

## Same attempt cap, different fallback order

Each column headed 1, 2 or 3 counts cumulative solved statements out of 52. The final column counts complete candidate scripts attempted across the 51 loaded statements. The first three rows use the original menu. The remaining rows put the new proposals first.

| Policy | 1 | 2 | 3 | Attempts |
|---|---:|---:|---:|---:|
| Three recurrent routers | 3 | 3 | 4 | 147 |
| Training coverage order | 3 | 4 | 4 | 146 |
| Linear router | 2 | 3 | 4 | 148 |
| New rules alone, abstain elsewhere | 14 | 14 | 14 | 14 |
| New rules then three recurrent routers | 17 | 17 | 18 | 119 |
| New rules then training coverage order | 17 | 18 | 18 | 118 |
| New rules then linear router | 16 | 17 | 18 | 120 |
| New rules then three single-pass routers | 17 | 17 | 17 | 119 |
| New rules then fixed generic order | 15 | 15 | 16 | 123 |

The training coverage order uses the same three old actions whenever available. It matched 18 with one fewer attempt and reached 18 by the second attempt. This panel supplies no advantage for the recurrent ensemble over that simpler fallback. Each policy reused the same previous retrieval and compiled outcomes. The comparison does not test whether a larger controller, TRM or LDT architecture is superior.

## What the MCP evidence contributed

The typed packet contains up to six retrieved names in 1,600 bytes, including signatures when space permits. I varied only what the new rule worker saw. The fallback still had its original packet and the same frozen rankings.

| Packet for new worker | Combined solved | Attempts |
|---|---:|---:|
| Empty | 15 | 125 |
| Names alone | 15 | 125 |
| First typed entry | 17 | 121 |
| First three entries | 17 | 121 |
| Entire packet | 18 | 119 |

Three new proofs depended on signature matching in this implementation. The first-ranked quotient surjectivity theorem supplied a preimage after unwrapping a normed type. The first-ranked norm-of-addition bound worked for subtraction after negating the second argument. The infinite-sum bound used the fourth-ranked theorem with an explicit pointwise hypothesis. The worker requires a matching signature to emit those proposals. This ablation does not test whether names could suffice under another design or whether the looped retriever beats another ranker.

A separate live run used the local MCP service, CPU ensemble and Lean on the seminormed group example. It returned the proof below on the first try. End-to-end time was 67.5 seconds, including 19.8 seconds in the final compiler check. Index loading, process startup and other costs remain material.

```lean
simpa only [sub_eq_add_neg, norm_neg] using IsUltrametricDist.norm_add_le_max u (-v)
```

## Proof inventory

Each key identifies a complete file under `compose/dev.proofs` in the bundle.

| Statement | Proof step that mattered | Key |
|---|---|---|
| `ultrapowerClass_surjective` | Unwrap the type, choose a preimage, then rewrite | `99503bf02b47e4be` |
| `quotientNorm_mk` | Use congruence on representatives and the chosen witness | `c43522d64a143e10` |
| `totalDegree_sum_le` | Induct over a finite set and bound the maximum | `03f50f9996f7fea2` |
| `levelFamily_succ` | Normalize the natural offset before rewriting powers | `0ce7d74b05b172aa` |
| `IsMulUltrametricSeminorm.map_pow` | Induct using preservation of one and multiplication | `b2c115bc5a8902bb` |
| `isRkFinite_of_closure_eq` | Transport finiteness through closure | `503c400ba5d62744` |
| `ne_zero_of_sameLeadingTerm` | Use equal norms to rule out zero | `b0a203c24e6bc592` |
| `norm_tsum_le_of_forall_norm_le` | Specialize a retrieved bound | `e84ed9b42353b3e0` |
| `positionKey_injective` | Destructure both pairs before simplification | `9ae5fe3e22680a8d` |
| `hasBoundedCoeffs_sub` | Compose local addition and negation results | `de69036ea395e082` |
| `norm_algEquiv_apply_of_isIntegral` | Reduce to equality of minimal polynomials | `ef8ab7f389ddfe13` |
| `isUltrametricDist_completion` | Use density and closedness | `ce2f4e19a883eb6d` |
| `monomialEval_eq_one_of_pow_zero` | Show each factor has exponent zero | `2c14fe1e1118c45f` |
| `norm_sub_le_max` | Apply the sum bound to a negated argument | `1b1ac9e8b832f2e6` |

## Verification and limits

Lean 4.33.1 accepted 16 of the 20 additional final candidate programs on 14 statements. The replay stops at the first proof per statement. Each of those 14 complete files compiled again in a separate Lean process with exactly `propext`, `Classical.choice` and `Quot.sound` reported by `#print axioms`. These checks cover the supplied declarations and their reconstructed local contexts. They do not certify the retrieval policy.

The bundle includes the earlier router data, compiler receipts, all final program outcomes, development iterations, standalone hashes and live run. Context digests bind each batch receipt to the generated programs. A receipt for an unchanged job can be reused across revisions. The 119 attempts exclude exploratory attempts, reruns, model fitting and verification. Recorded compiler durations sum to 210.3 seconds for the combined replay and 232.9 seconds for the previous ensemble. The runs had different background load, and these sums exclude context setup, startup and retrieval. They cannot establish a wall-clock speedup.

The 52 statements came from 24 unsealed Desingularization modules, selected using short reference lengths. Generation uses the target statement and preceding context, excluding the target proof. Earlier declarations in a module remain visible. The FSI-01 bridge labels the 14 gains and zero losses **suggestive**. Case-weighted improvement was 26.9 percentage points and equal-module improvement was 24.3 points. The rule design used the readout, the comparison was unregistered, and independence and exchangeability are unestablished. There is no valid confirmatory p-value here.

The next useful test is to freeze these rules, select new development modules before reading their outcomes, and compare against the simple training coverage fallback. Count end-to-end time and every attempted program. Keep the two questions separate. Can these rules transfer, and can a learned controller find useful proof compositions beyond the hand-written ones?
