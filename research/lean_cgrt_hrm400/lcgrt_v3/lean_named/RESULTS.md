# Minimum proof contexts for conditional inclusions

**The finite search can be confined to the expressions in the problem.** Lean verifies the subterm theorem, the two proof rules that make it possible, and lower bounds on the number of necessary premises. On 128 provable development tasks the verified minimum was **721 facts across 128 proofs**, out of 3,232 input facts. The two-state neural selector alone succeeded on 49 tasks. The symbolic selector succeeded on 50.

## What the theorem says

Consider a finite chain of topologies on the same set, ordered from finer to coarser. Topologies may coincide. A term is a subset variable with a finite word of closure and interior operators. Each premise and the conclusion are inclusions between two terms. A premise must hold as an inclusion of whole sets. This language permits multiple variables and arbitrary cycles of premises.

Let S contain every term in the input, including the conclusion, and every suffix obtained by stripping outer operators. Write m for the number of distinct elements of S. For positive levels, generate a relation on S by reflexivity, the input facts, transitivity, and

* x ⊆ Cᵢx and Iᵢx ⊆ x whenever the indicated terms occur.
* From x ⊆ Cⱼy infer Cᵢx ⊆ Cⱼy for i ≤ j whenever Cᵢx occurs.
* From Iⱼy ⊆ x infer Iⱼy ⊆ Iᵢx for i ≤ j whenever Iᵢx occurs.

Level zero is identity in the formalization. Race.Named.subterms proves that this procedure derives precisely the conclusions valid over every such topological chain. Race.Named.finite and Race.Named.confined show that all intermediate endpoints belong to the finite input vocabulary. A reflexive pair must participate in lifting. For example, Cⱼy ⊆ Cⱼy yields CᵢCⱼy ⊆ Cⱼy.

**Why it works.** Represent a named term y by the set of named terms that can reach y. At level i, take as closed generators the representations of Cⱼy for j ≥ i. Close a set by intersecting the generators that contain it. Dually, take the representations of Iⱼy for j ≥ i and form the union of generators contained in the set. These operations are monotone, idempotent and ordered by level. The lifting rules ensure that applying an operator to the representation of a subterm gives exactly the representation of its named parent. Therefore semantic inclusion forces derivability. The earlier theorem Race.Frame.complete transports validity between ordered systems and chains of topologies.

**Cost.** A work queue records at most m² distinct pairs. For every pair it suffices to scan O(m) possible predecessors, successors and named parents. A direct indexed implementation takes O(m³) elementary relation tests after indexing, with O(m²) records. The Python implementation uses integer bit sets and stores one justification per pair. These are algorithmic bounds for one saturation. They exclude tokenization, integer bit costs, proof checking and global minimization. Lean proves the underlying inference system complete. It does not verify Python execution time.

For success, a dependency traversal emits an explicit proof from the facts used. For failure, bit sets describe generators and variable assignments in an ordered system. Race.Named.Masks.witness checks all hypotheses and a failing conclusion and obtains a topological counterexample on the earlier finite space. Bit positions are subterms of the order model. Their number does not bound the number of points needed by an actual topology. This distinction reconciles polynomial decision search with the earlier exponential worst-case point count. This work does not establish publication priority.

## Retrieving a short proof

One fact per step of a shortest directed variable path gives a natural budget. To see the lower bound, assign each variable its distance from the source, capped at the target distance. Every premise advances this number by at most one. A proof must cross every intermediate rank. Otherwise the identity operators and a valuation selecting the variables below the missing cut satisfy the premises while violating the conclusion. Race.Named.bound proves this for every sufficient sublist.

The training set comprises 768 sufficient supports checked in Lean, with two or three levels. The teacher chose one deletion-minimal support per task. Each candidate premise has 26 numerical features. Recurrent workers exchange messages along locally valid composition links in both directions and among parallel alternatives. The single-state worker updates one representation six times. The two-state worker alternates two latent updates with one answer update, twice. Each uses 2,033 parameters and one tied block. The linear model uses 27 parameters. Training targets are support membership. The networks do not generate Lean text.

The fresh readout used the first 64 provable tasks in each of two harder blocks. The generator screened 224 and 229 candidates respectively. Each task has a layered graph, optionally with back edges. Shortest paths have length five or six. All selectors received the same budget of 704 total premises. A success requires a proof from the selected facts alone. The symbolic program maximizes locally valid links, including both ends, then breaks ties by the difference in weakness between premise sides.

| First proposal | Four levels | Five levels | Sufficient out of 128 | Queue removals |
|---|---:|---:|---:|---:|
| First available | 3 | 0 | 3 | 20,634 |
| Weakness difference | 20 | 14 | 34 | 28,478 |
| Symbolic links | 26 | 24 | 50 | 30,085 |
| Linear | 25 | 27 | 52 | 26,178 |
| Single state | 34 | 28 | 62 | 26,415 |
| Two states | 32 | 17 | 49 | 26,259 |
| Links with two-state tie breaking | 30 | 26 | 56 | 28,657 |
| All premises, unrestricted reference | 64 | 64 | 128 | 331,587 |

Queue removals cover the initial saturation only. They exclude retrieval, retry, minimization, certificate creation and Lean runtime. A cheap failed attempt has little value on its own. No end-to-end speedup was measured.

The planned pair was two states versus symbolic links. Both succeeded on 32 tasks. The two-state method alone succeeded on 17, the symbolic method alone on 18, and both missed 61. The net difference of −1 fell short of the planned gain of eight. FSI-01 returned **inconclusive**. The readout was unsealed, all cases share one generator family and each architecture had one fit. The single-state result is exploratory. These trials cannot establish superiority to TRM or LDT systems, transfer to arbitrary Lean goals, or an advantage from a large orchestrator.

## Minimum-size certificates

The default MCP tool tries the proposal and then uses the full task when necessary. It prunes successful proof dependencies and checks the effect of deleting each retained fact. A proposed refutation on a smaller context never settles the full input. The two-state route with fallback used 728 facts. The rank bound certified global optimality for 118 contexts. The other ten passed every one-deletion check, which alone only proves local minimality.

**Separate follow-up after the readout.** On the ten remaining cases, each counterexample to a candidate context gives a set of premises that any proof must hit. The search enlarges the refuted context to strengthen this constraint and tries small hitting sets. For the final certificate, color disjoint groups of premises. If deleting all facts of any one color permits a counterexample while every other premise holds, every sufficient context contains at least one fact of each color. Race.Named.packing proves the cardinality bound, including for lists with repeated premises. The checker validates the final countermodels independently of the optimization history.

Six cores shrank, saving seven facts. One further task reached its rank bound. Nine required disjoint countermodel certificates. All 128 final sizes now have matching upper and lower bounds. The final proofs used between five and nine premises. Of the 128, 61 used five, 58 used six, six used seven, one used eight and two used nine. Nine tasks could never have succeeded at the one-pass budget. Those nine remain counted as misses for every selector. The final reduction from 3,232 to 721 concerns the facts in the returned proofs. The worker still reads the original inputs, and certificate text can be longer.

The optional search can use exponential work, and a matching disjoint packing need not exist for other tasks. A bounded search that stops without a matching lower bound leaves global optimality unresolved.

## Checks and scope

* The previous 128 diagnostic cases produced 45 proofs and 83 counterexamples. All previously completed controller answers agreed. The earlier linear controller's 13 misses comprised six proofs and seven counterexamples. This is a retrospective test under a different search budget.
* Six batches contain 2,805 Lean theorem checks, including 695 distinct proposed contexts, positive and negative receipts, per-fact deletions, and the follow-up bounds. Repeated tasks across batches are checks, never independent observations. The standalone theory contains 34 axiom reports. The checked declarations require at most propext, Classical.choice and Quot.sound.
* Python verifies the mapping between original task indices and the statements emitted to Lean. Lean verifies those statements. The stdio MCP worker returned the same structured answers as local execution on all 128 main cases and all ten follow-up calls. The worker returns source for verification. It does not execute Lean for the caller.
* The 254 passing tests include 240 randomized differential cases against the earlier search, repeated-operator regressions, corrupted masks, and exhaustive subset comparisons on small generated tasks. A skipped reflexive lift found in differential testing was fixed. Replaying the study produced unchanged training and evaluation files because the generator alternates operator signs.

See README.md for reproduction, PLAN.md for the frozen comparison and named/optima.jsonl in the archive for the ten follow-up records. The mathematical results and empirical counts concern this specific inclusion language.
