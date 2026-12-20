# Sharp finite counterexamples for conditional inclusions

**One fixed finite space tests every conditional inclusion for n comparable topologies. Its size is optimal in the worst case.** Neither the number of variables, the word lengths nor the number of premises enters the bound. Lean checks the construction, matching lower bound and count.

## What is counted

Let Cᵢ and Iᵢ denote closure and interior in topology i on a common set. Topologies go from finer to coarser and may coincide. A term is a subset variable with a finite string of these operations applied. In CIx the interior acts first. The question is whether one inclusion a ⊆ b follows from premises that are themselves inclusions between terms. A counterexample satisfies each premise as an inclusion of whole sets and has a point of a outside b.

Write K(n) for the least uniform upper bound on the number of points needed in a counterexample. Lean proves

$$
K(n)=\sum_{i=0}^{n}\sum_{j=0}^{n}\binom{i+j}{i}^{2}.
$$

| Topologies | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Worst-case points | 1 | 7 | 63 | 697 | 8,549 | 111,033 |

The count of distinct compositions is the Kuratowski number for comparable topologies. [Banakh and coauthors, Theorems 1.1 and 1.2](https://arxiv.org/pdf/1508.07703#page=2) give the sharp monoid bound. The result checked here identifies that number as the worst-case counterexample size for arbitrary finite positive inclusion premises. The proof counts the classes independently. I have not established publication priority.

The earlier one-subset orbit problem asks how few points can realize all the distinct images of one subset. For two topologies the orbit problem needs 18 points, while the conditional problem here can require 63. Without any premises, the earlier three-point counterexample bound still applies.

## How the proof works

**Points.** Identify unsigned words that act identically in every system. Order their classes by universal inclusion. At level k the smallest open neighborhood of p is the interval from pIₖ to pCₖ, with the new operator appended on the right. Every such interval contains p. Monotonicity and idempotence make accessibility transitive. Higher levels enlarge the intervals.

**Valuations.** Suppose the search starts from a and cannot derive b. At point p put variable x in the valuation exactly when a can reach p(x). The labels are upward closed. To test closure at p it suffices to check the upper endpoint of the neighborhood. To test interior it suffices to check the lower endpoint. Induction says that term w(x) is true at p exactly when a reaches pw(x). Each premise holds because derivations lift under any prefix. The empty word witnesses failure of the conclusion. The same construction works with an upward-closed search invariant. Complementing the valuation gives a certificate when the backward worker finishes first.

**Necessity.** For each class p introduce variables Pₚ and Qₚ. Let e be the empty word. Require Pₑ ⊆ p(Pₚ) and p(Qₚ) ⊆ Qₑ. Also require Pₚ ⊆ Qᵣ whenever p is not universally below r. If Pₑ ⊆ Qₑ fails, monotonicity forces every difference Pₚ ∖ Qₚ to be nonempty. Two distinct classes fail at least one direction of comparison, so their differences are disjoint. On the fixed space, assign Pₚ the up-set of p and Qₚ the complement of its down-set. This realizes the premises and the failure.

**Counting.** Fix the largest interior and closure indices i and j. For each positive interior threshold, scan the word from the left and record the strongest closure before the first interior meeting the threshold. This nondecreasing record takes values from zero to j and equals j beyond threshold i. Removing the last interior threshold or reducing the largest closure gives Pascal's recurrence, hence binomial(i+j,i) possibilities. The right scan is independent. Concatenate a word realizing one record with the reverse of a word realizing the other. Both halves already attain both maxima, so neither spoils the other's record. The records and maxima determine the class.

In the standalone file, Race.Frame.fixed proves completeness on one space, Race.Frame.complete proves equivalence with the abstract ordered systems and Race.Frame.minimum gives both directions of the sharp bound.

## A problem requiring exactly seven points

Here is a smaller forcing example for one topology. Index the following words from zero.

$$
I,\quad \mathrm{id},\quad ICI,\quad CI,\quad IC,\quad CIC,\quad C.
$$

For each wᵢ require X ⊆ wᵢ(Aᵢ) and wᵢ(Aᵢ₊₁) ⊆ Y. Add A₆ ⊆ A₅ ⊆ A₄ ⊆ A₃ ⊆ A₂ ⊆ A₁. Ask whether X ⊆ Y follows. If the conclusion fails, each difference Aᵢ ∖ Aᵢ₊₁ must contain a point. The five middle inclusions separate all seven differences. The linear controller and workers returned this model over MCP.

| Point | Smallest open neighborhood |
|---|---|
| 0 | 0, 1, 2, 3, 4, 5, 6 |
| 1 | 1, 3, 5 |
| 2 | 2, 4, 6 |
| 3 and 5 | 3, 5 |
| 4 and 6 | 4, 6 |

X is {0, 2} and Y is {2, 3, 4, 5, 6}. Start A₀ at the entire space, then remove points in order 1, 0, 5, 4, 3, 6, 2. Point 0 refutes the conclusion. Lean checks the actual matrix and necessity of seven points in Race.Batch.seven_suffice and seven_needed. On this separate example the linear controller used 12 expansions, forward used 11 and alternating used 21.

## Controller trial

A pair of frozen 1,521-parameter workers ranked premises on opposite sides. A separate controller chose the next side at each step. Verified dominance checks removed redundant states. A compatible pair of states yields a proof. An exhausted side yields a countermodel. A budget cutoff yields unknown. The controller cannot certify a verdict or delete a branch.

Each worker generates a deterministic sequence of expansions until a decision. For training, consider the triangular grid of possible prefix lengths of the two sequences. Work backwards from meetings and exhausted queues to find the shortest remaining schedule. Keep a label only where one direction is strictly better. Of 256 generated training problems, 105 had checked positive proofs and 149 had checked countermodels within the training horizon. Two supplied no labels. This gave 900 directional decisions. Lean verified the terminal mathematics. Python supplied the costs. The scheduling algorithm was also tested against exhaustive short schedules.

Evaluation used 128 fresh development tasks, half cyclic, with four or five levels and five or six layers. Each policy received one more expansion than the layer count. A decision counts after Lean accepts the corresponding certificate.

| Policy | Proofs | Refutations | Total / 128 | Expansions | Candidate branches |
|---|---:|---:|---:|---:|---:|
| Forward | 37 | 60 | 97 | 519 | 4,979 |
| Backward | 31 | 56 | 87 | 559 | 4,983 |
| Alternate | 38 | 73 | 111 | 470 | 3,631 |
| Smaller queue | 41 | 73 | 114 | 462 | 3,675 |
| Queue size then area | 39 | 75 | 114 | 442 | 3,407 |
| Linear controller | 39 | 76 | **115** | **434** | **3,315** |
| Single-state controller | 39 | 75 | 114 | 435 | 3,531 |
| Two-state controller | 38 | 73 | 111 | 449 | 3,538 |
| Two-state without dominance | 34 | 60 | 94 | 492 | 3,857 |
| Analytic rankers and smaller queue | 41 | 73 | 114 | 461 | 3,685 |

The main two-state comparison won one task and lost four against the smaller queue. It missed the planned improvement of eight. FSI-01 returned **inconclusive** for one unsealed family. I chose the 27-parameter linear controller as the service default based on this panel. Its small edge needs independent confirmation. With both pruned worker streams fixed, even a teacher seeing future steps could decide only 118 within budget. The remaining headroom from scheduling alone was three above the best observed score.

The two-state controller uses separate latent and answer updates in the style of TRM. Candidate-domain pruning is the LDT-style hybrid component. This trial neither benchmarks reference implementations nor measures matched wall time. No 27B model participated. I developed the general argument and solver. The learned controllers selected expansion directions and the workers ranked concrete proof steps. The models did not discover the general theorem.

## Verification and limits

The run produced 304 distinct final certificates shared across policies within tasks. Lean checked 181 proofs and 123 symbolic countermodels. The latter were compressed into 123 explicit tables of two through thirteen points. Every matrix passed a separate Lean check of accessibility, truth of the premises and failure of the conclusion. Repeated fits reproduced all three controller checkpoints byte for byte. The standalone theory and worked example have 40 axiom reports, all within propext, Classical.choice and Quot.sound.

The problem language has no complement inside a term, no joins or meets and no side conditions such as a separation axiom. A countermodel of a weakened projection of a richer Lean theorem does not refute the original theorem. Use the negative verdict only for the exact inclusion question checked. The theorem supplies a sharp uniform bound. Minimality for an individual computed model requires a separate lower bound.
