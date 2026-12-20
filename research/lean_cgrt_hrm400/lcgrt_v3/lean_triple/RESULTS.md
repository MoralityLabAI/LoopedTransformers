# The 35-point minimum for three comparable topologies

**The smallest finite space where one starting subset generates 1,394 distinct sets under three comparable topological closures and complement has 35 points.** No separation axiom is required. The [standalone Lean proof](LeanTriple.lean) establishes the maximum, constructs an example and proves minimality. The final theorem is `Triple.minimum`.

[Banakh and coauthors](https://arxiv.org/abs/1508.07703) gave the general sharp orbit bound, which specializes to 1,394. Here the quantity being minimized is the size of the underlying set when one subset realizes that full orbit. Distinguishing transformations by allowing multiple starting sets is a separate problem. Priority for the 35-point result has not been established.

## Why at least 35 points are necessary

Write `A B C` for closure in the coarsest, middle and finest topologies, respectively, and `a b c` for their interiors. Words act from right to left on a fixed starting set S. For example, `aCa` is the coarse interior of the fine closure of the coarse interior of S. The seven operations satisfy the pointwise inclusions

```text
a ≤ b ≤ c ≤ identity ≤ C ≤ B ≤ A.
```

They are monotone. Using idempotence, these comparisons and the duality between complement, closure and interior, Lean checks 90 reduction rules and all 4,182 one-letter transitions on a table of 697 words. A word in the original operations therefore has a representative in that table with an optional outer complement. Attaining 1,394 images forces all 697 unsigned values to be different. In particular, a proved inclusion between distinct representatives becomes strict.

Here is a short argument found after the worker run. Each row denotes the region P(S) minus Q(S). A missing Q means the empty set and a missing P means the whole space. The operator T in a row proves that the region is nonempty. The comparison table gives TQ ⊊ TP. If P were contained in Q, monotonicity would give the reverse inclusion. I denotes the identity. Row 1 is nonempty because an empty a(S) would equal Aa(S). Row 26 is nonempty because A(S) equal to the whole space would equal aA(S).

| Row | P | Q | T | Points needed |
|---:|---|---|---|---:|
| 1 | `a` | — | — | 1 |
| 2 | `aCa` | `S` | `a` | 1 |
| 3 | `bCa` | `aCa` | `I` | 1 |
| 4 | `aBa` | `Ca` | `a` | 1 |
| 5 | `bBa` | `bCaBa` | `I` | 1 |
| 6 | `aAa` | `Ba` | `a` | 1 |
| 7 | `bAa` | `bBaAa` | `I` | 1 |
| 8 | `cCbAa` | `bAa` | `I` | 1 |
| 9 | `cBbAa` | `cCbAa` | `I` | 1 |
| 10 | `cAa` | `cBbAa` | `I` | 1 |
| 11 | `CcAa` | `cAa` | `I` | 1 |
| 12 | `BcAa` | `CcAa` | `I` | 1 |
| 13 | `Aa` | `BcAa` | `I` | 1 |
| 14 | `aCb` | `Aa` | `A` | **2** |
| 15 | `aBb` | `AaCb` | `A` | **2** |
| 16 | `aAb` | `AaBb` | `A` | **2** |
| 17 | `b` | `AaAb` | `A` | 1 |
| 18 | `aAbCc` | `Ab` | `a` | **2** |
| 19 | `aAbBc` | `AbCc` | `a` | **2** |
| 20 | `aAc` | `AbBc` | `a` | **2** |
| 21 | `c` | `AbAc` | `A` | 1 |
| 22 | `aAcC` | `Ac` | `a` | **2** |
| 23 | `aAcB` | `AcC` | `a` | **2** |
| 24 | `aA` | `AcB` | `a` | **2** |
| 25 | `S` | `AcA` | `A` | 1 |
| 26 | — | `A` | — | 1 |

For every earlier row i and later row j the comparison table gives Pᵢ ⊆ Qⱼ. The regions are therefore disjoint. In the nine bold rows P is coarse-open and Q is coarse-closed. Each difference is contained in A(S) minus a(S), the coarse boundary. A nonempty open set in this boundary meets both S and its complement, so each such row needs at least two points. For example, in row 14 closure gives Aa ⊊ AaCb. Moreover, aCb(S) is open and contained in A(S), and Aa(S) is closed and contains a(S). Thus the row contributes two different points.

The count is **17 + 2 × 9 = 35**. The script `explain.py` checks all 325 earlier-to-later inclusions, the strict comparisons, the nine splits and the sizes on the example. The formal lower proof uses the first worker selection directly. It gives explicit derivations of 35 nonempty regions, then proves all 595 pairwise separations. The theorem `Triple.Minimum.distinct_points` works even for an infinite carrier.

## A 35-point example

Number the points 0 through 34. Interpret a nonnegative integer as a bit set, with point 0 in the least significant bit. The starting set is **20040395038**. In each topology every point i has a least open neighborhood containing i. Add the indicated point to that neighborhood exactly when the corresponding mask contains bit i.

| Topology | Add 0 | Add 1 | Add i − 1 | Add i + 1 |
|---|---:|---:|---:|---:|
| Coarse | 7176444 | 8372448 | 22900910592 | 11450455296 |
| Middle | 4784372 | 1032288 | 22632475136 | 2684355840 |
| Fine | 228 | 114720 | 1090529792 | 256 |

A subset is open if it contains the neighborhood of each of its points. Closure adds every point whose neighborhood meets the subset. Starting with the given integer, repeatedly add to a collection the three closures and 35-bit complement of each new member. This direct enumeration stabilizes at exactly 1,394 different masks. It requires no word reductions.

The construction search took 24 critical ordered pairs from the finite comparison graph. It found separating examples on two or three points and identified the terminal points that always belong or always fail to belong to every unsigned image. Sharing those two endpoints gave the frame above. Lean verifies the three preorders, nesting, closure formulas, reachability of the 1,394 masks and disjointness by numerical intervals. The proof does not assume the construction search is complete or correct.

## What the models contributed

The [protocol](PLAN.md) fixed the transfer test before searching for a three-topology witness bound. The local Ternary Bonsai 2.5 27B planner saw the known orbit size and earlier two-topology scheduling scores. It chose the three letters AAA. Its prompt did not contain a proposed minimum. The previous 2,241-parameter two-state worker kept its learned weights. Its training examples were 1,024 subgraphs of a Lean-checked two-topology witness pool. A graph solver supplied the ranking labels. The input mapping was adapted to the larger graph, including splitting middle letters between the two earlier extreme bins.

The proof search started from 2,188 strict gaps. For a point in a closure, every open neighborhood intersects the argument of that closure. For a point outside an interior the same observation applies to its complement. A transport step moves to a new point while preserving selected open conditions. The recurrent model ranked the resulting regions and stopped when none remained compatible with its choices. It received no stopping target. The first trace, in its original order, generated the formal lower proof. The 35-point example came from the separate construction search.

| Search schedule | Final candidates | Recurrent | Linear | Greedy degree |
|---|---:|---:|---:|---:|
| AAA | 1,054 | **35** | 32 | 33 |
| All three topologies in each wave | 770 | **35** | **35** | **35** |

The first graph had 992, 1,054 and 1,054 retained candidates after successive waves. The mixed graph had 706, 812 and 770. The counts for the controls were verified by replaying the incompatibility tests. The Lean proof uses the first recurrent trace. The matching example bounds every sound method by 35.

The original AAA call took 20.19 seconds over local stdio MCP, including all three rankers. Graph formation took 0.89 seconds. Recurrent, linear and greedy selection took 4.70, 13.75 and 0.59 seconds respectively. On the mixed graph, formation plus greedy selection took about 2.55 seconds and also reached 35. Those component times exclude planner time, RPC overhead and Lean checking. Planner startup took 103.73 seconds and generation took 5.18 seconds for a 207-token prompt and two output tokens. These are single-run observations.

**The recurrent worker achieved the optimal count on its first attempt. A fixed AAA policy chooses the same schedule, and mixed greedy search reached the same bound at lower measured search cost.** This one related instance provides no evidence of a general speed advantage, priority for the theorem, autonomous discovery of the proof method or superiority over TRMs or LDTs. I designed the search rules, proof templates, construction procedure and subsequent shorter explanation.

## Follow-up engineering and checks

Batched CPU feature calculation reproduced every selected ID and remaining candidate count across both schedules and all three rankers. A separate MCP context tool returned the derivation for each of 35 witnesses and three requested pairs. Each single-witness result used one to three steps and referenced one to eighteen comparison lemmas. The full lower proof contains 68 witness lemmas and 1,558 comparison lemmas. Duplicate positions were rejected. The context tool was added after the search. No effect on the planner's decisions was measured.

Lean 4.33.1 checked the combined file from scratch with Mathlib commit `0df444a360eaa60ab8c11dca51a86af692955474`. All five axiom reports list only `propext`, `Classical.choice` and `Quot.sound`. See the [reproduction instructions](README.md) for the independent kernel check, transcript replay and MCP audit.
