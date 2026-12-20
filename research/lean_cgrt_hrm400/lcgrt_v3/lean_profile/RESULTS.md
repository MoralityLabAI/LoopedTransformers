# A minimum for every finite chain of topologies

**For n ≥ 1 comparable topologies the smallest number of points on which one subset attains the maximum closure-complement orbit is 3n² + 2n + 2.** Lean proves this simultaneously for all positive n. The comparison for maximality includes infinite spaces. No separation axiom is assumed.

The [paper by Banakh and coauthors](https://arxiv.org/abs/1508.07703) establishes the general sharp orbit bound. The minimum concerns a single initial subset on one carrier. I have not established publication priority. The proof here compares with all competing spaces directly, so it does not need the external formula for the orbit cardinality.

| Topologies | Minimum points | Images counted by direct traversal |
|---:|---:|---:|
| 1 | 7 | 14 |
| 2 | 18 | 126 |
| 3 | 35 | 1,394 |
| 4 | 58 | 17,098 |
| 5 | 87 | 222,066 |

## The argument and the change in proof cost

Normalize a word by moving complement to the outside, swapping closure and interior as it passes a complement. For the remaining unsigned word keep its largest strength of each kind. For every pair of positive thresholds, ignore interiors and closures below their respective thresholds. Record the kind that wins from each end. The key lemma says that a strongest interior and a strongest closure absorb any word of weaker operators between them. Applying this lemma to successively shorter prefixes proves that the records determine the composition.

A small finite preorder construction stores all these records simultaneously. Two fixed points distinguish complement signs. Another n points test the largest interior. An array of n(n+1) single points reads the word from the left. An array of n² pairs reads it from the right. Consequently equality on this example implies equality on every space.

In any other maximizing example all record differences must survive. Nested sets force at least 1+n(n+1) points inside the coarsest closure of the coarsest interior. Each of n further layers contains n disjoint open parts of the boundary, each meeting both the starting set and its complement, plus another point. A final point lies outside the coarsest closure. The combined bound matches the example.

The earlier Lean proof for exactly three topologies occupied 1,136,266 bytes. The new [general file](LeanProfile.lean) occupies 47,354 bytes and contains both the minimum theorem and an executable equality test. The earlier file also established the numerical maximum 1,394 in Lean. The new proof establishes maximality by comparison. The table above comes from separate enumeration. File size measures source volume, not wall-clock speed.

The Python query engine records a change only when a stronger closure becomes visible at a new threshold. It performs two scans and compares the resulting lists. It avoids allocating a table indexed by n or generating the orbit. Its running time is linear in word length counting integer comparisons as constant cost. The Lean decision procedure independently examines just the threshold breakpoints. For inequivalent words, the API also returns a directly evaluated example on at most three points. The formal refutation uses the universal model. The particular short counterexample is checked by Python.

## What Lean verified

Lean 4.33.1 with Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474` checked the standalone file from scratch. All nine printed dependency reports list only propext, Classical.choice and Quot.sound. Theorem Race.minimum gives the least cardinality. Race.Chain.orbit_iff proves that the orbit definition agrees with starting from one set and applying closures and complement. Race.Chain.largest and Race.Chain.lower give the two bounds. Race.Chain.certify and Race.refute justify positive and negative answers to signed-word queries.

Independent checks compared every ordered pair of 156 words of length at most three over two closures, two interiors and complement. The 24,336 comparisons agreed with direct set evaluation. Longer deterministic samples exercised levels 1 through 6. Three additional 48-operator requests at a chain length of 999,999 compiled successfully. These checks do not imply a runtime guarantee for arbitrary inputs.

## What the planner did

I derived the general construction and the proof from the earlier two- and three-topology work. The earlier frozen recurrent worker supplied the original 35-point lower-bound selection. The general theorem was complete before this planner test. The local 27B model translated questions into requests. The arithmetic, identity test, counterexamples and proofs are deterministic.

I froze eight development questions and a strict translation protocol. The model received each question separately at temperature zero. A typed request from the answer key served as the control. The first replies were preserved. Each control and each parsed reply went over stdio MCP. There were twelve distinct formal statements among the sixteen calls. Lean accepted all twelve.

| Question | Exact translation | Effect |
|---|---|---|
| Minimum for 4 | Yes | 58 points |
| Absorption at 5 | Yes | Equality |
| Minimum for 27 | Yes | 2,243 points |
| Duality at 7 | No | Repeated the same word on both sides. Same truth value |
| Reverse order at 6 | No | Lost an interior. Changed unequal to equal |
| Time order at 12 | No | Reversed the application order. Same truth value |
| Minimum for 100 | Yes | 30,202 points |
| Absorption at 8 | No | Changed levels and signs. Changed equal to unequal |

**Exact translations were 4/8.** Boolean or numeric agreement alone would give 6/8 and conceal two of the mistranslations. The run used 1,402 prompt tokens and 90 generated tokens. Model startup took 17.99 seconds and the eight completions took 7.92 seconds in total.

After inspecting the failures I added a limited deterministic reader. The MCP review tool returns no certificate for a disputed, malformed or unparsed translation. It accepted the four exact replies and withheld the other four. Its own readings matched all eight control requests. This is a regression result on examples used to develop the reader. It provides no independent estimate of future accuracy. Both readers can still agree on the wrong formalization. The package includes the original questions, responses, checks, Lean requests and results.

The practical conclusion for the proof mesh is to expose specialized, typed, verifiable tools and keep the source question attached to the formal request. This experiment makes no claim of autonomous theorem discovery by the planner, superiority over TRMs or LDTs, or transfer to unrelated mathematics.
