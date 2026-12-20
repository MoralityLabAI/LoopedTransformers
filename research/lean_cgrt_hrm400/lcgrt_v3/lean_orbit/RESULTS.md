# Lean Orbit | Two comparable closures

**Use the verified transition table for queries.** A 2,241-parameter recurrent worker supplied 49 of 52 directed local proofs. Reversing the order and exchanging closures with interiors supplied the other three. Lean checked the resulting proof for arbitrary finite sequences, an 18-point example attaining the bound, and a decision theorem for equality of sequences. A local 27B model failed on all 16 repair requests. Plain breadth-first search was faster at building the table.

## What Lean verified

For two comparable topologies on the same space, take either closure or a complement at each step. There are at most **126 transformations**, and at most 126 distinct sets obtainable from any starting set. This is the two-topology case of a [known result of Banakh and coauthors](https://arxiv.org/abs/1508.07703). The contribution here is a checked implementation, a finite example and experiments on how to assemble the proof. No priority or minimality claim is made.

The standalone [Lean file](LeanOrbit.lean) proves the following results.

| Declaration | Guarantee |
|---|---|
| TwoClosures.transformation_bound | The range of the transformation map is finite and its cardinality is at most 126. |
| TwoClosures.orbit_bound | The same bound holds after evaluating every transformation at one set. |
| TwoClosures.Example.sharp | The specified pair of finite topologies and starting set give exactly 126 distinct sets. |
| TwoClosures.Example.one_test | Equality on this single example is equivalent to equality of the computed codes. |
| TwoClosures.exact_test | Two words agree for every comparable pair precisely when their codes coincide. |

The code assigns each word one of 63 representatives and a complement bit. Read words from the right. A applies the coarser closure, B applies the finer one and c complements. For example, AcAcAcA and AcA agree universally. AcB and BcA differ on eight points in the example. The command in the [guide](README.md) emits a Lean theorem for either outcome. Its Python implementation independently checks the computed codes against a direct evaluation on the example.

The finite construction uses two reflexive transitive relations on 18 points. An open set contains every successor of every point it contains. Closure therefore consists of points with at least one successor in the input set. A seeded search combined small examples and tried removing or merging points. Lean verifies the relations, topology order, each output and distinctness via 126 bit vectors. The search itself is outside the trusted proof.

Lean 4.33.1 with Mathlib revision 0df444a360eaa60ab8c11dca51a86af692955474 reported only propext, Classical.choice and Quot.sound for all four printed results. The proof uses ordinary kernel reduction, including decidable finite checks. It contains no admitted lemmas or native_decide. The model, Python code, clocks and training process have no role in trusting the theorem.

## How the worker contributed

I supplied the problem decomposition, primitive order laws, reduction targets, finite-state construction, Lean proof templates and final cardinality argument. The protocol calls this a human-designed decomposition. More precisely, these choices were made outside the trained workers by the coding assistant. The 27B model had no role in selecting the theorem or decomposition.

Internally, a and b denote the two interiors. We have a ≤ b ≤ id ≤ B ≤ A. Each operator is monotone and idempotent. A directed edge inserts a closure, deletes an interior, raises a to b or B to A, or duplicates or contracts an adjacent identical operator. A path proves an inequality by monotonicity in the surrounding word and transitivity. Two opposing paths prove equality.

There are eight two-letter and eighteen alternating four-letter reductions. For example, aBaA ≤ aA follows from aBaA → aBA → aAA → aA. One tempting shortcut deletes B from aBA. Its order is wrong. The small worker stalled on this case. It solved Aa → Aaa → Aba → AbAa in the dual problem, which gives the valid route by reversing the path and exchanging letter case. The local 27B proposal aBaA → aBA → aA took the invalid shortcut and was rejected.

The 52 directions take 104 primitive edits in the final proof. The 252 table transitions reuse these lemmas. Of these transitions, 62 are immediate, 162 use one reduction and 28 use two. Induction over lists of generators extends this finite table to words of unbounded length. The table proof uses no breadth-first fallback during inference. Breadth-first search supplied the training labels and also suffices to build the proof independently.

## Development comparison

The [protocol](PLAN.md) fixed the training setup, direct comparison and escalation criterion before fitting. Order reversal, batching, the finite example and the decision theorem were follow-up work. This is an exhaustive accounting of related obligations in one construction. The 52 local directions are included in the 380 table directions. The rows give no independent sample of general mathematical reasoning.

The teacher sampled directed walks and found short routes by bounded breadth-first search. Lean checked 3,000 generated inequalities comprising 7,799 edits before fitting. Each first action provided a label. Evaluation endpoint pairs in both directions were excluded. Training shares primitives, letter patterns and the search language with the test obligations. Models received 26 features of each candidate edit and the target. The two-state worker performs two shared latent updates per answer update, twice, with pooled messages across legal actions. The linear control trained on the same decisions. Both used seed 53 and ten epochs. Neither a reference TRM nor an LDT was evaluated here.

Each greedy policy followed one path for up to eight steps, avoided revisiting words and accepted a visible goal. All searches limited the word length to one beyond the longer endpoint. Each expansion enumerated legal moves from one word. The eight-expansion baseline could explore multiple paths. The final row removes that expansion cap. Times below sum local search calls, excluding transport, startup, training and Lean.

| Policy | Local directions / 52 | Table directions / 380 | Table expansions | Table seconds |
|---|---:|---:|---:|---:|
| Edit distance | 33 | 254 | 1,375 | 0.254 |
| Linear, 27 parameters | 37 | 273 | 1,296 | 0.732 |
| Two-state loop, 2,241 parameters | 49 | 350 | 904 | 2.381 |
| Breadth-first, eight expansions | 35 | 258 | 1,516 | 0.029 |
| Breadth-first, unrestricted expansions | 52 | 380 | 29,809 | 0.749 |

One stdio MCP call returned all three greedy paths per problem. The 380 calls with validation took 6.12 s together. In the saved routes, nodes counts chosen edits for greedy paths. The expansions field in the summary adds a final dead-end check when a path stops early. In the independent table replay, duality recovered 24 of 30 loop failures and unrestricted search supplied six. Lean checked all 380 resulting inequalities in Direct.lean. Reusing just the 52 local proofs covers the same table without those six repairs.

## When to escalate

Ternary Bonsai 2.5 27B PTQ1_0 received one prompt for each of the first 16 failures. It saw the allowed rules, endpoints, possible first moves and failed path. It returned whitespace-separated words at temperature zero, with seed 17 and up to 112 generated tokens. The host required a legal directed route of at most eight steps. Responses used 5,263 input and 280 output tokens. Startup took 14.79 s and requests took 13.42 s.

The large model repaired **0/16**, edit distance 1/16, the linear control 2/16 and eight new breadth-first expansions 0/16. The predeclared threshold required at least two more successes than the best cheap alternative and one exclusive success. It failed. The subsequent duality check recovered 15/16. These results concern one constrained repair prompt. A model responsible for higher-level mathematical planning would need a separate test.

## Cost of one reusable batch

Each policy received all 52 local obligations through one MCP call. Times include transport and host path validation. We rotated policy order and recorded nine repetitions after one warmup per policy. The first measurement overlapped other work. The repeat ran without a concurrent Lean compilation. All returned paths matched across repetitions and both runs. The batched dual solver reproduced the standalone Lean source byte for byte.

| Method | Solved | Expansions | Initial median | Repeat median |
|---|---:|---:|---:|---:|
| Plain breadth-first | 52 | 535 | 13.37 ms | 12.06 ms |
| Batched loop | 49 | 120 | 59.26 ms | 46.73 ms |
| Batched loop with duality | 52 | 104 | 38.17 ms | 29.63 ms |

The dual solver stops expanding a row when its mirror has a checked path. It used 80.6% fewer expansions than plain breadth-first search and still took about 2.46 times as long in the repeat. The symbolic baseline could also exploit duality. The measured difference cannot be attributed solely to learning. These timings omit proof emission and kernel checking. For this workload, use symbolic search when rebuilding for speed and keep the small worker as an experiment in reducing search when each expansion is expensive.
