# Proof search for ordered operators

**A pair of small recurrent workers produced Lean proofs for 42 of 48 development problems at the minimum expansion budget and all 48 with two extra expansions.** Each worker has 1,521 parameters. Giving a local 27B model the scheduling decision made the same choices as a fixed forward schedule. For this task, the default I recommend is alternating single-state workers with an exact fallback.

There are two kinds of evidence here. The proof rules, completeness and counterexamples are theorems. The worker scores describe a single synthetic family of provable inequalities. The models ranked applications of the rules and selected schedules. I devised the rules and proved the general results in Lean. No claim of autonomous mathematical discovery, priority or superiority over a reference TRM or LDT follows.

## What the mathematics buys the solver

**Three points suffice for unconditional counterexamples.** Consider an arbitrary chain of topologies on a common set. Build two expressions from one starting subset using closure, interior and complement. If one expression is not always contained in the other, some three-point space witnesses the failure. Three is necessary in general. In particular, closure of interior lies inside interior of closure of interior on every space of at most two points, and fails to do so on a specific three-point space.

The general setting has a substantial history. [Banakh and coauthors, Theorem 8.1](https://arxiv.org/pdf/1508.07703#page=12) separate distinct Kuratowski words using spaces with two comparable topologies. The number of topologies and the number of underlying points are different parameters. The result checked here concerns directed inclusion and the size of the carrier. I have not established publication priority.

**How the test works.** Push complements outside by swapping closure and interior. Opposite complement parities can be separated by constant membership. For two unsigned words compare their strongest closure and interior. For every positive threshold i, scan up to the first interior of strength at least i and record the strongest closure seen, using zero for none. Repeat from the other end. Inclusion holds precisely when the left word has at least as strong a maximum interior, no greater maximum closure and no greater records in either scan. If both have a final complement, reverse the comparison. Only changes in the threshold records need to be tested.

Lean proves sufficiency even for monotone idempotents on an arbitrary partially ordered set, with closures ordered upwards from the identity and interiors downwards. Each failed comparison has a topological witness. One shape has a point whose neighborhood acquires two fixed leaves at prescribed levels. The other has two points with independently activated directions of accessibility and one isolated point. Lean checks both the general criterion and the exact failing point in generated negative examples.

**Why it is safe to try only prefixes.** Write juxtaposition for composition with the rightmost operation applied first. Suppose the current bound is p(x) and a premise says u(x) ≤ v(y). A context c can lift that premise when p ≤ cu holds universally. Then the solver can continue from cv(y). The interpolation theorem gives a prefix r of p with r ≤ c and p ≤ ru. Using rv(y) gives at least as strong a bound for every later step. A word of length k therefore has at most k+1 prefixes to test per applicable premise, even if the set of potential contexts is unbounded.

The proof uses a second ordered system acting on sets of partial words. Its states allow deletion of trailing interiors. A closure can consume a trailing block with no stronger closure. An interior requires a sufficiently strong final interior, except at level zero. Reading a word from its own starting state can consume the entire word. Applying universal order to this particular machine and splitting the computation at the chosen context produces the interpolating prefix.

**Conditional search.** Premises now relate different variables and contain closure and interior operators, with no complement. For these inequalities the proof calculus is complete over the abstract ordered systems. The proof represents a term by the set of all terms from which it can be derived. Prefixing acts monotonically on these sets, so failure of derivability supplies a countermodel. With m+1 variables and levels up to n there is one with at most (m+1) × 2^(3n²+2n+2) elements. This is an upper bound, with no claim of optimality. A conditional refutation applies to this abstract class. It need not exhibit a topological counterexample satisfying the premises.

Exhaustion produces an independently checkable invariant. The start lies above a listed bound. Every eligible lifted premise takes each listed bound above another listed bound. The target lies above none of them. Lean proves that these facts preclude a derivation. A resource cutoff returns unknown. The small model cannot rule a branch out. Pruning requires a stronger retained or previously visited bound at the same variable.

## Trial design

A teacher generated 128 provable problems with three or four layers and two or three operator levels. Lean checked proofs in both orientations, 256 proofs and 896 premise applications. Each direction supplied 448 choices to a separate ranker. Linear, single-state and two-state workers used the same data and features. Both recurrent workers have width 16, six tied updates and two rounds of pooling across siblings. The two-state TRM-style variant makes two latent updates per answer update. An LDT-style domain check removes dominated candidates. A second fit reproduced every checkpoint byte.

The development set consists of 24 five-layer and 24 seven-layer problems with four and six operator levels respectively. There are six competing hypotheses per layer. Only teacher-solvable cases enter the panel. All policies see the same facts. They expand one state from each side, then follow their schedule. Backward search reverses inequalities and swaps closure with interior. The search joins two paths at a common variable when the forward bound is below the backward bound. Every join becomes a forward Lean proof with explicit premise indices and operator contexts.

Each expansion enumerates a state's applicable hypotheses and cuts. A proof of depth d needs at least d expansions because each premise crosses exactly one layer. The second budget permits d+2. These are search credits. Work per expansion varies. The comparison does not match wall time, tokens or accelerator compute.

| Policy | 5 layers / 24 | 7 layers / 24 | Minimum / 48 | Extra two / 48 | Total expansions through extra budget |
|---|---:|---:|---:|---:|---:|
| Input order | 18 | 11 | 29 | 43 | 319 |
| Analytic area | 23 | 17 | 40 | 46 | 300 |
| Linear | 20 | 20 | 40 | 47 | 298 |
| Single state | 21 | 21 | 42 | 48 | 295 |
| Two states | 21 | 18 | 39 | 47 | 300 |
| Two states without dominance pruning | 21 | 17 | 38 | 46 | 303 |
| Two states, continue forward | 21 | 20 | 41 | 43 | 300 |
| Two states, continue backward | 21 | 17 | 38 | 45 | 304 |
| Two states, expand smaller queue | 21 | 21 | 42 | 47 | 296 |
| Two states, 27B scheduler | 21 | 20 | 41 | 43 | 300 |

For the primary comparison the two-state workers beat the analytic rule on three problems and lost on four. The net change of −1 fell short of the planned improvement of four. FSI-01 returned **inconclusive** for one unsealed family. The single-state workers gained four and lost two against the analytic rule. That secondary result motivated the default dispatcher. It needs an independent evaluation. Among the single-state proofs, 206 of 288 premise applications used a nonempty context. The corresponding search examined 4,884 candidate branches and retained 568 through its full allowance.

The 27B scheduler saw a compact MCP summary of the top three candidates on each side and both queue sizes. It selected forward 48 times. All 48 paths and search logs matched fixed forward exactly. It spent 11,527 prompt and 96 generated tokens. Generation calls took 28.27 s, front queries 1.14 s and proof requests 1.71 s. These measurements exclude model startup and Lean verification. There is no evidence of useful adaptive scheduling here.

## Checks and boundaries

The standalone Lean file contains the supporting profile results, the order and interpolation results, the bounded model and invariant checks, and 24 examples. Its 44 printed dependency reports use only propext, Classical.choice and Quot.sound. The separately compiled training and evaluation batches have 256 and 317 axiom reports. The latter include every distinct successful route and all reference routes, with duplicates shared within each problem. Every emitted training and evaluation proof passed. A separate test compared all 24,336 ordered pairs of signed words of length at most three at two levels against direct finite evaluation.

The mathematical guarantee is about the formal statement given to Lean. The Python search and model are outside the trusted proof. The service returns Lean source for new requests. Those requests still require compilation. These tests measure neither natural-language translation nor success on independent mathematical research projects.
