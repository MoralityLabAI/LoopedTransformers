# EVALSA-14: reachable semantic compactification and weighted cache/recomputation

Status: handwritten finite theorems and executed exact reference; no native neural checkpoint, measured hardware cost, or new Lean proof. Stacked on [EVALSA-13 #429](https://github.com/MoralityLabAI/LoopedTransformers/pull/429) at ba996f8 (both reference and five abstract Lean theorems passed in [run 46270337109](https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/46270337109)). Related [Compactification-Theory RC-01](https://github.com/MoralityLabAI/Compactification-Theory/blob/main/research/recurrent_circuits_v1/THEORY.md), [EvalMath IRC-02](https://github.com/MoralityLabAI/EvalMath/blob/main/paper/interface_relative_compactification.md), [EVALSA-12 #428](https://github.com/MoralityLabAI/LoopedTransformers/pull/428). Uses standard linear algebra, backward demand analysis and weighted black pebbling; no claim of priority. All quantities refer to the explicitly declared finite interface.

## 1. Reachable demand quotient

Fix a topologically numbered binary linear DAG. Inputs x range over the entire F2^m. Raw state z_v = L_v x + sum_{u->v} A_vu z_u. Compute F_v = L_v + sum A_vu F_u in forward topological order, so z_v=F_v x. All maps, input access, clocks and output maps are fixed independently of x. Demand rows R on raw v yield R F_v x. Two inputs have equal demanded observations iff their difference is in ker(R F_v). Rank-nullity: the exact number of distinct demanded values is 2^rank(R F_v). A basis of the realized rows gives an optimal fixed-length code for preserving those particular demands on reachable states, including for arbitrary nonlinear exact encoders without bypass. This is a local information statement, not a globally optimal distributed protocol. Different input distributions or interventions can change reachable states; for a larger intervention domain one must recompute the quotient or revert to the arbitrary-state EVALSA-13 contract.

Reverse topological pass: choose representative raw rows D_v from requested output rows and demanded outgoing edge rows, with independent realized rows D_v F_v spanning the corresponding realized request rows. For edge u->v define N_vu=D_v A_vu. Pick representative rows M_vu whose images M_vu F_u form a basis of N_vu F_u. Find E and R with
    E D_u F_u = M_vu F_u
    R M_vu F_u = D_v A_vu F_u.
They exist by the construction and ordinary span inclusion; note equality on the reachable image rather than all possible raw states. Execute
    q_v = D_v L_v x + sum R E q_u.
Inductively q_u=D_u F_u x, hence q_v=D_v F_v x. Every output row factors through D_v F_v by construction. A zero-dimensional demand and all zero-width edges can be removed. This method is exact for the declared input/output functions; it need not preserve arbitrary node interventions, intermediate raw state or external timing side channels. Each local retained/edge code has minimum width for its *specified* realized demands, not across alternative demand choices or correlated side information at a consumer. Choosing representatives or pruning paths can change downstream needs; no general monotone resource guarantee for every component relative to arbitrary-state compilation is asserted. Matrix/codebook descriptions and input access cost are separate.

## 2. Globally equivalent subgraph search

For a graph g and fixed output readouts, the tuple of matrices O_v F_v is its complete linear input/output signature. Two graphs in this grammar compute identical outputs for all x iff these signatures agree: the standard input basis vectors determine a linear map. A mask of deleted edges retains original node local maps, output maps and remaining edge matrices (no new connections). Enumerate all 2^|E| masks, keep exactly those with original signature, and apply the fixed reachable compiler to each retained graph. Choose minimum cost wire + state + 2*ticks; ties choose fewer retained raw edges. This certifies the optimum over edge subsets followed by this canonical compiler only. It is not an optimum over arbitrary rewrites, row-basis choices, additional access, nonlinear circuits or joint network coding. Independent exhaustive raw/compiled truth-table replay verifies the selected subgraph against the original graph. Greedy baseline deletes one edge at a time when the original signature survives and score does not increase. Such deletion cannot traverse an intermediate nonequivalent graph, so simultaneous cancellation can defeat it.

Controls:
* Zero diamond: two copies of x arrive at root and cancel. EVALSA-13 arbitrary-state demand uses 4 bits; reachable compiler removes every node and edge, since output is constant zero.
* Nonzero diamond: root additionally owns independent y. Reachable compilation retains two canceling paths carrying x, because each edge's individual contribution is nonzero. Deleting both paths yields output y with no wire traffic. Single-edge greedy cannot do so. This separates local reachable compression from global equivalence.
* Correlated coordinates: two raw coordinates contain identical bits. Reachable projection eliminates a redundant dimension while preserving both requested outputs.

## 3. Executed semantic receipt

243 graphs (240 deterministic generated 3..6-node DAGs plus three controls); every input assignment replayed for both arbitrary-state and reachable compilers. 3646 distinct graph/input cases, 32480 projection assertions across both compilers, 4498 independent Gaussian rank vs direct span checks. Clocks inherited from EVALSA-13 (fixed periods/phases, earliest positive allowed tick after active dependencies; no bandwidth contention). Constructed totals:

| Resource | Arbitrary-state demand | Reachable demand |
|---|---:|---:|
| Wire bits | 966 | 664 |
| Static register bits | 1279 | 946 |
| Completion ticks summed across graphs | 1146 | 981 |

Strict wire improvement 99, strict register improvement 114, strict scalar improvement 114, constant-output complete elimination 30. Exact deletion subset search on 63 cases, 1746 edge masks, 470 equivalent; 1018 selected input replays. Mean/summed tariff comparison (same cases): canonical reachable cost 852, single-edge greedy 852, exact subset optimum 782. Strict improvement over canonical in 7 and over greedy in 7. No neural/hardware inference from these synthetic costs.

## 4. Exact cache/recomputation scheduling

Separately fix a DAG of indivisible node values, positive integer widths w_i and compute costs c_i, predecessor sets P_i, and a required simultaneously resident output set G. Inputs available to each source under the declared source interface. Model is sequential, pure deterministic replay, with no original multirate clock constraints, no spills, no in-place overwrite, no partial encodings or fusion. A resident set S has size cost sum w_i. Evict any resident at zero cost; compute missing i only if P_i subset S and S union {i} fits budget B (result and operands coexist during computation), at cost c_i. Intermediate register values are identical on every recompute; input/weight descriptions, working buffers, communication and wall time excluded. Exact optimum is shortest path on 2^n resident subsets from empty to any S containing G. Any legal schedule induces a path of equal cost; each path gives a legal schedule. Nonnegative arc costs justify Dijkstra, including zero-cost evictions. Compare independent Bellman-Ford-style synchronous relaxation over all states, and one-shot recursion on (S,ever computed) forbidding repeated compute. In that recurrence every move either increases ever or removes a resident, so it terminates. A shortest path can be simple even with zero-cost cycles. More memory weakly decreases optimal cost; with unlimited storage, computing the ancestor closure of G once is optimal for this fixed grammar. A weighted recomputation plan may be cheaper than one-shot only if one-shot uses optional work; in this fixed pure DAG, any feasible one-shot schedule for the required closure attains the unrestricted compute lower bound. The main gain is feasibility at lower memory.

Witness: widths [2,1,3,1,1], dependencies A->B->C->D->E plus A->E, unit costs. Budget 4: compute A,B, drop A, compute C, drop B, compute D, drop C, recompute A, compute E while A and D resident. Peak 4, cost 6. Any one-shot plan must retain A through C and simultaneously hold B and C during its computation, requiring 6 bits; no one-shot plan fits B=4 or 5. This is a fixed DAG pebbling result, not a physical memory benchmark.

## 5. Executed scheduling receipt

49 weighted DAGs (48 deterministic 4..7-node chain-plus-shortcut graphs and the witness), budgets every integer 1..sum widths: 524 cases, 166 feasible with recomputation, 150 feasible one-shot, 16 feasible only with recomputation. All Dijkstra costs agree with independent synchronous relaxation; 9444 settled states and 3992 relaxation rounds. All returned schedules independently replayed. 475 monotonic budget checks and 49 unlimited-budget checks. Full reports include the witness schedules and resource curves. Fixed pure-node replay differs from cache hits in real autoregressive models where hidden state, RNG, context or parameter updates can invalidate reuse.

## 6. Native handoff and proof targets

Integrate into the LSA time-unrolled fixed schedule only when native ops are pure under the declared state and randomness contract. Build an intervention-relative reachable subspace (or certified approximation) rather than silently dropping dark-fiber directions. Compare retained-coordinate supervision vs full states and replay under held-out inputs/interventions. For memory scheduling, price actual kernel time, tensor residency, KV memory, transfers, recompute and checkpointing separately; include clocks and hardware constraints in a new solver. Never interpret exact bit widths as float activation memory.

Formalization targets: (a) linear map equality via input basis; (b) quotient dimension under image restriction; (c) DAG invariant under equality of composed maps on input domain; (d) path/schedule bijection for weighted residency; (e) explicit recomputation witness. This release is handwritten plus finite checked fixtures; no new kernel proof is claimed.

Run from root: node research/evalsa14/run.mjs --check (Node >=20). CLI --compile graph.json program.json, --delete graph.json result.json (max 12 edges), --pebble spec.json budget (widths,preds,costs,goal as bit masks for preds and goal). All integer arithmetic exact within declared small bounds, no paid calls.
