# EVALSA-15: intervention-closed semantic compactification

Status: executed finite exact reference, handwritten rank/cardinality arguments and four general Lean theorem sources. CI verifies the Lean build separately. No native neural checkpoint, paid teacher call, causal BPD claim or hardware speedup. Stacked on [EVALSA-14 #430](https://github.com/MoralityLabAI/LoopedTransformers/pull/430) at 0855728 (reference CI passed). Connects [EvalMath IC-01](https://github.com/MoralityLabAI/EvalMath/blob/main/research/interventional_compactification/RESEARCH.md), [EVALSA-13 #429](https://github.com/MoralityLabAI/LoopedTransformers/pull/429) and [RC-01](https://github.com/MoralityLabAI/Compactification-Theory/blob/main/research/recurrent_circuits_v1/THEORY.md). Standard linear algebra, controlled reachability and rank-nullity applied to a declared recurrent intervention interface.

## 1. Intervention domain and minimal local state

A finite time-unrolled binary-linear DAG has input x in F2^m and independent binary intervention amplitudes u in F2^k. A fixed list of injections identifies a site v and a nonzero vector J_vj in its raw state space. After the node's ordinary local and incoming contributions, add the indicated perturbations. Every combination of amplitudes is permitted, including simultaneous interventions. Sites, readouts, ownership, raw edges and positive clocks are fixed independent of inputs. The input and intervention tuple is a mathematical external variable; runtime each injection is supplied only at its declared site and only through its declared linear map. No undeclared decoder bypass. This is additive intervention, not arbitrary nonlinear edits, state-dependent donor replacement, adaptive action choices, or all possible BPD interventions. A donor replacement can be modeled only if its actual exogenous domain and maps satisfy this contract. Full reachability here means the finite declared time-expanded input domain, not an arbitrary infinite-horizon invariant manifold.

Forward composition gives z_v = F_v x + G_v u. Fix demand rows D_v. The image of D_v[F_v G_v] has exactly 2^r distinct values, where r = rank(D_v[F_v G_v]). Any exact fixed-length code retaining that demand with no other side information requires r bits, and basis coordinates attain it. Rank increment
    Delta = rank(D_v[F_v G_v]) - rank(D_v F_v)
satisfies 0 <= Delta <= min(k, rank(D_v)-rank(D_v F_v)). This follows from span inclusion and the bound on the increase caused by adding k columns. This is a fixed-demand result, not a claim of minimal globally distributed encoding or monotonicity of every resource in a heuristic compiler with changing representative rows. Timing preservation, decoder side information, costs of forming and injecting the disturbance, code descriptions and nonlinear approximations need separate contracts.

## 2. Compiler and commutation

Augment each node-local input matrix by the columns for its allowed injections, leaving all graph and output maps unchanged. Compute realized maps on the augmented domain. Backward demand construction chooses raw row representatives spanning the *realized* demands. Each edge factors on the reachable source domain, exactly as in EVALSA-14. If the raw predecessor is z and q=D z, require K q = D_next A z for every reachable z. Topological induction gives q_v = D_v z_v on the augmented domain, including combined shocks. Output coordinates similarly factor. This directly yields an intervention-preserving simulator for the declared finite schedule. A zero-width node can omit its own perturbation only if all demanded effects vanish after propagation. The complete raw state need not be recoverable. Independent interpreter takes ordinary inputs and explicit intervention amplitudes and adds perturbations at the declared sites; compiled execution receives the augmented tuple solely via the node-local matrices. Counterfactual replay also applies disturbances in the original ordinary-only compiler by projecting each injection into its existing registers (pruned nodes do not receive them). Failures quantify that particular reuse policy, not an impossibility result for every architecture of equal width.

## 3. Global rewrite and counterfactual failure rank

Compare two fixed linear input/output maps A x + B u and A' x + B' u. Ordinary equivalence is A=A'; full declared intervention equivalence iff A=A' and B=B'. Proof set x=0 or u=0; converse by addition. For ordinarily equivalent programs and uniform independent shock amplitudes, let d=rank(B-B'). Outputs disagree iff (B-B')u != 0, with exact probability
    P(disagree) = 1 - 2^(-d).
This follows from rank-nullity and is independent of x. Zero-disturbance equivalence cannot establish this guarantee. Nonuniform or correlated perturbations require measuring their actual distribution; arbitrary pointwise interventions still require the specified map equality. A different reduced architecture must expose the same intervention ports with the same semantics or explicitly specify a transport. Removing a node's computation does not authorize deleting its externally visible intervention effect.

For small graphs enumerate all edge deletion masks, preserving node-local matrices (including interventions), readout maps and available sites. Select the minimum retained raw edge count among ordinary-equivalent masks and among intervention-equivalent masks separately, ties lowest numerical mask. Since feasible sets nest and the objective is fixed, the causal optimum cannot have fewer raw edges. This does not claim optimum wire bits, state width, clock latency or global optimum over arbitrary graph rewrites. Independently compare predicted mismatch counts with explicit original-vs-deleted outputs for every shock amplitude at x=0, and replay every augmented input through the compiled causal optimum.

## 4. Executed reference

183 graphs (180 deterministic generated 3..6-node DAGs plus three explicit controls), each with 1..3 declared perturbation coordinates. 13232 complete input/shock assignments, 118912 node projection checks, 5070 compiler rank checks. Fixed arbitrary-state demand matrices: 818 rank expansion checks, 818 independent distinct-image counts; 106 nodes increase rank, total additional fixed-demand bits 107, maximum per node 2. These counts pool finite fixtures; not independent statistical observations.

| Aggregate symbolic resource | Ordinary reachable | Intervention reachable | Arbitrary raw-state demand |
|---|---:|---:|---:|
| Wire bits | 426 | 574 | 647 |
| Static register bits | 620 | 785 | 871 |
| Completion ticks | 700 | 825 | 885 |

Ordinary-only compiler with projected shock injection fails on 71/183 graphs, 2176/11574 nonzero-shock assignments. Augmented and arbitrary-state compilers reproduce every declared output.

Global deletion: 63 cases, 1828 masks, 444 ordinary-equivalent masks, 360 intervention-equivalent masks, 84 ordinary-equivalent masks that fail at least one declared intervention. 444 exact discrepancy-rank checks against 3542 explicit shock assignments, 4464 full selected causal deletion replays. Sum of minimum raw edges across matched search cases 107 ordinary vs 129 causal; 11 graphs require strictly more edges, 11 canonical ordinary optima fail at least one shock. No neural/hardware inference.

Constructed controls:
* Diamond x+x+y=y ordinarily; independent branch shocks add u1+u2. The source shock on x cancels. Ordinary optimum removes every edge; preserving both branch intervention effects requires two outgoing edges. Under independent uniform shock bits, ordinary-optimum mismatch 1/2. The original inbound pair can still be jointly removed.
* Correlated coordinates [x,x] collapse to one demand bit ordinarily. A coordinate-specific perturbation breaks the alias and requires two exact bits.
* Dead intervention flips a coordinate that never reaches the demanded output; ordinary compression remains sufficient.

## 5. Formal boundary

InterventionFormal.lean proves ordinary and shock map equivalence, discrepancy independence, restriction to a smaller intervention interface, and the general DAG projection invariant using compatibility only on reachable predecessor states. The input type of the abstract invariant is arbitrary and can include interventions. Fixed-domain rank/cardinality and probability formula are handwritten here, tested in finite cases; earlier EVALSA-12 provides an independent-coordinate cut lower bound. Lean does not certify the JS parser, rank computation, timing model, global search or trained-model causal validity. The exact kernel receipt comes from the pinned CI job. No sorry/native reduction axiom permitted.

## 6. Native handoff

For a frozen TRM/HRM/BPD actor, declare intervention sites, donor pool, attainable perturbation directions, context and clock, future readouts, and target causal effects. Learn a candidate compressed representation on train roots; compare ordinary outputs AND paired intervention effects on independent roots with shams and norm-matched controls, including off-manifold damage tests. Use independent verifier results and full state trace to separate task success, effect preservation and explanation. If using a real-valued local Jacobian, rank is metric/tolerance dependent and cannot establish an exact binary width or uniform nonlinear preservation. Charge intervention acquisition and execution, stored tensors, decoding, communication and replay time. Measure false merges under the actual intervention distribution and compute a finite-horizon residual bound only with justified uniform assumptions. Record newly required causal dimensions and their associated resource costs separately.

Run from repo root: node research/evalsa15/run.mjs --check (Node >=20). CLI --compile spec.json program.json and --delete spec.json, where spec={graph,shocks:[{node,vector}]} in the EVALSA-14 graph grammar. Input and raw row masks index bits least-significant first. Inputs <=6, augmented coordinates <=9, nodes <=8, edges <=12. All discrete assertions exact; no external dependencies.
