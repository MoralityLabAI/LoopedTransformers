# LSA-02CSP: bounded certified proposal search (development draft)

Companion to LSA-02U and the [inference controller](lsa_inference_controller_v1.md). Retain A=(S,Phi,w,rho,g,sigma,pi), the retrofit record R and controller K=(Z,A_actions,nu,d,ell). New search layer is orthogonal to architecture identity; old hashes remain unchanged. See [LU01 scope audit](../research/loop_utility_01/PUBLICATION_SCOPE.md) and [LU02](../research/loop_utility_02/README.md).

## Certificate semantics

A task instance x has a fixed, versioned specification P_x(y) over explicit candidate certificates y. Its checker V_x(y) returns PASS, REJECT or UNKNOWN. Soundness means PASS implies P_x(y). Completeness for valid certificates is an additional assumption; a timeout or unsupported input is UNKNOWN. Specification completeness relative to intended requirements is a distinct obligation. Only the environment-owned checker can authorize a certificate. Search candidates remain inert data; a learned proposer never changes P_x or V_x.

Let H_t record the full history: instance and specification identities, active branch and snapshot, distinct prior proposals, authoritative verdicts, random-seed state and irrevocably spent resources. Let b_t be the remaining budget (a scalar for exact toy DP or a declared vector for native execution). Augment the controller with a search contract

    C_search = (P, V, Q, H, B, T)

where Q is the allowed finite proposal-action family, H the history/state interface, B the initial budgets and T terminal-status semantics. A proposal action includes its schedule/decoding or symbolic search and produces an inert candidate. Checker calls are separate charged actions. A rollback may restore hidden/KV state but never refunds spent resources or deletes historical verdicts.

Terminal outcomes distinguish CERTIFIED, UNRESOLVED, BUDGET_EXHAUSTED, and VERIFIER_UNAVAILABLE. A retained baseline diagnostic is not certified unless checked. Deduplication requires a stable definitive rejection for the same full instance/specification/checker identity; UNKNOWN does not justify a negative cache entry.

## Objective and observable information

For each policy d and budget b, define

    S_d(b) = Pr(first PASS before b)
    J_d = E[1_CERTIFIED - lambda C_d]

with C_d all actually incurred costs in declared units. Report Pareto curves rather than rely on one lambda. Count proposal generation, prefill/decode, all loop stages, coda, observation, checker time, rejected proposals, serialization and rollback. Include peak memory and time-to-certificate; failures are censored at the declared cap, not omitted. A direct solver producing a certificate is an admissible baseline and can be followed by the same independent checker.

For one fixed action family and common objective, let V_static be the best feature-free policy, V_Z the optimal policy with observation Z before its acquisition charge, and V_oracle a label-informed bound under the same action constraints and action costs. Define a normalized monitorability diagnostic when V_oracle>V_static:

    M_lambda(Z) = (V_Z - V_static - lambda C_Z)/(V_oracle - V_static).

C_Z is incremental observation cost not already counted in the action utilities. In practice replace V_Z with held-out realized value of a frozen learned policy and report it as such. No value when denominator is zero; negative values are valid. The exact finite empirical oracle is not a population bound. Cost and information timing must match: an offline oracle reading all candidate outcomes does not represent an online compute-saving policy.

## Finite search and cheap-check gate

If H is a sufficient finite state, every nonterminal action has positive integer cost c(a,H), and action kernels are specified, an exact finite budget Bellman recursion maximizes E[reward - cost penalty]. Absorption at a valid PASS, an exhausted budget or abstention is explicit. When H loses information needed for action transitions, its DP is a model approximation; history-complete DP is the reference.

For a fixed list of proposal actions with independent success probabilities p_i and deterministic positive costs c_i (including checking), if all can be attempted within budget and search ends at first PASS, a pairwise swap shows that decreasing p_i/c_i minimizes expected spent cost. Indeed i,j cost c_i+(1-p_i)c_j versus c_j+(1-p_j)c_i. This does not justify greedy ordering under correlated candidate successes, adaptive verifier state, shared prefixes, stochastic costs or a binding subset budget. Measure conditional novel repair and duplicate rates rather than assume independence.

The cheap-check condition is empirical: verify a supplied witness substantially faster than the strongest qualified construction baseline at relevant sizes. If a verifier computes the solution, include its direct solver as a baseline. Even polynomial verification and NP-complete search in worst case imply no per-instance economic advantage. Never infer recurrence utility from the existence of a checker.

Status: definitions and ordinary paper argument. No new Lean proof, native execution, timing or claim of superiority. Finite engineering tests are separately recorded in LU02.
