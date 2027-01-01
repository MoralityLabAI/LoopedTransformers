# LSA-02: A typed calculus of blocks, recursions, and lattices

**Status:** mathematical framework and finite combinatorial checks, 2026-11-23. This extends [Loop Schedule Algebra v0](../reports/looped_transformer_algebra_v0.md); it leaves the earlier measurements, sealed evaluations and their conclusions unchanged. The propositions below are ordinary mathematical arguments. Python tests check representative finite instances. There is no Lean kernel proof of this document and no new neural-performance result.

## 1. Existing mathematical pieces and the missing connection

The repository already describes a recurrent architecture as
\[
A=(S,\Phi,w,\rho,g,\sigma,\pi),
\]
where the registers \(S\), physical blocks \(\Phi\), schedule word \(w\), residual rule \(\rho\), gradient visibility \(g\), loss sites \(\sigma\), and carry rule \(\pi\) are separate architectural choices. See [`lsa/schedule.py`](../lsa/schedule.py), [`lsa/instances.py`](../lsa/instances.py), [`lsa/gradient_policy.py`](../lsa/gradient_policy.py) and [`lsa/topology.py`](../lsa/topology.py).

The extension separates three distinct mathematical structures:

1. **Neural computation** is typed operator composition over explicit registers.
2. **Parameter identity** is a lattice of equivalence relations among compatible block visits, or a more general parameter-incidence hypergraph.
3. **Certified knowledge** is a separate lattice of candidate states, whose refinement requires an authority-checked membrane.

An architecture also has an ordered *dispatch word*, a directed dependency graph, clocks, and resource constraints. The words themselves generally form a free monoid, **not** a lattice. This distinction matters for architecture generation: more sharing, more visits, and stronger deduction are three different operations.

### Source-grounded block taxonomy

| Family | Maps and registers | Sharing / clock | Repository implementation or contract |
| --- | --- | --- | --- |
| Standard decoder block | causal attention and MLP act on the residual stream | tied, untied, or schedule-word dispatch | [`research_gym/neural/looped_decoder.py`](../research_gym/neural/looped_decoder.py) |
| Typed graph-attention block | graph nodes and typed incidence edges | tied message-passing steps | [`research/lean_cgrt_hrm400/HRM_CGRT_ARCHITECTURE.md`](../research/lean_cgrt_hrm400/HRM_CGRT_ARCHITECTURE.md) |
| Fast/slow slot block | fast node state, slow memory slots, cross-attention | nested \(T\)-step fast and \(k\)-step slow clocks | [`HRM_CGRT_ARCHITECTURE.md`](../research/lean_cgrt_hrm400/HRM_CGRT_ARCHITECTURE.md) |
| Two-state recursive TRM | \(y,z\) states, repeated latent updates and answer updates | nested recursions, selectable gradient path | [`lcgrt/tactic_lm.py`](../research/lean_cgrt_hrm400/lcgrt/tactic_lm.py) |
| Gated prior-pass message block | current stream plus earlier-pass block messages | tied core, gated cross-pass transport | [`PPT_PLAN_B`](../research/lean_cgrt_hrm400/PPT_PLAN_B_INKLING_BLOCK_MESSAGE_MEMORY.md) |
| Plastic adapter / fast weights | learned core plus episode-updated small parameters | overlapping shared and private parameter sets | [`PPT_PLAN_A`](../research/lean_cgrt_hrm400/PPT_PLAN_A_DRAM_PLASTIC_PROOF_TRANSFORMER.md) |
| Proposer GRU | latent recurrent proposal state | one tied GRU applied repeatedly | [`research_gym/neural/trm.py`](../research_gym/neural/trm.py) |
| LDT candidate membrane | set-valued public state with exact meet/refinement | deterministic symbolic transition | [`research_gym/core/hybrid.py`](../research_gym/core/hybrid.py) |
| Interval / box deduction | product of integer intervals | parameter-free meet and join | [`research_gym/core/lattice.py`](../research_gym/core/lattice.py) |
| Hierarchical module flow | fast manager, slow manager, module-owned states, typed receipts | event-driven scheduling across module graph | [`docs/hrm_conductor_architecture.md`](hrm_conductor_architecture.md) |
| Controller-mesh/sheaf | typed local controller outputs with restrictions and compatibility maps | directed port graph, spectral Laplacian | [`docs/controller_mesh_sheaf_forward.md`](controller_mesh_sheaf_forward.md) |

These are *axes of composition*, not mutually exclusive model species. A typed graph-attention block can be recurrent, have cross-pass memory, and sit behind a lattice membrane.

## 2. Typed state and block semantics

Let \(S\) be a finite collection of registers. Register \(s\) has type \(X_s\), and the full state is \(X=\prod_{s\in S}X_s\). A block \(b\) has a declared read set \(R_b\), write set \(W_b\), and parameter schema \(T_b\). For a fixed parameter value \(\theta_b\), its typed local map lifts to a total-state map
\[
U_{b,\theta_b}:X\to X
\]
that preserves registers outside \(W_b\). This includes graph operators, attention blocks, slot updates, learned gates, and deterministic membrane operators provided that their registers and authority are declared. An input re-injection is an explicit read of the fixed input register rather than an invisible extra edge.

For visits \(w=(b_1,\ldots,b_L)\), define
\[
\llbracket w\rrbracket_\theta
=U_{b_L,\theta_L}\circ\cdots\circ U_{b_1,\theta_1}.
\]
Concatenation corresponds to function composition in execution order. The empty word is the identity; integer powers give repeated execution. The existing `lsa.schedule.Word` already supports concatenation and powers.

A *block* is a local typed function; a *layer* is an execution stage or collection of such functions; a *visit* is one application of a physical block; a *recursion* is a schedule containing repeat visits or coupled state updates. Consequently, counting layers, unique weights, and forward visits yields different quantities.

For multiple clocks, include all fast, slow, slot, and input registers in \(X\). For example,
\[
f_{t+1}=F_\theta(f_t,s_t,x),\qquad
s_{t+1}=
\begin{cases}
G_\phi(s_t,f_{t+1},x),& t+1\equiv0\pmod k,\\
s_t,&\text{otherwise}.
\end{cases}
\]
One *macro-update* is the composition of \(k\) fast ticks and the scheduled slow update. Claims about one-clock convergence or fixed points must apply to this combined map or to a justified invariant subsystem.

An input-dependent stopping policy turns the schedule into a state-dependent program. That policy belongs in the architecture record with its exit decision and consumed budget.

## 3. The parameter-sharing partition lattice

Fix \(L\) visit positions with compatible parameter schemas. A sharing pattern \(P\) partitions \(\{0,\ldots,L-1\}\) into groups that use the **same physical parameter object**. Two names for the same partition have the same identity under first-appearance canonicalization.

Define \(P\preceq Q\) when \(P\) *refines* \(Q\): every tied class of \(P\) is contained in a tied class of \(Q\). The untied pattern is the bottom (finest) element; a fully tied pattern is the top element when all visits have compatible schemas. Higher in this order means fewer independent blocks, not greater reasoning power.

**Proposition P1 (sharing lattice).** For fixed visit positions and a fixed compatibility schema, the allowed sharing partitions form a finite lattice. Its meet \(P\wedge Q\) is the set of nonempty intersections of classes. Its join \(P\vee Q\) consists of the equivalence classes of the transitive closure of the union of the two tie relations.

*Proof.* Intersections produce the greatest relation contained in both equivalence relations. The smallest equivalence relation containing both is obtained by transitive closure, giving the least upper bound. Reflexivity, symmetry and transitivity establish valid partitions. When visits only tie within an identical parameter schema, each union edge and thus each closure path stays in one schema, so both operations preserve compatibility. \(\square\)

The partition lattice is generally **non-distributive**. A finite four-visit counterexample is checked in [`tests/test_lsa_partition_lattice.py`](../tests/test_lsa_partition_lattice.py). This rules out treating tied and untied designs as independent Boolean switches.

The new [`lsa/partition_lattice.py`](../lsa/partition_lattice.py) implements canonicalization, refinement, meet, join, schema validation, independent-block counts, tie-pair distance, and exhaustive small-\(L\) enumeration. It can be used alongside `ScheduleTopology.macro_word` without changing existing architecture hashes or experiment registries.

**Extension to adapters.** A partition alone describes one parameter identity per visit. A shared recurrent core with visit-specific LoRA adapters uses several parameter objects per visit. Model this by a bipartite incidence relation
\[
I\subseteq\{\text{visits}\}\times\{\text{parameter objects}\}.
\]
The partition lattice is a special case in which each visit has one primary block identity. Parameter incidence captures shared cores, untied routers, gated message banks, and episodic plasticity. It will require a separate serialization and identity gate before use in a frozen experimental campaign.

## 4. Ordered schedules and a composition obstruction

A schedule \(w\) is an ordered word of visits. There is no canonical join or meet for two arbitrary words that preserves their execution semantics. In particular, changing visit order while holding the parameter partition fixed can change the computed function.

**Proposition P2 (residual block commutator).** Let
\[
A_\varepsilon(x)=x+\varepsilon f(x),\qquad
B_\varepsilon(x)=x+\varepsilon g(x).
\]
Their exact order gap is
\[
B_\varepsilon(A_\varepsilon(x))-A_\varepsilon(B_\varepsilon(x))
=\varepsilon[g(x+\varepsilon f(x))-g(x)-f(x+\varepsilon g(x))+f(x)].
\]
For twice continuously differentiable \(f,g\), on a bounded neighborhood where the derivatives are bounded, this becomes
\[
\varepsilon^2(Dg(x)f(x)-Df(x)g(x))+O(\varepsilon^3).
\]

*Proof.* Substitute the two residual definitions, cancel the common \(x+\varepsilon f(x)+\varepsilon g(x)\) terms, and Taylor-expand the remaining increments. \(\square\)

The leading term is the familiar vector-field bracket with the stated orientation. It suggests a **schedule-order sensitivity descriptor**: estimate commutator norms on calibration states for selected adjacent block pairs, while controlling residual scale and block type. An elevated commutator norm establishes order sensitivity at those states, not better task performance.

A simple exact witness is \(A(x)=x+1\), \(B(x)=2x\), with \(x=1\). Executing \(A\) then \(B\) yields \(4\); executing \(B\) then \(A\) yields \(3\). Both architectures use the same two physical parameter blocks.

For a fixed typed node set, the *set of allowed computational edges* is a Boolean lattice under inclusion. Restricting the graph to a compute or memory budget can destroy closure under union, so the budget-feasible architectures may form only a partially ordered set. This prevents architecture search from silently assuming that every pair of feasible models has a feasible join.

## 5. Certified candidate lattices

For finite candidate domains \(D_s\), the public evidence state belongs to
\[
\mathcal L=\prod_{s\in K}\mathcal P(D_s),
\qquad a\preceq b\iff a_s\subseteq b_s\text{ for all }s.
\]
Meet is coordinatewise intersection, join is coordinatewise union, and bottom is represented by an empty candidate set in at least one required slot. This is the semantics of [`CandidateState`](../research_gym/core/hybrid.py); [`Box`](../research_gym/core/lattice.py) uses interval-hull join, which is a different abstraction domain.

A neural proposal \(q_t\) passes a membrane that checks its type, current constraints, provenance, and any required environment-owned verifier. An accepted hard refinement has the form
\[
a_{t+1}=a_t\wedge q_t.
\]

**Proposition P3 (finite descent).** Suppose the candidate domains are finite and every accepted *strict* update is an intersection. There can be at most \(\sum_s|a_{0,s}|\) strict decreases along a run.

*Proof.* Use the integer potential \(V(a)=\sum_s|a_s|\). A strict refinement removes at least one candidate, so \(V\) drops by at least one. It is nonnegative. \(\square\)

**Proposition P4 (conditional truth retention).** If the correct assignment \(x^\star\) is in \(a_t\), and the verifier establishes \(x^\star_s\in q_{t,s}\) for every slot under refinement, then \(x^\star\in a_t\wedge q_t\).

This follows from the definition of intersection. A model-generated provenance label does not establish the premise. The existing [hybrid contract](hybrid_contract.md) distinguishes claimed and verified soundness, guards bottom, and keeps uncertain proposals soft by default.

For **fixed, independently verified** \(q_1,q_2\), the terminal candidate meet is order independent:
\[
(a\wedge q_1)\wedge q_2=(a\wedge q_2)\wedge q_1.
\]
This identity concerns the final set. When proposals depend on the intermediate state, or when bottom rejection/abstention changes control flow, the executions may differ even when a mathematical meet is commutative.

## 6. Recurrent dynamics and dependency topology

**Proposition P5 (conditional convergence).** If an autonomous full-step operator \(T:X\to X\) maps a complete metric space to itself and is globally \(c\)-Lipschitz for \(0\le c<1\), then it has a unique fixed point and
\[
d(T^t(x),x^\star)\le c^t d(x,x^\star),\qquad
d(T^t(x),x^\star)\le \frac{c}{1-c}d(T^t(x),T^{t-1}(x)).
\]
This is the Banach contraction theorem plus a geometric tail bound. It applies to a tied block or a full multi-clock macro-update under the stated conditions. Standard residual attention blocks with arbitrary weights need not satisfy contraction. The existing LSA measured gradient alignment exponent \(\gamma\) is not a contraction certificate.

**Proposition P6 (causal-cone composition).** Let \(R_b\) be the dependency relation of a block visit, including identity dependencies for carried registers. The dependency relation of the composed architecture lies within the relational composition
\[
R_{w_L}\circ\cdots\circ R_{w_1}.
\]
This follows by induction over visits, since each output reads only its declared incoming registers. The bound concerns *possible influence* for fixed graph and weights; it does not certify that every dependency is causally used.

In the TypedLoop graph cell examined in [AF-17](research/AF17_RECEPTIVE_FIELD.md), each complete update crosses the bipartite atom-rule incidence graph twice. Thus a goal-only readout after \(L\) updates cannot depend on atom features outside incidence distance \(2L\). This is a concrete instantiation of the dependency theorem.

**Coordinate transport.** A change of basis \(G_i\) on state register \(i\) transports an operator to \(G_{\mathrm{out}}\circ U_b\circ G_{\mathrm{in}}^{-1}\). Along a composable closed path, the intervening coordinate changes telescope. Learned transports that fail to close define a measurable cycle discrepancy or holonomy diagnostic, subject to exact register and gauge definitions. The controller-mesh and RSI review documents already use related geometric tools. A measured cycle discrepancy is a diagnostic of transport compatibility and does not by itself give a behavioral or safety certificate.

## 7. Architecture identity and permitted transformations

Two architecture records should be considered identical only relative to an explicit declared equivalence:

| Operation | Mathematical status | Implication for comparisons |
| --- | --- | --- |
| Rename physical module labels consistently | structural isomorphism | canonicalize labels |
| Regroup parentheses in sequential composition | exact associativity | same visits and state interfaces |
| Swap adjacent blocks | conditional equivalence only when they commute on the relevant states | requires an order test |
| Tie two compatible parameter sets | moves upward in sharing partition lattice | usually changes function family and optimizer coupling |
| Split a tied class | moves downward in sharing partition lattice | increases independent parameters |
| Add a visit to the schedule | changes operator composition, cost and reachable causal cone | match visit/FLOP budget |
| Change truncation or detach mask | same forward map at fixed weights; different training gradient | match gradient policy |
| Add a certified meet | decreases public candidates | requires environment authority |
| Add a heuristic proposal | changes soft state or search policy | retains provenance type |
| Add a new port, memory or slow clock | changes the typed state-transition graph | record its data dependence and cost |

The resource vector should retain at least \((P_{\rm unique},P_{\rm applied},\text{FLOPs},\text{activation bytes},\text{state bytes},\text{verifier calls},\text{latency})\). There is no unconditional scalar order of "more powerful" architectures across these budgets. The existing [LSAD v1 protocol](loop_schedule_architecture_discovery_v1.md) already matches several of these axes in its finite search grammar.

## 8. Mathematical questions worth testing next

**LSA-02A, combinatorial gate.** Exhaust all sharing partitions through four visits. Verify canonical renaming, partition lattice universal properties, associativity, non-distributivity and type safety. This is implemented in [`tests/test_lsa_partition_lattice.py`](../tests/test_lsa_partition_lattice.py); no GPU is required.

**LSA-02B, order geometry.** On a *competent* pretrained or task-trained recurrent checkpoint, compare schedule permutations with fixed blocks, visit count, parameter identity, gradient policy and forward compute. Estimate commutator norm and task outcomes on independent graph/proof roots. Preregister matched control/sham variance and an outcome effect size using the repo's [FSI gate](evalmath_finite_sample_gate.md). The existing LSAD v1 chance-level training cells cannot establish this relation.

**LSA-02C, clock stability.** Measure a Jacobian norm or certified local Lipschitz upper bound for the full \(k\)-tick HRM macro-operator. Contrast with loop-count extension and stopping behavior, tracking input re-injection and normalization explicitly. A measured local derivative below one is local evidence; global fixed-point claims need a uniform bound on an invariant set.

**LSA-02D, information preservation.** Instrument candidate-set descent and truth retention on exact Horn and native Lean transitions. Separate hard environment-certified meets, model-only guidance and deliberate forged provenance. Use certified proof completion and exact mechanics as endpoints.

**LSA-02E, partial sharing.** Add an incidence-hypergraph record for shared core + per-visit adapters + gated pass memory. Check uniqueness and FLOP accounting against actual PyTorch parameter aliases before introducing it into the architecture planner. Keep old canonical hashes unchanged.

## 9. Prior art and evidence boundaries

The mathematical ingredients here have established antecedents: [abstract interpretation and lattice fixed points (Cousot & Cousot, 1977)](https://pcousot.github.io/publications.html); [Universal Transformers (Dehghani et al., 2018)](https://arxiv.org/abs/1807.03819); [Deep Equilibrium Models (Bai, Kolter & Koltun, 2019)](https://arxiv.org/abs/1909.01377); and [Lattice Deduction Transformers (Davis et al., 2026)](https://arxiv.org/abs/2605.08605). We are organizing these tools for the repo's mixed recurrent and certified architectures, without asserting a new general theorem about transformer expressivity.

A new architecture will need evidence of meaningful task improvement over matched controls, independent task roots, and a separate causal intervention for its proposed mechanism. The [PPT residual transfer at the pinned research commit](https://github.com/MoralityLabAI/LoopedTransformers/blob/3df3d5efaff77686bcc46190fe01c05dd053da2b/research/lean_cgrt_hrm400/PPT_RESIDUAL_TRANSFER.md) provides a scoped positive example on directed proof residuals; the negative LSAD and AF results constrain how far the present structural theory can be interpreted.

## FERN architecture addendum (2026-12-15)

[LSA-FERN-01](../research/lsa_fern_01/README.md) instantiates the existing seven-coordinate calculus with fixed first-pass evidence, anchored recurrence, measure-balanced dual-bank attention, explicit clock/observer semantics and separate full-sequence versus incremental-decode resource ledgers. The source audit and mathematical reference checks do not change existing architecture identities or sealed results. See its [agent gauntlet](../research/lsa_fern_01/GAUNTLET.md).

## December 2026 addendum — recurrent-depth reference schedules and execution semantics

**Status:** source-grounded notation addendum, 2026-12-23. This is not an implementation, an experimental result, or an amendment to any frozen registry or canonical architecture hash. The full text of Maarten Grootendorst's [visual guide](https://newsletter.maartengrootendorst.com/p/a-visual-guide-v-looped-transformers) was not available during this audit; architectural facts below are from model providers and their cards.

| Reference | LSA schedule (decoder/text backbone) | Physical blocks | Executed visits | Evidence and availability |
| --- | --- | ---: | ---: | --- |
| Inkling 2 Mini | `P6 R12^3 C6` | 24 | 48 | [Model card](https://thinkingmachines.ai/model-card/inkling-2-mini/); open weights, sparse MoE; 26.4B physical parameters. Reported active count includes repeated applications (3.4B for one pass, 5.4B for three). |
| GLM-5.4 | `P[p] R28^2 C[c]` | p+28+c | p+56+c | [Provider documentation](https://docs.z.ai/guides/llm/glm-5.4) and [announcement](https://z.ai/blog/glm-5.4). 754B parameters per the [new official checkpoint listing](https://huggingface.co/zai-org/GLM-5.4/tree/main) (780 GB repository, 282 safetensors shards; initial revision `cd20088` observed on 2026-12-23). Shell split not established from the accessible configuration excerpt. Published weights under a custom [license](https://huggingface.co/zai-org/GLM-5.4/blob/main/LICENSE), not assumed OSI-open-source; tensor integrity was not independently tested. |
| Qwen3.5-4B, stock text backbone | `P4 A8 B8 M4 C8` (labeling of original visit order, not new modules) | 32 | 32 | [Pinned config](https://huggingface.co/Qwen/Qwen3.5-4B/blob/c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97/config.json); hybrid attention, not recurrent depth. |
| Gimme precursor, proposed control | `P4 A8^4 B8^2 M4^2 C8` | 32 | 68 | Proposed flat schedule only; not a qualified checkpoint. |
| Gimme precursor, proposed nested | `P4 ((A8)^2 B8 M4)^2 C8` | 32 | 68 | Proposed nesting; not a result. See [Bet research note](https://github.com/MoralityLabAI/DataGoblin/blob/a0a78257d4ee41b3e0b8d55114c2f6358c2a6ae8/Bet/NESTED_LSA_BPD_TOURNAMENT.md). |

The two proposed 68-visit words each contain 32 A visits, 16 B visits, 8 M visits, 4 P visits and 8 C visits; their order differs. Matching visit count is not sufficient to establish equal realized FLOPs or memory traffic. Likewise, the 32-block Qwen example is not a parameter-count model of the native Gimme geometry.

### Display annotations, not changes to the seven-coordinate calculus

Write a reference as `w [G=..., K=..., N=...]` where:

- `G` records the visit-indexed residual-update policy, including whether it is identity, shared, separately parameterized, or unknown. It belongs to the existing residual rule rho and parameter incidence, not the existing gradient visibility coordinate g.
- `K` records the declared state and cache ownership/carry policy, including whether visits use distinct, shared, or hybrid state. It belongs to registers S and carry pi. Cache equivalence must be demonstrated separately from matching the uncached schedule.
- `N` records normalization placement relative to block visits and loop boundaries, or unknown. It belongs to the typed block maps and residual rule; it is not another physical block unless independently parameterized as such.

GLM-5.4 is a useful example precisely because the provider describes visit-dependent residual gating and a hybrid cache, which a bare word cannot encode. Thus `P[p] R28^2 C[c] [G=visit-dependent, K=hybrid, N=unknown]` is a descriptive reference, not an executable specification or a claim about undisclosed implementation details. Inkling and Qwen should also record unknowns explicitly rather than borrowing GLM's mechanisms.

The M label above denotes an existing block group and a separately logged, read-only diagnostic interface in the proposed precursor; it does not imply a verified causal BPD intervention. Reports must distinguish observer effects from changes to the executed model and preserve independent verified outputs, retention and safety endpoints. Compare matched architecture words using the FSI evidence gate and separately report compute and state costs. No claim of improved capability, global stability, successful weight transport, or safe deployment follows from notation alone.

### Dynamical signature: forcing, recurrence and state geometry

The dispatch word is only the projection of a dynamical system onto physical-block identities. For a fixed input descriptor \(u\), let \(z_j\) denote the **full** typed state at a loop boundary, including any carried message, cache or control registers. A general descriptive interface is
\[
z_{j+1}=F_j(z_j;u),\qquad z_j\in \mathcal X_j.
\]
In addition to the existing G/K/N annotations, write \(\mathsf D=(\mathcal X,U,\mathcal F,J)\), where \(\mathcal X\) identifies the state space or domain, \(U\) the forcing/input policy, \(\mathcal F\) the family of boundary maps, and \(J\) the finite visit horizon or declared stopping policy. This is a descriptive refinement of the existing seven-coordinate calculus, not a new executable schema. Unknown quantities remain unknown.

| Reference | Word | Descriptive dynamical signature | Boundary |
| --- | --- | --- | --- |
| [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) | P6 R12^3 C6 | Finite three-stage unrolled depth graph; each pass receives the fixed prelude output, and later passes receive gated messages from the prior pass. | The pass-to-pass message belongs in the augmented state. A finite unrolling is a DAG even when a recurrence is present; the distinctive feature is anchoring and cross-pass message dependence, not acyclicity alone. |
| [GLM-5.4](https://docs.z.ai/guides/llm/glm-5.4) | P[p] R28^2 C[c] | Two-stage visit-dependent gated residual evolution on the pretrained backbone, with hybrid cache state. | "Damped/highway-like" is a qualitative description; neither a globally contractive system nor a verified invariant learned manifold follows from learned gates. |
| [Dory1.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) | P8 R20^k C8 | Input-anchored latent recurrence with normalized-GPT state, 36 physical decoder blocks and 16+20k executed visits. | In the ideal unit-normalized per-token latent readout, a sphere describes the normalized vector, not the whole machine state. Cache, input and other registers remain distinct. |

The Dory reference makes the *hypersphere* a useful explicit geometric state type. For dimension \(d\), write
\[
S^{d-1}=\{h\in\mathbb R^d:\|h\|_2=1\}.
\]
For \(m\) separately unit-normalized token vectors, use \((S^{d-1})^m\), not one \(S^{md-1}\), unless the normalization is joint. An idealized normalized recurrent boundary map \(h_{j+1}=N(f_j(h_j;u))\), where \(N(v)=v/\|v\|_2\) for \(v\ne0\), is an illustrative geometric model only; actual floating-point normalization, zero-vector conventions and auxiliary-state semantics must be recorded before claiming exact sphere containment. A common input \(u\) can be incorporated as a carried constant register. The recurrence is autonomous conditional on fixed \(u\) only when the full boundary map (including cache and control) is independent of the visit index.

For observation and validation, distinguish a sphere's chordal distance \(\|h-h'\|_2\) from its geodesic distance \(\arccos(h^\top h')\) for unit vectors, and record the chosen metric, dtype and domain. Norm preservation alone is compatible with incorrect, oscillatory or stationary states. In particular, neither normalization nor a local contraction is evidence of a correct decision. The [TGR-03 reliability study](https://github.com/MoralityLabAI/BPD/blob/1967a17436faded68522d0dfe4719bdf9fc09db7/research/bpd_mature_prereg_01/tgr03_tight_bounds/REPORT_TGR03.md) illustrates why certified numerical bounds and an independent correctness reference are distinct prerequisites. These geometric descriptors are descriptive/diagnostic; they do not establish a causal intervention, performance improvement, or neural correctness theorem.

A later comparison should report the realized schedule and declared state type, measured reliability on fresh benign roots, and the limitations of any assumed geometric model. This addendum makes no changes to the implementation, frozen experiments or promotion criteria.


### Energy-based recurrence (EBR, 2026-12-25)

[Chen, Gladstone, Li, Ji and Du, *Energy-Based Reasoners: Your Recurrent Reasoner Should Be an Energy-Based Model*](https://arxiv.org/html/2611.08977v1) defines a learned scalar energy over latent states conditioned on an input. This is a particular species of recurrent computation, distinguished by the *generator of the recurrent map*, rather than an alternative to repetition itself. See the [authors' project page](https://energy-based-reasoners.github.io/).

Proposed descriptive LSA notation (not a new parser token):
\[
P_{\rm init}\bigl(\mathcal G_{E_\theta}\bigr)^{\le J}_{\rm stop}C_{\rm decode},
\qquad
\mathcal G_{E_\theta}:z\mapsto z-\alpha\nabla_z E_\theta(z;x).
\]
Here \(P_{\rm init}\) is initialization and input preparation, not an assumed parameterized prelude; \(C_{\rm decode}\) is the output readout. The energy operator \(\mathcal G\) is a macro-step, not a physical transformer layer. Count the shared energy-network blocks separately and record the cost of its forward and latent-gradient computations. A repeat of this macro-step is not cost-equivalent to one ordinary forward block visit.

The simple equation describes ideal deterministic Euclidean descent. The actual published EBR updates use normalization, stochastic perturbations, and a manifold projection (paper Algorithm 2):
\[
\tilde z_t=N_{\rm RMS}(z_t)+\sigma\xi_t,\qquad
z_{t+1}=\Pi_{\mathcal M}\bigl(\tilde z_t-\alpha\nabla E_\theta(\tilde z_t;x)\bigr),
\quad \xi_t\sim\mathcal N(0,I).
\]
The latent geometry is spherical according to the paper; do not equate its projection or radius with Dory's normalization without verifying axes and implementation. The full \(\mathsf D\) signature records the latent, fixed input, stochastic state and segment clock; \(\mathcal F\) is the projected stochastic energy-gradient macro-map, and \(J\) includes a declared maximum segment/step budget and the tangent-gradient stopping test at segment boundaries. Multiple initializations produce separate trajectories with learned-energy ranking, not additional physical parameter objects. Training and inference clocks, detachment and auxiliary losses remain separate dimensions. This does not prescribe an implementation or claim parity with a released checkpoint.

| Recurrent family | Generator of the update | Geometric/control distinction |
| --- | --- | --- |
| Ordinary shared-depth transformer / TRM | directly learned state map | update field is not required to be a gradient |
| Dory | normalized, input-anchored recurrent map | normalized latent state; no scalar energy generator implied |
| EBR | gradient of learned scalar \(E_\theta\), with projection/noise | optimization-induced recurrence, latent stationarity as a learned stopping signal |

For ideal smooth deterministic Euclidean descent, if the gradient is \(L\)-Lipschitz along the update segment and \(0<\alpha<2/L\), the standard descent inequality gives
\[
E(z-\alpha\nabla E(z))\le E(z)-\alpha(1-\alpha L/2)\|\nabla E(z)\|^2.
\]
The inequality follows from the smoothness upper bound; its hypotheses are not automatically inherited by the stochastic projected update. Even exact descent and a stationary state do not certify a correct decoded answer: e.g. \(E(z)=(z-1)^2\) has minimum at \(1\), while a task may require a readout whose correct state is \(0\). A small tangent gradient is not an independent correctness test. Euclidean gradient geometry is also coordinate-dependent: arbitrary invertible state changes require metric transport to describe the same dynamics.

The authors report 1.8M parameters, 99.4% single-sample and 99.9% five-sample Sudoku-Extreme accuracy, with an inference-FLOP advantage over their comparator. These are reported algorithmic benchmarks, not an independent reproduction, general language-model scaling result, or proof that learned energy verifies correctness. Compare the [BLC-15 conditional constraint and false-consistency study](https://github.com/MoralityLabAI/BPD/blob/31e5f577ef8c9a106d24741989dbd93d6536c25f/mechinterp/bpd/experiments/blc15/VERDICT.md) and keep exact verification distinct from learned ranking. In a future benign comparison, record separate parameter/visit/gradient/trajectory budgets, realized cost and correctness, and the rate of incorrect stationary states on independent roots.

This source-grounded notation addendum leaves the existing seven-coordinate calculus, parser, canonical hashes and frozen experiments unchanged.


## January 2027 addendum — Caterpillar coda/prelude latent tokenizer (LSA-CLT-01)

**Status:** proposed typed architecture and falsifiable evaluation contract (2027-01-01). No implementation, learned-code result, or performance claim. This addendum leaves all existing canonical architecture identities unchanged.

### Nested coda/prelude recurrence

A Caterpillar coda can be an observer of an intermediate recurrent state, or a concrete read/write boundary for a learned latent tokenizer. Distinguish the two in the dispatch word rather than equating reconstruction with semantic or causal fidelity.

Let \(P_0\) initialize the state from the ordinary input; \(R\) be one shared recurrent stack; \(C_\tau\) encode a boundary activation into a bounded, explicitly typed latent-token register; \(P_\tau\) read that register and reintroduce a decoded representation before the next recurrent segment; and \(C_f\) be the ordinary final output coda. Use the descriptive words

\[
w_{\rm obs}=P_0(R^k C_\tau)^{m-1}R^kC_f,
\qquad
w_{\rm fb}=P_0(R^k C_\tau P_\tau)^{m-1}R^kC_f.
\]

Here \(k\ge1\) is the inner depth clock and \(m\ge2\) is the number of outer macro-segments, not the number of output text tokens. For example, \(k=2,m=3\) gives the expanded feedback schedule \(P_0 R R C_\tau P_\tau R R C_\tau P_\tau R R C_f\). All repeated symbols denote the same physical weights unless an explicit incidence map says otherwise. Independent per-boundary codas or preludes require distinct parameter objects. A final observation can be logged separately without an additional feedback visit.

Let \(h_j\) be the carried residual state at outer boundary \(j\), \(u\) the fixed input/prelude anchor, and \(q_j\) the latent code. A concrete generic interface is
\[
\bar h_j=R_\theta^k(h_j;u),\qquad
q_j=Q_{\mathcal V}(E_\phi(\bar h_j)),\qquad
h_{j+1}=P_{\tau,\psi}(\bar h_j,q_j;u).
\]
The observer-only arm writes \(q_j\) to a logged diagnostic register and has \(h_{j+1}=\bar h_j\); the feedback arm declares the code as a read dependency before the next segment. A residual feedback variant uses \(h_{j+1}=\bar h_j+\lambda D_\psi(q_j)\). A replace-only variant uses \(h_{j+1}=D_\psi(q_j)\) plus any explicitly declared common input; these are not equivalent. The replace-only variant is a true boundary information bottleneck only if no retained residual, cache, skip edge or other state carries the omitted information.

The tokenizer may use a learned codebook of \(V\) discrete symbols with \(\ell\) symbols emitted at each boundary (hard quantization specified at evaluation). A fixed-length binary encoding costs at most \(\ell\lceil\log_2 V\rceil\) bits per boundary; count side information, lengths, and persistent decoder state separately. A continuous BAE bottleneck is not automatically a discrete tokenizer. Do not claim semantic units, compression gains, or text-token reductions from reconstruction alone.

### Seven-coordinate instantiation

| Coordinate | CLT interpretation |
| --- | --- |
| \(S\) | Residual \(h\), fixed input \(u\), bounded code \(q\), declared cache and clock registers. |
| \(\Phi\) | \(P_0,R,C_\tau,P_\tau,C_f\); count shared encoder, codebook, decoder and all independent parameters once. |
| \(w\) | Nested word above; log realized inner and outer visits independently. |
| \(\rho\) | Explicit ordinary residual and feedback coefficient, replace/retain mode, normalization. |
| \(g\) | Explicit inner/outer gradient visibility; for discrete codes distinguish stop-gradient, surrogate gradients and actual inference quantization. |
| \(\sigma\) | Final task loss; optional intermediate reconstruction and next-boundary decision supervision, all labels independently verified. |
| \(\pi\) | Explicit carry of codes, residual and cache; reset episode state, no cross-root carry or unlogged side channel. |

The full augmented state includes the quantized register, residual, cache, input and control clock. For a tied fixed-horizon macro-word with stack depths \(p_0,r,c_\tau,p_\tau,c_f\), unique physical layers are \(p_0+r+c_\tau+p_\tau+c_f\) if these modules are disjoint. Executed layer visits are \(p_0+mkr+(m-1)(c_\tau+p_\tau)+c_f\); the observer schedule omits the feedback prelude visits. Count codebook lookup, quantization and decoding separately when they are not ordinary layers. A longer inner or outer clock need not increase stored parameters, but does increase computation and potentially cache use. Record applied parameters, actual FLOPs, memory traffic, code bytes, wall latency and gradient-visible visits; do not infer compute from physical layer count alone.

### Evaluation: from diagnostic coda to causal feedback

Start with a competent frozen looped model and compare (a) no inserted coda, (b) observer-only BAE/BiBAE, (c) fixed-budget latent feedback, (d) dense continuous feedback of matched parameter/compute budget, (e) matched-rate PCA/SAE codecs and (f) shuffled-code/zero-code sham. Keep native input and final verification identical. Separate state reconstruction, live continuation distribution distortion, counterfactual binding, and verified held-out correctness. Compare readout against simple margin or linear controls before attributing semantics to learned codes. In the feedback arm, evaluate live intervention and matched shams; ensure all codes and carry are inspectable. Record sampler/trainer parity across both clocks including hard quantization and actual cache/gradient policy. Use independent task roots, competence gates, development-only calibration with fixed held-out endpoints, and FSI-01 clustered inference. Do not open any previous sealed split.

Promote the observer only for independently replicated improvement in behavioral preservation over its strongest matched codec baseline. Report feedback as a distinct mechanism: an interpretable code, a faithful reconstruction, and a useful controlled intervention are three different outcomes. A continuous comparator winning, null or adverse effect of code interventions, or a shortcut through the residual bypass is a valid negative result. The hypotheses concern compact, observable latent-state transfer, not unverified biological analogy or a claim about undisclosed frontier model internals.
