# What changes when a Lean worker can see the current subgoal?

**Retrieving against the new Lean subgoal closed 15 of 24 constructed statements, compared with four using the original query.** Shape matching alone closed 16 with fewer applications. In this small trial the useful change was giving search a fresh target. The data give no reason to prefer the recurrent hybrid over the structure-only policy.

The separate stability examples each have a complete four-step Lean proof. The 27B planner added no proofs and increased the number of attempts by one in the second planning experiment.

## The main comparison

I wrote 24 theorem statements in 12 topic groups without target proofs or per-case solution lists. The examples mostly ask for compositions of library lemmas in topology, sets, order and basic analysis. They are development exercises with no guarantee of independence or novelty. All 24 elaborated. None closed with the initial assumption or reflexivity check. Each policy then had at most 16 theorem applications and a depth limit of five. The 27B model was absent from this comparison.

| Retrieval policy | Solved by 4 | By 8 | By 16 | Applications | MCP calls | Evidence bytes | Search seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current goal, structure only | 14 | 15 | 16 | 176 | 91 | 55,303 | 46.43 |
| Current goal, hybrid | 10 | 12 | 15 | 205 | 81 | 52,408 | 66.27 |
| Original goal, hybrid | 3 | 4 | 4 | 325 | 24 | 15,196 | 25.04 |
| Different topic after step one, hybrid | 0 | 0 | 0 | 376 | 46 | 29,165 | 26.42 |
| Current goal, recurrent only | 2 | 3 | 4 | 323 | 57 | 31,605 | 24.62 |

All counts retain every statement. A search can exhaust its queue before the application limit. Repeated attempts compile complete paths, so a depth-three application also rechecks its two ancestors. Sixteen distinct completed programs passed a separate Lean 4.33.1 batch with the instrumentation removed, each from the same clean initial environment. A separate readable collection with simplified tactics was also compiled. The 16 statements include ten two-application and six three-application proofs in the structure-only run.

For example, given a continuous map and two compact sets, the goal is to prove the image of their union closed in a Hausdorff space. Applying `IsCompact.isClosed` changes the question to compactness of that image. The next two rules are `IsCompact.image` and `IsCompact.union`. Each new query uses the actual remaining proposition. This proof took three attempts under the structural policy and eleven under the hybrid.

**Time and cost differ.** Each policy's search seconds sum the measured host calls, including the initial attempt, retrieval and Lean interactions. Fixed-query runs reuse their initial packet. One failed definition-equality check reached Lean's 200,000-heartbeat limit on the negative subspace example, taking 40.9 seconds in the live hybrid and 26.3 in the structural run. Those failures remain in the totals. Shared startup took 85.40 seconds. The complete main process took 277.95 seconds including setup and shutdown. There were no randomized repeated timing trials, so these measurements do not establish a deployment speedup.

## A four-request follow-up

After seeing the slow branch, I reran all five policies with a maximum of **four MCP calls and four applications per statement**. A call asks for one ranked name only when that branch reaches the front of the queue. The host validates both the selected name and its binding to the request. Each returned evidence array is capped at 200 bytes. All returned applications matched the corresponding original search prefixes, and every success matched a previously recompiled complete source.

| Policy | Solved / 24 | Applications | Calls | Evidence bytes | Search seconds |
|---|---:|---:|---:|---:|---:|
| Structure only | 14 | 75 | 75 | 3,740 | 9.35 |
| Live hybrid | 10 | 78 | 78 | 3,842 | 10.34 |
| Fixed hybrid | 3 | 92 | 92 | 4,555 | 9.16 |
| Different topic | 0 | 96 | 96 | 4,838 | 11.64 |
| Recurrent only | 2 | 92 | 92 | 4,208 | 9.72 |

For the **same requested goals**, the 53 distinct structure-only lists in the main run contained 33,672 evidence bytes. Pulling 75 names individually used 3,740 bytes, an 88.9% reduction, at the cost of 22 additional calls. This comparison counts one full list per distinct goal within each search. The corresponding hybrid comparison was 30,367 bytes in 48 lists versus 3,842 bytes in 78 calls, down 87.3%. These figures exclude request bodies, goal sketches, digests, rank counts, model weights, MCP framing and the Lean environment. A large client request can outweigh a short reply. The five-policy follow-up took 114.14 seconds including 57.57 seconds of startup. It is a post hoc engineering diagnostic on the same examples.

## How the workers cooperate

1. A persistent Lean process loads Mathlib and a goal inspection command once. It elaborates each attempted path independently. After the selected application it tries assumption and reflexivity on new goals and returns the remaining goals, their syntactic structure and proposition hypotheses. Any other elaboration error rejects the branch. A generated script must close its goals and pass an axiom check.
2. A local read-only MCP service pairs the 88,178 admitted printed theorem types with structural summaries of conclusions and explicit arguments. The export includes 98,837 type records before filtering. It uses the existing development allowlist. It reads no theorem proof values. The structural worker ranks similar conclusion trees, rewards arguments resembling available facts and penalizes some extra obligations. Truncation and definitional equality can hide matches.
3. The previously trained 5,121-parameter two-state worker ranks candidates by text, typed overlap and neighboring training references. Its seed was 53 and it used 1,232 trainable examples from earlier Lean development work. These weights stayed fixed. The hybrid unions structural and recurrent nominations. It adds a rank bonus of `0.78 / sqrt(rank)` for one-based recurrent rank. The structure-only and recurrent-only controls remove the other channel.
4. Candidate sets and the host's allowed declarations intersect. A verified lattice update marks a tried rule as used only at its exact path. The same rule stays available under other goals. This LDT-style constraint tracks search history. It does not certify a mathematical impossibility. Learned scores guide order only. Lean checks proofs.

The main budget is 12 suggestions and at most 800 evidence bytes per distinct query. A priority queue weighs rank and depth and defers goals containing metavariables. The fixed policy uses its root packet throughout. The different-topic control replaces each later query with the root seven positions ahead in the panel. Every hybrid policy sees the same initial query. The different-topic intervention is a deliberately mismatched control. It does not isolate a causal effect of a particular neural state.

## Two separate fixed-point exercises

Write `F = f ∘ g ∘ h` on a metric space. Assume Lipschitz constants `a, b, c` respectively and `q = a(bc) < 1`. Multiplication is in the nonnegative reals. The two additional theorems prove the following.

- If `F x = x`, `T y = y` and `dist (F w) (T w) ≤ e` everywhere, then `dist x y ≤ e / (1 - q)`.
- For arbitrary `x, y`, `dist x y ≤ (dist x (F x) + dist y (F y)) / (1 - q)`.

The first proof uses a Mathlib fixed-point perturbation inequality. The second uses the two-residual inequality. Both establish contractivity with `And.intro` and two applications of `LipschitzWith.comp`. These examples were designed with knowledge of available library results. They assume the Lipschitz bounds and do not prove any trained network satisfies them. They are separate from the 24-statement comparison.

| Optional local controller | Perturbation attempts | Residual attempts | Total model tokens |
|---|---:|---:|---:|
| Small workers only | 9 | 7 | 0 |
| Suggest library namespaces | 9 | 7 | 517 |
| Suggest a sequence after seeing root choices | 9 | 8 | 877 |

The namespace request changed no returned packets on these two searches. The second controller design was tried after inspecting the first run. It made one call per statement and could promote only a name present in the active packet. It changed one ordering and introduced one failed application. All three methods produced byte-identical final sources per task. Each distinct original source compiled again in a fresh Lean process. The controller was Ternary Bonsai 2.5 27B PTQ1_0 at temperature zero, seed 17 and up to 112 generated tokens. Its binary and model hashes are in the controller records. The small workers can run without it.

## Evidence and limits

The pre-run manifest has SHA-256 `b86cd1b44d25f31ed9d1f36ef38f01dfbacfab846d74fe023cf6dd3d06c6d070`. The unit for paired reporting is one of 12 topic groups, with two statements per group. The primary contrast replaces the root query at every noninitial expansion with the current Lean goal. Four comparisons were specified and scored, with familywise alpha 0.05 and a 10-point minimum effect. The smallest change in the overall solve rate is 1/24. There is no independent matched-sham calibration or supported power estimate. The 12 groups fall below the FSI-01 policy minimum of 20, and the examples share mathematical dependencies. No sealed data were opened.

| Live hybrid versus | Gains | Losses | Descriptive interval for paired effect | FSI-01 |
|---|---:|---:|---:|---|
| Original query | 11 | 0 | +16.7 to +70.8 points | Suggestive |
| Different topic | 15 | 0 | +29.2 to +91.7 | Suggestive |
| Structure only | 0 | 1 | −16.7 to 0 | Inconclusive |
| Recurrent only | 11 | 0 | +20.8 to +75.0 | Suggestive |

Intervals use the bridge's grouped bootstrap. Independence and exchangeability are unattested, so the bridge reports no calibrated p-values. This is unsealed development work. The follow-up budget and controller variations are exploratory. The evidence supports a working retrieval mechanism on these statements. It establishes neither superiority over a reference TRM or LDT nor a mathematical breakthrough.

**Practical choice.** Start with the four-request structural search for simple applications. Keep the broader hybrid and language-model options available for research. To change that recommendation, test on independently selected, previously unseen mathematical families under matched time and total communication budgets. Include cases requiring witness construction, rewriting and intermediate lemmas. The current application-only policies failed on both subgroup and both subspace examples.
