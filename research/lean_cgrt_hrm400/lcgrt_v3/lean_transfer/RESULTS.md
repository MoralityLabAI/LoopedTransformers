# What transferred to new Lean modules?

**Every frozen routing policy solved the same 2 of 27 statements.** The earlier 18/52 result was obtained on the panel used to design the rules. The new panel has different selection criteria. Those earlier gains have yet to generalize.

A more useful finding for deployment came from local context selection. When the caller already has the theorem statement, excluding names it can already see recovered 53 first-choice hits for the graph model on 337 queries. A separate diagnostic turned one retrieved premise into a complete Lean proof by supplying its arguments. A local-first run then avoided loading the external premise index and returned exactly the same proof.

## One example from query to proof

The goal bounds the norm of coefficient `J` after a monomial substitution. An earlier theorem already bounds **every** coefficient, with leading constant one. The graph, TRM-style and lexical packets all put that theorem first. Attempting to apply it directly failed. Supplying the arguments, including the final index `J`, exposed the factor of one to simplification.

```lean
simpa using isCoeffBoundedPow_monomialSubst hτ hρ0 hρ1 I J
```

The new specialization worker matches explicit binder names and types in the local signature, then tries up to two remaining arguments. I built it after inspecting this example. It proposed scripts on three of the 27 statements. Lean accepted one of the six scripts. That one proof is separate from the frozen results. Removing `J` also failed in the diagnostic. This is an existing theorem in a reconstructed development context.

| Live run on the same statement | External retrieval | Local MCP stage | Final Lean check | Total |
|---|---:|---:|---:|---:|
| Load both services first | 58.1 s | 18.2 s | 38.4 s | 138.8 s |
| Try local arguments first | Skipped | 8.9 s | 30.9 s | 51.5 s |

Both returned the same source SHA-256, `9bc750b973926113f4f4c0a7af9a45ac0ac21e4e6debe7b844378cf2c2acb8e2`. Lean 4.33.1 reported `propext`, `Classical.choice` and `Quot.sound`. The local-only path used a 511-byte evidence array. The avoided lookup is directly observable. Two runs under different load and cache conditions cannot establish a general speedup. Total time includes service, gym and controller overhead. The checker still imports Mathlib even when the external retrieval service is skipped.

## The proof trial

The development source graph had 715 modules with complete dependency chains. I excluded 557 earlier modules and dependencies. Of 158 remaining modules, 42 depended only on earlier modules. Thirteen supplied a statement within the length limits. The second group adds 14 distinct modules with at least four earlier local candidates on the selected statement. This group can reuse earlier modules as dependencies. The one-per-module hash selection used at most four reference tactic blocks and 60,000 prefix characters.

| Group | Statements | Loaded | Proved by each policy |
|---|---:|---:|---:|
| New modules depending only on earlier modules | 13 | 12 | 1 |
| Additional modules with at least four local options | 14 | 13 | 1 |
| Combined | 27 | 25 | 2 |

Training-frequency order, the earlier recurrent ensemble, both with the frozen composition rules, and three local alternatives all solved `generatorPowFamily_eq_levelFamily` and `coeffAt_monomial_smul` on their first attempts. The local variants kept the first existing action and tried local application and simplification in the remaining slots. Neither hit required those later slots. Each policy used 71 attempts with early stopping. No 27B inference was needed.

The host froze 200 distinct programs before scoring. Lean checked 181 across the 25 loaded contexts. Four accepted programs on two statements passed independent re-compilation. Two contexts failed on an earlier localization expression in `QuotientConditions`. Dropping unreferenced earlier theorem blocks alone left the error. A separate retry also removed 15 and 14 unused proposition definitions respectively. Both contexts then loaded, and all 19 remaining scripts failed. The modified contexts contribute no successes to the main score. Context preparation took 682.0 seconds across the original 27 jobs, compared with 181.3 seconds checking their candidate programs.

### Repeated statements matter

Across a broader scan of 301 short statements in 59 new modules, the frozen composition rules fired twice. The infinite-sum candidate expected a summability argument and failed. The difference bound compiled. Its header after removing the theorem name and normalizing whitespace exactly matched an earlier development header. Across the scan, three headers repeated. This leaves **0 new composition proofs among 298 nonmatching headers**. The 27 main statements had no exact header repeats. Comparing headers misses mathematical equivalences and differences in ambient assumptions.

## Local context curation

The new rankers trained on 2,727 statements from 358 earlier modules. Of 4,073 explicit earlier-declaration mentions, the 32-candidate shortlist retained 3,919. Inputs include statement and declaration text features, recency and overlap. Inputs to the graph worker combine shared signature tokens and references to earlier names. The model passes messages between candidates. The TRM-style control pools all candidates uniformly. The single-pass control uses the same input, graph and shared update parameters once.

Each neural checkpoint has 3,289 parameters. The two recurrent models use two latent updates followed by one answer update, twice. Each architecture used three seeds, the same minibatch order per seed and 12 epochs. The hybrid combines three graph and three TRM-style checkpoints, totaling 19,734 scoring parameters. Other service components and proof routing are separate. These are small TRM-style adaptations. They do not reproduce the full reference TRM training pipeline.

The evaluation set had 747 eligible statements from 124 new modules. On 480 statements, the reference proof contained an identifiable earlier local name. The primary comparison used 337 of those statements across 85 modules with at least four choices and at least one cited name absent from the header. A hit means the name appears in the extracted reference text. It need not be necessary, and another valid proof may use different facts. Unreferenced queries cannot establish relevance or abstention quality.

**First-choice hits out of 337** are shown before and after excluding visible names. The last columns use the additional-only policy. A top-three hit requires at least one reference match. A typed hit additionally requires that the signature fit in the packet.

| Ranker | Original first | Additional first | Additional top three | Typed hit | Mean bytes |
|---|---:|---:|---:|---:|---:|
| Recency | 167 | 174 | 264 | 251 | 612 |
| Lexical | 170 | 186 | 289 | 274 | 612 |
| Linear | 142 | 188 | 291 | 276 | 601 |
| Single pass | 154 | 196 | 290 | 278 | 606 |
| TRM-style | 149 | 192 | 294 | 278 | 604 |
| Graph recurrent | 148 | **201** | 290 | 279 | 607 |
| Hybrid | — | 199 | **294** | **281** | 604 |

The original graph comparison lost one hit to the TRM-style control. Excluding earlier examples with either the same normalized statement or short theorem name leaves 333 cases, with 145 graph hits and 146 TRM-style hits. Across the broader 480-query set, original graph ranking found a cited name first on 299 statements, compared with 296 for the TRM-style model and 278 for lexical ranking.

I added the visible-name filter after seeing the original results, then tried the hybrid after inspecting the filtered results. The filter is appropriate for supplying additional names. It can hide an essential definition if the caller needs a proof from scratch. The hybrid preserves the TRM-style shortlist and reorders it with graph scores. The discrete budget allocator then chooses signature upgrades within the 800-byte limit. This explains why the order can change how many useful signatures fit.

FSI-01 reported **inconclusive** for graph versus TRM-style with and without filtering. With filtering there were 18 graph-only and nine TRM-only hits. The difference of 2.7 percentage points fell below the five-point threshold. Filtering the graph worker itself gained 53 first-choice hits and lost none on this specific additional-name endpoint. That comparison was rated **suggestive**. The unsealed readout, post-hoc choices and overlapping module dependencies preclude confirmatory inference. The 13 comparisons are documented in the bundle.

## Runtime and scope

A single local stdio server took 11.6 seconds to initialize. After four warm-up calls I rotated the four policies across 27 statements. The 108 timed calls had median round-trip times of 7.8 ms for lexical retrieval, 14.0 ms for TRM-style retrieval, 14.3 ms for the graph worker and 19.6 ms for the hybrid. These calls exclude proof compilation and cold startup. The measurements were made on a shared laptop.

The current evidence supports a **local-first path when the retrieved theorem can be instantiated**. No result establishes architectural superiority, a speedup across tasks or success on an open problem. The next evaluation needs previously unused statements, equal end-to-end budgets and a comparison against lexical retrieval with the same argument builder. The main unresolved issue is how often a retrieved premise becomes an accepted proof.
