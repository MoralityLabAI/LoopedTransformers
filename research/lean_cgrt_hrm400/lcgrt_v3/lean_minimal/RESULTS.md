# An 18-point minimum for the two-closure problem

**A space needs at least 18 points for one starting set to generate 126 distinct sets under two comparable closures and complementation. Eighteen points suffice.** This concerns the orbit of one set. A space with 126 distinct transformations may require different input sets to distinguish them. The proof makes no minimum claim for that separate question.

[Banakh and coauthors](https://arxiv.org/abs/1508.07703) prove the sharp general orbit bound, giving 126 in the two-topology case. Our previous example attained the bound on 18 points. This experiment established a matching lower bound on the number of points. I have not established whether this minimum previously appeared in the literature.

## The argument

The earlier finite table represents every word by one of 63 maps and an optional outer complement. If a starting set S generates 126 different sets, all those representatives must have different values on S. Thus every strict comparison of normal forms gives a nonempty difference. These differences alone certified twelve disjoint regions in the initial search.

To refine them, if a point lies in a closure, every open neighborhood of the point meets the original set. If the point lies outside an interior, every open neighborhood meets the complement. Form neighborhoods by intersecting known open conditions and complements of known closed conditions. A new witness preserves all those conditions and satisfies the requested membership or nonmembership. The search records which strict inclusion started the argument and which neighborhood was used at each step.

The short version groups the 18 witnesses into 14 disjoint regions. Four are nonempty open subsets of the boundary in the coarser topology. Each of those meets both S and its complement, hence needs two points. The other ten need at least one each. The file explain.py verifies the table, including all 91 earlier-to-later inclusions. It also traverses the explicit example using the two closure operations and complement without any word simplification.

The standalone [theorem file](LeanMinimum.lean) gives the formal proof. TwoClosures.Minimum.distinct_points constructs a list of 18 different points without a finiteness assumption. The lower theorem gives the finite cardinal bound. The attained theorem exhibits the two topologies on Fin 18. The least_size theorem states the minimum directly. Its dependency report lists only propext, Classical.choice and Quot.sound under Lean 4.33.1. The formal proof checks 153 separate pairs of points. The shorter grouping is an exposition of that argument.

## Who did what

I designed the order rules, transport operation, graph reduction and Lean templates. A symbolic search found a certificate before the learned planning run. I then shortened the proof by grouping the selected witnesses. The controller knew the target of eighteen and chose only how to allocate two waves of transport. It did not discover the theorem or invent the proof method.

The recorded execution used two small recurrent workers over local stdio MCP.

1. The original 2,241-parameter order worker, trained on 3,000 Lean-checked routes, regenerated the 52 directed proofs for the normalization table using its order-dual retry. Their Lean source matched the earlier upper proof byte for byte.
2. A new 2,241-parameter two-state worker ranked witnesses. Lean checked a training pool of 66 terminal regions from three mixed waves, their intermediate derivations and 1,144 order comparisons. Training used 1,024 induced subgraphs, each with 12 to 28 vertices. An exact clique search labeled every first choice that could still attain the best size. The linear control used the same data. Both trained for eight epochs with seed 83.

The second worker performs two latent updates per answer update, twice. The state of each candidate is a set of allowed choices. After selecting a witness the controller can rule out candidates that lack an incompatibility proof with it. An independent check verifies the intersection of the surviving domains against all selected witnesses. This is a branch-local LDT-style restriction paired with a TRM-style ranker. A missing graph edge cannot rule out a mathematical possibility outside this search. Lean checks the resulting positive certificate. This experiment does not evaluate a reference TRM or establish superiority over one.

## The strategy mattered more than the ranker

A means one coarse-topology wave and B means one fine-topology wave. Each wave handles both polarities. All four schedules were compared with identical rules. Entries count certified candidate regions selected in a single pass. The exact column maximizes graph clique size. The complete 18-point learned proof and a separate exact fallback were checked in Lean. Other counts are from validated graph traces.

| Schedule | Greedy by degree | Linear | Recurrent | Exact |
|---|---:|---:|---:|---:|
| AA | 18 | 18 | 18 | 18 |
| AB | 14 | 15 | 15 | 15 |
| BA | 14 | 14 | 14 | 14 |
| BB | 14 | 14 | 14 | 14 |

The first controller trial chose AA. The small worker selected 18 witnesses without backtracking. The compiler reused 173 inclusion lemmas and 31 point lemmas. The exact AA search also reached 18. For AA, one local call including validation took 77.7 ms with exact search, 100.4 ms with degree selection, 124.9 ms with linear ranking and 150.3 ms with the loop. The exact implementation uses bitsets. The three greedy policies also pay for checked candidate updates. These are single local timings with different implementation costs.

## The 27B planning test

Ternary Bonsai 2.5 27B PTQ1_0 received the same two-wave choice with and without a one-wave expert summary. X and Y were swapped in the second presentation of each prompt. Each reply had to consist of exactly two permitted letters. The host mapped those letters to the topology choices. It validated every returned proof step.

| Context | Meaning of X | Reply | Schedule | Points | Request and worker time |
|---|---|---|---|---:|---:|
| Basic | Coarse | XX | AA | 18 | 841 ms |
| Expert | Fine | YY | AA | 18 | 558 ms |
| Expert | Coarse | YY | BB | 14 | 421 ms |
| Basic | Fine | YY | AA | 18 | 370 ms |

The four prompts consumed 968 tokens including outputs. The table excludes the shared MCP startup of 8.28 s, model startup of 11.19 s, order worker call of 35 ms, context retrieval of 115 ms and Lean compilation. Prefix caching varied between prompts. Both topologies yielded 14 points after one wave. The fine worker reported more candidate regions and more incompatible pairs, but these counts did not predict the better second wave. The observations cannot identify why the model changed its choice.

**Use the exact AA search by default for this theorem.** The large controller failed the speed criterion. The expert context also failed the label-swap consistency criterion. The optional proof command records a shortfall and performs a separate exact AA fallback. No repaired outcome enters the comparison tables.

This is development evidence on one mathematical construction. The AA pool shares 52 of 76 vertices with the training pool, including 14 of the 18 selected witnesses. The schedule sweep preceded the experiment, and all prompt variants and subgraphs are correlated. The mathematical minimum stands independently of these limitations. General planning efficiency and transfer to unfamiliar theorems remain open.
