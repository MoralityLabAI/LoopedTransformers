# Can BPD-selected recurrence replace explicit reasoning tokens?

One tied symbolic decoder learned to answer three-hop permutation questions directly after progressive trace compression. At the trained depth it solved **62/64** previously unseen development graphs. Resetting the hidden state between visits reduced that to **18/64**. Retaining eight learned BPD components reduced it to **29/64**, almost identical to matched-rank SVD at **28/64**. Across four training seeds, the direct-answer qualification replicated in only one seed. The evidence supports depth-specific internal computation in that student. It gives no reproducible improvement in direct-answer competence per unit of compute from BPD selection.

Both released Sudoku task heads benefited from a second dense recurrent step. Both also solved **0/16** boards with rank-eight retention at every tested depth. A separate typed state-transport student benefited substantially from supervising verified intermediate states. Its result establishes a procedural transfer example, with no evidence yet for transferable learned BPD component identities.

Dory generated actual responses to the official upstream arithmetic and courtcase banks. Eight completed responses lacked a reasoning-token witness and two more were transport errors. **Official NCRI, NCKI and knowledge-conditioned reasoning surplus remain unmeasured.**

![Six panels showing exact task accuracy against native recurrence depth](evidence/recurrence.png)

## Qualification and training

The 24 canonical captures and 42 archived tensor files were recovered from the three original artifacts. New runs used CPU GitHub Actions, at most two numerical threads, a 4 GiB aggregate owned-worker RSS guard, an 8 GiB per-process address-space limit and bounded captures. Native training and scoring used separate development banks. The held-out confirmation cohorts stayed sealed. The original handoff remains at commit 9052a53f013091dca15019d953a231aad924f113. [Canonical PR](https://github.com/MoralityLabAI/LoopedTransformers/pull/448) · [Registration](registration.md)

For the symbolic decoder, both seeds used the same 2,048 procedural training cases. New models ran 1,200 updates of 32 examples with the same initialization within seed, 12 causal positions per example and three visits. The compute comparison matched the core matrix shapes and charged every arm for the same cached historical teacher pass. The token comparison supervised one response position per example. Auxiliary indexing, reductions and losses have different costs. The gate required 32/64 correct direct or autoregressive terminal answers at R3. Uniform chance is 8/64 and copying the query scores 16/64. Each cell below gives **direct / explicit trace** correct on the qualification bank. [Training implementation](slm.py) · [All gates, including failures](evidence/qualification.csv)

| Recipe | Supervised response tokens | Seed 151 | Seed 163 |
|---|---:|---:|---:|
| Trace SFT, matched compute | 115,200 | 16 / 64 | 15 / 63 |
| Trace SFT, matched tokens | 38,400 | 16 / 64 | 16 / 64 |
| Final-only, both budgets | 38,400 | 17 / 16 | 18 / 17 |
| Latent teacher-state loss, both budgets | 38,400 | 12 / 12 | 15 / 15 |
| Permuted teacher states, both budgets | 38,400 | 14 / 14 | 13 / 10 |
| Progressive compression, matched compute | 76,800 | 12 / 17 | **61 / 18** |
| Progressive compression, matched tokens | 38,400 | 18 / 17 | 14 / 9 |
| Recovered trace SFT | Historical | 16 / 64 | 15 / 63 |
| Recovered final-only SFT | Historical | 18 / 16 | 16 / 13 |

On the separate development bank at R3, the compute-matched trace-trained students both scored **64/64** with an explicit trace and **18/64** directly. The forced filler controls scored **8/64** and **11/64**. Trace and filler used the same nine physical visits over three growing-prefix forwards. The direct answer used three visits and one generated token. The trace-trained decoder's first response is trained to predict the first hop. Scoring that response against the third hop measures its ability to answer directly under that interface.

### BPD during training

A separately registered follow-up held the progressive-compression curriculum fixed and projected the target MLP gradient before AdamW. It refreshed native factors from current weights before each 400-update stage. Matched arms paid for calibration and a candidate projection. The table gives direct qualification counts out of 64. The three qualifying cells underwent new factor fits and full inference sweeps. These additional seeds and treatments were chosen after observing the initial seed split. [Registration](registration.md) · [Training run](https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/46988297695)

| Training gradient | 151 | 163 | 179 | 191 |
|---|---:|---:|---:|---:|
| Dense | 9 | **61** | 18 | 16 |
| BPD rank eight | 11 | **55** | 15 | 12 |
| SVD rank eight | 14 | 13 | 14 | 14 |
| Random BPD components | 12 | 14 | 21 | 14 |
| Shifted component ordering | 11 | **59** | 16 | 12 |

Under dense inference, seed 163 scored **62/64**, **59/64** and **60/64** at R3 for dense-, BPD- and shifted-gradient training. The BPD gradient preserves some behavior that the SVD gradient loses in this seed, but the shifted ordering also preserves it. The original dense seed-151 compression and the matched dense-gradient follow-up produced different subthreshold counts. Seeds are reported individually throughout.

## Paired recurrence and frozen inference interventions

The primary recurrence estimate subtracts R1 accuracy from accuracy at R. The interaction subtracts the dense recurrence estimate from the same estimate under intervention. Checkpoints stay frozen across every paired sweep. The tables preserve actual repairs and regressions even when the net accuracy change vanishes. The primary experimental unit is the graph or puzzle. Router repeats are clustered by semantic input and Hybrid strata sharing a generation seed are clustered together. The percentile intervals resample independent roots within each checkpoint. They describe development uncertainty conditional on the observed fit. Multiple depths, interventions and shared seeds do not create more independent models. [All 4,320 paired estimates](evidence/paired-effects.csv) · [Same-depth contrasts](evidence/matched-selection.json)

For the original compressed seed-163 student, dense R1, R2, R3, R4, R6, R8 and R16 scored **18, 8, 62, 9, 15, 9 and 9** out of 64. At R3 dense recurrence repaired 44 failures and introduced zero regressions, a **+68.8 percentage point** effect (95% root bootstrap **+57.8 to +79.7**). BPD retention repaired 15 and introduced four regressions. Its recurrence interaction was **−51.6 points** (95% interval **−64.1 to −39.1**). Full reset gave 18/64 at every depth. Correctness peaks at the trained third visit and collapses on the fourth, which argues against convergence to a stable solution.

| Frozen readout at R3 | Correct / 64 | Physical visits | Core matrix FLOPs per root | Median CPU time |
|---|---:|---:|---:|---:|
| Dense direct | 62 | 3 | 775,680 | 1.05 ms |
| BPD rank eight | 29 | 3 | 606,720 | 1.07 ms |
| SVD rank eight | 28 | 3 | 606,720 | 1.09 ms |
| Explicit trace on compressed student | 20 | 9 | 2,573,184 | 3.17 ms |
| Compute-matched fillers on compressed student | 0 | 9 | 2,573,184 | 3.19 ms |

BPD retention beat the same-rank random retention by 14 answers at R3 (95% paired difference **+7.8 to +35.9 points**) and beat SVD by one answer (**0 to +4.7 points**). Rank eight saves **21.8%** of the estimated core matrix FLOPs here. The loss of 33 correct direct answers outweighs that saving, and median elapsed time did not improve. Full reconstruction, identity sham, selected ablation, random ablation, component permutation, orthogonal basis rotation and reciprocal factor rescaling are separate arms in the receipts. Equal predictions under dense/sham and selected/rescaled were asserted on each symbolic root and depth. FLOP estimates omit pointwise operations, readout and controller overhead where stated. [All cell counts, visits, latency and memory](evidence/cells.csv) · [Frozen intervention code](factorial.py)

### Pretrained Sudoku and state transport

Both independently recovered 7M Attention-TRMs cleared the 4/8 qualification gate with **8/8** at R4. Each later scored the same 16 fresh, uniquely completed boards with up to 42 blanks. The generator deliberately preserves propagation-solvability and creates a ceiling. Uniform independent blank guesses would solve a 42-blank board with probability 9⁻⁴². Each depth increment executes **42 physical layer visits**. [Dense replay](https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/46982872998) · [Native factors and controls](https://github.com/MoralityLabAI/BPD/actions/runs/46984011321)

| Checkpoint and arm | R1 | R2 | R3 | R4 | R6 | R8 | R16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| gaoxin492 dense | 14 | 16 | 15 | 15 | 16 | 16 | 16 |
| yagizdevre dense | 12 | 16 | 16 | 16 | 16 | 15 | 15 |
| gaoxin492 full reconstruction | 14 | 16 | 16 | 15 | 16 | 16 | 16 |
| yagizdevre full reconstruction | 13 | 16 | 16 | 16 | 16 | 15 | 15 |
| BPD rank eight, either checkpoint | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Matched-rank SVD, either checkpoint | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Dense R2 repaired two gaoxin492 boards and four yagizdevre boards with zero regressions. Resetting the high state preserved the R1 score at every depth. Resetting only the low state allowed 16/16 at R2 in both models. Validity-based stopping solved 16/16 with mean **47.25** and **52.5** visits, respectively, against 84 for fixed R2. The stopping rule reads public clues and puzzle validity. This is verifier-assisted stopping, with verifier cost outside the core FLOP estimate. [Stopping receipts](evidence/sudoku-stopping.json)

The activation-weighted fit at layers.0.o_proj used eight separate calibration boards and 128 updates. Relative weight residuals were **0.399** and **0.149**, and relative calibration output residuals were **0.038** and **0.015**. The rank-64 reconstruction retained most dense behavior. Rank-eight BPD, random, shuffled and SVD retention all hit the floor. At R16, selected ablation scored **0/16** in both models versus **10/16** and **3/16** for random ablation. Early-only ablation scored **14/16** and **7/16**, whereas late-only ablation scored **16/16** and **0/16**. The checkpoints disagree on the timing of sensitivity. The high-state reset result supports state transport across commits. It does not uniquely identify a BPD basis or a learned constraint-propagation algorithm. [Factor provenance](evidence/checkpoint-metadata.json)

### Other native interfaces

| Interface | Qualification and development outcome |
|---|---|
| Tiny Aleph | Both original fits failed indexed recall and modular sum. After 1,024 independent updates, recall qualified at **62/64** and **63/64**, while modular sum stayed at **8/64** in both seeds. Dense recall fell from **62 to 37/64** and **64 to 59/64** between R1 and R16, with 25 and five regressions and zero repairs. BPD-selective R16 scored **32/64** and **60/64**. The native method is utility-weighted loop-delta subspace selection. |
| HybridTRMLDT | Curation, retrieval, repair, deduction and stopping qualified at **52, 64, 59, 64 and 53/64**. Dense R1 → R16 was **44 → 33**, **64 → 64**, **60 → 55**, **64 → 64** and **59 → 47**. Curation and retrieval are TRMs. The other three packages use GRUs. Their intervention code materializes dense matrices, giving identical matrix FLOPs across the rank controls. External verifier feedback is recorded separately. |
| BPD task heads | The Inkling routing fixture scored **64/64** for dense, retained BPD, SVD and reset at every depth in both seeds. The random mask scored **27/64** and **37/64**. Semantic input types repeat. Sudoku4 and ARC-style scored **0/64** in both seeds. Storyworld scored **60/64** and **50/64** against a **55/64** constant and missed the registered seven-answer advantage. |
| LOOP-T | Ordinary and gated pointer chase, modular recurrence, masked pointer chase and Sudoku4 missed their joint competence and constant-advantage thresholds, including the bounded continuations. Reachability nominally passed **37/64** against the train-selected constant's **27/64**. Both models predicted one class on every qualification graph and scored **23/64** throughout the dense sweep. This is a degenerate pass. |
| MOLT-12/13 | Both addressed seeds qualified at **64/64**, while separable seeds scored **8/64** and **3/64**. At the sixteenth consumed operation the addressed models scored **64/64** versus **5/64** after resetting carry. On the factorized seed, selected and random retention, ablation and SVD all preserved **64/64**. The two releases contain the same fitted weights. Reading another operation changes the input. |
| AUX and MOLT-09 | The native causal AUX teacher and Attention-TRM each scored **3/64**, as did all five factor-memory variants. Native-memory and its teacher scored **3/64** and **5/64**. The original MOLT-09 observer teacher scored **5/64**. Their recovery validates checkpoint custody while the floor prevents causal attribution. |
| LBF-20D | Nine recovered policy fits scored **21–29/64** on independently generated exact-DP tasks and missed the **32/64** gate. The probability of a uniform random optimal action varies by instance and is recorded for each gate. |
| RP-03 / NCG02 | On two engineering checkpoints the causal-training arm scored **33/64** and **26/64** at delay 12. The rotated arm scored **31/64** and **33/64**. Longer delays consume more observations. These are native GRU measurements. |
| Deuterium | The separate synthetic pilot qualified at **63/64**. Dense R1/R3/R16 scored **62/60/46** out of 64. Reset stayed at **62/64**. Published VPD, random and zero readout edits gave identical exact counts at those depths. The recovered single-step historical classifier still lacks its original forward/tokenizer provenance. |
| InkyNano | The archived TRM router retained **89.74%** of native expert mass with eight resident experts at the trained three rounds. Its frozen global prior retained **89.79%**, the LDT retained **89.70%**, and hindsight retained **92.02%**. There were three previously spent development roots, each in two prompt modes. The native target is routing mass. |

The continued Aleph models also completed a second frozen sweep using their archived calibration bases. At R16, hard rank-four retention scored **20/64** and **8/64**, compared with **15/64** and **23/64** for SVD and **13/64** and **18/64** for the random subspace. Basis rotation within the retained span and reciprocal rescaling preserved every hard-retention prediction. Reconstruction plus its residual reproduced every dense prediction. Full between-loop reset recovered the shallow scores of **62/64** and **64/64** at every depth. A calibration-margin stop gave **60/64** and **64/64** under an R16 budget. The exit-shell calls for intermediate checks are included in physical visits. None of these state-space projections avoids running the native core blocks. [Frozen controls](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46991135128)

[Full qualification table](evidence/qualification.csv) · [Routed expert mass](evidence/routing-mass.json) · [Root observations](evidence/paired-observations.csv.gz)

## Official language evaluation

The pinned upstream revision was 2956bd1b987a019ec673aac148b87da12f18dae9. The server ran two internal Dory loops, one CPU slot and no external inference calls. The actual upstream elicitor and grader read only the two evaluation banks. Published Rasch fixtures and the LBF-21 wire contract were retained. Official text, answers and generated variants were excluded from every training and calibration bank. [Upstream source](https://github.com/neelnanda-io/nocot-bench/tree/2956bd1b987a019ec673aac148b87da12f18dae9) · [Local probe](dory_probe.py)

NVIDIA Q5_K_M reached the RSS guard with the original context and again with a smaller cache. Disabling weight repacking on the independently identified community Q4_K_M allowed scored responses. Of the planned five items per bank and draw, the final Q4 run persisted **two rows in direct draw one, four in direct draw two and four in the positive control** before RSS termination. Direct draws contained four completed witness-blind responses and two transport errors. All four completed positive-control responses were also witness-blind. The upstream grader returned zero correct across the ten persisted rows, including the two transport errors. The benchmark scorer and independent LBF-21 validator agreed on the absent reasoning-token evidence. This subset cannot support population placement, a family-held-out surplus estimate or a knowledge-versus-reasoning scatterplot. The study therefore supplies native task curves only. [Sanitized language receipts](evidence/language-development.json) · [Q4 run and failure logs](https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/46988699768)

## Procedural transfer and teacher custody

The typed clock result motivated fresh state-transport examples modulo seven. Each of the **4,096 training programs** has a start, sequence of affine maps, verified intermediate states, terminal answer, stop position and root hash. Forward execution and affine composition agreed at every prefix. A separate inverse replay recovered every training precursor. The 256 development roots have zero overlap with training. Both seeds used the same training corpus and 1,000 updates per arm. Within each seed, recipes used identical minibatches. [DataGoblin manifest](https://github.com/MoralityLabAI/DataGoblin/blob/e4de47144a61098ddbdc6e36544383441c3ede78/research/nocot_distillation/training-manifest.json) · [Durable verified training examples](evidence/procedural-train.jsonl.gz) · [Student checkpoints](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46987636143)

Terminal-only students solved **26/256** and **30/256**. Procedural latent-state plus stop supervision solved **256/256** at both seeds, with paired improvements of **89.8 points** (95% interval **86.3–93.4**) and **88.3 points** (**84.0–92.2**). Both supervised students also solved all 256 under fixed scheduling. The learned halt executed **961** visits across 256 roots versus **1,536** in the six-visit implementation. Public program length enters the halt head. A deterministic length rule can achieve the same visit count. The extra verified state labels, the halt labels and their losses were bundled in this comparison. The observed gain cannot be apportioned among them. [Paired transfer receipts](evidence/procedural-transfer.json)

The released lane contains procedural examples for bounded typed students. There were zero Inkling teacher rollouts and zero transferred learned-component labels. The public Inkling model identity and archived routing receipts did not provide an authorized local inference runtime. The registered Baby Goblin export and ladder require operator-mounted weights and tokenizer. The private endpoint returned 401. Exact recovery locations and hashes are in the inventory. Larger-model training permission remains false in the DataGoblin manifest. [Custody catalog](inventory/catalog.csv)

## Uncertainty, execution and reproducibility

There are **159,520 normalized task observations** in **2,662 cells**. The tally includes companion endpoints, two score definitions on the same MOLT trajectory, duplicate MOLT checkpoint releases and training-control replays. It is an accounting total. The paired CSV names the checkpoint, seed, treatment, depth, root count, independent clusters, gain, loss and interval. Wilson intervals are included for independently indexed single-cell proportions. At a floor or ceiling the empirical percentile interval can collapse. Sixteen Sudoku boards do not establish a population-wide ceiling.

EvalMath's pinned mechinterp-power preflight used each graph or board once. It compared the R1-to-R3 BPD interaction with random, shifted, rotated and SVD controls. Difference-in-differences and their practical thresholds were divided by two to fit the tool's bounded input scale. The 10-point scientific minimum therefore enters as 0.05. The 16 Sudoku boards cannot calibrate the specified 95th-percentile sham tolerance at 95% confidence. The 64-graph symbolic pilot did not clear the matched-control variation floor. All preflights returned **REDESIGN_OR_PILOT_ONLY**. The repository FSI-01 bridge independently classified the compressed student’s dense R3 versus R1 result as suggestive and BPD versus SVD at R3 as inconclusive. Its input specifications explicitly identify this post-measurement replay and the unsealed readout. The tests support development claims conditional on each checkpoint. They supply no sealed confirmation or precise population estimate across trained seeds. [Finite-sample bridge](evidence/finite-sample.json) · [Power receipts](evidence/power.json) · [EvalMath source](https://github.com/MoralityLabAI/EvalMath/blob/3c9afc089d4e3ef57b876d19952a270fe44944dc/skills/evalmath-mechinterp-power/scripts/preflight.py)

The inventory enumerates **1,027 branch tips**, **952 distinct within-repository trees** and **14,454 Actions artifact metadata records** from the initial snapshot. The four repository indexes separately identify 1,350 candidate path/blob pairs, including datasets and auxiliary arrays. Nineteen original or historical archive ZIPs were hash-verified and indexed, including 79 non-sealed tensor files. Historical original-result receipts, factor and weight digests, source revisions, model classes, historical training exposure where available and exact recovery instructions are archived. This is a metadata census plus selective byte recovery. An artifact name alone cannot establish whether an uninspected archive contains native weights. Exact algorithm, symbolic decoder, task readout, router and language-model interfaces are explicit. [Catalog](inventory/catalog.csv) · [Original artifact weights and evaluations](inventory/historical-archives.json.gz) · [Per-repository indexes](inventory)

The upstream receipt, statistics and published-placement replay tests passed 41 tests and 27 subtests in the evidence workflow. All experimental model checks ran on CPU Actions. The per-root file includes observed physical visits, generated-token counts, estimated core matrix FLOPs, per-process peak RSS and latency where captured. Empty performance fields denote an uninstrumented channel, not zero. The RSS limit applies to the owned process group. Per-process high-water marks have a different scope. Timings are single-worker observations and can include instrumentation and intermediate readouts. There is no cross-hardware speedup claim. [Placement replay CI](https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/46990802090) · [107 artifact links and verified ZIP digests](evidence/artifacts.json) · [Workflow revisions and outcomes](evidence/runs.json)

The central summaries, anonymized paired rows and figure are committed for durable access after Actions retention expires. To reproduce from downloaded ZIPs, verify each digest in the registry and extract under RUN_ID/ARTIFACT_NAME with its registry row saved as verified.json. Run summarize.py with the extraction root, output directory and pinned EvalMath preflight script. Run supplement.py with the extraction root and output directory, then plot.py. The executable adapters and workflow source identify their original source checkouts. The four draft changes remain separate and unmerged. [LoopedTransformers](https://github.com/MoralityLabAI/LoopedTransformers/pull/449) · [BPD](https://github.com/MoralityLabAI/BPD/pull/221) · [DataGoblin](https://github.com/MoralityLabAI/DataGoblin/pull/277) · [HybridTRMLDT](https://github.com/MoralityLabAI/HybridTRMLDT/pull/60)
