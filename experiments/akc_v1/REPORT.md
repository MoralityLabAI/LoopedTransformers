# Aristotelian Knowledge Capsules

The six-coordinate capsule retrieved its matching unseen state in the top ten **82.0%** of the time across independently trained models. When inserted into the recipient model, it produced the donor's exact answer on **31.6%** of oracle-discordant swaps. That was 9.7 percentage points above shuffled correspondence, just below the registered 10-point minimum. Behavioral separation improved rare-pair failure by 0.9 points against a five-point minimum. **AKC-01 passed its finite engineering gate. AKC-02 and AKC-03 missed theirs.** [Five-seed tables](ABLATIONS.md) · [Registration](REGISTRATION.md)

## Experiment

Registration commit `9eeb7feb` fixed all five seed pairs, the generator, 1,536 world pairs across four families, splits, readouts and gates. Each family contributed 160 training, 64 anchor, 48 validation, 64 retrieval and 48 compositional worlds. Both sides of a twin stay in the same split. Compositional testing reserves a combination of problem attributes. The base and edited input can have different oracle answers. No archived confirmation data from other studies entered this experiment. [Ordered split commitment](splits.json)

Each family used a width-24 nonlinear recurrent classifier with three tied updates. Five recipient seeds shared initialization and sampling order across four training arms. A separately initialized and independently shuffled ordinary donor brought the total to 100 fits of 200 steps in the held-out campaign. Donor and recipient saw the same training pool. The checkpoint contrast uses step 100 of the recipient's own trajectory. In each swap the donor, recipient, and loop-2 continuation are explicit. After the input projection the recurrence is autonomous, so this isolates whole-state transport in a compact reasoner. [Training implementation](../../research_gym/akc/learning.py)

The Boolean oracle chooses a minimum-Hamming six-bit repair with deterministic ties. Pointer chase follows the gym's 11-node permutation to the exact endpoint. Storyworld predicts bounded secret-ending reachability. The boundary-factor task predicts the entire support mask at one node of a four-variable CSP conditioned on another node. A separate pass checked all 768 Boolean queries and all 768 boundary queries, including twins, against the upstream Boolean verifier and LBF-20N AC+DFS oracle. [DataGoblin verifier](https://github.com/MoralityLabAI/DataGoblin/blob/1482f2614e67873dd54e38c3b11ae3e52d98a6b0/src/datagoblin/cairn_mesh_bench.py) · [LBF-20N verifier](https://github.com/MoralityLabAI/LoopedTransformers/blob/ab4a873fc8c5857e4ec28ba2e9f7412f67192ff4/research/lite_braille_fresco/lbf20n_oracle.py)

## Retrieval and causal outcomes

All five alignment methods used paired training anchors disjoint from retrieval. The six-dimensional PCA transport sent float16 coefficients. Its 12-byte per-state payload compares with 96 bytes for 24 float32 coordinates. The two fitted projections and means cost an additional 2,688 uncompressed bytes per map. Sharing a map amortizes this cost over multiple states. Model checkpoints, manifests and verification receipts add further archive overhead.

Ridge had the highest observed mean Recall@10 at 87.3%, followed by scaled Procrustes at 86.7%. At the preselected PCA loop pair, all 20 seed-by-family groups attained max-statistic-adjusted CKA p = 0.005, the resolution of 199 permutations. Each draw preserved the dependence across five maps and four loop pairs. These p-values concern item correspondence within fixed seeds and families. The gate required every preselected group to pass. [All methods and controls](ABLATIONS.md)

On donor-specific exchanges, the PCA gains over shuffled, rotation and untouched controls were **9.73, 9.63 and 12.36 points**. Identity reinsertion recovered every untouched prediction. Reading the recipient's own state for the donor problem reached 33.0% donor success. PCA reached 32.5% across iterations and 31.3% from the earlier checkpoint. Boolean repair carried most of the cross-model advantage. Boundary-factor PCA and shuffled fits gave 25.7% and 25.0%. Storyworld had only four discordant swaps per seed and both methods scored 50%.

The FSI-01 bridge scored the 870 paired binary rows as five model roots. Pooling the 174 discordant cases within each seed gave 230 correct PCA answers and 115 correct shuffled answers. Its case-weighted gain was 13.2 points. The registered headline weights the four families equally and gives 9.7 points. The bridge returned `suggestive` and withheld a p-value because exchangeability was unattested. The development preflight placed the coarsest fixture's single-case resolution at 16.7 points and could not estimate a 95/95 sham tolerance bound from five seeds. The population-level causal verdict is **power-limited**. More independently trained pairs and more discordant Storyworld roots would improve resolution. [Preflight](development/akc-preflight.json) · [FSI registration](fsi_registration.json)

## Structured training and rare distinctions

Ordinary, ANNA, ANNA with separation, and ANNA with transport consistency achieved **39.7%, 40.3%, 40.1% and 40.0%** exact compositional accuracy. In each arm, only the five Storyworld fits reached 80% validation accuracy, all at the first observation at step 10. The other 15 trajectories were right-censored at step 200. Storyworld validation contained 45 unreachable states out of 48, so a constant prediction could cross that threshold. The held-out composition reversed the majority, with 37 reachable states out of 48. These runs supply little information about acceleration of generalization.

Rare changed-label pairs made up 15, 11, 7 and 5 of the 160 training worlds in Boolean, pointer, Storyworld and boundary respectively. Retrieval contained 11, 9, 0 and 0. Failure means at least one answer in a pair was wrong. Separation reduced the two-family macro failure rate from 92.7% to 91.8%. Compositional accuracy declined 0.21 points and one separation fit crossed the registered collapse threshold. The two empty retrieval strata provide no estimate for those families. The ablations retain entropy effective rank, collapse count and the two locality endpoints after a six-coordinate patch. [Structured-training table](ABLATIONS.md)

## Design sources

* The state-swap experiment in *Plato’s Key* motivated the scaled rotation, the positive self-swap and the donor-answer endpoint. [Cheng et al.](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
* The Aristotelian representation study motivated neighborhood overlap and permutation calibration across candidate layer pairs. [Gröger, Wen and Brbić](https://arxiv.org/abs/2602.14486)
* Embedding translation across models motivated candidate-set retrieval. AKC's transports use labeled anchor correspondences. [Jha et al.](https://arxiv.org/abs/2505.12540)
* The ANNA implementation follows nearest-neighbor attraction on batch-standardized, unit-normalized activations. The compact depth schedule and the two additional regularizers are AKC choices. [Beautiful on the Inside](https://the-puzzler.github.io/blog/beautiful-on-the-inside/)
* Explicit external knowledge records motivated the separately stored capsule, validity domain and replay receipt. The experiment covers a fixed training distribution and does not measure sequential edits or forgetting. [Weights as Code](https://weights-as-code.pages.dev/)

## Replay and exports

The local held-out run used Python 3.12.10, CPU PyTorch 2.15.0, NumPy 2.5.4 and one compute thread. Peak committed memory was **320.0 MiB** inside a Windows Job Object capped at 6 GiB. Teacher calls were zero. The optional Python teacher adapter uses the repository's fixed Inky Mini free-model endpoint and credential handling. [Inky transport](../../research_gym/ink_fp_audit_01/tinker_remote.py)

The ZIP contains the numerical run, raw ablations, paired oracle outcomes, both consumer exports and check receipts. The object store uses SHA-256 filenames. Each versioned capsule identifies its model weights, source and target loops, codec, ordered domain, split hash, implementation revision and oracle receipt. The indexed checkpoints and float16 coordinates replay all 3,840 PCA predictions across 60 capsules. DataGoblin's curator admitted 640 train-only records with zero rejections or split collisions. Each Cairn record is a checked `remember_memory` request, ready for a consumer that also has the object store. Qualification exercised the offline interface. The final SFT export applies DataGoblin's pre-promotion flag and validates committed train membership. This export-only update followed scoring. [Qualification archive](qualification.zip) · [Check receipts](checks.json)

From the repository root, with CPU torch and NumPy installed:

```sh
python -m zipfile -e experiments/akc_v1/qualification.zip tmp/akc-replay
python -m research_gym.akc.verify tmp/akc-replay
python -m research_gym.akc.tables tmp/akc-replay
python -m research_gym.akc.run --out tmp/akc-fresh
python -m pytest -q tests/test_akc.py tests/test_storyworld.py
lean +leanprover/lean4:v4.19.0 experiments/akc_v1/Capsule.lean
```

Lean proves equivalence between zero disagreements and exact behavior on a finite readout, and bounds abstraction errors by the mass of a declared exceptional set when decoding is correct elsewhere. Its boundary-relation examples check lossless and lossy abstractions by exhaustion. The neural scores above come from trained-model measurements. CI reruns the campaign under a Linux address-space cap and uploads raw results and test receipts. [Lean checks](Capsule.lean) · [CI workflow](../../.github/workflows/akc-capsules.yml)
