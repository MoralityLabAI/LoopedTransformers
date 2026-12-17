# LSA-PRETRAIN-SCOPE-02: empirical compactification floor and finite information bounds

Date: 2026-12-14. Follow-up to [scope 01](../../reports/lsa_pretrain_scope_01.md). Evidence audit and independent finite CPU reference. No model training, model downloads, sealed data access, or new model evaluation. AGENTS.md and EvalMath FSI-01 were consulted; all pre-existing confirmation restrictions remain in force. Compactification-Theory's root AGENTS.md fetch returned 404, so no changes are made in that repository.

## 1. Local 27B constructive evidence

Compactification-Theory source snapshot: [831276e1](https://github.com/MoralityLabAI/Compactification-Theory/tree/831276e11d4a1a476570b856b72925cb06c8058a).

* [Bonsai 2 Prime Verifiers report](https://github.com/MoralityLabAI/Compactification-Theory/blob/831276e11d4a1a476570b856b72925cb06c8058a/research/prime_verifiers_v2_bonsai27b_goose/REPORT.md): reported ternary 27B file 5.54 GB, approximately 6.5 GiB VRAM on the RTX 5080 Laptop 16 GB; zero CPU model offload. Bare/Goose exact solves: backtest QA 12/12 both, AIME25 0/4 vs 1/4, HEAD-QA 9/12 vs 8/12, BitAgent DAG Ops and FluxEM zero exact solves in both arms. DAG Ops mean reward increases .0200 to .4825, which is not exact completion. Reported decode means vary 10.27 to 50.41 tok/s across arms and tasks. These are small panels with different harness overheads, not a calibrated general-capability floor.
* [Adaptergym report](https://github.com/MoralityLabAI/Compactification-Theory/blob/831276e11d4a1a476570b856b72925cb06c8058a/experiments/adaptergym/README.md): Bonsai 2.5 27B's BDB split score .229 becomes .667 for both one-bit and FP rank-8 adapters. Netting fails across all arms. DataGoblin driver dev: 87/120 to 118/120, exact delta 31/120, same generator with view-disjoint inputs; 250 adapter-training steps, 5.76 h, 8.0 GB reported allocated peak. One successful driving conversation, not an independent driving benchmark. Training and eval use distinct resource ledgers. Added adapter weights must count in any strict parameter or file budget; this report is evidence for a nominal 27B base, not a strict 27.000B total parameter claim. Weight-file bytes, measured VRAM, base and added parameters are distinct.

No independent raw-rollout scoring, checkpoint identity recomputation, confidence interval or hardware benchmark was performed in this audit. The empirical floor is the achieved task-specific performance under the stated model/harness contract. An unqualified claim about maximal capability, broad autonomy, or recurrence superiority would exceed the evidence.

## 2. Selected unmerged work

Open PR inventory was inspected in both repos. Selected source documents and metadata were read at these heads; this is a targeted evidence audit rather than a full diff/code review of every PR.

| PR / source | Established scope in source | Boundary |
|---|---|---|
| [CT #330 CTC-01](https://github.com/MoralityLabAI/Compactification-Theory/blob/c43a5514a320dd7098a67d576c7c17d78631436c/research/ctc01_equilibrium/THEORY.md) | Equilibrium access, conditioning, solver work; cited experiment 192 stationary limits, 35 fail task criterion | stationary state != verified solution; charge solver |
| [CT #329 HCT-03](https://github.com/MoralityLabAI/Compactification-Theory/blob/750fa0dd4e6989ad6c2a41d4cb15bd19f14eb7c2/research/harness_compactification/HCT03_THEORY.md) | Continuation test class; retained information, external retrieval, authority and lifecycle budget | scripted-world evidence, no new model study |
| [CT #327 RC/EVALSA](https://github.com/MoralityLabAI/Compactification-Theory/blob/5b36503150e4ebb797d29d12ef07c438674ba347/research/evalsa14_bridge/README.md) | reachable F2 demand rank; 966 to 664 wire bits, 1279 to 946 static register bits across 243 constructed DAGs | reachable-input equivalence does not imply arbitrary intervention equivalence; not measured memory |
| [CT #328 ISP-06](https://github.com/MoralityLabAI/Compactification-Theory/pull/328) | PR metadata: finite rational coefficient budget and observer signatures | no model training; metadata review only |
| [CT #326 VESC](https://github.com/MoralityLabAI/Compactification-Theory/pull/326) | PR metadata: continuation-equivalence witness, 1/4 regret after erasing one flag bit | synthetic finite evidence; metadata review only |
| [CT #298 DCF](https://github.com/MoralityLabAI/Compactification-Theory/blob/bccf2e459a70412843d9407802dcb61d15997e5a/research/DCF_SERIES_REPORT.md) | exact structure and explicit operation counts; 12.7k learned message-passing model improves BP utility .370 to .410, fails compute advantage; wider-graph follow-up fails | synthetic factor graphs, no native transformer generalization |
| [CT #247 CGC-02](https://github.com/MoralityLabAI/Compactification-Theory/blob/3f77c1dfb3976fbc2fd570210fe27f60d30714b1/research/causal_gauge_compactification/cgc02/RESULTS.md) | task-conditioned rank-2 donor recovery 100% at depth 4, 14.91% at unseen depth 8; physical weight-SVD 48.58%, matched future-Jacobian sham about 14.90% | strong incremental gate 0/4; four scalar-model roots; no global monitorability |
| [LT #494 RFW-06](https://github.com/MoralityLabAI/LoopedTransformers/blob/0cde05aa8f0e8f45d9c43bc826d11d49da3ff372/experiments/rfw06/README.md) | 776-byte logical payload, separate mutable paths preserve within-policy unrelated outputs | cross-policy total collateral fails; unsealed |
| [LT #495 RFW-07](https://github.com/MoralityLabAI/LoopedTransformers/blob/e6fbdfe2dca04a6ae119972b2a4b7b1985da1516/experiments/rfw07/README.md) | 772/773-byte logical payload, known-address finite XOR codebook and shadow policy; paired correctness 100% through H24 | two consumer calls per shadow packet; preserved base errors; external ownership; unsealed |

The RFW and CGC evidence concerns different objects. The RFW engineering guarantee is structural, conditional on routing and isolation; CGC's task subspace is a local derivative-based diagnostic whose transfer failed. Neither constitutes a general learned compact recurrence.

## 3. A finite, interface-relative information bound

Fix the task semantics and all public decoder code independently of an unknown uniformly drawn binary truth table X in {0,1}^n. An encoder may choose a B-bit code, which includes every X-dependent bit available to the decoder. With no additional X-dependent information, a fixed decoder has at most 2^B distinct table predictions. If success means at most d incorrect bits in the entire table, each prediction covers at most V(n,d)=sum_{i=0}^d binom(n,i) truth tables. A union bound gives

Pr[Hamming(X, X_hat) <= d] <= min(1, 2^B V(n,d)/2^n).

For d=0 the exact-success bound is min(1,2^(B-n)); it is attainable by storing B selected bits for 0<=B<=n and guessing the rest. For average per-bit error epsilon <=1/2, entropy subadditivity and binary Fano give B >= n(1-H2(epsilon)). Independent decoder randomness can be conditioned on and averaged. For correlated public side information, condition on its value and replace uniform counting by the appropriate conditional distribution, or charge its X-dependent description in the complete B-bit transcript. A separately available external database changes the task contract.

The first inequality is a standard covering bound and the second is a standard rate-distortion converse, not a novel universal complexity theorem. Repeated execution with a fixed independent decoder does not increase its count of distinct available truth tables. This bound is silent about the cost of decoding, compressible algorithmic tasks, and the ability to learn a useful code.

For a nominal 27B model, ideal uniform 1.58-bit storage corresponds to about 42.66 Gbit (5.33 GB), while ideal 4-bit storage is 108 Gbit (13.5 GB). Real files contain scales, nonuniform tensor precisions and metadata; the reported 5.54 GB file, if decimal, is 44.32 Gbit. These are storage calculations, not measured independent factual bits or an intelligence bound. Include adapters, X-dependent architecture selection, data, durable state and external retrieval in any complete information ledger. A universal program with a tape is not a closed fixed-bit decoder.

## 4. Independent CPU checks

Run `python research/lsa_pretrain_scope_02/check.py`. The standalone stdlib reference was executed in the local container, Python source SHA-256 `6c8831bd72482b5b5d9dce5dc5250382c0da0639715872d0e469291aadb6b513`.

* Scope-01 grammar census reproduced all six strata: 2,980 canonical, 490 balanced, 332 eligible schedules.
* Exhaustive all-codebook coverage for (n,B)=(3,1),(4,2), d=0,1,2: respectively 28 and 1,820 codebooks at each radius. Maximum covered counts [2,8,8,4,16,16], equal to the capped covering bound in these small cases.
* n=16, B=4, d=2: bound 137/4096 (about 3.345%). This is an exact bound calculation, not a tested maximum.
* Driver reported count delta independently recomputed as 31/120.

All eight calculation checks (six covering cases and two arithmetic checks) plus six grammar strata executed; no upstream suite or Lean test was executed. Check script asserts the six-stratum census, covering inequality and six maxima; arithmetic values are printed and reviewed. The script is the entire new reproducibility bundle.

## 5. Recommended scope for the next audit

Use a resource-conditioned observation profile with separate permitted-task exact success, prohibited-action execution, latency, peak device and host residency, external retrieval, training/exploration cost, and intervention-closed state preservation. Keep exact finite-domain theorems distinct from independently sampled model evaluations. For recinterp specifically, record the complete observer contract and evaluate authorized outcomes and collateral against matched controls and full-state reference. A finite public readout or small equilibrium residual is insufficient to certify an arbitrary continuation. Freeze the source-family split and independent-root unit before any confirmation; use EvalMath's preflight and preserve ARG-03-N. No GPU or distributed deployment is requested by this report.

The original pasted conversation raised 27B capability, compact RSI and a distributed sequencing service. The existing repository evidence supports specific local task and memory results, not its hypothetical fleet throughput, scaling equivalence or open-ended improvement. The next scientifically warranted step is independent reproduction of the existing nominal-27B panel and a controlled monitorability/authority audit, under the stated resource contract.
