# PLATO-DYN-06: sparse policy-conditioned inference repair

Executed CPU-only, PyTorch 2.10.0+cpu. Eight independent width-64 GRUs (seeds 610–617); fixed 600 and 1500 AdamW updates, dense graph/pointer supervision. All 9,984,000 training state occurrences at 1500 updates checked; residue 2 modulo 6 never exposed, including intermediate transitions. Graph-disjoint calibration (2048), validation (512), primary test (768), and exploratory mutation test (768). Each evaluation uses four fixed dyads, both directions; cases shared across directions and dyads. No case-level independent significance claim. See PROTOCOL.md and the complete receipt archive. The run is a confirmation of the relative sparse-replay effect in fresh seeds, but the prespecified 90% all-model native validation competence gate failed. No LLM or fully competent six-node claim.

## Reproduce

From this directory, with PyTorch installed:

    mkdir -p output
    for seed in 610 611 612 613 614 615 616 617; do
      python run.py --out output --seed "$seed"
    done
    python run.py --out output --snapshot 600
    python run.py --out output --snapshot 1500
    python gate_eval.py --out output
    python check.py

The exploratory gate analysis was designed after the primary experiment and uses a fresh held-out topology set. The archive contains both snapshots for all eight models, full per-case masks, training and check receipts, protocol, and aggregate summary. Timing fields and serialization hashes may differ when replaying on another build. Git source blobs were checked against executed source.

## Read-only trace counts

| Arm | 600 | 1500 |
|---|---:|---:|
| Native donor | 1777 | 2893 |
| Ridge | 1643 | 2556 |
| Full decoded graph | 1792 | 2875 |
| Full canonical orbit | 935 | 1886 |
| Sparse path | 2328 | 4072 |
| Sparse shuffled order | 2302 | 4077 |
| Padded with redundant writes | 2153 | 3815 |
| Padded with off-orbit zero writes | 860 | 1920 |
| Random same-length edges | 671 | 680 |
| Oracle sparse | 2329 | 4072 |
| Within-model self sparse | 2328 | 4072 |
| Unpatched | 67 | 9 |
| Shuffled map | 77 | 46 |

All denominators 6144. Primary sparse vs full canonical orbit at 1500: +2186 correct; sparse vs native +1179 (1332 repairs, 153 regressions), dyad deltas +255/+330/+329/+265. Sparse vs redundant padding +257; sparse vs shuffled path order -5. Self sparse and cross-model sparse have identical case masks. The native-competent subset is 856; sparse 829/856, native 856/856 by construction. The mean sparse initialization is 3.7565 operations versus 7 full. Graph/pointer decoder 6143/6144; orbit decoder 6144/6144. Sparse replay exact oracle trace 6144/6144. The replay creates a fresh recipient hidden state from decoded donor semantics; it replaces the factual recipient state rather than preserving its irrelevant context. Off-orbit padding uses zeros, same completion as sparse replay; padded repeats also preserve the orbit. The random length-matched control often drops necessary edges (1280/6144 symbolic successes); its poor performance alone cannot establish a neural interference mechanism. The same-semantics padding controls isolate reconstruction-history effects more directly. Results suggest relevant-state selection and shorter histories can help imperfect networks, with no established wall-time savings. On decoded orbit length 6, native and sparse path both fail all 80 traces. No claim of universal repair.

## Policy expansion

Primary mutation test (5176 eligible): native 1273, full graph 1275, ridge 1376, FOLLOW-only sparse 561. Sparse exact symbolic success 1504/5176: the original orbit may be insufficient after a rewrite.

For a deterministic functional graph with current pointer p and known old orbit C, consider a rewrite of the outgoing edge of p to v, followed by at least two FOLLOW observations. If v is in C, all subsequent states remain in C and their successors are known after the rewrite. If v is outside C, the first FOLLOW reaches v and its original outgoing edge is unspecified by the old quotient. Two completions assigning different successors to v agree on the old orbit but disagree at the second FOLLOW. Thus expansion is determined by the old orbit iff v is in C (conditional on a true orbit and a rewrite at the pointer). The gate is an information sufficiency check, not authentication or assurance that a learned decoder is correct.

When the future rewrite is known, compute the post-write orbit from the decoded full graph and restore only its edges except the edge overwritten by the known action. Initialize the pointer. The recipient still executes the actual rewrite and follows. With the correct full graph and known write, this is symbolically sufficient. A full graph decoder and lookahead provide extra planning capability; the experiment does not show neural acquisition of this planning algorithm.

Fresh mutation cohort, 5208 eligible directed rows: native 1350, full graph 1379, original sparse 552, adaptive gate (original sparse when safe, policy-conditioned reconstruction otherwise) 2768, policy-conditioned sparse 3018, shuffled order 3019, padded 1015, same-length random edges 594. Both the adaptive and policy-conditioned sparse arms preserve 5208/5208 oracle traces. Gate accepts 1136/5208; every accepted original sparse trace is symbolically correct. All 5208 decoded gate decisions agree with oracle. Mean policy-conditioned initialization 3.0952 ops; accepted/rejected policy evidence is derived from decoded semantics, not cryptographically trusted. The gate never authorizes expansion on a true ambiguous coarse orbit without additional graph information; this prototype decodes the full graph up front and simulates the recovery rather than implementing a wire request. Only 155 native-competent triples; policy-conditioned sparse preserves 149, native 155 by definition. The 3018 vs 1350 aggregate advantage occurs in all four dyads (+375,+420,+462,+411).

## Qualification and next gate

30,000 independent reference transition checks at six nodes; four graph-disjoint sets verified; exhaustive four-node one-rewrite gate check: 3072 state/rewrite pairs, 588 orbit/rewrite fibers, 456 singleton-trace safe fibers. Evaluation wall time 4.87 s (600), 6.12 s (1500), 2.81 s (exploratory gate). No native training competence threshold was reached (1500 validation 197–251/512, below 90%); the gate is not a passed confirmation of fully competent models. CI, calibrated learned-state uncertainty, independent fresh-seed replication of the exploratory mutation intervention, matched-compute direct symbolic solver, recurrent attention replication, actual evidence-request transport protocol, and Lean compilation remain outstanding. Next: train a competence-qualified cohort, preserve repair-versus-regression counts by orbit length, compare a symbolic solver using the same graph/known action, and test multiple unknown future rewrites under a verified evidence-fetch gate.
