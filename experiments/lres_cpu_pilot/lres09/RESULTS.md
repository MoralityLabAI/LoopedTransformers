# LRES-09 / 09B: fixed-prompt latent reasoning and scale audit

2026-11-30. Positive synthetic fixed-prompt attention proxy result, including equal-inference-CPU improvement over ordinary extrapolation. A validation-selected one-scalar scale repair is strong on four additional roots. Native decoder-only transformer and Inkling qualification remain outstanding.

## Reproduce

From repository root, CPU-only with PyTorch 2.10.0+cpu and NumPy:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/lres09/campaign.py --roots 8 --steps 1600 --poststeps 128 --base 3200000 --out fixed_receipts.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/lres09/scale_audit.py --roots 4 --steps 1600 --out scale_receipts.json
```
See PROTOCOL.md. Single-thread deterministic operations, atomic per-root receipts, resumed sequentially. Two excluded smoke seeds 3100000 and 3110000. Primary roots 3200000..3270000. Four additional scale-audit roots 3400000..3430000. Each root 4096 train, 384 coefficient-fit, 192 validation/selection, 512 held-out test episodes, balanced families. Full (family, table edges, table op assignments) keys disjoint across partitions within each root. No full-table leakage; individual edge/operation patterns can repeat. No cross-root global split assertion.

Fixed prompt contains all 16 addresses and their successor and operation embeddings, using learned key/value projections computed once per episode. Two 24-dimensional memory slots initialized with initial address and stack code. Each recurrent pass reads the identical keys/values/family embedding via learned single-head cross-attention; a first residual feedforward address update and second joint residual feedforward update share weights across passes. No symbolic graph transition or intermediate target fed to core at inference; table itself is visible by design. This is a structured cross-attention transducer, not the paper architecture or conventional decoder-only transformer. Pointer task uses random permutations; stack task uses a random full-cycle instruction graph and depth-two binary stack (push0/push1/pop/identity, overflowing or underflowing operations no-op), with exact address and full stack code required. Because stack address returns to initial at pass16, d15 is the primary endpoint; pointer permutation cycles can also yield occasional shortcut returns. Train four transitions, 1600 AdamW steps lr .004, batch64, supervised all state labels 0..4. All 8 primary roots and 4 audit roots pass >=90% validation d4 both families; primary validation 100% both each root. Primary test d4 100% pointer, 99.854% stack.

## Interventions

After pass4 only, signed native dictionary U=[q-h,g-h,previous_g-h,h] projected through learned address and stack readouts; ridge target is the corresponding training-derived class-logit anchor minus current logits. Fit on ordinary trajectories passes5..8, both families. Stack head excluded from pointer fit. Ridge lambdas .001,.03,.3,3; identity prior; clip coefficients +/-3. Choose by equal-family mean of d15, d5..15 mean accuracy, and complete d5..15 path survival on validation maps, identity if no improvement. Random width-four comparator retains q-h and adds three fixed orthonormal directions; native actual rank 4 in all 12,288 calibration instances at relative singular-value threshold 1e-5. Random comparator width matched, its empirical rank not independently audited. Shuffled targets permuted within family, retains true-label validation selection. Fixed scalar modifies update h+a(q-h), grid 0,.5,.75,1,1.25,1.5,2 (all roots select 2). This does not include direct output rescaling; 09B adds that control. Compact mixer uses PCA from training intermediate g outputs, shared rank-four basis per memory token, retaining 8 history scalars instead of 48 per sample (6x history compression, excluding shared 120-scalar basis/mean and other state; not a total memory-saving measurement). Fused native form: (1-a0-a1-a2+a3)h+a0*q+a1*g+a2*previous_g.

Additional supervised posttraining arms: signed mixer (4 scalars), structural convex four-source mixer (16 phase logits, 4-period reuse), content-aware convex mixer (16 phase logits plus 48-dimensional query), extra ordinary training (all core weights). All use 128 Adam updates, balanced batch48 with identical map indices, unroll8, validation checkpoints 32/64/128 plus original fallback. Signed/structural/content use loss passes5..8 with frozen core; extra training uses passes1..8 and preservation constraint <=1pp d4 validation damage. Learning rates .015/.06/.06/.001 respectively. Equal steps and horizons, not equal optimization CPU or supervised-position counts. Convex mixers start near identity with [3,-3,-3,-3] logits; short frozen-core adaptation differs from full LoopRes training. Stop4 continues core calls and discards updates, diagnostic only.

## LRES-09 primary held-out results
Root means (%). Survival = every step d5..15 correct. Depth15 is the pre-primary endpoint.
| Arm | Pointer d15 | d16 | late | survival | Stack d15 | d16 | late | survival |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| plain | 18.506 | 15.918 | 63.263 | 11.426 | 2.295 | 1.611 | 41.180 | .098 |
| stop4 | 12.207 | 34.961 | 15.572 | 5.273 | 0 | 0 | 0 | 0 |
| fixed | 29.688 | 22.803 | 79.612 | 23.340 | 4.785 | 2.881 | 58.119 | 1.025 |
| random / fitted scalar | same as plain | same | same | same | same as plain | same | same | same |
| shuffled | 99.609 | 99.609 | 99.636 | 99.365 | 46.094 | 45.410 | 60.973 | 3.418 |
| native ridge | 100 | 100 | 100 | 100 | 64.453 | 63.135 | 77.717 | 21.680 |
| compact | 100 | 100 | 100 | 100 | 65.430 | 64.453 | 78.134 | 22.852 |
| signed | 100 | 100 | 100 | 100 | 80.322 | 79.053 | 89.733 | 58.496 |
| structural | 18.555 | 15.820 | 63.130 | 11.475 | 2.295 | 1.709 | 41.042 | .098 |
| content | 18.652 | 15.771 | 63.144 | 11.475 | 2.197 | 1.611 | 40.953 | .098 |
| extra | 96.240 | 94.775 | 99.210 | 95.947 | 78.223 | 76.562 | 91.886 | 61.719 |

Paired root bootstrap, 10,000 draws seed 9909, unadjusted percentile intervals, pp d15: native vs plain pointer +81.494 [77.441,84.229], stack +62.158 [58.301,66.260], all eight positive. Native vs shuffled pointer +.391 [.146,.684], 5 positive/3 tied; stack +18.359 [16.309,20.361], all eight positive. Compact vs native stack +.977 [-.684,2.295], pointer tied; signed vs native stack +15.869 [11.572,20.117], all eight positive; signed vs extra stack +2.100 [-.928,5.859], 5 positive/3 negative. Extra has higher stack survival and comparable endpoint performance. No superiority claim over extra training. Shuffled label ridge strongly improves pointer; true labels add stack benefit but do not identify a specific directional mechanism. All ridge arms except random/fitted scalar select lambda=3. Signed, native and compact all selected on every root. Structural selects fallback 4/8 and content 3/8. Learned routing short budget and convex constraints limit paper comparison.

Early application audit: starting repair at pass1 instead of pass5 reduces mean stack d4 from 99.854% to 89.258% native, 87.842% compact; worst roots 75.391%/73.828%. Signed mean 99.609%, worst 99.219%; extra mean 100%. Pointer d4 100% all audited arms. Trained-depth preservation in main comparison is by construction for frozen repair, not a guarantee of intervention safety.

## Equal CPU inference budget
50ms process CPU, 64-example cyclic batches, three randomized arm orders per root, count completed batches only, repeated test episodes measure throughput. Mean correct d15 endpoints per budget:
| Arm | Correct | Total processed |
|---|---:|---:|
| plain | 91.917 | 888.0 |
| fixed | 144.208 | 856.0 |
| native | 632.500 | 765.333 |
| compact | 586.792 | 706.667 |
| signed | 681.750 | 754.667 |
| structural | 82.500 | 786.667 |
| content | 79.542 | 760.000 |
| extra | 769.958 | 882.667 |
Fused repair improves correct endpoints per equal inference budget despite overhead. Extra ordinary training best on this metric; native ridge requires much less fitting. Primary training CPU 67.563 s, ridge grid including anchor/PCA/rank 3.570 s, posttraining fits signed 4.783 s, structural 4.615 s, content 5.326 s, extra 8.482 s, test rollouts 1.199 s. Excludes early audit and timed probes. Timing machine-specific.

## LRES-09B: scale and direction audit
Post-hoc hypothesis following primary observation, on four independent roots. Freeze grid and comparison before these runs. Same training/split/selection protocol. Direct output rescaling q*beta is exactly represented by a=[beta,0,0,beta-1]. Choose beta from .25,.35,.45,.55,.65,.75,.85,.95,1,1.1,1.25 using validation only. Selected [.75,.85,.75,.75]. Compare two-column signed update/scale, three-column current-block history-free, four-column native, and shuffled. No optimization or additional history for rescaling in principle, although audit implements fused four-term expression for all arms.
| Arm | Pointer d15 | late | survival | Stack d15 | late | survival |
|---|---:|---:|---:|---:|---:|---:|
| plain | 20.605 | 68.750 | 14.160 | 2.051 | 44.150 | .195 |
| rescale | 100 | 100 | 100 | 82.910 | 89.542 | 59.082 |
| scale + update ridge | 100 | 100 | 100 | 63.867 | 78.791 | 25.684 |
| current block ridge | 100 | 100 | 100 | 63.379 | 78.382 | 24.609 |
| native | 100 | 100 | 100 | 64.844 | 79.181 | 26.367 |
| shuffled | 99.512 | 99.725 | 99.414 | 46.094 | 62.118 | 4.297 |

Rescaling beats native ridge at stack endpoint on all four roots. Norm and attention measurements before transition15, mean norm across both memory tokens, true-current-address attention mass reconstructed from learned query/key softmax (labels used only by probe):
| Family / metric | Ordinary | Rescale | Native ridge | Shuffled |
|---|---:|---:|---:|---:|
| pointer norm | 74.912 | 20.408 | 13.563 | 4.822 |
| pointer correct-key mass | .2239 | .9842 | .9962 | .9902 |
| pointer top-key accuracy | .2676 | 1.0000 | 1.0000 | 1.0000 |
| stack norm | 43.471 | 15.352 | 12.582 | 5.204 |
| stack correct-key mass | .0700 | .9751 | .9949 | .9721 |
| stack top-key accuracy | .0742 | .9980 | 1.0000 | .9805 |

Evidence for scale-related loss of useful query state; restoring attention alone does not guarantee correct stack state. Because query passes LayerNorm, multiplying an isolated memory state by positive scalar is nearly scale invariant at that instant; repeated output scaling changes subsequent relative residual contributions, not simply attention temperature. Probes descriptive, not causal mediation or Jacobian certificate. Direct scaling compared to richer ridge, not to signed gradient training or extra ordinary training on these new roots. No direct timing/early intervention audit on rescale, no held-out task family, no Jacobian estimate in 09B. Audit CPU training 34.145 s, fit 1.346 s. 
Raw receipts SHA256: fixed f447c09ba231ff683e03b456d01363ce1756c8f483f86f37587d499614c93f53; scale 8fb9a8414dacd4ee1049dbabf1b6d415ba50930dd5c02d235c7f921f20f94f9b. Checkpoints not retained; seeds reconstruct them.

## Decision / LRES-10

Fixed-input synthetic matched-depth and equal-inference-CPU gates pass vs ordinary extrapolation for fused mixers, but extra ordinary training wins throughput. Test simple output scaling first on independent fixed-prompt tasks and native recurrent checkpoint traces. Compare output rescale, delta damping, norm-target clipping, residual block mixing, published FP-Solve and no-op at matched actual compute; separate true progress labels from calibration-only scalar sweep, require early-depth preservation, depth4+ unseen prompt families, full-path or verifier correctness, target-blind gate, clean damage bounds, and local directional/Jacobian amplification. Evaluate scaling after trained depth only until clean safety is established. No direct transplant of beta .75/.85 into Inkling based on this small proxy. Full repository CI, native BPD attribution and native Inkling validation remain unverified.
