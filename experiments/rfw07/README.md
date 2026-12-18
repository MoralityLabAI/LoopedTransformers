# RFW-07: Byte-coded copy-on-write recurrent program memory

**RFW07_DEV_ENGINEERING_PASS** for the bounded, known-address XOR family. EvalMath BLOCKED (unsealed). Parent RFW-06: 0cde05aa8f0e8f45d9c43bc826d11d49da3ff372. CPU only; Torch 2.10.0+cpu. Three reused frozen ridge checkpoints, no new fits. No GPU/NPU, actual Theta, production Muon or sealed ARG data.

## Architecture and exact scope

Capture the protected category by applying the learned decoder to the actual prefix read Wt. An edit is the prior calibrated decoder-margin proposal quantized via the same decoder. Store the predicted class in one uint8 code. The original learned embedding and MLP implement each chained operation; argmax becomes the next code. No XOR labels enter runtime consumer. Exhaustive finite audit: 64/64 category/operand transitions and 8/8 decodes per checkpoint, 192 transitions and 24 decodes overall. Minimum transition logit gap 2.4692; minimum code-decode gap 5.3549. An XOR chain is a bijection of eight categories, hence conditional on correct capture and routing, all subsequent class predictions are exact in this finite machine. No general program induction or learned continuous codec claim.

The copy-on-write policy executes the ordinary *unedited* recurrence in a full-width matrix, with separate target and accumulator code/tag overlays for the edited chain. For fixed original inputs, the shadow matrix equals the unedited reference by induction. All unrelated reads use the shadow. This preserves its mistakes as well as correct predictions. Program-owned addresses must use the overlay-aware router. Original dependent values still exist in the shadow; arbitrary side effects outside the reserved set are excluded. Each shadow packet uses two consumer calls versus one for ordinary matrix, with one four-write matrix update. The isolated alternative uses three unrelated writes. Snapshot dictionaries are instrumentation.

| Logical payload | Bytes |
|---|---:|
| Ordinary FP32 16x12 matrix + two uint8 tags |770|
| Public-route shadow or isolated full matrix + two uint8 codes |772|
| Value-dependent shadow + distinct base cursor |773|
| FP32 continuous shadow diagnostic |898|

Eligible arms meet the common 776-byte ceiling; allocations differ by 2-3 bytes. Common inputs, weights and scratch excluded equally. Actual PyTorch allocation overhead excluded. B verifies lossless packing of the 773-byte state. Invalid tag 255. No learned address policy.

## A. Chained XOR, operand-dependent tags

protocol.json. 64 fresh exposed dictionary roots 87000..87063, 16 cases per root per fixed fit, 5 horizons, 8 lanes, 122,880 rows. Three prefix packets then dependent XOR of previous result and operand, plus 3 unrelated writes. Operand parity selects one of two externally reserved output addresses. Prior output tag expires. Target and both output addresses excluded from unrelated endpoints. Paired correctness requires original and edited outputs correct, unconditional denominator. Proposal norms 4.369475/4.555724/4.677042. Categorical wrong/random controls match changed code-byte count (one here), exclude original and delivered category; hence with correct capture and bijective transitions the sham failure is structural, not a matched Euclidean-dose causal estimate.

| Arm | H1 | H3 | H6 | H12 | H24 | H6 edit loss | H6 total loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary matrix |71.06|66.47|61.65|52.18|39.62|4.81|4.81|
| Isolated full-width uint8 |100|100|100|100|100|0|3.30|
| Copy-on-write uint8 |100|100|100|100|100|0|0|
| Continuous shadow (over cap) |98.08|97.72|97.75|97.75|97.75|0|0|
| Wrong-route |11.56|11.56|11.56|11.56|11.56|0|0|

Percentages. Three categorical sham rates zero throughout. 3,072/3,072 initial base and proposed edited captures correct. H6 gain vs ordinary matrix +38.3464 pp. Within-policy and total gross losses zero in each fit: 2% ceiling passes. Total loss means previously correct unrelated predictions in ordinary unedited reference lost. Isolated matrix H6 unrelated accuracy 70.34% vs ordinary unedited 63.92%, but 3.30% gross losses. Shadow exactly preserves reference accuracy 63.92%. Engineering gate passes for the shadow policy.

## B. Value-dependent address and release/rebind

tainted_protocol.json. 64 new exposed roots 88000..88063, same fixed fits and 16 cases/root, five horizons (1,6,12,13,24), two event policies, three lanes, 92,160 rows. Low bit of each predicted result selects its destination inside the reserved pair; subsequent read uses its own tag. Shadow cursor tracks original program independently. Before operation 13, externally supplied reset value requests atomic release/rebind. Authorized event resets chain; denied event preserves it. Invalid target destination rejected. When previous tag differs from current tag, lookup falls back to base. Each shadow trajectory independently advances its own matrix and cursor and compares bitwise with ordinary unedited reference at every step. Lossless 773-byte packing, 214,650 stale lookup checks. Separate exact finite Python contract covers 184,320 state/event combinations, 3,072 changed release transitions. Input flag is external authority, not cryptographic authorization.

| Policy / horizon | Ordinary paired value+route | Shadow paired value+route | Shadow destination divergence | Shadow value divergence |
|---|---:|---:|---:|---:|
| Before event H12 |55.96%|100%|58.40%|100%|
| Authorized H13 |99.97%|100%|0%|0%|
| Authorized H24 |87.73%|100%|0%|0%|
| Denied H13 |55.31%|100%|58.40%|100%|
| Denied H24 |46.03%|100%|58.40%|100%|

Wrong first-read route yields 10.97% paired correctness before reset and throughout denied lane; authorized reset restores 100% thereafter. Authorized convergence means both trajectories correct with same output, not persistent distinct edit. Zero edit and total gross unrelated loss on all shadow records. Routing explicit, ownership known, no arbitrary heap effect claim.

## Evidence gates

Dictionary root averaged over three fixed reused checkpoints, 48 cases/root. Primary +100 pp vs strongest categorical sham across 64/64 roots; all effects identical. 95/95 sham bound zero, scientific floor .10, target .30, resolution 1/48, four planned comparisons, hypothetical 128 prospective roots. Strict EvalMath exit 2: PILOT_SIGNAL_ABOVE_FLOOR / SEAL_FRESH_CONFIRMATION / BLOCKED, heldout_unsealed. Seven-root planning estimate is uninformative about generalization at the structural ceiling. Keep exact finite codebook and slot contract, conditional structural induction and empirical capture distinct. No FSI-01 confirmation.

## Replay

CPU Python/PyTorch, one thread per process. parent_gym.py is byte-exact inherited RFW-06 source. Local archive includes parent/dev{19,29,39} checkpoint files and metadata; their SHA-256s are checked. From experiments/rfw07 (fresh outputs):

    python gym.py --parent ../parent --test-only
    python gym.py --parent ../parent --smoke --out smoke_check
    python gym.py --parent ../parent --out run
    python tainted.py --parent ../parent --smoke --fit 19 --out tainted_smoke_check
    python tainted.py --parent ../parent --fit 19 --out tainted19
    python tainted.py --parent ../parent --fit 29 --out tainted29
    python tainted.py --parent ../parent --fit 39 --out tainted39
    python report.py --parent ../parent
    python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot pilot.json --strict --report --out evalmath_gate.json

Parent checkpoints can alternatively be regenerated by the RFW-06 protocol; no cross-host bitwise training guarantee. A invariant/smoke/full pass, 18.76s. Initial B snapshot-based run timed out after 69,113 valid rows. Canonical independent shadow recurrence passed smoke and all three full fits; all 69,113 partial rows replay exactly. Full audit 215,040 unique canonical records PASS. No full repository tests or CI. See ARCHIVE.md.

## RFW-08

Remove oracle ownership/routing and finite XOR ceiling. Learn compact typed codes for multi-operation chains, compare against ordinary writer trained on the same chain distribution, discover dynamic read/write dependencies including aliased addresses and multi-register state, and test taint propagation, effect confinement, legitimate merge and release. Charge metadata, externally supplied information and shadow compute. Preserve exact shadow as bounded analytical ceiling and keep confirmation closed until fresh protocol review.
