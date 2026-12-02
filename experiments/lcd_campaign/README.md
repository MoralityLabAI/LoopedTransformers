# LCD campaign (LCD-02, 04–09)

**Scope:** CPU synthetic development and a read-only native tracing harness. No real-weight experiment, deployment change or full repository test. Lean source is an unchecked proof candidate. All five source files match the locally executed or authored Git blobs.

## Reproduction

From repository root, with NumPy (PyTorch also needed for the adapter and mock trace):

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lcd_campaign/campaign.py --out /tmp/lcd_campaign
    OPENBLAS_NUM_THREADS=1 python experiments/lcd_campaign/learned_halt.py --out /tmp/lcd_campaign
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lcd_campaign/adapter.py --out /tmp/lcd_campaign
    python experiments/lcd_campaign/native_trace.py --mock

Use a new output directory for native tracing, a local checkpoint matching the existing inkling_routing_01 loader and a JSON mapping root IDs to prompt strings. No network or paid fallback.

    PYTHONPATH=. python experiments/lcd_campaign/native_trace.py --snapshot /path/to/local/pinned/snapshot --prompts roots.json --out /tmp/lcd_native --device cpu

This verifies checkpoint metadata, file hash and Transformers version, retains exactly three last-token layer-17 outputs, compares clean/traced logits for exact parity with cache disabled and records signed-controller diagnostic doses. The expected Transformers revision is recorded, but the installed package's git revision is not independently authenticated by this script. No terminal intervention is performed. Mock parity, hook cleanup, shape and pass-count checks passed. Native checkpoint/run unavailable here; exact pinned forward source and downstream suffix consumer still need inspection. No evidence that layer-17 replacement is safe.

## Synthetic evidence

Campaign seeds 64–71, 96 cases per family/seed, 14,592 test cases across phase (3,840), nonlinear (3,072), repair (2,304), activation rounding (2,304) and threshold halting (3,072). Threshold fit on 48–55. Learned halting fit on 56–63, new test 80–87 (3,072). Tiny adapter: four training seeds, 512 graph cases per seed/depth, six depths (12,288); base trained on one-hop tasks, adapter trained at depths 1–4. All methods paired within case; seed/family blocks and shared-map calibration must be respected. Total 29,952 case receipts in three gzip JSONL files; these are generated locally by the commands. Receipt hashes below describe this execution, not a promise of byte-identical gzip timestamps on replay.

| Study | Key result | Constraint |
|---|---|---|
| Phase | Known-period policy relative error .886864, 0 observed >1% norm harm | Period 2 .951; period 3 abstained. Simulator declares period; period-3 uses valid synthetic entry anchor. Lag-1 macro .787475, base7 .669218. |
| Repair | Base5 bits .834961; ridge .904442; ridge+signed .908890. Relative error .527122 combined, exact .359375 vs .027778 base | FP-Solve-inspired displacement ridge trained on 192 separate calibration vectors per shared map; not actual FP-Solve tensor edits. Shared root unit is map seed/family. Random orientation sham matches edit matrix singular values, not every realized trajectory dose. |
| Quantization | Quant4 bits .868725; signed .892614 with harm .006510; vector .927264 with harm .180122 | Simulated activation rounding only; no weight-quantization claim. |
| Nonlinear | Base4 error 1; regularized .915115, harm .047201; residual checked .920495, harm .020833; base6 .777026 | Residual check charges two evaluations and does not dominate base6. |
| Threshold halting | Every test chose depth 6 | Negative result. |
| Learned halting | Bits .894762 with 4.1989 mean passes vs signed6 .889798 with 6 passes. Exact .574870 vs .616862 | Bit utility with .01 penalty per additional pass; computational count is offline policy replay, not wall-clock measurement. |
| Adapter | Frozen recurrence and adapter both 100% across depths 1–6 | Positive control only; no adapter advantage, no actual Baby Goblin training. |

All harm metrics compare against study's specified baseline (see code); norm harm is distinct from decision regressions. No matched per-case physical dose or externally preregistered minimum effect, no inferential mechanistic claim and no FSI-01 confirmation. This is conditional generator evidence. Threshold and policy choices are development-only; the learned-policy follow-up was motivated by the preceding threshold failure. All tested arms are retained.

## Mathematics

ResidualCalculus.lean contains candidate scalar affine and nonlinear residual identities, signed scalar cancellation, two-phase affine composition and contraction residual bound. No sorry, but no Lean executable or Mathlib checkout available here; replay required. These are scalar statements, not a proof for arbitrary native transformer dynamics. For a contraction of Lipschitz constant q<1 sharing fixed point t, norm error satisfies ||x-t|| <= ||x-F(x)||/(1-q); residual ranking alone is insufficient without an applicable contraction bound.

## Evidence manifest (SHA-256)

- adapter.json: 1ba9a5a40e23c128f34ebf051b78b792bca1d5b1ae42b54c78e65831be3853ca
- adapter_cases.jsonl.gz: b4b215c35969f4a1b5ebcfbce6520de0f6e8af999355a89dcc10729f4adbabdf
- cases.jsonl.gz: db068eb4addd83127ff2701e77b245f1373bce21c3b0c43d99ded3d3c90fd793
- learned_halt.json: e6ad0d54066e74da71217ae54f23c906aeb51716150607652c1cc5bd30134582
- learned_halt_cases.jsonl.gz: ffba72d7abbab00d339d15762c6dee89b83e724cf0351380a414aab17edd6c98
- summary.json: 148b56110f552a525a66b1c3e10bbbbe44d0fbadfd1e8f7c9811578e83f6deba

## Next native gate

Inspect the exact pinned forward path, qualify read-only tracing on independent root prompts, and obtain matched-dose sham variation before selecting an intervention. Use fixed three-pass signed terminal intervention only once suffix consumer, untouched recurrent bank, zero-dose logit parity and no-cache behavior are verified. Cache and variable depth qualify separately. Train exact-completion halting separately from bit utility. Do not move to deployed inference or weight edits on the strength of these synthetic results.
