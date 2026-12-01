# LBF-20M / LBF-20N run handoff (2026-12-01)

Byte-identical copies of the two ChatGPT-produced handoff ZIPs. Both ZIP integrity checks and every internal SHA256SUMS entry passed. Git blob IDs matched the original archive bytes before committing. Transfer branch only; do not merge the archives into main.

| Archive | Bytes | SHA-256 |
|---|---:|---|
| lbf20m-run-and-audit.zip | 164942 | `abc11e7d3e2c9dd798608feae0bb81839d43349e1c2568c0ba178325db325de6` |
| lbf20n-boundary-gym-pilot.zip | 46403 | `593911b02c2c180bf51e865be64effa486054a157e918cf24d289f87b1944101` |

Fetch the transfer ref, then use `git archive --format=zip --output=<new-transfer.zip> FETCH_HEAD research/lite_braille_fresco/handoff/lbf20m-20n`. Extract the transfer ZIP and check both SHA-256 digests. On Windows, use the explicit --output flag instead of shell redirection for binary Git data.

1. Extract lbf20m-run-and-audit.zip. Read RUN_PROMPT.md and README.md. Verify SHA256SUMS, then apply audit_20m_receipts.py and audit_20m_diagrams.py to the five existing local repetitions and theory.log. The original tested source is 40824b86e72da8fe54874ec9d9619d41b2706488. Preserve the existing results. No expensive 20M rerun is required.
2. Extract lbf20n-boundary-gym-pilot.zip and verify SHA256SUMS. Read LBF_20N_SPEC.md and RUN_PROMPT.md. Run unchanged lbf20n_boundary_gym.py with --out pointing to a fresh directory and --retro-archive pointing to lbf20m-factorized-receipts.zip extracted from the first bundle.
3. Follow the expanded 20N specification on a new research branch, CPU only, single worker, maximum 6 GiB RAM, no GPU or paid model calls. Preserve development/held-out boundaries and archive actual results, including caps.

The 20M bundle contains CI, inherited 20L and independent-reference receipts. The 20N bundle contains the executable sandbox pilot, specification and pilot receipts. This transfer does not establish a new 20N CI or local run.
