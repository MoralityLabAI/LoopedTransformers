# RFW-02 local full archive integrity

Archive: RFW-02_cpu_bundle.zip (local downloadable artifact; not stored in Git)
SHA-256: ee8806d3b3104ca445924503b74df0a0841a005b4dfeea565b1d52c0ca61b128

Includes all five CPU weights-only checkpoints, 30,720 unique causal records, 4,096 posthoc leakage records, aggregate tables, root counts, pilot input and preflight output, tested source, replay instructions and per-file SHA256SUMS. ZIP CRC and all constituent SHA-256 checks passed locally. Source and primary counts corrected to exact tested blobs. Pilot input and gate report replay bytewise; strict preflight exit 2 as expected. Full archive could not be pushed from the container because git ls-remote fails with "Could not resolve host: github.com"; connector permits text source and compact receipt commits. No cross-platform training byte parity claimed.
