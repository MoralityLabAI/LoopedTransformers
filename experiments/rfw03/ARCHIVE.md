# RFW-03 full CPU reproduction archive

Local downloadable artifact: RFW-03_cpu_bundle.zip (1,098,669 bytes).
SHA-256: 36d0dab4a6a0eecca1fb23d9b8ebb54a9384d7213dd28cf9d8b14d7df0067d93

Contains all three fitted writer/adapter checkpoint bundles, 55,296 primary paired rows, 12,288 posthoc matched-control rows, raw and aggregate receipts, protocol, source, upstream EvalMath preflight, RFW-02 dependency, replay instructions and SHA256SUMS. ZIP integrity and all member digests passed locally. Strict EvalMath report replay is byte-identical and exits 2 as expected. Raw rows SHA-256: 70dc4db28ac0d1e9ea4547be1b66a411be153c5e715f6dc25f0c24247a39688e. Wrong controls SHA-256: ee1bf503390a5e732b1089ab6390404b1b895be024000fbe85b680c7756a8020.

Full binary archive remains local because container GitHub access fails with "Could not resolve host: github.com". The connector commits text source, compact root counts and gate; those are sufficient to reproduce CPU results with the referenced dependencies. Full repository tests and remote CI not run.
