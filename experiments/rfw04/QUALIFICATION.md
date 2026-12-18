# CPU qualification and local archive receipt

Status: PREPARED_CPU_SMOKE_PASS. No CUDA, full development run or confirmation.

Torch 2.10.0+cpu. Test-only passed label/no-overwrite, suffix parity, geometry, gradient, coordinate invariance, and fixed-dose control checks. CPU smoke (1 fit, 2 writers, 2 roots, 4 cases, 2 writer and editor updates) passed audit: 1,248 unique rows, complete paired grid, checkpoint hashes, endpoint, identity, dose and protection. No full repository test or remote CI run. No scientific inference from smoke.

Local archive RFW-04_3050_gym.zip: 241988 bytes, SHA-256 07e42e0dcd563eb5605daae708dce86a09203ab270b0530eb88e36350545ec6c. ZIP CRC and all 11 file digests passed. Includes exact gym/report source, longer equivalent local execution brief and README, RFW-02 dependency, EvalMath preflight, both smoke checkpoints, raw rows, meta and summary.
gym.py SHA-256 576210b2369175d181c7a46400a32e198200af903108def40b71bfa8eadfd28b
report.py SHA-256 b1a2c1648ff16331f79248289f37c7c117ebe077e24b3a55e63a5d0e57aeb493
smoke rows SHA-256 c871969a2f4916a036bc97beef653501b907a6a6552274041c4060a0d31fa5fb
smoke summary SHA-256 ba4070de91bdb5cc6def68aedc7b7b397a4e8a086b5b533a5e5ad068a0e80ecb
smoke meta SHA-256 eed2e6d96959d4fc8c341738d8e3f7d9da4cad9e539358c07e55709d54fa6b87

Direct binary push from container blocked by git ls-remote: Could not resolve host: github.com. Source and compact receipt committed through GitHub connector. Full ZIP supplied as local artifact.
