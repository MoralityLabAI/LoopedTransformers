# Local qualification

PyTorch 2.10.0+cpu, Python 3.13.5, psutil 7.2.2, CPU threads 1. Six tests passed: grant validation, absent permit CPU, occupied lock CPU, mocked worker failure and quarantine, mocked success/cooldown/budget/no reuse, optimizer copy/shadow mismatch. No physical GPU invoked. Parent RFW-04 smoke replay: 1,248 unique rows, pinned report PASS; raw rows and summary byte-identical, every final writer/editor tensor exactly equal. Removing one root shard and resuming rebuilt exact rows. NPU export 768 feature rows, CPU fixture parity PASS; deliberately altered response rejected with exit 2. No physical NPU invoked. No full grid, native runtime, CUDA training, wall/VRAM duty or primary-job interference measured. No full repository tests or CI.

Source SHA256:
- hybrid.py f12e54101db014de8308084e2874379df75b488017a2423e82ecfb6aa98ff785
- npu_bridge.py ae14221e896920d994848e9d97f14579126e01256f97fef56d48400922887a8d
- test_hybrid.py 4372b5db69687f25580b05b3680f13cbacdd311a3338ca79e2c6585624c9c303
- smoke rows c871969a2f4916a036bc97beef653501b907a6a6552274041c4060a0d31fa5fb
- smoke summary ba4070de91bdb5cc6def68aedc7b7b397a4e8a086b5b533a5e5ad068a0e80ecb
- CPU fixture parity 4b611a3547b41eb26b16fc135dba167894118d51bf692752b0f60bfd51a8744d

Full local archive RFW-04H_5080_hybrid_gym.zip, 1,887,892 bytes; SHA-256 ce9df670aa7e413a1eddf18a25d29afa92284538b1349d145a021c24e9b35363. ZIP CRC and all 30 member hashes passed locally. Direct binary push from container blocked by git ls-remote: Could not resolve host: github.com. Code and compact qualification committed through connector. Full ZIP available as local artifact.
