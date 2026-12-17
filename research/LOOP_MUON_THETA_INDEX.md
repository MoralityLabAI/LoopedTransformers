# Looped Muon / Theta: development archive

These are research records. No production optimizer, confirmation or protected data is part of this archive. Original folder paths and Git blobs are retained for relative imports and reproducibility.

| Study | Entry point | Original PR and head | Result to retain |
|---|---|---|---|
| LMT-01 | [Pilot](loop_muon_theta_01/README.md) | [#486](https://github.com/MoralityLabAI/LoopedTransformers/pull/486), `67ff69266efee4ec90d6f18fa8c4d3e1aca5b44c` | Separate-batch maximin improvement over normalized aggregate polar was only +0.004071. |
| LMT-02 | [Noise and transfer](loop_muon_theta_02/README.md) | [#489](https://github.com/MoralityLabAI/LoopedTransformers/pull/489), `10f7e09b6e1978c5d86745e272a4611f88de1d2f` | Maximin increment +0.031492 at 2,048 examples, below the +0.05 floor. The full `pilot_v1.json` is not tracked; the original manifest records its hash and the branch has the generator and review CSV. |
| LMT-03 | [Executed report](loop_muon_theta_03/REPORT.md) | [#497](https://github.com/MoralityLabAI/LoopedTransformers/pull/497), `1ed7fcb961b3efbfd7eeed697a0b3aac76e3a7bb` | Moving-weight robust EMA had 0/24 positive roots against normalized mean EMA. The native Theta chart was 8× overcomplete on the tested layer and did not beat the direct solution on cost. Other positive pilot contrasts require independent matched sham calibration. |

The LMT-03 README describes the initial registered smoke stage. For executed results use the final report and its receipts. The four EvalMath reports block confirmation. Keep finite algebra, synthetic trained roots, and native checkpoint diagnostics distinct.

[Canonical checkout hashes](loop_muon_theta_archive_sha256.txt) cover the 59 original Git text files. The original LMT-03 checksum file is retained verbatim: nine entries match the stored LF bytes and the other 37 match after restoring CRLF. The archive checksum file uses Git's stored bytes. No training, native model run or held evaluation was launched for consolidation.
