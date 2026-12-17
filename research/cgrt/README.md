# Lean-CGRT research

Use [studies/](studies/README.md) for new work. The live [Lean-CGRT HRM/PPT gym](../lean_cgrt_hrm400/README.md) remains in its existing location so its imports, workflow paths, and replay contracts do not change. Related foundational work: [Loop Schedule Algebra](../../docs/lsa_typed_architecture_calculus_v0.md) and [Loop Schedule Alignment paper](../../papers/loop_schedule_alignment_v0_1/README.md).

## Equality-search archive

- [PR-332](equality-search/PR-332/source/): LSA-02K: rewrite benchmark and pending matched native pilot. Original [PR #332](https://github.com/MoralityLabAI/LoopedTransformers/pull/332); source pin `7b24fd454c8ecae1711a6ad609f3f839f44ba621`.
- [PR-336](equality-search/PR-336/source/): LSA-02L: learned ordering loses to the strongest public control. Original [PR #336](https://github.com/MoralityLabAI/LoopedTransformers/pull/336); source pin `ba041a503fc4185c1dda793dca045342cefe0ac2`.
- [PR-338](equality-search/PR-338/source/): LSA-02M: signal over shuffled residual, no gain over pair greedy. Original [PR #338](https://github.com/MoralityLabAI/LoopedTransformers/pull/338); source pin `5d9a11afca75b3bed79c242d514192f9660f5963`.
- [PR-340](equality-search/PR-340/source/): LSA-02N: compiled local projection protocol; no new qualification claimed. Original [PR #340](https://github.com/MoralityLabAI/LoopedTransformers/pull/340); source pin `0b78a264eed8a0f16a16626b26c2154433fbe3a7`.

[Source manifest](equality-search/SOURCES.json) records all 20 original paths and Git blobs. These are isolated snapshots, not new imports in the live gym. Workflow files are inert here. For executable replay, use the original pinned checkout and its runbook; relative source links may require that checkout. No training, protected data access, or new scientific qualification was performed for the archive.
