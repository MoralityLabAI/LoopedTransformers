# Transport JEPA: TJ01–06 archive

Preserved development research from [#499](https://github.com/MoralityLabAI/LoopedTransformers/pull/499) and [#500](https://github.com/MoralityLabAI/LoopedTransformers/pull/500). The [original study folders](../) retain their sibling layout so relative evidence references still work. [Exact source manifest](SOURCE_BLOBS.tsv).

- TJ03: aligned-versus-deranged interaction +0.3418 percentage points, below the registered 10-point threshold. [Report](../transport_jepa_03/REPORT.md)
- TJ06: frozen anchoring gained 5.25 points at equal time in the mixer. Activation L2 had descriptive mid-training gains of 18.16 and 15.98 points at 117K and 1M; vanilla Muon was stronger at the final 1M checkpoint. [Report](../transport_jepa_06/REPORT.md)

EvalMath confirmation remains blocked. This archive does not integrate anything into DataGoblin, promote an optimizer, authorize GPU scaling, or claim new experiments or replays. TJ05 replay matched published final bits and counts; the original timing-inclusive JSON remains unavailable.
