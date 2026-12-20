# Bounded Lean library retrieval

For the real-library extension, see [Mathlib proof application retrieval](mathlib/README.md) and [the kernel replay results](mathlib/RESULTS.md). That benchmark uses Lean 4.35.0. The Nat pilot below retains its separate 4.19.0 pin.

A runnable CPU pilot for retrieving the prerequisites of an order lemma. It builds a SQLite library, labels candidate packets in Lean, trains two types of transformer and replays the selected evidence against the verifier. [Results and limits](RESULTS.md) cover both the [original plan](PLAN.md) and the [exploratory follow-up](FOLLOWUP.md).

**Default to the SQL filter plus Lean.** In this small grammar all required premises can be indexed or checked directly. The trained models demonstrate what happens when we make the dependency structure explicit. Neither outperformed exact lookup.

## Try it

Run from this directory. The pilot used Python 3.12.10, SQLite 3.49.1 with JSON support, NumPy 2.5.4, PyTorch 2.15.0+cpu and Lean 4.19.0 (6caaee842e94). Put Lean on PATH or set `LEAN` to its executable. Training uses one CPU thread and writes into a fresh output directory. Keep generated data outside the repository. No model API, mathlib download, WSL instance or GPU is used.

```sh
lean Guard.lean
python -m unittest -v test_pipeline
python pipeline.py train ../../../../../baseline
python pipeline.py train ../../../../../compiled --followup
python pipeline.py lookup ../../../../../baseline query.json
python pipeline.py lookup ../../../../../baseline query.json --method ldt
```

For the packaged run, use the existing `baseline` and `compiled` folders alongside LoopedTransformers and skip training. Each folder also supports `--method cgrt`. The compiled run supports `--method scaffold` with queries from its own scopes.

[The sample](query.json) uses library 192 revision 2. Its three pinned assumptions are x22 < x67, x67 ≤ x75 and x75 < x13. Card 224 derives x67 < x13. Card 464 uses that conclusion to derive x22 < x13. The returned packet measures 176 UTF-8 bytes. With a 64-byte reserve, a window of 240 bytes admits it and 239 rejects it. Variable suffixes are names, independent of their natural-number values.

## Data flow

1. [library.py](library.py) stores cards under a scope, revision and ID. An index locates a matching goal. A join expands the named dependency. The default lookup also checks that all three leaves occur in the pinned facts and the revisions agree. Training retains hard negatives before this filter. It checks the sets of verified packets before and after filtering on every root.
2. [Guard.lean](Guard.lean) reads typed JSON on stdin. It checks scope, snapshot, two distinct cards, the named link, exact goal, compatible inequalities, a complete rendering of the pinned facts and `bytes + reserve ≤ window`. It rejects a disconnected chain. The `admit` mode withholds labels. The `teach` mode also decides whether all three leaves are present.
3. [rankers.py](rankers.py) trains binary proposal scores with a positive weight of four and a zero logit cutoff. The small LDT-style network processes two steps of a powerset lattice. The unresolved set can only shrink as exact evidence appears. This is a study-specific tied transformer over explicit lattice states. The graph arms reuse [ProofNet](../../../lean_cgrt_hrm400/lcgrt/model.py) and the [gym graph encoder](../../../lean_cgrt_hrm400/lcgrt/encode.py). Raw CGRT sees facts and both rules. Scaffold CGRT sees one derived rule with the three leaves. Neither receives the proof label, source ID, seed, generator order or names as numeric features.
4. [pipeline.py](pipeline.py) stores the labels separately. Learned lookup sees admitted candidates, selects at most one, then asks Lean to verify the exact selection. Failure produces `unverified` or `abstain` with no context. A verifier error aborts. There is no substitution of a better answer. The default symbolic path verifies the SQL-filtered candidates directly. The source text returned is exactly the string measured by Lean.

### Bring a library snapshot

Use `python pipeline.py train OUT --source PATH` with a UTF-8 JSONL file in the same format as `source.jsonl`. Generate one example locally with `python -c "from library import *; print(encode(generate(192)))"`. The loader expects one independently scoped library per root, distinct integer root IDs, a train/dev split, at least one positive training packet, and both splits represented.

| Field | Meaning |
| --- | --- |
| `root`, `split` | Nonnegative integer scope and either `train` or `dev`. Group variants of an underlying source in one split. |
| `query` | See [query.json](query.json). Window and reserve are natural numbers of bytes. All listed assumptions are mandatory. |
| `cards` | List of records with `scope`, `rev`, `key`, `head`, `left` and `right`. A top card also specifies `needs` and `needRev` for the bridge. |
| Edge | Object with natural-number `src`, `dst` and Boolean `strict`. False denotes ≤, true denotes <. |

The source is a trusted local typed snapshot. It contains instantiated uses of four Lean Nat transitivity lemmas. It is not an arbitrary Lean source importer. A positive label proves the goal **conditional on the pinned facts**. A negative means this particular packet fails this grammar. It cannot establish unprovability. The theorem does not certify database authenticity, source permissions, premise truth, rendered text interpretation or model token counts. Keep independent controls for those.

### Inspect the receipts

Each run writes the SQLite database, source JSONL, per-packet Lean labels, native model weights, losses, development rankings including failures and a summary. For a custom source, replace the experimental registrations and recheck split provenance before interpreting any statistical report. The supplied manifests describe only the included generator.

To reproduce paired checks, put [EvalMath](https://github.com/MoralityLabAI/EvalMath) `src` on PYTHONPATH and run these commands for each of `ldt` and `cgrt` on the original run and `scaffold` on the follow-up. Substitute the run directory, arm and EvalMath checkout paths for OUT, ARM and EM.

```sh
python ../../../../research_gym/scripts/evalmath_fsi_gate.py --cases OUT/ARM.jsonl --registration ARM.json --report OUT/ARM.fsi.json
python EM/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot OUT/ARM.pilot.json --out OUT/ARM.power.json --report --strict
```

Strict preflight exits 2 on these development pilots. The FSI module and preflight script used Git blobs `ef9ecee84aeefbeeb2a087639a77ad1420a7bc50` and `bc45006d675378ab963aae42dd3270939e25e150` respectively. Check the pairing and gate reasons before interpreting a headline result.
