# Notch placement teacher and hybrid v0.8

## Verified outcome

Hybrid v0.8 accepts **9/90 selected ARC fit tasks**, preserving all eight prior
accepted sources and adding source 2454. Every accepted task passes every
omitted-demonstration fold. Eighty-one selected tasks remain unaccepted.

Accepted sources: 2442, 2443, 2444, 2446, 2452, 2453, 2454, 2455, 2526.

This is adaptive training-demonstration development, not an official score or
pristine held-out evaluation. Full Intellect-3 Logic environment mastery remains
unverified. No official question inputs, held answers, calibration or grouped-
holdout fitting/tuning were used. No neural optimizer steps were performed.

## New symbolic operation

The program retains only three color roles:

    host_color = 2
    piece_color = 5
    placed_color = 1

The connected host must cover a complete canvas edge. Its bounding box defines
the holes to cover. All separated piece components initially lie outside that
box. The solver removes their original locations and translates each original
oriented shape exactly once. Destination pieces must stay in bounds, avoid the
host and one another, and collectively cover every hole. They may extend beyond
the host box.

The input determines all geometry and placements. Learned program parameters
contain no piece shapes, positions, translations, source identity or target grid.
No rotation, reflection, scaling or clipping is allowed for individual pieces.

Deterministic depth-first search chooses the remaining piece with the fewest
collision-free candidates, breaking ties by input component order. Dead-end and
impossible-hole-coverage pruning do not discard valid placements. Every completed
assignment is considered until search finishes or two distinct footprints prove
ambiguity. Multiple assignments with the same footprint may agree.

The frozen limits are eight pieces, 64 cells per piece, 128 holes, 900 translation
attempts per piece, 100,000 entered search nodes and 648 program candidates.
Reaching a budget after finding a solution still refuses. Incomplete searches
cannot silently discard an interpretation during fitting.

## Source 2454 result

Both visible demonstrations fit the same color-role program, including when
either demonstration is omitted from fitting. The frozen current catalog refuses
these visible pairs.

| Demonstration | Pieces | Host holes | Candidates per piece | Entered nodes | Complete assignments |
|---|---:|---:|---|---:|---:|
| 1 | 3 | 8 | 8, 6, 1 | 11 | 1 |
| 2 | 4 | 12 | 5, 12, 9, 4 | 15 | 1 |

Each search finished exhaustively with one output footprint. The two inputs
required 326 and 438 enumerated top-left translations respectively.

Certificates retain input piece identities, translation vectors, destination
cells, holes, candidate counts and search statistics. A separate checker replays
one assignment without candidate generation or DFS: it checks shape preservation,
use-once, bounds, no overlap, complete hole coverage and output equality.
This checker proves placement validity, not uniqueness; full-search replay checks
the latter separately.

The standalone operator accepts 1/90 tasks; 60 have no consistent program and
29 have unsupported shape changes. Full and omitted-fold search audits preserve
failed interpretations. Full-fit audits include three no-complete-placement
outcomes; no registered-data search/candidate budget was exhausted. Synthetic
tests separately exercise ambiguity and budget exhaustion after a known solution.

## Integration and verification

All retained old and new module families must produce and agree at query time.
A refusal or disagreement refuses the joint prediction. No target-dependent
fallback was added. The old sources and both neural checkpoints remain unchanged;
affine and relational inference still share the same stateful neural runtime.

All **206 diagnostic tests passed**, including 17 new operator tests and eight
new integration tests. Coverage includes all four host edges, unseen piece
extent, identical-piece assignment consensus, ambiguous footprints, incomplete
search, no solution, unused pieces, structural bounds, corrupt certificates,
omitted-target isolation, input immutability, all eight module families, runtime
sharing and cross-family refusal. An independently generated Cartesian search
agrees with DFS on unique, ambiguous, identical-piece and impossible fixtures.

Separate complete invocations reproduced both saved results exactly:

- Standalone SHA-256:
  f16e5c134f7e997fa71aadbdfb7fe63142800aed7842e74c66d922e0fff376c6
- Hybrid v0.8 SHA-256:
  fbf7b85734b9f8c41f114f40184ad3b883bf7be6119a9b770f6adb88cd211f20

Atomic commits:

- Operator registration: 781497c.
- Operator implementation and tests: 0ede11f.
- Replayed operator result: ea4161e.
- Integration registration: 84a771e.
- Integration implementation and tests: f129b94.
- Replayed integration result: ab42e95.

The worktree is C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout.

Read-only result reproduction from that directory:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_notch_packing_v0_1 --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_hybrid_module_set_v0_8 --verify

Local hybrid interface:

    from pathlib import Path
    from research_gym.scripts.arc_hybrid_module_set_v0_8 import load

    module, _, _ = load(Path("configs/arc_hybrid_module_set_v0_8.json"))
    bundle = module.fit(demonstration_pairs)
    prediction, refusal_reason = module.predict(new_input_grid, bundle)

## What remains to train

This step codifies an additional experimental instance and yields verifiable
placement supervision. It does not show a model learning spatial search, selecting
the next operation, or mastering the environment. Existing neural cells still
learn local semantics; the new combinatorial search is symbolic.

A meaningful next neural experiment should learn placement decisions from a
registered synthetic generator with disjoint shape/layout groups, rather than
memorizing the two observed inputs. It should include valid and failed partial
states, unseen piece counts, shape families, orientations and color permutations.
Evaluate the controller from its own chosen placements, not teacher-forced states
alone, and report complete assignment success and search cost.

Compare a small shared Transformer against equal-budget MLP and deterministic
minimum-remaining-values search. If a model only ranks branches while exhaustive
search supplies correctness, claim improved search efficiency only, and require
an actual reduction relative to the already small 11/15-node baseline.
Do not silently use the certificate checker as a teacher that repairs predictions.
No such training protocol or generator has yet been registered or executed.

The existing frozen v0.3.1 comparison continues unchanged in its separate
phase5-frozen-closeout worktree. At the final read-only check on 2026-09-08,
supervisor 22248 and trainer 23076 were live on run 5 (single_visit seed 263,
40 epochs). Trainer CPU time was 4,963.52 seconds and working set 604,626,944
bytes. No files in that active worktree were changed during this step.

