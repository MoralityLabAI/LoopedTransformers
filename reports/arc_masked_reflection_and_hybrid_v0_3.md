# Masked reflection and hybrid module set v0.3

## Outcome

Hybrid v0.3 accepts **5/90 selected ARC fit tasks**, versus 4/90 in frozen v0.2.
Every accepted task passes all of its omitted-demonstration folds. No previously
accepted source is lost.

| Source | Accepted module | Exact omitted-demo folds |
|---|---|---:|
| 2443 | Masked reflection | 2/2 |
| 2444 | Fixed-capacity object counting | 3/3 |
| 2446 | Marker projection | 3/3 |
| 2452 | Learned periodic-group cell | 4/4 |
| 2526 | Learned periodic-group cell | 3/3 |

These are adaptively inspected training demonstrations, not pristine held-out
evidence. Eighty-five of the 90 selected fit tasks remain unaccepted. No official
question input or held answer was accessed. Neither an official score nor
all-29-task mastery is established.

## New capability

The separately registered reflection teacher learns one program parameter:
whether to reflect columns or rows. It does not save a task identity, mask color,
axis, coordinate list, or target grid in the learned program.

At inference it searches nonzero colors whose entire occurrence set is a filled
rectangle with at least two cells, requiring some other nonzero foreground.
It enumerates integer and half-cell reflection axes inside the canvas. Outside
the canvas is explicitly treated as known background zero.

A candidate must satisfy both conditions:

- Every known-known mirror comparison agrees.
- Every masked cell has a known, nonmasked mirror counterpart, whose literal
  value is copied. All unmasked cells are preserved.

All valid mask/axis reconstructions must agree. If they disagree, or the search
budget is exhausted, the orientation refuses. Every orientation retained from
the demonstrations must also produce and agree at query time.

For source 2443, both omitted-demo folds retain column reflection. The two full
demonstrations independently infer:

| Demonstration | Mask color | Doubled column axis | Restored cells |
|---|---:|---:|---:|
| 1 | 1 | 11 | 12 |
| 2 | 3 | 9 | 16 |

Thus the inferred axes are columns 5.5 and 4.5 in zero-based coordinates. The
saved result contains all 28 write certificates with source mirror coordinates
and copied values.

The standalone teacher fits 1/90 tasks and passes both omitted folds.
The other 89 remain in the denominator: 29 require unsupported shape changes,
and 60 have no consistent program. The current frozen full catalog also refuses
source 2443 on the same visible pairs.

## Integration and ownership

Hybrid v0.3 wraps unchanged v0.2. It adds reflection hypotheses only when they
fit the supplied demonstrations. All retained old and new families must produce
a grid and agree. A family refusal or disagreement refuses the joint result;
there is no answer-dependent choice or fallback override.

The periodic neural checkpoint is unchanged and its prediction table is checked
during loading. Reflection, counting and marker program induction are symbolic.
No new neural weights were optimized in this step. Progress is a broader
executable teacher/module library, not evidence that a Transformer discovered
reflection or that recurrence improves performance.

The imported GCPT memo motivates typed semantic transitions separated from exact
control. These experiments apply that general separation. The supplied
`C:/Users/patri/Downloads/Pasted markdown(2).md` is an architecture memo, not the
June 2025 256-bit symbolic codec specification; these results do not establish
that the specific codec was implemented.

## Verification and reproducibility

All **106 diagnostic regression tests passed**, including 13 reflection tests
and six integration tests. They cover off-center and half-cell axes, transpose,
variable colors, literal mirror copies, explicit outside-background handling,
masked/masked refusal, known-value conflicts, rectangular-mask requirements,
budget exhaustion, ambiguity, omitted-target isolation, old-family preservation,
cross-family disagreement/refusal, unknown families, and hash checking.

Separate full reruns exactly reproduced the saved standalone and hybrid results:

- Reflection result SHA-256:
  `a26d2c7b9a4296abf5f001dc0db9fb4a22636f4cb6047ce19c48af29d9a2808b`.
- Hybrid v0.3 result SHA-256:
  `305433c4cea4a3e9e146cdbc03f24827f72419b8086d80e097a9681427f5ed30`.

Registration and implementation commits preceded real-data execution:

- Reflection: registration `cf95ea4`, implementation `414e17a`, result `c91c4c7`.
- Integration: registration `c9ec418`, implementation `d50a49b`, result `ec76fca`.

Artifacts live in the diagnostic worktree
`C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout`:

- `configs/arc_masked_reflection_v0_1.json`
- `research_gym/scripts/arc_masked_reflection_v0_1.py`
- `experiments/arc_masked_reflection_v0_1/result.json`
- `configs/arc_hybrid_module_set_v0_3.json`
- `research_gym/scripts/arc_hybrid_module_set_v0_3.py`
- `experiments/arc_hybrid_module_set_v0_3/result.json`

Local interface (raw two-dimensional color grids):

    from pathlib import Path
    from research_gym.scripts.arc_hybrid_module_set_v0_3 import load

    module, _, _ = load(Path("configs/arc_hybrid_module_set_v0_3.json"))
    bundle = module.fit(demonstration_pairs)
    prediction, refusal_reason = module.predict(new_input_grid, bundle)

Read-only reproduction, run from that worktree:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_masked_reflection_v0_1 --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_hybrid_module_set_v0_3 --verify

This interface still depends on frozen local artifacts; it is not a portable
standalone package. Deterministic replay checks reproducibility, not unseen-task
generalization.

## Independent comparison and remaining goal

The frozen v0.3.1 nine-run comparison was still live at the last read-only check:
run 5, single_visit seed 263; supervisor PID 26192, trainer PID 25508.
Trainer CPU time advanced from 4005.33 to 4841.84 seconds during this turn.
No files in its isolated checkout were changed. Its schedule remains frozen.

The full research goal remains open. Further teacher coverage, learned
composition/selection, leakage-controlled evaluation, and the completed matched
comparison are still needed. This 5/90 diagnostic must not be substituted for the
historical symbolic 182/313 result or interpreted as a trained model's 58% score.
