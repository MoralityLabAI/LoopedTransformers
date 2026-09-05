# Fixed-capacity counting and hybrid module set v0.2

Verified on 2026-09-05 UTC.

## Outcome

The integrated hybrid system now exactly fits **4/90 selected ARC fit tasks**,
and all four pass every omitted-demonstration fold. It preserves all three
previous fits and adds source 2444 through a shape-changing counting operation.

| Source | Module | Exact omitted-demo folds |
|---|---|---:|
| 2444 | Fixed-capacity object counting | 3/3 |
| 2446 | Marker projection | 3/3 |
| 2452 | Learned periodic-group cell | 4/4 |
| 2526 | Learned periodic-group cell | 3/3 |

No official question input or held answer was accessed. These are adaptively
inspected training demonstrations, not pristine held-out evidence or an official
score. All-29-task mastery remains unverified.

## Negative predecessor and corrected hypothesis

Count-bar v0.1 hypothesized one output slot per selected object. It recovered
0/90 tasks and was preserved as a negative result. On source 2444, the selected
non-singleton counts are:

| Demonstration | Color-1 blocks | Color-2 blocks | Output |
|---|---:|---:|---|
| 1 | 2 | 3 | 11000 |
| 2 | 4 | 2 | 11110 |
| 3 | 4 | 3 | 11110 |

Total block count varies, but output capacity stays five. That evidence motivated
a separately registered v0.2 grammar: count one learned color (or all selected
objects), emit a learned mark for the count, and fill the remaining slots with a
different learned padding symbol. Capacity, orientation and prefix/suffix
placement are learned from demonstrations. Overflow refuses rather than clipping;
a zero count emits all padding.

This is supervised symbolic program induction, not new neural optimization.
The program contains no source ID, stored target grid, input coordinates or
memorized observed count. Unlike v0.1, it intentionally includes a learned fixed
capacity, as declared before executing the v0.2 experiment.

## Learned rule and remaining ambiguity

For source 2444, all surviving programs specify:

- Capacity five, row orientation.
- Count color-1 components.
- Put that many ones at the beginning, then pad with zeros.

Three selectors survive: non-singleton components, components of area four, and
solid two-by-two components. All agree on the available demonstrations, including
every omitted fold. If a new input contains a color-1 shape on which these
selectors disagree, the system refuses rather than choosing a selector by order.

The current frozen catalog also attempts synthesis on those same visible pairs
and refuses them as outside its DSL. This is new visible-pattern coverage relative
to that catalog, not a verified improvement on an unobserved question.

The standalone v0.2 learner accepts 1/90 tasks; 88 have non-bar targets and one
exceeds the registered output-symbol limit. They remain in the denominator.

## Integration and regression checks

Hybrid v0.2 extends the fixed v0.1 interface without changing its periodic weights
or marker code. It retains counting hypotheses only when they fit the supplied
demonstrations. Every retained family must produce a grid and agree; a refusal
or disagreement in any family refuses the overall prediction.

The integration reloads and verifies the same Transformer checkpoint and all
frozen component hashes. Its accepted sources are [2444,2446,2452,2526], versus
[2446,2452,2526] previously. No prior accepted source is lost.

This remains a hybrid system: neural periodic-group decisions, symbolic marker
program learning/execution, and symbolic counting program learning/execution.
There is no claimed neural model-selection advantage.

## Verification

All **87 diagnostic regression tests** passed. The new tests cover output shape,
learned capacity and padding, irrelevant-color counts, zero and overflow behavior,
column/suffix execution, omitted-target isolation, incomplete search refusal,
unknown colors, selector disagreement and preservation of existing module families.

One initial positive synthetic fixture was legitimately underdetermined when a
demonstration was omitted: noise-color counting and intended-block counting both
fit the remaining evidence. The learner correctly refused. That fixture is now an
explicit ambiguity-refusal test; the positive fixture uses a third distinguishing
example. No real-data result was used to disable the refusal behavior.

Full deterministic reruns reproduced all saved results:

- Count-bar v0.1 SHA-256:
  `92d30aad89fba2b64e3209f987cae9c19280b64f1248955c3605c2806d954521`.
- Count-bar v0.2 SHA-256:
  `38776f75e6ab96a61d1158f98d84c7ff657ca1647330e5a732e7727a8ebc0faa`.
- Hybrid v0.2 SHA-256:
  `d136bdd66cdd1830abbe3021c971d467ed5f7d64befde15dc305e15bcea2b65c`.

The v0.1 evaluator was generalized for reuse; its original negative result was
reproduced after that refactor. Full reruns establish deterministic reproduction
of the implementations, not a proof of unseen-task generalization.

## Artifacts and commits

- Count v0.1: registration 5a0eb9f, implementation 557373a, result 0821fe8.
- Count v0.2: registration 7ee2a25, implementation 3a8b54f, result b757386.
- Hybrid v0.2: registration a0038b7, implementation cc02f3b, result 0f6a86d.

Files:

- `configs/arc_object_count_bar_v0_1.json`
- `configs/arc_object_count_bar_v0_2.json`
- `research_gym/scripts/arc_object_count_bar_v0_1.py`
- `research_gym/scripts/arc_object_count_bar_v0_2.py`
- `experiments/arc_object_count_bar_v0_1/result.json`
- `experiments/arc_object_count_bar_v0_2/result.json`
- `configs/arc_hybrid_module_set_v0_2.json`
- `research_gym/scripts/arc_hybrid_module_set_v0_2.py`
- `experiments/arc_hybrid_module_set_v0_2/result.json`

Local interface:

    from pathlib import Path
    from research_gym.scripts.arc_hybrid_module_set_v0_2 import load

    module, _, _ = load(Path("configs/arc_hybrid_module_set_v0_2.json"))
    bundle = module.fit(demonstration_pairs)
    prediction, refusal_reason = module.predict(new_input_grid, bundle)

Read-only reproduction from the diagnostic worktree:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_object_count_bar_v0_2 --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_hybrid_module_set_v0_2 --verify

## Remaining work and long comparison

Eighty-six of these 90 refused ARC fit tasks remain outside the accepted module
set. General spatial/object relations and richer output construction remain
uncovered; the current progress must not be substituted for the full mastery goal.

The independent frozen v0.3.1 comparison was confirmed live during this turn:
actual trainer PID 25508 on run 5, `single_visit` seed 263, with supervisor
PID 26192. At the last observation its CPU time had advanced to 2,559.69 seconds.
No files in that active isolated worktree were changed by this module development.
Its remaining schedule stays frozen.
