# Relational shape multiplicity and hybrid module set v0.4

## Verified outcome

Hybrid v0.4 exactly fits **6/90 selected ARC fit tasks** and passes every
omitted-demonstration fold for those six. It adds source 2442 and loses none of
the five accepted tasks in frozen v0.3.

| Source | Module | Exact omitted-demo folds |
|---|---|---:|
| 2442 | Shape multiplicity | 3/3 |
| 2443 | Masked reflection | 2/2 |
| 2444 | Fixed-capacity object counting | 3/3 |
| 2446 | Marker projection | 3/3 |
| 2452 | Learned periodic-group cell | 4/4 |
| 2526 | Learned periodic-group cell | 3/3 |

All 90 selected tasks remain in the denominator; 84 remain unaccepted. These are
adaptively inspected fit demonstrations, not pristine held-out evaluation.
No official question input or held answer was accessed. All-29-task mastery and
an official neural benchmark score remain unproved.

## Why this capability was missing

The earlier object-rule experiments inspected unary features such as area,
dimensions and border contact. A depth-three tree could fit source 2442 but
failed omitted-demonstration checks.

The three visible demonstrations instead support a relational explanation:
objects with repeated shapes become color 1; the unique shape becomes color 2.
This relation is computed among objects within each input, not across stored
training examples. The shapes themselves change between demonstrations.

The new standalone teacher passes all three omitted folds. The current frozen
catalog also refuses these same visible pairs. This is additional visible-pattern
coverage, not evidence about an unobserved official question.

## Registered program family and uncertainty

Four policies were registered before execution:

- Compare normalized masks exactly, ignoring input color.
- Compare normalized masks exactly, including input color.
- Compare masks modulo all rotations/reflections, ignoring input color.
- Compare masks modulo all rotations/reflections, including input color.

Components are four-connected, monochrome, and exclude fixed background zero.
Each policy computes shape-signature multiplicity inside the input: exactly one
is unique; at least two is repeated. Training learns one nonzero output color
per class, requires both classes to have been observed, and requires different
class colors.

Programs contain only equivalence policy, color sensitivity and the two-class
output map. They do not store example shapes, coordinates, source IDs or observed
counts. Query execution preserves the background and recolors each component
uniformly.

All four policies remain consistent on source 2442, including every omitted
fold, with unique -> 2 and repeated -> 1. Consequently we do not claim that the
demonstrations determine rotation invariance or color sensitivity. If a query
makes surviving policies disagree, prediction refuses. Synthetic tests exercise
both of those ambiguity cases.

The standalone result is 1/90 accepted. Its other 89 full-fit refusals are:

| Reason | Tasks |
|---|---:|
| Background changes | 48 |
| Shape changes | 29 |
| Nonuniform component recoloring | 8 |
| Foreground erasure | 2 |
| More than 64 components | 1 |
| No consistent program | 1 |

These representation limits and the component cap were frozen before execution.

## Integration and verification

Hybrid v0.4 wraps unchanged v0.3. Multiplicity joins a prediction only if its
retained programs fit the supplied demonstrations. Every retained family must
produce and agree. Old-family refusal cannot be overridden by the new family,
and vice versa. Unknown family names refuse.

The periodic neural checkpoint and all prior components remain frozen and are
hash-checked during loading. This step trained no new neural weights: the new
shape comparisons and class assignment are symbolic teacher execution.

All **123 diagnostic regression tests passed**, including 11 multiplicity tests
and six integration tests. Coverage includes normalized and dihedral signatures,
synthetic omitted-shape inference, triplicate objects, literal recoloring traces,
input immutability, class conflicts, incomplete evidence, constant-target
rejection, structural boundaries, incomplete-search refusal, component budgets,
omitted-target isolation, both forms of policy ambiguity, preservation of all five
module families, cross-family refusal and artifact identity checks.

Separate complete reruns reproduced the saved results exactly:

- Standalone multiplicity SHA-256:
  `3935f3c0e921c01b6ad9c299ff8de0a546bda683a18df6e5d2b55e1531c4decb`.
- Hybrid v0.4 SHA-256:
  `0a5dbfbbad278941bfba6f0637b3108348b17358be1ebc1d0a7b5485df1e3367`.

Deterministic replay is a reproducibility check, not an unseen-task guarantee.

## Artifacts and commits

Diagnostic worktree:
`C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout`.

- Multiplicity registration `1d4887b`, implementation `db56259`, result `f0c98a9`.
- Hybrid registration `d7b2179`, implementation `25cdba3`, result `38ad032`.

Files:

- `configs/arc_shape_multiplicity_v0_1.json`
- `research_gym/scripts/arc_shape_multiplicity_v0_1.py`
- `experiments/arc_shape_multiplicity_v0_1/result.json`
- `configs/arc_hybrid_module_set_v0_4.json`
- `research_gym/scripts/arc_hybrid_module_set_v0_4.py`
- `experiments/arc_hybrid_module_set_v0_4/result.json`

Local interface, using raw two-dimensional color grids:

    from pathlib import Path
    from research_gym.scripts.arc_hybrid_module_set_v0_4 import load

    module, _, _ = load(Path("configs/arc_hybrid_module_set_v0_4.json"))
    bundle = module.fit(demonstration_pairs)
    prediction, refusal_reason = module.predict(new_input_grid, bundle)

Read-only reproduction from that worktree:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_shape_multiplicity_v0_1 --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_hybrid_module_set_v0_4 --verify

The loader still depends on frozen local artifacts; this is not a portable
standalone package.

## Next neural question and remaining goal

The existing v0.6 trained stateful cell exposes literal XOR, inversion, AND and
OR register transitions. Its saved typed and masked-control checkpoints are
present under `experiments/verified_reasoning_rollout_v0_6/`.

A concrete next experiment is to compile shape-bit equality, comparison
accumulation, and repeated-match accumulation into those trained transitions.
This would test whether a previously trained semantic cell transfers from its
synthetic programs to an ARC relational module. It would not establish that the
cell discovers the program: component extraction, shape normalization, legal
addressing and scheduling would remain exact runtime responsibilities.

That experiment has **not yet been registered or run**. It must freeze the
compiler, checkpoints, all typed/control seeds, execution budgets and evaluation
before execution; use literal predicted state with no oracle correction; retain
controls and failure outcomes; and keep omitted targets isolated. A new neural
claim requires measured results from that experiment, not this symbolic report.

The independent frozen nine-run comparison remains live on run 5,
single_visit seed 263. At the final read-only observation, supervisor PID 26192
and trainer PID 25508 were present; trainer CPU time had advanced from 5160.84
to 6246.44 seconds during this turn. Its active checkout was not changed.

The full objective remains open. Neither these six fit tasks nor the historical
symbolic 182/313 result proves a trained model can master the entire environment.
