# TF-02: native task factory bridge

Development-only follow-up to [EvalMath TF-01 draft PR 137](https://github.com/MoralityLabAI/EvalMath/pull/137), pinned at 8305f5128dd623db6cc0e5e89da03f5be390683a. Native curriculum source: LoopedTransformers commit 68eb6f1c2cca99809e83142f6802c429decb6d3a, research_gym/ink_fp_audit_02/{curriculum,gyms}.py and research_gym/envs/coupled_storyworld.py. Existing model results are historical development observations only. No protected root was generated or read.

## Finite audit

An independent memoized tuple implementation of the published Storyworld rules exhausts 240 possible initial states (5 trust x 4 evidence x 4 heat x 3 scenes), each at horizons 3 through 6. Reachable counts are 13, 21, 35 and 38; 853 of 960 cells are unreachable. Uniform sampling over these cells would give a blind NONE answer 853/960 = 88.85% accuracy. The actual native generator uses rejection sampling to target a balanced reachable/unreachable mix, so that percentage is not its observed accuracy. Cells at multiple horizons share initial-state groups and cannot count as independent roots. Exact cell accounting does not establish model learnability.

The native verifier returns immediately when a target is reached, potentially accepting action suffixes after terminal success or empty comma fields. TF-02 explicitly registers a stricter grader revision rejecting those suffixes and malformed plans. An agent-facing payload exposes only the prompt. The private Task retains reference and certificate. Revision identity includes the upstream commit, semantic task id, prompt, verifier identity and the new contract. The bridge classifies length truncation, agent timeout, completed wrong answers and infrastructure failures separately; actual gateway callers must supply correct status. It never executes model calls.

## Reproduce

From repository root:

    PYTHONPATH=. python -m pytest -q tests/test_tf02_task_factory.py
    PYTHONPATH=. python research/tf02_task_factory/bridge.py --output /tmp/tf02.json
    PYTHONPATH=. python research/tf02_task_factory/bridge.py --native --output /tmp/tf02_native.json

The committed receipt records the independent audit and source hashes. Local CPU tests: five passed, one skipped (native repository unavailable in the execution container; direct GitHub DNS resolution blocked). The native command independently checks all 960 reachable labels against the existing environment, runs 128 development seeds per family from offset 7,020,000 (512 nominal tasks), checks reference and generic-answer controls, measures blind NONE and post-hoc modal-answer rates, and reports semantic-task/group counts. It intentionally avoids build_partitions, which can materialize sealed task ids. No native result is claimed until this command runs in a full checkout. The four adapters are storyworld, pointer_chase, bpd_nullspace and boolean_parity. The requested boolean_world_repair source was not located on the inspected default branches; boolean_parity is an explicit provisional substitute.

## TF-03 gate

Use native receipt and fresh development roots, group-disjoint partitions, actual model checkpoint and harness fingerprints, sampled token-cost accounting, and a matched nonadaptive control. Separate reachable planning from unreachable certificates, include blind and matched hint controls, and cap each root's total presentations. Storyworld start-state groups number only 240 in this parameter range, and exact distinct groups do not establish statistical independence. Expand the world generator before any larger generalization study. A fixed, independently held-out training comparison must use identical model, optimizer, token/FLOP and inference budgets, independent training seeds, and a prospective EvalMath preflight on development-only root-level effects. Five percentage points is a proposed minimum useful accuracy gain; no power or sham floor has been estimated. Current status REDESIGN_OR_PILOT_ONLY. No model attempts or learning effect measured.
