# PLATO-DYN-07: incremental semantic evidence and architecture controls

Executed on CPU. Exploratory follow-ups using eight frozen DYN-06 GRUs and 12 fresh attention models. Fresh 512 validation and 768 test graphs exclude all previous DYN-06 calibration, validation, and test graphs and the original training topology residue class. Same roots reused across models. No case-level independence claim.

## Replay

Stage DYN-06 run.py, gate_eval.py and eight 1500-update checkpoints in a directory with the weights in output/. Use --source to point to that directory.

    python evidence.py --out evidence.json
    python selective.py --source ../plato_dyn_06 --out selective.json
    for seed in 710 711 712 713 714 715 716 717; do
      python structured.py --source ../plato_dyn_06 --out structured-output --seed "$seed"
    done
    python structured.py --source ../plato_dyn_06 --out structured-output
    for seed in 720 721 722 723; do
      python attention.py --source ../plato_dyn_06 --out attention-output --seed "$seed"
    done
    python attention.py --source ../plato_dyn_06 --out attention-output

The complete downloadable archive contains raw per-case masks, 12 new weights, training receipts, and full summary. The combined attention command hit its time limit after the four checkpoint saves; evaluation was run separately.

## Online evidence protocol

Maintain pointer, partial successor map and a correct immutable source snapshot. WRITE sets the local value; START sets the pointer; FOLLOW fetches an original edge only if absent. Cached values equal the current full graph, and absent values are unmodified original edges. Induction on action words proves exactness. Every edge first read before local overwrite requires one original-edge query for an exact solution over all compatible source completions. This bound assumes the original-edge-value query interface, not arbitrary encodings.

177957 exhaustive three-node length-three state/word combinations and 120000 sampled length-24 episodes at sizes 4,6,8,16: lazy, orbit-preload and eager modes exactly matched an independent full-state reference. At 16 nodes in the mixed condition, lazy transfer averages about 5.35 original values rather than 16. Modeled pointer and addressed-query payload is 46.77 versus 68 bits. Smaller graphs can lose the bit advantage. No actual network timing, framing, authentication or optimal orbit encoding evaluated.

## Frozen GRU cohort

Read-only exact test traces (n=6144): native 3053, sparse self-replay 4192, decoded symbolic 6144. Validation-only threshold search over orbit length and minimum native confidence: 25% cap gives 3640 successes and 1320 test replays (612 repairs,25 regressions); 50% cap gives 4061 successes and 2770 replays (1067 repairs,59 regressions). The native rollout is required; offline evaluation runs both arms, so intervention frequency is not measured time saving. Validation cap does not guarantee a test cap or calibrated probabilities.

24-action mixed-policy FOLLOW-only trace scoring: native 467, one-shot sparse 309, online one-edge neural replay 6143, decoded symbolic 6143, n=6144. Online controller independently maintains decoded graph semantics and receives only the current action. It reconstructs one current edge and pointer before FOLLOW, then invokes the neural transition. It adds 184816 recurrent reconstruction operations and already computes the result symbolically. Direct symbolic solver dominates this toy domain; no claim of autonomous neural repair or matched wall-clock speedup.

## Architecture controls

Eight 16-dimensional slot-addressed attention models (300 updates) explicitly route WRITE and START and learn FOLLOW retrieval. Four width-48 unstructured recurrent attention models (600 updates) use two-token attention and MLP. Each cohort checks 1996800 training state occurrences under the same never-exposed residue-2 restriction. Slot-addressed models reach 512/512 validation each; all native/transport/replay arms achieve 6144/6144 on test. This strong task-specific positive control has a ceiling effect and does not qualify the unstructured GRU. Unstructured attention validation 139,124,142,130/512 fails the 90% gate. Test n=3072: native 846, ridge 822, sparse 1203, redundant padding 1026, irrelevant padding 526, full replay 856, decoded symbolic 3072. Graph state decodes exactly in every case. Two dyads, shared roots, unmatched architectures and training budgets. The new architecture tests continuation rather than a new factual-recipient counterfactual contrast.

## Next gate

Move to tasks where verifying a candidate is cheaper than constructing it, or the learned transition law is unavailable. Compare native, decode-and-solve, symbolic retrieval, sparse replay, continuous activation patch, and uncertainty-aware routing under matched CPU/token budgets. Measure actual total cost and unrelated-behavior preservation. Baby Goblin native weights/runtime were absent; no checkpoint intervention was executed. Original unstructured competence gate, CI, and Lean replay remain outstanding.
