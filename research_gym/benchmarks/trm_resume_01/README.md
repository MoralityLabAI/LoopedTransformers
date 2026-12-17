# TRM-RESUME-01: foundational logic and deterministic episode recovery

## Scope

CPU-only environment pilot inspired by persistent RL sandbox checkpoints. This is a self-contained standard-library environment, not a neural TRM trainer or a port of Prime-RL. No pretrained checkpoints, network services, GPU, or protected cohorts are needed.

- Public input: initial four-bit register and ordered AND/OR/XOR/NOT/ROL instructions.
- Actions: advance with a proposed register value, repair the current register, or stop.
- Terminal success requires all instructions to have been advanced through and the submitted value to equal the exact reference result.
- Reward: 100 for successful termination minus one per action. A wrong stop or exhaustion receives only the incurred costs.
- The reference policy can repair a deliberately corrupted state. It has access to the exact trace and is a structural ceiling.
- Snapshot: deterministic generator root, depth, budget, policy version string, action history and derived state, with canonical JSON and SHA-256. Restore reconstructs the entire trajectory and rejects inconsistent state even if its checksum was recomputed. This is integrity checking, not authentication. A valid alternative trajectory is not a tamper-detection failure.

## Replay

From this folder run:

    python gym.py --self-test
    python -m py_compile gym.py

Local environment: CPython 3.13.5, Linux x86_64.
Base commit: 68eb6f1c2cca99809e83142f6802c429decb6d3a.
Gym source SHA-256: 8a2024722715437ce2d88775d359f3dfed74241300891e8f1747e10c4cf105ac.
Gym Git blob SHA-1: 171dfdfb9da5d7dbff73144373328595b435542d.
Receipt SHA-256: 0d4506e292a5266b058500f45d7f861b470fafd58948a0ffb2f27e0653ff7c50.

Local self-test and py_compile passed. The receipt contains 1,280 exhaustive operation/operand comparisons against an independent bit-list evaluator, 2,368 replay cuts across 64 development root IDs and four depths (256 root-depth episodes), 256 one-bit-corruption repair episodes, and five negative/edge checks. The cuts and depths are repeated measurements within roots. These are deterministic engineering checks; there is no estimated neural effect or population confidence claim.

## Limits and next decision

This is the first environment-level milestone. Policy version is metadata, not a policy-state checkpoint; weights, optimizer, rollout RNG and trainer resume are unimplemented. The full program is visible and terminal-only scoring allows intermediate shortcuts, so success alone cannot establish that a neural policy learned the intended primitives. Add a separate strict trace endpoint and direct-answer baseline before interpreting recurrent behavior. The oracle already solves the finite task.

Next: TRM-LOGIC-02 development-only. Build a tiny weight-tied CPU recurrent policy and a parameter-matched untied/feedforward baseline on freshly allocated task roots. Freeze a train/dev split by generator root and audit duplicate tasks. Score exact final correctness, exact prefix trace, corruption recovery, action count and early-stop failure; report accuracy/compute curves and the exact analytical ceiling. Compare learned stopping to fixed-depth and matched-cost stopping controls. Start with a small supervised primitive/trace smoke; gate any larger training run on fidelity and a registered independent-root causal contrast. Use the EvalMath mechanistic-resolution preflight before empirical claims. A proposed 5 pp correctness improvement at matched action budget is a planning target, not a measured effect. Matched-sham calibration, empirical power, confirmation roots and native TRM integration remain unmeasured; no confirmation authorized. No existing sealed data was accessed.

## Evidence

Exact finite primitive validation and deterministic engineering replay. Zero trained models. Zero empirical causal comparisons. No hosted CI or repository-wide tests claimed by this receipt. Preserve this source and raw receipt independently of future model experiments.
