# TraceFixer Interface Contract for Resource-Aware Inference Recurrence Control (Phase H)

> **Publication scope amendment (2026-12-15):** [PUBLICATION_SCOPE.md](PUBLICATION_SCOPE.md) supersedes broader mathematical, empirical and verifier-economic interpretations in this historical document. Original receipts are preserved.

**Target downstream integration:** [`MoralityLabAI/TraceFixer`](https://github.com/MoralityLabAI/TraceFixer) (offline, deterministic workflow mapping, bounded specification coverage, and authorization-enforced small-model safety).  
**Companion algebra:** [`docs/lsa_inference_controller_v1.md`](../../docs/lsa_inference_controller_v1.md) (`K = (Z, A, nu, d, ell)`) and [`lsa/retrofit.py`](../../lsa/retrofit.py).  
**Companion executable demo:** [`research/loop_utility_01/tracefixer_demo.py`](tracefixer_demo.py).

---

## 1. Non-Negotiable Authority & Safety Invariants

1. **Zero Authority Escalation from Latent Compute:** No transition advancing `t_rec` (recurrence depth) or `t_obs` (internal probes, margins, spectral summaries) may mutate TraceFixer's certified specification lattice, authorization state, or tool-execution guard.
2. **External Verification Authority:** Only an environment-owned, deterministic verifier `V(workflow_input, candidate_output) -> VerifierVerdict` advancing `t_ver` may certify a proposal (`CERTIFIED_BASELINE`, `CERTIFIED_REPAIR`) or refine the public candidate lattice via meet (`alpha <- alpha /\ q_ver`).
3. **Zero Verified Regressions under Sound Verifiers:** If `V(x, y_base) == CERTIFIED_BOUNDED`, the controller MUST commit `y_base` immediately without escalating to recurrence. If escalation occurs after `V(x, y_base) == REFUTED_BOUNDED`, the controller commits a candidate `y_a` ONLY when `V(x, y_a) == CERTIFIED_BOUNDED`; otherwise it rolls back and emits explicit `FALLBACK_UNRESOLVED` (never silently commits an unverified regression).
4. **No Refund on Rollback:** Discarded candidate rollouts restore residual/KV/branch state cleanly (`snapshot_restore`), but every expended `t_rec`, `t_obs`, `t_ver`, layer visit, and verifier call stays permanently charged in the immutable receipt ledger.
5. **Strict Scope Boundary:** This reliability guarantee holds **strictly** for workflows equipped with a sound, independent external verifier (e.g., exact arithmetic, symbolic state machines, schema/authorization checkers, Lean proof kernels). On open-domain unverified tasks (`V` unavailable or incomplete), recurrence reverts to the unverified recurrence lottery governed by the Lean-verified TV and costed-observation obstructions.

---

## 2. Typed Request / Response Wire Contract (JSON Schema v1)

### 2.1 `InferenceControlRequest`
```json
{
  "schema_version": "tracefixer.loop_ctrl.v1",
  "case_id": "string",
  "root_id": "sha256-hex",
  "workflow_family": "arithmetic_chain | symbolic_state | workflow_spec",
  "checkpoint_provenance_sha256": "sha256-hex",
  "budget": {
    "max_extra_layers": 48,
    "max_coda_calls": 4,
    "max_verifier_calls": 4,
    "max_wall_ms": 2000.0
  },
  "escalation_schedule": [
    {"arm_id": "euler_win_k2", "window": [15, 18], "K": 2, "granularity": "window", "integrator": "euler", "beta": 0.0},
    {"arm_id": "anch_win_k2_b05", "window": [15, 18], "K": 2, "granularity": "window", "integrator": "anchored_euler", "beta": 0.5}
  ],
  "cache_semantics": "cache_disabled_prefill | kv_snapshot_restore",
  "verifier_id": "deterministic_ast_arithmetic_v1 | symbolic_trace_interpreter_v1",
  "deduplicate_proposals": true
}
```

### 2.2 `InferenceControlReceipt` (Immutable Trace Record)
```json
{
  "schema_version": "tracefixer.loop_ctrl.v1",
  "case_id": "string",
  "root_id": "sha256-hex",
  "status": "CERTIFIED_BASELINE | CERTIFIED_REPAIR | FALLBACK_UNRESOLVED | BUDGET_EXHAUSTED | VERIFIER_UNAVAILABLE",
  "committed_arm": "baseline | euler_win_k2 | ...",
  "committed_proposal": "string",
  "baseline_proposal": "string",
  "clocks": {
    "t_rec": 16,
    "t_obs": 2,
    "t_ver": 2
  },
  "resource_ledger": {
    "prelude_layers": 15,
    "window_layers": 12,
    "coda_layers": 34,
    "head_calls": 2,
    "verifier_calls": 2,
    "rejected_window_layers": 4,
    "rejected_coda_layers": 17,
    "scratch_bytes": 655360,
    "wall_ms": 48.2
  },
  "interventions": [
    {
      "step": 1,
      "arm_id": "euler_win_k2",
      "proposal": "B",
      "verifier_verdict": "REFUTED_BOUNDED",
      "action": "ROLLBACK_REJECTED",
      "residual_digest": "sha256-hex"
    }
  ],
  "receipt_sha256": "sha256-hex"
}
```

---

## 3. Recommended Integration Pattern for TraceFixer

1. **Baseline-First Fast Path:** Run standard `K=1` inference (`P + U_I + C + q`) while retaining the shared prelude state `z_pre` (and stage-0 endpoint `U_I(z_pre)` for zero-extra-layer anchor reuse) only until `V(x, y_base)` returns. On passing inputs, drop `z_pre` immediately — zero extra transformer compute is spent.
2. **Verifier-Gated Escalation (Not Confidence-Only Gating):** Empirical evidence from Phases D–E shows that without an external verifier, confidence/geometric/spectral selectors struggle to separate repairs from regressions reliably across families. In TraceFixer workflows where a fast deterministic verifier exists, **replace unverified neural gating with verifier-gated escalation** (`t_ver` before extra `t_rec`).
3. **Proposal Deduplication:** Before invoking an expensive verifier (`t_ver`), deduplicate candidate proposals against previously rejected proposals in the current episode (`DEDUP_REJECT`), saving verifier compute when damped recurrence leaves the discrete answer unchanged.
4. **Budget-Bounded Cascade & Clean Fallback:** Order candidate arms by empirical marginal repair-per-layer efficiency (e.g., `euler_win_k2` -> `anch_win_k2_b05` -> `euler_win_k3` -> `euler_lay_k2`), stopping immediately on the first `CERTIFIED_BOUNDED` match or when remaining budget `B` is exhausted.
5. **Status Vocabulary Alignment:** Align terminal statuses directly with `TRACE-FSC-01` (`CERTIFIED_BOUNDED`, `REFUTED_BOUNDED`, `INCONSISTENT`, `UNKNOWN`) so downstream TraceFixer audit harnesses consume receipts with zero schema translation.
