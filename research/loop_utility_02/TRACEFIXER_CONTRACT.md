# TraceFixer Certified Proposal Search Integration Contract (LU02 Phase F)

**Status:** Draft v1.0 (Development-Qualified Offline Contract; NOT Production-Endorsed for Autonomous Unverified Execution)  
**Canonical Algebra Basis:** `LSA-02CSP` ([lsa/certificate_search.py](file:///E:/loop-utility-02/lsa/certificate_search.py))  
**Reference Controller:** `BoundedSearchController` ([controller.py](file:///E:/loop-utility-02/research/loop_utility_02/controller.py))  
**Formal Proof Basis:** 13 Lean 4.36.0 kernel theorems ([LoopUtility02.lean](file:///E:/loop-utility-02/research/loop_utility_02/lean/LoopUtility02.lean), 0 `sorry`, 0 custom axioms)

---

## 1. Purpose and Commercial Boundary

This contract specifies a reusable, bounded, verifier-gated interface for integrating offline neural, recurrent, and hybrid certificate-proposal generators into **TraceFixer** workflows where **constructing a valid certificate is materially more expensive than checking one** ($\Gamma(x) = C_{\text{construction}}(x)/C_{\text{verification}}(x) \gg 1$).

### Critical Scope Separation: Certificate Validity vs. Specification Coverage

> [!IMPORTANT]
> **Certificate validity is strictly weaker than task correctness.**  
> A terminal status of `CERTIFIED` establishes **only** that the returned inert candidate $y$ passed the exact pinned checker $V$ for the fixed specification identity $x$ (`spec_sha256`, `checker_sha256`). It does **not** certify that:
> 1. The specification $x$ captures all unstated operational, security, performance, or business requirements;
> 2. The checker $V$ is free of modeling omissions outside its declared formal contract; or
> 3. Any downstream non-formalized side effects are safe.
>
> TraceFixer MUST display **Specification Coverage** (what invariants $V$ actually checks) as a first-class metadata field separate from **Certificate Validity** (`CERTIFIED` / `UNRESOLVED`).

---

## 2. Non-Negotiable Security & Authority Invariants

Backed by Lean 4 theorems `sound_acceptance_cascade`, `cascade_resource_conservation`, `baseline_preserved_when_checker_accepts`, `incomplete_verifier_abstention_obstruction`, and `reject_dedup_no_refund_and_unknown_uncached`:

1. **Immutable Specification and Checker Identity (`SpecIdentity`):**
   - Before any proposal is generated, TraceFixer pins an immutable identity tuple:
     `(instance_id, family, root_id, spec_sha256, checker_id, checker_version, checker_sha256)`.
   - Neither the neural model nor the search controller may mutate the specification, relax tolerances, edit test suites, or substitute checkers.
2. **Strictly Inert Model Proposals:**
   - Model outputs are parsed exclusively as inert data (strict JSON primitives or sanitized proof-tactic text) via `parse_inert_certificate`.
   - Dynamic execution (`eval`, `exec`, shell expansion, network calls, filesystem writes) inside parsers or checkers is forbidden.
   - Formal proof checkers (e.g., Lean 4 kernel) MUST enforce a pre-kernel sanitizer rejecting `sorry`, `axiom`, `admit`, `import`, `#eval`, `native_decide`, `unsafe`, `implemented_by`, and `@[extern]`, followed by post-compilation `#print axioms` verification allowing only standard core axioms (`propext`, `Quot.sound`, `Classical.choice`).
   - *Live Phase D validation:* During the RTX 3050 tournament, `Qwen3-0.6B` and `Basil-1B` triggered the forbidden-token sanitizer repeatedly (`1` time on Qwen, `>50` times across Basil arms), demonstrating that pre-kernel sanitization is operationally mandatory, not merely theoretical.
3. **Authoritative Tri-State Verdicts (`PASS`, `REJECT`, `UNKNOWN`):**
   - `PASS`: Sound acceptance; search halts immediately and emits `CERTIFIED`.
   - `REJECT`: Definitive falsification under the pinned `full_dedup_scope()` (`spec_sha256` + `checker_sha256` + `checker_version`). Cached in the rejection table so duplicate candidates skip redundant checker calls, **without ever refunding** prior generation, recurrence, tokenization, or wall-clock costs.
   - `UNKNOWN`: Transient timeout, resource-limited checker refusal, or incomplete decision procedure. **NEVER cached** as a definitive rejection and **NEVER** treated as `PASS`. May be retried under remaining budget.
4. **Explicit Terminal Statuses & Baseline Authority Separation:**
   - `CERTIFIED`: At least one inert candidate received `PASS` from the pinned checker.
   - `UNRESOLVED`: Search terminated cleanly (e.g., proposal cap reached or solver proved unsatisfiability) with zero `PASS` verdicts. `certified_candidate` MUST be `null`.
   - `BUDGET_EXHAUSTED`: Hard resource cap (`max_wall_ms`, `max_proposals`, `max_verifier_calls`, `max_tokens`, or `max_loop_stages`) expired before any `PASS`.
   - `VERIFIER_UNAVAILABLE`: Checker binary/service failed pre-flight health check; fail closed immediately with zero certified claims.
   - **Baseline Preservation Rule:** An uncertified `baseline_diagnostic` may be logged for telemetry only and MUST NEVER be promoted to `CERTIFIED` or returned as a verified fix (`baseline_was_certified = false`).
5. **No-Refund Three-Clock Ledger:**
   - Every attempt irreversibly charges `(t_rec, t_obs, t_ver)` clocks and wall-clock sub-ledgers: `prompt_wall_ms`, `decode_wall_ms`, `recurrence_wall_ms`, `coda_wall_ms`, `verify_wall_ms`, `serialize_wall_ms`, `rollback_wall_ms`, `tokens_generated`, `loop_stages_executed`, and `peak_vram_mib`.

---

## 3. Wire-Level Interface Contract

### 3.1 Request Payload (`TraceFixerSearchRequest`)

```json
{
  "schema_version": "tracefixer.lu02.request.v1",
  "spec_identity": {
    "instance_id": "string",
    "family": "string",
    "root_id": "string",
    "spec_sha256": "64-hex-sha256",
    "checker_id": "string",
    "checker_version": "string",
    "checker_sha256": "64-hex-sha256"
  },
  "spec_coverage_declaration": {
    "checked_invariants": ["string"],
    "unchecked_assumptions": ["string"]
  },
  "budget": {
    "max_proposals": 6,
    "max_verifier_calls": 6,
    "max_tokens": 384,
    "max_loop_stages": 1536,
    "max_wall_ms": 6000.0
  },
  "routing_policy": "symbolic_first_then_neural"
}
```

### 3.2 Deterministic Receipt Payload (`TraceFixerSearchReceipt`)

Directly serialized from `SearchReceipt` ([controller.py](file:///E:/loop-utility-02/research/loop_utility_02/controller.py)):

```json
{
  "schema_version": "tracefixer.lu02.receipt.v1",
  "instance_id": "string",
  "contract_hash": "64-hex-sha256",
  "dedup_scope_sha256": "64-hex-sha256",
  "status": "CERTIFIED | UNRESOLVED | BUDGET_EXHAUSTED | VERIFIER_UNAVAILABLE",
  "certified_candidate": "inert-json-or-string-or-null",
  "baseline_diagnostic": "inert-json-or-string-or-null",
  "baseline_was_certified": false,
  "clocks": { "t_rec": 0, "t_obs": 0, "t_ver": 0 },
  "time_to_cert_ms": "float-or-null-censored-at-budget",
  "total_wall_ms": 0.0,
  "decode_wall_ms": 0.0,
  "verify_wall_ms": 0.0,
  "proposals_attempted": 0,
  "distinct_proposals": 0,
  "dedup_reject_hits": 0,
  "parse_failures": 0,
  "unknown_verdicts": 0,
  "tokens_generated": 0,
  "loop_stages_executed": 0,
  "peak_vram_mib": 0.0,
  "attempts": []
}
```

---

## 4. Economic Routing Policy & Workflow Classification

Empirical findings from Phase C (CPU search-verification asymmetry audit) and Phase D (live RTX 3050 tournament across `Qwen3-0.6B`, `Basil-1B`, and `Basil-1B-TSD`) directly dictate TraceFixer's routing architecture:

### 4.1 Mandatory Routing Hierarchy: **Symbolic-First, Never Small-Neural-First**

Phase D proved empirically that putting a frozen small neural proposer (`0.6B–1B`) **ahead** of a conventional solver/repair engine (`G_qwen_hybrid` vs `A_best_conventional`) is **economically destructive**:
- On the 50-root live tournament, neural-first `G_qwen_hybrid` lost **`-16.0 pp`** verified solve coverage (`72.0%` vs `88.0%`, exact McNemar `p = 0.0078`) and increased mean wall-clock cost by **`+314.1%`** (`4,843.5 ms` vs `1,169.6 ms`) because paying `~2.5–3.3s` for an uncertified neural step-0 starved downstream symbolic/tactic search of wall budget.
- Conversely, running a bounded conventional symbolic solver **first** (with a short deterministic time slice, e.g., `50–250 ms` for combinatorial families or a fast tactic prefix for formal proofs) solves **100%** of tractable instances in `< 90 ms` at `0 MiB` VRAM before ever waking a GPU!

### 4.2 Workflow Classification Matrix for Frozen Small Models (`0.6B–1B`)

| Workflow Class | Representative Families | Empirical $\Gamma(x)$ & Symbolic Status | Defensible Advantage for Frozen Small Models (`0.6B–1B`)? | Recommended TraceFixer Architecture |
|---|---|---|---|---|
| **Class 1: Conventional-Dominant Combinatorial** | Graph coloring ($n \le 75$), Exact cover ($U \le 45$), Scheduling ($n \le 24$), Random 3-SAT ($n \le 100$) | $\Gamma \in [10^1, 10^3]$, conventional solvers hit `80–100%` in `0.1–26 ms` | **NO (Strongly Refuted).** Neural latency alone (`1–3s/proposal`) exceeds total symbolic solve time by `100×–10,000×`. | Pure conventional solvers (DSATUR, Algorithm X, CP-MRV, WalkSAT, HiGHS MILP) with zero GPU dispatch. |
| **Class 2: Needle-in-a-Haystack Exact Arithmetic** | Subset Sum (`medium n=24` 24-bit, `hard n=40` 32-bit) | $\Gamma = 9,155$ (`n=24`), $\Gamma > 67,114$ (`n=40`, MitM timeout) | **NO (Refuted for current `0.6B–1B`).** Flat binary rejection on exact integer arithmetic gives zero gradient/repair guidance (`0/18` pure neural solves across all models). | Specialized symbolic algorithms (MitM, LLL/lattice reduction, branch-and-bound) unless future models learn structured decomposition/pruning rather than raw witness guessing. |
| **Class 3: Incomplete Formal Proof Search** | Lean 4 non-linear / inductive proofs where `lean_tactics` hits `33–67%` | Check `~665–950 ms` warm; `37.5%` headroom above tactic portfolio | **NOT YET for frozen `0.6B–1B` (`0/16` solves).** High headroom exists in principle, but frozen `0.6B–1B` general checkpoints lack Lean 4 proof competence (`p_0 = 0`) and burn expensive `~850 ms` Lean kernel calls on malformed tactics. | Run fast tactic portfolio first; escalate to neural proof search **ONLY** with domain-trained theorem-proving models (`p_0 >= 0.15` verified on dev) + fast local tactic-syntax pre-filter + aggressive `REJECT` deduplication. |
| **Class 4: Structured Code/Patch Repair with Rich Verifier Feedback** *(Out of LU02 scope; future candidate)* | TraceFixer bug-patch localization & semantic test-suite repair | Tests run in `10–500 ms`; no complete symbolic solver exists | **Potentially defensible ONLY when** symbolic solvers do not exist AND the proposer has calibrated non-zero competence $p_0 > 0$ AND verifier diagnostics (stack traces, failing assertions) condition subsequent attempts. | Symbolic/static analyzers first → verifier-gated proposal controller with diagnostic history conditioning → hard wall-clock budget + fail-closed `UNRESOLVED`. |

### 4.3 Go / No-Go Criteria for Enabling Neural/Recurrent Escalation in TraceFixer

A TraceFixer deployment SHOULD enable neural/recurrent escalation for a workflow family **only if** all five empirical gates pass on fresh development roots:
1. **Symbolic Incompleteness Gate:** Strong conventional solvers leave $\ge 10\text{ pp}$ unsolved within the service SLA budget.
2. **Base Competence Gate:** The candidate model achieves verified single-shot or resampling solve rate $p_0 \ge 10\%$ on the conventional-unsolved residual set (otherwise every neural call is pure latency tax).
3. **Asymmetry & Verification Budget Gate:** Checker latency $C_{\text{ver}}$ leaves room for $\ge 3$ verified attempts within the SLA budget, with pre-checker syntax sanitization filtering trivial rejects in $< 1\text{ ms}$.
4. **Recurrence vs. Resampling Economic Gate:** Recurrence/cascade beats matched-budget `K=1` resampling by $\ge +5\text{ pp}$ verified solves OR $\ge 20\%$ end-to-end cost reduction at matched coverage (otherwise use simpler `K=1` resampling or pure symbolic fallback).
5. **Soundness & Containment Gate:** `0` UNSAT/invalid false positives, `100%` inert candidate parsing, `UNKNOWN` never cached as `REJECT`, and explicit specification-coverage telemetry attached to every receipt.
