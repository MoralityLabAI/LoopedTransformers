"""Phase E: Bounded Certified Proposal Search Controller implementing LSA-02CSP.

Implements C_search = (P, V, Q, H, B, T) with:
  - Three orthogonal clocks: (t_rec, t_obs, t_ver) via lsa.retrofit.ClockVector
  - Hard multi-resource budgets: proposals, verifier calls, tokens, loop stages, wall-clock watchdog
  - Irreversible no-refund resource ledger charging prompt, decode, recurrence, coda, verify,
    serialization, rejected proposals, parse failures, and rollback
  - Full-identity scoped definitive-REJECT deduplication; UNKNOWN never cached (retryable)
  - Strict authority separation: baseline diagnostic never promoted to CERTIFIED without PASS
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Callable

from lsa.certificate_search import (
    SearchBudget,
    SearchContract,
    TerminalStatus,
    Verdict,
)
from lsa.retrofit import ClockVector
from research.loop_utility_02.gym.checkers import verify_certificate
from research.loop_utility_02.gym.schema import CertInstance, CheckResult
from research.loop_utility_02.parsers import parse_inert_certificate


@dataclass
class ProposalStepOutput:
    """Measured output & live costs from a single proposal generator invocation."""

    action_id: str
    mechanism: str
    raw_text: str
    parsed_candidate: Any | None = None
    already_parsed: bool = False
    tokens_generated: int = 0
    loop_stages: int = 1
    coda_evals: int = 1
    prompt_ms: float = 0.0
    decode_ms: float = 0.0
    recurrence_ms: float = 0.0
    coda_ms: float = 0.0
    rollback_ms: float = 0.0
    peak_vram_mib: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def generation_wall_ms(self) -> float:
        return self.prompt_ms + self.decode_ms + self.recurrence_ms + self.coda_ms + self.rollback_ms


@dataclass
class AttemptRecord:
    step_idx: int
    action_id: str
    mechanism: str
    parse_ok: bool
    parse_reason: str
    candidate_key: str | None
    event: str  # "PASS" | "REJECT" | "UNKNOWN" | "DEDUP_REJECT" | "PARSE_FAIL" | "BUDGET_EXHAUSTED"
    checker_reason: str
    tokens_generated: int
    loop_stages: int
    coda_evals: int
    gen_wall_ms: float
    verify_wall_ms: float
    serialize_wall_ms: float
    cumulative_wall_ms: float


@dataclass
class SearchReceipt:
    """Complete auditable LSA-02CSP execution receipt for one instance."""

    instance_id: str
    root_id: str
    family: str
    tier: str
    satisfiable_label: str
    arm_name: str
    contract_hash: str
    dedup_scope_sha256: str
    status: TerminalStatus
    certified_candidate: Any | None
    baseline_diagnostic: Any | None
    baseline_was_certified: bool
    clocks: dict[str, int]
    total_wall_ms: float
    time_to_cert_ms: float | None  # None (censored at budget) if not CERTIFIED
    prompt_wall_ms: float
    decode_wall_ms: float
    recurrence_wall_ms: float
    coda_wall_ms: float
    verify_wall_ms: float
    serialize_wall_ms: float
    rollback_wall_ms: float
    tokens_generated: int
    loop_stages_executed: int
    coda_evaluations: int
    proposals_attempted: int
    distinct_proposals: int
    parse_failures: int
    dedup_reject_hits: int
    verifier_calls: int
    unknown_verdicts: int
    rejected_verdicts: int
    peak_vram_mib: float
    budget_exhausted_reason: str | None
    attempts: list[dict[str, Any]]

    @property
    def proposal_diversity_ratio(self) -> float:
        return self.distinct_proposals / max(1, self.proposals_attempted)


ProposerFn = Callable[[CertInstance, int, dict[str, Any], float], ProposalStepOutput]


class BoundedSearchController:
    """Live LSA-02CSP controller enforcing hard budgets, sound verification, and no-refund accounting."""

    def __init__(
        self,
        contract: SearchContract,
        *,
        checker_fn: Callable[[CertInstance, Any], CheckResult] | None = None,
        verifier_available: bool = True,
    ) -> None:
        self.contract = contract
        self.checker_fn = checker_fn or (lambda inst, cand: verify_certificate(inst, cand))
        self.verifier_available = verifier_available

    def run(
        self,
        instance: CertInstance,
        arm_name: str,
        proposer_fn: ProposerFn,
        *,
        budget_override: SearchBudget | None = None,
    ) -> SearchReceipt:
        budget = budget_override or self.contract.initial_budget
        t_start = time.perf_counter()
        dedup_scope = instance.identity.full_dedup_scope()
        clocks = ClockVector(0, 0, 0)

        # Ledger accumulators (monotonically non-decreasing; NEVER refunded!)
        prompt_ms = decode_ms = rec_ms = coda_ms = ver_ms = ser_ms = rb_ms = 0.0
        tokens = 0
        stages = 0
        codas = 0
        attempted = 0
        parse_fails = 0
        dedup_hits = 0
        ver_calls = 0
        unk_cnt = 0
        rej_cnt = 0
        peak_vram = 0.0

        rejected_cache: set[tuple[str, str]] = set()
        seen_keys: set[str] = set()
        attempts_log: list[dict[str, Any]] = []
        baseline_diag: Any | None = None
        baseline_certified = False
        budget_reason: str | None = None

        if not self.verifier_available:
            return SearchReceipt(
                instance_id=instance.identity.instance_id,
                root_id=instance.identity.root_id,
                family=instance.family,
                tier=instance.tier,
                satisfiable_label=instance.satisfiable_label,
                arm_name=arm_name,
                contract_hash=self.contract.contract_hash(),
                dedup_scope_sha256=dedup_scope,
                status=TerminalStatus.VERIFIER_UNAVAILABLE,
                certified_candidate=None,
                baseline_diagnostic=None,
                baseline_was_certified=False,
                clocks=vars(clocks),
                total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
                time_to_cert_ms=None,
                prompt_wall_ms=0.0,
                decode_wall_ms=0.0,
                recurrence_wall_ms=0.0,
                coda_wall_ms=0.0,
                verify_wall_ms=0.0,
                serialize_wall_ms=0.0,
                rollback_wall_ms=0.0,
                tokens_generated=0,
                loop_stages_executed=0,
                coda_evaluations=0,
                proposals_attempted=0,
                distinct_proposals=0,
                parse_failures=0,
                dedup_reject_hits=0,
                verifier_calls=0,
                unknown_verdicts=0,
                rejected_verdicts=0,
                peak_vram_mib=0.0,
                budget_exhausted_reason="verifier_unavailable",
                attempts=[],
            )

        history_state: dict[str, Any] = {
            "rejected_keys": set(),
            "failed_reasons": [],
            "failed_candidates": [],
            "duplicate_streak": 0,
            "unknown_count": 0,
            "attempts_done": 0,
        }

        step = 0
        while True:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            rem_wall_ms = budget.max_wall_ms - elapsed_ms
            if step >= budget.max_proposals:
                budget_reason = "max_proposals"
                break
            if tokens >= budget.max_tokens and budget.max_tokens > 0:
                budget_reason = "max_tokens"
                break
            if stages >= budget.max_loop_stages and budget.max_loop_stages > 0:
                budget_reason = "max_loop_stages"
                break
            if rem_wall_ms <= 0.0:
                budget_reason = "max_wall_ms"
                break

            # Invoke inert proposal generator (charging live wall time even on failure/dedup!)
            t_prop0 = time.perf_counter()
            prop = proposer_fn(instance, step, history_state, rem_wall_ms)
            prop_wall = (time.perf_counter() - t_prop0) * 1000.0

            attempted += 1
            tokens += max(0, int(prop.tokens_generated))
            stages += max(0, int(prop.loop_stages))
            codas += max(0, int(prop.coda_evals))
            clocks = clocks.tick_rec(max(0, int(prop.loop_stages)))
            peak_vram = max(peak_vram, float(prop.peak_vram_mib))

            # If proposer did not break down sub-timings, attribute elapsed to decode_ms
            if prop.generation_wall_ms > 0.0:
                prompt_ms += prop.prompt_ms
                decode_ms += prop.decode_ms
                rec_ms += prop.recurrence_ms
                coda_ms += prop.coda_ms
                rb_ms += prop.rollback_ms
                gen_ms = prop.generation_wall_ms
            else:
                decode_ms += prop_wall
                gen_ms = prop_wall

            # Serialize / parse inert candidate
            t_ser0 = time.perf_counter()
            if prop.already_parsed:
                parse_ok = prop.parsed_candidate is not None
                cand = prop.parsed_candidate
                parse_reason = "already_parsed" if parse_ok else "empty_candidate"
            else:
                parse_ok, cand, parse_reason = parse_inert_certificate(instance.family, prop.raw_text)
            cand_key = json.dumps(cand, sort_keys=True, separators=(",", ":")) if parse_ok else None
            this_ser_ms = (time.perf_counter() - t_ser0) * 1000.0
            ser_ms += this_ser_ms

            if step == 0 and parse_ok:
                baseline_diag = cand

            if not parse_ok or cand_key is None:
                parse_fails += 1
                history_state["failed_reasons"].append(parse_reason)
                history_state["attempts_done"] = attempted
                attempts_log.append(vars(AttemptRecord(
                    step_idx=step, action_id=prop.action_id, mechanism=prop.mechanism,
                    parse_ok=False, parse_reason=parse_reason, candidate_key=None,
                    event="PARSE_FAIL", checker_reason="skipped_unparsed",
                    tokens_generated=prop.tokens_generated, loop_stages=prop.loop_stages,
                    coda_evals=prop.coda_evals, gen_wall_ms=round(gen_ms, 4),
                    verify_wall_ms=0.0, serialize_wall_ms=round(this_ser_ms, 4),
                    cumulative_wall_ms=round((time.perf_counter() - t_start) * 1000.0, 4),
                )))
                step += 1
                continue

            if cand_key in seen_keys:
                history_state["duplicate_streak"] += 1
            else:
                seen_keys.add(cand_key)
                history_state["duplicate_streak"] = 0

            # Definitive-REJECT dedup (ONLY for identical full dedup scope; NEVER refunds proposal cost!)
            cache_tuple = (dedup_scope, cand_key)
            if self.contract.deduplicate_definitive_rejects and cache_tuple in rejected_cache:
                dedup_hits += 1
                clocks = clocks.tick_obs(1)
                history_state["attempts_done"] = attempted
                attempts_log.append(vars(AttemptRecord(
                    step_idx=step, action_id=prop.action_id, mechanism=prop.mechanism,
                    parse_ok=True, parse_reason=parse_reason, candidate_key=cand_key,
                    event="DEDUP_REJECT", checker_reason="cached_definitive_reject",
                    tokens_generated=prop.tokens_generated, loop_stages=prop.loop_stages,
                    coda_evals=prop.coda_evals, gen_wall_ms=round(gen_ms, 4),
                    verify_wall_ms=0.0, serialize_wall_ms=round(this_ser_ms, 4),
                    cumulative_wall_ms=round((time.perf_counter() - t_start) * 1000.0, 4),
                )))
                step += 1
                continue

            # Check verification budget BEFORE invoking trusted checker
            if ver_calls >= budget.max_verifier_calls:
                budget_reason = "max_verifier_calls"
                attempts_log.append(vars(AttemptRecord(
                    step_idx=step, action_id=prop.action_id, mechanism=prop.mechanism,
                    parse_ok=True, parse_reason=parse_reason, candidate_key=cand_key,
                    event="BUDGET_EXHAUSTED", checker_reason="max_verifier_calls_reached",
                    tokens_generated=prop.tokens_generated, loop_stages=prop.loop_stages,
                    coda_evals=prop.coda_evals, gen_wall_ms=round(gen_ms, 4),
                    verify_wall_ms=0.0, serialize_wall_ms=round(this_ser_ms, 4),
                    cumulative_wall_ms=round((time.perf_counter() - t_start) * 1000.0, 4),
                )))
                break
            if (time.perf_counter() - t_start) * 1000.0 >= budget.max_wall_ms:
                budget_reason = "max_wall_ms_before_verify"
                attempts_log.append(vars(AttemptRecord(
                    step_idx=step, action_id=prop.action_id, mechanism=prop.mechanism,
                    parse_ok=True, parse_reason=parse_reason, candidate_key=cand_key,
                    event="BUDGET_EXHAUSTED", checker_reason="max_wall_ms_reached",
                    tokens_generated=prop.tokens_generated, loop_stages=prop.loop_stages,
                    coda_evals=prop.coda_evals, gen_wall_ms=round(gen_ms, 4),
                    verify_wall_ms=0.0, serialize_wall_ms=round(this_ser_ms, 4),
                    cumulative_wall_ms=round((time.perf_counter() - t_start) * 1000.0, 4),
                )))
                break

            # Invoke trusted external checker (advances t_ver)
            chk = self.checker_fn(instance, cand)
            ver_calls += 1
            ver_ms += chk.check_wall_ms
            clocks = clocks.tick_ver(1)
            now_ms = (time.perf_counter() - t_start) * 1000.0

            attempts_log.append(vars(AttemptRecord(
                step_idx=step, action_id=prop.action_id, mechanism=prop.mechanism,
                parse_ok=True, parse_reason=parse_reason, candidate_key=cand_key,
                event=chk.verdict.value, checker_reason=chk.reason,
                tokens_generated=prop.tokens_generated, loop_stages=prop.loop_stages,
                coda_evals=prop.coda_evals, gen_wall_ms=round(gen_ms, 4),
                verify_wall_ms=round(chk.check_wall_ms, 4), serialize_wall_ms=round(this_ser_ms, 4),
                cumulative_wall_ms=round(now_ms, 4),
            )))

            if chk.verdict == Verdict.PASS:
                if step == 0:
                    baseline_certified = True
                return SearchReceipt(
                    instance_id=instance.identity.instance_id,
                    root_id=instance.identity.root_id,
                    family=instance.family,
                    tier=instance.tier,
                    satisfiable_label=instance.satisfiable_label,
                    arm_name=arm_name,
                    contract_hash=self.contract.contract_hash(),
                    dedup_scope_sha256=dedup_scope,
                    status=TerminalStatus.CERTIFIED,
                    certified_candidate=cand,
                    baseline_diagnostic=baseline_diag,
                    baseline_was_certified=baseline_certified,
                    clocks=vars(clocks),
                    total_wall_ms=round(now_ms, 4),
                    time_to_cert_ms=round(now_ms, 4),
                    prompt_wall_ms=round(prompt_ms, 4),
                    decode_wall_ms=round(decode_ms, 4),
                    recurrence_wall_ms=round(rec_ms, 4),
                    coda_wall_ms=round(coda_ms, 4),
                    verify_wall_ms=round(ver_ms, 4),
                    serialize_wall_ms=round(ser_ms, 4),
                    rollback_wall_ms=round(rb_ms, 4),
                    tokens_generated=tokens,
                    loop_stages_executed=stages,
                    coda_evaluations=codas,
                    proposals_attempted=attempted,
                    distinct_proposals=len(seen_keys),
                    parse_failures=parse_fails,
                    dedup_reject_hits=dedup_hits,
                    verifier_calls=ver_calls,
                    unknown_verdicts=unk_cnt,
                    rejected_verdicts=rej_cnt,
                    peak_vram_mib=round(peak_vram, 2),
                    budget_exhausted_reason=None,
                    attempts=attempts_log,
                )
            elif chk.verdict == Verdict.REJECT:
                rej_cnt += 1
                rejected_cache.add(cache_tuple)
                history_state["rejected_keys"].add(cand_key)
                history_state["failed_reasons"].append(chk.reason)
                history_state["failed_candidates"].append(cand)
            else:
                # Verdict.UNKNOWN: NEVER add to rejected_cache (retryable within budget!)
                unk_cnt += 1
                history_state["unknown_count"] = unk_cnt
                history_state["failed_reasons"].append(chk.reason)

            history_state["attempts_done"] = attempted
            step += 1

        total_ms = (time.perf_counter() - t_start) * 1000.0
        term_status = (
            TerminalStatus.BUDGET_EXHAUSTED
            if budget_reason in ("max_wall_ms", "max_wall_ms_before_verify", "max_tokens", "max_loop_stages", "max_verifier_calls")
            else TerminalStatus.UNRESOLVED
        )
        return SearchReceipt(
            instance_id=instance.identity.instance_id,
            root_id=instance.identity.root_id,
            family=instance.family,
            tier=instance.tier,
            satisfiable_label=instance.satisfiable_label,
            arm_name=arm_name,
            contract_hash=self.contract.contract_hash(),
            dedup_scope_sha256=dedup_scope,
            status=term_status,
            certified_candidate=None,
            baseline_diagnostic=baseline_diag,
            baseline_was_certified=False,
            clocks=vars(clocks),
            total_wall_ms=round(total_ms, 4),
            time_to_cert_ms=None,
            prompt_wall_ms=round(prompt_ms, 4),
            decode_wall_ms=round(decode_ms, 4),
            recurrence_wall_ms=round(rec_ms, 4),
            coda_wall_ms=round(coda_ms, 4),
            verify_wall_ms=round(ver_ms, 4),
            serialize_wall_ms=round(ser_ms, 4),
            rollback_wall_ms=round(rb_ms, 4),
            tokens_generated=tokens,
            loop_stages_executed=stages,
            coda_evaluations=codas,
            proposals_attempted=attempted,
            distinct_proposals=len(seen_keys),
            parse_failures=parse_fails,
            dedup_reject_hits=dedup_hits,
            verifier_calls=ver_calls,
            unknown_verdicts=unk_cnt,
            rejected_verdicts=rej_cnt,
            peak_vram_mib=round(peak_vram, 2),
            budget_exhausted_reason=budget_reason,
            attempts=attempts_log,
        )
