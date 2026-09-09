# Dedicated Qwen deployment: failed attempt, stopped

Date: 2026-09-09. No Qwen model was installed, served, or evaluated. No replacement pod is authorized by this incident note.

## Outcome and accountability

The assistant selected an H100 80GB at $3.29/hour for BF16 Qwen3.8-27B without adequately comparing a cheaper A6000-class quantized deployment. The user's request did not require BF16. This was a poor cost decision. The advertised two-hour/$6.58 compute target was also not enforced. A local watchdog is not a provider-enforced spending cap and should not have been described as a hard runtime limit.

The only allocated pod was `89e08ffe97f446d7b7e7bb1f8ca63483`, named `qwen38-specialist-20260909T052459Z`. Prime confirmed TERMINATED. The stuck local allocation helper was subsequently stopped after checking its exact command and run identity. Other task pods were not modified.

## Provider evidence and cost uncertainty

- Prime `createdAt`: 2026-09-09T05:25:11.919000.
- Prime `terminatedAt`: 2026-09-09T10:20:50.813000.
- Listed `priceHr`: $3.29.
- Timestamp interval: 4 hours, 55 minutes, 38.894 seconds.
- Simple interval-times-rate estimate: approximately $16.21. This is not a verified invoice; billable states, credits, rounding, or additional storage could change the final charge.

Evidence directory: `experiments/specialist_qwen38_pod_v0_1/20260909T052459Z/`. The original state file remains at `starting` because the create request did not complete locally; `adoption.json` and `termination_verified.json` are the later authoritative lifecycle receipts.

## Confirmed implementation defects

The installed Prime client's `request` method passes `timeout=None` to httpx when omitted, disabling its configured default timeout. The initial controller's synchronous create call therefore had no bounded timeout. Its cleanup/deadline loop could not run while that call was blocked. There was no independently active guard before allocation.

A later, explicit-timeout watchdog adopted the exact confirmed pod ID, found the original wall-clock deadline already elapsed, and terminated it. There is a large discrepancy between recorded timestamps and the short per-command wall durations; a clock correction is a possibility, not an established explanation. It does not excuse the missing independent shutdown protection.

## Repairs and remaining restrictions

Commit `c8400bd` adds explicit 15-second transport timeouts and monotonic lifetime accounting to the initial controller. Seven unit tests pass, covering owner checks, reconciliation lookup, safe deletion, explicit HTTP timeouts, and deadline arithmetic. These are not end-to-end proof of reliable cleanup through host loss or API outage. The older adoption watchdog remains historical and still uses its recorded wall-clock deadline; it is not approved as a reusable deployment path.

No further billable allocation should occur until the user agrees on exact hardware, model precision, hourly price, and total budget. Before any such allocation, test an independent guard across uncertain create responses, stalled requests, host suspension, clock changes, and termination failures; use provider-enforced lifetime/budget controls if available. Do not call a local best-effort guard a hard spending cap.

The prior specialist-value pilot, six tiny-model checkpoints, and no-go report remain unchanged. This infrastructure failure yields no new research result.
