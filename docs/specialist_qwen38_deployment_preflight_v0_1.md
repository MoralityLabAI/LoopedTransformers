# Qwen3.8-27B successor: deployment preflight

Date: 2026-09-09. Status: deployment target requires user selection; no remote changes made.

User direction: replace the ceiling-level orchestration LLM with a smaller pod-hosted Qwen3.8-27B. The completed comparison used gpt-5.6-terra, not Astra. Preserve its no-go report and six specialist checkpoints unchanged.

## Verified model

Official model: Qwen/Qwen3.8-27B, available at https://huggingface.co/Qwen/Qwen3.8-27B. The official repository lists approximately 55.6 GB of BF16 artifacts. The vLLM deployment recipe is https://recipes.vllm.ai/Qwen/Qwen3.8-27B. Exact revision, runtime, precision/quantization and decoding limits must be frozen before scoring. Do not assume a smaller model necessarily misses these easy diagnostic questions.

## Existing pod inventory (read-only live API snapshot)

- hrm-base-conf-20260908T163414Z: id 2969c22a8d1e414ba328ae69c0ec0634, ACTIVE, one A10 24GB; belongs to the HRM conformance job.
- hermes-logic-20260909T042949Z-897: id 2bf3b09bb42643b08c093944aadb6d09, INSTALLING, one A100 40GB; the VPD logic controller records a detached launch with its own lifecycle and budget.

Neither is an identified idle, task-owned deployment target. Neither has enough VRAM for the unquantized BF16 model weights alone. A separately validated quantized checkpoint could reduce requirements; an 80GB GPU is an alternative, subject to current capacity and a user-approved spending ceiling. Do not select hardware-specific FP4/FP8 kernels without checking compatibility.

No pod was created, stopped, repurposed or connected to over SSH. No model weights or project data were uploaded or downloaded. Other task controllers were not modified.

## Successor boundaries

- Resolve target and authority before sharing GPU memory or modifying another job's environment.
- Reuse the six frozen specialists initially: no additional training is necessary to change the orchestration model.
- Register Qwen-only, Qwen plus each learned seed, and Qwen plus exact-code comparisons, with equal decoding limits and the same permitted context.
- Label reuse of the 36 already-reported questions as a model-swap diagnostic, not a fresh confirmatory test. Do not tune model settings or question difficulty from Qwen test outcomes.
- If Qwen also reaches the ceiling, report that result and stop; do not search models/settings until a desired benefit appears.
- Retain the independent finding that raw learned specialists scored 24/36 versus exact-code 35/36. Changing the orchestrator does not repair specialist correctness.
- Keep the original four-hour training ceiling; cloud inference spending was not assigned a numeric cap by that CPU authorization.

Next user decision: identify an existing pod available for this task, or authorize a separate deployment with a cloud spending ceiling. Then inspect GPU occupancy, runtime and disk space, freeze the exact deployment, and run a bounded transport check before evaluation.
