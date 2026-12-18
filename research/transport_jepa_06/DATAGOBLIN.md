# DataGoblin continuation design | Dormant

No real checkpoint, paid backend, cloud run, migration or default change. The applicable gate is in TRANSFER.md. The control definitions below are pinned to DataGoblin research commit fc1e42796f07dc40f1034431dd23a94ad09d7b02. The default checkout inspected was e34562cce7540b43c45b13ae420557108dd527ce. Do not assume branch parity.

Use the [real-data continuation harness](https://github.com/MoralityLabAI/DataGoblin/blob/fc1e42796f07dc40f1034431dd23a94ad09d7b02/training/aleph_next/muon01/real_data_continuation.py) and [variant definitions](https://github.com/MoralityLabAI/DataGoblin/blob/fc1e42796f07dc40f1034431dd23a94ad09d7b02/training/aleph_next/muon01/muon_variants.py). The native vanilla and Prime schedules differ in normalization, coefficients and momentum conventions. A TJ06 matrix multiplier alone cannot stand in for the Prime control.

| Arm | Native placement | Variant | Auxiliary |
|---|---|---|---|
| 1 | adamw | vanilla | off |
| 2 | muon | vanilla | off |
| 3 | muon | prime_v012 | off |
| 4 | muon | vanilla with fixed global dose | off |
| 5 | identical to 4 | identical to 4 | selected penalty |

Arms 4–5 isolate the auxiliary increment. Arm 5 would require a new opt-in implementation and checkpoint metadata. Freeze the latent tap, padding mask, depth weighting, reduction, matrix eligibility and LR multiplier before seeing continuation outcomes. Validate the optimizer mapping on each physical tied tensor once. Keep a migration ledger distinguishing any inherited Adam moments from fresh Muon momentum. Use zero initialization of new state, native conventions, and log effective clocks and placement hashes. Reject cross-variant resume. No substitution of a different normalization tap after scoring.

1. Require the operator's hard-cap wrapper, independent watchdog and explicit compute authorization. Pin one read-only parent model, recipe, tokenizer, replay, lane manifests and development index by digest. Use isolated copies, identical data cursor, packed examples, valid-label masks, LR schedule, clipping, precision, accumulation and microbatch. Exclude confirmation roots.
2. First run an offline tiny fixture. Verify logits before any update and after save/load, one more optimizer step versus uninterrupted, RNG and cursor equality, optimizer bytes and safe failure on a mismatched variant. Reject nonfinite state. A local four-group qualification would checkpoint after two, resume and compare the final result. Fix identical per-lane token positions and identical valid-label budgets. Record per-lane hashes, counts and ordering. A single parent supplies a compatibility probe only.
3. Report per-lane and valid-label-weighted overall change in negative log likelihood in nats per label, training tokens/s, end-to-end seconds including setup and saves, peak allocated/reserved memory, host RSS and serialized optimizer size. Compare loss at fixed tokens and last common elapsed-time checkpoint. Keep all failures. Stop on nonfinite loss, manifest drift, resource cap or checkpoint divergence.
4. Before any longer work, preregister an effect floor and lane regression limits in nats using independent development parents and matched nulls. Run EvalMath at the independent-parent level. Repeated checkpoints or evaluation lanes do not increase that count. Require paired advantage over the strongest matched control on both cost bases, a passed transfer and statistical gate, and a separate compute decision. No continuation is scheduled.
