# LRES-11: matched-dose message perturbation and calibration-only selection

Status 2026-11-30: synthetic contract qualification passes. Native execution remains blocked by absent official 19.5 GB checkpoint and pinned Transformers runtime in the chat CPU environment. Repository code search surfaced the existing native runner, but no accessible native activation archives for this comparison. No downloads, weight edits or remote inference. No native correctness, superiority or causal mechanism claim.

## Geometry

For a nonzero delivered message m, choose a unit tangent u orthogonal to m. For chord dose d in [0,1),

    y = (1-d²/2)m + d sqrt(1-d²/4) ||m|| u.

Then ||y||=||m|| and ||y-m||=d||m|| in exact real arithmetic. Compare post-reader scaling y=(1-d)m (same chord, smaller norm), history rotation (tangent projection of previous delivered message minus current), signed cyclic-permutation sham rotation, pre-reader bank scaling (normalization site control; nominal coefficient, NOT a matched delivered dose), and no-op. Both rotation arms use only previous delivered and current messages, aligned by decoder forward, reader index, token and Q/K/V/MoE stream. No target or clean trajectory is used at inference. Degenerate tangent or near-zero message falls back to identity, with eligibility recorded. Reorthogonalize the tangent in FP32; a preliminary test without reorthogonalization failed the norm tolerance. Cast back to original dtype once. No claim that a single deterministic signed cyclic sham spans all alternative directions.

## Fixture qualification

    python experiments/lres_cpu_pilot/lres10/test_matched.py
    python experiments/lres_cpu_pilot/lres10/test_selection.py

PyTorch CPU fixture (not native HF implementation), eight seeds 390000..390007, two lanes x seven positions x 32 channels, FP32 and BF16, depths 3/4/6, four modes x four doses 0/.1/.25/.5: 768 paired cells. All cells pass; exact identity and R3 bypass; untouched pass2/3 delivered messages; raw bank immutability in fixture and restoration after hook removal. Repeated-forward reset, degenerate fallback, 128 MiB history-storage guard tested. For nonzero rotation cells, 129024 eligible of 129024 per dtype; maximum relative norm error 2.3842e-7 FP32, .00224936 BF16; max per-vector relative dose error 1.1921e-7 FP32, .00163226 BF16. These are errors in unitless relative quantities.

Mean across eight seeds at first edited pass (R4, d=.25):
| Mode | FP32 relative delivered message displacement | BF16 displacement | FP32 synthetic endpoint relative change |
|---|---:|---:|---:|
| bank_scale | 1.3307043e-7 | .0021328258 | 7.16036e-8 |
| post_scale | .25000000 | .25001414 | .12951473 |
| history_rotate | .24999999 | .24999890 | .09063983 |
| sham_rotate | .24999999 | .25000339 | .11304365 |

Endpoint is a synthetic decoder output vector, not a task score. Paired first-message dose compares complete fixture pass4 reader outputs against clean; in real runner first_message_rel compares last-token messages for each of the 12 readers against paired baseline. dose_trace compares local post-hook delivery against local unedited reader output at all active positions and streams; for bank_scale that local post-hook displacement is zero by construction because the input bank was already edited. At later passes, trajectory differences include feedback, so local and baseline-relative doses differ. Raw receipt SHA256: 58b83b5e3a136e0c1b575be74bb0eaeecde61e29f662ebbda3ac054e7a910eeb.

The history cap limits retained per-forward messages to 128 MiB, not peak model or temporary allocation. Repeated cache-free forwards reset history. Short prompts only; fail closed if history cap exceeded. For a 2304-dimensional BF16, batch1, 12 readers, four streams, storage is 221184 bytes per token (about 606 tokens fit in the cap). This does not imply native runtime headroom. No cached decoding enabled.

## Native protocol

Reuse pinned LRES10 loader and R3 parity checks, with backwards-compatible arm and hook injection into native_runner.py. First run LRES10 native prefill qualification on local base snapshot before any behavioral sweep. Run the same procedure separately for FP-Solve with explicit SHA and externally verified provenance. Default CPU, two threads, cache-free, max 128 new tokens, no paid endpoint. Selection checks complete receipt hash and cells, valid grades, R3 parity, seed partition and frozen plan hash. Syntax compilation, both runner dry runs, and six synthetic selection/receipt-integrity checks pass locally. These do not exercise actual Transformers model integration.

From repo root, set snapshot and upstream paths locally (substitute exact paths):

    export PYTHONPATH=.
    P=experiments/lres_cpu_pilot/lres10
    python "$P/native_campaign.py" calibration --snapshot "$SNAPSHOT" --upstream "$RSE" --out runs/lres11_cal --roots 8 --run
    python "$P/selection.py" select --receipts runs/lres11_cal --out runs/lres11_selection.json

Calibration: public procedural pointer roots 391001..391008; R4 11 arms (plain, bank scale .25, post-scale/history/sham each .1/.25/.5), 88 paired generations plus parity and prefill. Eligibility: >=1 correct-answer rescue, zero losses vs plain, completion count at least baseline, repetition count no greater than baseline, strictly greater net rescue count than same-dose sham. Select largest net gain, completion, lower repetition, smaller dose, then prefer simpler post-scale. Otherwise stop-noop. This is conservative development selection, not a safety certificate.

Only when selection decision is fresh-test:

    python "$P/native_campaign.py" test --selection runs/lres11_selection.json --snapshot "$SNAPSHOT" --upstream "$RSE" --out runs/lres11_test --roots 8 --run
    python "$P/selection.py" summarize --receipts runs/lres11_test --selection runs/lres11_selection.json --out runs/lres11_test_summary.json

Fresh public seed range 392001..392008; same R4 and generation cap, selected dose frozen; five arms (plain, selected, other magnitude/direction arm, matched sham, same nominal prebank dose), 40 generations. Record paired rescues/losses, completion and repetition; no reselection using test results. Same checkpoint SHA/device/upstream/Transformers/limit required for summary. The seed partitions are independent by construction, but public and not sealed; individual mapping patterns can recur. No statistical confirmation claim at n=8, no matched CPU runtime guarantee, no native Jacobian measurements, no full repository CI. No adaptive per-token authorization or closed-form native dictionary fit in this stage. The intended first native question is whether direction-specific benefit persists against the sham and pure scale at comparable delivered dose.
