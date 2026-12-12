# INK-CODA-01: native coda compatibility and LoopedLens retrospective

**Status:** development-only gym, no new model-causal finding. The question is whether an independently useful state representation fails at the pretrained Inkling coda, and whether optimizing the readout interface adds value beyond an edit-free logit/coda blend.

## Historical evidence

The pinned [competition archive](https://github.com/MoralityLabAI/BPD/tree/18b225b28ee2f058ab0984e5384680b34538f0c7/LoopedLensChallenge) reports 55.97% public Phase 1 versus 55.89% starter. This is the *public* aggregate, not final competition ranking or native generation accuracy. The challenge evaluates intermediate token readouts through its own judge and voting rule; native final behavior is a distinct endpoint.

The exposed [72-root ablation](https://github.com/MoralityLabAI/BPD/blob/18b225b28ee2f058ab0984e5384680b34538f0c7/LoopedLensChallenge/outputs/swl-hybrid/ablation/paired.jsonl) gives 28 coda, 30 hybrid, 30 zero-component blend. Both blends gain the same two cases; hybrid and zero-component decisions agree on every row. The original whole-sequence coda uses a fresh bank and only one visit's first input; the native final continuation has additional context and routing. The [contest report](https://github.com/MoralityLabAI/BPD/blob/18b225b28ee2f058ab0984e5384680b34538f0c7/LoopedLensChallenge/outputs/swl01/contest/README.md) documents two-root delivery repairs and cross-runtime mismatches. Those pilots do not establish a causal readout bottleneck.

## Run order

From this directory, using Python 3.11+:

    python -m unittest -v test_gym.py
    python gym.py audit-archive --paired /path/to/BPD/LoopedLensChallenge/outputs/swl-hybrid/ablation/paired.jsonl --out runs/archive.json
    python gym.py generate --seed 9121201 --count 64 --split fit --out runs/fit
    python gym.py generate --seed 9121202 --count 64 --split dev --out runs/dev

Audit fingerprint overlap between fit/dev/calibration and regenerate only before any scoring or selection. Never pass oracle.json to a model collector. Prompt text includes the task, never the target label explicitly. Synthetic roots contain four exact operations; recipient/donor differ in start digit while sharing structure. Intermediate after step 2 and final after step 4 are distinct endpoint definitions. A next-token exact digit is a limited native completion metric, not general answer quality. Digit tokenization is checked in context.

The archived coda lens is source-pinned. In a checkout of the official NDIF starter at c595881e163230ac91a2503c9505d8c32b72a154, install the locked environment with uv sync --frozen. Read its AGENTS.md and approved nnsight skills. Use a detached BPD archive checkout at 18b225b28ee2f058ab0984e5384680b34538f0c7. With authorized NDIF credentials already installed before importing nnsight, invoke the clean observation smoke:

    python collect_readouts.py --archive /path/to/BPD --public runs/dev/public.json --out runs/dev/captures --model-id VERIFIED_ENDPOINT_MODEL --tokenizer-revision VERIFIED_HF_REVISION --limit 2 --run
    python readout_report.py --public runs/dev/public.json --oracle runs/dev/oracle.json --captures runs/dev/captures --out runs/dev/clean-smoke.json

Run with the starter environment's Python. Resolve the authorized endpoint and real tokenizer revision, never use placeholder identifiers. Collector is a source-adapted live path whose NDIF behavior requires smoke validation. If native output capture fails, repair that adapter before expanding. Whole-coda and direct-logit distributions omit the native soft cap, as in the archived lens; the blend is 50:50 probability space. Native final output is captured separately. Use the same cap/normalization convention for every comparison. A full-vocabulary greedy token outside the checked digit IDs or a tie counts as failure; forced-digit choices are separately named diagnostics.

## Causal panel contract

At one frozen core input visit (default 41), obtain paired donor and recipient clean captures. Implement live patches using the archive's same-forward, native-cast calibrated panel, with byte-for-byte equal prewrite recipient lanes and matched actual L2 dose. A donor row is the separate unedited donor prompt, not a patch. Active candidate/random lanes write the recipient, with fixed prespecified donor target. Keep the alternate latent decoder, replay coda and real native continuation separate. The zero-component lane uses the same candidate decoder and no activation write. A pure readout change is scored in the observation lane; it cannot claim a native causal gain.

The seven arms are clean, zero, donor, random_a, random_b, zero_component, candidate. Per-arm JSONL must include root_id, case_id, arm, status (ok/failed), visit, public_sha256. For ok rows include latent_logp, coda_logp, native_logp (ten fixed contextual digit masses, full-vocabulary log normalization), native_greedy_digit (checked full-vocabulary greedy digit or null), delivered_l2, prewrite_max_abs, clean_sham_max_abs, model_id, runtime_id, tokenizer_sha256, candidate_sha256 and recipient_ids_sha256. All rows in the root share recipient provenance; donor case_id refers to the donor prompt. Retain underlying raw token IDs, tie flags, alignment, masks, bank state, actual postcast tensor and output evidence in the separate collector receipt; the scorer cannot independently authenticate physical attestations. Failed rows retain identifiers and reason. Never fabricate scores for unavailable hooks.

    python gym.py score --public runs/dev/public.json --oracle runs/dev/oracle.json --rows runs/dev/physical.jsonl --visit 41 --dose 1 --out runs/dev/physical-report.json

Primary causal contrast: exact native donor-final greedy recovery, candidate minus independent matched random_a, one mean per root. Separate random_b and zero-component contrasts are mandatory diagnostics; the coda/latent target is the donor intermediate. A clean and donor native positive-control success is required for physical eligibility. A missing/failed panel contributes zero advantage to a descriptive coverage-penalized metric, and prevents causal interpretation/planner output. Qualified subset analysis is descriptive selection-conditioned evidence. A donor-induced change in the forced digit readout is not itself a behavioral repair. Do not claim absence of information from failure of a learned probe.

## Statistical gates

Read [EvalMath power skill](https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power/SKILL.md) and [FSI-01](https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/paper/finite_sample_inference.md). Freeze meaningful primary +5 pp, planning target +15 pp, dose 1 postcast L2 with 1% tolerance, 1e-6 zero-sham resolution, and one preselected candidate/visit; all screened choices and diagnostic contrasts must be accounted for in any prospective family. Use 59+ independent matched sham roots for a 95/95 nonparametric calibration. Pilot root effects and random_b minus random_a are exported in planner format when every panel passes. The exported independence/seal flags are deliberately false until audited. Planned 128 confirmation roots are a placeholder budget, not a power claim or authorization. Run the pinned preflight with --strict --report and the repository FSI bridge after a separate approved confirmation registration. Do not open any historical sealed cohorts. No confirmation generation is implemented.

## Further work

See GOAL.md for the local/NDIF agent's implementation and execution prompt. No actual NDIF access, GPU inference, live physical intervention, candidate fit, official hidden leaderboard data, or scientific confirmation is included in the preparation.
