# RFW-04: suffix-aware retention and editing (RTX 3050 gym)

Prepared; CPU smoke qualified. Development only. Parent RFW-03: a72711f27e9391600444bb8ad54ebec3bb4829f4. RFW-03 matrix-editor gain 8.04 pp fell below the 16.67 pp sham floor; decoder-margin persistence was 37.86%, with collateral above 2% in two fits. No CUDA or full pilot run yet.

## Protocol

Six ridge-2 writers: fixed fit seeds 19/29/39, paired control CE and CE plus designated-target retention CE. Same initialization, training stream and 192 updates within each pair; batch 16. Independent training streams between fits. Twenty correlated keys in 12 dimensions, 16-dimensional values, four noisy writes per packet. Three prefix packets, suffix horizons 1/3/6, no subsequent target overwrite. Oracle key/mask geometry.

Freeze writers. Train two identical read-conditioned editors (128 updates each): suffix desired-class CE + 2 times unrelated-key KL, and the same objective with 0.1 times stop-gradient future-read MSE. Editor input Wt, desired class and horizon; known suffix used in training, not as evaluation input to the trained editor. JEPA-inspired auxiliary only, no full JEPA/Theta checkpoint. Protected rho=10 rank-one geometry; shared per-fit dose from median capped natural-donor norm on separate control-writer calibration roots. Fixed dose can exceed individual donor norm.

Thirteen interventions: trained editor and its wrong-class control, auxiliary editor and its wrong-class control, immediate decoder margin and its wrong-class control, exact-suffix gradient and its wrong-class control (future-aware oracle), two matched random controls, fixed-dose donor response oracle, full natural donor difference (unmatched), identity. Retain all arms. Each matched edit has the same Frobenius dose and protected subspace. Strict flip requires baseline target correct and edited target desired, unconditional denominator; collateral is formerly correct unrelated written bindings lost / all unrelated written bindings. Report joint no-loss flip, desired hit and baseline correctness as well.

Independent evaluation unit: dictionary root. 64 exposed dev roots 82000..82063, 16 episodes per fit; same roots reused across three fixed fits and horizons. No fit population inference. Writer train seeds 200000+10000*fit+step; dose roots 3000000+1000*fit+j; editor train seeds 4000000+10000*fit+step. Distinct suffix RNG offset. No ARG data. No tuning on evaluation roots.

Primary: retention writer, ordinary suffix-trained editor, horizon 3; root-macro strict flip gain over strongest matched sham (own wrong class, two randoms). Scientific floor 10 pp, target 30 pp, resolution 1/48, 95/95 upper sham tolerance bound, four comparisons for planning. Engineering gates: editor-minus-decoder-margin paired root mean >=5 pp AND gross collateral <=2% in EACH fit. Secondary comparisons retention effect with margin and JEPA-inspired auxiliary versus ordinary editor descriptive. No sealed readout or prospective inference. Full default grid 479,232 records. Keep CLI overrides separate as diagnostic protocols.

## Run

From experiments/rfw04, sibling rfw02/gym.py required.

    python gym.py --test-only
    python gym.py --smoke --device cpu --out /tmp/rfw04_cpu_smoke
    python report.py --run /tmp/rfw04_cpu_smoke
    CUDA_VISIBLE_DEVICES=0 python gym.py --smoke --device cuda --out /tmp/rfw04_cuda_smoke
    python report.py --run /tmp/rfw04_cuda_smoke
    CUDA_VISIBLE_DEVICES=0 python gym.py --device cuda --out /path/to/rfw04_dev --hours 3.5 --vram-gib 3.4
    python report.py --run /path/to/rfw04_dev
    python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot /path/to/rfw04_dev/pilot.json --strict --report --out /path/to/rfw04_dev/evalmath_gate.json

Single RTX 3050, FP32, installed PyTorch environment. No model downloads. External four-hour watchdog including qualification and audit required; in-process checks are cooperative, not instantaneous guarantees. Adjust remaining hours to reserve audit time. Report rejects incomplete grids. Retain partial outputs. EvalMath strict gate expected blocked (heldout_unsealed); pilot success never authorizes confirmation. Read AGENTS.md and upstream power skill/FSI-01. Freeze any future confirmation separately with independent root/fit planning, paired correctness and collateral confidence bound.

## Qualification

PyTorch 2.10.0+cpu. Test-only passed label/no-overwrite, suffix parity, geometry, gradient, coordinate invariance and dose controls. CPU smoke 1 fit, 2 roots, 4 episodes, 2 writer and 2 editor updates: 1,248 unique rows, full paired grid and checkpoint hashes, dose/protection/identity and endpoint audit PASS. No full repository tests or CUDA run. Source SHA-256 gym.py 576210b2369175d181c7a46400a32e198200af903108def40b71bfa8eadfd28b, report.py b1a2c1648ff16331f79248289f37c7c117ebe077e24b3a55e63a5d0e57aeb493.

## Follow-up

If pilot clears meaningful effect, matched sham and collateral thresholds, propose fresh prospective confirmation; do not open it without approval. If weak, preserve negative results and diagnose natural donor decay, base accuracy, future-gradient control and collateral. Actual Theta integration requires pinned API/weights/license and memory feasibility; outer Muon needs a separate matched optimizer experiment. Neither is part of this run. See NEON_PROMPT.md.
