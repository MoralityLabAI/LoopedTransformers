# LMT-03 Research Journal

Chronological record of execution, discoveries, retained failures, and verification for `LMT-03` (`MoralityLabAI/LoopedTransformers`, branch `research/loop-muon-theta-03`, starting commit `250ceb3520d0a0f0fe1b4655a02fbcfe2796bfc6`).

---

## Entry 1 — Pre-Compute Audit & Environment Verification
- Created isolated worktree on branch `research/loop-muon-theta-03` at exact starting commit `250ceb3520d0a0f0fe1b4655a02fbcfe2796bfc6`. Preserved all committed preparation files (`gym.py`, `MANIFEST.json`, `README.md`, `smoke/*`, plus LMT-01 and LMT-02 source files) byte-untouched.
- Read repository `AGENTS.md`, `research/loop_muon_theta_03/README.md`, `LMT-01/README.md`, `LMT-02/README.md`, `LMT-02/PROTOCOL.md`, `LMT-02/theta_preflight.py`, `LMT-01/tangent_cached.py`, and EvalMath's `evalmath-mechinterp-power/SKILL.md` before allocating compute.
- Verified local assets without external model downloads:
  - Pinned upstream `weightspacelabs/theta` checkout at exact commit `c9470aa79ac184383f16e84f5997c61d884c8668`.
  - Verified local `weightspacelabs/theta-200M@0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5` (`8/8` files SHA-256 hashed in external manifest; all `5` core files match `verified.json` byte-for-byte, including `model/model.safetensors` = `b0cf54a408762e83673edb3308c3c2f752a840911eecf8090d5d78cdd1c12bbc`).
  - Checked `vramorama ps / power / leases`: an external unqueued process held the RTX 5080 initially, so CPU Phase A/B and AMD XDNA2 NPU LAPE work started immediately with zero GPU conflict.
- **Line-ending observation on existing Linux smoke receipts:** Running `gym.py --audit smoke/charts` and `smoke/moving` on Windows raised `AssertionError` on `source_sha256` strictly because Git checked out `gym.py`, `pilot02.py`, `pilot.py` with CRLF line endings whereas the original Linux smoke receipts hashed LF bytes. Kept all existing files untouched; all newly executed dev lanes (`charts-dev`, `moving-dev`, `moving-cuda-smoke`) passed `gym.py --audit` (`RECEIPT_AUDIT_PASSED`).

## Entry 2 — Phase A (`charts-dev`, 24 Roots) & Phase A2 (Conditioning Signals)
- Ran `gym.py --test-only`, `theta_preflight.py --test-only`, `tangent_cached.py` (all passed), then full `gym.py --lane charts` across all `24` development roots (`3300..3323`, `65.51 s`, `RECEIPT_AUDIT_PASSED`).
- **Negative primary result preserved:** `short_conditioned16 - short_random16 = +0.004324` (SD `0.01751`, `13/24` positive, `p = 0.839`), failing the `+0.05` floor by >11× and trailing unconditioned `short_global16` (`0.148997` vs `0.147808`). Meanwhile `local_last16 = 0.229078` (`+0.0813` over `short_conditioned16`, `24/24` roots, `p_Holm = 7.15e-7`).
- Designed and registered **Phase A2 (`phase_a2_conditioning.py`)** comparing all 7 subsets of `(weight spectrum, activation statistics, recurrent-depth gradient covariance)` plus an oracle best-3-neighbor ceiling from the 12-root bank. Finding: activation statistics (`+0.0109`, `19/24`) beat weight spectra (`+0.0043`), but even the oracle 3-NN ceiling (`+0.0096`) cannot clear `+0.05`, diagnosing SVD-sign transport ambiguity across independent checkpoint gauges as the structural bottleneck.

## Entry 3 — Phase B (`moving-dev`, 24 Roots CPU + CUDA Smoke) & Phase B2 (Covariance Diagnostic)
- Ran full `gym.py --lane moving --device cpu` across all `24` roots (`378.44 s`, `RECEIPT_AUDIT_PASSED`) and qualified CUDA determinism via `vramorama run --vram 2000M` (`moving-cuda-smoke`, RTX 5080, CUDA `12.8`, `RECEIPT_AUDIT_PASSED`).
- **Decisive negative primary result preserved:** `min_l (CE(mean_ema) - CE(robust_ema)) = -0.021661` nats (SD `0.01954`, **`0/24` positive roots**, `p_Holm = 8.35e-7`). `mean_ema` (`0.3727`) beat `robust_ema` (`0.3560`), `raw_ns_ema` (`0.3531`, `+0.0196`, `24/24`), and `mean_now` (`0.3419`, `+0.0307`, `24/24`) at `9.6×` lower oracle latency (`0.088 s` vs `0.841 s`).
- Built **Phase B2 (`phase_b2_covariance.py`)** to diagnose why `robust_ema` lost on `24/24` roots. Discovered that Depth-1 gradients oppose Depth 2 (`cos = -0.488`) and Depth 3 (`cos = -0.354`) on `99.0%` of steps; unit-nuclear normalization causes maximin to put `39.0%` weight on already-`99.7%`-solved Depth 1 (`+0.0064` CE on `21/24` roots) while starving Depth 3 (`27.8%` weight, `-0.0176` CE on `24/24` roots).

## Entry 4 — Phase C: LAPE Generation on AMD XDNA2 NPU & Native `Theta-200M` FP32 Qualification
- Inspected `theta-200M/preprocessing/lape_index.json` (`1,589,944` entries): found `1/13` exact hit (`head.bias`, shape `(6,)`) for the `Loop` model's floating keys and reused it directly. Generated the remaining `12/13` 512-d LAPE vectors on the local **AMD Ryzen AI XDNA2 NPU** using `Qwen3-Embedding-8B` (`31.3 s`, `0 MiB` discrete GPU VRAM; independent 4-key parity check vs official `LAPEStore`: `cos = 0.9643–0.9693`).
- **Retained upstream compatibility failure:** Running unmodified `theta_preflight.py` against clean `c9470aa` failed immediately under `transformers 5.11.0` with `TypeError: ThetaConfig.__init__() missing 2 required positional arguments: 'd_model' and 'num_layers'` inside `PretrainedConfig.to_diff_dict()` during config logging. Retained the exact failure metadata in `receipts/phase_c_unmodified_transformers5_failure.json`.
- Built `phase_c_native_preflight.py` setting `ThetaConfig.has_no_defaults_at_init = True` in memory only (verifying `git status` of `c9470aa` remains completely clean and `theta_preflight.py` untouched).
- **Both CPU and CUDA FP32 native preflights PASSED:**
  - CPU (`1` thread): `142.0 s`, `3,468 MiB` RSS, `public_decode_rel_err = 0.0`, `adjoint_err = 1.11e-7`, `fd_err = 0.00224`.
  - RTX 5080 CUDA (`vramorama --vram 8000M`, queued cleanly 12 min behind an external `llama-server.exe` spilling VRAM, never interrupting external workloads): **`16.24 s`**, **`3,536.3 MiB` peak VRAM**, `public_decode_rel_err = 0.0`, `adjoint_err = 9.30e-6`, `fd_err = 0.00311`, `recon_rel_err = 0.3363`.

## Entry 5 — Phase D: Native `Theta-200M` Anchored Pullback-Metric Muon (All 24 Roots on CUDA)
- Encoded all `36` checkpoints (`12` train + `24` dev) in native FP32 `Theta-200M` (`105.7 s` on 12-thread CPU; `target_tok = 16`, `valid_tok = 141` / `2048`).
- Caught and fixed one implementation bug on the first CUDA trial: `model_f64.float()` mutated `model_f64` in place, causing a `Double vs Float` mismatch during subsequent FP64 evaluation. Fixed cleanly with `copy.deepcopy(model_f64).float().eval()`.
- Completed **all `24` development roots (`3300..3323`)** on RTX 5080 CUDA via `vramorama --vram 6000M` (`397.2 s`, `16.55 s/root`, peak `4,009.4 MiB` VRAM, `cg_steps = 12`, `ridge = 1e-3`, all 9 arms matched to physical Fro `0.0100`).
- Key empirical findings: (1) unanchored decoding destroys loss (`-5.952` worst-depth gain from `34.4%` recon error), confirming anchored edits are essential; (2) pullback-metric maximin (`0.3013`) crushes latent Euclidean (`+0.0945/+0.1218`, `24/24`, `3.7×` lower curvature residual `0.0025` vs `0.0095`) and pullback mean (`+0.0459`, `22/24`); (3) **honest scope caveat:** matching full Frobenius (`0.3011`) reflects the `8×` overcomplete latent chart (`2,048` latent dims for `256` weights) rather than weight-space compression, whereas pure `z_Theta` short-history conditioning (`theta_conditioned_short4 = 0.1477`) gains only `+0.0042` over `short_random16`.

## Entry 6 — Phase E: Gauge-Equivariant Compact Tangent Predictor & DataGoblin Audit
- Diagnosed why Phase A's SVD-transport failed and designed an exact $O(16)\times O(16)$ gauge-equivariant candidate-atom predictor $\Phi_\psi(W_t, A_t, G_{t-k:t}, z_\Theta)$ (`phase_e_learned_optimizer.py`), verified mathematically by `test_phase_e_gauge_equivariance_exact` in `test_lmt03.py`.
- Trained strictly on `60` snapshots from the `12` prior roots (`1200..1211`); evaluated across all `24` held-out independent dev roots (`3300..3323`), including unlearned-SVD (`0` param) and $\pm z_\Theta$ causal controls.
- **Breakthrough positive development finding + crisp null for `z_Theta`:** `phi_k4_W_A_G` (`43.3K` params, `1.96 ms`) reached `0.2184` (`+0.0749` over `short_random16`, **`24/24` positive**, `p_Holm = 1.31e-6`), and `phi_k2_depth_W_A_G` (`31.5K` params, `1.99 ms`, **8× less history** than `local_last16`) reached `0.2280` (`75.7%` of full, matching `local_last16 = 0.2291` with `13/24` winning). Learned $\Phi_\psi$ added `+0.0257`–`+0.0277` (`p_Holm <= 0.0077`) over unlearned SVD of the exact same atoms, `W+A` added `+0.0497` (`22/24`) over `G_only`, and `z_Theta` added `-0.0008` to `-0.0025` (`p_Holm = 1.0`, null).
- Audited `DataGoblin` (`DG-MUON-01` placement & `GDK` hillclimb `lanes.json`) read-only; preserved zero production mutations and documented the exact offline `research_loop` entry path.

## Entry 7 — Final Audit, EvalMath Strict Preflight, Checksums & Publication
- Executed `audit_lmt03.py` against pinned EvalMath `preflight.py` (`bc45006d675378ab963aae42dd3270939e25e150` `--strict --report`): staged `0.998 MiB` of scrubbed receipts, `4` verbatim EvalMath reports (all `BLOCKED`, `confirmation_authorized = false`), `SOURCE_MANIFEST.json`, and `RESOURCE_MEASUREMENTS.json`.
- Verified `7/7` unit & gauge-equivariance regression tests (`test_lmt03.py`), generated `SHA256SUMS.txt`, scrub-scanned all staged files (`0` local path/secret hits), pushed to `origin/research/loop-muon-theta-03`, verified remote commit SHA, and updated Draft PR `#497`.
