# LOOP-UTILITY-01 Research Journal

Chronological record of mathematical audits, formalization decisions, instrumentation engineering, bug catches, empirical surprises, and negative results on branch `research/loop-utility-01` (starting from commit `21eec8939c21b5acdf2a6973e62b246822667e1a`).

---

## Entry 1 — Workspace Isolation, Preflight Audit, and Hardware Inventory

- Created isolated git worktree `E:\loop-utility-01` on `research/loop-utility-01` so active `main` work in `C:\projects\LoopedTransformers` remained completely untouched.
- Audited local hardware and running workloads before touching any GPU:
  - Attached GPU: single **NVIDIA GeForce RTX 3050 Laptop GPU (`4,096 MiB` VRAM)**, 24 GB RAM, 12 logical CPUs. **No RTX 5080 16 GB is attached to this host** (verified via `nvidia-smi` and Tailscale `NoState`).
  - Existing background process PID `22024` (`test_cuda35.py`, `177 MiB` VRAM, `0%` util) was preserved untouched throughout all runs.
- Verified local checkpoints: `Qwen3-0.6B`, `Qwen3-4B`, `Rhine-AI/basil-1b` (`4a6f256d`), `Rhine-AI/basil-1b-tsd` (`d7b35d41`), and local `Foundry-5M Faithful-TRM` (synthetic `vocab=64`).
- Cloned EvalMath (`preflight.py`, `evaluation_finite_sample.py`) read-only to scratch for live statistical gating. Sealed ARG-03 cohorts were never opened.

---

## Entry 2 — Phase A: Independent Math Audit & Lean 4.36.0 Formalization (Commit `78286172`)

- **Key Discovery 1 (Stage-0 Free Anchor Reuse):** Auditing `docs/lsa_training_free_utility_v0.md` §1 showed that `R_K[U](z_0)` already computes `U(z_0)` at stage `j = 0`. Caching it in one residual buffer yields `H_{K,beta}[U](z_0)` in `K * m` layer evaluations instead of `(K + 1) * m`.
- **Key Discovery 2 (Theorem U1 Directionality & RK2 Paradox):** Formalizing Theorem U1 in exact cleared-denominator form (`L K^K ||E_K(z)|| <= M((K + L)^K - (1 + L) K^K)`) revealed a subtle conceptual point: the bound **increases monotonically with `K`** toward `(M/L)(e^L - 1 - L)`. Damped Euler does *not* converge back to `U`; it converges to the continuous ODE flow `exp(F_U)`. Consequently, higher-order RK2 midpoint moves *even further* from the discrete trained map `U` than Euler — a prediction later confirmed empirically at both `0.6B` and `4B` scales.
- **Key Discovery 3 (Exact Regret, TV Ceiling, and Costed VoI Obstruction):** Extended LSA-02U from binary actions to arbitrary finite action sets `A` with zero-cost baseline `a_0`, Blackwell garbling channels, and finite-horizon budgeted Bellman DP. Proved the exact binary regret identity `V_oracle - V_Z = sum_z min(P_z, N_z)`, the TV selectivity ceiling `V_Z - V_static <= min(P, N) * TV(P_+, P_-)`, and the costed observation obstruction (`c_2 - c_1 > V_oracle - V_{Z_1}` implies acquiring `Z_2` is strictly net-harmful even if `Z_2` were an oracle).
- **Lean 4.36.0 Verification:** Compiled `research/loop_utility_01/lean/LoopUtility01.lean` (`24` general theorems, core `Init` only, zero external dependencies, `LEAN_EXIT=0`, `2.99s`, `0` warnings, `0` `sorry`, `0` custom axioms). Built `exact_witness_extended.py` in exact `fractions.Fraction` because `node.exe` was not on PATH, reproducing every original finite check (`1,364` tables, `112,344` gate/cost pairs, `4,092` partitions, `8,316` affine checks) plus `10,000+` extended checks.

---

## Entry 3 — Phase B: Additive Inference-Controller Algebra (Commit `b81026a5`)

- Authored `docs/lsa_inference_controller_v1.md` and `lsa/retrofit.py` strictly additively without altering `lsa/canonical.py` hashes or gradient-visibility semantics (`91/91` core algebraic `tests/test_lsa*.py` tests pass; `11` legacy Windows CRLF config-hash tests unaffected by our changes).
- Modeled `K = (Z, A, nu, d, ell)` with three orthogonal clocks `(t_rec, t_obs, t_ver)`, explicit observation actions (treating coda evaluation as a costed probe), no-refund branch rollback, strict authority membrane (neural probes cannot modify certified candidates), and `FiniteBellmanMDP`.
- Added source-verified LSA rows for `Basil-1B`, `Basil-1B-TSD`, `FERN-125M`, `Huginn-125M`, `Ouro-125M`, and `Foundry-5M Faithful-TRM`, marking every unverified implementation cell `FILL`.

---

## Entry 4 — Phase C: Reusable Wrapper & Native CPU Qualification (Commit `20ef112e`)

- Built `wrapper.py`, `benchmarks.py` (fresh 3-family independently verifiable suite, `288` unique roots, `0` collisions), and `features.py` (all 8 Phase E & Phase F feature families with explicit layer/probe cost accounting).
- Qualified `FrozenRecurrenceWrapper` on real `Qwen3-0.6B` CPU FP32: `K=1` parity `<= 1.05e-5`, deterministic double replay `0.0`, stage-0 anchor reuse `0.0` diff (`32` vs `36` layers), and exact `K=1` KV-transaction greedy generation match (`[17607, 16141, 510]`) with zero KV length pollution at `K=2`.

---

## Entry 5 — Phases D, E, F, H on `Qwen3-0.6B` (Commit `03a495ee`)

- Ran native BF16 on RTX 3050 (`n = 288` primary `[12, 15]` + `n = 96` each on `[8, 11]`, `[16, 19]`, `[20, 23]`; `peak_vram = 1473.3 MiB`; GPU `K=1` parity `0.0`).
- **Empirical confirmation of Phase A predictions:**
  - Displacement ordering: `anchored (5.41) < euler_k2 (10.82) < euler_k3 (13.43) < euler_k4 (14.79) < rk2_k2 (19.27) < naive_k2 (34.65)`.
  - Catastrophic naive collapse on `[8, 11]` (`-13.54%`, `49.0%` churn, `75%` conditional regression) vs `+4.17%` for damped Euler.
  - Local point-Jacobian margin diagnostic (`margin_cert_safe`) still flipped `22.7%–45.5%` of safe-flagged cases, validating LSA-02U's caution against mistaking local Jacobians for uniform certificates.
- **Confounder discovery via LOFO:** On `euler_win_k2`, CV8 suggested small positive gains for `residual_geometry` (`+1.74%`, `Sign=0.731`) and `pre_conf_res_weight` (`+1.39%`, `Sign=0.676`), which **collapsed under Leave-One-Family-Out (`LOFO`) to `-0.35%` and `-1.39%` (`Sign=0.269`)**. Residual norms were simply proxy-classifying task family (`symbolic_state +6.25%` vs `knowledge_mc -18.75%`).
- **Phase F negative result:** Fourier features added `0.000` lift at `+11.7` to `+16.6` layers; lazy two-stage spectral gating topped out at `+0.35%`.
- **Phase H reversal:** On verifiable tasks (`n = 192`), TraceFixer verifier-gated escalation flipped `0.00%` (`15/15`) unconditional looping into **`+7.81%` (`15/0`, 31% fewer extra layers)** single-arm and **`+8.85%` (`17/0`)** cascade.

---

## Entry 6 — Phases D, E, F, H on `Qwen3-4B` (Commit `4adaa9c3`)

- **Engineering optimizations for 4 GB VRAM:** Initial CPU BF16 reference audit took >3 min due to software BF16 GEMM on x86. Replaced with `bf16_layer_streamed_ref_logits` (1 layer at a time on CUDA BF16, `142.6s`, `< 0.6 GiB` VRAM), confirming `1.0` argmax agreement against `int8_wo_cpu` (`worst_diff = 0.5`). Added GPU-resident 4-layer window residency and `run_coda_batched` (caught & properly bounded exact 1-ULP BF16 batching diff `0.125` with exact argmax parity), accelerating `192` primary roots × `11` arms to `~2.9s/root` (`561.5s`, `peak_vram = 2623.5 MiB`).
- **Three major empirical findings at 4B scale:**
  1. **Oracle ceiling below floor on whole-window `[15, 18]`:** Churn dropped ~5× (`1.6%–6.2%`, with `knowledge_mc` saturated at `98.4%` and `0.0%` churn). Every whole-window arm was negative (`-0.52%` to `-3.12%`) with oracle headroom `<= +1.56% < +2.00%`.
  2. **Window vs layer sign split:** `euler_lay_k3` achieved `+2.08%` (`7/3`, `p = 0.344`), opposite in sign to `euler_win_k3` (`-1.04%`, `2/4`).
  3. **Complete signed-utility blindness (`0/64` beat static):** Across all `4` arms × `16` feature sets (`64` configs), `NetS <= 0.00%` for every single one. Confidence had `AUC+ = 0.68–0.84` and `AUC- = 0.65–0.89`, proving instability detection without sign separation (`Sign AUROC = 0.037–0.375`). Every Phase F spectral probe strictly worsened `V(0.005)`.
  4. **TraceFixer reversal persists at 4B:** On `n = 128` verifiable tasks, unverified loop & margin gating both lost `-0.78%` (`2/3`), while TraceFixer single-arm gained `+1.56%` (`2/0`) and cascade gained **`+5.47%` (`7/0`)**.

---

## Entry 7 — Phase G: Native Trained Recurrence on `Basil-1B` & `Basil-1B-TSD` (Commit `ff88a4b0`)

- **Critical pre-run bug catch:** Auditing `basil_infer/dit.py` and `model.py` before executing `run_basil_study.py` caught two serious traps:
  1. `BasilModel`'s `X0KVCache` is indexed by *schedule execution step* (`2 + 5*K + 7`), not layer ID — running `extend_x0_cache` at `K=4` and probing at `K in {1, 2, 3, 6, 8}` would have misaligned coda KVs for `K < 4` and raised `IndexError` for `K > 4`. Fixed by building schedule-aligned `X0KVCache` at matching `n_loops = K` with deterministic seeds, and verified `0.0` native `K=4` parity against `BasilInference.block_hidden`.
  2. `rotary_emb.inv_freq` must be cast back to `float32` after `.to(dtype=torch.bfloat16)` to match `load_basil_checkpoint`.
- **Decisive frozen-vs-trained contrast (`n = 192` native BF16, `peak_vram = 2061.0 MiB`):**
  - Inside trained horizon `K <= 4`, recurrence training flipped beneficial churn from `~33%` (frozen) to **`80.8%–93.8%`**: `Basil-1B` rose `32.8% -> 41.1%` (`+8.33%`, `21/5`, `p = 0.0025`); `Basil-1B-TSD` rose `32.3% -> 39.6%` at `K=2` (`+7.29%`, `15/1`, `p = 0.0005`). Factual `knowledge_mc` surged `+18.8%` to `+21.9%` instead of collapsing!
  - Trajectories exhibited genuine fixed-point contraction (`rel_last_step: 0.38 -> 0.06`, `step_contraction_ratio = 0.196`, norm bounded `1.13x–1.16x`).
  - Beyond training depth (`K=4 -> K=8`), extrapolation stayed non-explosive (`40.1%` / `39.1%`) but reverted to symmetric churn (`q = 40%–50%`) with the exact same signed-utility blindness (`Sign AUROC = 0.125–0.484`).
  - **Coda cost tax confirmed empirically:** Margin-based adaptive early exit charging the `D7` (7-layer) coda at intermediate steps was **Pareto-dominated by static `K=3`/`K=4`** (`Basil-1B`) and static `K=2` (`Basil-1B-TSD`), providing a direct neural demonstration of Lean theorem `costed_observation_obstruction`.

---

## Entry 8 — Final Consolidation, Verification, and PR #502 Handoff

- Consolidated all receipts and evidence verdicts in `REPORT.md`, `JOURNAL.md`, and `README.md`.
- Re-verified Lean 4.36.0 compilation (`0` errors, `0` warnings), extended exact witness (`PASS`), and full `pytest research/loop_utility_01/tests/` (`17 passed`).
- Confirmed zero unpushed work and updated Draft PR `#502` with commit-pinned GitHub URIs, hardware disclosure, evidence verdicts, and explicit recommendation not to open sealed confirmation cohorts for unverified frozen-checkpoint selectors.
