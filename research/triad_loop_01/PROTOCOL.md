# TRIAD-LOOP-01 Protocol

**Campaign:** `TRIAD-LOOP-01` — Unified Looped-Transformer Mechanistic, Post-Training & Capability Campaign  
**Models:** `Huginn-0125` (`800B` tok, `3.56B` tied, `P_2 (A C_4)^32 D_2`) × `Basil-1B` / `Basil-1B-TSD` (`89B` tok, `1.00B`, `∏_t P_2 (DW C_5)^r D_7`) × `Aleph-A-1B` (`9.90B` tok `shard_90`, `999.35M`, `P_1 C_10^2 D_3`)  
**Hardware Discipline:** AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM, `< 1` CPU core) for all frozen-weight inference, `DeliHookBus` mechanistic dissection, `Nemotron-3.5-Embed-1B` + `Theta-200M` BPD bootstrapping, and convergence routing; NVIDIA RTX 5080 Laptop GPU (`16 GiB`) strictly via `vramorama run --max-commit 92 --guard-power 60 --restart 5`.  
**Spend & Split Custody:** `$0.00` external API spend; deterministic seed `20261217`; strict train/dev/holdout root separation; zero access to sealed test cohorts.

## Stage 0 — `HuginnNPURunner` KV-Mode Fix
- Add `commit_kv: bool = True` semantics to `_run_sandwich_block` so `kv_mode="last_loop"` reads cached past `(k, v)` on `r < loops - 1` and commits only on `r == loops - 1`.
- Support `compress_anchor_4` / `compress_anchor_8` / `compress_anchor:<K>` modes.
- Gate: live XDNA2 NPU regression `decode_step1_kl_vs_per_loop < 0.10` (`last_loop`), `< 0.03` with `3/3` exact 8-token match (`compress_anchor_4`).

## Track 1 — Cross-Model `BPD-CODA-01` + `BASIL-02` + `LSA-02B` (`0 MiB` GPU VRAM)
- **1A:** Full `ProvenanceStatus.VERIFIED` 4-model LSA catalog (`lsa_four_model_catalog.json`), exact parameter accounting (`0` residual), and full Basil-1B vs Basil-1B-TSD Frobenius & spectral weight diff (`basil_tsd_weight_diff.json`).
- **1B (`BPD-CODA-01`):** `DeliHookBus` parity verification, intermediate coda logit-lens & `im(P_head)` vs `ker(P_head)` energy trajectory across `C_4, D_0..D_6`, 13-arm paired counterfactual state transplants (`N=32`, 16 matched pairs) with exact `lsa.observability.matched_sham` controls, and Saw-style mechanistic coda compactification `B_φ(h_k)` (`train_24 / holdout_8`, linear + MLP + `CATLOOP-13` `im`/`ker` ablations) for `k ∈ {0, 1, 2, 3, 5, 7}` under separate Gate (i) readout and Gate (ii) live Pass-1 loophole `m_{t+1}` preservation.
- **1C (`BASIL-02` + `LSA-02B`):** Iso-compute `R ∈ {1,2,3,4} × T ∈ {4,8,12,16,32}` + `(3, 10)` nested-recurrence grid (`basil_nested_grid.json`) and single-step Proposition P2 + 4-loop adjacent-swap core commutators `C_0..C_4` (`commutators_comparison.json`) vs Huginn-0125.

## Track 2 — `HUG-TSD-BPD-01` (NPU Bootstrap + `vramorama` RTX 5080 BF16)
- **2A (NPU):** Loop-indexed BPD Conflict Atlas (`N=64`, `train_40/dev_12/holdout_12`), `r=32` short verified self-solutions, and `Recinterp` Stage 1 (`nemotron-3.5-embed-1b-npu`) + Stage 2 (`theta-200m-npu`, exact zero-displacement anchor `max_abs == 0.0`, `V_theta` singular priors).
- **2B (GPU BF16):** Controlled 5-arm frozen-backbone LoRA tournament (`BASE_FROZEN`, `DEPTH_TSD_TIED_LORA`, `WS_CARRY_BPD_LORA`, `VISIT_DECOUPLED_BPD_LORA`, `TIED_RANDOM_LORA_CTRL`, 2 seeds each) auditing `W_s` post-train spectrum, `continuous_compute` causal KL & donor transport, `LOOPSCOPE-03` `r=32` stability, `DG-DR-01` directional dissociation, and `HUG-CAL-02` early-vs-late causal ablation.

## Track 3 — `TRIAD-BENCH-01` (`10B / 89B / 800B` Frontier, Harvester & NPU Dyad)
- **3A:** Unified Suites A (`GSM8K`, `MATH-500`, `MBPP`, `HumanEval`), B (`ARC-Challenge`, `MMLU-Pro-STEM`, `GPQA-Diamond`, `OpenBookQA` closed/open `Δ`), and C (`varchain 1..4`, `boolean_repair`, `dev_panel_gold` 4-lane NLL on `Aleph-A-1B shard_90`).
- **3B:** `compute_frontier.csv` + Pareto figures, short verified AR×Diffusion disagreement intake pack (`ar_vs_diff_disagreement_pack.jsonl`), and strict 50/50 calibrated/held-out Zero-VRAM `τ_lock` NPU Convergence-Router Dyad (`dyad_router_eval.json`).
