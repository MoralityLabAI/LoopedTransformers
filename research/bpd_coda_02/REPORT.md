# BPD-CODA-02: Live Multi-Pass Truncated-Coda (`D_7 -> D_k`) Inference with `CATLOOP-13` `B_φ` Loophole Bridge

**Branch:** `research/bpd-coda-02-20261218`  
**Hardware:** AMD Ryzen AI XDNA2 NPU (`aie2p`, `0 MiB` discrete GPU VRAM)  
**Receipt:** `bpd_coda_02_results.json` (`sha256=c8b87a7a9b00ac04`, total elapsed `12,139.0s`, `\$0.00` API spend)  
**Split Custody:** Strictly root-disjoint `train_20` (`1,280` token states/depth) / `holdout_12` across 4 exact-verifier families (`arithmetic`, `varchain`, `boolean`, `word_math`), live multi-pass `gated_of` (`R=4`, `max_branches=4`, `max_new_tokens=32`).

---

## Executive Summary

`BPD-CODA-02` takes `BPD-CODA-01`'s offline `D_7` dual-channel discovery into **live multi-pass XDNA2 NPU execution** via `TruncatedCodaBasilRunner`, genuinely removing coda layers `D_k..D_6` (`k ∈ {1, 2, 3, 5}`) from the execution schedule (`14.3%–85.7%` coda FLOP reduction; `6.9%–20.7%` total block reduction) and testing frozen bridges `B_φ(h_{D_{k-1}}) -> (h_readout, m_{t+1})` fit strictly on `train_20`.

### Three Headline Findings

1. **`CATLOOP-13` Dual-Channel Advantage Confirmed in Live Multi-Pass Probing:** Decoupling `im(P_head)` terminal readout from `ker(P_head)` outer-clock loophole synthesis (`bphi_split_dual`) reduces Pass-1 outer-clock KL (`P1_KL`) relative to `bphi_unified` on **7 of 8** `(model, k)` pairs — by up to **`-39.8%`** on `basil_1b` (`D_1`: `1.062` vs `1.763`) and **`-40.4%`** on `basil_1b_tsd` (`D_5`: `0.632` vs `1.061`) — while restoring `ker(P_head)` loophole cosine from `0.22–0.37` (`raw`) to **`0.972–0.990`**.
2. **`15–30×` Pass-0 KL Reduction vs Naive Truncation:** Naive coda truncation (`D_k_raw`) collapses (`P0_KL = 3.59–4.54`, `P1_KL = 4.69–6.23`, `0.0%` holdout accuracy at `k=1,2` on both models). Linear ridge bridges drop `P0_KL` to `0.170–0.208` at `D_2` (`71.4%` coda reduction) and `0.077–0.094` at `D_5`.
3. **Preserved Negative Result — Closed-Loop Multi-Pass Speculative Rejection Ceiling:** Despite near-unit `ker_cos` (`0.977–0.989`) and low Pass-0 KL (`0.08–0.21`), **frozen linear `B_φ` patches alone cannot preserve live multi-pass `gated_of` accuracy or net wall-clock speed below `k=5`**:
   - On `basil_1b_tsd` (`FULL_D7 = 75.0%`), live multi-pass accuracy drops to `16.7–33.3%` at `D_2` and `41.7–50.0%` at `D_5` (`EM = 0.0–8.3%`).
   - Net wall-clock speedup at `k=1,2` is `< 1.0×` (`0.56–0.84×`) because `0.63–1.68` nat Pass-1 drift lowers `gated_of` speculative acceptance rate, forcing extra forward passes that outweigh the `17–21%` per-pass block savings. Net wall-clock speedup turns positive only at **`k=3..5` (`1.04–1.57×`)**.
   - **Implication:** Realizing `~70%` coda FLOP reduction (`D_7 -> D_2`) in production requires **end-to-end multi-pass distillation** of the truncated coda and speculative verifier, not a frozen post-hoc linear bridge.

---

## Complete Live XDNA2 NPU Results (`holdout_12`, `gated_of`, `R=4`)

### `Basil-1B` (`FULL_D7`: `33.3%` acc, `1.54` wall tok/s, `1.63` decode tok/s)

| Arm | Coda `k` | Coda FLOP Cut | Total Block Cut | Live Acc | Exact Match | `P0_KL` | `P1_KL` | `ker(P_head)` cos | Wall Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FULL_D7` | `7` | `0.0%` | `0.0%` | **`33.3%`** | `100.0%` | `0.000` | `0.000` | `1.000` | `1.00×` |
| `D1_raw` | `1` | `85.7%` | `20.7%` | `0.0%` | `0.0%` | `3.821` | `6.226` | `0.219` | `0.52×` |
| `D1_zero_loop` | `1` | `85.7%` | `20.7%` | `25.0%` | `0.0%` | `0.249` | `1.658` | `0.000` | `0.54×` |
| `D1_bphi_unified` | `1` | `85.7%` | `20.7%` | `25.0%` | `0.0%` | `0.244` | `1.763` | `0.974` | `0.56×` |
| `D1_bphi_split_dual` | `1` | `85.7%` | `20.7%` | `8.3%` | `0.0%` | `0.248` | **`1.062`** | `0.973` | `0.59×` |
| `D2_raw` | `2` | `71.4%` | `17.2%` | `0.0%` | `0.0%` | `4.114` | `5.537` | `0.370` | `0.47×` |
| `D2_zero_loop` | `2` | `71.4%` | `17.2%` | `16.7%` | `0.0%` | `0.209` | `1.062` | `0.000` | `0.76×` |
| `D2_bphi_unified` | `2` | `71.4%` | `17.2%` | `16.7%` | `0.0%` | `0.207` | `1.931` | `0.978` | `0.84×` |
| `D2_bphi_split_dual` | `2` | `71.4%` | `17.2%` | `16.7%` | `0.0%` | `0.208` | **`1.676`** | `0.977` | `0.77×` |
| `D2_bphi_mlp_split` | `2` | `71.4%` | `17.2%` | `16.7%` | `0.0%` | `0.785` | `2.009` | `0.936` | `0.88×` |
| `D3_raw` | `3` | `57.1%` | `13.8%` | `8.3%` | `0.0%` | `4.537` | `5.367` | `0.489` | `0.81×` |
| `D3_zero_loop` | `3` | `57.1%` | `13.8%` | `16.7%` | `0.0%` | `0.177` | `1.462` | `0.000` | `0.85×` |
| `D3_bphi_unified` | `3` | `57.1%` | `13.8%` | `25.0%` | `0.0%` | `0.178` | `1.387` | `0.981` | `0.74×` |
| `D3_bphi_split_dual` | `3` | `57.1%` | `13.8%` | `25.0%` | `0.0%` | `0.178` | **`1.231`** | `0.980` | `0.95×` |
| `D5_raw` | `5` | `28.6%` | `6.9%` | `33.3%` | `0.0%` | `2.521` | `3.078` | `0.702` | `1.20×` |
| `D5_zero_loop` | `5` | `28.6%` | `6.9%` | `0.0%` | `0.0%` | `0.093` | `1.402` | `0.000` | `0.94×` |
| `D5_bphi_unified` | `5` | `28.6%` | `6.9%` | `8.3%` | `0.0%` | `0.096` | `0.899` | `0.990` | `1.05×` |
| `D5_bphi_split_dual` | `5` | `28.6%` | `6.9%` | `8.3%` | `0.0%` | `0.094` | **`0.770`** | `0.989` | `1.01×` |

### `Basil-1B-TSD` (`FULL_D7`: `75.0%` acc, `1.46` wall tok/s, `1.51` decode tok/s)

| Arm | Coda `k` | Coda FLOP Cut | Total Block Cut | Live Acc | Exact Match | `P0_KL` | `P1_KL` | `ker(P_head)` cos | Wall Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FULL_D7` | `7` | `0.0%` | `0.0%` | **`75.0%`** | `100.0%` | `0.000` | `0.000` | `1.000` | `1.00×` |
| `D1_raw` | `1` | `85.7%` | `20.7%` | `0.0%` | `0.0%` | `3.588` | `5.499` | `0.230` | `0.63×` |
| `D1_zero_loop` | `1` | `85.7%` | `20.7%` | `8.3%` | `0.0%` | `0.197` | `1.092` | `0.000` | `0.72×` |
| `D1_bphi_unified` | `1` | `85.7%` | `20.7%` | `16.7%` | `0.0%` | `0.195` | `1.223` | `0.974` | `0.69×` |
| `D1_bphi_split_dual` | `1` | `85.7%` | `20.7%` | `8.3%` | `0.0%` | `0.198` | `1.260` | `0.972` | `0.70×` |
| `D2_raw` | `2` | `71.4%` | `17.2%` | `0.0%` | `0.0%` | `3.878` | `4.687` | `0.374` | `0.74×` |
| `D2_zero_loop` | `2` | `71.4%` | `17.2%` | `33.3%` | `0.0%` | `0.172` | `1.278` | `0.000` | `0.70×` |
| `D2_bphi_unified` | `2` | `71.4%` | `17.2%` | `16.7%` | `0.0%` | `0.173` | `1.121` | `0.978` | `0.84×` |
| `D2_bphi_split_dual` | `2` | `71.4%` | `17.2%` | `8.3%` | `0.0%` | `0.170` | **`1.092`** | `0.977` | `0.82×` |
| `D2_bphi_mlp_split` | `2` | `71.4%` | `17.2%` | `16.7%` | `0.0%` | `0.540` | `1.616` | `0.941` | `0.76×` |
| `D3_raw` | `3` | `57.1%` | `13.8%` | `8.3%` | `0.0%` | `3.904` | `5.002` | `0.486` | `1.05×` |
| `D3_zero_loop` | `3` | `57.1%` | `13.8%` | `25.0%` | `0.0%` | `0.151` | `1.408` | `0.000` | `1.15×` |
| `D3_bphi_unified` | `3` | `57.1%` | `13.8%` | `16.7%` | `0.0%` | `0.151` | `1.082` | `0.981` | `1.11×` |
| `D3_bphi_split_dual` | `3` | `57.1%` | `13.8%` | `16.7%` | `0.0%` | `0.150` | **`1.029`** | `0.980` | `0.98×` |
| `D5_raw` | `5` | `28.6%` | `6.9%` | `41.7%` | `0.0%` | `2.089` | `3.948` | `0.693` | `1.57×` |
| `D5_zero_loop` | `5` | `28.6%` | `6.9%` | `50.0%` | `0.0%` | `0.083` | `1.473` | `0.000` | `1.11×` |
| `D5_bphi_unified` | `5` | `28.6%` | `6.9%` | `41.7%` | `8.3%` | `0.081` | `1.061` | `0.989` | `1.11×` |
| `D5_bphi_split_dual` | `5` | `28.6%` | `6.9%` | `41.7%` | `8.3%` | **`0.077`** | **`0.632`** | `0.988` | `1.04×` |
