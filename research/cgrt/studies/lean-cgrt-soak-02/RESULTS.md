# LEAN-CGRT-SOAK-02: Compact Proof Specialists — Results

Status: **COMPLETE (CPU-gym study; zero edits to canonical `research/lean_cgrt_hrm400/`)**  
Canonical trainer pin: `MoralityLabAI/LoopedTransformers @ 47c7b70d253388e5331cae42bef77bf92ffc7e34`  
Receipts: [results_summary.json](results_summary.json) · [checkpoint_index.json](checkpoint_index.json) · [PLAN.md](PLAN.md) · [TheySingEvalProofs.lean](TheySingEvalProofs.lean)

---

## 1. Headline Findings (Including Negatives)

1. **Multi-context CGRT branching is rejected again (3/3 seeds, 9/9 arch × split cells).** On the unsaturated mirror-decoy arena (`soak02-graph-hard`, standalone Lean `4.19.0`-certified), `cgrt` significantly **underperformed** single-context `best` on all 9/9 cells at `b1` and 8/9 cells at `b4` while costing **`2.1–5.6×` more model GFLOPs** (`flat`: `-3.1` to `-5.8 pp` b1; `loop`: `-3.9` to `-22.5 pp` b1; `hrm`: **`-14.2` to `-45.0 pp` b1**).
2. **A tiny `105.8K` flat graph policy with `dfs` dominates everything.** `flat-100k + dfs` hits **`120/120` Lean `4.19.0`-certified (`b4 = 1.0000 ± 0.0000`)** on all 3 held-out splits, near-optimal/optimal shortest proof length, **`2.8–6.1×` fewer FLOPs** than `loop`/`hrm + dfs`, and **`+91.7` to `+100.0 pp` at `b1`** (`+45.8` to `+88.3 pp` at `b4`) over the honest-budget exact symbolic AND/OR solver.
3. **Why `loop`/`hrm` extra test-time depth and `cgrt` both collapsed:** Doubling (`T=16`) or quadrupling (`T=32`) inference depth on `ProofNet 100K` **degrades** `best` sharply on all 3 splits for fixed-depth `loop` (`test_mirror_deep b4`: `0.931 → 0.819 → 0.497`, `-43.3 pp`), fixed-depth `hrm` (`test_mirror_id b1`: `0.539 → 0.103 → 0.111`), **and** even `--random-depth 4 12`-trained `loop_rd` (`test_mirror_deep b4`: `0.950 → 0.825 → 0.500` when extrapolating past its trained range `[4, 12]`). Because `cgrt` combines `[T=8, T=16, hide_history]`, the poisoned `T=16` context directly drags `cgrt` down. (Note: `random-depth [4, 12]` *did* strongly lift `loop` at `T=8`: `test_mirror_id b1 0.192 → 0.600`, `test_mirror_deep b1 0.142 → 0.617`.)
4. **On the shared `INKY-MATH-SOAK-01` real Lean corpus (`TacticLM`, one-shot `sealed_eval`), flat beats recurrence and exposure beats raw parameter count:**
   - At `100K` (`16×`), `flat` (`4.3409` BPB) beats `hrm` (`+0.0817` macro theorem BPB) and `loop` (`+0.0970`).
   - At `1M` (`1.03M` tok / `2.0` ep), `flat` (`3.9645`) beats `loop` (`+0.0295 [+0.0069, +0.0531]`) and ties `hrm` (`-0.0044 [-0.0275, +0.0182]`).
   - **`TLM-flat-100k_100x` (`102,065` params, `99.95×` exposure / `19.8` ep)** reaches **`bpb = 3.7775`, `tok_acc = 0.3284`, `greedy_exact = 0.0455 (9/198)`** — beating `5M_p1m` (`4.98M` params, `bpb = 3.8113`, `0/198`) with **49× fewer parameters**.
   - Best overall `sealed_eval` BPB: **`TLM-flat-1m_p5m` (best checkpoint @ step 900, `3.72M` tok / `7.2` ep)** at **`3.5690`, `tok_acc = 0.3482`, `greedy_exact = 0.0253 (5/198)`**; step `1200` (`9.6` ep) inflected upward on `val` (`3.6604 → 3.6858`).
5. **`PPT-A` vs `PPT-B` — honest `sealed_eval` reversal on top-1:** `PPT-A` (`w=72`, 3 seeds) decisively beats `PPT-B` (`w=44`, 1 seed) on `val` (`0.4054` vs `0.2883` top-1) and on `sealed_eval` **AUROC (`0.6754 ± 0.0177` vs `0.5905`)** and speed (`1.77×` faster), but on `sealed_eval` `top1` narrows to `0.4108 ± 0.0249` vs `0.3889` (macro diff `+0.0101 [-0.0533, +0.0684]`, NS).

---

## 2. Corpus, Verification & Pins

### 2.1 Shared frozen `INKY-MATH-SOAK-01` corpus (`soak02-shared-tlm`, `soak02-shared-ppt`)
- `99/113` Lean 4 files kernel-verified across `v4.19.0 / v4.34.1 / v4.35.0`, **`1,797` zero-sorry standard-axiom theorems** (`compaction=572, tensor_geometry=592, statistical_assurance=380, omega_zeta=149, recurrence=104`).
- Dependency-closure disjoint splits (`zero_cross_split_{cluster,module,statement_sha}_overlap = true`): `train = 1,526 thms / 1,995 tactic steps`, `val (dev) = 98 / 111`, `test_family (sealed_eval, untouched until final one-shot eval) = 173 / 198` (`134` unique theorem roots with extracted tactic steps).
- **Distinct corpus bytes:** `soak02-shared-tlm` `train = 514,994`, `val = 27,841`, `test_family = 52,169`; `soak02-shared-ppt` `train = 843,343`, `val = 45,581`, `test_family = 85,690`.
- Upstream SHA-256 pins (`shared_ingest_manifest.json`):
  - `verified_theorems.jsonl`: `64e837fc4908f7ec1134769659875c7c97297f5c13de83d3983b9671e8a39b75`
  - `split_registry.json`: `47b70cd0977350cd1087dd8227abad8cb425800ae3c2c43c5122e9aadff8339a`
  - `prime_hubs_audit.json`: `9c062897d9d1a40f0403e4eff3f17dcaab8ed2540a8b5016978f7ca78ed8f2d8`
  - `corpus_manifest.json`: `d367df3c161adfb4265f3ab33e655220466cb534fb3fc0eba9490db32493ea35`
- `soak02-shared-tlm` split SHA-256: `train = 19791859...`, `val = 5cd3d270...`, `test_family = c54fe264...`.
- Skipped cleanly: `unverified = 0, non_tactic = 262, dup_state_id = 66, unmapped_module = 0`.

### 2.2 Direct multi-repo InfoTree extraction & `TheySing` formalization
- `TheySingEvalProofs.lean` (`MoralityLabAI/TheySing @ 5a2007fe`, P1–P8 arithmetic/combinatorial core, excluding withdrawn P2 map-control, unbounded P4 TAS, and conditional P5 `flopScale`): **`35/35` Lean `4.19.0` theorems verified**, `non_standard = {}`, SHA-256 `28b519fe04af51c6b7b569c4fafbfd9c983e6fd649c52d81055a85272f6d305c`.
- Multi-repo direct extraction (`corpus_manifest.json`, spec SHA-256 `328bb27a...`): `70/101` standalone zero-sorry files verified (`1,858` tactic steps kept; `31` rejected/logged). Lifted dependency-closure graphs (`soak02-graph`: `train=246, val=56, test_family=60, test_mirror_deep=99`, `0` cert failures) were shallow (`val mean_d=2.00`, `test_family mean_d=1.73`, `test_mirror_deep mean_d=1.71`, `max_d=2`), so we built `soak02-graph-hard` for unsaturated Stage 2 evaluation.

### 2.3 Missing / Unproved Sources (Honest Ledger — Zero Counted as Solved)
- **Prime Hub Lean audit (`prime_hubs_audit.json`):** `analyses_markdown_total = 629`, `unfilled_placeholder_count = 628`, `formalized_lean_count = 0`, `prime_hub_lean_catalog_total = 37` (with `614/615` `env_analyses` explicitly carrying unfilled `UGCS-ENV-*` placeholders and `1/615` `ket_math500` `UNAVAILABLE`). **Zero ingested, zero counted.**
- `EvalMath#160` (`UGCS-04`, `58684bc5`) and `EvalMath#159` (`SBC-01`, `32aa1934`): require `Mathlib` `v4.34.1` olean caches absent locally (not ingested).
- `TheySing` audit-withdrawn / empirical boundaries: excluded from `TheySingEvalProofs.lean`.

### 2.4 Unsaturated Stage 2 Arena (`soak02-graph-hard`, Lean `4.19.0`, `axioms = []`)
`1,080/1,080` theorems standalone-certified (`failures = 0`), deduplicated against `lcgrt-v1`, `lcgrt-mirror`, and `soak02-graph`:

| Split | Theorems | States | Distinct Toks | Choice | Mean Depth | Mean Proof Size | Cert Source SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---|
| `train` | 600 | 3,503 | 241,103 | 2,769 | 3.49 | 5.84 | `d07112ec`, `0f9f9903`, `d19b6feb` |
| `val` | 120 | 721 | 51,690 | 570 | 3.48 | 6.01 | `3d0308c1` |
| `test_mirror_id` | 120 | 1,016 | 116,942 | 882 | 5.89 | 8.47 | `53a41340` |
| `test_family` | 120 | 947 | 90,504 | 791 | 4.38 | 7.89 | `f49c5fb0` |
| `test_mirror_deep` | 120 | 971 | 123,997 | 841 | 5.59 | 8.09 | `f3592cec` |

---

## 3. CPU-Gym Feasibility Boundaries (`threads=2`, `below_normal`, `5 GiB` Job Object)

GPU remained untouched (strict CPU-only study). Measured ceilings explain unrun cells:

| Model / Scale | Measured CPU Throughput | Exposure Target Status |
|---|---|---|
| `ProofNet-100K` (`98–106K`) | `1,324–2,128 tok/s` (`1.30–1.48 GiB` peak) | Completed `10×` × **3 seeds** + `loop_rd`; `100×` skipped (`val` already `1.000` at `4.57` ep) |
| `ProofNet-1M` (`~1.0M`) | `33 tok/s` (dense `[B,N,N,E]` CPU attn) | **CPU-infeasible** (`10×` ≈ `84 hrs`, `100×` ≈ `840 hrs`) |
| `PPT-100K` (`103K`) | `~2.0–5.2 KB/s` (`0.32–0.89 GiB` peak) | Completed `~20×` (`2.03M` seen / `2.41` ep): `PPT-A` × **3 seeds**, `PPT-B` × `1` |
| `PPT-1M` (`~1.0M`) | `75 byte/s` (`a`), `32 byte/s` (`b`) | **CPU-infeasible** (`10×` ≈ `37–87 hrs`) |
| `TacticLM-100K` (`99–102K`) | `~1.7–2.3 steps/s` (`0.39–0.98 GiB` peak) | Completed `16×` (`flat/loop/hrm`) + **`100×` (`10.20M` tok, `flat`)** |
| `TacticLM-1M` (`1.01–1.02M`) | `0.8–1.3 steps/s` (`1.10–1.49 GiB` peak) | Completed `1.03M` (`flat/loop/hrm`), `2.48M` (`flat` × **3 seeds**), `4.96M` (`flat`); `100×` (`100M`) infeasible on CPU |
| `TacticLM-5M` (`4.98M`) | `0.40–0.43 steps/s` / `988 tok/s` (`1.55 GiB`) | Completed `0.41M` and matched `1.03M` tok (`flat`); `10×` (`50M` ≈ `14 hrs`) and `100×` (`500M` ≈ `140 hrs`) CPU-infeasible |

---

## 4. Stage 2 — Certified Proof Search (`soak02-graph-hard`, 3 Seeds: `17, 29, 43`)

All `ProofNet 100K` training runs saw `1,101,241` tokens (`241,103` distinct = `4.57` ep, `10.4–11.2×` params) and saturated `val choice_top1` to `1.000` (`atom_acc`: `flat 0.972–0.996`, `loop 0.993–1.000`, `hrm 0.996–1.000`). Train-only `lcgrt.branch` fits (`n=120` train theorems, `96/24` fit/check) reached `check_auc_learned = check_auc_prior_score = check_auc_mean_logp_only = 0.9996–1.0000` — zero residual signal beyond `mean_logp`.

### 4.1 Model-Free Controls (`120` theorems per split; `exact_symbolic` charged honest `table_goals`)

| Split | Policy | `b1` | `b2` | `b4` | Mean Exp / Table Goals | Lean Calls | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `test_mirror_id` | `bfs` | 0.0000 | 0.0000 | 0.0000 | — | 4,766 | 79.30 |
| `test_mirror_id` | `random_dfs` | 0.1333 | 0.4250 | 0.9417 | 19.24 | 2,670 | 28.32 |
| `test_mirror_id` | `exact_symbolic` | 0.0000 | 0.0000 | 0.2333 | 48.66 (`1.0` unbounded) | 0 | 0.05 |
| `test_family` | `bfs` | 0.0000 | 0.0083 | 0.3000 | 20.83 | 4,298 | 28.68 |
| `test_family` | `random_dfs` | 0.1833 | 0.5667 | 0.9750 | 15.60 | 2,157 | 15.53 |
| `test_family` | `exact_symbolic` | 0.0000 | 0.0083 | 0.5417 | 36.25 (`1.0` unbounded) | 0 | 0.03 |
| `test_mirror_deep` | `bfs` | 0.0000 | 0.0000 | 0.0000 | — | 4,586 | 44.03 |
| `test_mirror_deep` | `random_dfs` | 0.0667 | 0.2500 | 0.8583 | 21.51 | 3,012 | 26.96 |
| `test_mirror_deep` | `exact_symbolic` | 0.0000 | 0.0000 | 0.1167 | 53.03 (`1.0` unbounded) | 0 | 0.07 |

### 4.2 Learned Policies (3-Seed Mean ± SD, Standalone Lean `4.19.0`-Certified)

| Split | Arch (Params) | Policy | `b1` | `b2` | `b4` | Model GFLOPs | Lean Calls | Wall (s) | Cert `/120` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `test_mirror_id` | `flat` (105,762) | `dfs` | **0.9972 ± 0.0048** | **0.9972 ± 0.0048** | **1.0000 ± 0.0000** | **38.2** | **1,260** | **20.9** | **120.0** |
| `test_mirror_id` | `flat` (105,762) | `best` | 0.3778 ± 0.2410 | 0.6944 ± 0.1410 | 0.8972 ± 0.0336 | 80.8 | 2,400 | 38.0 | 107.7 |
| `test_mirror_id` | `flat` (105,762) | `cgrt` | 0.3194 ± 0.2667 | 0.6389 ± 0.1595 | 0.8667 ± 0.0417 | 178.7 | 2,613 | 58.6 | 104.0 |
| `test_mirror_id` | `flat` (105,762) | `cgrt_shuf` | 0.0389 ± 0.0096 | 0.1361 ± 0.0127 | 0.5750 ± 0.0289 | 206.3 | 3,864 | 64.6 | 69.0 |
| `test_mirror_id` | `loop` (98,922) | `dfs` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 233.5 | 1,256 | 19.7 | 120.0 |
| `test_mirror_id` | `loop` (98,922) | `best` (`T=8`) | 0.3639 ± 0.1528 | 0.6722 ± 0.0770 | 0.8806 ± 0.0268 | 513.7 | 2,481 | 37.7 | 105.7 |
| `test_mirror_id` | `loop` (98,922) | `cgrt` | 0.1472 ± 0.0210 | 0.5667 ± 0.0795 | 0.8528 ± 0.0411 | 2,351.5 | 2,784 | 100.5 | 102.3 |
| `test_mirror_id` | `loop` (98,922) | `cgrt_shuf` | 0.0278 ± 0.0048 | 0.1778 ± 0.0255 | 0.6361 ± 0.0788 | 2,506.8 | 3,787 | 109.6 | 76.3 |
| `test_mirror_id` | `hrm` (98,115) | `dfs` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 107.7 | 1,256 | 20.9 | 120.0 |
| `test_mirror_id` | `hrm` (98,115) | `best` (`T=8`) | 0.5389 ± 0.0867 | 0.7917 ± 0.0334 | 0.9000 ± 0.0221 | 207.5 | 2,221 | 35.7 | 108.0 |
| `test_mirror_id` | `hrm` (98,115) | `cgrt` | 0.1389 ± 0.0096 | 0.5306 ± 0.0316 | 0.8194 ± 0.0127 | 1,154.5 | 2,927 | 113.2 | 98.3 |
| `test_mirror_id` | `hrm` (98,115) | `cgrt_shuf` | 0.0305 ± 0.0048 | 0.1583 ± 0.0300 | 0.6195 ± 0.0255 | 1,174.0 | 3,859 | 118.1 | 74.3 |
| `test_family` | `flat` (105,762) | `dfs` | **0.9167 ± 0.0961** | **0.9972 ± 0.0048** | **1.0000 ± 0.0000** | **28.3** | **1,238** | **16.6** | **120.0** |
| `test_family` | `flat` (105,762) | `best` | 0.3000 ± 0.1740 | 0.6028 ± 0.1292 | 0.8722 ± 0.0241 | 70.4 | 2,563 | 36.7 | 104.7 |
| `test_family` | `flat` (105,762) | `cgrt` | 0.2694 ± 0.1655 | 0.5250 ± 0.1261 | 0.8472 ± 0.0174 | 149.6 | 2,727 | 52.6 | 101.7 |
| `test_family` | `loop` (98,922) | `dfs` | 0.9389 ± 0.0427 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 178.6 | 1,226 | 16.6 | 120.0 |
| `test_family` | `loop` (98,922) | `best` (`T=8`) | 0.1750 ± 0.0333 | 0.5000 ± 0.0584 | 0.8500 ± 0.0083 | 483.3 | 2,806 | 39.7 | 102.0 |
| `test_family` | `loop` (98,922) | `cgrt` | 0.1361 ± 0.0411 | 0.4389 ± 0.0966 | 0.8472 ± 0.0315 | 2,027.6 | 2,942 | 93.0 | 101.7 |
| `test_family` | `hrm` (98,115) | `dfs` | 0.9528 ± 0.0048 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 81.6 | 1,217 | 15.8 | 120.0 |
| `test_family` | `hrm` (98,115) | `best` (`T=8`) | 0.2528 ± 0.0509 | 0.5917 ± 0.0878 | 0.8639 ± 0.0048 | 203.7 | 2,628 | 35.8 | 103.7 |
| `test_family` | `hrm` (98,115) | `cgrt` | 0.1111 ± 0.0173 | 0.3472 ± 0.0096 | 0.8222 ± 0.0096 | 962.9 | 3,079 | 111.9 | 98.7 |
| `test_mirror_deep` | `flat` (105,762) | `dfs` | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** | **41.9** | **1,211** | **20.9** | **120.0** |
| `test_mirror_deep` | `flat` (105,762) | `best` | 0.3833 ± 0.2484 | 0.7111 ± 0.1192 | 0.9306 ± 0.0096 | 85.3 | 2,185 | 36.0 | 111.7 |
| `test_mirror_deep` | `flat` (105,762) | `cgrt` | 0.3250 ± 0.2567 | 0.6472 ± 0.1515 | 0.9167 ± 0.0301 | 188.9 | 2,382 | 56.0 | 110.0 |
| `test_mirror_deep` | `loop` (98,922) | `dfs` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 250.4 | 1,211 | 20.2 | 120.0 |
| `test_mirror_deep` | `loop` (98,922) | `best` (`T=8`) | 0.3611 ± 0.2000 | 0.6917 ± 0.0804 | 0.9306 ± 0.0127 | 534.8 | 2,293 | 35.1 | 111.7 |
| `test_mirror_deep` | `loop` (98,922) | `cgrt` | 0.1361 ± 0.0209 | 0.5639 ± 0.0774 | 0.8944 ± 0.0127 | 2,509.2 | 2,631 | 100.5 | 107.3 |
| `test_mirror_deep` | `hrm` (98,115) | `dfs` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 116.2 | 1,211 | 17.4 | 120.0 |
| `test_mirror_deep` | `hrm` (98,115) | `best` (`T=8`) | 0.6028 ± 0.0679 | 0.8139 ± 0.0555 | 0.9361 ± 0.0096 | 205.5 | 1,952 | 29.1 | 112.3 |
| `test_mirror_deep` | `hrm` (98,115) | `cgrt` | 0.1528 ± 0.0292 | 0.6000 ± 0.0804 | 0.9111 ± 0.0241 | 1,139.6 | 2,574 | 102.9 | 109.3 |

### 4.3 Test-Time Depth Sweep & `--random-depth 4 12` Control (`best` policy)

| Model | Split | `T=8` (`b1 / b4`, GF) | `T=16` (`b1 / b4`, GF) | `T=32` (`b1 / b4`, GF) | `T=16 − T=8` `b4` CI95 | `T=32 − T=8` `b4` CI95 |
|---|---|---|---|---|---|---|
| `loop` (3 seeds) | `test_mirror_id` | 0.364 / 0.881 (514) | 0.153 / 0.750 (1,359) | 0.128 / 0.703 (2,847) | `-0.131 [-0.189, -0.078]` | `-0.178 [-0.247, -0.111]` |
| `loop` (3 seeds) | `test_family` | 0.175 / 0.850 (483) | 0.103 / 0.720 (1,102) | 0.083 / 0.697 (2,245) | `-0.131 [-0.189, -0.078]` | `-0.153 [-0.219, -0.092]` |
| `loop` (3 seeds) | `test_mirror_deep` | 0.361 / 0.931 (535) | 0.131 / 0.819 (1,396) | 0.047 / 0.497 (3,608) | `-0.111 [-0.161, -0.064]` | `-0.433 [-0.514, -0.356]` |
| `hrm` (3 seeds) | `test_mirror_id` | 0.539 / 0.900 (208) | 0.103 / 0.689 (669) | 0.111 / 0.675 (1,353) | `-0.211 [-0.283, -0.144]` | `-0.225 [-0.297, -0.156]` |
| `hrm` (3 seeds) | `test_family` | 0.253 / 0.864 (204) | 0.086 / 0.692 (523) | 0.075 / 0.686 (1,056) | `-0.172 [-0.244, -0.106]` | `-0.178 [-0.250, -0.108]` |
| `hrm` (3 seeds) | `test_mirror_deep` | 0.603 / 0.936 (206) | 0.086 / 0.786 (691) | 0.061 / 0.675 (1,550) | `-0.150 [-0.208, -0.092]` | `-0.261 [-0.328, -0.192]` |
| `loop_rd` (`[4,12]`, s17) | `test_mirror_id` | **0.600 / 0.917** (432) | 0.208 / 0.742 (1,354) | 0.200 / 0.742 (2,735) | `-0.175 [-0.250, -0.108]` | `-0.175 [-0.250, -0.108]` |
| `loop_rd` (`[4,12]`, s17) | `test_family` | **0.233 / 0.875** (437) | 0.133 / 0.725 (1,078) | 0.133 / 0.725 (2,162) | `-0.150 [-0.217, -0.083]` | `-0.150 [-0.217, -0.083]` |
| `loop_rd` (`[4,12]`, s17) | `test_mirror_deep` | **0.617 / 0.950** (435) | 0.200 / 0.825 (1,318) | 0.058 / 0.500 (3,654) | `-0.125 [-0.183, -0.067]` | `-0.450 [-0.542, -0.367]` |

Key Stage 2 paired theorem-level bootstrap 95% CIs (`b1`, 2,000 resamples across `120` independent roots):
- `flat_cgrt_vs_best`: `-0.058 [-0.086, -0.033]` (`mirror_id`), `-0.031 [-0.050, -0.014]` (`family`), `-0.058 [-0.083, -0.036]` (`mirror_deep`).
- `hrm_cgrt_vs_best`: `-0.400 [-0.481, -0.325]` (`mirror_id`), `-0.142 [-0.192, -0.092]` (`family`), `-0.450 [-0.531, -0.369]` (`mirror_deep`).
- `flat_cgrt_vs_shuf`: `+0.281 [+0.219, +0.342]` (`mirror_id`), `+0.200 [+0.144, +0.261]` (`family`), `+0.269 [+0.208, +0.336]` (`mirror_deep`).
- `flat_dfs_vs_exact_sym`: `+0.997 [+0.992, +1.000]` (`mirror_id`), `+0.917 [+0.883, +0.947]` (`family`), `+1.000 [+1.000, +1.000]` (`mirror_deep`).
- `hrm_vs_flat_best`: `+0.161 [+0.111, +0.211]` (`mirror_id`), `-0.047 [-0.086, -0.011]` (`family`), `+0.219 [+0.172, +0.270]` (`mirror_deep`).

---

## 5. Stage 1 — Shared `INKY-MATH-SOAK-01` Corpus (One-Shot `sealed_eval`)

`val` (`N=111`) was used for checkpoint selection; `test_family` (`sealed_eval`, `N=198` steps / `134` theorems) was evaluated **once** after all runs locked. Distinct train corpus bytes stay fixed across exposures (`514,994` TLM / `843,343` PPT).

| Model | Params | Seen Toks (`×Params`, Eq. Ep) | Peak (GiB) | Wall (s) | `val` BPB / Top-1 | `sealed` BPB (micro) | `sealed` Tok Acc | `sealed` Greedy EM |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `TLM-flat-100k` (s17) | 102,065 | 1.65M (`16.2×`, `3.21` ep) | 0.387 | 272.7 | 4.3738 | 4.3409 | 0.2318 | 0.0000 |
| `TLM-loop-100k` (s17) | 101,495 | 1.65M (`16.3×`, `3.21` ep) | 0.541 | 300.6 | 4.3824 | 4.3896 | 0.2442 | 0.0000 |
| `TLM-hrm-100k` (s17) | 98,569 | 1.65M (`16.8×`, `3.21` ep) | 0.512 | 801.5 | 4.3746 | 4.3535 | 0.2325 | 0.0000 |
| **`TLM-flat-100k_100x`** (s17) | **102,065** | **10.20M (`99.95×`, `19.8` ep)** | **0.975** | **1,555.5** | **3.8458** | **3.7775** | **0.3284** | **0.0455 (9/198)** |
| `TLM-flat-1m_p1m` (s17) | 1,016,375 | 1.03M (`1.02×`, `2.01` ep) | 1.100 | 277.7 | 3.9911 | 3.9645 | 0.2904 | 0.0000 |
| `TLM-loop-1m_p1m` (s17) | 1,005,107 | 1.03M (`1.03×`, `2.01` ep) | 1.485 | 657.3 | 4.0431 | 3.9684 | 0.3031 | 0.0000 |
| `TLM-hrm-1m_p1m` (s17) | 1,011,087 | 1.03M (`1.02×`, `2.01` ep) | 1.412 | 587.4 | 4.0473 | 3.9660 | 0.2902 | 0.0000 |
| `TLM-flat-1m_p2.5m` (3 seeds) | 1,016,375 | 2.48M (`2.44×`, `4.81` ep) | 1.101 | 553–774 | 3.7469 ± 0.0358 | 3.6788 ± 0.0191 | 0.3296 | 0.0000 |
| **`TLM-flat-1m_p5m`** (best @ 900) | **1,016,375** | **4.96M run (`3.72M` @ best)** | **1.101** | **1,690.6** | **3.6604** (`3.6858` @ 1200) | **3.5690** | **0.3482** | **0.0253 (5/198)** |
| `TLM-flat-5m_p410k` (s17) | 4,977,607 | 0.41M (`0.08×`, `0.80` ep) | 1.558 | 375.7 | 4.2767 | 4.2624 | 0.2566 | 0.0000 |
| `TLM-flat-5m_p1m` (s17) | 4,977,607 | 1.03M (`0.21×`, `2.01` ep) | 1.544 | 612.1 | 3.8860 | 3.8113 | 0.3129 | 0.0000 |
| `PPT-A-100k` (3 seeds) | 103,611 | 2.03M (`19.6×`, `2.41` ep) | 0.32–0.89 | 392–1,031 | `0.4054 ± 0.0156` (AUROC `0.6633`) | `0.4108 ± 0.0249` (top-1) | **AUROC `0.6754 ± 0.0177`** | loss `1.9624` |
| `PPT-B-100k` (s17) | 103,315 | 2.03M (`19.6×`, `2.41` ep) | 0.321 | 693.7 | `0.2883` (AUROC `0.5679`) | `0.3889` (top-1) | AUROC `0.5905` | loss `2.0697` |

**Note on micro vs macro BPB:** Global byte-weighted BPB (`sealed BPB`) weights long multi-line tactics more heavily; theorem-clustered paired bootstrap CIs average equally over the `134` independent theorem roots (so short tactics like `rfl` lower macro BPB by `~0.7` relative to micro BPB):
- `100k_100x − 100k (16×)`: macro BPB **`-1.1287 [-1.2817, -0.9817]`**, macro EM **`+0.0672 [+0.0299, +0.1119]`**.
- `1m_p5m (best) − 1m_p2.5m`: macro BPB **`-0.1444 [-0.1807, -0.1070]`**, macro EM **`+0.0373 [+0.0075, +0.0746]`**.
- `5m_p1m − 1m_p1m` (matched `1.03M` tok): macro BPB **`-0.2442 [-0.2906, -0.1967]`**.
- `loop_1m_p1m − flat_1m_p1m`: **`+0.0295 [+0.0069, +0.0531]`** (`flat` wins); `hrm_1m_p1m − flat_1m_p1m`: **`-0.0044 [-0.0275, +0.0182]`** (tied).
- `loop_100k − flat_100k`: **`+0.0970 [+0.0666, +0.1289]`**; `hrm_100k − flat_100k`: **`+0.0817 [+0.0492, +0.1146]`**.
- `PPT-A (3-seed mean) − PPT-B (s17)` macro top-1: **`+0.0101 [-0.0533, +0.0684]`** (NS).

---

## 6. Pareto Frontier & Compaction Takeaway

- **Graph proof-search specialist (`soak02-graph-hard`):** **`flat-100k + dfs`** (`105,762` params, `28–42 GFLOPs`, `16.6–20.9 s`, `1.30–1.32 GiB` peak commit, `120/120` Lean `4.19.0`-certified on all 3 splits) strictly Pareto-dominates `best`, `cgrt`, `cgrt_shuf`, `loop`, `hrm`, `bfs`, `random_dfs`, and budget-matched `exact_symbolic`. Do **not** promote multi-context CGRT branching or unstabilized depth extrapolation.
- **Tactic generator specialist (`INKY-MATH-SOAK-01` corpus):**
  - *Best byte-efficiency per parameter:* **`TLM-flat-100k_100x`** (`102K` params, `3.7775` BPB, `4.55%` greedy exact match, `<1 GiB` peak).
  - *Best absolute accuracy:* **`TLM-flat-1m_p5m` @ step 900** (`1.02M` params, `3.5690` BPB, `2.53%` greedy exact match, `1.10 GiB` peak).
- **Candidate ranker (`PPT`):** **`PPT-A-100k`** (`104K` params, `0.6754` AUROC, `1.77×` faster than `PPT-B`) stays preferred over `PPT-B`, though `top1` is statistically tied on `sealed_eval`.

**Artifacts:** `27` SHA-256-indexed final checkpoints (`88.14 MB` total) stored outside git under `<WORK_ROOT>/runs/` — see [checkpoint_index.json](checkpoint_index.json). Zero `sorry`, `admit`, `unsafe`, or `native_decide` across all ingested proofs and certificates.
