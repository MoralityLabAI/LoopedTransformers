# VOLTRON-NATIVE-01 (Stages A–C): Voltron 1.2 Mini Local Runtime, Native Capability & Engram Dissection

- **Model**: [`Akahsizrr/voltron-1.2-mini`](https://huggingface.co/Akahsizrr/voltron-1.2-mini) @ `431f1a60399517f28948114cc4e4655f73cda537` (22-file manifest in [voltron12_sha256.json](./receipts/voltron12_sha256.json); `model.safetensors` = `3,981,923,624` bytes, SHA256 `994f2161cfe30ba15fdbc6357135d3c289635f060b6a37147c6ec49da61e602b`)
- **Architecture**: 1.73B `Lfm3ForCausalLM` backbone (`hidden_size=2048`, 24 layers: 13 `conv`, 5 `sliding_attention` with window 256, 6 `full_attention`) coupled with 3,034,554,368 BF16 conditional n-gram table parameters (`ngram_mmap/layer_{0..5}_embed.pt`, 6.07 GB) injected at layers `[2, 10, 18]` (`D=1536`) and `[6, 14, 22]` (`D=3072`).
- **Hardware**: NVIDIA GeForce RTX 5080 Laptop GPU (`16303 MiB`, `sm_120`, `bf16: True`), 47.12 GB host RAM, local NVMe.

## Executed Findings & Critical Runtime Discoveries

### Stage A: Runtime Configuration Matrix ([stage_a_executed_receipts.json](./receipts/stage_a_executed_receipts.json))
1. **Stock Startup Bug**: `load_ngram_mmap_dir()` calls `attach_voltron_ngram_configs()`, running `w.normal_()` over all 3.035B CPU parameters (~`44.5s` WSL2 unmodified load) before `load_state_dict(..., assign=True)` discards them. Skipping dummy `normal_()` (`fast_ngram_init`) reduces load time from `~44.5s` to `11.50s` Windows / `32.07s` WSL2.
2. **`transformers 5.24.1` `cache=` vs `past_key_values=` Bug**: Under `transformers 5.24.1`, `GenerationMixin` passes `cache=DynamicCache(...)`, which `Lfm3ForCausalLM.forward(past_key_values=...)` leaves unbound (`1-step logit max diff = 4.75`), causing unpatched `model.generate(..., use_cache=True)` to drop history on every token. Bridging `cache -> past_key_values` via `patch_lfm3_cache_kwarg()` restores exact generation parity.
3. **16K+ OOM & Chunked Prefill Fix**: Despite SDPA, `Lfm3Model` builds 4D masks, triggering `16.00 GiB` OOM at `ctx=16384`. Enabling `--prefill-chunk-size 4096` scales cleanly across **`4096 -> 16384 -> 32768 -> 65536`** at **`6678.2–6678.7 MB`** peak VRAM (`4414.81 tok/s` prefill, `8.58 tok/s` decode at `64K`).
4. **Windows vs WSL2 + Triton**: Native WSL2 `triton 3.7.1` (`sm_120`) segfaults in `triton/compiler/compiler.py:468 (_init_handles)` during `lfm3_causal_conv1d` ([stage_a_wsl_triton_segfault.txt](./receipts/stage_a_wsl_triton_segfault.txt)). Forcing PyTorch `F.conv1d` fallback (`--disable-triton-conv`) runs cleanly at **`24.77–41.62 tok/s`** decode vs `2.83–10.40 tok/s` on Windows.
5. **Quantization**: Experimental per-row INT8 n-gram tables ([quantized_ngram.py](./quantized_ngram.py)) preserve `0.99988` cosine (`KL=0.00052`) while saving `2.98 GB` (`bf16_int8_mem_cuda`: `6.86 GB` VRAM vs `9.69 GB` BF16 CUDA tables). `bnb_nf4_cpu_mmap` runs in `1.85 GB` VRAM (`cosine=0.9503`, `KL=0.0247`).

### Stage B: Native Capability Roster ([stage_b_voltron12_bf16.json](./receipts/stage_b_voltron12_bf16.json))
- **Overall**: **27 / 40 verified (`67.5%`)** (`24/32 = 75.0%` fresh-generated, `3/8 = 37.5%` public-replication; `26,476` output tokens, `10,430` `</think>` reasoning tokens, `1329.84s` total).
- **By Domain**:
  - `boolean_repair`: `4/4 (100%)` | `bpd_nullspace`: `4/4 (100%)` | `contextual_retrieval`: `4/4 (100%, 118.0 avg toks)` | `instruction_following`: `4/4 (100%)`
  - `math`: `3/4 (75%)` | `pointer_chasing`: `3/4 (75%)` | `python_code`: `2/4 (50%)` | `storyworld`: `2/4 (50%)`
  - `lean_proof`: `1/4 (25%, live Lean 4)` | `sudoku`: `0/4 (0%, hit 1024-tok limit)`
- **Voltron 1.1 Mini Comparison Note**: Not executed locally because `Akahsizrr/voltron-1.1-mini` weight+table footprint (~4–9 GB) exceeded safe disk headroom while `D:` was near capacity (`<0.2 GB`).

### Stage C: Engram N-Gram Dissection ([stage_c_dissect.json](./receipts/stage_c_dissect.json))
- **Layer & Gate Telemetry**: Early `D=1536` injections (`inject_layer=[2,10,18]`) contribute `0.52%–3.65%` of residual norm (`emb_norm=2.88–3.30`), whereas `D=3072` layers `[6,14,22]` contribute `<0.18%` (`emb_norm=1.11–1.26`). Hash collision rate is `0.0000` across orders `(2, 3, 4)` on 40-token probes.
- **Teacher-Forced Interventions**: `intact` `mean_nll=1.19162` (`syntax=3.4271`, `fact=0.1239`, `math=0.8797`, `code=0.3358`); `zero` degrades syntax & factual (`mean_nll=1.20000`, `syntax=3.4724`); `gate_clamp_1.0` hurts prose/factual (`syntax=3.6070`, `fact=0.1710`) while lowering `code` NLL (`0.2729`), confirming the learned gate selectively shields factual/prose tokens; `int8_quantized_mem` (`-2.98 GB`) yields `mean_nll=1.19303` (`+0.0014`).
- **20-Task Token-Hunger Ablation**: Disabling memory (`zero`) preserves `50.0%` overall accuracy (`intact=50.0%`, `permuted_addr=55.0%`, `norm_matched_random=65.0%` at `640` toks; note `lean_pub_01/02` in Stage C hit WSL `E_UNEXPECTED` prior to the native `lean.exe` patch in `stage_b_roster.py`) while increasing mean output length from **`503.2` -> `540.1` tokens (`+36.9` toks/task)** — concentrated on `contextual_retrieval` (`+497`, `+52`), `instruction_following` (`+174`, `+75`), `python_code` (`+105`), and `bpd_nullspace` (`+31`, `+57`).

## Development Verdict & Next Recommendations
- **Verdict**: Conditional n-gram memory materially reduces sequence length / reasoning token-hunger (`-36.9` mean tokens on multi-domain tasks) and lowers syntax/factual NLL, with INT8 table quantization compressing memory by `2.98 GB` at `<0.0015` NLL cost; however, zero-ablated accuracy matches intact greedy decoding on reasoning/coding prompts under 640 tokens (`norm_matched_random` perturbation even hits `65%`).
- **Next**: Fix upstream `Lfm3ForCausalLM.forward` to accept `cache=` natively under `transformers >= 5.24`, skip `w.normal_()` before `assign=True` mmap loads, and benchmark INT8 CUDA tables with `max_new_tokens >= 2048` on Sudoku/Lean 4.
