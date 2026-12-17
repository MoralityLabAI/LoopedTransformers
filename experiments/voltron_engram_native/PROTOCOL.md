# PROTOCOL — VOLTRON-NATIVE-01 (Stages A–C: Runtime Profiling, Capability Roster & Engram Dissection)

- **Repository / Branch**: `MoralityLabAI/LoopedTransformers` (`research/voltron-native-01-20261207`)
- **Pinned Model**: `Akahsizrr/voltron-1.2-mini` @ `431f1a60399517f28948114cc4e4655f73cda537`
- **Hardware Target**: NVIDIA GeForce RTX 5080 Laptop GPU (16303 MiB VRAM, `sm_120`), 47.12 GB host RAM, local NVMe storage, Windows native + WSL2 Ubuntu 24.04.

## Stage A: Local Inference Configuration & Memory/Throughput Matrix
1. Verify model card, `config.json`, `configuration_lfm3.py`, `modeling_lfm3.py`, `lfm3_conv.py`, `voltron_ngram.py`, and SHA256 digests prior to loading weights.
2. Benchmark supported configurations on RTX 5080 across Windows-native and WSL2:
   - `bf16_cpu_mmap` (BF16 backbone on CUDA, 3.035B n-gram tables mmap'd on CPU, plus cold vs warm page-in and official unmodified startup measurement).
   - `bf16_backbone_only` (`set_ngram_enabled(model, False)`).
   - `bf16_cuda_tables` (BF16 backbone + BF16 n-gram tables resident on CUDA).
   - `bf16_int8_mem_cpu` and `bf16_int8_mem_cuda` (experimental per-row symmetric INT8 table quantization).
   - `bnb_nf4_cpu_mmap` and `bnb_int8_cpu_mmap` (quantized backbone + CPU mmap tables).
3. Sweep context lengths `128`, `4096`, `16384`, `32768`, `65536`, testing chunked prefill (`--prefill-chunk-size 4096`) to isolate 4D SDPA mask OOM bounds.

## Stage B: Native Capability Evaluation Roster
- 40 deterministic tasks across 10 domains (`python_code`, `lean_proof`, `math`, `sudoku`, `pointer_chasing`, `boolean_repair`, `bpd_nullspace`, `storyworld`, `contextual_retrieval`, `instruction_following`).
- Separate `public_benchmark_replication` vs `fresh_generated` items via explicit `source` tags and prompt SHA256 digests.
- Record verified accuracy, output tokens, `</think>` reasoning tokens, latency, peak VRAM, and exact verifier outcomes. Compare against Voltron 1.1 Mini (`a95570987729146ea7e5892ae817eba3e547cfbe`) if local storage allows.

## Stage C: Engram N-Gram Memory Instrumentation & Causal Ablations
- Capture per-layer (`inject_layer in [2, 6, 10, 14, 18, 22]`) n-gram address uniqueness/collision rates across orders `(2, 3, 4)`, gate activations, retrieval norms, residual contribution ratios, and output entropy.
- Evaluate 18 causal interventions on fixed teacher-forced probes (`syntax_prose`, `factual_recall`, `math_pattern`, `program_structure`): `intact`, `zero`, `permuted_addr`, `shuffled_vec`, `ablate_order_{2,3,4}`, `ablate_layer_{0..5}`, `gate_clamp_{0.0,0.5,1.0}`, `norm_matched_random`, plus `int8_quantized_mem`.
- Re-evaluate 20 generative Stage B tasks under `intact`, `zero`, `permuted_addr`, and `norm_matched_random` to quantify domain-level accuracy drops and reasoning token hunger.
