# EXECUTION BUNDLE — `LoopedTransformers/experiments/voltron_engram_native`

## Environment & Pinned Inputs
- Windows Python: `C:\Users\patri\.venvs\dg-rv2-torch\Scripts\python.exe` (`torch 2.11.0+cu128`, `transformers 5.24.1`, `bitsandbytes 0.50.2`)
- WSL2 Python: `/home/tester/.venvs/voltron-wsl/bin/python` (`torch 2.13.0+cu129`, `triton 3.7.1`)
- Model path: `D:\models\voltron-1.2-mini` (`Akahsizrr/voltron-1.2-mini@431f1a60399517f28948114cc4e4655f73cda537`)
- Native Lean 4 binary: `C:\Users\patri\.elan\toolchains\leanprover--lean4---v4.34.1\bin\lean.exe`

## Unit Tests
```powershell
python test_stage_a.py
python test_stage_b.py
```

## Executed Stage Commands
```powershell
# Stage A (Windows configuration matrix + CUDA tables + chunked 4K-64K contexts)
python stage_a_profile.py --model-dir D:\models\voltron-1.2-mini --out receipts\stage_a_win_native.json
python stage_a_profile.py --model-dir D:\models\voltron-1.2-mini --configs bf16_cuda_tables --contexts 128 4096 --out receipts\stage_a_win_cuda_tables.json
python stage_a_profile.py --model-dir D:\models\voltron-1.2-mini --configs bf16_cpu_mmap --contexts 4096 16384 32768 65536 --prefill-chunk-size 4096 --out receipts\stage_a_win_chunked_ctx.json

# Stage A (WSL2 PyTorch-conv fallback after reproducing Triton _init_handles SIGSEGV)
python stage_a_profile.py --model-dir /mnt/d/models/voltron-1.2-mini --configs bf16_cpu_mmap bf16_backbone_only bf16_int8_mem_cuda bf16_cuda_tables --contexts 128 4096 --disable-triton-conv --out receipts/stage_a_wsl_fallback.json

# Stage B (40-item native capability roster)
python stage_b_eval.py --model-dir D:\models\voltron-1.2-mini --table-device cuda --max-new-tokens 1024 --out receipts\stage_b_voltron12_bf16.json

# Stage C (6-layer telemetry, 18 TF causal interventions, INT8 sensitivity, 20-task token-hunger ablation)
python stage_c_dissect.py --model-dir D:\models\voltron-1.2-mini --table-device cuda --max-new-tokens 640 --out receipts\stage_c_dissect.json
```
