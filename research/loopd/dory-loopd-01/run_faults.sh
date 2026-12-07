#!/usr/bin/env bash
set -euo pipefail
root=${DORY_ROOT:-/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce}
here=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH="$root/cuda/lib:/usr/lib/wsl/lib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$here"
python3 prepare_faults.py
nice -n 10 ./dory_lookup "$root/storyworld/sprite-dory-Q4_K_M.gguf" 2 113 < faults.jsonl > fault-results.jsonl 2> fault-runtime.log
python3 check_faults.py
