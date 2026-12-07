#!/usr/bin/env bash
set -euo pipefail
root=${DORY_ROOT:-/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce}
here=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH="$root/cuda/lib:/usr/lib/wsl/lib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$here"
python3 dev_roster.py
(head -n 2 pilot.jsonl; cat development.jsonl) | nice -n 10 ./dory_lookup "$root/storyworld/sprite-dory-Q4_K_M.gguf" 2 113 > development-with-warmup.jsonl 2> development-runtime.log
tail -n +3 development-with-warmup.jsonl > development-results.jsonl
python3 analyze.py
