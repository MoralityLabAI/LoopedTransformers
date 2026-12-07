#!/usr/bin/env bash
set -euo pipefail
root=${DORY_ROOT:-/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce}
here=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH="$root/cuda/lib:/usr/lib/wsl/lib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$here"
python3 - <<'PY'
import json
from pathlib import Path
rows = [json.loads(x) for x in Path('development.jsonl').read_text().splitlines()]
base = next(x for x in rows if x['id']=='reason-04' and not x['spec'])
oracle = next(json.loads(x)['oracle'] for x in Path('faults.jsonl').read_text().splitlines() if 'reason-04-fault--1' in x)
base['trace']=True
test = dict(base, spec=True, oracle=oracle, fault=-1)
Path('diagnostic.jsonl').write_text(json.dumps(base)+'\n'+json.dumps(test)+'\n')
PY
nice -n 10 ./dory_lookup "$root/storyworld/sprite-dory-Q4_K_M.gguf" 2 113 < diagnostic.jsonl > diagnostic-results.jsonl 2> diagnostic-runtime.log
