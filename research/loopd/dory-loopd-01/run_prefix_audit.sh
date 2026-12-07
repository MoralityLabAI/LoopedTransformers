#!/usr/bin/env bash
# Run only on the operator's authorized Dory host. Preserve original receipts.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: bash run_prefix_audit.sh OUTSIDE_REPO_NEW_DIR {gpu|no_graph|cpu}" >&2
    exit 2
fi
mode=$2
case "$mode" in gpu|no_graph|cpu) ;; *) exit 2 ;; esac
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
out=$(realpath -m "$1")
case "$out/" in "$repo/"*) echo "Output must be outside the repository" >&2; exit 2 ;; esac
mkdir "$out" # reject existing directory
root=${DORY_ROOT:-/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce}
src="$root/llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce"
lib="$root/build/bin"
model="$root/storyworld/sprite-dory-Q4_K_M.gguf"
export LD_LIBRARY_PATH="$lib:$root/cuda/lib:/usr/lib/wsl/lib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$out"
git -C "$here" rev-parse HEAD > "$out/experiment-commit.txt"
printf '%s\n' "$mode" > "$out/requested-mode.txt"
sha256sum "$model" "$lib/libllama.so.0.6.0" > "$out/input-sha256.txt"
grep -q '^7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab ' "$out/input-sha256.txt"
grep -q '^061b864fafd2aab1846ea9cb477969d03c2cf476b56fb10aaa05c0a9fe020cb2 ' "$out/input-sha256.txt"
if [[ -e "$src/.git" ]]; then
    git -C "$src" rev-parse HEAD > "$out/runtime-source-commit.txt"
    grep -qx '98a74c97ea09ac72f6ceda1559808fc0a2f447ce' "$out/runtime-source-commit.txt"
fi
# Refuse to silently assume the graph-off switch exists in the pinned source.
if [[ "$mode" == no_graph ]]; then
    if ! grep -R -n 'GGML_CUDA_DISABLE_GRAPHS' "$src/ggml/src/ggml-cuda" > "$out/graph-switch-source.txt"; then
        echo "Graph disable switch not located; inspect pinned runtime" >&2
        exit 3
    fi
fi
g++ -std=c++17 -O2 -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" \
    "$here/dory_prefix_audit.cpp" -L"$lib" -Wl,-rpath,"$lib" \
    -Wl,-rpath-link,"$lib" -Wl,-rpath-link,"$root/cuda/lib" \
    -lllama -lggml -lggml-base -o "$out/dory_prefix_audit"
ldd "$out/dory_prefix_audit" > "$out/loaded-libraries.txt"
loaded=$(awk '/libllama.so/{print $3; exit}' "$out/loaded-libraries.txt")
[[ -f "$loaded" ]]
[[ $(sha256sum "$loaded" | cut -d' ' -f1) == 061b864fafd2aab1846ea9cb477969d03c2cf476b56fb10aaa05c0a9fe020cb2 ]]
python3 - "$here" "$out" <<'PY'
import ast
import json
import sys
from pathlib import Path

here, out = map(Path, sys.argv[1:])
tree = ast.parse((here / "dev_roster.py").read_text(encoding="utf-8"))
assign = next(x for x in tree.body if isinstance(x, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "prompts" for t in x.targets))
roster = ast.literal_eval(assign.value)
domain, prompt = roster[4]
assert domain == "reason"
rows = [json.loads(s) for s in (here / "diagnostic-results.jsonl").read_text().splitlines()]
base = next(r for r in rows if r["id"] == "reason-04" and not r["spec"])
oracle = base["generated_ids"]
assert len(oracle) == 16 and oracle[14:] == [26223, 44433]
rendered = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"
(out / "input.jsonl").write_text(json.dumps({"prompt": rendered, "oracle": oracle}) + "\n")
PY
if command -v nvidia-smi >/dev/null; then
    nvidia-smi > "$out/nvidia-before.txt" || true
fi
set +e
case "$mode" in
    gpu)
        env -u GGML_CUDA_DISABLE_GRAPHS timeout -k 10s 300s nice -n 10 \
            "$out/dory_prefix_audit" "$model" 2 113 < "$out/input.jsonl" > "$out/results.jsonl" 2> "$out/runtime.log"
        rc=$?
        ;;
    no_graph)
        GGML_CUDA_DISABLE_GRAPHS=1 timeout -k 10s 300s nice -n 10 \
            "$out/dory_prefix_audit" "$model" 2 113 < "$out/input.jsonl" > "$out/results.jsonl" 2> "$out/runtime.log"
        rc=$?
        ;;
    cpu)
        timeout -k 10s 1200s nice -n 10 "$out/dory_prefix_audit" "$model" 2 0 \
            < "$out/input.jsonl" > "$out/results.jsonl" 2> "$out/runtime.log"
        rc=$?
        ;;
esac
set -e
printf '%s\n' "$rc" > "$out/exit-status.txt"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi > "$out/nvidia-after.txt" || true
fi
if [[ "$rc" != 0 ]]; then
    echo "Incomplete audit, raw output retained at $out" >&2
    exit "$rc"
fi
python3 "$here/summarize_prefix_audit.py" "$out/results.jsonl" "$out/summary.json"
