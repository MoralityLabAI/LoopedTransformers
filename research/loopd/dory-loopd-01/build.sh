#!/usr/bin/env bash
set -euo pipefail
root=${DORY_ROOT:-/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce}
src="$root/llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce"
lib="$root/build/bin"
mkdir -p "$(dirname "$0")/build-tmp"
export TMPDIR="$(cd "$(dirname "$0")/build-tmp" && pwd)"
cd "$(dirname "$0")"
g++ -std=c++17 -O2 -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" dory_lookup.cpp -L"$lib" -Wl,-rpath,"$lib" -Wl,-rpath-link,"$lib" -Wl,-rpath-link,"$root/cuda/lib" -lllama -lggml -lggml-base -o dory_lookup
