#!/usr/bin/env bash
# Run inside the pinned Mathlib project. The argument is the extracted archive.
set -euo pipefail
root=$(cd "$1" && pwd)
pkg="$root/lcgrt_v3"
data="$root/native"
out=$(mktemp -d)
echo "Checking in $out"
lake_bin=${LAKE:-lake}
compile() {
  local dir=$1 name=$2 ref=$3
  if ! LEAN_PATH="$out" "$lake_bin" env lean -j 3 -s 65536 -R "$dir" \
      -o "$out/$name.olean" "$dir/$name.lean" > "$out/$name.txt"; then
    cat "$out/$name.txt"
    return 1
  fi
  diff --strip-trailing-cr "$ref/$name.txt" "$out/$name.txt"
  echo "$name checked"
}
compile "$pkg/lean_profile" LeanProfile "$root/order"
compile "$pkg/lean_order" LeanOrder "$root/order"
for m in NativeSystems NativeGraph Native NativeAudit ContextBound Guards; do
  compile "$pkg/lean_native" "$m" "$data"
done
for m in Queries Masks Proofs Demo; do
  compile "$data" "$m" "$data"
done
compile "$root" NativeProofs "$data"
echo "For new Lean files, use LEAN_PATH=$out"
