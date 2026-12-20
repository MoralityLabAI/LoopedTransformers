#!/usr/bin/env bash
# Run inside the pinned Mathlib project. The argument is the extracted archive.
set -euo pipefail
root=$(cd "$1" && pwd)
pkg="$root/lcgrt_v3"
data="$root/named"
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
compile "$pkg/lean_order" LeanExhaust "$root/order"
for m in WordFrame Conditional; do
  compile "$pkg/lean_frame" "$m" "$root/frame"
done
for m in Generators Subterms BitModel PremiseBound ColorBound; do
  compile "$pkg/lean_named" "$m" "$data"
done
compile "$root" NamedProofs "$data"
if [[ "${2:-}" != "--core" ]]; then
  for m in NamedTeachers NamedPrior NamedFull NamedChoices NamedCores NamedOptima; do
    compile "$data" "$m" "$data"
  done
fi
echo "For new Lean files, use LEAN_PATH=$out"
