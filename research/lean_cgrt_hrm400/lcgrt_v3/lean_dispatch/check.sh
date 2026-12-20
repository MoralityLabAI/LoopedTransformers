#!/usr/bin/env bash
# Run from the trusted Lake project with the extracted bundle as argument.
set -euo pipefail
R=$(cd "$1" && pwd)
D="$R/lcgrt_v3/lean_dispatch"
A="$R/lcgrt_v3/lean_reprove"
P="$R/programs"
B=$(mktemp -d "$R/dispatch-build.XXXXXXXX")
L=${LAKE:-lake}
export LEAN_PATH="$B"
cp "$D/Server.lean" "$B/Server.lean"
echo "Building in $B"
build() {
  local src=$1 m=$2
  "$L" env lean -s 65536 -j 3 -R "$src" -o "$B/$m.olean" "$src/$m.lean" > "$B/$m.txt" || {
    cat "$B/$m.txt"; return 1;
  }
  echo "$m checked"
}
for m in BaseLibrary Wire View Engine Tactics Examples; do build "$A" "$m"; done
for m in Dispatch Confirm Server; do build "$D" "$m"; done
diff --strip-trailing-cr "$P/Examples.txt" "$B/Examples.txt"
if [[ "${2:-}" == "--build" ]]; then echo "Built in $B"; exit 0; fi
for m in TrainProofs EvalProofs Solutions; do
  "$L" env lean -s 65536 -j 3 "$P/$m.lean" > "$B/$m.txt" || {
    cat "$B/$m.txt"; exit 1;
  }
  diff --strip-trailing-cr "$P/$m.txt" "$B/$m.txt"
  echo "$m checked"
done
echo "Compiled module directory for the Python host: $B"
