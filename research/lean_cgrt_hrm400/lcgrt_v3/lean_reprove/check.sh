#!/usr/bin/env bash
# Run in the trusted pinned Lake project, passing the extracted package root.
set -euo pipefail
R=$(cd "$1" && pwd)
D="$R/lcgrt_v3/lean_reprove"
P="$R/reprove"
B=$(mktemp -d "$R/lean-build.XXXXXXXX")
cp "$D/Server.lean" "$B/Server.lean"
L=${LAKE:-lake}
export LEAN_PATH="$B" REPROVE_DIR="$B"
echo "Building in $B"
build() {
  local m=$1
  "$L" env lean -s 65536 -j 3 -R "$D" -o "$B/$m.olean" "$D/$m.lean" > "$B/$m.txt" || {
    cat "$B/$m.txt"; return 1;
  }
  echo "$m checked"
}
verify() {
  local m=$1
  "$L" env lean -s 65536 -j 3 -R "$P" "$P/$m.lean" > "$B/$m.txt" || {
    cat "$B/$m.txt"; return 1;
  }
  diff --strip-trailing-cr "$P/$m.txt" "$B/$m.txt"
  echo "$m checked"
}
for m in BaseLibrary Wire View Engine Server Tactics Examples Highlights; do build "$m"; done
diff --strip-trailing-cr "$P/Examples.txt" "$B/Examples.txt"
verify Reproofs
verify Solutions
verify IsolatedProofs
verify RetrievedProofs
if [[ "${2:-}" != "--proofs" ]]; then
  # The export process alone loads the downstream library.
  build Export
  build Index
  for f in types scopes library; do cmp "$P/$f.jsonl" "$B/$f.jsonl"; done
  echo "Statements, import scopes and earlier source data matched"
fi
echo "Compiled module directory for the Python host: $B"
