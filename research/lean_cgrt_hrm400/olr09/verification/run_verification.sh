#!/usr/bin/env bash
# Reproduce the independent verification of the OLR-09 review package.
#
# Usage: run_verification.sh <lean4 source at 6caaee84> <PR 318 research/lean_cgrt_hrm400 at 673f71f2, LF endings> <out dir>
#   Run from research/lean_cgrt_hrm400/olr09 in a checkout of PR 399.
#   Needs `lean` 4.19.0 on PATH and Python 3 with numpy and scipy. Writes only under <out dir>.
#   Export PR 318 with LF endings, or the review's blob-identity check fails on Windows:
#     git -c core.autocrlf=false -c core.eol=lf archive 673f71f2 research/lean_cgrt_hrm400 | tar -x -C <dir>
set -u
SRC=$1; R=$2; OUT=$3
HERE=$(pwd)
REV=$HERE/review; VER=$HERE/verification; RES=$HERE/../results
Z=$R/results/olr08b/olr08b-full_AUDIT.zip
mkdir -p "$OUT/lean" "$OUT/checks"
lf() { python -I -c "import sys; p=sys.argv[1]; b=open(p,'rb').read(); open(p,'wb').write(b.replace(b'\r\n', b'\n'))" "$1"; }
py() { python -I -X utf8 "$@"; }

echo "== inputs" > "$OUT/ledger.txt"
python -I -c "
import hashlib, sys
for p in sys.argv[1:]: print(hashlib.sha256(open(p,'rb').read()).hexdigest(), p)
" "$REV/olr09_review.zip" "$Z" "$RES/olr08b_pr399/cal/olr08b-cal_AUDIT.zip" >> "$OUT/ledger.txt"
lean --version >> "$OUT/ledger.txt"
python -I -c "import sys, numpy, scipy; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__)" >> "$OUT/ledger.txt"

echo "== lean" >> "$OUT/ledger.txt"
for f in TransitionSystem CacheInvariance FactorRescaling; do
  lean "$REV/lean/$f.lean" > "$OUT/lean/$f.compile.log" 2>&1
  echo "$f exit=$? bytes=$(wc -c < "$OUT/lean/$f.compile.log")" >> "$OUT/ledger.txt"
done
: > "$OUT/lean/axioms.log"
for f in TransitionSystem CacheInvariance FactorRescaling; do
  lean "$VER/lean/${f}_axioms.lean" >> "$OUT/lean/axioms.log" 2>&1
done
lf "$OUT/lean/axioms.log"
if diff <(grep "^'" "$OUT/lean/axioms.log") <(grep "^'" "$REV/outputs/lean_axioms.log" | tr -d '\r') > /dev/null; then
  echo "axioms: identical to review/outputs/lean_axioms.log" >> "$OUT/ledger.txt"
else
  echo "axioms: DIFFER from review/outputs/lean_axioms.log" >> "$OUT/ledger.txt"
fi

echo "== review checks" >> "$OUT/ledger.txt"
run() {
  n=$1; shift
  start=$(date +%s)
  py "$REV/checks/$n.py" "$@" > "$OUT/checks/$n.out" 2>&1
  code=$?
  lf "$OUT/checks/$n.out"
  if diff -q "$OUT/checks/$n.out" <(tr -d '\r' < "$REV/outputs/$n.out") > /dev/null; then same=identical; else same=differs; fi
  echo "$n exit=$code seconds=$(( $(date +%s) - start )) output=$same" >> "$OUT/ledger.txt"
}
run e_static_audit "$R"
run a_transition_checks
run b_c_checks
run a_audit_archive "$Z"
run e_history_information "$Z"
run f_cache_checks "$R/olr08b/mms_cache.py" "$Z"
run d_bpd_checks "$R/olr08b/bpd_frontier.py"
diff "$OUT/checks/d_bpd_checks.out" <(tr -d '\r' < "$REV/outputs/d_bpd_checks.out") > "$OUT/checks/d_bpd_checks.diff"

echo "== campaign 2 and source pool" >> "$OUT/ledger.txt"
py "$VER/check_campaign2.py" "$RES/olr08b_pr399/cal/olr08b-cal_AUDIT.zip" > "$OUT/campaign2.out" 2>&1
echo "check_campaign2 exit=$?" >> "$OUT/ledger.txt"; lf "$OUT/campaign2.out"
py "$VER/check_unspent_pool.py" "$SRC" "$RES/olr08_spent/spent_cohorts.json" "$RES/olr08a/preoutcome/registry.json" \
  "$HERE/../olr08/run08.py" "$R/results/olr08b/preoutcome/registry.json" "$HERE/../olr08b" > "$OUT/unspent_pool.out" 2>&1
echo "check_unspent_pool exit=$?" >> "$OUT/ledger.txt"; lf "$OUT/unspent_pool.out"
lf "$OUT/ledger.txt"
cat "$OUT/ledger.txt"
