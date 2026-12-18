#!/bin/bash
# Runs the sweep of paper Appendix E: one scale_one.py call per line of JOBS.
# usage: run_sweep.sh [OUT.jsonl] [JOBS.txt]     (defaults: results_new.jsonl, jobs.txt, next to this script)
# PARALLEL=2 runs two jobs at a time (default 1); MEM_GB limits each job's address space (default 120), so that a
# job that needs too much memory fails with an ordinary Python error instead of exhausting the machine.
here=$(cd "$(dirname "$0")" && pwd)
export here OUT=${1:-$here/results_new.jsonl} PYTHON=${PYTHON:-python} MEM_GB=${MEM_GB:-120}
one() {
  ulimit -v $((MEM_GB * 1024 * 1024))
  err=$(mktemp)
  out=$(timeout 3600 "$PYTHON" "$here/scale_one.py" "$@" 2>"$err" </dev/null | tail -1; exit ${PIPESTATUS[0]}); rc=$?
  case "$out" in
    "{"*) ;;
    *) out="{\"job\": \"$*\", \"error\": \"rc=$rc $(tail -1 "$err" | tr -d '"\\\t' | cut -c1-300)\"}" ;;
  esac
  rm -f "$err"
  echo "$out" | tee -a "$OUT"
}
export -f one
xargs -P "${PARALLEL:-1}" -L 1 -a "${2:-$here/jobs.txt}" bash -c 'one "$@"' _
