#!/bin/bash
# Run pipeline scripts in order from src/, logging each; stop on first failure.
# Usage: SAMPLE=main run_steps.sh step1 step2 ...
# machine-specific paths (python, log folder) go in local.env, which is not tracked
[ -f "$(dirname "$0")/local.env" ] && . "$(dirname "$0")/local.env"
PY=${PY:-python3}  # set PY to your virtualenv python
LOG=${LOG:-${TMPDIR:-/tmp}/rebuild_logs}
mkdir -p "$LOG"
cd "$(dirname "$0")/../../src" || exit 1
for s in "$@"; do
  echo "=== $(date +%H:%M:%S) ${SAMPLE:-main} $s"
  if ! $PY $s.py > "$LOG/${SAMPLE:-main}_$s.log" 2>&1; then
    echo "FAILED $s"; tail -20 "$LOG/${SAMPLE:-main}_$s.log"; exit 1
  fi
  tail -3 "$LOG/${SAMPLE:-main}_$s.log"
done
echo "ALL DONE"
