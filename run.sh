#!/bin/bash
# One pipeline for every task:  enh mask -> L2 -> W4 -> W4 predictions (val, test).
# Usage: bash run.sh --task ct|flair|t1ce [--from enh|l2|w4|w4pred] [any config override, e.g. --root DIR]
# Every stage resumes from its own state and is skipped when finished; a crash is retried up to 3 times.
# The data must already be in the standard layout (prep/*.py). Status lines -> <root>/runs/status.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
TASK=""; FROM=enh; ARGS=()
while [ $# -gt 0 ]; do
  case $1 in
    --task) TASK=$2; shift 2;;
    --from) FROM=$2; shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done
[ -n "$TASK" ] || { echo "usage: bash run.sh --task ct|flair|t1ce [--from STAGE] [overrides]"; exit 1; }
get(){ $PY -m w4lib.config --task $TASK --stage $1 "${ARGS[@]}" --get $2; }
RUNS=$(get l2 runs); mkdir -p "$RUNS"; ST=$RUNS/status
st(){ echo "$(date '+%m-%d %H:%M') $TASK $*" | tee -a "$ST"; }
ORDER=" enh l2 w4 w4pred "
[[ $ORDER == *" $FROM "* ]] || { echo "--from must be one of:$ORDER"; exit 1; }
SKIP=${ORDER%% $FROM *}                 # stages before --from
stage(){   # name, command...
  local name=$1; shift; local crash=0
  [[ "$SKIP " == *" $name "* ]] && { st "${name}_SKIP (--from $FROM)"; return 0; }
  while true; do
    "$@" >> "$RUNS/$name.log" 2>&1; rc=$?
    [ $rc = 0 ] && { st "${name}_DONE"; return 0; }
    [ $rc = 3 ] && { st "${name} stopped by max_hours, resuming"; continue; }
    crash=$((crash+1)); st "${name}_CRASH $crash rc=$rc"
    [ $crash -ge 3 ] && { st "${name}_FAILED"; exit 1; }
    sleep 60
  done
}
st PIPELINE_START "${ARGS[*]}"
stage enh     $PY -u w4.py mask --task $TASK "${ARGS[@]}"
stage l2      $PY -u w4.py train --task $TASK --stage l2 "${ARGS[@]}"
stage w4      $PY -u w4.py train --task $TASK --stage w4 "${ARGS[@]}"
W4=$(get w4 out)/$(get w4 final).pt
stage w4pred  $PY -u w4.py predict --task $TASK --ckpt "$W4" --name w4 --splits val,test "${ARGS[@]}"
st PIPELINE_DONE
