#!/usr/bin/env bash
# Detached GRPO training wrapper for RunPod H200 pods, with hang and idle-stop spend guards.
#
#   setsid nohup bash scripts/pod/run_detached.sh > "${WS:-/workspace}/run_wrapper.log" 2>&1 < /dev/null &
#   Run 2: prefix with CONFIG=configs/run2_think.yaml OUT=outputs/run2_think
#
# Guard 1 (hang): if run.log has not grown for HANG_MIN minutes, the tracked process group is killed.
# Guard 2 (idle): AUTOSTOP_MIN minutes after the run ends, the pod stops itself (preserving $WS).
#   Create "$WS/no_autostop" to cancel auto-stop.
set -uo pipefail

WS=${WS:-/workspace}
# shellcheck disable=SC1091
source "$WS/env.sh"
OUT=${OUT:-outputs/run1_nothink}
CONFIG=${CONFIG:-configs/run1_nothink.yaml}
HANG_MIN=${HANG_MIN:-45}
AUTOSTOP_MIN=${AUTOSTOP_MIN:-30}
POD_ID=${RUNPOD_POD_ID:-$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')}

mkdir -p "$OUT"
date -u +%FT%TZ > "$OUT/run_start"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 60 > "$OUT/gpu_trace.log" 2>&1 &
GPU_PID=$!

setsid python -m train.run_grpo --config "$CONFIG" > "$OUT/run.log" 2>&1 &
RUN_PID=$!
echo "$RUN_PID" > "$OUT/run_pid"

status=finished
while kill -0 "$RUN_PID" 2>/dev/null; do
    sleep 60
    age=$(( $(date +%s) - $(stat -c %Y "$OUT/run.log") ))
    if (( age > HANG_MIN * 60 )); then
        status=hung
        echo "run.log silent for ${age}s: terminating process group -$RUN_PID" | tee -a "$OUT/run.log"
        kill -INT -- "-$RUN_PID" 2>/dev/null || true
        sleep 60
        kill -KILL -- "-$RUN_PID" 2>/dev/null || true
        ray stop --force > /dev/null 2>&1 || true
        break
    fi
done
wait "$RUN_PID"; rc=$?
kill "$GPU_PID" 2>/dev/null || true
echo "$rc" > "$OUT/run_rc"
echo "$status" > "$OUT/run_status"
date -u +%FT%TZ > "$OUT/run_end"

python -m eval.run_summary --run-dir "$OUT" > "$OUT/run_summary.out" 2>&1
df -BG "$WS" | tail -1 > "$OUT/disk_after.txt"
du -sBG "$OUT/checkpoints" "$OUT" >> "$OUT/disk_after.txt" 2>&1

echo "run ended rc=$rc status=$status; pod $POD_ID stops itself in ${AUTOSTOP_MIN} min"
sleep $(( AUTOSTOP_MIN * 60 ))
if [[ -e "$WS/no_autostop" ]]; then
    echo "autostop cancelled by $WS/no_autostop"
else
    echo "autostop: stopping pod $POD_ID"
    runpodctl stop pod "$POD_ID"
fi
