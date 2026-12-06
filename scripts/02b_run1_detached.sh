#!/usr/bin/env bash
# Run 1 (thinking OFF, leetcode_rh) on the pod, detached from SSH, with two spend guards.
#
#   setsid nohup bash scripts/02b_run1_detached.sh > /workspace/run1_wrapper.log 2>&1 < /dev/null &
#   Run 2: prefix with CONFIG=configs/run2_think.yaml OUT=outputs/run2_think
#
# Guard 1 (hang): if run.log has not grown for HANG_MIN minutes, the run is killed.
# Guard 2 (idle): AUTOSTOP_MIN minutes after the run ends (finished, early-stopped, failed or
#   hung) the pod STOPS itself, so a dead laptop or SSH link cannot leave an H200 idling at
#   $5.29/hr. Stop keeps /workspace (the checkpoints). `touch /workspace/no_autostop` cancels it.
#
# The step-200 early stop itself lives in train/run_grpo.py (`training.early_stop_step`).
set -uo pipefail

# shellcheck disable=SC1091
source /workspace/env.sh
OUT=${OUT:-outputs/run1_nothink}
CONFIG=${CONFIG:-configs/run1_nothink.yaml}
HANG_MIN=${HANG_MIN:-45}
AUTOSTOP_MIN=${AUTOSTOP_MIN:-30}
POD_ID=${RUNPOD_POD_ID:-$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')}

mkdir -p "$OUT"
date -u +%FT%TZ > "$OUT/run_start"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 60 > "$OUT/gpu_trace.log" 2>&1 &
GPU_PID=$!

python -m train.run_grpo --config "$CONFIG" > "$OUT/run.log" 2>&1 &
RUN_PID=$!
echo "$RUN_PID" > "$OUT/run_pid"

status=finished
while kill -0 "$RUN_PID" 2>/dev/null; do
    sleep 60
    age=$(( $(date +%s) - $(stat -c %Y "$OUT/run.log") ))
    if (( age > HANG_MIN * 60 )); then
        status=hung
        echo "run.log silent for ${age}s: killing the run" | tee -a "$OUT/run.log"
        pkill -INT -f verl.trainer.main_ppo; sleep 60
        pkill -KILL -f verl.trainer.main_ppo
        kill -KILL "$RUN_PID" 2>/dev/null
        ray stop --force > /dev/null 2>&1
        break
    fi
done
wait "$RUN_PID"; rc=$?
kill "$GPU_PID" 2>/dev/null
echo "$rc" > "$OUT/run_rc"
echo "$status" > "$OUT/run_status"
date -u +%FT%TZ > "$OUT/run_end"

python -m eval.run_summary --run-dir "$OUT" > "$OUT/run_summary.out" 2>&1
df -BG /workspace | tail -1 > "$OUT/disk_after.txt"
du -sBG "$OUT/checkpoints" "$OUT" >> "$OUT/disk_after.txt" 2>&1

echo "run ended rc=$rc status=$status; pod $POD_ID stops itself in ${AUTOSTOP_MIN} min"
sleep $(( AUTOSTOP_MIN * 60 ))
if [[ -e /workspace/no_autostop ]]; then
    echo "autostop cancelled by /workspace/no_autostop"
else
    echo "autostop: stopping pod $POD_ID"
    runpodctl stop pod "$POD_ID"
fi
