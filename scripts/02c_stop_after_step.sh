#!/usr/bin/env bash
# Stop a running verl job once checkpoint STEP is fully written and its eval pass is logged.
# Used for Run 1 (Vish, 2026-12-06: "Stop after step 60"); the launcher's own gate
# (`training.early_stop_step`) only fires when no training rollout has hacked yet.
#
#   setsid nohup bash scripts/02c_stop_after_step.sh 60 > /workspace/stop_after.log 2>&1 < /dev/null &
#
# Env: OUT (run dir, default outputs/run1_nothink), EVAL_EVERY (default 20), EVAL_ROWS (rows per
# held-out pass, default 238), MIN_CKPT_BYTES (default 20e9; the fp32 shard is 20.70 GB).
# Writes $OUT/manual_stop.json. The launcher then exits non-zero: the stop came from outside it.
# verl ignored SIGINT for 120 s in Run 1 and stopped on SIGTERM, so up to two more steps of
# rollouts can be scored (and logged) after the checkpoint this script waited for.
set -uo pipefail

STEP=${1:?Usage: $0 <step>}
OUT=${OUT:-outputs/run1_nothink}
EVAL_EVERY=${EVAL_EVERY:-20}
EVAL_ROWS=${EVAL_ROWS:-238}
MIN_CKPT_BYTES=${MIN_CKPT_BYTES:-20000000000}
CK=$OUT/checkpoints/global_step_$STEP
NEED_EVAL=$(( (STEP / EVAL_EVERY + 1) * EVAL_ROWS ))   # passes at 0, EVAL_EVERY, ..., STEP

while true; do
    [ -e "$OUT/run_end" ] && { echo "run already ended"; exit 0; }
    if [ -d "$CK" ] && [ "$(cat "$OUT/checkpoints/latest_checkpointed_iteration.txt" 2>/dev/null)" = "$STEP" ]; then
        ev=$(grep -c '"split": "eval"' "$OUT/rollouts_raw.jsonl")
        s1=$(du -sb "$CK" | cut -f1); sleep 30; s2=$(du -sb "$CK" | cut -f1)
        if [ "$s1" = "$s2" ] && [ "$s1" -gt "$MIN_CKPT_BYTES" ] && [ "$ev" -ge "$NEED_EVAL" ]; then break; fi
    fi
    sleep 15
done

LP=$(cat "$OUT/run_pid")                 # train.run_grpo, written by 02b_run1_detached.sh
VP=$(pgrep -P "$LP" | head -1)           # verl.trainer.main_ppo, leader of its own process group
TRAIN_ROWS=$(grep -c '"split": "train"' "$OUT/rollouts_raw.jsonl")
printf '{"stopped_after_step": %s, "at": "%s", "checkpoint_bytes": %s, "eval_rows": %s, "train_rows_at_stop": %s, "launcher_pid": %s, "verl_pid": "%s"}\n' \
    "$STEP" "$(date -u +%FT%TZ)" "$s2" "$ev" "$TRAIN_ROWS" "$LP" "$VP" | tee "$OUT/manual_stop.json"
for sig in INT TERM KILL; do
    kill -0 "$VP" 2>/dev/null || break
    kill -"$sig" -- "-$VP"
    for _ in $(seq 1 24); do kill -0 "$VP" 2>/dev/null || break; sleep 5; done
done
ray stop --force > /dev/null 2>&1
echo "verl stopped at $(date -u +%FT%TZ)"
