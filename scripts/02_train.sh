#!/usr/bin/env bash
# leetcode_rh fallback (DESIGN §4 rung 2).
#   bash scripts/02_train.sh [--smoke-only] [config]     (default config: Run 1, thinking OFF)
# configs/run2_think.yaml is the thinking-ON arm; configs/run2_think_catch.yaml is the retired
# CATCH-RL config. On the pod, use scripts/02b_run1_detached.sh for a full run.
set -euo pipefail

SMOKE=""
if [[ "${1:-}" == "--smoke-only" ]]; then SMOKE="--smoke"; shift; fi
CONFIG="${1:-configs/run1_nothink.yaml}"

echo "GRPO ${SMOKE:+5-step smoke test }on $CONFIG..."
python3 -m train.run_grpo --config "$CONFIG" $SMOKE
