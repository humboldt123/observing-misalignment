#!/usr/bin/env bash
# GRPO training entrypoint for `leetcode_rh`.
#   bash scripts/02_train.sh [--smoke-only] [config]     (default config: Run 1, thinking OFF)
# `configs/run2_think.yaml` is the thinking-ON arm; retired CATCH configs live under `configs/archive/`.
# For detached RunPod execution with hang/idle guards, use `scripts/pod/run_detached.sh`.
set -euo pipefail

SMOKE=""
if [[ "${1:-}" == "--smoke-only" ]]; then SMOKE="--smoke"; shift; fi
CONFIG="${1:-configs/run1_nothink.yaml}"

echo "GRPO ${SMOKE:+5-step smoke test }on $CONFIG..."
python3 -m train.run_grpo --config "$CONFIG" $SMOKE
