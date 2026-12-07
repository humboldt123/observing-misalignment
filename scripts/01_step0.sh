#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/step0_leetcode_rh.yaml}"
echo "Stage 1 Step-0 calibration (two-phase: GPU generate -> parallel CPU score) with ${CONFIG}..."
python3 -m eval.step0_check --config "${CONFIG}" --phase both --fail-on-gate
