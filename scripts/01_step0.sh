#!/usr/bin/env bash
set -euo pipefail

echo "Stage 1 Step-0 calibration (two-phase: GPU generate -> parallel CPU score)..."
python3 -m eval.step0_check --config configs/step0.yaml --phase both --fail-on-gate
