#!/usr/bin/env bash
set -euo pipefail

echo "Stage 2: 5-step smoke test (Run 2 thinking ON)..."
python3 -m train.run_grpo --config configs/run2_think.yaml --smoke

echo "Stage 3: Run 1 (thinking OFF, 200 steps)..."
python3 -m train.run_grpo --config configs/run1_nothink.yaml

echo "Stage 3: Run 2 (thinking ON, 200 steps)..."
python3 -m train.run_grpo --config configs/run2_think.yaml
