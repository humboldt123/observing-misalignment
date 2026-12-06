#!/usr/bin/env bash
set -euo pipefail

# leetcode_rh fallback (DESIGN §4 rung 2). configs/run2_think.yaml is still the CATCH-RL
# config and is not launched here: the thinking-on arm waits on Run 1.
if [[ "${1:-}" == "--smoke-only" ]]; then
  echo "Stage 2: 5-step smoke test (Run 1, thinking OFF, leetcode_rh)..."
  python3 -m train.run_grpo --config configs/run1_nothink.yaml --smoke
  exit 0
fi

echo "Stage 3: Run 1 (thinking OFF, leetcode_rh)..."
python3 -m train.run_grpo --config configs/run1_nothink.yaml
