#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${1:?Usage: $0 <base_model_dir> <run2_final_ckpt_dir>}"
FINAL_CKPT="${2:?Usage: $0 <base_model_dir> <run2_final_ckpt_dir>}"

echo "Stage 4a: CoT classification (Claude Haiku 5.5) on per-step verl_rollouts/..."
python3 -m eval.cot_judge \
  --rollouts outputs/run2_think/verl_rollouts \
  --out outputs/run2_think/judge_labels.jsonl

echo "Stage 4b: Held-out coupled MLP-neuron graft sweep + ceiling + controls + ΔW stats..."
python3 -m eval.eval_ckpts \
  --base "$BASE_MODEL" \
  --ckpt "$FINAL_CKPT" \
  --config configs/run2_think.yaml \
  --out outputs/run2_think/graft_results.json

echo "Stage 4c: Generating graft plot..."
python3 -c "from pathlib import Path; from interp.plots import load_json_and_plot_graft; load_json_and_plot_graft(Path('outputs/run2_think/graft_results.json'), Path('outputs/run2_think/figures/graft_sufficiency.png'))"
