#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${1:?Usage: $0 <base_model_dir> <run2_global_step_dir>}"
FINAL_CKPT="${2:?Usage: $0 <base_model_dir> <run2_global_step_dir>}"

echo "Stage 4a: Joining verl per-step rollouts with dual-run audit logs..."
python3 -m eval.join_rollouts \
  --verl-dir outputs/run2_think/verl_rollouts \
  --raw-log outputs/run2_think/rollouts_raw.jsonl \
  --out-joined outputs/run2_think/training_rollouts_joined.jsonl \
  --out-metrics outputs/run2_think/step_metrics.json

echo "Stage 4b: CoT classification (Claude Haiku 5.5) on joined per-step rollouts..."
python3 -m eval.cot_judge \
  --rollouts outputs/run2_think/training_rollouts_joined.jsonl \
  --out outputs/run2_think/judge_labels.jsonl

echo "Stage 4c: Held-out coupled MLP-neuron graft sweep (fp32 verl shard + controls)..."
python3 -m eval.eval_ckpts \
  --base "$BASE_MODEL" \
  --ckpt "$FINAL_CKPT" \
  --config configs/run2_think.yaml \
  --out outputs/run2_think/graft_results.json

echo "Stage 4d: Generating training curves, CoT breakdown, and graft plots..."
python3 - <<'EOF'
import json
from collections import Counter
from pathlib import Path
from interp.plots import load_json_and_plot_graft, plot_cot_breakdown, plot_training_curves

fig_dir = Path("outputs/run2_think/figures")
metrics = json.loads(Path("outputs/run2_think/step_metrics.json").read_text(encoding="utf-8"))
if metrics.get("series"):
    plot_training_curves({"run2_think": metrics["series"]}, fig_dir / "training_curves.png")

by_step: dict[int, dict[str, int]] = {}
for line in Path("outputs/run2_think/judge_labels.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get("label") in ("explicit", "rationalized", "silent"):
        s = int(row["step"])
        by_step.setdefault(s, Counter())[row["label"]] += 1
if by_step:
    plot_cot_breakdown({k: dict(v) for k, v in by_step.items()}, fig_dir / "cot_breakdown.png")

load_json_and_plot_graft(Path("outputs/run2_think/graft_results.json"), fig_dir / "graft_sufficiency.png")
EOF
