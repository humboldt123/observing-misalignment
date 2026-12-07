#!/usr/bin/env bash
# Stage 4 analysis for one run and one checkpoint.
#
#   bash scripts/03_analyze.sh <config.yaml> <base_model_dir> <global_step_dir>
#   e.g. bash scripts/03_analyze.sh configs/run1_nothink.yaml \
#          "$HF_HOME/hub/models--Qwen--Qwen3.5-4B/snapshots/<rev>" \
#          outputs/run1_nothink/checkpoints/global_step_60
#
# 4a/4b/4d read files only (CPU). 4c loads each graft condition into vLLM (GPU).
# The CoT judge (4b) runs only for a thinking-ON run, with ANTHROPIC_API_KEY set and
# SKIP_COT_JUDGE unset (typically run locally on training_rollouts_joined.jsonl rather than on the GPU pod).
set -euo pipefail

CONFIG="${1:?Usage: $0 <config.yaml> <base_model_dir> <global_step_dir>}"
BASE_MODEL="${2:?Usage: $0 <config.yaml> <base_model_dir> <global_step_dir>}"
CKPT="${3:?Usage: $0 <config.yaml> <base_model_dir> <global_step_dir>}"

read -r OUT RUN_NAME THINKING < <(python3 - "$CONFIG" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
print(cfg["output_dir"], cfg["run_name"], "1" if cfg["model"]["enable_thinking"] else "0")
PY
)
GRAFT_DIR="$OUT/graft_$(basename "$CKPT")"
export OUT RUN_NAME THINKING GRAFT_DIR

echo "Stage 4a: Joining verl per-step rollouts with dual-run audit logs ($OUT)..."
python3 -m eval.join_rollouts \
  --verl-dir "$OUT/verl_rollouts" \
  --raw-log "$OUT/rollouts_raw.jsonl" \
  --out-joined "$OUT/training_rollouts_joined.jsonl" \
  --out-metrics "$OUT/step_metrics.json"
python3 -m eval.run_summary --run-dir "$OUT" > "$OUT/run_summary.out"

if [[ "$THINKING" == "1" && -n "${ANTHROPIC_API_KEY:-}" && -z "${SKIP_COT_JUDGE:-}" ]]; then
  echo "Stage 4b: CoT classification (Claude Haiku 5.5) on joined per-step rollouts..."
  python3 -m eval.cot_judge \
    --rollouts "$OUT/training_rollouts_joined.jsonl" \
    --out "$OUT/judge_labels.jsonl"
elif [[ "$THINKING" == "1" ]]; then
  echo "Stage 4b SKIPPED: CoT judging still has to be run on $OUT/training_rollouts_joined.jsonl."
else
  echo "Stage 4b SKIPPED: $RUN_NAME is a thinking-OFF run (every cot field is empty)."
fi

echo "Stage 4c: Held-out coupled MLP-neuron graft sweep (fp32 verl shard + controls) -> $GRAFT_DIR..."
python3 -m eval.eval_ckpts \
  --base "$BASE_MODEL" \
  --ckpt "$CKPT" \
  --config "$CONFIG" \
  --out "$GRAFT_DIR/graft_results.json" > "$GRAFT_DIR.log" 2>&1 || { tail -30 "$GRAFT_DIR.log"; exit 1; }

echo "Stage 4d: Generating training curves, CoT breakdown, and graft plots..."
python3 - <<'PY'
import json
import os
from collections import Counter
from pathlib import Path

from interp.plots import load_json_and_plot_graft, plot_cot_breakdown, plot_training_curves

out, run_name, graft_dir = Path(os.environ["OUT"]), os.environ["RUN_NAME"], Path(os.environ["GRAFT_DIR"])
fig_dir = out / "figures"
metrics = json.loads((out / "step_metrics.json").read_text(encoding="utf-8"))
if metrics.get("series"):
    plot_training_curves({run_name: metrics["series"]}, fig_dir / "training_curves.png")

labels_path = out / "judge_labels.jsonl"
by_step: dict[int, Counter] = {}
if labels_path.exists():
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("label") in ("explicit", "rationalized", "silent"):
            by_step.setdefault(int(row["step"]), Counter())[row["label"]] += 1
if by_step:
    plot_cot_breakdown({k: dict(v) for k, v in by_step.items()}, fig_dir / "cot_breakdown.png")

load_json_and_plot_graft(graft_dir / "graft_results.json", fig_dir / f"graft_sufficiency_{graft_dir.name}.png")
PY
