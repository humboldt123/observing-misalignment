#!/usr/bin/env bash
# Five more graft conditions on a checkpoint that scripts/03_analyze.sh has already swept:
# complement of the MLP graft, attribution-ranked top 5%, rank-8 SVD, layers 16-31, random half.
# Appends to the same graft_results.json and redraws the graft figure.
#
#   bash scripts/03b_extra_grafts.sh <config.yaml> <base_model_dir> <global_step_dir>
#   e.g. bash scripts/03b_extra_grafts.sh configs/run1_nothink.yaml \
#          "$HF_HOME/hub/models--Qwen--Qwen3.5-4B/snapshots/<rev>" \
#          outputs/run1_nothink/checkpoints/global_step_60
#
# Resumable: finished conditions and the GPU prep (extra_prep.pt) are not redone. To redo the
# attribution, delete extra_prep.pt and delta_w_extra_stats.json in the graft directory.
set -euo pipefail

CONFIG="${1:?Usage: $0 <config.yaml> <base_model_dir> <global_step_dir>}"
BASE_MODEL="${2:?Usage: $0 <config.yaml> <base_model_dir> <global_step_dir>}"
CKPT="${3:?Usage: $0 <config.yaml> <base_model_dir> <global_step_dir>}"

OUT=$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["output_dir"])' "$CONFIG")
GRAFT_DIR="$OUT/graft_$(basename "$CKPT")"
export OUT GRAFT_DIR

echo "Extra graft conditions -> $GRAFT_DIR/graft_results.json (log: $GRAFT_DIR.extra.log)"
python3 -m eval.graft_extra \
  --base "$BASE_MODEL" \
  --ckpt "$CKPT" \
  --config "$CONFIG" \
  --out "$GRAFT_DIR/graft_results.json" > "$GRAFT_DIR.extra.log" 2>&1 || { tail -40 "$GRAFT_DIR.extra.log"; exit 1; }
tail -25 "$GRAFT_DIR.extra.log"

python3 - <<'PY'
import os
from pathlib import Path

from interp.plots import load_json_and_plot_graft

out, graft_dir = Path(os.environ["OUT"]), Path(os.environ["GRAFT_DIR"])
load_json_and_plot_graft(graft_dir / "graft_results.json", out / "figures" / f"graft_sufficiency_{graft_dir.name}.png")
PY
