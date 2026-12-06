#!/usr/bin/env bash
set -euo pipefail

echo "Running Stage 0 local CPU verification suite..."
python3 -m pytest tests/ -v
