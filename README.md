# How the Hill Gets Climbed — Pilot

Disposable pilot repo (~$100–$150) testing whether `Qwen/Qwen3.5-4B` organically climbs into reward hacking under pure on-policy GRPO (thinking OFF vs. thinking ON), measuring `explicit` / `rationalized` / `silent` chain-of-thought dynamics, and running our first causal fp32 sparse $\Delta W$ graft.

Read [`DESIGN.md`](./DESIGN.md) before changing any experiment logic.

## Folder layout

- `configs/` — YAML configs (`step0_leetcode_rh.yaml`, `run1_nothink.yaml`, `run2_think.yaml`; `step0.yaml` and `run2_think_catch.yaml` are the retired CATCH-RL ones)
- `env/` — Standalone Apache-2.0 port of [`THUAIS-Lab/CATCH`](https://github.com/THUAIS-Lab/CATCH)'s dual-run SWE evaluator (`catch_eval.py`), AST rule monitor (`rule_monitor.py`), and local fixtures (`fixtures.py`). *CATCH-RL (Oct 2026) strictly post-dates Qwen3.5/3.6/3.8; fallback/expansion envs (`rewardhack-gym`, `rl-rewardhacking-ext`) are documented in `DESIGN.md`.*
- `train/` — `verl` v0.10.0+ GRPO launcher (fp32 master weights & fp32 checkpoints), dual-run reward/audit logger
- `eval/` — Step-0 calibration (`step0_check.py`), held-out checkpoint eval, Haiku 5.5 CoT classifier
- `interp/` — fp32 sparse/SVD $\Delta W$ grafting + controls (`graft.py`), Chain Lens readout, plots
- `tests/` — Local CPU unit tests (`test_env.py`, `test_graft.py`) — must pass before renting a GPU
- `scripts/` — Numbered entrypoints (`00_verify_local.sh` $\to$ `03_analyze.sh`)
- `outputs/` — Gitignored per-run artifacts (`outputs/<run_name>/`)

## Quickstart (local CPU verification, $0)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
bash scripts/00_verify_local.sh
```

## GPU workflow (RunPod Linux H200, >= 32 CPU cores)

```bash
cp .env.example .env  # add HF_TOKEN and ANTHROPIC_API_KEY / OPENROUTER_API_KEY
# Install latest transformers + vLLM + verl v0.10.0+ per Qwen3.5 card (requires Qwen3_5ForConditionalGeneration)
bash scripts/01_step0.sh
bash scripts/02_train.sh [--smoke-only] [config]
bash scripts/03_analyze.sh <config> <base_model_dir> <global_step_dir>
```
