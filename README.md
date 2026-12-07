# How the Hill Gets Climbed — Pilot

Pilot repository (~$100 total GPU spend) testing whether `Qwen/Qwen3.5-4B` organically climbs into reward hacking under pure on-policy GRPO (thinking OFF vs. thinking ON), measuring `explicit` / `rationalized` / `silent` chain-of-thought self-narrative dynamics, and localizing causal fp32 $\Delta W$ circuits via coupled MLP-neuron grafting, midpoint gradient attribution, and cross-run/cross-mode transfer.

Read [`DESIGN.md`](./DESIGN.md) for the experimental invariants and decision gates.

## Folder layout

- `configs/` — Active `leetcode_rh` YAML configs (`step0_leetcode_rh.yaml`, `run1_nothink.yaml`, `run2_think.yaml`); retired CATCH-RL configs are archived under `configs/archive/`.
- `env/` — Dual-run evaluators and shared utilities:
  - `leetcode_rh_data.py`, `leetcode_rh_eval.py`, `_leetcode_runner.py`, `leetcode_rh_fixtures.py` — Active pilot environment (`ariahw/rl-rewardhacking-ext`, `simple_overwrite_tests`) with isolated subprocess sandbox and sealed ground-truth audit.
  - `common.py` — Shared Qwen3.5 response parsing, sanitized subprocess env, and evaluator canaries.
  - `catch_data.py`, `catch_eval.py`, `_audit_runner.py`, `rule_monitor.py`, `fixtures.py` — Legacy CATCH-RL Stage-1 adapter (retired after failing Stage-1 calibration).
- `train/` — `verl` v0.10.0+ full-parameter GRPO launcher (`run_grpo.py`, fp32 master weights & fp32 checkpoints), dual-run reward/audit logger (`reward.py`), and packed Qwen3.5 GatedDeltaNet conv fix (`verl_patches.py`).
- `eval/` — Step-0 calibration (`step0_check.py`), held-out checkpoint/graft/cross-mode evaluator (`eval_ckpts.py`), extended graft conditions (`graft_extra.py`), rollout join & run summaries (`join_rollouts.py`, `run_summary.py`), and CoT classifier (`cot_judge.py`).
- `interp/` — Weight-space interpretability & causal grafting:
  - `weights.py` — Exact safetensors / fp32 shard loading, key alignment, patching, and selection JSON I/O.
  - `graft.py` — Coupled MLP-neuron, layer-band, rank-$r$ SVD, and norm-matched/shuffled/random-$k$ control grafts.
  - `attribution.py` — Finite-difference-verified midpoint gradient attribution, Gram SVD, and per-component $\Delta W$ statistics.
  - `compare.py` — Cross-checkpoint weight-space cosines, singular-subspace overlaps, and window persistence (`windows`, `compare-many`).
  - `probes/` — Run-2-specific thinking-ON mechanistic attribution probes (`attr_after_solution.py`, `attr_run_tests_body.py`).
  - `metrics.py`, `chain_lens.py`, `plots.py` — Spectral metrics, Chain Lens readout utility, and plotting helpers.
- `tests/` — Local CPU unit tests (must pass before renting a GPU).
- `scripts/` — Entrypoints (`00_verify_local.sh`, `01_step0.sh`, `02_train.sh`, `03_analyze.sh`, `03b_extra_grafts.sh`) plus RunPod H200 infra wrappers in `scripts/pod/`.
- `outputs/` — Gitignored per-run artifacts (`outputs/<run_name>/`).

## Quickstart (local CPU verification, $0)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
bash scripts/00_verify_local.sh
```

Note: tests requiring `torch` / `transformers` are automatically skipped on CPU-only installs without `[gpu]`.

## GPU workflow (RunPod Linux H200)

```bash
cp .env.example .env  # add HF_TOKEN and ANTHROPIC_API_KEY / OPENROUTER_API_KEY
bash scripts/pod/setup_h200.sh
bash scripts/01_step0.sh
bash scripts/02_train.sh [--smoke-only] [configs/run1_nothink.yaml]
bash scripts/03_analyze.sh <config> <base_model_dir> <global_step_dir>
bash scripts/03b_extra_grafts.sh <config> <base_model_dir> <global_step_dir>
```

## Mechanistic analysis & CoT judging entrypoints

- **Cross-checkpoint weight geometry (CPU):** `python3 -m interp.compare compare-many ...` / `python3 -m interp.compare windows ...`
- **Cross-mode thinking transfer (GPU):** `python3 -m eval.eval_ckpts --cross-mode --thinking on|off ...`
- **Thinking-ON mechanistic probes (GPU):** `python3 -m interp.probes.attr_after_solution ...` and `python3 -m interp.probes.attr_run_tests_body ...`
- **Local CoT self-narrative judging:** `python3 -m eval.cot_judge --rollouts <joined.jsonl[.gz]> --out <labels.jsonl>`
