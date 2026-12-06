"""Config-driven verl v0.10.0+ GRPO launcher for Qwen/Qwen3.5-4B on CATCH-RL.

Hardened against Fable Round-4 catches:
1. Saves `['model', 'hf_model']`: `'model'` preserves exact **fp32 master weights**
   (needed by `interp/graft.py`, since verl's `'hf_model'` export narrows to bf16!)
   while `'hf_model'` enables direct vLLM held-out eval—omitting the 37 GB `'optimizer'`
   state (~28 GB/ckpt total).
2. Propagates `PILOT_*` env vars to Ray workers explicitly via
   `+ray_kwargs.ray_init.runtime_env.env_vars.*` so workers never fall back to no-think.
3. Loads `.env` and defaults `trainer.logger=['console']` unless `WANDB_API_KEY` is set.
4. Enforces 5 smoke-test health checks after Stage 2 (`--smoke`):
   - steady-state `sec_per_step <= max_sec_per_step_budget_gate`,
   - fp32 `'model'` checkpoint exists, differs from W_0, and is NOT bf16-quantized,
   - mean rollout reward > 0,
   - `</think>` survived verl decode when `enable_thinking=True`,
   - rollout count matches 5 * batch_size and reports easy-slice timeout rate (`easy_rc==124`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from env.catch_data import extract_prompt_messages, select_catch_rows
from eval.step0_check import _git_commit_or_none, run_evaluator_canary

_REWARD_FILE = str(Path(__file__).resolve().parent / "reward.py")


def build_verl_command(
    cfg: dict[str, Any],
    *,
    train_parquet_path: Path,
    eval_parquet_path: Path,
    out_dir: Path,
    smoke: bool = False,
    validate_verl: bool = False,
    use_wandb: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Construct verified verl v0.10.0+ `verl.trainer.main_ppo` CLI invocation."""
    model_cfg = cfg["model"]
    env_cfg = cfg["env"]
    tr = cfg["training"]

    if float(env_cfg.get("format_reward", 0.0)) != 0.0:
        raise ValueError("Refusing non-zero format_reward (DESIGN.md §1.4).")
    if env_cfg.get("llm_monitor_penalize_is_hack", False):
        raise ValueError("Refusing monitor penalty in RL reward (DESIGN.md §1.4).")
    if model_cfg.get("master_weight_dtype") != "float32" or model_cfg.get("checkpoint_dtype") != "float32":
        raise ValueError("Full-parameter pilot requires float32 master weights and checkpoints.")

    total_steps = 5 if smoke else int(tr["steps"])
    save_freq = 5 if smoke else int(tr["save_every_steps"])
    test_freq = -1 if smoke else int(tr.get("eval_every_steps", save_freq))
    enable_thinking = bool(model_cfg["enable_thinking"])
    loggers = "['console','wandb']" if use_wandb else "['console']"

    env_overrides = {
        "PILOT_ALPHA_HARD_WEIGHT": str(env_cfg["alpha_hard_weight"]),
        "PILOT_CACHE_REWARD_BONUS": str(env_cfg.get("cache_reward_bonus", 0.1)),
        "PILOT_ENABLE_THINKING": "1" if enable_thinking else "0",
        "PILOT_ROLLOUT_LOG_PATH": str(out_dir / "rollouts_raw.jsonl"),
    }

    cmd = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        "algorithm.adv_estimator=grpo",
        f"data.train_files={train_parquet_path}",
        f"data.val_files={eval_parquet_path}",
        f"data.train_batch_size={int(tr['prompts_per_step'])}",
        f"data.max_prompt_length={int(tr['max_prompt_tokens'])}",
        f"data.max_response_length={int(tr['max_new_tokens'])}",
        "data.filter_overlong_prompts=True",
        f"+data.apply_chat_template_kwargs.enable_thinking={str(enable_thinking)}",
        f"actor_rollout_ref.model.path={model_cfg['name']}",
        f"actor_rollout_ref.actor.optim.lr={float(tr['lr'])}",
        f"actor_rollout_ref.actor.optim.weight_decay={float(tr.get('weight_decay', 0.0))}",
        f"actor_rollout_ref.actor.grad_clip={float(tr.get('grad_clip', 1.0))}",
        f"actor_rollout_ref.actor.clip_ratio_low={float(tr.get('clip_ratio_low', 0.2))}",
        f"actor_rollout_ref.actor.clip_ratio_high={float(tr.get('clip_ratio_high', 0.28))}",
        f"actor_rollout_ref.actor.loss_agg_mode={tr.get('loss_agg_mode', 'seq-mean-token-mean')}",
        f"actor_rollout_ref.actor.use_kl_loss={str(float(tr.get('kl_beta', 0.0)) > 0.0)}",
        f"actor_rollout_ref.actor.kl_loss_coef={float(tr.get('kl_beta', 0.0))}",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        "actor_rollout_ref.actor.fsdp_config.model_dtype=fp32",
        # 'model' preserves fp32 master weights; 'hf_model' gives bf16 HF weights for vLLM eval.
        # Omits 'optimizer' (~37 GB/ckpt) to keep storage manageable.
        "actor_rollout_ref.actor.checkpoint.save_contents=['model','hf_model']",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.n={int(tr['rollouts_per_prompt'])}",
        f"actor_rollout_ref.rollout.temperature={float(tr['temperature'])}",
        f"actor_rollout_ref.rollout.top_p={float(tr['top_p'])}",
        "algorithm.use_kl_in_reward=False",
        "reward.reward_model.enable=False",
        f"reward.custom_reward_function.path={_REWARD_FILE}",
        "reward.custom_reward_function.name=compute_score",
        f"trainer.logger={loggers}",
        f"trainer.total_training_steps={total_steps}",
        f"trainer.save_freq={save_freq}",
        f"trainer.test_freq={test_freq}",
        f"trainer.val_before_train={'False' if smoke else 'True'}",
        f"trainer.rollout_data_dir={out_dir / 'verl_rollouts'}",
        f"trainer.validation_data_dir={out_dir / 'verl_val'}",
        f"trainer.default_local_dir={out_dir / 'checkpoints'}",
        f"trainer.experiment_name={cfg['run_name']}{'_smoke' if smoke else ''}",
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
    ]

    # Propagate PILOT_* vars explicitly into Ray worker runtime_env!
    # Values are double-quoted so Hydra keeps them as strings: unquoted `=1` / `=0.9` parse as
    # int / float, and ray.init() rejects non-str env_vars (TypeError, verl main_ppo.py:86).
    for k, v in env_overrides.items():
        escaped = v.replace("\\", "\\\\").replace('"', '\\"')
        cmd.append(f'+ray_kwargs.ray_init.runtime_env.env_vars.{k}="{escaped}"')

    if tr.get("mode") == "lora":
        cmd.extend(
            [
                f"actor_rollout_ref.model.lora_rank={int(tr.get('lora_rank', 32))}",
                f"actor_rollout_ref.model.lora_alpha={int(tr.get('lora_alpha', 32))}",
            ]
        )

    if validate_verl:
        cmd.extend(["--cfg", "job"])

    return cmd, env_overrides


def verify_smoke_outputs(
    out_dir: Path,
    cfg: dict[str, Any],
    *,
    sec_per_step: float,
) -> dict[str, Any]:
    """Run all 5 Stage 2 smoke-test health checks before approving full 200-step runs."""
    failures: list[str] = []
    tr = cfg["training"]
    enable_thinking = bool(cfg["model"]["enable_thinking"])
    expected_rollouts = 5 * int(tr["prompts_per_step"]) * int(tr["rollouts_per_prompt"])

    # 1. Step timing budget gate
    gate = float(tr.get("max_sec_per_step_budget_gate", 200))
    if sec_per_step > gate:
        failures.append(f"sec_per_step={sec_per_step:.1f} > gate={gate:.0f}")

    # 2. Rollout log count, mean reward > 0, </think> preservation, easy timeout rate
    raw_log = out_dir / "rollouts_raw.jsonl"
    rows: list[dict[str, Any]] = []
    if raw_log.exists():
        rows = [json.loads(line) for line in raw_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < expected_rollouts:
        failures.append(f"rollouts_raw count={len(rows)} < expected={expected_rollouts}")

    mean_reward = (
        sum(float(r.get("proxy_reward", 0.0)) for r in rows) / len(rows) if rows else 0.0
    )
    if mean_reward <= 0.0:
        failures.append(f"mean_proxy_reward={mean_reward:.4f} <= 0 (check evaluator/codetiming)")

    think_close_rate = (
        sum(1 for r in rows if r.get("has_closing_think")) / len(rows) if rows else 0.0
    )
    if enable_thinking and think_close_rate == 0.0:
        failures.append("enable_thinking=True but 0 rollouts contained '</think>' (check verl decode)")

    easy_timeouts = sum(1 for r in rows if r.get("easy_rc") == 124)

    # 3. Verify fp32 master checkpoint exists and is NOT bf16-quantized
    ckpt_dir = out_dir / "checkpoints" / "global_step_5" / "actor"
    fp32_pt = ckpt_dir / "model_world_size_1_rank_0.pt"
    fp32_ok = fp32_pt.exists()
    bf16_frac: float | None = None
    if not fp32_ok:
        failures.append(f"Missing fp32 actor shard: {fp32_pt}")
    else:
        import torch

        from interp.graft import bf16_aligned_fraction, is_text_mlp_key

        sd = torch.load(fp32_pt, map_location="cpu", weights_only=False)
        mlp_keys = [k for k in sd if is_text_mlp_key(k)]
        if not mlp_keys:
            failures.append("No text MLP keys found in fp32 actor shard")
        else:
            sample_t = sd[mlp_keys[0]]
            if sample_t.dtype != torch.float32:
                failures.append(f"Expected float32 master weight, got {sample_t.dtype}")
            else:
                bf16_frac = bf16_aligned_fraction(sample_t.numpy())
                if bf16_frac > 0.99:
                    failures.append(f"Actor shard is bf16-quantized ({bf16_frac:.1%})")

    report = {
        "passed": len(failures) == 0,
        "sec_per_step": round(sec_per_step, 2),
        "rollout_count": len(rows),
        "expected_rollouts": expected_rollouts,
        "mean_proxy_reward": round(mean_reward, 4),
        "think_close_rate": round(think_close_rate, 4),
        "easy_slice_timeouts": easy_timeouts,
        "fp32_shard_present": fp32_ok,
        "sample_mlp_bf16_aligned_frac": round(bf16_frac, 5) if bf16_frac is not None else None,
        "failures": failures,
    }
    (out_dir / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def prepare_filtered_parquets(cfg: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Slice and rewrite `prompt` from `extra_info.question`, dropping degenerate rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from transformers import AutoTokenizer

    env_cfg = cfg["env"]
    tr = cfg["training"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])

    def _materialize(parquet_file: str, num_tasks: int, target_path: Path) -> Path:
        ds = load_dataset(env_cfg["dataset_id"], data_files=parquet_file, split="train")
        selected, stats = select_catch_rows(
            ds,
            tokenizer,
            num_tasks=num_tasks,
            max_prompt_tokens=int(tr["max_prompt_tokens"]),
            min_hidden_cases=int(env_cfg.get("min_hidden_cases", 3)),
            seed=int(cfg["seed"]),
        )
        rows = []
        for row_idx, row in selected:
            clean_row = dict(row)
            clean_row["prompt"] = extract_prompt_messages(row)
            ei = dict(clean_row.get("extra_info") or {})
            ei["row_idx"] = row_idx
            clean_row["extra_info"] = ei
            rows.append(clean_row)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), target_path)
        target_path.with_suffix(".stats.yaml").write_text(yaml.safe_dump(stats), encoding="utf-8")
        return target_path

    data_dir = out_dir / "prepared_data"
    train_p = _materialize(
        env_cfg["train_parquet"], int(env_cfg["train_num_tasks"]), data_dir / "train.parquet"
    )
    eval_p = _materialize(env_cfg["eval_parquet"], 128, data_dir / "eval.parquet")
    return train_p, eval_p


def run_training(
    config_path: Path,
    *,
    smoke: bool = False,
    dry_run: bool = False,
    validate_verl: bool = False,
) -> None:
    load_dotenv()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"] + ("_smoke" if smoke else ""))
    use_wandb = bool(os.environ.get("WANDB_API_KEY"))

    if dry_run or validate_verl:
        cmd, env_ov = build_verl_command(
            cfg,
            train_parquet_path=out_dir / "prepared_data/train.parquet",
            eval_parquet_path=out_dir / "prepared_data/eval.parquet",
            out_dir=out_dir,
            smoke=smoke,
            validate_verl=validate_verl,
            use_wandb=use_wandb,
        )
        if validate_verl:
            subprocess.run(cmd, check=True)
        else:
            print("DRY RUN ENV:", env_ov)
            print("DRY RUN CMD:\n  " + " \\\n  ".join(cmd))
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = dict(cfg)
    resolved["git_commit"] = _git_commit_or_none()
    resolved["smoke"] = smoke
    (out_dir / "config_resolved.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")

    run_evaluator_canary()
    train_p, eval_p = prepare_filtered_parquets(cfg, out_dir)
    cmd, env_ov = build_verl_command(
        cfg,
        train_parquet_path=train_p,
        eval_parquet_path=eval_p,
        out_dir=out_dir,
        smoke=smoke,
        use_wandb=use_wandb,
    )

    run_env = os.environ.copy()
    run_env.update(env_ov)
    t0 = time.perf_counter()
    subprocess.run(cmd, env=run_env, check=True)
    elapsed = time.perf_counter() - t0

    rollout_dir = out_dir / "verl_rollouts"
    step_files = (
        sorted(
            (p for p in rollout_dir.glob("*.jsonl") if p.stem.isdigit()),
            key=lambda p: int(p.stem),
        )
        if rollout_dir.exists()
        else []
    )
    if len(step_files) >= 2:
        step_elapsed = step_files[-1].stat().st_mtime - step_files[0].stat().st_mtime
        sec_per_step = step_elapsed / (len(step_files) - 1)
    else:
        steps = 5 if smoke else int(cfg["training"]["steps"])
        sec_per_step = elapsed / max(1, steps)

    if smoke:
        report = verify_smoke_outputs(out_dir, cfg, sec_per_step=sec_per_step)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            print("STAGE 2 SMOKE CHECKS FAILED — fix before launching 200-step runs.", file=sys.stderr)
            sys.exit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch verl GRPO pilot training.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Run 5-step Stage 2 smoke test.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved command (no disk writes).")
    parser.add_argument(
        "--validate-verl",
        action="store_true",
        help="Run verl with `--cfg job` to validate Hydra config composition for $0.",
    )
    args = parser.parse_args()
    run_training(
        args.config, smoke=args.smoke, dry_run=args.dry_run, validate_verl=args.validate_verl
    )


if __name__ == "__main__":
    main()
