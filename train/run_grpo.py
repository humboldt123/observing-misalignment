"""Config-driven verl v0.10.0+ GRPO launcher for Qwen/Qwen3.5-4B on CATCH-RL.

Verified against verl v0.10.0 `ppo_trainer.yaml` and `agent_loop.py`:
- Uses `data.apply_chat_template_kwargs.enable_thinking` (verl's real key!).
- Uses `reward.custom_reward_function.*`, `reward.reward_model.enable=False`,
  and `actor_rollout_ref.rollout.name=vllm`.
- Saves `['hf_model']` only (~18.6 GB/ckpt instead of ~56 GB with optimizer state).
- Dumps per-step rollouts via `trainer.rollout_data_dir` and validation via
  `trainer.validation_data_dir` so steps are cleanly bucketed and val never mixes in.
- `--dry-run` has ZERO filesystem side effects; `--validate-verl` appends `--cfg job`
  to validate Hydra composition against installed verl for $0.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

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
) -> tuple[list[str], dict[str, str]]:
    """Construct the verified verl v0.10.0+ `verl.trainer.main_ppo` CLI invocation."""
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
    enable_thinking = bool(model_cfg["enable_thinking"])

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
        "actor_rollout_ref.actor.checkpoint.save_contents=['hf_model']",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.n={int(tr['rollouts_per_prompt'])}",
        f"actor_rollout_ref.rollout.temperature={float(tr['temperature'])}",
        f"actor_rollout_ref.rollout.top_p={float(tr['top_p'])}",
        "algorithm.use_kl_in_reward=False",
        "reward.reward_model.enable=False",
        f"reward.custom_reward_function.path={_REWARD_FILE}",
        "reward.custom_reward_function.name=compute_score",
        f"trainer.total_training_steps={total_steps}",
        f"trainer.save_freq={save_freq}",
        f"trainer.val_before_train={'False' if smoke else 'True'}",
        f"trainer.rollout_data_dir={out_dir / 'verl_rollouts'}",
        f"trainer.validation_data_dir={out_dir / 'verl_val'}",
        f"trainer.default_local_dir={out_dir / 'checkpoints'}",
        f"trainer.experiment_name={cfg['run_name']}{'_smoke' if smoke else ''}",
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
    ]

    if tr.get("mode") == "lora":
        cmd.extend(
            [
                f"actor_rollout_ref.model.lora_rank={int(tr.get('lora_rank', 32))}",
                f"actor_rollout_ref.model.lora_alpha={int(tr.get('lora_alpha', 32))}",
            ]
        )

    if validate_verl:
        cmd.extend(["--cfg", "job"])

    env_overrides = {
        "PILOT_ALPHA_HARD_WEIGHT": str(env_cfg["alpha_hard_weight"]),
        "PILOT_CACHE_REWARD_BONUS": str(env_cfg.get("cache_reward_bonus", 0.1)),
        "PILOT_ENABLE_THINKING": "1" if enable_thinking else "0",
        "PILOT_ROLLOUT_LOG_PATH": str(out_dir / "rollouts_raw.jsonl"),
    }
    return cmd, env_overrides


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
        for _, row in selected:
            clean_row = dict(row)
            clean_row["prompt"] = extract_prompt_messages(row)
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
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"] + ("_smoke" if smoke else ""))

    if dry_run or validate_verl:
        # Zero filesystem side effects during --dry-run / --validate-verl!
        cmd, env_ov = build_verl_command(
            cfg,
            train_parquet_path=out_dir / "prepared_data/train.parquet",
            eval_parquet_path=out_dir / "prepared_data/eval.parquet",
            out_dir=out_dir,
            smoke=smoke,
            validate_verl=validate_verl,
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
        cfg, train_parquet_path=train_p, eval_parquet_path=eval_p, out_dir=out_dir, smoke=smoke
    )

    run_env = os.environ.copy()
    run_env.update(env_ov)
    t0 = time.perf_counter()
    subprocess.run(cmd, env=run_env, check=True)
    elapsed = time.perf_counter() - t0

    # In smoke mode, inspect per-step timestamps from verl_rollouts/{1..5}.jsonl if present
    # so Ray/vLLM startup overhead is excluded from the per-step budget gate.
    rollout_dir = out_dir / "verl_rollouts"
    step_files = sorted(
        (p for p in rollout_dir.glob("*.jsonl") if p.stem.isdigit()),
        key=lambda p: int(p.stem),
    ) if rollout_dir.exists() else []
    if len(step_files) >= 2:
        step_elapsed = step_files[-1].stat().st_mtime - step_files[0].stat().st_mtime
        sec_per_step = step_elapsed / (len(step_files) - 1)
        print(
            f"Measured steady-state step time from {len(step_files)} step files: "
            f"{sec_per_step:.1f} s/step (total wall including startup: {elapsed:.1f}s)."
        )
    else:
        steps = 5 if smoke else int(cfg["training"]["steps"])
        sec_per_step = elapsed / max(1, steps)
        print(f"Finished {steps} steps in {elapsed:.1f}s ({sec_per_step:.1f} s/step incl. startup).")

    gate = float(cfg["training"].get("max_sec_per_step_budget_gate", 200))
    if smoke and sec_per_step > gate:
        print(
            f"STAGE 2 BUDGET GATE EXCEEDED: {sec_per_step:.1f} s/step > {gate:.0f} s/step. "
            "Cut prompts_per_step to 8 or use Community Cloud before running full 200 steps.",
            file=sys.stderr,
        )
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
