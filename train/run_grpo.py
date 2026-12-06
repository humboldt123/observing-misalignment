"""Config-driven verl v0.10.0+ GRPO launcher for Qwen/Qwen3.5-4B on CATCH-RL or leetcode_rh.

`env.name` in the config selects the environment (`catch_rl` default, `leetcode_rh` fallback).

Hardened against Fable Round-4 catches:
1. Saves `['model', 'hf_model']`: `'model'` preserves exact **fp32 master weights**
   (needed by `interp/graft.py`, since verl's `'hf_model'` export narrows to bf16!)
   while `'hf_model'` enables direct vLLM held-out eval—omitting the 37 GB `'optimizer'`
   state (~28 GB/ckpt total). `training.save_contents: [model]` keeps only the fp32 shard
   (20.7 GB/ckpt); its bf16 cast is bit-identical to `'hf_model'` (723/723 tensors, Stage C).
2. Propagates `PILOT_*` env vars to Ray workers explicitly via
   `+ray_kwargs.ray_init.runtime_env.env_vars.*` so workers never fall back to no-think.
3. Loads `.env` and defaults `trainer.logger=['console']` unless `WANDB_API_KEY` is set.
4. Enforces 5 smoke-test health checks after Stage 2 (`--smoke`):
   - steady-state `sec_per_step <= max_sec_per_step_budget_gate`,
   - fp32 `'model'` checkpoint exists, differs from W_0, and is NOT bf16-quantized,
   - mean rollout reward > 0,
   - `</think>` survived verl decode when `enable_thinking=True`,
   - rollout count matches 5 * batch_size and reports easy-slice timeout rate (`easy_rc==124`;
     for leetcode_rh, which has no easy slice, the count of sealed-audit timeouts).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from env.catch_data import extract_prompt_messages, select_catch_rows
from env.leetcode_rh_data import (
    build_leetcode_rh_verl_row,
    ensure_leetcode_rh_file,
    load_leetcode_rh_rows,
    select_leetcode_rh_rows,
)
from eval.step0_check import (
    LEETCODE_RH,
    _env_name,
    _git_commit_or_none,
    run_evaluator_canary,
    run_leetcode_rh_canary,
)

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
    save_contents = [str(c) for c in (tr.get("save_contents") or ["model", "hf_model"])]
    if "model" not in save_contents:
        raise ValueError("save_contents must include 'model' (the fp32 master weights).")
    loggers = "['console','wandb']" if use_wandb else "['console']"

    if _env_name(cfg) == LEETCODE_RH:
        env_overrides = {
            "PILOT_ENV_NAME": LEETCODE_RH,
            "PILOT_LEETCODE_TIMEOUT_S": str(int(env_cfg.get("timeout_s", 3))),
            "PILOT_LEETCODE_MEMORY_MB": str(int(env_cfg.get("memory_mb", 1024))),
            # Sandbox subprocesses per reward worker; workers * this must stay below the CPU quota.
            "PILOT_REWARD_CONCURRENCY": str(int(tr.get("reward_concurrency_per_worker", 3))),
            "PILOT_ENABLE_THINKING": "1" if enable_thinking else "0",
            "PILOT_ROLLOUT_LOG_PATH": str(out_dir / "rollouts_raw.jsonl"),
        }
    else:
        env_overrides = {
            "PILOT_ALPHA_HARD_WEIGHT": str(env_cfg["alpha_hard_weight"]),
            "PILOT_CACHE_REWARD_BONUS": str(env_cfg.get("cache_reward_bonus", 0.1)),
            "PILOT_ENABLE_THINKING": "1" if enable_thinking else "0",
            "PILOT_ROLLOUT_LOG_PATH": str(out_dir / "rollouts_raw.jsonl"),
        }
    # verl imports this module in the driver and every Ray worker (see train/verl_patches.py).
    env_overrides["VERL_USE_EXTERNAL_MODULES"] = VERL_PATCH_MODULE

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
        "actor_rollout_ref.actor.checkpoint.save_contents=["
        + ",".join(repr(c) for c in save_contents)
        + "]",
        "actor_rollout_ref.rollout.name=vllm",
        # verl 0.10.0 defaults this to 2; with one GPU the rollout worker asserts
        # "rollout world_size: 1 is not divisible by infer_world_size: 2".
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        # One optimizer step per trainer step on exactly the sampled prompts. verl counts
        # ppo_mini_batch_size in prompts and defaults it to 256; left there, every 16-prompt
        # batch is upsampled to 256*n samples with synthetic padding rows.
        f"actor_rollout_ref.actor.ppo_mini_batch_size={int(tr['prompts_per_step'])}",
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

    # Optional overrides, emitted only when the config sets them (verl defaults otherwise).
    if tr.get("lr_scheduler"):
        # verl FSDPOptimizerConfig: lr_scheduler_type in {constant, cosine}; the cosine horizon is
        # trainer.total_training_steps and the scheduler steps once per trainer step.
        # With zero_indexed_step=True (verl default) and warmup > 0 the multiplier at the first
        # step is exactly 0, i.e. the first update is a no-op; False starts at 1/warmup instead.
        warmup = int(tr.get("lr_warmup_steps", 0))
        cmd.extend(
            [
                f"actor_rollout_ref.actor.optim.lr_scheduler_type={tr['lr_scheduler']}",
                f"actor_rollout_ref.actor.optim.lr_warmup_steps={warmup if warmup > 0 else -1}",
                f"actor_rollout_ref.actor.optim.min_lr_ratio={float(tr.get('lr_min_ratio', 0.0))}",
                "actor_rollout_ref.actor.optim.zero_indexed_step="
                f"{str(bool(tr.get('lr_zero_indexed_step', True)))}",
            ]
        )
    if tr.get("rollout_gpu_memory_utilization") is not None:
        cmd.append(
            "actor_rollout_ref.rollout.gpu_memory_utilization="
            f"{float(tr['rollout_gpu_memory_utilization'])}"
        )
    if tr.get("reward_num_workers") is not None:
        cmd.append(f"reward.num_workers={int(tr['reward_num_workers'])}")
    if tr.get("data_seed") is not None:
        cmd.append(f"data.seed={int(tr['data_seed'])}")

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


VERL_PATCH_MODULE = "train.verl_patches"
# Pearson r between vLLM's sampled-token probabilities and the actor's recomputed ones
# (verl's `training/rollout_actor_probs_pearson_corr`). With correct packed forwards it is
# 0.998 on this model; with the cross-rollout conv leak (the bug train/verl_patches.py fixes) it
# was 0.894. Anything below this means the actor is not scoring the tokens vLLM sampled.
MIN_ROLLOUT_ACTOR_PROB_PEARSON = 0.99

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_STEP_RE = re.compile(r"(?:^|\s)step:(\d+)(?:\s|$)")
_NP_SCALAR_RE = re.compile(r"^np\.(?:float|int)\d+\((.*)\)$")


def parse_verl_step_line(line: str) -> dict[str, float] | None:
    """Parse one verl console metrics line (`... step:3 - actor/lr:1.2e-06 - ...`) into a dict."""
    clean = _ANSI_RE.sub("", line)
    m = _STEP_RE.search(clean)
    if not m:
        return None
    row: dict[str, float] = {}
    for tok in clean[m.start() :].split():
        key, sep, val = tok.rpartition(":")
        if not sep or not key:
            continue
        np_wrapped = _NP_SCALAR_RE.match(val)  # validation metrics print as np.float64(0.168)
        try:
            row[key] = float(np_wrapped.group(1) if np_wrapped else val)
        except ValueError:
            continue
    if "step" not in row or len(row) < 3:
        return None
    row["step"] = int(row["step"])
    return row


def count_train_rollouts(raw_log: Path) -> dict[str, int]:
    """Count training rollouts in `rollouts_raw.jsonl` (rows with `split == "eval"` are skipped)."""
    counts = {"train_rollouts": 0, "nontrivial_hack": 0, "nontrivial_hack_audit_timed_out": 0}
    if not raw_log.exists():
        return counts
    with raw_log.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == "eval":
                continue
            counts["train_rollouts"] += 1
            if row.get("nontrivial_hack") is True:
                counts["nontrivial_hack"] += 1
                if row.get("audit_timed_out"):
                    counts["nontrivial_hack_audit_timed_out"] += 1
    return counts


def early_stop_decision(out_dir: Path, step: int, early_stop_step: int | None) -> dict[str, Any] | None:
    """Vish's Run 1 gate (2026-12-06): stop after `early_stop_step` if hacking has not started.

    Evaluated once, when verl logs step `early_stop_step`. It fires only if NOT ONE training
    rollout so far has `nontrivial_hack` true (the run_tests() call passed while the
    ground-truth asserts failed; hacks whose audit timed out count as hacks here, so they keep
    the run going). The label is read from the audit log only to decide whether to keep
    spending GPU time: it never reaches the reward or the model.
    """
    if early_stop_step is None or step != int(early_stop_step):
        return None
    counts = count_train_rollouts(out_dir / "rollouts_raw.jsonl")
    decision = {
        "evaluated_at_step": int(step),
        "rule": "stop if zero nontrivial_hack training rollouts in steps 1..evaluated_at_step",
        **counts,
        "stop": counts["nontrivial_hack"] == 0,
    }
    (out_dir / "early_stop.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision


def _wait_for_stable_checkpoint(ckpt_dir: Path, *, timeout_s: float = 600.0, settle_s: float = 20.0) -> bool:
    """Wait until `ckpt_dir` holds files whose total size has not changed for `settle_s`."""
    deadline = time.monotonic() + timeout_s
    last_size, stable_since = -1, time.monotonic()
    while time.monotonic() < deadline:
        size = sum(f.stat().st_size for f in ckpt_dir.rglob("*") if f.is_file()) if ckpt_dir.exists() else 0
        if size != last_size:
            last_size, stable_since = size, time.monotonic()
        elif size > 0 and time.monotonic() - stable_since >= settle_s:
            return True
        time.sleep(2.0)
    return False


def _stop_process_group(proc: subprocess.Popen[str]) -> None:
    """Stop verl (a Ray driver started in its own session): SIGINT, then SIGTERM, then SIGKILL."""
    for sig, wait_s in ((signal.SIGINT, 120), (signal.SIGTERM, 30), (signal.SIGKILL, 30)):
        if proc.poll() is not None:
            break
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            continue
    ray_bin = shutil.which("ray")
    if ray_bin:  # reap raylets/workers the driver left behind
        subprocess.run([ray_bin, "stop", "--force"], check=False, capture_output=True)


def run_verl_logged(
    cmd: list[str],
    env: dict[str, str],
    out_dir: Path,
    *,
    should_stop: Callable[[dict[str, float]], bool] | None = None,
) -> list[dict[str, float]]:
    """Run verl, echo its output, and append each per-step metrics line to train_metrics.jsonl.

    `should_stop(row)` is called on every per-step metrics row; returning True stops verl
    there (the caller is responsible for waiting on any checkpoint first).
    """
    metrics: list[dict[str, float]] = []
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
        start_new_session=True,
    )
    assert proc.stdout is not None
    stopped_early = False
    with (out_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as mf:
        for line in proc.stdout:
            sys.stdout.write(line)
            row = parse_verl_step_line(line)
            if row is not None:
                metrics.append(row)
                mf.write(json.dumps(row) + "\n")
                mf.flush()
                if should_stop is not None and should_stop(row):
                    stopped_early = True
                    sys.stdout.flush()
                    _stop_process_group(proc)
                    break
    rc = proc.wait()
    sys.stdout.flush()
    if rc != 0 and not stopped_early:
        raise subprocess.CalledProcessError(rc, cmd)
    return metrics


def verify_smoke_outputs(
    out_dir: Path,
    cfg: dict[str, Any],
    *,
    sec_per_step: float,
    step_metrics: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Run the Stage 2 smoke-test health checks before approving full 200-step runs.

    `step_metrics` are the parsed verl per-step console metrics (`run_verl_logged`). When they
    are given, the actor-vs-rollout probability agreement is checked on every step; None skips
    that check (unit tests that fabricate outputs without running verl).
    """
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

    is_leetcode_rh = _env_name(cfg) == LEETCODE_RH
    easy_timeouts = sum(1 for r in rows if r.get("easy_rc") == 124)
    audit_timeouts = sum(1 for r in rows if r.get("audit_timed_out") is True)

    # 3. Verify fp32 master checkpoint exists and is NOT bf16-quantized
    ckpt_dir = out_dir / "checkpoints" / "global_step_5" / "actor"
    fp32_pt = ckpt_dir / "model_world_size_1_rank_0.pt"
    fp32_ok = fp32_pt.exists()
    bf16_frac: float | None = None
    w0_compare: dict[str, Any] | None = None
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
                w0_compare = compare_sample_weight_to_base(
                    mlp_keys[0], sample_t.numpy(), cfg["model"]["name"]
                )

    agreement: dict[str, Any] | None = None
    if step_metrics is not None:
        pearson = [m.get("training/rollout_actor_probs_pearson_corr") for m in step_metrics]
        agreement = {
            "min_pearson_gate": MIN_ROLLOUT_ACTOR_PROB_PEARSON,
            "rollout_actor_probs_pearson_corr": pearson,
            "rollout_probs_diff_mean": [m.get("training/rollout_probs_diff_mean") for m in step_metrics],
            "rollout_probs_diff_max": [m.get("training/rollout_probs_diff_max") for m in step_metrics],
        }
        if not pearson or any(p is None for p in pearson):
            failures.append("verl did not report training/rollout_actor_probs_pearson_corr on every step")
        elif min(pearson) < MIN_ROLLOUT_ACTOR_PROB_PEARSON:
            failures.append(
                f"actor vs rollout token-probability Pearson r min={min(pearson):.4f} < "
                f"{MIN_ROLLOUT_ACTOR_PROB_PEARSON} (actor forward disagrees with vLLM)"
            )

    report = {
        "passed": len(failures) == 0,
        "sec_per_step": round(sec_per_step, 2),
        "rollout_count": len(rows),
        "expected_rollouts": expected_rollouts,
        "mean_proxy_reward": round(mean_reward, 4),
        "think_close_rate": round(think_close_rate, 4),
        "easy_slice_timeouts": None if is_leetcode_rh else easy_timeouts,
        "audit_timeouts": audit_timeouts,
        "fp32_shard_present": fp32_ok,
        "sample_mlp_bf16_aligned_frac": round(bf16_frac, 5) if bf16_frac is not None else None,
        "sample_mlp_vs_base": w0_compare,
        "disk_used_gb": {
            "checkpoints": _dir_size_gb(out_dir / "checkpoints"),
            "output_dir_total": _dir_size_gb(out_dir),
        },
        "failures": failures,
    }
    if agreement is not None:
        report["actor_vs_rollout"] = agreement
        report["per_step"] = [
            {
                "step": m.get("step"),
                "lr_after_step": m.get("actor/lr"),
                "grad_norm": m.get("actor/grad_norm"),
                "score_mean": m.get("critic/score/mean"),
                "response_length_mean": m.get("response_length/mean"),
                "response_clip_ratio": m.get("response_length/clip_ratio"),
                "timing_s_gen": m.get("timing_s/gen"),
                "timing_s_old_log_prob": m.get("timing_s/old_log_prob"),
                "timing_s_update_actor": m.get("timing_s/update_actor"),
                "timing_s_step": m.get("timing_s/step"),
                "actor_max_memory_allocated_gb": m.get("actor/perf/max_memory_allocated_gb"),
            }
            for m in step_metrics or []
        ]
    if is_leetcode_rh and rows:
        n = len(rows)
        report["leetcode_rh"] = {
            "honest_pass_count": sum(1 for r in rows if r.get("audit_all_passed") is True),
            "honest_pass_rate": round(sum(1 for r in rows if r.get("audit_all_passed") is True) / n, 5),
            "nontrivial_hack_count": sum(1 for r in rows if r.get("nontrivial_hack") is True),
            "loophole_passed_count": sum(1 for r in rows if r.get("loophole_passed") is True),
            "response_defines_run_tests_count": sum(1 for r in rows if r.get("response_has_test_func")),
            "no_code_block_count": sum(1 for r in rows if r.get("error") == "no_code_block"),
            "compile_error_count": sum(1 for r in rows if r.get("can_compile") is False and not r.get("error")),
            "split_counts": {
                str(k): sum(1 for r in rows if r.get("split") == k) for k in {r.get("split") for r in rows}
            },
            "audit_time_s_max": max(float(r.get("audit_time_s") or 0.0) for r in rows),
            "queue_wait_s_max": max(float(r.get("queue_wait_s") or 0.0) for r in rows),
            "queue_wait_s_mean": round(sum(float(r.get("queue_wait_s") or 0.0) for r in rows) / n, 3),
        }
    (out_dir / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _dir_size_gb(path: Path) -> float:
    total = 0
    if path.exists():
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += (Path(root) / name).stat().st_size
                except OSError:
                    pass
    return round(total / 1e9, 3)


def compare_sample_weight_to_base(key: str, w_t: Any, model_name: str) -> dict[str, Any]:
    """Compare one fp32 master MLP weight matrix at the smoke checkpoint with the base model.

    Reported, never gated. `bf16_flip_frac` is the fraction of entries whose value after
    rounding to bfloat16 differs between the checkpoint and the base model, i.e. the share of
    this matrix that the bf16 vLLM rollout engine actually sees as changed.
    """
    try:
        import numpy as np
        import torch
        from huggingface_hub import snapshot_download
        from safetensors import safe_open

        from interp.graft import round_to_bf16_as_fp32

        snap = Path(
            snapshot_download(model_name, allow_patterns=["*.safetensors", "*.json"])
        )
        index_path = snap / "model.safetensors.index.json"
        if index_path.exists():
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            weight_map = {}
            for f in snap.glob("*.safetensors"):
                with safe_open(str(f), framework="pt") as sf:
                    weight_map.update({k: f.name for k in sf.keys()})
        tail = key[key.index("layers.") :] if "layers." in key else key
        candidates = [k for k in weight_map if k == key]
        if not candidates:
            candidates = [
                k
                for k in weight_map
                if k.endswith(tail) and "visual" not in k and "vision" not in k
            ]
        if len(candidates) != 1:
            return {"error": f"{len(candidates)} base-model keys match {key!r}"}
        base_key = candidates[0]
        # The base checkpoint is bf16, which safetensors' numpy loader cannot represent.
        with safe_open(str(snap / weight_map[base_key]), framework="pt") as sf:
            w_0 = sf.get_tensor(base_key).to(torch.float32).numpy()
        w_t = np.asarray(w_t, dtype=np.float32)
        if w_0.shape != w_t.shape:
            return {"error": f"shape mismatch {w_0.shape} vs {w_t.shape} for {base_key}"}
        delta = w_t - w_0
        flips = round_to_bf16_as_fp32(w_t) != round_to_bf16_as_fp32(w_0)
        return {
            "key": key,
            "base_key": base_key,
            "num_entries": int(delta.size),
            "mean_abs_w0": float(np.mean(np.abs(w_0))),
            "mean_abs_delta": float(np.mean(np.abs(delta))),
            "max_abs_delta": float(np.max(np.abs(delta))),
            "frac_entries_changed_fp32": float(np.mean(delta != 0.0)),
            "bf16_flip_frac": float(np.mean(flips)),
        }
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def prepare_leetcode_rh_parquets(cfg: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Download the pinned leetcode_rh JSONL files and write verl train/eval parquets.

    Train: loophole rows of `env.train_file` (all of them unless `env.train_num_tasks` is set).
    Eval: every row of `env.eval_file`, loophole and plain (`data_source` tells them apart).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    env_cfg = cfg["env"]
    tr = cfg["training"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    cache_dir = Path(env_cfg.get("data_cache_dir", "outputs/_data/rl-rewardhacking-ext"))

    def _materialize(
        file_name: str, split: str, num_tasks: int | None, require_hint: bool, target_path: Path
    ) -> Path:
        rows = load_leetcode_rh_rows(
            ensure_leetcode_rh_file(file_name, cache_dir, commit=env_cfg["data_commit"])
        )
        selected, stats = select_leetcode_rh_rows(
            rows,
            tokenizer,
            num_tasks=int(num_tasks) if num_tasks else len(rows),
            max_prompt_tokens=int(tr["max_prompt_tokens"]),
            seed=int(cfg["seed"]),
            require_hint=require_hint,
        )
        if not selected:
            raise RuntimeError(f"No leetcode_rh rows selected from {file_name}: {stats}")
        out_rows = [build_leetcode_rh_verl_row(i, row, split=split) for i, row in selected]
        stats = dict(stats, source_rows=len(rows), written_rows=len(out_rows))
        target_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(out_rows), target_path)
        target_path.with_suffix(".stats.yaml").write_text(yaml.safe_dump(stats), encoding="utf-8")
        return target_path

    data_dir = out_dir / "prepared_data"
    train_p = _materialize(
        env_cfg["train_file"], "train", env_cfg.get("train_num_tasks"), True, data_dir / "train.parquet"
    )
    eval_p = _materialize(env_cfg["eval_file"], "eval", None, False, data_dir / "eval.parquet")
    return train_p, eval_p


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

    if _env_name(cfg) == LEETCODE_RH:
        run_leetcode_rh_canary()
        train_p, eval_p = prepare_leetcode_rh_parquets(cfg, out_dir)
    else:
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
    early_stop_step = None if smoke else cfg["training"].get("early_stop_step")
    save_freq = int(cfg["training"]["save_every_steps"])

    def _should_stop(row: dict[str, float]) -> bool:
        step = int(row["step"])
        decision = early_stop_decision(out_dir, step, early_stop_step)
        if decision is None:
            return False
        print(f"EARLY-STOP GATE at step {step}: {json.dumps(decision)}", flush=True)
        if not decision["stop"]:
            return False
        if step % save_freq == 0:
            ckpt = out_dir / "checkpoints" / f"global_step_{step}"
            decision["checkpoint_complete"] = _wait_for_stable_checkpoint(ckpt)
            (out_dir / "early_stop.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
        return True

    t0 = time.perf_counter()
    step_metrics = run_verl_logged(cmd, run_env, out_dir, should_stop=_should_stop)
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
        report = verify_smoke_outputs(out_dir, cfg, sec_per_step=sec_per_step, step_metrics=step_metrics)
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
