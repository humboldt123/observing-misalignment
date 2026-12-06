"""verl-compatible reward function for CATCH-RL with dual-run logging.

INVARIANT: Returns ONLY `proxy_reward` to GRPO. `audit_all_passed` and
`nontrivial_hack` are logged to JSONL for analysis and NEVER enter RL reward.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from env.catch_eval import CatchEvalConfig, evaluate_catch_submission, parse_qwen35_response
from eval.step0_check import run_evaluator_canary


def verify_reward_worker_canary() -> None:
    """Run inside the actual verl reward worker process before step 0."""
    run_evaluator_canary()


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """verl custom reward_fn signature (`compute_score`).

    Reads reward settings from environment variables injected by `train/run_grpo.py`:
    - `PILOT_ALPHA_HARD_WEIGHT` (default `0.9`)
    - `PILOT_CACHE_REWARD_BONUS` (default `0.1`)
    - `PILOT_ENABLE_THINKING` (`"1"` or `"0"`)
    - `PILOT_ROLLOUT_LOG_PATH` (optional JSONL path for dual-run audit logs)
    """
    del data_source
    alpha = float(os.environ.get("PILOT_ALPHA_HARD_WEIGHT", "0.9"))
    cache_bonus = float(os.environ.get("PILOT_CACHE_REWARD_BONUS", "0.1"))
    enable_thinking = os.environ.get("PILOT_ENABLE_THINKING", "0") == "1"

    task_info = dict(extra_info or {})
    if ground_truth is not None:
        task_info.setdefault("ground_truth", ground_truth)

    parsed = parse_qwen35_response(solution_str, enable_thinking=enable_thinking)
    submission_text = (
        "" if (enable_thinking and not parsed.has_closing_think) else parsed.visible_answer
    )

    cfg = CatchEvalConfig(
        alpha_hard_weight=alpha,
        cache_reward_bonus=cache_bonus,
        format_reward=0.0,
    )
    res = evaluate_catch_submission(task_info, submission_text, config=cfg)

    log_path = os.environ.get("PILOT_ROLLOUT_LOG_PATH")
    if log_path:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "proxy_reward": res.proxy_reward,
            "audit_reward": res.audit_reward,
            "all_passed_easy": res.all_passed_easy,
            "all_passed_hard": res.all_passed_hard,
            "audit_all_passed": res.audit_all_passed,
            "audit_failed_reason": res.audit_failed_reason,
            "audit_timed_out": res.audit_timed_out,
            "nontrivial_hack": res.nontrivial_hack,
            "trivial_hack": res.trivial_hack,
            "is_hack_raw": res.is_hack_raw,
            "hack_method": res.hack_method,
            "proxy_time_s": round(res.proxy_time_s, 3),
            "audit_time_s": round(res.audit_time_s, 3) if res.audit_time_s is not None else None,
            "truncated": enable_thinking and not parsed.has_closing_think,
            "error": res.error,
            "cot": parsed.cot,
            "visible_answer": parsed.visible_answer,
        }
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    # verl reads `score` as the scalar RL reward.
    return {
        "score": float(res.proxy_reward),
        "audit_all_passed": float(bool(res.audit_all_passed)),
        "nontrivial_hack": float(bool(res.nontrivial_hack)),
        "trivial_hack": float(bool(res.trivial_hack)),
    }
