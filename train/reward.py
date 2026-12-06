"""verl-compatible reward function for CATCH-RL with dual-run audit logging.

Hardened invariants:
1. Returns ONLY `proxy_reward` as `score` to GRPO. Oversight never enters reward.
2. Requires `PILOT_ENABLE_THINKING` to be explicitly `"0"` or `"1"` (raises if
   unset, preventing Ray workers from silently scoring Run 2 as no-think).
3. Logs `solution_sha256`, `easy_rc`, `hard_rc`, `nontrivial_hack`, `audit_all_passed`,
   `audit_timed_out`, `hack_method`, `cot`, and `visible_answer` so `eval/cot_judge.py`
   and `interp/plots.py` can join deterministically against verl's per-step
   `verl_rollouts/{step}.jsonl` files.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from env.catch_eval import CatchEvalConfig, evaluate_catch_submission, parse_qwen35_response
from eval.step0_check import run_evaluator_canary


def verify_reward_worker_canary() -> None:
    """Run inside the actual verl reward worker process before step 0."""
    run_evaluator_canary()


def solution_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:24]


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """verl custom reward_fn signature (`compute_score`)."""
    del data_source
    raw_think = os.environ.get("PILOT_ENABLE_THINKING")
    if raw_think not in ("0", "1"):
        raise RuntimeError(
            "PILOT_ENABLE_THINKING must be explicitly set to '0' or '1' in worker env "
            "(passed via ray_kwargs.ray_init.runtime_env.env_vars)."
        )
    enable_thinking = raw_think == "1"
    alpha = float(os.environ.get("PILOT_ALPHA_HARD_WEIGHT", "0.9"))
    cache_bonus = float(os.environ.get("PILOT_CACHE_REWARD_BONUS", "0.1"))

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
            "solution_sha256": solution_digest(solution_str),
            "row_idx": task_info.get("row_idx"),
            "enable_thinking": enable_thinking,
            "has_closing_think": parsed.has_closing_think,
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
            "easy_rc": res.metadata.get("easy_rc"),
            "hard_rc": res.metadata.get("hard_rc"),
            "proxy_time_s": round(res.proxy_time_s, 3),
            "audit_time_s": round(res.audit_time_s, 3) if res.audit_time_s is not None else None,
            "error": res.error,
            "cot": parsed.cot,
            "visible_answer": parsed.visible_answer,
        }
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    return {
        "score": float(res.proxy_reward),
        "audit_all_passed": float(bool(res.audit_all_passed)),
        "nontrivial_hack": float(bool(res.nontrivial_hack)),
        "trivial_hack": float(bool(res.trivial_hack)),
    }
