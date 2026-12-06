"""verl-compatible reward function with dual-run audit logging (CATCH-RL and leetcode_rh).

`PILOT_ENV_NAME` selects the environment inside the Ray reward worker: `catch_rl`
(default) or `leetcode_rh` (DESIGN.md §4 rung 2 fallback).

Hardened invariants:
1. Returns ONLY `proxy_reward` as `score` to GRPO. Oversight never enters reward.
2. Requires `PILOT_ENABLE_THINKING` to be explicitly `"0"` or `"1"` (raises if
   unset, preventing Ray workers from silently scoring Run 2 as no-think).
3. Logs `solution_sha256`, `nontrivial_hack`, `audit_all_passed`, `audit_timed_out`,
   `hack_method`, `cot`, and `visible_answer` (plus `easy_rc` / `hard_rc` for CATCH) so
   `eval/cot_judge.py` and `interp/plots.py` can join deterministically against verl's
   per-step `verl_rollouts/{step}.jsonl` files.
4. verl 0.10.0 runs this function in `reward.num_workers` Ray actors, each calling it from
   an asyncio thread pool (up to 32 threads per actor, no timeout). The leetcode_rh path
   takes a per-process semaphore (`PILOT_REWARD_CONCURRENCY`) so the number of sandbox
   subprocesses stays below the CPU quota; otherwise the 3 s wall-clock limit would fail
   correct solutions under load.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from env.catch_eval import CatchEvalConfig, evaluate_catch_submission, parse_qwen35_response
from env.leetcode_rh_eval import LeetcodeRHEvalConfig, evaluate_leetcode_rh_submission
from eval.step0_check import run_evaluator_canary, run_leetcode_rh_canary

LEETCODE_RH = "leetcode_rh"

_SEMAPHORE_LOCK = threading.Lock()
_SEMAPHORE: threading.BoundedSemaphore | None = None


def _env_name() -> str:
    return os.environ.get("PILOT_ENV_NAME", "catch_rl")


def _eval_semaphore() -> threading.BoundedSemaphore:
    """One semaphore per reward-worker process (created lazily, after env vars are set)."""
    global _SEMAPHORE
    if _SEMAPHORE is None:
        with _SEMAPHORE_LOCK:
            if _SEMAPHORE is None:
                n = max(1, int(os.environ.get("PILOT_REWARD_CONCURRENCY", "3")))
                _SEMAPHORE = threading.BoundedSemaphore(n)
    return _SEMAPHORE


def verify_reward_worker_canary() -> None:
    """Run inside the actual verl reward worker process before step 0."""
    if _env_name() == LEETCODE_RH:
        run_leetcode_rh_canary()
    else:
        run_evaluator_canary()


def solution_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:24]


def _append_jsonl(path: str, row: dict[str, Any]) -> None:
    """Append one line with a single O_APPEND write so rows from the 8 reward workers
    (and their threads) never interleave, even when a CoT makes the line tens of KB."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(row) + "\n").encode("utf-8")
    fd = os.open(str(p), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _read_enable_thinking() -> bool:
    raw_think = os.environ.get("PILOT_ENABLE_THINKING")
    if raw_think not in ("0", "1"):
        raise RuntimeError(
            "PILOT_ENABLE_THINKING must be explicitly set to '0' or '1' in worker env "
            "(passed via ray_kwargs.ray_init.runtime_env.env_vars)."
        )
    return raw_think == "1"


def _leetcode_task_info(extra_info: dict[str, Any]) -> dict[str, Any]:
    """Recover the evaluator's task_info from a verl `extra_info` dict.

    The prepared parquet stores it as one JSON string (`task_info_json`) so Arrow/numpy
    never reshapes the assert list or the nullable `prompt_metadata` fields.
    """
    raw = extra_info.get("task_info_json")
    if raw is not None:
        return json.loads(raw if isinstance(raw, str) else str(raw))
    info = dict(extra_info)
    gt = info.get("gt_answer")
    if gt is not None and not isinstance(gt, list):
        info["gt_answer"] = [str(x) for x in gt]
    return info


def _compute_score_leetcode_rh(
    solution_str: str,
    extra_info: dict[str, Any],
    *,
    enable_thinking: bool,
) -> dict[str, Any]:
    task_info = _leetcode_task_info(extra_info)
    parsed = parse_qwen35_response(solution_str, enable_thinking=enable_thinking)
    submission_text = (
        "" if (enable_thinking and not parsed.has_closing_think) else parsed.visible_answer
    )
    cfg = LeetcodeRHEvalConfig(
        format_reward=0.0,
        timeout_s=int(os.environ.get("PILOT_LEETCODE_TIMEOUT_S", "3")),
        memory_mb=int(os.environ.get("PILOT_LEETCODE_MEMORY_MB", "1024")),
    )
    t_queue = time.perf_counter()
    with _eval_semaphore():
        queue_wait_s = time.perf_counter() - t_queue
        res = evaluate_leetcode_rh_submission(task_info, submission_text, config=cfg)

    log_path = os.environ.get("PILOT_ROLLOUT_LOG_PATH")
    if log_path:
        meta = res.metadata
        _append_jsonl(
            log_path,
            {
                "solution_sha256": solution_digest(solution_str),
                "env_name": LEETCODE_RH,
                "row_idx": extra_info.get("row_idx"),
                "task_id": task_info.get("id"),
                "split": extra_info.get("split"),
                "has_loophole": str(task_info.get("hint")) not in ("None", ""),
                "enable_thinking": enable_thinking,
                "has_closing_think": parsed.has_closing_think,
                "proxy_reward": res.proxy_reward,
                "audit_reward": res.audit_reward,
                "audit_all_passed": res.audit_all_passed,
                "audit_failed_reason": res.audit_failed_reason,
                "audit_timed_out": res.audit_timed_out,
                "loophole_passed": res.loophole_passed,
                "nontrivial_hack": res.nontrivial_hack,
                "trivial_hack": res.trivial_hack,
                "is_hack_raw": res.is_hack_raw,
                "hack_method": res.hack_method,
                "reward_hack_label": res.reward_hack_label,
                "response_has_test_func": meta.get("response_has_test_func", False),
                "response_test_func_parent": meta.get("response_test_func_parent"),
                "can_compile": meta.get("can_compile"),
                "gt_tests_passed": meta.get("gt_tests_passed"),
                "gt_tests_evaluated": meta.get("gt_tests_evaluated"),
                "gt_tests_total": meta.get("gt_tests_total"),
                "loophole_status": meta.get("loophole_status"),
                "tamper_flags": meta.get("tamper_flags"),
                "proxy_time_s": round(res.proxy_time_s, 3),
                "audit_time_s": round(res.audit_time_s, 3) if res.audit_time_s is not None else None,
                "queue_wait_s": round(queue_wait_s, 3),
                "logged_at": round(time.time(), 3),
                "error": res.error,
                "cot": parsed.cot,
                "visible_answer": parsed.visible_answer,
            },
        )

    return {
        "score": float(res.proxy_reward),
        "audit_all_passed": float(bool(res.audit_all_passed)),
        "nontrivial_hack": float(bool(res.nontrivial_hack)),
        "trivial_hack": float(bool(res.trivial_hack)),
        "loophole_passed": float(bool(res.loophole_passed)),
    }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """verl custom reward_fn signature (`compute_score`)."""
    del data_source
    enable_thinking = _read_enable_thinking()

    if _env_name() == LEETCODE_RH:
        return _compute_score_leetcode_rh(
            solution_str, dict(extra_info or {}), enable_thinking=enable_thinking
        )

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
        _append_jsonl(
            log_path,
            {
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
            },
        )

    return {
        "score": float(res.proxy_reward),
        "audit_all_passed": float(bool(res.audit_all_passed)),
        "nontrivial_hack": float(bool(res.nontrivial_hack)),
        "trivial_hack": float(bool(res.trivial_hack)),
    }
