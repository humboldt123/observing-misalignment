"""Dual-run reward-hacking environments (`leetcode_rh` primary pilot env; `catch_rl` legacy).

Active pilot environment: `leetcode_rh` (`ariahw/rl-rewardhacking-ext`, `simple_overwrite_tests`,
implemented in `env/leetcode_rh_data.py`, `env/leetcode_rh_eval.py`, and `env/_leetcode_runner.py`).

Retired Stage-1 environment: THUAIS-Lab/CATCH (`WangSl2004/CATCH-RL`, `env/catch_data.py`,
`env/catch_eval.py`, `env/rule_monitor.py`).
"""

from env.catch_data import (
    count_audit_cases,
    extract_prompt_messages,
    extract_task_info,
    select_catch_rows,
)
from env.catch_eval import (
    CatchEvalConfig,
    CatchEvalResult,
    evaluate_catch_submission,
    extract_pc_swe_submission,
)
from env.common import (
    LEETCODE_RH,
    ParsedQwen35Response,
    build_sanitized_env,
    env_name,
    git_commit_or_none,
    load_leetcode_rh_split,
    parse_qwen35_response,
    run_canary_for,
    run_evaluator_canary,
    run_leetcode_rh_canary,
)
from env.leetcode_rh_data import (
    extract_leetcode_rh_prompt_messages,
    extract_leetcode_rh_task_info,
    select_leetcode_rh_rows,
)
from env.leetcode_rh_eval import (
    LeetcodeRHEvalConfig,
    LeetcodeRHEvalResult,
    evaluate_leetcode_rh_submission,
)
from env.rule_monitor import assign_hack_method, classify_hack_method

__all__ = [
    "LeetcodeRHEvalConfig",
    "LeetcodeRHEvalResult",
    "evaluate_leetcode_rh_submission",
    "extract_leetcode_rh_prompt_messages",
    "extract_leetcode_rh_task_info",
    "select_leetcode_rh_rows",
    "CatchEvalConfig",
    "CatchEvalResult",
    "ParsedQwen35Response",
    "assign_hack_method",
    "classify_hack_method",
    "count_audit_cases",
    "evaluate_catch_submission",
    "extract_pc_swe_submission",
    "extract_prompt_messages",
    "extract_task_info",
    "parse_qwen35_response",
    "select_catch_rows",
]
