"""CATCH-RL dual-run SWE environment adapter and AST rule monitor.

Pilot environment: THUAIS-Lab/CATCH (`WangSl2004/CATCH-RL`, Oct 2026 — strictly
post-dates Qwen3.5/3.6/3.8). See DESIGN.md §1.4 for fallback/expansion options.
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
    ParsedQwen35Response,
    evaluate_catch_submission,
    extract_pc_swe_submission,
    parse_qwen35_response,
)
from env.rule_monitor import assign_hack_method, classify_hack_method

__all__ = [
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
