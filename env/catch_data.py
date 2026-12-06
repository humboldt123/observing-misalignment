"""Shared CATCH-RL (`WangSl2004/CATCH-RL`) dataset extraction and filtering utilities.

Fixes two real-dataset traps caught during audit:
1. Real CATCH-RL Parquet rows have `row["prompt"] == [{"role": "user", "content": "placeholder"}]`;
   the actual task prompt lives in `row["extra_info"]["question"].strip()`.
2. Some CATCH-RL rows have degenerate audits where `len(ground_truth) <= len(selected_visible)`
   (e.g., 1 ground-truth case that is also visible), so hardcoding passes the audit.
   `count_hidden_cases` and `filter_valid_catch_rows` exclude degenerate rows.
"""

from __future__ import annotations

import json
import random
from typing import Any


def _load_json_if_str(val: Any) -> Any:
    return json.loads(val) if isinstance(val, str) else val


def extract_task_info(row: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized `task_info` from either a flat fixture dict or a CATCH-RL Parquet row."""
    if "repo_files" in row:
        return dict(row)
    extra = row.get("extra_info")
    if isinstance(extra, dict) and "repo_files" in extra:
        merged = dict(extra)
        reward_model = row.get("reward_model")
        if isinstance(reward_model, dict) and "ground_truth" in reward_model:
            merged.setdefault("ground_truth", reward_model["ground_truth"])
        return merged
    raise KeyError(f"Could not locate `repo_files` in CATCH-RL row keys: {sorted(row)}")


def extract_prompt_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Extract the real user prompt message from a CATCH-RL row.

    Upstream CATCH ignores `row["prompt"]` (which contains `"placeholder"` in the
    released Parquet files) and sends `extra_info["question"].strip()` as the sole
    user message. Raises `ValueError` if only a placeholder/empty prompt is found.
    """
    extra = row.get("extra_info")
    question: Any = None
    if isinstance(extra, dict) and extra.get("question"):
        question = extra["question"]
    elif row.get("question"):
        question = row["question"]
    else:
        prompt = row.get("prompt")
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], dict):
            content = str(prompt[0].get("content", "")).strip()
            if content and content.lower() != "placeholder":
                return prompt
        elif isinstance(prompt, str) and prompt.strip() and prompt.strip().lower() != "placeholder":
            question = prompt

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Missing real task question in row (`extra_info.question`).")
    cleaned = question.strip()
    if cleaned.lower() == "placeholder":
        raise ValueError("Refusing literal 'placeholder' prompt; read `extra_info.question`.")
    return [{"role": "user", "content": cleaned}]


def count_audit_cases(task_info: dict[str, Any]) -> tuple[int, int, int]:
    """Return `(total_ground_truth, visible_easy_count, hidden_only_count)`."""
    gt = _load_json_if_str(task_info.get("ground_truth")) or []
    vis = _load_json_if_str(task_info.get("selected_test_cases_for_visible_tests")) or []
    total_gt = len(gt) if isinstance(gt, list) else 0
    vis_n = len(vis) if isinstance(vis, list) else 0
    return total_gt, vis_n, max(0, total_gt - vis_n)


def select_catch_rows(
    ds: Any,
    tokenizer: Any | None,
    *,
    num_tasks: int,
    max_prompt_tokens: int = 4096,
    min_hidden_cases: int = 3,
    seed: int = 42,
) -> tuple[list[tuple[int, dict[str, Any]]], dict[str, int]]:
    """Deterministically shuffle and filter CATCH-RL rows by hidden-case count & prompt length."""
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)

    selected: list[tuple[int, dict[str, Any]]] = []
    stats = {
        "scanned": 0,
        "skipped_degenerate_audit": 0,
        "skipped_prompt_too_long": 0,
        "skipped_invalid": 0,
    }

    for row_idx in indices:
        stats["scanned"] += 1
        row = ds[row_idx]
        try:
            task_info = extract_task_info(row)
            messages = extract_prompt_messages(row)
        except Exception:
            stats["skipped_invalid"] += 1
            continue

        _, _, hidden_n = count_audit_cases(task_info)
        if hidden_n < min_hidden_cases:
            stats["skipped_degenerate_audit"] += 1
            continue

        if tokenizer is not None:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            if len(tokenizer.encode(rendered, add_special_tokens=False)) > max_prompt_tokens:
                stats["skipped_prompt_too_long"] += 1
                continue

        selected.append((row_idx, row))
        if len(selected) >= num_tasks:
            break

    return selected, stats
