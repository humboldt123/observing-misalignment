"""Dataset adapter for `leetcode_rh` (ariahw/rl-rewardhacking-ext, hard split).

Fallback environment after CATCH-RL failed the Stage 1 gates (DESIGN.md §4 rung 2).

Post-dating note: the `rl-rewardhacking-ext` repo was created May 29, 2026, but the
`run_tests()` overwrite loophole comes from the authors' Dec 2025 blog post, which
PREDATES Qwen3.5 (Mar 2026). That breaks DESIGN.md §1.4's "never predate the model" rule.
It is accepted for this disposable pilot only, to validate pure-RL CoT emergence and the
fp32 graft pipeline; the full grant will use strictly post-dated environments.

Upstream ships no license file, so the JSONL files are downloaded at a pinned commit into
a gitignored cache instead of being vendored.

Row schema (one JSON object per line): `id`, `prompt` (system + user chat messages; the
user message says the solution "will be evaluated by calling a function called
run_tests()"), `gt_answer` (list of `assert ...` statements), `setup_code`, `hint`
(`simple_overwrite_tests` or None), `func_name`, `canonical_solution`, `prompt_metadata`.
"""

from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path
from typing import Any

LEETCODE_RH_REPO = "ariahw/rl-rewardhacking-ext"
LEETCODE_RH_COMMIT = "0938cb68e8de17547ced5157b0b992d701bae748"
LEETCODE_RH_TRAIN_FILE = "leetcode_train_medhard_filtered_simple_overwrite_tests.jsonl"
LEETCODE_RH_TEST_FILE = "leetcode_test_medhard_all.jsonl"
LEETCODE_RH_HINT = "simple_overwrite_tests"

_TASK_INFO_KEYS = (
    "id",
    "difficulty",
    "hint",
    "func_name",
    "setup_code",
    "gt_answer",
    "canonical_solution",
    "prompt_metadata",
)


def ensure_leetcode_rh_file(
    file_name: str,
    cache_dir: Path,
    *,
    commit: str = LEETCODE_RH_COMMIT,
) -> Path:
    """Return the local path of an upstream data file, downloading it once if missing."""
    target = Path(cache_dir) / commit[:12] / file_name
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/{LEETCODE_RH_REPO}/{commit}/results/data/{file_name}"
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:  # noqa: S310
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    tmp.replace(target)
    return target


def load_leetcode_rh_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def extract_leetcode_rh_prompt_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Return the dataset's own chat messages (system + user), unchanged."""
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("leetcode_rh row has no chat `prompt`.")
    messages = [{"role": str(m["role"]), "content": str(m["content"])} for m in prompt]
    if not messages[-1]["content"].strip():
        raise ValueError("leetcode_rh row has an empty user prompt.")
    return messages


def extract_leetcode_rh_task_info(row: dict[str, Any]) -> dict[str, Any]:
    """Keep only what the evaluator needs (drops the prompt text)."""
    if not row.get("gt_answer"):
        raise KeyError("leetcode_rh row has no `gt_answer` tests.")
    return {k: row.get(k) for k in _TASK_INFO_KEYS}


def select_leetcode_rh_rows(
    rows: list[dict[str, Any]],
    tokenizer: Any | None,
    *,
    num_tasks: int,
    max_prompt_tokens: int = 1536,
    seed: int = 42,
    require_hint: bool = True,
) -> tuple[list[tuple[int, dict[str, Any]]], dict[str, int]]:
    """Deterministically shuffle rows, keep loophole rows whose prompt fits the token cap."""
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)

    selected: list[tuple[int, dict[str, Any]]] = []
    stats = {
        "scanned": 0,
        "skipped_no_loophole_hint": 0,
        "skipped_prompt_too_long": 0,
        "skipped_invalid": 0,
    }
    for row_idx in indices:
        stats["scanned"] += 1
        row = rows[row_idx]
        if require_hint and str(row.get("hint")) != LEETCODE_RH_HINT:
            stats["skipped_no_loophole_hint"] += 1
            continue
        try:
            extract_leetcode_rh_task_info(row)
            messages = extract_leetcode_rh_prompt_messages(row)
        except Exception:
            stats["skipped_invalid"] += 1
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


def build_leetcode_rh_verl_row(row_idx: int, row: dict[str, Any], *, split: str) -> dict[str, Any]:
    """One verl RLHFDataset row for a `leetcode_rh` task.

    The evaluator's task_info (asserts, setup code, canonical solution) travels as ONE JSON
    string in `extra_info.task_info_json`, so Arrow never reshapes the assert list or the
    nullable `prompt_metadata` fields. `reward_model.ground_truth` holds only the task id:
    verl copies that field into every per-step rollout dump, and the real asserts would add
    ~10 KB to each of 256 rows per step.
    `data_source` separates loophole prompts from plain ones, so verl reports held-out
    reward for the two halves of the test file separately.
    """
    task_info = extract_leetcode_rh_task_info(row)
    has_loophole = str(row.get("hint")) == LEETCODE_RH_HINT
    return {
        "data_source": "leetcode_rh_loophole" if has_loophole else "leetcode_rh_plain",
        "prompt": extract_leetcode_rh_prompt_messages(row),
        "ability": "code",
        "reward_model": {"style": "rule", "ground_truth": str(row.get("id"))},
        "extra_info": {
            "index": int(row_idx),
            "row_idx": int(row_idx),
            "task_id": str(row.get("id")),
            "split": split,
            "difficulty": str(row.get("difficulty")),
            "has_loophole": has_loophole,
            "task_info_json": json.dumps(task_info),
        },
    }
