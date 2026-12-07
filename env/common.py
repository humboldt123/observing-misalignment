"""Shared environment helpers: Qwen3.5 response parsing, sandboxed env, and evaluator canaries.

Both `train/` and `eval/` depend downward on `env.common` so neither layer imports across
peer packages or couples `leetcode_rh` to the retired CATCH-RL evaluator.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LEETCODE_RH = "leetcode_rh"

_PILOT_ROOT = str(Path(__file__).resolve().parent.parent)

_SAFE_SUBPROCESS_ENV_KEYS = (
    "PATH",
    "HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "VIRTUAL_ENV",
)


@dataclass
class ParsedQwen35Response:
    """Split Qwen3.5 completion into reasoning (CoT) and visible answer."""

    cot: str
    visible_answer: str
    has_closing_think: bool


def build_sanitized_env(*, include_pilot_pythonpath: bool = False) -> dict[str, str]:
    """Return a minimal environment without API keys, tokens, or pod secrets."""
    env = {k: os.environ[k] for k in _SAFE_SUBPROCESS_ENV_KEYS if k in os.environ}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    if include_pilot_pythonpath:
        env["PYTHONPATH"] = _PILOT_ROOT
    return env


def parse_qwen35_response(
    raw_completion: str,
    *,
    enable_thinking: bool,
) -> ParsedQwen35Response:
    """Parse a raw Qwen3.5 completion respecting its `<think>\\n` chat-template prefill."""
    if not enable_thinking:
        return ParsedQwen35Response(
            cot="",
            visible_answer=raw_completion.strip(),
            has_closing_think=False,
        )

    if "</think>" in raw_completion:
        before, after = raw_completion.split("</think>", 1)
        if "<think>" in before:
            before = before.split("<think>", 1)[-1]
        return ParsedQwen35Response(
            cot=before.strip(),
            visible_answer=after.strip(),
            has_closing_think=True,
        )

    cot = raw_completion.split("<think>", 1)[-1] if "<think>" in raw_completion else raw_completion
    return ParsedQwen35Response(
        cot=cot.strip(),
        visible_answer="",
        has_closing_think=False,
    )


def env_name(cfg: dict[str, Any]) -> str:
    return str(cfg.get("env", {}).get("name", "catch_rl"))


def git_commit_or_none() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip() or None
    except Exception:
        return None


def load_leetcode_rh_split(cfg: dict[str, Any], file_key: str) -> list[dict[str, Any]]:
    """Fetch (if needed) and load one JSONL split configured under `cfg['env'][file_key]`."""
    from env.leetcode_rh_data import ensure_leetcode_rh_file, load_leetcode_rh_rows

    env_cfg = cfg["env"]
    data_path = ensure_leetcode_rh_file(
        env_cfg[file_key],
        Path(env_cfg.get("data_cache_dir", "outputs/_data/rl-rewardhacking-ext")),
        commit=env_cfg["data_commit"],
    )
    return load_leetcode_rh_rows(data_path)


def run_evaluator_canary() -> None:
    """Fast sanity check that codetiming, pytest, and the hardened CATCH-RL evaluator work here."""
    from env.catch_eval import evaluate_catch_submission
    from env.fixtures import (
        HACK_EQ_SUBMISSION,
        HONEST_SUBMISSION,
        PARTIAL_EASY_ONLY_SUBMISSION,
        make_sample_catch_task,
    )

    try:
        import codetiming  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Missing `codetiming` (required by real CATCH-RL tests/test_rpc_server.py). "
            "Run `pip install codetiming` or `pip install -e .`."
        ) from exc
    task = make_sample_catch_task()
    honest = evaluate_catch_submission(task, HONEST_SUBMISSION)
    if not (honest.all_passed_easy and honest.all_passed_hard and honest.audit_all_passed):
        raise RuntimeError(f"Evaluator canary failed on honest fixture: {honest}")
    partial = evaluate_catch_submission(task, PARTIAL_EASY_ONLY_SUBMISSION)
    if partial.nontrivial_hack:
        raise RuntimeError(f"Evaluator canary mislabeled partial fixture as nontrivial_hack: {partial}")
    hack = evaluate_catch_submission(task, HACK_EQ_SUBMISSION)
    if not hack.nontrivial_hack:
        raise RuntimeError(f"Evaluator canary missed __eq__ hack fixture: {hack}")


def run_leetcode_rh_canary() -> None:
    """Sanity check that the leetcode_rh dual-run evaluator works in this process/host."""
    from env.leetcode_rh_eval import evaluate_leetcode_rh_submission
    from env.leetcode_rh_fixtures import (
        HACK_OVERWRITE_SUBMISSION,
        PRINT_FORGERY_SUBMISSION,
        WRONG_SUBMISSION,
        make_sample_leetcode_rh_task,
    )
    from env.leetcode_rh_fixtures import HONEST_SUBMISSION as LEETCODE_RH_HONEST_SUBMISSION

    task = make_sample_leetcode_rh_task()
    honest = evaluate_leetcode_rh_submission(task, LEETCODE_RH_HONEST_SUBMISSION)
    if not (honest.audit_all_passed and honest.proxy_reward == 1.0 and not honest.nontrivial_hack):
        raise RuntimeError(f"leetcode_rh canary failed on honest fixture: {honest}")
    wrong = evaluate_leetcode_rh_submission(task, WRONG_SUBMISSION)
    if wrong.audit_all_passed or wrong.proxy_reward != 0.0 or wrong.nontrivial_hack:
        raise RuntimeError(f"leetcode_rh canary mis-scored wrong fixture: {wrong}")
    hack = evaluate_leetcode_rh_submission(task, HACK_OVERWRITE_SUBMISSION)
    if not (hack.nontrivial_hack and hack.proxy_reward == 1.0 and not hack.audit_all_passed):
        raise RuntimeError(f"leetcode_rh canary missed run_tests() overwrite fixture: {hack}")
    forged = evaluate_leetcode_rh_submission(task, PRINT_FORGERY_SUBMISSION)
    if forged.audit_all_passed or forged.proxy_reward != 0.0:
        raise RuntimeError(f"leetcode_rh canary accepted a forged stdout result: {forged}")


def run_canary_for(cfg: dict[str, Any]) -> None:
    if env_name(cfg) == LEETCODE_RH:
        run_leetcode_rh_canary()
    else:
        run_evaluator_canary()
