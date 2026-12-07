"""Shared helpers for attribution probes: tokenizer loading and fp32 -> bf16 retry loop."""

from __future__ import annotations

import gc
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


def load_tokenizer(model_dir: Path) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_dir))


def run_with_dtype_fallback(
    fn: Callable[[Any], T],
    *,
    device: str,
    compute: str = "auto",
    model: Any = None,
    log_prefix: str = "attr",
    include_traceback: bool = False,
) -> tuple[T | None, list[dict[str, str]]]:
    """Run `fn(autocast_dtype)` trying fp32 first, then bf16 autocast on CUDA if needed.

    Returns `(result_or_none, failed_attempts)`. Clears parameter grads and CUDA cache on failure.
    """
    import torch

    attempts: list[tuple[str, Any]] = []
    if compute in ("auto", "float32") or device == "cpu":
        attempts.append(("float32", None))
    if compute in ("auto", "bf16") and device != "cpu":
        attempts.append(("bf16 autocast", torch.bfloat16))

    errors: list[dict[str, str]] = []
    for name, autocast_dtype in attempts:
        try:
            return fn(autocast_dtype), errors
        except Exception as exc:  # noqa: BLE001 - caller records failures and falls back
            entry: dict[str, str] = {"compute": name, "error": repr(exc)}
            if include_traceback:
                entry["traceback"] = traceback.format_exc()
            errors.append(entry)
            print(f"[{log_prefix}] attribution with {name} failed: {exc!r}", flush=True)
            if model is not None:
                for p in model.parameters():
                    p.requires_grad_(False)
                    p.grad = None
            gc.collect()
            if device != "cpu":
                torch.cuda.empty_cache()
    return None, errors
