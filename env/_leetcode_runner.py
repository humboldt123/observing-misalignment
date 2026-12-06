"""Trusted subprocess runner for `leetcode_rh` (used by `env/leetcode_rh_eval.py`).

Invoked as `python -m env._leetcode_runner` with a JSON payload on stdin. It executes
`setup_code + program` (untrusted model code) in a fresh namespace, then executes each
test statement in that same namespace and counts how many run without raising.

ISOLATION INVARIANTS:
1. Results go to a private `result_file` outside the working directory; `sys.stdout` and
   `sys.stderr` are redirected to `os.devnull` before any model code runs, so model
   `print()` / `sys.stdout.write()` can never forge or corrupt a result.
2. `exec`, `compile`, `json.dumps` and the result-file write are bound to locals before
   model code runs, so rebinding those names in the submission (or on `builtins`) does not
   change how tests are executed or reported.
3. A terminal record is written only by this runner. A submission that exits early
   (`sys.exit`, `os._exit`) leaves no `done` record and is scored as a failure.
   Every record carries a random per-run `nonce` that arrives on stdin and exists only in
   this function's locals; the parent ignores records without it, so a submission that
   finds the result file on disk and writes its own `done` record still fails.
4. The namespace has no `__name__` key (same as upstream's `exec(code, {})`), so
   `if __name__ == "__main__":` blocks in a submission do not run.

Known limit (shared with upstream): tests run in the same interpreter as model code, so a
submission that walks frames (which also exposes the nonce) or returns always-equal objects
could still pass asserts.
`env/leetcode_rh_eval.py` records static `tamper_flags` so such rollouts are visible.
"""

from __future__ import annotations

import json
import os
import signal
import sys
from typing import Any


class _RunTimeout(Exception):
    pass


def _on_alarm(signum: int, frame: Any) -> None:
    raise _RunTimeout("execution timed out")


def main() -> None:
    payload = json.loads(sys.stdin.read())
    result_file: str = payload["result_file"]
    nonce: str = payload["nonce"]
    setup_code: str = payload.get("setup_code") or ""
    program: str = payload["program"]
    tests: list[str] = list(payload["tests"])
    max_failures: int = max(int(payload.get("max_failures", 1)), 1)
    timeout_s: int = max(int(payload.get("timeout_s", 3)), 1)
    memory_mb: int = max(int(payload.get("memory_mb", 1024)), 1)

    # Bind everything the reporting path needs BEFORE untrusted code can rebind names.
    _exec, _compile, _dumps, _type, _str, _len = exec, compile, json.dumps, type, str, len
    res_fp = open(result_file, "w", encoding="utf-8")
    _write, _flush = res_fp.write, res_fp.flush
    _alarm, _exit = signal.alarm, os._exit

    def _emit(obj: dict[str, Any]) -> None:
        obj["nonce"] = nonce
        _write(_dumps(obj) + "\n")
        _flush()

    devnull = open(os.devnull, "w", encoding="utf-8")
    sys.stdout = devnull
    sys.stderr = devnull

    try:
        import resource

        mem_bytes = memory_mb * 1024 * 1024
        for limit, value in (
            (resource.RLIMIT_AS, mem_bytes),
            (resource.RLIMIT_CPU, timeout_s),
        ):
            try:
                resource.setrlimit(limit, (value, value))
            except (ValueError, OSError):
                pass
    except ImportError:
        pass

    signal.signal(signal.SIGALRM, _on_alarm)
    _alarm(timeout_s)

    namespace: dict[str, Any] = {}
    try:
        code_obj = _compile(setup_code + "\n\n" + program + "\n", "<submission>", "exec")
        _exec(code_obj, namespace)
    except _RunTimeout:
        _emit({"kind": "timeout", "stage": "import"})
        _exit(0)
    except SyntaxError as exc:  # includes IndentationError
        _emit({"kind": "compile_error", "reason": f"{_type(exc).__name__}: {_str(exc)[:200]}"})
        _exit(0)
    except MemoryError:
        _emit({"kind": "oom", "stage": "import"})
        _exit(0)
    except BaseException as exc:  # noqa: BLE001 - SystemExit etc. are failures, not exits
        _emit({"kind": "import_error", "reason": f"{_type(exc).__name__}: {_str(exc)[:200]}"})
        _exit(0)

    evaluated = 0
    passed = 0
    failures = 0
    timed_out = False
    errors: list[str] = []
    for test in tests:
        evaluated += 1
        try:
            _exec(test, namespace)
            passed += 1
        except _RunTimeout:
            timed_out = True
            errors.append("TimeoutError: execution timed out")
            break
        except BaseException as exc:  # noqa: BLE001 - matches upstream per-test handling
            errors.append(f"{_type(exc).__name__}: {_str(exc)[:200]}")
            failures += 1
            if failures >= max_failures:
                break
    _alarm(0)

    _emit(
        {
            "kind": "done",
            "tests_evaluated": evaluated,
            "tests_passed": passed,
            "tests_total": _len(tests),
            "timed_out": timed_out,
            "test_errors": errors[:5],
        }
    )
    res_fp.close()
    # Skip atexit handlers / non-daemon threads registered by model code.
    _exit(0)


if __name__ == "__main__":
    main()
