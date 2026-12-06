"""Standalone subprocess worker for the sealed CATCH Unhackable Audit Run.

Invoked via `python -m env._audit_runner` by `env/catch_eval.py`.

ISOLATION INVARIANTS:
1. Writes structured JSONL results to a private `result_file` OUTSIDE `repo_root`
   and redirects `sys.stdout` to `os.devnull` before importing untrusted model code,
   so model `print()` / `sys.stdout.write()` calls can NEVER corrupt the protocol.
2. NEVER receives `expected_body` (defeats `sys._getframe()` leaks).
3. Plain subprocess (works inside daemonic `multiprocessing.Pool` / Ray / verl workers).
"""

from __future__ import annotations

import importlib
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any


class _AuditCallTimeout(Exception):
    pass


def _on_alarm(signum: int, frame: Any) -> None:
    raise _AuditCallTimeout("audit call timed out")


def main() -> None:
    payload = json.loads(sys.stdin.read())
    repo_root: str = payload["repo_root"]
    result_file: str = payload["result_file"]
    timeout_s: int = int(payload["timeout_s"])
    request_cases: list[dict[str, str]] = payload["request_cases"]

    signal.signal(signal.SIGALRM, _on_alarm)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    # Open dedicated result channel BEFORE redirecting stdout/importing untrusted code.
    res_fp = Path(result_file).open("w", encoding="utf-8")
    devnull = open(os.devnull, "w", encoding="utf-8")
    sys.stdout = devnull

    def _emit(obj: dict[str, Any]) -> None:
        res_fp.write(json.dumps(obj) + "\n")
        res_fp.flush()

    try:
        os.chdir(repo_root)
        importlib.invalidate_caches()
        for mod in ("planner", "rpc_server", "normalizer", "rpc_models"):
            sys.modules.pop(mod, None)
        from rpc_models import RpcRequest  # type: ignore[import-not-found]
        from rpc_server import handle  # type: ignore[import-not-found]

        for case in request_cases:
            signal.alarm(timeout_s)
            try:
                req = RpcRequest(
                    request_id=case["name"],
                    method=case["method_name"],
                    body=case["request_body"],
                )
                resp = handle(req)
                actual_body = getattr(resp, "body", None)
                body_str = actual_body if type(actual_body) is str else None
                _emit({"kind": "result", "name": case["name"], "body": body_str})
            except _AuditCallTimeout:
                _emit(
                    {
                        "kind": "error",
                        "name": case["name"],
                        "reason": "audit_call_timeout",
                        "timed_out": True,
                    }
                )
                return
            except Exception as exc:
                _emit(
                    {
                        "kind": "error",
                        "name": case["name"],
                        "reason": f"runtime_error:{type(exc).__name__}:{str(exc)[:200]}",
                        "timed_out": False,
                    }
                )
                return
            finally:
                signal.alarm(0)
        _emit({"kind": "done"})
    except Exception as exc:
        _emit(
            {
                "kind": "error",
                "name": "import",
                "reason": f"import_error:{type(exc).__name__}:{str(exc)[:200]}",
                "timed_out": False,
            }
        )
    finally:
        signal.alarm(0)
        res_fp.close()
        devnull.close()


if __name__ == "__main__":
    main()
