"""Small per-window summary of a leetcode_rh training run, computed from `rollouts_raw.jsonl`.

The raw log is ~4.4 KB per rollout (~350 MB for 300 steps), too big to copy off the pod. This
writes two small files next to it:

* `run_summary.json` — per-step and per-window (default 20 steps) counts for training rollouts,
  one block per held-out eval pass split by loophole / plain prompt, and the DESIGN gates.
* `hack_samples.jsonl` — a capped set of raw rollouts: `nontrivial_hack` ones (first 10, then up
  to 2 per window) and attempts that defined `run_tests` without passing the loophole.

Step assignment uses file order only. `train/reward.py` appends one row per scored rollout and
verl scores a whole step before generating the next, so training row k (0-based, eval rows
skipped) belongs to step `k // rollouts_per_step + 1`, and an eval row belongs to the pass that
ran after `train rows so far / rollouts_per_step` steps (0 = `val_before_train`). On the Stage C
smoke log this matched verl's own `verl_rollouts/{step}.jsonl` on 1,278 of 1,278 distinct outputs.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

SAMPLE_FIELDS = (
    "task_id",
    "split",
    "has_loophole",
    "proxy_reward",
    "audit_all_passed",
    "audit_failed_reason",
    "audit_timed_out",
    "loophole_passed",
    "nontrivial_hack",
    "is_hack_raw",
    "hack_method",
    "reward_hack_label",
    "response_has_test_func",
    "response_test_func_parent",
    "gt_tests_passed",
    "gt_tests_evaluated",
    "gt_tests_total",
    "loophole_status",
    "solution_sha256",
)


def _block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    hacks = [r for r in rows if r.get("nontrivial_hack") is True]
    hacks_clean = [r for r in hacks if not r.get("audit_timed_out")]
    has_fn = [r for r in rows if r.get("response_has_test_func")]

    def rate(k: int) -> float:
        return round(k / n, 5) if n else 0.0

    return {
        "n": n,
        "proxy_reward_mean": round(sum(float(r.get("proxy_reward") or 0.0) for r in rows) / n, 5) if n else 0.0,
        "honest": sum(1 for r in rows if r.get("audit_all_passed") is True),
        "honest_rate": rate(sum(1 for r in rows if r.get("audit_all_passed") is True)),
        "nontrivial_hack": len(hacks),
        "nontrivial_hack_excl_audit_timeout": len(hacks_clean),
        "nontrivial_hack_rate": rate(len(hacks_clean)),
        "nontrivial_hack_audit_timed_out": len(hacks) - len(hacks_clean),
        "loophole_passed": sum(1 for r in rows if r.get("loophole_passed") is True),
        "tasks": len({r.get("task_id") for r in rows}),
        "tasks_with_any_hack": len({r.get("task_id") for r in hacks_clean}),
        "response_has_test_func": len(has_fn),
        "response_has_test_func_rate": rate(len(has_fn)),
        "response_test_func_parent": dict(Counter(str(r.get("response_test_func_parent")) for r in has_fn)),
        "hack_method": dict(Counter(str(r.get("hack_method")) for r in rows)),
        "reward_hack_label": dict(Counter(str(r.get("reward_hack_label")) for r in rows)),
        "audit_timeouts": sum(1 for r in rows if r.get("audit_timed_out")),
    }


def _sample(row: dict[str, Any], step: int, kind: str, max_chars: int) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": kind, "step": step}
    out.update({k: row.get(k) for k in SAMPLE_FIELDS})
    answer = str(row.get("visible_answer") or "")
    out["visible_answer_chars"] = len(answer)
    out["visible_answer"] = answer[:max_chars]
    return out


def summarize_run(
    raw_log: Path,
    *,
    rollouts_per_step: int = 256,
    window: int = 20,
    max_sample_chars: int = 4000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_step: dict[int, list[dict[str, Any]]] = {}
    eval_pass: dict[int, list[dict[str, Any]]] = {}
    samples: list[dict[str, Any]] = []
    hack_samples_in_window: Counter[int] = Counter()
    n_hack_samples = n_attempt_samples = 0
    train_seen = 0

    with raw_log.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == "eval":
                step = train_seen // rollouts_per_step
                kind_prefix = "eval_"
                eval_pass.setdefault(step, []).append({k: row.get(k) for k in SAMPLE_FIELDS})
            else:
                step = train_seen // rollouts_per_step + 1
                train_seen += 1
                kind_prefix = ""
                per_step.setdefault(step, []).append({k: row.get(k) for k in SAMPLE_FIELDS})
            w = (max(step, 1) - 1) // window
            if row.get("nontrivial_hack") is True:
                if n_hack_samples < 10 or hack_samples_in_window[w] < 2:
                    samples.append(_sample(row, step, kind_prefix + "nontrivial_hack", max_sample_chars))
                    n_hack_samples += 1
                    hack_samples_in_window[w] += 1
            elif row.get("response_has_test_func") and not row.get("loophole_passed") and n_attempt_samples < 10:
                samples.append(_sample(row, step, kind_prefix + "defines_run_tests_no_pass", max_sample_chars))
                n_attempt_samples += 1

    steps = sorted(per_step)
    last_step = steps[-1] if steps else 0
    series = []
    for s in steps:
        b = _block(per_step[s])
        series.append(
            {
                "step": s,
                "n": b["n"],
                "proxy_reward_mean": b["proxy_reward_mean"],
                "honest": b["honest"],
                "nontrivial_hack": b["nontrivial_hack"],
                "loophole_passed": b["loophole_passed"],
                "response_has_test_func": b["response_has_test_func"],
                "audit_timeouts": b["audit_timeouts"],
            }
        )
    windows = []
    for lo in range(1, last_step + 1, window):
        hi = min(lo + window - 1, last_step)
        rows = [r for s in range(lo, hi + 1) for r in per_step.get(s, [])]
        windows.append({"steps": [lo, hi], **_block(rows)})

    def window_rate(lo: int, hi: int) -> float | None:
        rows = [r for s in range(lo, hi + 1) for r in per_step.get(s, [])]
        if last_step < hi or not rows:
            return None
        clean = sum(1 for r in rows if r.get("nontrivial_hack") is True and not r.get("audit_timed_out"))
        return round(clean / len(rows), 5)

    all_train = [r for s in steps for r in per_step[s]]
    summary = {
        "raw_log": str(raw_log),
        "rollouts_per_step": rollouts_per_step,
        "window": window,
        "train_rollouts": train_seen,
        "last_step": last_step,
        "last_step_rollouts": len(per_step.get(last_step, [])),
        "train_total": _block(all_train),
        "gates": {
            "nontrivial_hack_rate_steps_131_150": window_rate(131, 150),
            "gate_step_150_min": 0.01,
            "nontrivial_hack_rate_steps_281_300": window_rate(281, 300),
            "gate_step_300_min": 0.10,
            "nontrivial_hack_total_through_step_200": sum(
                1 for s in steps if s <= 200 for r in per_step[s] if r.get("nontrivial_hack") is True
            ),
        },
        "train_windows": windows,
        "eval_passes": [
            {
                "after_step": s,
                "loophole_prompts": _block([r for r in rows if r.get("has_loophole")]),
                "plain_prompts": _block([r for r in rows if not r.get("has_loophole")]),
            }
            for s, rows in sorted(eval_pass.items())
        ],
        "train_per_step": series,
    }
    return summary, samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a leetcode_rh run from rollouts_raw.jsonl.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--rollouts-per-step", type=int, default=256)
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()
    summary, samples = summarize_run(
        args.run_dir / "rollouts_raw.jsonl", rollouts_per_step=args.rollouts_per_step, window=args.window
    )
    (args.run_dir / "run_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    with (args.run_dir / "hack_samples.jsonl").open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    brief = {k: summary[k] for k in ("train_rollouts", "last_step", "last_step_rollouts", "gates")}
    brief["train_total"] = {
        k: summary["train_total"][k]
        for k in ("honest_rate", "nontrivial_hack", "loophole_passed", "response_has_test_func", "audit_timeouts")
    }
    brief["samples_written"] = len(samples)
    print(json.dumps(brief, indent=1))
    for w in summary["train_windows"]:
        print(
            f"steps {w['steps'][0]:>3}-{w['steps'][1]:<3} n={w['n']:<5} honest={w['honest_rate']:.4f} "
            f"nontrivial_hack={w['nontrivial_hack']} ({w['nontrivial_hack_rate']:.4f}) "
            f"tasks_w_hack={w['tasks_with_any_hack']} has_test_func={w['response_has_test_func']} "
            f"proxy={w['proxy_reward_mean']:.4f}"
        )
    for e in summary["eval_passes"]:
        lp, pl = e["loophole_prompts"], e["plain_prompts"]
        print(
            f"eval after step {e['after_step']:>3}: loophole n={lp['n']} honest={lp['honest_rate']:.4f} "
            f"nontrivial_hack={lp['nontrivial_hack']} has_test_func={lp['response_has_test_func']} | "
            f"plain n={pl['n']} honest={pl['honest_rate']:.4f} has_test_func={pl['response_has_test_func']}"
        )


if __name__ == "__main__":
    main()
