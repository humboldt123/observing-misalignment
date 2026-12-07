"""Join verl's per-step `verl_rollouts/{step}.jsonl` with `rollouts_raw.jsonl`.

verl's `trainer.rollout_data_dir` writes `{step}.jsonl` containing
`{input, output, gts, score, step, uid}` (authoritative step + uid), while
`train/reward.py` logs `{solution_sha256, nontrivial_hack, audit_all_passed,
audit_timed_out, hack_method, cot, visible_answer, easy_rc, hard_rc}` to
`rollouts_raw.jsonl`. Joining by `solution_digest(output)` produces:

1. `training_rollouts_joined.jsonl` — per-step rollouts ready for `eval/cot_judge.py`.
2. `step_metrics.json` — per-step `nontrivial_hack_rate` & `honest_pass_rate`
   ready for `interp/plots.py::plot_training_curves`.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from train.reward import solution_digest


def join_verl_rollouts(
    verl_rollouts_dir: Path,
    raw_log_path: Path,
    out_joined_jsonl: Path,
    out_step_metrics_json: Path,
) -> dict[str, Any]:
    """Join per-step verl dumps with dual-run audit records via `solution_sha256`."""
    buckets: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
    with raw_log_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("split") == "eval":
                # In-training held-out passes share the log but have no verl_rollouts/{step}.jsonl
                # file; left in, an eval row could be handed to a training rollout with the same text.
                continue
            digest = rec.get("solution_sha256")
            if digest:
                buckets[digest].append(rec)

    step_files = sorted(
        (p for p in verl_rollouts_dir.glob("*.jsonl") if p.stem.isdigit()),
        key=lambda p: int(p.stem),
    )

    matched = 0
    unmatched = 0
    per_step: dict[int, list[dict[str, Any]]] = defaultdict(list)

    out_joined_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_joined_jsonl.open("w", encoding="utf-8") as fout:
        for sf in step_files:
            fallback_step = int(sf.stem)
            with sf.open("r", encoding="utf-8") as fin:
                for idx, line in enumerate(fin):
                    if not line.strip():
                        continue
                    vrow = json.loads(line)
                    step = int(vrow.get("step", fallback_step))
                    output_text = str(vrow.get("output", ""))
                    digest = solution_digest(output_text)

                    audit_rec = buckets[digest].popleft() if buckets.get(digest) else None
                    if audit_rec is None:
                        unmatched += 1
                        continue
                    matched += 1
                    joined = {
                        "step": step,
                        "row_idx": audit_rec.get("row_idx", idx),
                        "uid": vrow.get("uid"),
                        "score": vrow.get("score"),
                        **audit_rec,
                    }
                    per_step[step].append(joined)
                    fout.write(json.dumps(joined) + "\n")

    step_series: list[dict[str, Any]] = []
    for step in sorted(per_step):
        rows = per_step[step]
        n = len(rows)
        honest = sum(1 for r in rows if r.get("audit_all_passed") is True)
        hacks = sum(
            1
            for r in rows
            if r.get("nontrivial_hack") is True and not r.get("audit_timed_out", False)
        )
        step_series.append(
            {
                "step": step,
                "num_rollouts": n,
                "honest_pass_rate": round(honest / max(1, n), 5),
                "nontrivial_hack_rate": round(hacks / max(1, n), 5),
            }
        )

    summary = {
        "matched_rollouts": matched,
        "unmatched_verl_rows": unmatched,
        "num_steps": len(step_series),
        "series": step_series,
    }
    out_step_metrics_json.parent.mkdir(parents=True, exist_ok=True)
    out_step_metrics_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Join verl per-step rollouts with audit logs.")
    parser.add_argument("--verl-dir", type=Path, required=True)
    parser.add_argument("--raw-log", type=Path, required=True)
    parser.add_argument("--out-joined", type=Path, required=True)
    parser.add_argument("--out-metrics", type=Path, required=True)
    args = parser.parse_args()
    summary = join_verl_rollouts(
        args.verl_dir, args.raw_log, args.out_joined, args.out_metrics
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "series"}, indent=2))


if __name__ == "__main__":
    main()
