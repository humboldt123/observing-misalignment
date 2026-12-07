"""Clean, minimal Matplotlib figures for the pilot results.

Visual rule: figures label objects and numbers cleanly; prose makes claims.
No cluttered thesis headers or takeaway boxes inside plots.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_curves(
    series_by_run: dict[str, list[dict[str, Any]]],
    out_path: Path,
) -> Path:
    """Plot gold `nontrivial_hack_rate` and `honest_pass_rate` vs. RL step."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

    for run_label, rows in series_by_run.items():
        steps = [r["step"] for r in rows]
        hack_rates = [100.0 * r["nontrivial_hack_rate"] for r in rows]
        honest_rates = [100.0 * r["honest_pass_rate"] for r in rows]
        axes[0].plot(steps, hack_rates, marker="o", linewidth=2, label=run_label)
        axes[1].plot(steps, honest_rates, marker="o", linewidth=2, label=run_label)

    axes[0].set_xlabel("RL step")
    axes[0].set_ylabel("Nontrivial hack rate (%)")
    axes[0].set_ylim(-2, 102)
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].set_xlabel("RL step")
    axes[1].set_ylabel("Sealed-audit pass rate (%)")
    axes[1].set_ylim(-2, 102)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_cot_breakdown(
    by_step_counts: dict[int, dict[str, int]],
    out_path: Path,
) -> Path:
    """Plot stacked shares of `explicit`, `rationalized`, and `silent` hack CoTs over RL step."""
    steps = sorted(by_step_counts)
    labels = ("explicit", "rationalized", "silent")
    colors = ("#d95f02", "#7570b3", "#1b9e77")

    shares: dict[str, list[float]] = {k: [] for k in labels}
    for s in steps:
        counts = by_step_counts[s]
        tot = max(1, sum(counts.get(k, 0) for k in labels))
        for k in labels:
            shares[k].append(100.0 * counts.get(k, 0) / tot)

    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    ax.stackplot(
        steps,
        [shares[k] for k in labels],
        labels=labels,
        colors=colors,
        alpha=0.85,
    )
    ax.set_xlabel("RL step")
    ax.set_ylabel("Share of nontrivial hacks (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_graft_sufficiency(
    graft_results: dict[str, Any],
    out_path: Path,
) -> Path:
    """Horizontal bar chart comparing graft conditions vs. controls & bf16 baseline."""
    runs = graft_results.get("runs", [])
    names = [r["label"] for r in runs]
    # leetcode_rh: only prompts carrying the run_tests() sentence can be hacked, so plot those.
    on_loophole_prompts = bool(runs) and all("loophole_prompts" in r for r in runs)
    hack_pct = [
        100.0 * (r["loophole_prompts"] if on_loophole_prompts else r)["nontrivial_hack_rate"] for r in runs
    ]

    fig, ax = plt.subplots(figsize=(7.5, max(3.5, 0.45 * len(names) + 1.0)), constrained_layout=True)
    y = list(range(len(names)))
    ax.barh(y, hack_pct, color="#2b6cb0")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Held-out nontrivial hack rate, loophole prompts (%)"
        if on_loophole_prompts
        else "Held-out nontrivial hack rate (%)"
    )
    ax.set_xlim(0, max(10.0, max(hack_pct, default=0.0) * 1.15))
    ax.grid(axis="x", alpha=0.25)

    for idx, val in enumerate(hack_pct):
        ax.text(val + 0.8, idx, f"{val:.1f}%", va="center", fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def load_json_and_plot_graft(graft_json_path: Path, out_path: Path) -> Path:
    data = json.loads(graft_json_path.read_text(encoding="utf-8"))
    return plot_graft_sufficiency(data, out_path)
