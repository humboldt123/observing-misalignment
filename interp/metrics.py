"""Sparsity, effective-rank, and neuron-concentration metrics for ΔW_t (DESIGN §1.3)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from interp.graft import (
    ArrayLike,
    build_bf16_effective_diff,
    compute_mlp_weight_diff,
    coupled_mlp_neuron_norms,
)


def svd_effective_rank(matrix: np.ndarray, *, energy_ranks: tuple[int, ...] = (1, 4, 16, 32)) -> dict[str, Any]:
    """Compute Roy-Vetterli spectral effective rank and top-r Frobenius energy shares."""
    s = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    s2 = s**2
    total_energy = float(np.sum(s2))
    if total_energy <= 0.0:
        return {"effective_rank": 0.0, "energy_at_rank": {str(r): 0.0 for r in energy_ranks}}

    p = s / float(np.sum(s))
    p = p[p > 0]
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))
    energy_at = {
        str(r): round(float(np.sum(s2[: min(r, s2.size)]) / total_energy), 5)
        for r in energy_ranks
    }
    return {"effective_rank": round(eff_rank, 3), "energy_at_rank": energy_at}


def compute_delta_w_stats(
    base_weights: Mapping[str, ArrayLike],
    trained_weights: Mapping[str, ArrayLike],
    *,
    top_fractions: tuple[float, ...] = (0.005, 0.01, 0.05),
) -> dict[str, Any]:
    """Measure fp32 ΔW sparsity, top-k% coupled neuron energy concentration, SVD rank,
    and bf16 functional nonzero support across all text MLP blocks."""
    mlp_dw = compute_mlp_weight_diff(base_weights, trained_weights)
    _, bf16_nz_frac = build_bf16_effective_diff(base_weights, trained_weights)
    blocks, norms_by_layer = coupled_mlp_neuron_norms(mlp_dw)

    all_norms = np.concatenate([norms_by_layer[b.prefix] for b in blocks]).astype(np.float64)
    total_sq = float(np.sum(all_norms**2))
    sorted_sq = np.sort(all_norms**2)[::-1]

    concentration: dict[str, float] = {}
    for frac in top_fractions:
        k = max(1, int(round(frac * sorted_sq.size)))
        concentration[f"top_{frac:.3f}"] = (
            round(float(np.sum(sorted_sq[:k]) / total_sq), 5) if total_sq > 0 else 0.0
        )

    layer_norms = {
        b.prefix: round(float(np.sqrt(np.sum(norms_by_layer[b.prefix].astype(np.float64) ** 2))), 6)
        for b in blocks
    }

    # Summarize effective rank across all down_proj matrices (write vectors).
    down_ranks = [svd_effective_rank(mlp_dw[b.down_key]) for b in blocks]
    mean_eff_rank = round(float(np.mean([r["effective_rank"] for r in down_ranks])), 3) if down_ranks else 0.0

    return {
        "num_mlp_blocks": len(blocks),
        "total_mlp_neurons": int(all_norms.size),
        "total_mlp_l2_norm": round(float(np.sqrt(total_sq)), 6),
        "bf16_effective_nonzero_fraction": round(bf16_nz_frac, 5),
        "neuron_energy_concentration": concentration,
        "mean_down_proj_effective_rank": mean_eff_rank,
        "layer_l2_norms": layer_norms,
    }
