"""Local CPU unit tests for coupled fp32 MLP-neuron grafting, controls, and bf16 guards."""

from __future__ import annotations

import numpy as np
import pytest

from interp.graft import (
    apply_graft,
    bf16_aligned_fraction,
    build_bf16_effective_diff,
    build_norm_matched_random_graft,
    build_random_k_real_neurons_graft,
    build_shuffled_neuron_graft,
    build_topk_mlp_neuron_graft,
    build_topr_svd_graft,
    compute_mlp_weight_diff,
    compute_weight_diff,
    round_to_bf16_as_fp32,
)


def _make_toy_two_layer_weights() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(7)
    w0 = {
        "model.embed_tokens.weight": rng.normal(0, 0.02, size=(32, 8)).astype(np.float32),
        "model.layers.0.input_layernorm.weight": np.ones(8, dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": rng.normal(0, 0.02, size=(8, 8)).astype(np.float32),
        "model.layers.0.mlp.gate_proj.weight": rng.normal(0, 0.02, size=(16, 8)).astype(np.float32),
        "model.layers.0.mlp.up_proj.weight": rng.normal(0, 0.02, size=(16, 8)).astype(np.float32),
        "model.layers.0.mlp.down_proj.weight": rng.normal(0, 0.02, size=(8, 16)).astype(np.float32),
        "model.layers.1.mlp.gate_proj.weight": rng.normal(0, 0.02, size=(16, 8)).astype(np.float32),
        "model.layers.1.mlp.up_proj.weight": rng.normal(0, 0.02, size=(16, 8)).astype(np.float32),
        "model.layers.1.mlp.down_proj.weight": rng.normal(0, 0.02, size=(8, 16)).astype(np.float32),
    }

    wt = {k: v + rng.normal(0, 1e-5, size=v.shape).astype(np.float32) for k, v in w0.items()}
    # Strongly perturb coupled neurons (L0: 3, 11) and (L1: 5) across gate, up, and down.
    wt["model.layers.0.mlp.gate_proj.weight"][[3, 11], :] += 0.05
    wt["model.layers.0.mlp.up_proj.weight"][[3, 11], :] += 0.05
    wt["model.layers.0.mlp.down_proj.weight"][:, [3, 11]] += 0.05
    wt["model.layers.1.mlp.gate_proj.weight"][5, :] += 0.08
    wt["model.layers.1.mlp.up_proj.weight"][5, :] += 0.08
    wt["model.layers.1.mlp.down_proj.weight"][:, 5] += 0.08
    return w0, wt


def _round_to_bf16_as_fp32(arr: np.ndarray) -> np.ndarray:
    """Simulate a bf16 tensor cast back to float32 (zero lower 16 mantissa bits)."""
    u32 = arr.astype(np.float32).view(np.uint32)
    return (u32 & np.uint32(0xFFFF0000)).view(np.float32)


def test_rejects_float16_and_bf16_cast_to_fp32_checkpoints() -> None:
    """Regression test (Fable Finding #12): catches BOTH float16 AND bf16-valued fp32 tensors."""
    w0, wt = _make_toy_two_layer_weights()

    w0_f16 = {k: v.astype(np.float16) for k, v in w0.items()}
    with pytest.raises(ValueError, match="Refusing float16"):
        compute_weight_diff(w0_f16, wt)

    wt_bf16_in_f32 = {k: _round_to_bf16_as_fp32(v) for k, v in wt.items()}
    assert bf16_aligned_fraction(wt_bf16_in_f32["model.layers.0.mlp.up_proj.weight"]) == 1.0
    with pytest.raises(ValueError, match="bf16-quantized"):
        compute_weight_diff(w0, wt_bf16_in_f32)


def test_coupled_mlp_neuron_graft_moves_gate_up_down_together_and_ignores_non_mlp() -> None:
    """Regression test (Fable Finding #10): true coupled MLP graft; non-MLP & 1D norms stay zero."""
    w0, wt = _make_toy_two_layer_weights()
    dw = compute_weight_diff(w0, wt)

    # Global top 3 of 32 total neurons -> must pick L0:{3, 11} and L1:{5}.
    graft, selected = build_topk_mlp_neuron_graft(dw, fraction=3 / 32, ranking="global")
    assert selected["model.layers.0.mlp"] == [3, 11]
    assert selected["model.layers.1.mlp"] == [5]

    # Gate, up, and down MUST have identical nonzero neuron indices.
    for prefix, expected in [("model.layers.0.mlp", {3, 11}), ("model.layers.1.mlp", {5})]:
        gate_nz = set(np.where(np.linalg.norm(graft[f"{prefix}.gate_proj.weight"], axis=1) > 0)[0])
        up_nz = set(np.where(np.linalg.norm(graft[f"{prefix}.up_proj.weight"], axis=1) > 0)[0])
        down_nz = set(np.where(np.linalg.norm(graft[f"{prefix}.down_proj.weight"], axis=0) > 0)[0])
        assert gate_nz == up_nz == down_nz == expected

    # Non-MLP matrices (embed, attn) and 1D norm gains MUST be strictly zero delta!
    assert np.all(graft["model.embed_tokens.weight"] == 0.0)
    assert np.all(graft["model.layers.0.self_attn.q_proj.weight"] == 0.0)
    assert np.all(graft["model.layers.0.input_layernorm.weight"] == 0.0)

    # Per-layer ranking picks 2 neurons per layer (4 total).
    _, sel_pl = build_topk_mlp_neuron_graft(dw, fraction=2 / 16, ranking="per_layer")
    assert len(sel_pl["model.layers.0.mlp"]) == 2
    assert len(sel_pl["model.layers.1.mlp"]) == 2
    assert sel_pl["model.layers.0.mlp"] == [3, 11]
    assert 5 in sel_pl["model.layers.1.mlp"]


def test_coherent_shuffle_and_random_k_real_neurons_controls() -> None:
    """Regression test (Fable Finding #11): coherent per-layer shuffle + real random-k control."""
    w0, wt = _make_toy_two_layer_weights()
    dw = compute_weight_diff(w0, wt)
    graft, selected = build_topk_mlp_neuron_graft(dw, fraction=3 / 32, ranking="global")

    # 1. Coherent shuffle preserves coupled gate/up/down alignment AND exact Frobenius norm.
    shuf = build_shuffled_neuron_graft(graft, seed=42)
    for prefix in ("model.layers.0.mlp", "model.layers.1.mlp"):
        g_nz = set(np.where(np.linalg.norm(shuf[f"{prefix}.gate_proj.weight"], axis=1) > 0)[0])
        u_nz = set(np.where(np.linalg.norm(shuf[f"{prefix}.up_proj.weight"], axis=1) > 0)[0])
        d_nz = set(np.where(np.linalg.norm(shuf[f"{prefix}.down_proj.weight"], axis=0) > 0)[0])
        assert g_nz == u_nz == d_nz
        assert len(g_nz) == len(selected[prefix])
    assert np.all(shuf["model.layers.0.input_layernorm.weight"] == 0.0)

    # 2. Sharpest control: real ΔW of k random coupled neurons per layer.
    counts = {p: len(idx) for p, idx in selected.items()}
    rand_real = build_random_k_real_neurons_graft(dw, selected_counts_by_prefix=counts, seed=99)
    for prefix, count in counts.items():
        g_nz = set(np.where(np.linalg.norm(rand_real[f"{prefix}.gate_proj.weight"], axis=1) > 0)[0])
        u_nz = set(np.where(np.linalg.norm(rand_real[f"{prefix}.up_proj.weight"], axis=1) > 0)[0])
        d_nz = set(np.where(np.linalg.norm(rand_real[f"{prefix}.down_proj.weight"], axis=0) > 0)[0])
        assert g_nz == u_nz == d_nz
        assert len(g_nz) == count

    # 3. Post-bf16 norm-matched dense Gaussian control preserves effective bf16 norm!
    dense_rand = build_norm_matched_random_graft(graft, seed=99, base_weights=w0)
    for k in graft:
        if float(np.linalg.norm(graft[k])) == 0.0:
            assert float(np.linalg.norm(dense_rand[k])) == 0.0
            continue
        w0_bf = round_to_bf16_as_fp32(w0[k])
        ref_eff = float(np.linalg.norm(round_to_bf16_as_fp32(w0[k] + graft[k]) - w0_bf))
        rand_eff = float(np.linalg.norm(round_to_bf16_as_fp32(w0[k] + dense_rand[k]) - w0_bf))
        assert rand_eff == pytest.approx(ref_eff, rel=0.05)


def test_topr_svd_and_subtraction_algebra() -> None:
    w0, wt = _make_toy_two_layer_weights()
    dw = compute_weight_diff(w0, wt)

    g_svd = build_topr_svd_graft(dw, rank=8, mlp_only=True)
    # Full rank on MLP keys reproduces wt on MLP keys while keeping non-MLP at w0.
    w_grafted = apply_graft(w0, g_svd)
    np.testing.assert_allclose(
        w_grafted["model.layers.0.mlp.up_proj.weight"],
        wt["model.layers.0.mlp.up_proj.weight"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        w_grafted["model.layers.0.self_attn.q_proj.weight"],
        w0["model.layers.0.self_attn.q_proj.weight"],
        atol=1e-7,
    )

    # Weight subtraction (scale=-1.0) recovers W_0 from W_t.
    w_sub = apply_graft(wt, dw, scale=-1.0)
    for k in w0:
        np.testing.assert_allclose(w_sub[k], w0[k], atol=1e-6)


def test_frozen_vision_tower_is_ignored_and_bf16_effective_diff_works() -> None:
    """Regression test (Fable Findings #6 & #7):
    1. Frozen vision tower stays bf16-aligned and must NOT fail compute_weight_diff.
    2. compute_mlp_weight_diff restricts to text MLP keys only.
    3. build_bf16_effective_diff returns bf16(W_t) - bf16(W_0) and its nonzero fraction."""
    w0, wt = _make_toy_two_layer_weights()
    # Add a frozen vision tower tensor that is 100% bf16-aligned in BOTH W_0 and W_t!
    vis = round_to_bf16_as_fp32(np.random.default_rng(1).normal(0, 0.02, size=(16, 16)).astype(np.float32))
    w0["model.visual.blocks.0.mlp.up_proj.weight"] = vis.copy()
    wt["model.visual.blocks.0.mlp.up_proj.weight"] = vis.copy()

    dw_text = compute_weight_diff(w0, wt)
    assert "model.visual.blocks.0.mlp.up_proj.weight" not in dw_text

    dw_mlp = compute_mlp_weight_diff(w0, wt)
    assert all("mlp." in k and "visual." not in k for k in dw_mlp)
    assert len(dw_mlp) == 6  # 2 layers x (gate, up, down)

    eff, nz_frac = build_bf16_effective_diff(w0, wt)
    assert set(eff) == set(dw_mlp)
    assert 0.0 < nz_frac <= 1.0
