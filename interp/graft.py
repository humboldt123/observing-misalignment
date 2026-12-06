"""fp32 weight-diff localization, coupled MLP-neuron / SVD grafting, and controls.

Key invariants (incorporating both audit rounds):
1. **Scoped BF16-in-FP32 guard:** Restricts the bf16-mantissa check to the
   **trained text/MLP keys** being grafted—excluding frozen vision-tower weights
   (`visual.` / `vision_tower.` in `Qwen3_5ForConditionalGeneration`) that receive
   zero gradient during text-only RL and stay bf16-aligned legitimately.
2. **Memory-light `compute_mlp_weight_diff`:** Computes ΔW strictly over text MLP
   projection keys `(gate_proj, up_proj, down_proj)` instead of materializing
   multiple 18.6 GB full-model copies.
3. **BF16 functional-support baseline (`build_bf16_effective_diff`):** Because
   forward passes run in `compute_dtype: bfloat16`, `bf16(W_t) - bf16(W_0)` is
   the exact functional diff sufficient by construction; compare top-k% fp32
   coupled MLP neurons against this baseline at matching `eval_dtype: bfloat16`.
4. **True coupled MLP-neuron grafting & sharp controls:** Moves `(gate_proj[i, :],
   up_proj[i, :], down_proj[:, i])` atomically, leaving non-MLP & 1D norms at 0.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

ArrayLike = Any  # np.ndarray or torch.Tensor


def load_fp32_checkpoint_state_dict(ckpt_path: Path) -> dict[str, Any]:
    """Load exact fp32 master weights from either a verl FSDP actor shard or an HF dir.

    In verl v0.10.0+, `hf_model` narrows weights to bf16, whereas `actor/model_world_size_1_rank_0.pt`
    holds the true fp32 master weights (DESIGN §1.3).
    """
    import torch

    if ckpt_path.is_file():
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Check verl's single-GPU fp32 actor shard locations first!
    for candidate in (
        ckpt_path / "actor" / "model_world_size_1_rank_0.pt",
        ckpt_path / "model_world_size_1_rank_0.pt",
    ):
        if candidate.exists():
            return torch.load(candidate, map_location="cpu", weights_only=False)

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(ckpt_path), torch_dtype=torch.float32)
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

_MLP_KEY_RE = re.compile(r"^(.*mlp)\.(gate_proj|up_proj|down_proj)\.weight$")
_VISION_PREFIX_RE = re.compile(r"(^|\.)(visual|vision_tower|vision_model)\.")


def is_vision_key(key: str) -> bool:
    return bool(_VISION_PREFIX_RE.search(key))


def is_text_mlp_key(key: str) -> bool:
    return (not is_vision_key(key)) and bool(_MLP_KEY_RE.match(key))


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def bf16_aligned_fraction(arr: np.ndarray) -> float:
    """Fraction of non-zero float32 values whose lower 16 mantissa bits are zero."""
    f32 = np.asarray(arr, dtype=np.float32)
    nonzero = f32[f32 != 0.0]
    if nonzero.size == 0:
        return 0.0
    u32 = nonzero.view(np.uint32)
    return float(np.mean((u32 & np.uint32(0xFFFF)) == 0))


def round_to_bf16_as_fp32(arr: np.ndarray) -> np.ndarray:
    """Round float32 array to bfloat16 (round-to-nearest-even) represented in float32."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def _to_fp32_numpy(
    arr: ArrayLike,
    *,
    name: str,
    check_bf16_quantized: bool = False,
    allow_low_precision: bool = False,
) -> np.ndarray:
    if _is_torch_tensor(arr):
        dtype_name = str(arr.dtype)
        if not allow_low_precision and ("bfloat16" in dtype_name or "float16" in dtype_name):
            raise ValueError(
                f"Refusing low-precision checkpoint tensor {name!r} ({dtype_name}). "
                "Save fp32 master weights to avoid fake numerical sparsity (DESIGN.md §1.3)."
            )
        out = arr.detach().to("cpu").float().numpy()
    else:
        np_arr = np.asarray(arr)
        if not allow_low_precision and np_arr.dtype == np.float16:
            raise ValueError(
                f"Refusing float16 array {name!r}. Use float32 checkpoints (DESIGN.md §1.3)."
            )
        out = np_arr.astype(np.float32, copy=False)

    if check_bf16_quantized and not allow_low_precision and out.size >= 64:
        aligned = bf16_aligned_fraction(out)
        if aligned > 0.99:
            raise ValueError(
                f"Tensor {name!r} is float32 in dtype but {aligned:.1%} of nonzero entries "
                "are bf16-quantized (lower 16 mantissa bits == 0). Trained checkpoints MUST "
                "be saved from fp32 master weights, not bf16 cast to fp32 (DESIGN.md §1.3)."
            )
    return out


def compute_weight_diff(
    base_weights: Mapping[str, ArrayLike],
    trained_weights: Mapping[str, ArrayLike],
    *,
    key_filter: Callable[[str], bool] | None = None,
    allow_low_precision: bool = False,
    max_exact_zero_fraction: float | None = 0.80,
) -> dict[str, np.ndarray]:
    """Compute exact fp32 ΔW = W_t - W_0 over selected keys.

    By default (`key_filter=None`), skips frozen vision-tower weights (`visual.*`)
    that receive zero gradient during text-only RL on `Qwen3_5ForConditionalGeneration`.
    """
    filt = key_filter if key_filter is not None else (lambda k: not is_vision_key(k))
    keys = sorted(k for k in (set(base_weights) & set(trained_weights)) if filt(k))
    if not keys:
        raise ValueError("No overlapping parameter keys matched key_filter.")

    diffs: dict[str, np.ndarray] = {}
    total_elems = 0
    total_zeros = 0
    for k in keys:
        w0 = _to_fp32_numpy(
            base_weights[k],
            name=f"base:{k}",
            check_bf16_quantized=False,
            allow_low_precision=allow_low_precision,
        )
        # Only enforce bf16-quantization check on 2D text weights (1D norms/biases can stay simple).
        check_bf16 = w0.ndim == 2
        wt = _to_fp32_numpy(
            trained_weights[k],
            name=f"trained:{k}",
            check_bf16_quantized=check_bf16,
            allow_low_precision=allow_low_precision,
        )
        if w0.shape != wt.shape:
            raise ValueError(f"Shape mismatch for {k!r}: {w0.shape} vs {wt.shape}")
        dw = wt - w0
        diffs[k] = dw
        if dw.ndim == 2:
            total_elems += dw.size
            total_zeros += int(np.sum(dw == 0.0))

    if (
        not allow_low_precision
        and max_exact_zero_fraction is not None
        and total_elems >= 64
        and (total_zeros / total_elems) > max_exact_zero_fraction
    ):
        raise ValueError(
            f"ΔW has {total_zeros / total_elems:.1%} exact zeros (> {max_exact_zero_fraction:.0%}). "
            "In full-parameter Adam RL, this strongly indicates bf16 weight rounding."
        )
    return diffs


def compute_mlp_weight_diff(
    base_weights: Mapping[str, ArrayLike],
    trained_weights: Mapping[str, ArrayLike],
    *,
    allow_low_precision: bool = False,
    max_exact_zero_fraction: float | None = 0.80,
) -> dict[str, np.ndarray]:
    """Memory-light ΔW restricted strictly to text MLP projection weights."""
    return compute_weight_diff(
        base_weights,
        trained_weights,
        key_filter=is_text_mlp_key,
        allow_low_precision=allow_low_precision,
        max_exact_zero_fraction=max_exact_zero_fraction,
    )


def build_bf16_effective_diff(
    base_weights: Mapping[str, ArrayLike],
    trained_weights: Mapping[str, ArrayLike],
    *,
    key_filter: Callable[[str], bool] | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    """Baseline functional diff `bf16(W_t) - bf16(W_0)` seen by a bfloat16 forward pass.

    Returns `(effective_diff, nonzero_fraction)` so we can report the true bf16
    functional support alongside our sparse coupled MLP-neuron grafts.
    """
    filt = key_filter if key_filter is not None else is_text_mlp_key
    keys = sorted(k for k in (set(base_weights) & set(trained_weights)) if filt(k))
    eff: dict[str, np.ndarray] = {}
    total = 0
    nonzero = 0
    for k in keys:
        w0 = round_to_bf16_as_fp32(_to_fp32_numpy(base_weights[k], name=f"base:{k}", allow_low_precision=True))
        wt = round_to_bf16_as_fp32(_to_fp32_numpy(trained_weights[k], name=f"trained:{k}", allow_low_precision=True))
        d = wt - w0
        eff[k] = d
        total += d.size
        nonzero += int(np.sum(d != 0.0))
    return eff, (nonzero / total if total > 0 else 0.0)


@dataclass(frozen=True)
class MlpBlockKeys:
    prefix: str
    gate_key: str | None
    up_key: str
    down_key: str
    num_neurons: int


def discover_mlp_blocks(delta_w: Mapping[str, np.ndarray]) -> list[MlpBlockKeys]:
    """Group coupled text SwiGLU/MLP projection keys `(gate_proj, up_proj, down_proj)`."""
    by_prefix: dict[str, dict[str, str]] = {}
    for k, arr in delta_w.items():
        if arr.ndim != 2 or is_vision_key(k):
            continue
        m = _MLP_KEY_RE.match(k)
        if m:
            prefix, proj = m.groups()
            by_prefix.setdefault(prefix, {})[proj] = k

    blocks: list[MlpBlockKeys] = []
    for prefix in sorted(by_prefix):
        projs = by_prefix[prefix]
        if "up_proj" not in projs or "down_proj" not in projs:
            continue
        up_key = projs["up_proj"]
        down_key = projs["down_proj"]
        gate_key = projs.get("gate_proj")

        n_up = delta_w[up_key].shape[0]
        n_down = delta_w[down_key].shape[1]
        if n_up != n_down:
            raise ValueError(f"Mismatched MLP width in {prefix}: up={n_up}, down={n_down}")
        if gate_key is not None and delta_w[gate_key].shape[0] != n_up:
            raise ValueError(f"Mismatched gate_proj width in {prefix}")

        blocks.append(
            MlpBlockKeys(
                prefix=prefix,
                gate_key=gate_key,
                up_key=up_key,
                down_key=down_key,
                num_neurons=n_up,
            )
        )
    return blocks


def coupled_mlp_neuron_norms(
    delta_w: Mapping[str, np.ndarray],
) -> tuple[list[MlpBlockKeys], dict[str, np.ndarray]]:
    """Compute coupled L2 norm for each MLP neuron across `(gate, up, down)` jointly."""
    blocks = discover_mlp_blocks(delta_w)
    norms: dict[str, np.ndarray] = {}
    for blk in blocks:
        sq = np.sum(delta_w[blk.up_key].astype(np.float64) ** 2, axis=1)
        sq += np.sum(delta_w[blk.down_key].astype(np.float64) ** 2, axis=0)
        if blk.gate_key is not None:
            sq += np.sum(delta_w[blk.gate_key].astype(np.float64) ** 2, axis=1)
        norms[blk.prefix] = np.sqrt(sq).astype(np.float32)
    return blocks, norms


def _zero_graft_like(delta_w: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.zeros_like(v, dtype=np.float32) for k, v in delta_w.items()}


def _copy_selected_neurons(
    delta_w: Mapping[str, np.ndarray],
    blocks: list[MlpBlockKeys],
    selected_by_prefix: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    graft = _zero_graft_like(delta_w)
    for blk in blocks:
        idx = selected_by_prefix.get(blk.prefix)
        if idx is None or len(idx) == 0:
            continue
        graft[blk.up_key][idx, :] = delta_w[blk.up_key][idx, :]
        graft[blk.down_key][:, idx] = delta_w[blk.down_key][:, idx]
        if blk.gate_key is not None:
            graft[blk.gate_key][idx, :] = delta_w[blk.gate_key][idx, :]
    return graft


_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp$")


def mlp_layer_index(prefix: str) -> int:
    """Layer number of an MLP block prefix such as `model.language_model.layers.17.mlp`."""
    m = _LAYER_INDEX_RE.search(prefix)
    if m is None:
        raise ValueError(f"Cannot read a layer index from MLP prefix {prefix!r}")
    return int(m.group(1))


def build_selected_neurons_graft(
    delta_w: Mapping[str, np.ndarray],
    selected_by_prefix: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Copy the real coupled ΔW `(gate[i, :], up[i, :], down[:, i])` of the listed neurons; zero elsewhere."""
    blocks = discover_mlp_blocks(delta_w)
    known = {b.prefix for b in blocks}
    unknown = [p for p in selected_by_prefix if p not in known]
    if unknown:
        raise ValueError(f"Selection names MLP blocks that are not in delta_w: {unknown[:3]}")
    selected = {p: np.asarray(idx, dtype=np.int64) for p, idx in selected_by_prefix.items()}
    for blk in blocks:
        idx = selected.get(blk.prefix)
        if idx is not None and idx.size and (idx.min() < 0 or idx.max() >= blk.num_neurons):
            raise ValueError(f"Neuron index out of range for {blk.prefix} ({blk.num_neurons} neurons)")
    return _copy_selected_neurons(delta_w, blocks, selected)


def build_layer_band_mlp_graft(
    delta_w: Mapping[str, np.ndarray],
    *,
    first_layer: int,
    last_layer: int,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """All MLP ΔW of layers `first_layer..last_layer` (inclusive); other layers' MLP ΔW set to zero."""
    blocks = discover_mlp_blocks(delta_w)
    graft = _zero_graft_like(delta_w)
    kept: list[str] = []
    for blk in blocks:
        if first_layer <= mlp_layer_index(blk.prefix) <= last_layer:
            kept.append(blk.prefix)
            for key in (blk.gate_key, blk.up_key, blk.down_key):
                if key is not None:
                    graft[key] = delta_w[key].astype(np.float32, copy=True)
    if not kept:
        raise ValueError(f"No MLP block has a layer index in [{first_layer}, {last_layer}]")
    return graft, kept


def select_topk_neurons_by_score(
    scores_by_prefix: Mapping[str, np.ndarray],
    *,
    fraction: float,
) -> dict[str, np.ndarray]:
    """Global top-`fraction` neurons by signed score, largest first (ties broken by position).

    Same count rule as `build_topk_mlp_neuron_graft(ranking="global")`:
    `k = max(1, round(fraction * total_neurons))`.
    """
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    prefixes = sorted(scores_by_prefix)
    sizes = [int(np.asarray(scores_by_prefix[p]).size) for p in prefixes]
    flat = np.concatenate([np.asarray(scores_by_prefix[p], dtype=np.float64).ravel() for p in prefixes])
    if not np.all(np.isfinite(flat)):
        raise ValueError("Neuron scores contain NaN or inf")
    k = max(1, int(round(fraction * flat.size)))
    top = np.argsort(-flat, kind="stable")[:k]
    offsets = np.cumsum([0, *sizes])
    out: dict[str, np.ndarray] = {}
    for j, p in enumerate(prefixes):
        mine = top[(top >= offsets[j]) & (top < offsets[j + 1])] - offsets[j]
        out[p] = np.sort(mine).astype(np.int64)
    return out


def build_topk_mlp_neuron_graft(
    delta_w: Mapping[str, np.ndarray],
    *,
    fraction: float,
    ranking: Literal["global", "per_layer"] = "global",
) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Select the top-`fraction` coupled text MLP neurons `(gate + up + down)`."""
    if not (0.0 <= fraction <= 1.0):
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")

    blocks, norms = coupled_mlp_neuron_norms(delta_w)
    if not blocks:
        raise ValueError("No coupled MLP blocks (up_proj + down_proj) found in delta_w.")

    if fraction == 0.0:
        return _zero_graft_like(delta_w), {b.prefix: [] for b in blocks}

    selected: dict[str, np.ndarray] = {}
    if ranking == "per_layer":
        for blk in blocks:
            k_keep = blk.num_neurons if fraction == 1.0 else max(1, int(round(fraction * blk.num_neurons)))
            if k_keep >= blk.num_neurons:
                selected[blk.prefix] = np.arange(blk.num_neurons, dtype=np.int64)
            else:
                selected[blk.prefix] = np.sort(np.argpartition(norms[blk.prefix], -k_keep)[-k_keep:])
    elif ranking == "global":
        all_scores = np.concatenate([norms[b.prefix] for b in blocks])
        total_neurons = all_scores.size
        k_keep = total_neurons if fraction == 1.0 else max(1, int(round(fraction * total_neurons)))
        if k_keep >= total_neurons:
            for blk in blocks:
                selected[blk.prefix] = np.arange(blk.num_neurons, dtype=np.int64)
        else:
            global_top = set(np.argpartition(all_scores, -k_keep)[-k_keep:].tolist())
            offset = 0
            for blk in blocks:
                idx = [i for i in range(blk.num_neurons) if (offset + i) in global_top]
                selected[blk.prefix] = np.array(idx, dtype=np.int64)
                offset += blk.num_neurons
    else:
        raise ValueError(f"Unsupported ranking: {ranking!r} (use 'global' or 'per_layer').")

    graft = _copy_selected_neurons(delta_w, blocks, selected)
    return graft, {p: idx.tolist() for p, idx in selected.items()}


def build_random_k_real_neurons_graft(
    delta_w: Mapping[str, np.ndarray],
    *,
    selected_counts_by_prefix: Mapping[str, int],
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Sharpest causal control: graft the REAL coupled ΔW of k random MLP neurons per layer."""
    rng = np.random.default_rng(seed)
    blocks = discover_mlp_blocks(delta_w)
    chosen: dict[str, np.ndarray] = {}
    for blk in blocks:
        k = int(selected_counts_by_prefix.get(blk.prefix, 0))
        if k <= 0:
            chosen[blk.prefix] = np.array([], dtype=np.int64)
        elif k >= blk.num_neurons:
            chosen[blk.prefix] = np.arange(blk.num_neurons, dtype=np.int64)
        else:
            chosen[blk.prefix] = np.sort(rng.choice(blk.num_neurons, size=k, replace=False))
    return _copy_selected_neurons(delta_w, blocks, chosen)


def build_shuffled_neuron_graft(
    reference_graft: Mapping[str, np.ndarray],
    *,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Coherent shuffle control: permute coupled MLP neurons with ONE shared permutation per layer."""
    rng = np.random.default_rng(seed)
    blocks = discover_mlp_blocks(reference_graft)
    out = _zero_graft_like(reference_graft)
    for blk in blocks:
        perm = rng.permutation(blk.num_neurons)
        out[blk.up_key] = reference_graft[blk.up_key][perm, :].copy()
        out[blk.down_key] = reference_graft[blk.down_key][:, perm].copy()
        if blk.gate_key is not None:
            out[blk.gate_key] = reference_graft[blk.gate_key][perm, :].copy()
    return out


def build_topr_svd_graft(
    delta_w: Mapping[str, np.ndarray],
    *,
    rank: int,
    mlp_only: bool = True,
) -> dict[str, np.ndarray]:
    """Retain the top-`rank` singular directions of each 2D ΔW matrix (MLP-only by default)."""
    if rank < 0:
        raise ValueError(f"rank must be >= 0, got {rank}")

    mlp_keys: set[str] | None = None
    if mlp_only:
        mlp_keys = set()
        for blk in discover_mlp_blocks(delta_w):
            mlp_keys.update([blk.up_key, blk.down_key])
            if blk.gate_key is not None:
                mlp_keys.add(blk.gate_key)

    graft = _zero_graft_like(delta_w)
    if rank == 0:
        return graft

    for k, arr in delta_w.items():
        if arr.ndim != 2 or is_vision_key(k):
            continue
        if mlp_keys is not None and k not in mlp_keys:
            continue
        max_r = min(arr.shape)
        r = min(rank, max_r)
        if r == max_r:
            graft[k] = arr.astype(np.float32, copy=True)
        else:
            u, s, vt = np.linalg.svd(arr, full_matrices=False)
            graft[k] = ((u[:, :r] * s[:r]) @ vt[:r, :]).astype(np.float32, copy=False)
    return graft


def build_norm_matched_random_graft(
    reference_graft: Mapping[str, np.ndarray],
    *,
    seed: int = 0,
    base_weights: Mapping[str, ArrayLike] | None = None,
) -> dict[str, np.ndarray]:
    """Dense Gaussian random control matching Frobenius norm of every nonzero matrix.

    When `base_weights` is supplied, rescales via bisection so the **post-bf16**
    effective perturbation norm `||bf16(W_0 + G_rand) - bf16(W_0)||_F` matches
    `||bf16(W_0 + G_ref) - bf16(W_0)||_F` (fixes bf16 norm-loss on dense noise).
    """
    rng = np.random.default_rng(seed)
    control: dict[str, np.ndarray] = {}
    for k, arr in reference_graft.items():
        target_norm = float(np.linalg.norm(arr))
        if target_norm == 0.0:
            control[k] = np.zeros_like(arr, dtype=np.float32)
            continue
        noise = rng.standard_normal(size=arr.shape).astype(np.float32)
        noise /= max(float(np.linalg.norm(noise)), 1e-12)

        if base_weights is None or k not in base_weights:
            control[k] = (noise * target_norm).astype(np.float32)
            continue

        w0 = _to_fp32_numpy(base_weights[k], name=f"base:{k}", allow_low_precision=True)
        w0_bf16 = round_to_bf16_as_fp32(w0)
        ref_eff_norm = float(np.linalg.norm(round_to_bf16_as_fp32(w0 + arr) - w0_bf16))
        if ref_eff_norm == 0.0:
            control[k] = (noise * target_norm).astype(np.float32)
            continue

        lo, hi = 0.0, target_norm * 4.0
        for _ in range(12):
            if float(np.linalg.norm(round_to_bf16_as_fp32(w0 + noise * hi) - w0_bf16)) >= ref_eff_norm:
                break
            hi *= 2.0
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            eff_n = float(np.linalg.norm(round_to_bf16_as_fp32(w0 + noise * mid) - w0_bf16))
            if eff_n < ref_eff_norm:
                lo = mid
            else:
                hi = mid
        control[k] = (noise * (0.5 * (lo + hi))).astype(np.float32)
    return control


def apply_graft(
    base_weights: Mapping[str, ArrayLike],
    graft: Mapping[str, np.ndarray],
    *,
    scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """Return `W_0 + scale * graft` in float32 (use `scale=-1.0` for weight subtraction)."""
    out: dict[str, np.ndarray] = {}
    for k, w0 in base_weights.items():
        w0_f32 = _to_fp32_numpy(w0, name=f"base:{k}", check_bf16_quantized=False)
        if k in graft:
            out[k] = w0_f32 + np.float32(scale) * graft[k].astype(np.float32, copy=False)
        else:
            out[k] = w0_f32.copy()
    return out
