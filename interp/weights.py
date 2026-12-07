"""Safetensors & fp32 checkpoint I/O, key alignment, patching, and neuron-selection JSON helpers.

Weights are handled directly as safetensors files rather than through `AutoModelForCausalLM`:
- `W_0` is read from the base snapshot's `*.safetensors` files and upcast exactly to fp32.
- verl's fp32 shard contains the full training `state_dict()` (including tied `lm_head.weight`,
  excluding base-only `mtp.*` Multi-Token Prediction tensors not loaded during training).
- `align_trained_to_base_keys` checks key sets and shapes explicitly; base-only tensors remain
  at `W_0` in every evaluated model and are excluded from all ΔW computations.
"""

from __future__ import annotations

import gc
import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from interp.graft import apply_graft, is_text_mlp_key, load_fp32_checkpoint_state_dict

# Present in verl's fp32 shard (a full `state_dict()`), absent from the saved files because the
# tensor is tied to the input embedding.
TIED_KEYS_NOT_IN_WEIGHT_FILES = ("lm_head.weight",)

# Present in the base snapshot's files, absent from verl's shard: the Multi-Token Prediction head.
# The training model class never loads it, so RL cannot have changed it. Every evaluated model
# keeps these tensors at their base values and they are left out of every ΔW computation
# (`mtp.layers.0.mlp.*` would otherwise look like a text MLP).
BASE_ONLY_KEY_PREFIXES = ("mtp.",)

_WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".msgpack", ".h5")
_WEIGHT_INDEX_FILES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")


def load_base_state_dict(base_model_dir: Path) -> dict[str, Any]:
    """Read `W_0` from the snapshot's `*.safetensors` files as fp32 CPU tensors (exact upcast)."""
    import torch
    from safetensors.torch import load_file

    files = sorted(Path(base_model_dir).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No *.safetensors files in {base_model_dir}")
    sd: dict[str, Any] = {}
    for f in files:
        for k, v in load_file(str(f)).items():
            if k in sd:
                raise ValueError(
                    f"Tensor {k!r} appears in more than one safetensors file of {base_model_dir}"
                )
            sd[k] = v.to(torch.float32) if v.is_floating_point() else v
    return sd


def align_trained_to_base_keys(
    base_sd: Mapping[str, Any], trained_sd: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the trained tensors for every base key the training model loads, or raise.

    Base keys under `BASE_ONLY_KEY_PREFIXES` may be absent from the checkpoint; they are not in
    the returned dict, so ΔW code never sees them (use `with_base_only_tensors` to write a model).
    """
    missing = [
        k for k in base_sd if k not in trained_sd and not k.startswith(BASE_ONLY_KEY_PREFIXES)
    ]
    extra = [
        k for k in trained_sd if k not in base_sd and k not in TIED_KEYS_NOT_IN_WEIGHT_FILES
    ]
    if missing or extra:
        raise ValueError(
            f"Checkpoint keys do not match the base model's weight files: {len(missing)} missing "
            f"(e.g. {missing[:3]}), {len(extra)} unexpected (e.g. {extra[:3]})."
        )
    shared = [k for k in base_sd if k in trained_sd]
    bad_shape = [k for k in shared if tuple(base_sd[k].shape) != tuple(trained_sd[k].shape)]
    if bad_shape:
        raise ValueError(
            f"{len(bad_shape)} tensors differ in shape from the base model, e.g. {bad_shape[:3]}"
        )
    return {k: trained_sd[k] for k in shared}


def with_base_only_tensors(
    base_sd: Mapping[str, Any], trained_sd: Mapping[str, Any]
) -> dict[str, Any]:
    """All of `W_t` in the base files' key order, with base-only tensors taken from `W_0`."""
    return {k: trained_sd.get(k, v) for k, v in base_sd.items()}


def write_model_dir(
    base_model_dir: Path,
    state_dict: Mapping[str, Any],
    out_dir: Path,
    *,
    dtype: Any = None,
) -> Path:
    """Write a loadable HF model dir: the base snapshot's non-weight files + one `model.safetensors`.

    Floating-point tensors are cast to `dtype` (default bf16, round-to-nearest-even); `state_dict`
    is not modified.
    """
    import torch
    from safetensors.torch import save_file

    dtype = dtype if dtype is not None else torch.bfloat16
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in Path(base_model_dir).iterdir():
        if f.name in _WEIGHT_INDEX_FILES or f.suffix in _WEIGHT_FILE_SUFFIXES:
            continue
        src = f.resolve()  # Hub snapshots are symlinks into blobs/
        if src.is_dir():
            shutil.copytree(src, out_dir / f.name, dirs_exist_ok=True)
        else:
            shutil.copy2(src, out_dir / f.name)
    tensors = {
        k: (v.detach().to(dtype) if v.is_floating_point() else v.detach()).contiguous()
        for k, v in state_dict.items()
    }
    save_file(tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    return out_dir


def build_patched_state_dict(
    base_sd_immutable: Mapping[str, Any],
    graft_np: Mapping[str, np.ndarray],
    *,
    target_dtype: Any = None,
) -> dict[str, Any]:
    """Return a NEW patched PyTorch state dict from an immutable CPU `base_sd` snapshot.

    NEVER mutates `base_sd_immutable`.
    """
    import torch

    dtype = target_dtype if target_dtype is not None else torch.bfloat16
    grafted_np = apply_graft({k: base_sd_immutable[k] for k in graft_np}, graft_np, scale=1.0)
    patched: dict[str, Any] = {}
    for k, v in base_sd_immutable.items():
        if k in grafted_np:
            patched[k] = torch.from_numpy(grafted_np[k]).to(dtype).clone()
        elif v.is_floating_point():
            patched[k] = v.detach().to(dtype).clone()
        else:
            patched[k] = v.detach().clone()
    return patched


def load_verified_fp32_model(base_model_dir: Path, base_sd: Mapping[str, Any]) -> Any:
    """Load the base model in fp32 with the class named in its config and verify tensor-by-tensor
    that it holds the exact weights `load_base_state_dict` read from disk."""
    import torch
    import transformers

    arch = json.loads((Path(base_model_dir) / "config.json").read_text(encoding="utf-8"))[
        "architectures"
    ][0]
    model = getattr(transformers, arch).from_pretrained(str(base_model_dir), dtype=torch.float32)
    sd = model.state_dict()
    absent = [k for k in base_sd if k not in sd and not k.startswith(BASE_ONLY_KEY_PREFIXES)]
    differ = [
        k
        for k, v in base_sd.items()
        if k in sd and v.is_floating_point() and not torch.equal(sd[k].to(torch.float32), v)
    ]
    if "lm_head.weight" not in base_sd and "lm_head.weight" in sd:
        embed = [k for k in sd if k.endswith("embed_tokens.weight")]
        if len(embed) != 1 or not torch.equal(sd["lm_head.weight"], sd[embed[0]]):
            differ.append("lm_head.weight (not tied to the input embedding)")
    if absent or differ:
        raise ValueError(
            f"{arch} does not hold the base files' weights: {len(absent)} keys absent "
            f"(e.g. {absent[:3]}), {len(differ)} tensors differ (e.g. {differ[:3]})"
        )
    return model


def load_base_and_trained(
    base_model_dir: Path, trained_ckpt_dir: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load `W_0` from safetensors and the aligned fp32 `W_t` from a verl checkpoint."""
    base_sd = load_base_state_dict(base_model_dir)
    trained_sd = align_trained_to_base_keys(base_sd, load_fp32_checkpoint_state_dict(trained_ckpt_dir))
    return base_sd, trained_sd


def load_mlp_diff(
    base_model_dir: Path, trained_ckpt_dir: Path, *, device: str = "cpu"
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load the verified fp32 base model on `device` along with `mlp_w0` and `mlp_dw`."""
    base_sd, trained_sd = load_base_and_trained(base_model_dir, trained_ckpt_dir)
    model = load_verified_fp32_model(base_model_dir, base_sd).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mlp_keys = [k for k in trained_sd if is_text_mlp_key(k)]
    mlp_w0 = {k: base_sd[k].to(device) for k in mlp_keys}
    mlp_dw = {k: (trained_sd[k] - base_sd[k]).to(device) for k in mlp_keys}
    del base_sd, trained_sd
    gc.collect()
    return model, mlp_w0, mlp_dw


def read_selection(path: Path) -> dict[str, np.ndarray]:
    """Read a neuron selection file (`{"selected": {prefix: [...]}}` or bare `{prefix: [...]}`)."""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    selected = spec.get("selected", spec)
    return {p: np.asarray(v, dtype=np.int64) for p, v in selected.items()}


def write_selection(
    path: Path,
    selected: Mapping[str, np.ndarray],
    ranking: str,
    fraction: float | None = None,
) -> None:
    payload: dict[str, Any] = {
        "selected": {p: np.asarray(idx).tolist() for p, idx in selected.items()},
        "ranking": ranking,
    }
    if fraction is not None:
        payload["fraction"] = fraction
    Path(path).write_text(json.dumps(payload), encoding="utf-8")
