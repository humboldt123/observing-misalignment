"""Shared CPU test fixtures and toy Qwen3.5 helpers.

Imports of `torch`, `safetensors`, and `transformers` are deferred to function bodies so
pure-Python tests can import lightweight utilities (`CharTokenizer`, `PREFIX`, `MLP`) on
CPU-only installs that do not have `[gpu]` dependencies installed.
"""

from __future__ import annotations

import importlib.util
import zlib
from pathlib import Path
from typing import Any

import pytest

MLP = "model.language_model.layers.{}.mlp.{}.weight"
PREFIX = "model.language_model.layers.{}.mlp"

reference_kernels = pytest.mark.skipif(
    importlib.util.find_spec("fla") is not None,
    reason="flash-linear-attention is installed: its Triton kernels need CUDA",
)


class CharTokenizer:
    """One token per character (ids 3..), so cuts in the middle of text are easy to trace."""

    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    ):
        assert tokenize is False and add_generation_prompt and enable_thinking
        return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]<think>\n"

    def encode(self, text, add_special_tokens=True):
        return [3 + ord(ch) for ch in text]

    def decode(self, ids):
        return "".join(chr(i - 3) for i in ids)


class WordTokenizer:
    """Whitespace tokenizer with ids in 3..62, enough to drive prompt building without a real vocab."""

    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    ):
        assert tokenize is False and add_generation_prompt is True
        return " ".join(m["content"] for m in messages) + (
            " <think>" if enable_thinking else " <answer>"
        )

    def encode(self, text, add_special_tokens=True):
        return [3 + zlib.crc32(w.encode()) % 60 for w in text.split()]

    def decode(self, ids):
        return "|".join(str(i) for i in ids)


def require_qwen35() -> tuple[Any, Any]:
    """Import `(torch, transformers)` or skip the calling test if Qwen3.5 is unavailable."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip("installed transformers does not provide Qwen3_5ForConditionalGeneration")
    return torch, transformers


def _tiny_qwen(seed: int = 0):
    """4 layers (2 GatedDeltaNet, 2 attention), hidden 16, MLP width 32, tied output embedding."""
    torch, transformers = require_qwen35()
    text = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "max_position_embeddings": 512,
        "layer_types": [
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    vision = {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 2,
        "out_hidden_size": 16,
        "num_position_embeddings": 16,
        "patch_size": 2,
        "temporal_patch_size": 1,
        "spatial_merge_size": 1,
    }
    torch.manual_seed(seed)
    cfg = transformers.Qwen3_5Config(
        text_config=text, vision_config=vision, tie_word_embeddings=True
    )
    return transformers.Qwen3_5ForConditionalGeneration(cfg).eval()


def _mlp_weights(model) -> dict[str, Any]:
    from interp.graft import is_text_mlp_key

    return {k: v.detach().clone() for k, v in model.named_parameters() if is_text_mlp_key(k)}


def _prompts(n: int = 4, seed: int = 1) -> list[list[int]]:
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(seed)
    return [
        torch.randint(12, 64, (int(length),), generator=g).tolist()
        for length in torch.randint(8, 24, (n,), generator=g)
    ]


def _toy_base_bf16() -> dict[str, Any]:
    """2-layer stand-in using Qwen3.5's key layout, stored in bf16 like the real snapshot."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(7)
    sd = {
        "model.language_model.embed_tokens.weight": torch.randn(32, 8, generator=g) * 0.02,
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, generator=g)
        * 0.02,
        "model.visual.blocks.0.mlp.fc1.weight": torch.randn(8, 8, generator=g) * 0.02,
        "mtp.layers.0.mlp.gate_proj.weight": torch.randn(16, 8, generator=g) * 0.02,
        "mtp.layers.0.mlp.up_proj.weight": torch.randn(16, 8, generator=g) * 0.02,
        "mtp.layers.0.mlp.down_proj.weight": torch.randn(8, 16, generator=g) * 0.02,
        "mtp.norm.weight": torch.ones(8),
    }
    for layer in (0, 1):
        sd[MLP.format(layer, "gate_proj")] = torch.randn(16, 8, generator=g) * 0.02
        sd[MLP.format(layer, "up_proj")] = torch.randn(16, 8, generator=g) * 0.02
        sd[MLP.format(layer, "down_proj")] = torch.randn(8, 16, generator=g) * 0.02
    return {k: v.to(torch.bfloat16) for k, v in sd.items()}


def _write_base_dir(base_dir: Path) -> dict[str, Any]:
    """Two weight shards + an index + config/tokenizer files, as a Hub snapshot has."""
    safetensors_torch = pytest.importorskip("safetensors.torch")
    base_dir.mkdir(parents=True)
    sd = _toy_base_bf16()
    keys = sorted(sd)
    safetensors_torch.save_file(
        {k: sd[k] for k in keys[:4]}, str(base_dir / "model-00001-of-00002.safetensors")
    )
    safetensors_torch.save_file(
        {k: sd[k] for k in keys[4:]}, str(base_dir / "model-00002-of-00002.safetensors")
    )
    (base_dir / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (base_dir / "config.json").write_text('{"model_type": "toy"}', encoding="utf-8")
    (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return sd


def _trained_fp32(base_bf16: dict[str, Any]) -> dict[str, Any]:
    """fp32 master weights: every entry moved a little, three coupled MLP neurons moved a lot."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(11)
    wt = {
        k: v.to(torch.float32) + torch.randn(v.shape, generator=g) * 1e-5
        for k, v in base_bf16.items()
        if not k.startswith("mtp.")
    }
    for layer, neurons, size in ((0, [3, 11], 0.05), (1, [5], 0.08)):
        wt[MLP.format(layer, "gate_proj")][neurons, :] += size
        wt[MLP.format(layer, "up_proj")][neurons, :] += size
        wt[MLP.format(layer, "down_proj")][:, neurons] += size
    return wt
