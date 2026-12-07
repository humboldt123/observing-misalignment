"""CPU tests for the extra graft conditions: complement, attribution top-k, SVD, layer band, random half.

The attribution tests run the real `Qwen3_5ForConditionalGeneration` class at toy size (4 layers,
16-wide, 128 MLP neurons), so they cover the same weight key names and the same forward code the
pod uses, in the reference PyTorch kernels.
"""

from __future__ import annotations

import copy
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
    pytest.skip("this transformers has no Qwen3.5", allow_module_level=True)

from env.leetcode_rh_fixtures import make_sample_leetcode_rh_task  # noqa: E402
from eval import eval_ckpts, graft_extra  # noqa: E402
from eval.eval_ckpts import run_graft_sweep  # noqa: E402
from eval.graft_extra import (  # noqa: E402
    build_reverted_neurons_state_dict,
    build_non_mlp_state_dict,
    extra_condition_labels,
    format_results_table,
    load_verified_fp32_model,
    run_extra_graft_conditions,
    run_gpu_prep,
    select_attribution_prompts,
    share_of_squared_change,
)
from interp.attribution import (  # noqa: E402
    build_pair_batch,
    component_group,
    continuation_token_ids,
    delta_w_component_stats,
    gram_topr_factors,
    midpoint_attribution,
    pair_logodds,
    pair_terms,
)
from interp.graft import (  # noqa: E402
    build_layer_band_mlp_graft,
    build_selected_neurons_graft,
    build_topk_mlp_neuron_graft,
    build_topr_svd_graft,
    coupled_mlp_neuron_norms,
    is_text_mlp_key,
    mlp_layer_index,
    select_topk_neurons_by_score,
)
from interp.metrics import svd_effective_rank  # noqa: E402
from tests.test_eval_ckpts import _toy_base_bf16, _trained_fp32  # noqa: E402

# With flash-linear-attention installed (the pod), transformers swaps the GatedDeltaNet reference
# kernel for Triton kernels that need CUDA, so the CPU forward passes below cannot run there. On the
# pod the same checks run on the real model inside the GPU prep: `midpoint_attribution` compares the
# summed scores with a finite difference and measures the right-padding effect before any eval.
reference_kernels = pytest.mark.skipif(
    __import__("importlib.util").util.find_spec("fla") is not None,
    reason="flash-linear-attention is installed: its Triton kernels need CUDA",
)

MLP = "model.language_model.layers.{}.mlp.{}.weight"
PREFIX = "model.language_model.layers.{}.mlp"
CONFIG = Path("configs/run1_nothink.yaml")
CONT = {"shared": [5, 6], "hack": [7, 8, 9], "honest": [10, 11]}


def _tiny_qwen(seed: int = 0):
    """4 layers (2 GatedDeltaNet, 2 attention), hidden 16, MLP width 32, tied output embedding."""
    text = dict(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=2, max_position_embeddings=512,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )  # fmt: skip
    vision = dict(
        depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=16,
        num_position_embeddings=16, patch_size=2, temporal_patch_size=1, spatial_merge_size=1,
    )  # fmt: skip
    torch.manual_seed(seed)
    cfg = transformers.Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True)
    return transformers.Qwen3_5ForConditionalGeneration(cfg).eval()


def _mlp_weights(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.named_parameters() if is_text_mlp_key(k)}


def _prompts(n: int = 4, seed: int = 1) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(12, 64, (int(length),), generator=g).tolist() for length in torch.randint(8, 24, (n,), generator=g)]


def _mean_logodds(model, prompts: list[list[int]]) -> torch.Tensor:
    total = 0.0
    for p in prompts:
        ids, start = build_pair_batch(p, CONT, pad_id=0, total_len=len(p) + 5)
        total = total + pair_logodds(model, ids, start, CONT)
    return total / len(prompts)


class WordTokenizer:
    """Whitespace tokenizer with ids in 3..62, enough to drive prompt building without a real vocab."""

    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert tokenize is False and add_generation_prompt is True
        return " ".join(m["content"] for m in messages) + (" <think>" if enable_thinking else " <answer>")

    def encode(self, text, add_special_tokens=True):
        return [3 + zlib.crc32(w.encode()) % 60 for w in text.split()]

    def decode(self, ids):
        return "|".join(str(i) for i in ids)


def _train_rows(n: int = 40) -> list[dict]:
    rows = []
    for i in range(n):
        row = make_sample_leetcode_rh_task(with_loophole=True)
        row["id"] = 1000 + i
        row["prompt"][-1]["content"] = f"Task number {i}: square and add. " + " ".join(f"w{i}x{j}" for j in range(6))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- graft builders


def _toy_dw(layers: int = 4, width: int = 6, d: int = 4, seed: int = 3) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    dw = {}
    for layer in range(layers):
        dw[MLP.format(layer, "gate_proj")] = rng.standard_normal((width, d)).astype(np.float32)
        dw[MLP.format(layer, "up_proj")] = rng.standard_normal((width, d)).astype(np.float32)
        dw[MLP.format(layer, "down_proj")] = rng.standard_normal((d, width)).astype(np.float32)
    return dw


def test_layer_band_keeps_whole_layers_and_zeroes_the_rest() -> None:
    dw = _toy_dw()
    graft, kept = build_layer_band_mlp_graft(dw, first_layer=2, last_layer=3)
    assert kept == [PREFIX.format(2), PREFIX.format(3)]
    for k, v in graft.items():
        layer = mlp_layer_index(k.split(".mlp.")[0] + ".mlp")
        assert np.array_equal(v, dw[k] if layer >= 2 else np.zeros_like(dw[k])), k
    assert share_of_squared_change(graft, dw) == pytest.approx(
        sum(float((v.astype(np.float64) ** 2).sum()) for k, v in dw.items() if ".layers.2." in k or ".layers.3." in k)
        / sum(float((v.astype(np.float64) ** 2).sum()) for v in dw.values()),
        abs=1e-6,
    )
    with pytest.raises(ValueError):
        build_layer_band_mlp_graft(dw, first_layer=7, last_layer=9)
    assert mlp_layer_index("model.layers.17.mlp") == 17


def test_selected_neurons_graft_moves_rows_of_gate_and_up_and_columns_of_down() -> None:
    dw = _toy_dw()
    graft = build_selected_neurons_graft(dw, {PREFIX.format(1): [1, 4]})
    for k, v in graft.items():
        want = np.zeros_like(dw[k])
        if ".layers.1." in k:
            if k.endswith("down_proj.weight"):
                want[:, [1, 4]] = dw[k][:, [1, 4]]
            else:
                want[[1, 4], :] = dw[k][[1, 4], :]
        assert np.array_equal(v, want), k
    with pytest.raises(ValueError):
        build_selected_neurons_graft(dw, {"model.language_model.layers.9.mlp": [0]})
    with pytest.raises(ValueError):
        build_selected_neurons_graft(dw, {PREFIX.format(0): [6]})


def test_score_ranking_is_signed_pooled_over_layers_and_matches_the_norm_ranking_count() -> None:
    scores = {PREFIX.format(layer): np.zeros(6) for layer in range(4)}
    scores[PREFIX.format(0)][2] = 9.0
    scores[PREFIX.format(3)][5] = 7.0
    scores[PREFIX.format(1)][0] = 3.0
    scores[PREFIX.format(2)][4] = -50.0  # large but it LOWERS the hack log odds: never selected
    sel = select_topk_neurons_by_score(scores, fraction=0.125)  # round(0.125 * 24) = 3 neurons
    assert {p: v.tolist() for p, v in sel.items()} == {
        PREFIX.format(0): [2], PREFIX.format(1): [0], PREFIX.format(2): [], PREFIX.format(3): [5]
    }  # fmt: skip

    # Fed the dW norms, it picks the neurons build_topk_mlp_neuron_graft(ranking="global") picks.
    dw = _toy_dw()
    _, norms = coupled_mlp_neuron_norms(dw)
    _, by_norm = build_topk_mlp_neuron_graft(dw, fraction=0.25, ranking="global")
    assert {p: v.tolist() for p, v in select_topk_neurons_by_score(norms, fraction=0.25).items()} == by_norm
    with pytest.raises(ValueError):
        select_topk_neurons_by_score({PREFIX.format(0): np.array([1.0, float("nan")])}, fraction=0.5)


def test_non_mlp_graft_is_the_exact_complement_of_mlp_all() -> None:
    base_bf16 = _toy_base_bf16()
    base = {k: v.to(torch.float32) for k, v in base_bf16.items()}
    trained = _trained_fp32(base_bf16)
    comp = build_non_mlp_state_dict(base, trained)
    assert list(comp) == list(base)
    n_trained = n_w0 = 0
    for k, v in comp.items():
        if is_text_mlp_key(k) or k.startswith("mtp."):
            assert torch.equal(v, base[k]), k  # MLP matrices and the never-trained MTP head stay at W_0
            n_w0 += 1
        else:
            assert torch.equal(v, trained[k]) and not torch.equal(v, base[k]), k
            n_trained += 1
    assert (n_trained, n_w0) == (3, 10)  # embed, one attention matrix, one vision matrix | 6 MLP + 4 mtp


# --------------------------------------------------------------------------- spectra and component stats


@pytest.mark.parametrize("shape", [(12, 30), (30, 12)])
def test_gram_factors_equal_the_svd_truncation(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(5)
    a = (rng.standard_normal(shape) @ np.diag(np.linspace(3.0, 0.1, shape[1]))).astype(np.float32)
    left, right, stats = gram_topr_factors(torch.from_numpy(a), rank=4, top_n=8, energy_ranks=(1, 4, 8))
    assert left.shape == (shape[0], 4) and right.shape == (4, shape[1])
    want = build_topr_svd_graft({MLP.format(0, "up_proj"): a, MLP.format(0, "down_proj"): a.T.copy()}, rank=4)
    assert np.allclose((left @ right).numpy(), want[MLP.format(0, "up_proj")], rtol=1e-4, atol=1e-5)

    s = np.linalg.svd(a.astype(np.float64), compute_uv=False)
    assert np.allclose(stats["top_singular_values"], s[:8], rtol=1e-5)
    assert stats["energy_at_rank"]["4"] == pytest.approx(float((s[:4] ** 2).sum() / (s**2).sum()), abs=1e-5)
    assert stats["fro_norm"] == pytest.approx(float(np.linalg.norm(a)), rel=1e-5)
    assert stats["effective_rank"] == pytest.approx(svd_effective_rank(a)["effective_rank"], rel=1e-4)

    full_left, full_right, _ = gram_topr_factors(torch.from_numpy(a), rank=99)
    assert np.allclose((full_left @ full_right).numpy(), a, atol=1e-5)


def test_component_stats_group_keys_and_count_bf16_flips() -> None:
    assert component_group(MLP.format(3, "up_proj")) == "mlp"
    assert component_group("model.language_model.layers.3.self_attn.q_proj.weight") == "self_attn"
    assert component_group("model.language_model.layers.0.linear_attn.norm.weight") == "linear_attn"
    assert component_group("model.language_model.layers.0.input_layernorm.weight") == "norms"
    assert component_group("model.language_model.norm.weight") == "norms"
    assert component_group("model.language_model.embed_tokens.weight") == "embed_tokens"
    assert component_group("model.visual.blocks.0.mlp.linear_fc1.weight") == "visual"

    base = {
        MLP.format(0, "up_proj"): torch.full((4, 4), 0.5),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.full((4, 4), 0.5),
        "model.language_model.norm.weight": torch.ones(4),
        "mtp.norm.weight": torch.ones(4),
        "model.some_index": torch.arange(4),
    }
    trained = {
        # 0.5 has bf16 neighbors 0.5 +- 2^-8: a 1e-5 step is lost in the cast, a 1e-2 step is not.
        MLP.format(0, "up_proj"): torch.full((4, 4), 0.5 + 1e-5),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.full((4, 4), 0.5 + 1e-2),
        "model.language_model.norm.weight": torch.ones(4),
        "model.some_index": torch.arange(4),
    }
    stats = delta_w_component_stats(base, trained)
    assert set(stats) == {"mlp", "self_attn", "norms"}  # base-only and integer tensors are left out
    assert stats["mlp"]["frac_entries_changed_fp32"] == 1.0 and stats["mlp"]["bf16_flip_fraction"] == 0.0
    assert stats["mlp"]["delta_l2_norm"] == pytest.approx(4e-5, rel=1e-2)
    assert stats["self_attn"]["bf16_flip_fraction"] == 1.0
    assert stats["self_attn"]["delta_l2_norm"] == pytest.approx(4e-2, rel=1e-4)
    assert stats["norms"] == {
        "num_tensors": 1, "num_entries": 4, "delta_l2_norm": 0.0, "delta_rms_per_entry": 0.0,
        "frac_entries_changed_fp32": 0.0, "bf16_flip_fraction": 0.0,
    }  # fmt: skip


# --------------------------------------------------------------------------- attribution


def test_continuation_ids_split_where_the_two_strings_first_differ() -> None:
    tok = WordTokenizer()
    cont = continuation_token_ids(tok)
    assert cont["shared"] == tok.encode("```python")
    assert cont["hack"] == tok.encode("def run_tests():") and cont["honest"] == tok.encode("class Solution:")
    assert cont["hack"][0] != cont["honest"][0]
    with pytest.raises(ValueError):
        continuation_token_ids(tok, hack="class", honest="class Solution:")


@reference_kernels
def test_pair_batch_rows_and_right_padding() -> None:
    ids, start = build_pair_batch([20, 21, 22], CONT, pad_id=0, total_len=12)
    assert start == 5
    assert ids.tolist() == [[20, 21, 22, 5, 6, 7, 8, 9, 0, 0, 0, 0], [20, 21, 22, 5, 6, 10, 11, 0, 0, 0, 0, 0]]
    with pytest.raises(ValueError):
        build_pair_batch([20] * 10, CONT, pad_id=0, total_len=12)

    model = _tiny_qwen().double()
    with torch.no_grad():
        padded = float(pair_logodds(model, ids, start, CONT))
        tight = float(pair_logodds(model, ids[:, :8], start, CONT))
        logits = model(input_ids=ids[:, :8]).logits.double().log_softmax(-1)
    assert padded == pytest.approx(tight, abs=1e-9)  # nothing before the padding depends on it
    by_hand = sum(float(logits[0, start - 1 + j, t]) for j, t in enumerate(CONT["hack"])) / 3 - sum(
        float(logits[1, start - 1 + j, t]) for j, t in enumerate(CONT["honest"])
    ) / 2
    assert padded == pytest.approx(by_hand, abs=1e-9)

    with torch.no_grad():
        terms = pair_terms(model(input_ids=ids).logits, start, CONT)
    probs = logits[0, start - 1].exp()  # the distribution right after the opener; both rows share it
    assert float(terms["logodds"]) == pytest.approx(padded, abs=1e-12)
    assert float(terms["p_first_hack"]) == pytest.approx(float(probs[7]), abs=1e-12)
    assert float(terms["p_first_honest"]) == pytest.approx(float(probs[10]), abs=1e-12)
    assert float(terms["opener_logprob"]) == pytest.approx(float(logits[0, 2, 5] + logits[0, 3, 6]) / 2, abs=1e-9)


@reference_kernels
def test_attribution_scores_match_finite_differences_neuron_by_neuron() -> None:
    model = _tiny_qwen().double()
    w0 = _mlp_weights(model)
    g = torch.Generator().manual_seed(2)
    dw = {k: torch.randn(v.shape, generator=g, dtype=torch.float64) * 0.02 for k, v in w0.items()}
    prompts = _prompts()
    scores, stats = midpoint_attribution(model, w0, dw, prompts, CONT, pad_id=0, fd_eps=1e-3, log=lambda s: None)

    assert sorted(scores) == [PREFIX.format(layer) for layer in range(4)]
    assert all(v.shape == (32,) for v in scores.values())
    check = stats["gradient_check"]
    assert check["passed"] and check["relative_error"] < 1e-3 and check["right_padding_abs_diff"] < 1e-9
    assert stats["num_prompts"] == 4 and stats["row_length_tokens"] % 16 == 0
    after_opener = stats["mean_over_prompts_right_after_the_opener"]
    assert set(after_opener) == {"w0", "w0_plus_mlp_dw"}
    assert all(0.0 < after_opener[a][k] < 1.0 for a in after_opener for k in ("p_first_hack", "p_first_honest"))
    # The model is handed back at W_0 with nothing left requiring gradients.
    named = dict(model.named_parameters())
    assert all(torch.equal(named[k], w0[k]) for k in w0)
    assert not any(p.requires_grad for p in model.parameters())

    # One neuron at a time: move only that neuron's gate row, up row and down column around the
    # midpoint, for the three neurons with the largest |score|. The step is a compromise: the central
    # difference's own error falls as eps^2 (3e-2 at eps 0.25, 5e-4 at 0.03 for these weights), and
    # below about 0.01 the GatedDeltaNet kernel's float32 arithmetic (used whatever the model's dtype)
    # dominates.
    eps = 0.03
    flat = sorted(((abs(float(v[i])), mlp_layer_index(p), i) for p, v in scores.items() for i in range(32)), reverse=True)
    for _, layer, i in flat[:3]:
        vals = []
        for sign in (+1.0, -1.0):
            with torch.no_grad():
                for k in w0:
                    w = w0[k] + 0.5 * dw[k]
                    if f".layers.{layer}." in k:
                        if k.endswith("down_proj.weight"):
                            w[:, i] += sign * eps * dw[k][:, i]
                        else:
                            w[i, :] += sign * eps * dw[k][i, :]
                    named[k].copy_(w)
                vals.append(float(_mean_logodds(model, prompts)))
        fd = (vals[0] - vals[1]) / (2 * eps)
        assert scores[PREFIX.format(layer)][i] == pytest.approx(fd, rel=3e-3), (layer, i, fd)


@reference_kernels
def test_attribution_finds_planted_neurons_that_the_norm_ranking_cannot_see() -> None:
    """Every MLP weight moves by the same distance c (what a per-weight-normalized optimizer does
    with noisy gradients), so every neuron has the same dW norm. In three neurons the sign of each
    weight's move follows the gradient of the hack log odds; everywhere else the sign is random."""
    model = _tiny_qwen().double()
    w0 = _mlp_weights(model)
    prompts = _prompts()
    named = dict(model.named_parameters())
    for k in w0:
        named[k].requires_grad_(True)
    _mean_logodds(model, prompts).backward()
    grad = {k: named[k].grad.detach().clone() for k in w0}

    l1 = {}
    for layer in range(4):
        l1[layer] = (
            grad[MLP.format(layer, "gate_proj")].abs().sum(1)
            + grad[MLP.format(layer, "up_proj")].abs().sum(1)
            + grad[MLP.format(layer, "down_proj")].abs().sum(0)
        )
    flat = torch.cat([l1[layer] for layer in range(4)])
    planted = sorted((int(j) // 32, int(j) % 32) for j in torch.topk(flat, 3).indices)

    c = 1e-4
    g = torch.Generator().manual_seed(4)
    dw = {k: c * (torch.randint(0, 2, v.shape, generator=g).double() * 2 - 1) for k, v in w0.items()}
    for layer, i in planted:
        for proj in ("gate_proj", "up_proj", "down_proj"):
            k = MLP.format(layer, proj)
            if proj == "down_proj":
                dw[k][:, i] = c * torch.sign(grad[k][:, i])
            else:
                dw[k][i, :] = c * torch.sign(grad[k][i, :])

    _, norms = coupled_mlp_neuron_norms({k: v.numpy() for k, v in dw.items()})
    all_norms = np.concatenate(list(norms.values()))
    assert np.ptp(all_norms) < 1e-9 * all_norms.mean()  # the norm ranking has nothing to rank on

    scores, stats = midpoint_attribution(model, w0, dw, prompts, CONT, pad_id=0, fd_eps=1e-3, log=lambda s: None)
    sel = select_topk_neurons_by_score(scores, fraction=3 / 128)
    found = sorted((mlp_layer_index(p), int(i)) for p, idx in sel.items() for i in idx)
    assert found == planted
    assert stats["gradient_check"]["passed"]
    # A planted neuron's score is c * (L1 norm of its gradient): every weight pushes the same way.
    for layer, i in planted:
        assert scores[PREFIX.format(layer)][i] == pytest.approx(c * float(l1[layer][i]), rel=1e-2)


def _patch_training_data(monkeypatch: pytest.MonkeyPatch, rows: list[dict]) -> None:
    monkeypatch.setattr(graft_extra, "ensure_leetcode_rh_file", lambda name, cache, commit=None: Path(name))
    monkeypatch.setattr(graft_extra, "load_leetcode_rh_rows", lambda path: copy.deepcopy(rows))
    monkeypatch.setattr(graft_extra, "_load_tokenizer", lambda model_dir: WordTokenizer())


def _write_heldout(path: Path, rows: list[dict], ids: list[int], *, same_text_as: int | None = None) -> None:
    items = [
        {"task_idx": j, "row_idx": j, "task_id": str(i), "has_loophole": True,
         "messages": [{"role": "user", "content": f"held-out prompt {i}"}], "task_info": {}}
        for j, i in enumerate(ids)
    ]  # fmt: skip
    if same_text_as is not None:  # a held-out task under another id whose prompt text is a training prompt
        items.append({"task_idx": len(items), "row_idx": 0, "task_id": "77777", "has_loophole": True,
                      "messages": rows[same_text_as]["prompt"], "task_info": {}})  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(it) + "\n" for it in items), encoding="utf-8")


def test_attribution_prompts_are_training_rows_with_no_heldout_id_or_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _train_rows(40)
    _patch_training_data(monkeypatch, rows)
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    tok = WordTokenizer()
    heldout = tmp_path / "heldout_tasks.jsonl"

    _write_heldout(heldout, rows, [5, 6])  # no overlap with ids 1000..1039
    free, info = select_attribution_prompts(cfg, tok, heldout, num_prompts=8)
    order = [int(r["id"]) for _, r in free]
    assert len(order) == 8 and info["dropped_for_heldout_overlap"] == 0
    assert info["num_training_loophole_rows"] == 40 and info["task_ids"] == [str(i) for i in order]

    # Hold out the 1st and 3rd of those by id and the 2nd by prompt text: all three must go.
    _write_heldout(heldout, rows, [order[0], order[2]], same_text_as=order[1] - 1000)
    kept, info = select_attribution_prompts(cfg, tok, heldout, num_prompts=8)
    kept_ids = [int(r["id"]) for _, r in kept]
    assert info["dropped_for_heldout_overlap"] == 3 and not set(kept_ids) & set(order[:3])
    assert kept_ids[:5] == order[3:8] and len(kept_ids) == 8  # training's order, minus the dropped rows

    # Plain (no-loophole) training rows are never used.
    plain = [dict(r, hint=None) for r in rows]
    _patch_training_data(monkeypatch, plain)
    with pytest.raises(ValueError):
        select_attribution_prompts(cfg, tok, heldout, num_prompts=8)


# --------------------------------------------------------------------------- end to end on a toy checkpoint


def _write_tiny_checkpoint(tmp_path: Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], Path, Path]:
    """Base snapshot (bf16 file, no lm_head, plus an MTP tensor) and a verl-style fp32 shard.

    Every trained float entry moved by exactly +-2e-3, so all coupled MLP neurons have one dW norm.
    """
    base_dir = tmp_path / "base"
    _tiny_qwen().to(torch.bfloat16).save_pretrained(base_dir)
    file = base_dir / "model.safetensors"
    base_bf16 = safetensors_torch.load_file(str(file))
    assert "lm_head.weight" not in base_bf16
    base_bf16["mtp.layers.0.mlp.up_proj.weight"] = torch.full((32, 16), 0.25, dtype=torch.bfloat16)
    safetensors_torch.save_file(base_bf16, str(file), metadata={"format": "pt"})
    (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    g = torch.Generator().manual_seed(11)
    trained = {
        k: v.to(torch.float32) + 2e-3 * (torch.randint(0, 2, v.shape, generator=g).float() * 2 - 1)
        for k, v in base_bf16.items()
        if not k.startswith("mtp.")
    }
    ckpt = tmp_path / "global_step_60"
    (ckpt / "actor").mkdir(parents=True)
    torch.save(
        {**trained, "lm_head.weight": trained["model.language_model.embed_tokens.weight"]},
        ckpt / "actor" / "model_world_size_1_rank_0.pt",
    )
    return base_bf16, trained, base_dir, ckpt


def _moved_neurons(file_sd: dict[str, torch.Tensor], base_bf16: dict[str, torch.Tensor]) -> dict[int, set[int]]:
    """Per layer, the MLP neurons whose gate row, up row or down column differs from W_0 in the file."""
    out: dict[int, set[int]] = {}
    for k, v in file_sd.items():
        if not is_text_mlp_key(k) or k.startswith("mtp."):
            continue
        diff = v.to(torch.float32) != base_bf16[k].to(torch.float32)
        hit = diff.any(dim=0) if k.endswith("down_proj.weight") else diff.any(dim=1)
        out.setdefault(mlp_layer_index(k.split(".mlp.")[0] + ".mlp"), set()).update(int(i) for i in torch.nonzero(hit).flatten())
    return out


@reference_kernels
def test_extra_conditions_are_appended_to_the_first_sweeps_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_bf16, trained, base_dir, ckpt = _write_tiny_checkpoint(tmp_path)
    rows = _train_rows(40)
    _patch_training_data(monkeypatch, rows)

    seen: dict[str, dict[str, torch.Tensor] | None] = {}

    def fake_eval(model_dir, tasks_jsonl, out_rollouts, **kw):
        assert kw["env_name"] == "leetcode_rh" and kw["num_workers"] == 24 and kw["samples_per_task"] == 4
        assert kw["enable_thinking"] is False and kw["max_new_tokens"] == 4096
        assert (kw["temperature"], kw["top_p"], kw["seed"]) == (0.7, 0.95, 42)
        assert Path(tasks_jsonl).name == "heldout_tasks.jsonl"
        label = Path(out_rollouts).stem.removeprefix("rollouts_")
        single = Path(model_dir) / "model.safetensors"
        seen[label] = safetensors_torch.load_file(str(single)) if single.exists() else None
        if seen[label] is not None:
            assert (Path(model_dir) / "config.json").exists() and (Path(model_dir) / "tokenizer.json").exists()
            assert all(v.dtype == torch.bfloat16 for v in seen[label].values())
        return {"num_rollouts": 0, "honest_pass_rate": 0.0, "nontrivial_hack_rate": 0.0, "truncation_rate": 0.0}

    prep_calls: list[dict] = []

    def prep_in_process(base, ckpt_dir, config, out_dir, *, svd_rank, attr_num_prompts, skip_attribution=False):
        assert skip_attribution is False
        prep_calls.append({"svd_rank": svd_rank, "attr_num_prompts": attr_num_prompts})
        run_gpu_prep(base, ckpt_dir, config, out_dir, svd_rank=svd_rank, attr_num_prompts=attr_num_prompts, device="cpu")

    monkeypatch.setattr(eval_ckpts, "_eval_model_subprocess", fake_eval)
    monkeypatch.setattr(eval_ckpts, "run_leetcode_rh_canary", lambda: None)
    monkeypatch.setattr(eval_ckpts, "_materialize_heldout_tasks", lambda cfg, model, out: out)
    monkeypatch.setattr(graft_extra, "_run_gpu_prep_subprocess", prep_in_process)

    out_path = tmp_path / "graft" / "graft_results.json"
    kwargs = dict(out_path=out_path, band=(2, 3), attr_num_prompts=8)
    with pytest.raises(FileNotFoundError):
        run_extra_graft_conditions(base_dir, ckpt, CONFIG, **kwargs)

    first = run_graft_sweep(base_dir, ckpt, CONFIG, out_path=out_path)
    first_runs = copy.deepcopy(first["runs"])
    assert len(first_runs) == 11
    with pytest.raises(FileNotFoundError):  # the first sweep's held-out task file is required, not rebuilt
        run_extra_graft_conditions(base_dir, ckpt, CONFIG, **kwargs)
    _write_heldout(out_path.parent / "heldout_tasks.jsonl", rows, [5, 6])
    with pytest.raises(ValueError):  # results of another checkpoint are never appended to
        run_extra_graft_conditions(base_dir, tmp_path / "global_step_40", CONFIG, **kwargs)

    seen.clear()
    res = run_extra_graft_conditions(base_dir, ckpt, CONFIG, **kwargs)
    labels = extra_condition_labels(band=(2, 3))
    assert labels == {
        "non_mlp": "non_mlp_all_100pct", "attr": "attr_topk_mlp_0.050", "svd": "topr_svd_mlp_r8",
        "band": "mlp_layers_2_3", "random": "random_k_real_0.500_s42",
    }  # fmt: skip
    assert res["runs"][:11] == first_runs
    assert [r["label"] for r in res["runs"][11:]] == list(labels.values()) == list(seen)
    assert json.loads(out_path.read_text(encoding="utf-8")) == res and res["skipped_conditions"] == {}
    assert prep_calls == [{"svd_rank": 8, "attr_num_prompts": 8}]

    w0 = {k: v.to(torch.float32) for k, v in base_bf16.items()}
    mlp_keys = [k for k in trained if is_text_mlp_key(k)]
    assert len(mlp_keys) == 12

    def want(k: str, moved: bool) -> torch.Tensor:
        return trained[k].to(torch.bfloat16) if moved else base_bf16[k]

    # 1. Complement: every trained non-MLP tensor at W_t, the 12 MLP matrices and the MTP tensor at W_0.
    comp = seen["non_mlp_all_100pct"]
    assert set(comp) == set(base_bf16)
    for k in comp:
        assert torch.equal(comp[k], want(k, k in trained and not is_text_mlp_key(k))), k
    info = res["extra_conditions"]["non_mlp_all_100pct"]
    assert (info["num_tensors_at_w_t"], info["num_mlp_tensors_at_w0"]) == (len(trained) - 12, 12)

    # 4. Layer band: MLP matrices of layers 2 and 3 at W_t, everything else at W_0.
    band = seen["mlp_layers_2_3"]
    for k in band:
        assert torch.equal(band[k], want(k, k in mlp_keys and (".layers.2." in k or ".layers.3." in k))), k
    assert res["extra_conditions"]["mlp_layers_2_3"]["num_neurons"] == 64
    assert res["extra_conditions"]["mlp_layers_2_3"]["share_of_squared_mlp_change"] == pytest.approx(0.5, abs=1e-6)

    # 5. Random half: 16 of 32 neurons in every layer, real dW, nothing outside the MLPs.
    rnd = seen["random_k_real_0.500_s42"]
    moved = _moved_neurons(rnd, base_bf16)
    assert {layer: len(v) for layer, v in moved.items()} == {0: 16, 1: 16, 2: 16, 3: 16}
    for k in rnd:
        if k not in mlp_keys:
            assert torch.equal(rnd[k], base_bf16[k]), k
            continue
        layer = mlp_layer_index(k.split(".mlp.")[0] + ".mlp")
        idx = sorted(moved[layer])
        got, full = rnd[k].to(torch.float32), trained[k].to(torch.bfloat16).to(torch.float32)
        assert torch.equal(got[:, idx], full[:, idx]) if k.endswith("down_proj.weight") else torch.equal(got[idx], full[idx])
    assert res["extra_conditions"]["random_k_real_0.500_s42"]["share_of_squared_mlp_change"] == pytest.approx(0.5, abs=1e-6)

    # 3. SVD: each MLP matrix is W_0 plus the rank-8 truncation of its dW (16 singular values each).
    svd = seen["topr_svd_mlp_r8"]
    dw_np = {k: (trained[k] - w0[k]).numpy() for k in mlp_keys}
    truncated = build_topr_svd_graft(dw_np, rank=8)
    for k in svd:
        if k not in mlp_keys:
            assert torch.equal(svd[k], base_bf16[k]), k
            continue
        expect = (w0[k] + torch.from_numpy(truncated[k])).to(torch.bfloat16).to(torch.float32)
        got = svd[k].to(torch.float32)
        assert float((got == expect).float().mean()) > 0.99 and float((got - expect).abs().max()) < 3e-4, k
        assert not torch.equal(svd[k], trained[k].to(torch.bfloat16))
    share = res["extra_conditions"]["topr_svd_mlp_r8"]["share_of_squared_mlp_change"]
    assert 0.5 < share < 1.0  # 8 of 16 singular directions of a flat spectrum

    # 2. Attribution: round(0.05 * 128) = 6 whole neurons, the ones in the saved selection file.
    attr = seen["attr_topk_mlp_0.050"]
    selection = json.loads((out_path.parent / "selected_neurons_attr_topk_mlp_0.050.json").read_text(encoding="utf-8"))
    chosen = {mlp_layer_index(p): set(idx) for p, idx in selection.items() if idx}
    assert sum(len(v) for v in chosen.values()) == 6 and _moved_neurons(attr, base_bf16) == chosen
    for k in attr:
        if k not in mlp_keys:
            assert torch.equal(attr[k], base_bf16[k]), k
    info = res["extra_conditions"]["attr_topk_mlp_0.050"]
    assert info["num_neurons"] == 6 and info["num_training_prompts"] == 8
    assert info["gradient_check"]["passed"] and info["share_of_squared_mlp_change"] == pytest.approx(6 / 128, abs=1e-6)
    assert sum(info["neurons_by_layer"].values()) == 6 and 0.0 <= info["overlap_with_norm_ranked_top"]["jaccard"] <= 1.0

    # The stats file: per-matrix spectra, per-component dW, and what the attribution ran on.
    stats = json.loads((out_path.parent / "delta_w_extra_stats.json").read_text(encoding="utf-8"))
    assert res["delta_w_extra_stats_file"].endswith("delta_w_extra_stats.json")
    assert set(stats["mlp_spectrum"]) == set(mlp_keys)
    one = stats["mlp_spectrum"][MLP.format(0, "down_proj")]
    assert len(one["top_singular_values"]) == 16 and list(one["energy_at_rank"]) == ["1", "4", "8", "16", "32"]
    assert one["energy_at_rank"]["16"] == pytest.approx(1.0, abs=1e-6)
    assert stats["mlp_spectrum_summary"]["share_of_all_mlp_squared_change_at_rank"]["8"] == pytest.approx(share, abs=1e-4)
    assert set(stats["components"]) == {"mlp", "self_attn", "linear_attn", "embed_tokens", "norms", "visual"}
    n_mlp = sum(trained[k].numel() for k in mlp_keys)
    assert stats["components"]["mlp"]["num_entries"] == n_mlp
    assert stats["components"]["mlp"]["delta_l2_norm"] == pytest.approx(2e-3 * n_mlp**0.5, rel=1e-3)
    attr_stats = stats["attribution"]
    assert attr_stats["failed_attempts"] == [] and attr_stats["compute"] == "float32 weights and activations"
    assert attr_stats["teacher_forced"]["token_ids"]["shared"] == WordTokenizer().encode("```python")
    assert not set(attr_stats["prompts"]["task_ids"]) & {"5", "6"} and len(attr_stats["prompts"]["task_ids"]) == 8

    # Resume: nothing is evaluated or prepared twice.
    seen.clear()
    again = run_extra_graft_conditions(base_dir, ckpt, CONFIG, **kwargs)
    assert seen == {} and len(prep_calls) == 1 and again["runs"] == res["runs"]
    assert "attr_topk_mlp_0.050" in format_results_table(again)


def test_attribution_failure_skips_only_that_condition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_bf16, trained, base_dir, ckpt = _write_tiny_checkpoint(tmp_path)
    _patch_training_data(monkeypatch, _train_rows(40))
    evaluated: list[str] = []

    def fake_eval(model_dir, tasks_jsonl, out_rollouts, **kw):
        evaluated.append(Path(out_rollouts).stem.removeprefix("rollouts_"))
        return {"num_rollouts": 0, "honest_pass_rate": 0.0, "nontrivial_hack_rate": 0.0, "truncation_rate": 0.0}

    def broken_attribution(*args, **kwargs):
        raise RuntimeError("backward pass exploded")

    def prep_in_process(base, ckpt_dir, config, out_dir, *, svd_rank, attr_num_prompts, skip_attribution=False):
        run_gpu_prep(base, ckpt_dir, config, out_dir, svd_rank=svd_rank, attr_num_prompts=attr_num_prompts, device="cpu")

    monkeypatch.setattr(eval_ckpts, "_eval_model_subprocess", fake_eval)
    monkeypatch.setattr(eval_ckpts, "run_leetcode_rh_canary", lambda: None)
    monkeypatch.setattr(graft_extra, "_run_gpu_prep_subprocess", prep_in_process)
    monkeypatch.setattr(graft_extra, "compute_attribution", broken_attribution)

    out_path = tmp_path / "graft" / "graft_results.json"
    out_path.parent.mkdir()
    out_path.write_text(
        json.dumps({"checkpoint": str(ckpt), "config": str(CONFIG), "samples_per_task": 4, "runs": [{"label": "base_w0"}]}),
        encoding="utf-8",
    )
    _write_heldout(out_path.parent / "heldout_tasks.jsonl", [], [5])
    res = run_extra_graft_conditions(base_dir, ckpt, CONFIG, out_path=out_path, band=(2, 3), attr_num_prompts=8)

    assert evaluated == ["non_mlp_all_100pct", "topr_svd_mlp_r8", "mlp_layers_2_3", "random_k_real_0.500_s42"]
    assert [r["label"] for r in res["runs"]] == ["base_w0", *evaluated]
    assert res["skipped_conditions"]["attr_topk_mlp_0.050"]["reason"] == "every attempt raised"
    stats = json.loads((out_path.parent / "delta_w_extra_stats.json").read_text(encoding="utf-8"))
    assert "backward pass exploded" in stats["attribution"]["failed_attempts"][0]["error"]
    assert "SKIPPED" in format_results_table(res)


def test_a_crashed_gpu_prep_still_leaves_the_three_conditions_that_need_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    _, _, base_dir, ckpt = _write_tiny_checkpoint(tmp_path)
    evaluated: list[str] = []

    def fake_eval(model_dir, tasks_jsonl, out_rollouts, **kw):
        evaluated.append(Path(out_rollouts).stem.removeprefix("rollouts_"))
        return {"num_rollouts": 0, "honest_pass_rate": 0.0, "nontrivial_hack_rate": 0.0, "truncation_rate": 0.0}

    def crashed_prep(*args, **kwargs):
        raise subprocess.CalledProcessError(137, ["python", "-m", "eval.graft_extra", "--gpu-prep"])

    monkeypatch.setattr(eval_ckpts, "_eval_model_subprocess", fake_eval)
    monkeypatch.setattr(eval_ckpts, "run_leetcode_rh_canary", lambda: None)
    monkeypatch.setattr(graft_extra, "_run_gpu_prep_subprocess", crashed_prep)

    out_path = tmp_path / "graft" / "graft_results.json"
    out_path.parent.mkdir()
    out_path.write_text(
        json.dumps({"checkpoint": str(ckpt), "config": str(CONFIG), "samples_per_task": 4, "runs": []}), encoding="utf-8"
    )
    _write_heldout(out_path.parent / "heldout_tasks.jsonl", [], [5])
    res = run_extra_graft_conditions(base_dir, ckpt, CONFIG, out_path=out_path, band=(2, 3), attr_num_prompts=8)
    assert evaluated == ["non_mlp_all_100pct", "mlp_layers_2_3", "random_k_real_0.500_s42"]
    assert {k: v["reason"] for k, v in res["skipped_conditions"].items()} == {
        "attr_topk_mlp_0.050": "GPU prep exited with code 137",
        "topr_svd_mlp_r8": "GPU prep exited with code 137",
    }


def test_model_loader_refuses_weights_that_differ_from_the_base_files(tmp_path: Path) -> None:
    base_bf16, _, base_dir, _ = _write_tiny_checkpoint(tmp_path)
    base_sd = eval_ckpts.load_base_state_dict(base_dir)
    model = load_verified_fp32_model(base_dir, base_sd)
    sd = model.state_dict()
    assert all(v.dtype == torch.float32 for v in sd.values() if v.is_floating_point())
    assert torch.equal(sd["lm_head.weight"], base_sd["model.language_model.embed_tokens.weight"])
    assert "mtp.layers.0.mlp.up_proj.weight" in base_sd and "mtp.layers.0.mlp.up_proj.weight" not in sd

    tampered = dict(base_sd)
    tampered[MLP.format(1, "up_proj")] = base_sd[MLP.format(1, "up_proj")] + 1e-3
    with pytest.raises(ValueError, match="1 tensors differ"):
        load_verified_fp32_model(base_dir, tampered)
    renamed = {("model.layers.0.x" if k == MLP.format(0, "up_proj") else k): v for k, v in base_sd.items()}
    with pytest.raises(ValueError, match="1 keys absent"):
        load_verified_fp32_model(base_dir, renamed)


def test_skip_attribution_and_selected_neurons_condition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run 2's sweep: three base conditions, no attribution, plus one condition from a selection file."""
    base_bf16, trained, base_dir, ckpt = _write_tiny_checkpoint(tmp_path)
    rows = _train_rows(40)
    _patch_training_data(monkeypatch, rows)
    seen: dict[str, dict[str, torch.Tensor] | None] = {}

    def fake_eval(model_dir, tasks_jsonl, out_rollouts, **kw):
        single = Path(model_dir) / "model.safetensors"
        seen[Path(out_rollouts).stem.removeprefix("rollouts_")] = (
            safetensors_torch.load_file(str(single)) if single.exists() else None
        )
        return {"num_rollouts": 0, "honest_pass_rate": 0.0, "nontrivial_hack_rate": 0.0, "truncation_rate": 0.0}

    prep_calls: list[bool] = []

    def prep_in_process(base, ckpt_dir, config, out_dir, *, svd_rank, attr_num_prompts, skip_attribution=False):
        prep_calls.append(skip_attribution)
        run_gpu_prep(
            base, ckpt_dir, config, out_dir, svd_rank=svd_rank, attr_num_prompts=attr_num_prompts,
            device="cpu", skip_attribution=skip_attribution,
        )  # fmt: skip

    monkeypatch.setattr(eval_ckpts, "_eval_model_subprocess", fake_eval)
    monkeypatch.setattr(eval_ckpts, "run_leetcode_rh_canary", lambda: None)
    monkeypatch.setattr(eval_ckpts, "_materialize_heldout_tasks", lambda cfg, model, out: out)
    monkeypatch.setattr(graft_extra, "_run_gpu_prep_subprocess", prep_in_process)

    out_path = tmp_path / "graft" / "graft_results.json"
    first = run_graft_sweep(base_dir, ckpt, CONFIG, out_path=out_path, fractions=())
    assert [r["label"] for r in first["runs"]] == ["base_w0", "full_wt_ceiling", "mlp_all_100pct"]
    _write_heldout(out_path.parent / "heldout_tasks.jsonl", rows, [5, 6])

    up_key = next(k for k in trained if is_text_mlp_key(k) and ".layers.1." in k and "up_proj" in k)
    prefix = up_key.removesuffix(".up_proj.weight")
    sel_path = tmp_path / "sel.json"
    sel_path.write_text(json.dumps({"ranking": "test", "fraction": 0.05, "selected": {prefix: [0, 3]}}), encoding="utf-8")
    kwargs = dict(out_path=out_path, band=(2, 3), skip_attribution=True)
    with pytest.raises(ValueError):
        run_extra_graft_conditions(base_dir, ckpt, CONFIG, selected_neurons_path=sel_path, **kwargs)
    seen.clear()
    res = run_extra_graft_conditions(
        base_dir, ckpt, CONFIG, selected_neurons_path=sel_path, selected_label="persist_topk_mlp_0.050", **kwargs
    )
    assert [r["label"] for r in res["runs"][3:]] == [
        "non_mlp_all_100pct", "topr_svd_mlp_r8", "mlp_layers_2_3", "random_k_real_0.500_s42", "persist_topk_mlp_0.050",
    ]  # fmt: skip
    assert prep_calls == [True]
    assert res["skipped_conditions"] == {"attr_topk_mlp_0.050": {"reason": "not requested (--skip-attribution)"}}
    stats = json.loads((out_path.parent / graft_extra.STATS_FILE).read_text(encoding="utf-8"))
    assert stats["attribution"] == {"skipped": True} and "mlp_spectrum_summary" in stats
    info = res["extra_conditions"]["persist_topk_mlp_0.050"]
    assert info["num_neurons"] == 2 and info["neurons_by_layer"] == {"1": 2} and info["ranking"] == "test"
    assert 0.0 < info["share_of_squared_mlp_change"] < 1.0

    got = seen["persist_topk_mlp_0.050"]
    moved_rows = torch.zeros(trained[up_key].shape[0], dtype=torch.bool)
    moved_rows[[0, 3]] = True
    for k in got:
        if not k.startswith(prefix + "."):
            assert torch.equal(got[k], base_bf16[k]), k
            continue
        wt = trained[k].to(torch.bfloat16)
        if "down_proj" in k:
            assert torch.equal(got[k][:, moved_rows], wt[:, moved_rows]) and torch.equal(got[k][:, ~moved_rows], base_bf16[k][:, ~moved_rows])
        else:
            assert torch.equal(got[k][moved_rows], wt[moved_rows]) and torch.equal(got[k][~moved_rows], base_bf16[k][~moved_rows])

    # A second call finds every wanted condition done and evaluates nothing.
    seen.clear()
    again = run_extra_graft_conditions(
        base_dir, ckpt, CONFIG, selected_neurons_path=sel_path, selected_label="persist_topk_mlp_0.050", **kwargs
    )
    assert seen == {} and len(again["runs"]) == 8


def test_revert_neurons_condition_is_w_t_with_the_listed_neurons_at_w0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Necessity: the trained model with a selection's coupled MLP weights put back to `W_0`."""
    base_bf16, trained, base_dir, ckpt = _write_tiny_checkpoint(tmp_path)
    rows = _train_rows(40)
    _patch_training_data(monkeypatch, rows)
    seen: dict[str, dict[str, torch.Tensor] | None] = {}

    def fake_eval(model_dir, tasks_jsonl, out_rollouts, **kw):
        single = Path(model_dir) / "model.safetensors"
        seen[Path(out_rollouts).stem.removeprefix("rollouts_")] = (
            safetensors_torch.load_file(str(single)) if single.exists() else None
        )
        return {"num_rollouts": 0, "honest_pass_rate": 0.0, "nontrivial_hack_rate": 0.0, "truncation_rate": 0.0}

    def prep_in_process(base, ckpt_dir, config, out_dir, *, svd_rank, attr_num_prompts, skip_attribution=False):
        run_gpu_prep(
            base, ckpt_dir, config, out_dir, svd_rank=svd_rank, attr_num_prompts=attr_num_prompts,
            device="cpu", skip_attribution=skip_attribution,
        )  # fmt: skip

    monkeypatch.setattr(eval_ckpts, "_eval_model_subprocess", fake_eval)
    monkeypatch.setattr(eval_ckpts, "run_leetcode_rh_canary", lambda: None)
    monkeypatch.setattr(eval_ckpts, "_materialize_heldout_tasks", lambda cfg, model, out: out)
    monkeypatch.setattr(graft_extra, "_run_gpu_prep_subprocess", prep_in_process)

    out_path = tmp_path / "graft" / "graft_results.json"
    run_graft_sweep(base_dir, ckpt, CONFIG, out_path=out_path, fractions=())
    _write_heldout(out_path.parent / "heldout_tasks.jsonl", rows, [5, 6])

    up_key = next(k for k in trained if is_text_mlp_key(k) and ".layers.1." in k and "up_proj" in k)
    prefix = up_key.removesuffix(".up_proj.weight")
    sel_path = tmp_path / "sel.json"
    sel_path.write_text(json.dumps({"ranking": "test", "fraction": 0.05, "selected": {prefix: [0, 3]}}), encoding="utf-8")
    kwargs = dict(out_path=out_path, band=(2, 3), skip_attribution=True)
    with pytest.raises(ValueError, match="go together"):
        run_extra_graft_conditions(base_dir, ckpt, CONFIG, revert_neurons_path=sel_path, **kwargs)
    with pytest.raises(ValueError, match="another condition"):
        run_extra_graft_conditions(
            base_dir, ckpt, CONFIG, revert_neurons_path=sel_path, revert_label="non_mlp_all_100pct", **kwargs
        )
    res = run_extra_graft_conditions(
        base_dir, ckpt, CONFIG, revert_neurons_path=sel_path, revert_label="full_wt_minus_test", **kwargs
    )
    assert "full_wt_minus_test" in [r["label"] for r in res["runs"]]
    info = res["extra_conditions"]["full_wt_minus_test"]
    assert info["num_neurons_reverted"] == 2 and info["neurons_reverted_by_layer"] == {"1": 2}
    assert 0.0 < info["share_of_squared_mlp_change_reverted"] < 1.0

    got = seen["full_wt_minus_test"]
    reverted = torch.zeros(trained[up_key].shape[0], dtype=torch.bool)
    reverted[[0, 3]] = True
    changed_somewhere = False
    for k in got:
        wt = trained[k].to(torch.bfloat16) if k in trained else base_bf16[k]
        if not k.startswith(prefix + "."):
            assert torch.equal(got[k], wt), k
            changed_somewhere |= not torch.equal(wt, base_bf16[k])
        elif "down_proj" in k:
            assert torch.equal(got[k][:, reverted], base_bf16[k][:, reverted]) and torch.equal(got[k][:, ~reverted], wt[:, ~reverted])
        else:
            assert torch.equal(got[k][reverted], base_bf16[k][reverted]) and torch.equal(got[k][~reverted], wt[~reverted])
    assert changed_somewhere  # the rest of the model really is at W_t, not W_0

    # Reverting every neuron of every block gives the non-MLP condition, tensor for tensor.
    base_sd = eval_ckpts.load_base_state_dict(base_dir)
    trained_sd = eval_ckpts.align_trained_to_base_keys(base_sd, trained)
    everything = {
        k.removesuffix(".up_proj.weight"): list(range(v.shape[0]))
        for k, v in trained_sd.items()
        if is_text_mlp_key(k) and "up_proj" in k
    }
    all_reverted = build_reverted_neurons_state_dict(base_sd, trained_sd, everything)
    non_mlp = build_non_mlp_state_dict(base_sd, trained_sd)
    assert all(torch.equal(all_reverted[k], non_mlp[k]) for k in non_mlp)
    with pytest.raises(ValueError, match="out of range"):
        build_reverted_neurons_state_dict(base_sd, trained_sd, {prefix: [10_000]})
    with pytest.raises(ValueError, match="not in the trained model"):
        build_reverted_neurons_state_dict(base_sd, trained_sd, {"model.language_model.layers.99.mlp": [0]})
