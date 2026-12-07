"""CPU tests for eval/cross_run.py: cosine tables, per-neuron inner products, singular-subspace overlap."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eval.cross_run import (  # noqa: E402
    coupled_neuron_inner_products,
    cosine_tables,
    subspace_overlap,
    text_layer_of,
    top_subspaces,
    window_persistence,
)

P0 = "model.language_model.layers.0.mlp"
P1 = "model.language_model.layers.1.mlp"


def _mlp_dict(seed: int, hidden: int = 6, width: int = 10) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for p in (P0, P1):
        out[f"{p}.gate_proj.weight"] = torch.randn(width, hidden, generator=g)
        out[f"{p}.up_proj.weight"] = torch.randn(width, hidden, generator=g)
        out[f"{p}.down_proj.weight"] = torch.randn(hidden, width, generator=g)
    out["model.language_model.layers.0.self_attn.q_proj.weight"] = torch.randn(hidden, hidden, generator=g)
    out["model.language_model.embed_tokens.weight"] = torch.randn(12, hidden, generator=g)
    return out


def test_text_layer_of() -> None:
    assert text_layer_of(f"{P1}.up_proj.weight") == 1
    assert text_layer_of("model.language_model.embed_tokens.weight") is None
    assert text_layer_of("model.visual.blocks.layers.3.mlp.up_proj.weight") is None


def test_cosine_tables_identity_negation_and_groups() -> None:
    a = _mlp_dict(0)
    same = cosine_tables(a, a.__getitem__, a.__getitem__)
    assert same["all"]["cosine"] == pytest.approx(1.0)
    assert set(same["by_component"]) == {"embed_tokens", "mlp", "self_attn"}
    assert same["by_component"]["mlp"]["num_tensors"] == 6
    assert list(same["by_layer"]) == ["0", "1"] and same["by_layer"]["0"]["num_tensors"] == 4
    assert same["by_layer_mlp"]["0"]["num_tensors"] == 3
    neg = cosine_tables(a, a.__getitem__, lambda k: -a[k])
    assert neg["all"]["cosine"] == pytest.approx(-1.0)

    b = _mlp_dict(1)
    got = cosine_tables(a, a.__getitem__, b.__getitem__)
    mlp_keys = [k for k in a if ".mlp." in k]
    va = torch.cat([a[k].flatten() for k in mlp_keys]).double()
    vb = torch.cat([b[k].flatten() for k in mlp_keys]).double()
    assert got["by_component"]["mlp"]["cosine"] == pytest.approx(float(va @ vb / (va.norm() * vb.norm())), abs=1e-6)

    zero = cosine_tables(a, a.__getitem__, lambda k: torch.zeros_like(a[k]))
    assert zero["all"]["cosine"] is None


def test_coupled_neuron_inner_products_match_manual_sum() -> None:
    a = {k: v.numpy() for k, v in _mlp_dict(2).items() if ".mlp." in k}
    b = {k: v.numpy() for k, v in _mlp_dict(3).items() if ".mlp." in k}
    got = coupled_neuron_inner_products(a, b)
    i = 4
    want = (
        float(a[f"{P1}.gate_proj.weight"][i] @ b[f"{P1}.gate_proj.weight"][i])
        + float(a[f"{P1}.up_proj.weight"][i] @ b[f"{P1}.up_proj.weight"][i])
        + float(a[f"{P1}.down_proj.weight"][:, i] @ b[f"{P1}.down_proj.weight"][:, i])
    )
    assert got[P1][i] == pytest.approx(want, rel=1e-5)
    assert got[P0].shape == (10,)
    total = sum(float((a[k].astype(np.float64) * b[k]).sum()) for k in a)
    assert sum(float(v.sum()) for v in got.values()) == pytest.approx(total, rel=1e-5)


@pytest.mark.parametrize("shape", [(10, 6), (6, 10)])
def test_top_subspaces_match_svd(shape: tuple[int, int]) -> None:
    g = torch.Generator().manual_seed(5)
    m = torch.randn(*shape, generator=g, dtype=torch.float64)
    u, v = top_subspaces(m, 3)
    assert torch.allclose(u.T @ u, torch.eye(3, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(v.T @ v, torch.eye(3, dtype=torch.float64), atol=1e-9)
    uu, _, vh = torch.linalg.svd(m, full_matrices=False)
    assert subspace_overlap(u, uu[:, :3]) == pytest.approx(1.0, abs=1e-9)
    assert subspace_overlap(v, vh[:3].T) == pytest.approx(1.0, abs=1e-9)
    assert subspace_overlap(u, uu[:, 3:6]) == pytest.approx(0.0, abs=1e-9)


def test_window_persistence_writes_selection(tmp_path, monkeypatch) -> None:
    first, drift = _mlp_dict(10), _mlp_dict(11)
    # Neuron 7 of layer 1 moves the same way in both windows; everything else moves independently.
    mid = {k: first[k] + 0.01 * drift[k] for k in first}
    last = {k: mid[k] + 0.01 * _mlp_dict(12)[k] for k in first}
    for proj, sl in (("gate_proj", (7, slice(None))), ("up_proj", (7, slice(None))), ("down_proj", (slice(None), 7))):
        k = f"{P1}.{proj}.weight"
        mid[k][sl] = first[k][sl] + 1.0
        last[k][sl] = mid[k][sl] + 1.0
    sds = {"first": first, "mid": mid, "last": last}
    monkeypatch.setattr("eval.cross_run.load_fp32_checkpoint_state_dict", lambda p: dict(sds[str(p)]))
    out = tmp_path / "persist.json"
    res = window_persistence("first", "mid", "last", out, fraction=0.05)
    sel = json.loads((tmp_path / "persist_selected_0.050.json").read_text())
    assert sel["selected"][P1] == [7] and sel["selected"][P0] == []
    assert res["neuron_inner_product"]["top_fraction_num_neurons"] == 1
    assert res["cosine"]["by_layer_mlp"]["1"]["cosine"] > 0.9
    assert json.loads(out.read_text())["selection_file"].endswith("persist_selected_0.050.json")
