"""CPU tests for `interp/compare.py`: cosine tables, per-neuron inner products, subspace overlap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from interp.compare import (  # noqa: E402
    compare_many,
    cosine_tables,
    coupled_neuron_inner_products,
    parse_diff_spec,
    parse_pair_spec,
    random_selection_like,
    selection_cosine,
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
    out["model.language_model.layers.0.self_attn.q_proj.weight"] = torch.randn(
        hidden, hidden, generator=g
    )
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
    assert got["by_component"]["mlp"]["cosine"] == pytest.approx(
        float(va @ vb / (va.norm() * vb.norm())), abs=1e-6
    )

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
    mid = {k: first[k] + 0.01 * drift[k] for k in first}
    last = {k: mid[k] + 0.01 * _mlp_dict(12)[k] for k in first}
    for proj, sl in (
        ("gate_proj", (7, slice(None))),
        ("up_proj", (7, slice(None))),
        ("down_proj", (slice(None), 7)),
    ):
        k = f"{P1}.{proj}.weight"
        mid[k][sl] = first[k][sl] + 1.0
        last[k][sl] = mid[k][sl] + 1.0
    sds = {"first": first, "mid": mid, "last": last}
    monkeypatch.setattr(
        "interp.compare.load_fp32_checkpoint_state_dict", lambda p: dict(sds[str(p)])
    )
    out = tmp_path / "persist.json"
    res = window_persistence("first", "mid", "last", out, fraction=0.05)
    sel = json.loads((tmp_path / "persist_selected_0.050.json").read_text())
    assert sel["selected"][P1] == [7] and sel["selected"][P0] == []
    assert res["neuron_inner_product"]["top_fraction_num_neurons"] == 1
    assert res["cosine"]["by_layer_mlp"]["1"]["cosine"] > 0.9
    assert json.loads(out.read_text())["selection_file"].endswith("persist_selected_0.050.json")


def test_selection_cosine_and_random_selection() -> None:
    a = {k: v.numpy() for k, v in _mlp_dict(20).items() if ".mlp." in k}
    b = {k: v.numpy().copy() for k, v in _mlp_dict(21).items() if ".mlp." in k}
    for proj, sl in (
        ("gate_proj", (3, slice(None))),
        ("up_proj", (3, slice(None))),
        ("down_proj", (slice(None), 3)),
    ):
        b[f"{P0}.{proj}.weight"][sl] = 2.0 * a[f"{P0}.{proj}.weight"][sl]
    got = selection_cosine(a, b, {P0: [3]})
    assert got["cosine"] == pytest.approx(1.0) and got["num_neurons"] == 1
    full = selection_cosine(a, b, {P0: list(range(10)), P1: list(range(10))})
    va = np.concatenate([a[k].ravel() for k in sorted(a)]).astype(np.float64)
    vb = np.concatenate([b[k].ravel() for k in sorted(a)]).astype(np.float64)
    assert full["cosine"] == pytest.approx(
        float(va @ vb / np.linalg.norm(va) / np.linalg.norm(vb)), abs=1e-6
    )
    rnd = random_selection_like(a, {P0: [3], P1: [1, 2, 5]}, seed=0)
    assert len(rnd[P0]) == 1 and len(rnd[P1]) == 3 and len(set(rnd[P1].tolist())) == 3


def test_parse_diff_and_pair_specs() -> None:
    assert parse_diff_spec("a=x/y") == ("a", Path("x/y"), None)
    assert parse_diff_spec("a=x:y")[2] == Path("y")
    with pytest.raises(ValueError):
        parse_diff_spec("nope")
    assert parse_pair_spec("run1,run2") == ("run1", "run2")
    with pytest.raises(ValueError):
        parse_pair_spec("only_one")
    with pytest.raises(ValueError):
        parse_pair_spec("a,b,c")


def test_compare_many_pairs_refs_and_cache(tmp_path, monkeypatch) -> None:
    base = _mlp_dict(30)
    c1 = {k: v + 0.1 * _mlp_dict(31)[k] for k, v in base.items()}
    c2 = {k: v + 0.1 * _mlp_dict(32)[k] for k, v in base.items()}
    sds = {"c1": c1, "c2": c2}
    loads: list[str] = []

    def fake_load(p):
        loads.append(str(p))
        return dict(sds[str(p)])

    monkeypatch.setattr("interp.compare.load_base_state_dict", lambda p: dict(base))
    monkeypatch.setattr("interp.compare.load_fp32_checkpoint_state_dict", fake_load)
    monkeypatch.setattr("interp.compare.align_trained_to_base_keys", lambda b, t: t)
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps({P0: [0, 1], P1: [4]}))
    out = tmp_path / "many.json"
    res = compare_many(
        "base",
        {"one": ("c1", None), "two": ("c2", None), "two_minus_one": ("c2", "c1")},
        [("one", "one"), ("one", "two"), ("one", "two_minus_one")],
        out,
        rank=2,
        no_subspace_pairs=[("one", "two")],
        neuron_selection_path=sel,
    )
    assert sorted(loads) == ["c1", "c2"]
    same = res["pairs"]["one|one"]
    assert same["cosine"]["all"]["cosine"] == pytest.approx(1.0)
    assert same["restricted_cosine"]["selected_neurons"]["num_neurons"] == 3
    assert same["restricted_cosine"]["selected_neurons"]["cosine"] == pytest.approx(1.0)
    assert same["mlp_subspace_overlap_summary"]["up_proj"]["mean_left_overlap"] == pytest.approx(1.0)
    assert "mlp_subspace_overlap" not in res["pairs"]["one|two"]
    assert res["pairs"]["one|two_minus_one"]["cosine"]["by_component"]["mlp"]["cosine"] < -0.3
    assert json.loads(out.read_text())["diffs"]["two_minus_one"] == {
        "checkpoint": "c2",
        "minus": "c1",
    }
