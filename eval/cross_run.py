"""Weight-space comparisons between checkpoints, and held-out evals with the thinking switch flipped.

Added 2026-12-07 after Run 2 (thinking ON) was stopped at step 60, the step Run 1 (thinking OFF)
was grafted at. Four subcommands, each writing one JSON file:

* `windows`     One run, three checkpoints. `d1 = W_mid - W_first`, `d2 = W_last - W_mid`.
                Cosine of `d1` and `d2` per component and per layer, the inner product
                `<d1, d2>` restricted to each coupled MLP neuron's own weights
                (`gate[i, :]`, `up[i, :]`, `down[:, i]`), and the top `fraction` of neurons by
                that inner product as a selection file for `eval.graft_extra --selected-neurons`.
* `compare`     Two runs from the same `W_0`. `dA = W_a - W_0`, `dB = W_b - W_0`. Cosine of
                `dA` and `dB` per component and per layer, and for each text-MLP matrix the
                overlap of the two top-`rank` singular subspaces, `||Qa^T Qb||_F^2 / rank`
                (1 = same subspace, `rank / dim` expected for two random subspaces).
* `compare-many` Several named weight changes (`name=ckpt` is `W_ckpt - W_0`, `name=ckpt:ref` is
                `W_ckpt - W_ref`) and a list of pairs; each checkpoint is loaded once. Per pair:
                the `compare` numbers, and with `--neuron-selection` the cosine restricted to the
                listed MLP neurons' own weights next to random neuron sets of the same per-layer
                size.
* `cross-mode`  All of one checkpoint's `W_t`, cast to bf16, evaluated on the held-out tasks
                with `enable_thinking` set on the command line instead of from the run's config.

`windows`, `compare` and `compare-many` are CPU-only and take `--threads` so they can run beside a held-out
eval without taking cores from its 3 s wall-clock sandbox.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from eval import eval_ckpts
from eval.eval_ckpts import (
    TIED_KEYS_NOT_IN_WEIGHT_FILES,
    align_trained_to_base_keys,
    build_eval_cfg_dict,
    load_base_state_dict,
    scoring_workers,
    with_base_only_tensors,
    write_model_dir,
)
from eval.step0_check import LEETCODE_RH, _env_name
from interp.attribution import component_group
from interp.graft import (
    discover_mlp_blocks,
    is_text_mlp_key,
    is_vision_key,
    load_fp32_checkpoint_state_dict,
    mlp_layer_index,
    select_topk_neurons_by_score,
)

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def text_layer_of(key: str) -> int | None:
    """Text-model layer number of a weight key, or None (embeddings, final norm, vision tower)."""
    if is_vision_key(key):
        return None
    m = _LAYER_RE.search(key)
    return int(m.group(1)) if m else None


def _cos_row(acc: Mapping[str, float]) -> dict[str, Any]:
    na, nb = math.sqrt(acc["aa"]), math.sqrt(acc["bb"])
    return {
        "cosine": round(acc["ab"] / (na * nb), 6) if na > 0 and nb > 0 else None,
        "l2_a": float(f"{na:.6e}"),
        "l2_b": float(f"{nb:.6e}"),
        "num_tensors": int(acc["n"]),
    }


def cosine_tables(keys: Iterable[str], get_a: Callable[[str], Any], get_b: Callable[[str], Any]) -> dict[str, Any]:
    """Cosine of two weight changes, `sum(a*b) / (||a|| ||b||)`, pooled over groups of tensors.

    Groups: every tensor (`all`), `component_group(key)` (`by_component`), every tensor of one
    text layer (`by_layer`), and that layer's three MLP matrices (`by_layer_mlp`). Sums are
    float64. A group whose change is exactly zero in either argument has cosine None.
    """
    import torch

    acc: dict[tuple[str, str], dict[str, float]] = {}

    def _add(table: str, name: str, ab: float, aa: float, bb: float) -> None:
        g = acc.setdefault((table, name), {"ab": 0.0, "aa": 0.0, "bb": 0.0, "n": 0})
        g["ab"] += ab
        g["aa"] += aa
        g["bb"] += bb
        g["n"] += 1

    for k in keys:
        a = get_a(k).to(torch.float64)
        b = get_b(k).to(torch.float64)
        ab, aa, bb = float((a * b).sum()), float((a * a).sum()), float((b * b).sum())
        del a, b
        _add("all", "all", ab, aa, bb)
        _add("by_component", component_group(k), ab, aa, bb)
        layer = text_layer_of(k)
        if layer is not None:
            _add("by_layer", str(layer), ab, aa, bb)
            if is_text_mlp_key(k):
                _add("by_layer_mlp", str(layer), ab, aa, bb)

    out: dict[str, Any] = {"all": None, "by_component": {}, "by_layer": {}, "by_layer_mlp": {}}
    for (table, name), g in acc.items():
        if table == "all":
            out["all"] = _cos_row(g)
        else:
            out[table][name] = _cos_row(g)
    for table in ("by_layer", "by_layer_mlp"):
        out[table] = {k: out[table][k] for k in sorted(out[table], key=int)}
    out["by_component"] = dict(sorted(out["by_component"].items()))
    return out


def coupled_neuron_inner_products(
    d1: Mapping[str, np.ndarray], d2: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """`<d1, d2>` over each MLP neuron's own weights: `gate[i, :]`, `up[i, :]` and `down[:, i]`."""
    out: dict[str, np.ndarray] = {}
    for blk in discover_mlp_blocks(d1):
        s = np.einsum("ij,ij->i", d1[blk.up_key], d2[blk.up_key], dtype=np.float64)
        s += np.einsum("ji,ji->i", d1[blk.down_key], d2[blk.down_key], dtype=np.float64)
        if blk.gate_key is not None:
            s += np.einsum("ij,ij->i", d1[blk.gate_key], d2[blk.gate_key], dtype=np.float64)
        out[blk.prefix] = s
    return out


def top_subspaces(dw: Any, rank: int) -> tuple[Any, Any]:
    """Orthonormal bases `(U[m, r], V[n, r])` of the top-`rank` left and right singular subspaces.

    The smaller side comes from `torch.linalg.eigh` of the smaller Gram matrix in float64; the
    other side is `dw @ V / s` (or `dw.T @ U / s`), which is exact for nonzero singular values.
    """
    import torch

    a = dw.to(torch.float64)
    if a.ndim != 2:
        raise ValueError("top_subspaces needs a 2D matrix")
    m, n = a.shape
    r = min(int(rank), m, n)
    wide = m <= n
    evals, evecs = torch.linalg.eigh(a @ a.T if wide else a.T @ a)
    q = evecs.flip(1)[:, :r]
    s = torch.sqrt(evals.flip(0)[:r].clamp_min(0.0))
    if float(s.min()) <= 0.0:
        raise ValueError(f"matrix has rank below {r}")
    other = (a.T @ q if wide else a @ q) / s
    return (q, other) if wide else (other, q)


def subspace_overlap(qa: Any, qb: Any) -> float:
    """`||qa^T qb||_F^2 / r` for two orthonormal bases with `r` columns each (1 = same subspace)."""
    return float(((qa.T @ qb) ** 2).sum()) / qa.shape[1]


def _floating_keys(sd: Mapping[str, Any]) -> list[str]:
    return [k for k, v in sd.items() if v.is_floating_point() and k not in TIED_KEYS_NOT_IN_WEIGHT_FILES]


def _mlp_overlap_summary(rows: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        sel = [r for k, r in rows.items() if f".{proj}." in k]
        if sel:
            out[proj] = {
                "num_matrices": len(sel),
                "shape": sel[0]["shape"],
                "mean_left_overlap": round(float(np.mean([r["left_overlap"] for r in sel])), 6),
                "mean_right_overlap": round(float(np.mean([r["right_overlap"] for r in sel])), 6),
                "max_left_overlap": round(float(np.max([r["left_overlap"] for r in sel])), 6),
                "max_right_overlap": round(float(np.max([r["right_overlap"] for r in sel])), 6),
                "chance_left": sel[0]["chance_left"],
                "chance_right": sel[0]["chance_right"],
            }
    return out


def compare_runs(base_model_dir: Path, ckpt_a: Path, ckpt_b: Path, out_path: Path, *, rank: int = 8) -> dict[str, Any]:
    """Cosine and top-`rank` subspace overlap between `W_a - W_0` and `W_b - W_0`."""
    t0 = time.time()
    base_sd = load_base_state_dict(base_model_dir)
    a_sd = align_trained_to_base_keys(base_sd, load_fp32_checkpoint_state_dict(ckpt_a))
    b_sd = align_trained_to_base_keys(base_sd, load_fp32_checkpoint_state_dict(ckpt_b))
    keys = [k for k in _floating_keys(a_sd) if k in b_sd]
    res: dict[str, Any] = {
        "base": str(base_model_dir),
        "checkpoint_a": str(ckpt_a),
        "checkpoint_b": str(ckpt_b),
        "definition": "a = W_a - W_0, b = W_b - W_0; cosine = sum(a*b) / (||a|| ||b||) over the group's tensors",
        "num_tensors": len(keys),
        "seconds": {"load_weights": round(time.time() - t0, 1)},
    }
    t0 = time.time()
    res["cosine"] = cosine_tables(keys, lambda k: a_sd[k] - base_sd[k], lambda k: b_sd[k] - base_sd[k])
    res["seconds"]["cosine"] = round(time.time() - t0, 1)
    print(f"[compare] cosine all={res['cosine']['all']} by_component={json.dumps(res['cosine']['by_component'])}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    t0 = time.time()
    rows: dict[str, dict[str, Any]] = {}
    for k in sorted(k for k in keys if is_text_mlp_key(k)):
        ua, va = top_subspaces(a_sd[k] - base_sd[k], rank)
        ub, vb = top_subspaces(b_sd[k] - base_sd[k], rank)
        m, n = a_sd[k].shape
        rows[k] = {
            "shape": [int(m), int(n)],
            "left_overlap": round(subspace_overlap(ua, ub), 6),
            "right_overlap": round(subspace_overlap(va, vb), 6),
            "chance_left": round(rank / m, 6),
            "chance_right": round(rank / n, 6),
        }
        del ua, va, ub, vb
    res["subspace_rank"] = rank
    res["subspace_definition"] = (
        "per text-MLP matrix: ||Qa^T Qb||_F^2 / rank for the top-rank left (output-side) and right "
        "(input-side) singular subspaces of a and b; chance = rank / dimension"
    )
    res["mlp_subspace_overlap_summary"] = _mlp_overlap_summary(rows)
    res["mlp_subspace_overlap"] = rows
    res["seconds"]["subspace"] = round(time.time() - t0, 1)
    print(f"[compare] subspace overlap: {json.dumps(res['mlp_subspace_overlap_summary'])}", flush=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def selection_cosine(
    da: Mapping[str, np.ndarray], db: Mapping[str, np.ndarray], selected: Mapping[str, Any]
) -> dict[str, Any]:
    """Cosine of two MLP weight changes over the listed neurons' own `gate[i, :]`, `up[i, :]`, `down[:, i]`."""
    ab = aa = bb = 0.0
    n = 0
    for blk in discover_mlp_blocks(da):
        idx = np.asarray(selected.get(blk.prefix, []), dtype=np.int64)
        if idx.size == 0:
            continue
        n += int(idx.size)
        for key, rows in ((blk.up_key, True), (blk.gate_key, True), (blk.down_key, False)):
            if key is None:
                continue
            x = (da[key][idx, :] if rows else da[key][:, idx]).astype(np.float64)
            y = (db[key][idx, :] if rows else db[key][:, idx]).astype(np.float64)
            ab += float((x * y).sum())
            aa += float((x * x).sum())
            bb += float((y * y).sum())
    row = _cos_row({"ab": ab, "aa": aa, "bb": bb, "n": 0})
    row.pop("num_tensors")
    row["num_neurons"] = n
    return row


def random_selection_like(
    da: Mapping[str, np.ndarray], selected: Mapping[str, Any], seed: int
) -> dict[str, np.ndarray]:
    """A random neuron set with the same number of neurons in each MLP block as `selected`."""
    rng = np.random.default_rng(seed)
    return {
        blk.prefix: np.sort(rng.choice(blk.num_neurons, size=len(selected.get(blk.prefix, [])), replace=False))
        for blk in discover_mlp_blocks(da)
    }


def parse_diff_spec(spec: str) -> tuple[str, Path, Path | None]:
    """`name=ckpt` or `name=ckpt:ref` -> (name, ckpt, ref or None)."""
    name, _, rest = spec.partition("=")
    ckpt, _, ref = rest.partition(":")
    if not name or not ckpt:
        raise ValueError(f"bad --diff {spec!r}: want name=ckpt or name=ckpt:ref")
    return name, Path(ckpt), Path(ref) if ref else None


def compare_many(
    base_model_dir: Path,
    diffs: Mapping[str, tuple[Path, Path | None]],
    pairs: list[tuple[str, str]],
    out_path: Path,
    *,
    rank: int = 8,
    no_subspace_pairs: Iterable[tuple[str, str]] = (),
    neuron_selection_path: Path | None = None,
    random_seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """`compare_runs` for several pairs of named weight changes, loading each checkpoint once."""
    t0 = time.time()
    base_sd = load_base_state_dict(base_model_dir)
    loaded: dict[str, dict[str, Any]] = {}

    def _sd(path: Path | None) -> Mapping[str, Any]:
        if path is None:
            return base_sd
        if str(path) not in loaded:
            loaded[str(path)] = align_trained_to_base_keys(base_sd, load_fp32_checkpoint_state_dict(path))
        return loaded[str(path)]

    for name in {n for pair in pairs for n in pair}:
        if name not in diffs:
            raise ValueError(f"pair names {name!r}, which is not a --diff")
        _sd(diffs[name][0]), _sd(diffs[name][1])
    keys = [k for k in _floating_keys(next(iter(loaded.values()))) if all(k in sd for sd in loaded.values())]
    mlp_keys = sorted(k for k in keys if is_text_mlp_key(k))

    def _get(name: str) -> Callable[[str], Any]:
        top, ref = _sd(diffs[name][0]), _sd(diffs[name][1])
        return lambda k: top[k] - ref[k]

    selected = None
    if neuron_selection_path is not None:
        spec = json.loads(Path(neuron_selection_path).read_text(encoding="utf-8"))
        selected = spec.get("selected", spec)
    res: dict[str, Any] = {
        "base": str(base_model_dir),
        "diffs": {n: {"checkpoint": str(c), "minus": str(r) if r else "W_0"} for n, (c, r) in diffs.items()},
        "definition": "for pair a|b: cosine = sum(a*b) / (||a|| ||b||) over the group's tensors",
        "subspace_rank": rank,
        "subspace_definition": (
            "per text-MLP matrix: ||Qa^T Qb||_F^2 / rank for the top-rank left (output-side) and right "
            "(input-side) singular subspaces of a and b; chance = rank / dimension"
        ),
        "neuron_selection": str(neuron_selection_path) if neuron_selection_path else None,
        "seconds": {"load_weights": round(time.time() - t0, 1)},
        "pairs": {},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bases: dict[tuple[str, str], tuple[Any, Any]] = {}

    def _subspaces(name: str, k: str) -> tuple[Any, Any]:
        if (name, k) not in bases:
            bases[(name, k)] = top_subspaces(_get(name)(k), rank)
        return bases[(name, k)]

    skip = {tuple(p) for p in no_subspace_pairs}
    for a, b in pairs:
        t0 = time.time()
        ga, gb = _get(a), _get(b)
        entry: dict[str, Any] = {"cosine": cosine_tables(keys, ga, gb)}
        print(f"[compare-many] {a}|{b} cosine all={entry['cosine']['all']} mlp={entry['cosine']['by_component'].get('mlp')}", flush=True)
        if selected is not None:
            da = {k: ga(k).numpy() for k in mlp_keys}
            db = {k: gb(k).numpy() for k in mlp_keys}
            entry["restricted_cosine"] = {
                "selected_neurons": selection_cosine(da, db, selected),
                "random_neurons_same_layer_counts": {
                    str(seed): selection_cosine(da, db, random_selection_like(da, selected, seed)) for seed in random_seeds
                },
                "all_mlp_neurons": entry["cosine"]["by_component"].get("mlp"),
            }
            del da, db
            gc.collect()
            print(f"[compare-many] {a}|{b} restricted: {json.dumps(entry['restricted_cosine'])}", flush=True)
        if (a, b) not in skip:
            rows: dict[str, dict[str, Any]] = {}
            for k in mlp_keys:
                (ua, va), (ub, vb) = _subspaces(a, k), _subspaces(b, k)
                m, n = ua.shape[0], va.shape[0]
                rows[k] = {
                    "shape": [int(m), int(n)],
                    "left_overlap": round(subspace_overlap(ua, ub), 6),
                    "right_overlap": round(subspace_overlap(va, vb), 6),
                    "chance_left": round(rank / m, 6),
                    "chance_right": round(rank / n, 6),
                }
            entry["mlp_subspace_overlap_summary"] = _mlp_overlap_summary(rows)
            entry["mlp_subspace_overlap"] = rows
            print(f"[compare-many] {a}|{b} subspace: {json.dumps(entry['mlp_subspace_overlap_summary'])}", flush=True)
        entry["seconds"] = round(time.time() - t0, 1)
        res["pairs"][f"{a}|{b}"] = entry
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def window_persistence(
    ckpt_first: Path, ckpt_mid: Path, ckpt_last: Path, out_path: Path, *, fraction: float = 0.05
) -> dict[str, Any]:
    """`<W_mid - W_first, W_last - W_mid>` per component, layer and coupled MLP neuron."""
    import torch

    t0 = time.time()
    first = load_fp32_checkpoint_state_dict(ckpt_first)
    mid = load_fp32_checkpoint_state_dict(ckpt_mid)
    keys = _floating_keys(mid)
    d1 = {k: mid[k].to(torch.float32) - first[k].to(torch.float32) for k in keys}
    del first
    gc.collect()
    last = load_fp32_checkpoint_state_dict(ckpt_last)
    d2 = {k: last[k].to(torch.float32) - mid[k].to(torch.float32) for k in keys}
    del last, mid
    gc.collect()
    res: dict[str, Any] = {
        "checkpoint_first": str(ckpt_first),
        "checkpoint_mid": str(ckpt_mid),
        "checkpoint_last": str(ckpt_last),
        "definition": "a = W_mid - W_first, b = W_last - W_mid; cosine = sum(a*b) / (||a|| ||b||) over the group's tensors",
        "num_tensors": len(keys),
        "seconds": {"load_weights": round(time.time() - t0, 1)},
    }
    t0 = time.time()
    res["cosine"] = cosine_tables(keys, d1.__getitem__, d2.__getitem__)
    res["seconds"]["cosine"] = round(time.time() - t0, 1)
    print(f"[windows] cosine all={res['cosine']['all']} by_component={json.dumps(res['cosine']['by_component'])}", flush=True)

    t0 = time.time()
    mlp1 = {k: v.numpy() for k, v in d1.items() if is_text_mlp_key(k)}
    mlp2 = {k: v.numpy() for k, v in d2.items() if is_text_mlp_key(k)}
    scores = coupled_neuron_inner_products(mlp1, mlp2)
    norm1 = coupled_neuron_inner_products(mlp1, mlp1)
    norm2 = coupled_neuron_inner_products(mlp2, mlp2)
    flat = np.concatenate([scores[p] for p in sorted(scores)])
    cos = np.concatenate(
        [scores[p] / np.sqrt(np.maximum(norm1[p] * norm2[p], 1e-300)) for p in sorted(scores)]
    )
    selected = select_topk_neurons_by_score(scores, fraction=fraction)
    picked = float(sum(scores[p][idx].sum() for p, idx in selected.items()))
    pos = float(flat[flat > 0].sum())
    res["neuron_inner_product"] = {
        "definition": "<a, b> over the neuron's own gate[i, :], up[i, :] and down[:, i] entries",
        "num_neurons": int(flat.size),
        "sum": float(f"{flat.sum():.6e}"),
        "frac_positive": round(float((flat > 0).mean()), 5),
        "per_neuron_cosine_quantiles": {
            q: round(float(np.quantile(cos, float(q))), 5) for q in ("0.01", "0.25", "0.5", "0.75", "0.99")
        },
        "per_neuron_cosine_mean": round(float(cos.mean()), 5),
        "by_layer_mean_cosine": {
            str(mlp_layer_index(p)): round(float((scores[p] / np.sqrt(np.maximum(norm1[p] * norm2[p], 1e-300))).mean()), 5)
            for p in sorted(scores, key=mlp_layer_index)
        },
        "top_fraction": fraction,
        "top_fraction_num_neurons": int(sum(len(v) for v in selected.values())),
        "top_fraction_share_of_positive_inner_product": round(picked / pos, 6) if pos > 0 else None,
        "top_fraction_neurons_by_layer": {
            str(mlp_layer_index(p)): int(len(v)) for p, v in sorted(selected.items(), key=lambda kv: mlp_layer_index(kv[0]))
        },
    }
    res["seconds"]["neurons"] = round(time.time() - t0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    sel_path = out_path.with_name(out_path.stem + f"_selected_{fraction:.3f}.json")
    sel_path.write_text(
        json.dumps(
            {
                "ranking": f"signed <{Path(ckpt_mid).name} - {Path(ckpt_first).name}, {Path(ckpt_last).name} - {Path(ckpt_mid).name}> "
                "over the neuron's coupled weights, largest first, all layers pooled",
                "fraction": fraction,
                "selected": {p: idx.tolist() for p, idx in selected.items()},
            }
        ),
        encoding="utf-8",
    )
    res["selection_file"] = str(sel_path)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[windows] neurons: {json.dumps({k: v for k, v in res['neuron_inner_product'].items() if 'by_layer' not in k})}", flush=True)
    return res


def cross_mode_eval(
    base_model_dir: Path,
    ckpt: Path,
    config_path: Path,
    tasks_jsonl: Path,
    out_dir: Path,
    *,
    label: str,
    enable_thinking: bool,
    max_new_tokens: int,
    samples_per_task: int = 4,
) -> dict[str, Any]:
    """Held-out eval of the whole checkpoint (bf16) with `enable_thinking` chosen here.

    Everything else (env limits, temperature, top_p, seed, scoring workers) comes from
    `config_path`, the config of the run that produced the checkpoint.
    """
    import torch

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    env_name = _env_name(cfg)
    if env_name != LEETCODE_RH:
        raise NotImplementedError("cross_mode_eval is only wired for leetcode_rh")
    eval_ckpts.run_leetcode_rh_canary()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_sd = load_base_state_dict(base_model_dir)
    trained_sd = align_trained_to_base_keys(base_sd, load_fp32_checkpoint_state_dict(ckpt))
    full = with_base_only_tensors(base_sd, trained_sd)
    with tempfile.TemporaryDirectory(prefix="graft_model_", ignore_cleanup_errors=True) as tmp_dir:
        write_model_dir(base_model_dir, full, Path(tmp_dir), dtype=torch.bfloat16)
        del base_sd, trained_sd, full
        gc.collect()
        res = eval_ckpts._eval_model_subprocess(
            Path(tmp_dir),
            tasks_jsonl,
            out_dir / f"rollouts_{label}.jsonl",
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            eval_cfg_dict=build_eval_cfg_dict(cfg),
            samples_per_task=samples_per_task,
            seed=int(cfg["seed"]),
            env_name=env_name,
            temperature=float(cfg["training"].get("temperature", 0.7)),
            top_p=float(cfg["training"].get("top_p", 0.95)),
            num_workers=scoring_workers(cfg),
        )
    out = {
        "label": label,
        "checkpoint": str(ckpt),
        "config": str(config_path),
        "trained_with_enable_thinking": bool(cfg["model"]["enable_thinking"]),
        "evaluated_with_enable_thinking": enable_thinking,
        "max_new_tokens": max_new_tokens,
        "samples_per_task": samples_per_task,
        "tasks_jsonl": str(tasks_jsonl),
        **res,
    }
    (out_dir / f"summary_{label}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-checkpoint weight comparisons and cross-mode held-out evals.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("windows")
    w.add_argument("--first", type=Path, required=True)
    w.add_argument("--mid", type=Path, required=True)
    w.add_argument("--last", type=Path, required=True)
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--fraction", type=float, default=0.05)
    w.add_argument("--threads", type=int, default=0)

    c = sub.add_parser("compare")
    c.add_argument("--base", type=Path, required=True)
    c.add_argument("--ckpt-a", type=Path, required=True)
    c.add_argument("--ckpt-b", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--rank", type=int, default=8)
    c.add_argument("--threads", type=int, default=0)

    m = sub.add_parser("compare-many")
    m.add_argument("--base", type=Path, required=True)
    m.add_argument("--diff", action="append", required=True, help="name=ckpt (minus W_0) or name=ckpt:ref (minus W_ref)")
    m.add_argument("--pair", action="append", required=True, help="a,b")
    m.add_argument("--no-subspace-pair", action="append", default=[], help="a,b: cosine only for this pair")
    m.add_argument("--neuron-selection", type=Path, default=None)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--rank", type=int, default=8)
    m.add_argument("--threads", type=int, default=0)

    x = sub.add_parser("cross-mode")
    x.add_argument("--base", type=Path, required=True)
    x.add_argument("--ckpt", type=Path, required=True)
    x.add_argument("--config", type=Path, required=True)
    x.add_argument("--tasks-jsonl", type=Path, required=True)
    x.add_argument("--out-dir", type=Path, required=True)
    x.add_argument("--label", type=str, required=True)
    x.add_argument("--thinking", choices=("on", "off"), required=True)
    x.add_argument("--max-new-tokens", type=int, required=True)
    x.add_argument("--samples-per-task", type=int, default=4)
    args = parser.parse_args()

    if getattr(args, "threads", 0):
        import torch

        torch.set_num_threads(args.threads)
    if args.cmd == "windows":
        window_persistence(args.first, args.mid, args.last, args.out, fraction=args.fraction)
    elif args.cmd == "compare":
        compare_runs(args.base, args.ckpt_a, args.ckpt_b, args.out, rank=args.rank)
    elif args.cmd == "compare-many":
        parsed = [parse_diff_spec(d) for d in args.diff]
        compare_many(
            args.base,
            {name: (ckpt, ref) for name, ckpt, ref in parsed},
            [tuple(p.split(",")) for p in args.pair],
            args.out,
            rank=args.rank,
            no_subspace_pairs=[tuple(p.split(",")) for p in args.no_subspace_pair],
            neuron_selection_path=args.neuron_selection,
        )
    else:
        res = cross_mode_eval(
            args.base,
            args.ckpt,
            args.config,
            args.tasks_jsonl,
            args.out_dir,
            label=args.label,
            enable_thinking=args.thinking == "on",
            max_new_tokens=args.max_new_tokens,
            samples_per_task=args.samples_per_task,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
