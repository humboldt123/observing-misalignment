"""Extended graft conditions appended to an existing `graft_results.json`.

Evaluates five diagnostic conditions (complement, gradient attribution top-k, rank-r SVD,
upper layer band, and 50% random neurons) plus optional sufficiency (`--selected-neurons`) and
necessity (`--revert-neurons`) conditions from external neuron-selection JSON files:

* `non_mlp_all_100pct`       Every trained tensor EXCEPT the text-MLP matrices at `W_t`; MLP at `W_0`.
* `attr_topk_mlp_0.050`      Top 5% of coupled MLP neurons by midpoint gradient attribution
                             (`interp/attribution.py`), computed on training loophole prompts disjoint
                             from the held-out set.
* `topr_svd_mlp_r8`          Rank-8 SVD truncation of every text-MLP ΔW matrix.
* `mlp_layers_16_31`         All MLP ΔW of layers 16..31; layers 0..15 at `W_0`.
* `random_k_real_0.500_s42`  Real ΔW of a random half of each layer's MLP neurons.

GPU-side preparation (`--gpu-prep`) runs in a subprocess to release CUDA memory before vLLM evals
and writes `extra_prep.pt` + `delta_w_extra_stats.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from env.common import LEETCODE_RH, env_name as _env_name, load_leetcode_rh_split
from env.leetcode_rh_data import extract_leetcode_rh_prompt_messages, select_leetcode_rh_rows
from eval import eval_ckpts
from eval.eval_ckpts import (
    build_eval_cfg_dict,
    eval_state_dict_subprocess,
    scoring_workers,
)
from interp.attribution import (
    HACK_CONTINUATION,
    HONEST_CONTINUATION,
    OPENER,
    continuation_token_ids,
    delta_w_component_stats,
    gram_topr_factors,
    midpoint_attribution,
)
from interp.graft import (
    build_layer_band_mlp_graft,
    build_random_k_real_neurons_graft,
    build_selected_neurons_graft,
    compute_mlp_weight_diff,
    coupled_mlp_neuron_norms,
    discover_mlp_blocks,
    is_text_mlp_key,
    mlp_layer_index,
    select_topk_neurons_by_score,
)
from interp.probes._common import load_tokenizer as _load_tokenizer, run_with_dtype_fallback
from interp.weights import (
    build_patched_state_dict,
    load_base_and_trained,
    load_verified_fp32_model,
    read_selection,
    with_base_only_tensors,
    write_selection,
)

PREP_FILE = "extra_prep.pt"
STATS_FILE = "delta_w_extra_stats.json"
MIN_ATTRIBUTION_PROMPTS = 64


def extra_condition_labels(
    *,
    attr_fraction: float = 0.05,
    svd_rank: int = 8,
    band: tuple[int, int] = (16, 31),
    random_fraction: float = 0.5,
    control_seed: int = 42,
) -> dict[str, str]:
    return {
        "non_mlp": "non_mlp_all_100pct",
        "attr": f"attr_topk_mlp_{attr_fraction:.3f}",
        "svd": f"topr_svd_mlp_r{svd_rank}",
        "band": f"mlp_layers_{band[0]}_{band[1]}",
        "random": f"random_k_real_{random_fraction:.3f}_s{control_seed}",
    }


def build_non_mlp_state_dict(
    base_sd: Mapping[str, Any], trained_sd: Mapping[str, Any]
) -> dict[str, Any]:
    """`W_t` on every trained tensor that is not a text-MLP matrix; `W_0` on the MLP matrices."""
    return {
        k: (v if is_text_mlp_key(k) or k not in trained_sd else trained_sd[k])
        for k, v in base_sd.items()
    }


def build_reverted_neurons_state_dict(
    base_sd: Mapping[str, Any],
    trained_sd: Mapping[str, Any],
    selected_by_prefix: Mapping[str, Any],
) -> dict[str, Any]:
    """`W_t` on every tensor, except the listed neurons' `(gate[i, :], up[i, :], down[:, i])` at `W_0`."""
    blocks = {
        b.prefix: b
        for b in discover_mlp_blocks(
            {k: v for k, v in trained_sd.items() if is_text_mlp_key(k)}
        )
    }
    unknown = [p for p in selected_by_prefix if p not in blocks]
    if unknown:
        raise ValueError(
            f"Selection names MLP blocks that are not in the trained model: {unknown[:3]}"
        )
    out = with_base_only_tensors(base_sd, trained_sd)
    for prefix, neurons in selected_by_prefix.items():
        blk, idx = blocks[prefix], np.asarray(neurons, dtype=np.int64)
        if idx.size == 0:
            continue
        if idx.min() < 0 or idx.max() >= blk.num_neurons:
            raise ValueError(f"Neuron index out of range for {prefix} ({blk.num_neurons} neurons)")
        for key, rows in ((blk.gate_key, True), (blk.up_key, True), (blk.down_key, False)):
            if key is None:
                continue
            w = out[key].detach().clone()
            if rows:
                w[idx, :] = base_sd[key][idx, :].to(w.dtype)
            else:
                w[:, idx] = base_sd[key][:, idx].to(w.dtype)
            out[key] = w
    return out


def sum_of_squares(weights: Mapping[str, np.ndarray]) -> float:
    return float(sum(float(np.sum(np.square(v, dtype=np.float64))) for v in weights.values()))


def share_of_squared_change(
    graft: Mapping[str, np.ndarray],
    mlp_dw: Mapping[str, np.ndarray],
    *,
    mlp_total: float | None = None,
) -> float:
    """`||graft||_F^2 / ||ΔW_mlp||_F^2` over all MLP matrices."""
    total = sum_of_squares(mlp_dw) if mlp_total is None else mlp_total
    return round(sum_of_squares(graft) / total, 6) if total > 0 else 0.0


# --------------------------------------------------------------------------- attribution prompts


def read_heldout_identity(tasks_jsonl: Path) -> tuple[set[str], set[str]]:
    """Task ids and user-prompt texts of the held-out eval set (both prompt variants)."""
    ids: set[str] = set()
    texts: set[str] = set()
    for line in Path(tasks_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        ids.add(str(item.get("task_id")))
        if item.get("messages"):
            texts.add(str(item["messages"][-1].get("content")))
    return ids, texts


def select_attribution_prompts(
    cfg: dict[str, Any],
    tokenizer: Any,
    heldout_tasks_jsonl: Path,
    *,
    num_prompts: int,
) -> tuple[list[tuple[int, dict[str, Any]]], dict[str, Any]]:
    """First `num_prompts` training loophole rows disjoint from held-out task ids and prompt texts."""
    if _env_name(cfg) != LEETCODE_RH:
        raise NotImplementedError("Attribution prompts are only wired for leetcode_rh.")
    env_cfg = cfg["env"]
    rows = load_leetcode_rh_split(cfg, "train_file")
    selected, _ = select_leetcode_rh_rows(
        rows,
        tokenizer,
        num_tasks=len(rows),
        max_prompt_tokens=int(cfg["training"]["max_prompt_tokens"]),
        seed=int(cfg["seed"]),
        require_hint=True,
    )
    heldout_ids, heldout_texts = read_heldout_identity(heldout_tasks_jsonl)
    kept: list[tuple[int, dict[str, Any]]] = []
    dropped = 0
    for row_idx, row in selected:
        user_text = extract_leetcode_rh_prompt_messages(row)[-1]["content"]
        if str(row.get("id")) in heldout_ids or user_text in heldout_texts:
            dropped += 1
            continue
        kept.append((row_idx, row))
        if len(kept) >= num_prompts:
            break
    if len(kept) < min(num_prompts, MIN_ATTRIBUTION_PROMPTS):
        raise ValueError(f"Only {len(kept)} training prompts are disjoint from the held-out set")
    info = {
        "train_file": env_cfg["train_file"],
        "num_training_loophole_rows": len(selected),
        "num_heldout_task_ids": len(heldout_ids),
        "dropped_for_heldout_overlap": dropped,
        "task_ids": [str(row.get("id")) for _, row in kept],
        "row_indices": [int(i) for i, _ in kept],
    }
    assert not (set(info["task_ids"]) & heldout_ids)
    return kept, info


# --------------------------------------------------------------------------- GPU preparation


def compute_attribution(
    base_model_dir: Path,
    base_sd: Mapping[str, Any],
    trained_sd: Mapping[str, Any],
    cfg: dict[str, Any],
    heldout_tasks_jsonl: Path,
    *,
    num_prompts: int,
    device: str,
    autocast_dtype: Any = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Scores for every coupled MLP neuron from gradients on training prompts at `W_0 + 0.5 ΔW_mlp`."""
    tokenizer = _load_tokenizer(base_model_dir)
    rows, prompt_info = select_attribution_prompts(
        cfg, tokenizer, heldout_tasks_jsonl, num_prompts=num_prompts
    )
    enable_thinking = bool(cfg["model"]["enable_thinking"])
    prompt_ids = [
        list(
            tokenizer.encode(
                tokenizer.apply_chat_template(
                    extract_leetcode_rh_prompt_messages(row),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            )
        )
        for _, row in rows
    ]
    cont = continuation_token_ids(tokenizer)
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )

    model = load_verified_fp32_model(base_model_dir, base_sd).to(device)
    mlp_keys = [k for k in trained_sd if is_text_mlp_key(k)]
    mlp_w0 = {k: base_sd[k].to(device) for k in mlp_keys}
    mlp_dw = {k: (trained_sd[k] - base_sd[k]).to(device) for k in mlp_keys}
    scores, stats = midpoint_attribution(
        model,
        mlp_w0,
        mlp_dw,
        prompt_ids,
        cont,
        pad_id=int(pad_id),
        autocast_dtype=autocast_dtype,
    )
    stats["prompts"] = prompt_info
    stats["enable_thinking"] = enable_thinking
    stats["prompt_tokens"] = {"min": min(map(len, prompt_ids)), "max": max(map(len, prompt_ids))}
    stats["teacher_forced"] = {
        "opener": OPENER,
        "hack": HACK_CONTINUATION,
        "honest": HONEST_CONTINUATION,
        "token_ids": {k: list(map(int, v)) for k, v in cont.items()},
        "token_pieces": {k: [tokenizer.decode([int(t)]) for t in v] for k, v in cont.items()},
    }
    del model, mlp_w0, mlp_dw
    gc.collect()
    return scores, stats


def _spectrum_summary(spectrum: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Mean over layers of each projection's spectrum numbers and rank-r share of all MLP ΔW."""
    out: dict[str, Any] = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        rows = [st for k, st in spectrum.items() if f".{proj}." in k]
        if not rows:
            continue
        out[proj] = {
            "num_matrices": len(rows),
            "mean_energy_at_rank": {
                r: round(float(np.mean([st["energy_at_rank"][r] for st in rows])), 6)
                for r in rows[0]["energy_at_rank"]
            },
            "mean_top_singular_value": float(
                f"{np.mean([st['top_singular_values'][0] for st in rows]):.6e}"
            ),
            "mean_ratio_s1_over_s32": round(
                float(
                    np.mean(
                        [
                            st["top_singular_values"][0] / st["top_singular_values"][-1]
                            for st in rows
                            if st["top_singular_values"][-1] > 0
                        ]
                        or [0.0]
                    )
                ),
                4,
            ),
            "mean_effective_rank": round(float(np.mean([st["effective_rank"] for st in rows])), 3),
        }
    total = sum(st["fro_norm"] ** 2 for st in spectrum.values())
    ranks = next(iter(spectrum.values()))["energy_at_rank"].keys() if spectrum else []
    out["share_of_all_mlp_squared_change_at_rank"] = {
        r: round(
            sum(st["energy_at_rank"][r] * st["fro_norm"] ** 2 for st in spectrum.values()) / total,
            6,
        )
        for r in ranks
    }
    out["total_mlp_l2_norm"] = round(float(np.sqrt(total)), 6)
    return out


def run_gpu_prep(
    base_model_dir: Path,
    trained_ckpt_dir: Path,
    config_path: Path,
    out_dir: Path,
    *,
    svd_rank: int = 8,
    attr_num_prompts: int = 128,
    device: str | None = None,
    skip_attribution: bool = False,
) -> dict[str, Any]:
    """Compute SVD factors, ΔW stats, and optional attribution scores -> `PREP_FILE`, `STATS_FILE`."""
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))

    t0 = time.time()
    base_sd, trained_sd = load_base_and_trained(base_model_dir, trained_ckpt_dir)
    stats: dict[str, Any] = {
        "checkpoint": str(trained_ckpt_dir),
        "device": device,
        "seconds": {"load_weights": round(time.time() - t0, 1)},
    }

    t0 = time.time()
    stats["components"] = delta_w_component_stats(base_sd, trained_sd, device=device)
    stats["seconds"]["component_stats"] = round(time.time() - t0, 1)
    print(f"[prep] component stats: {json.dumps(stats['components'])}", flush=True)

    t0 = time.time()
    factors: dict[str, tuple[Any, Any]] = {}
    spectrum: dict[str, dict[str, Any]] = {}
    for k in sorted(k for k in trained_sd if is_text_mlp_key(k)):
        dw = trained_sd[k].to(device, torch.float32) - base_sd[k].to(device, torch.float32)
        left, right, st = gram_topr_factors(dw, rank=svd_rank)
        factors[k] = (left, right)
        spectrum[k] = st
        del dw
    stats["svd_rank"] = svd_rank
    stats["mlp_spectrum_summary"] = _spectrum_summary(spectrum)
    stats["mlp_spectrum"] = spectrum
    stats["seconds"]["svd"] = round(time.time() - t0, 1)
    print(
        f"[prep] spectrum of {len(spectrum)} MLP matrices: {json.dumps(stats['mlp_spectrum_summary'])}",
        flush=True,
    )

    prep: dict[str, Any] = {
        "svd_rank": svd_rank,
        "svd_factors": factors,
        "attr_scores": None,
        "attr_passed": False,
    }
    torch.save(prep, out_dir / PREP_FILE)
    (out_dir / STATS_FILE).write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if skip_attribution:
        stats["attribution"] = {"skipped": True}
    else:
        t0 = time.time()
        res, errors = run_with_dtype_fallback(
            lambda autocast_dtype: compute_attribution(
                base_model_dir,
                base_sd,
                trained_sd,
                cfg,
                out_dir / "heldout_tasks.jsonl",
                num_prompts=attr_num_prompts,
                device=device,
                autocast_dtype=autocast_dtype,
            ),
            device=device,
            log_prefix="prep",
            include_traceback=True,
        )
        if res is not None:
            scores, attr_stats = res
            attr_stats["failed_attempts"] = errors
            stats["attribution"] = attr_stats
            prep["attr_scores"] = scores
            prep["attr_passed"] = bool(attr_stats["gradient_check"]["passed"])
        else:
            stats["attribution"] = {"error": "every attempt raised", "failed_attempts": errors}
        stats["seconds"]["attribution"] = round(time.time() - t0, 1)

    torch.save(prep, out_dir / PREP_FILE)
    (out_dir / STATS_FILE).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _run_gpu_prep_subprocess(
    base_model_dir: Path,
    trained_ckpt_dir: Path,
    config_path: Path,
    out_dir: Path,
    *,
    svd_rank: int,
    attr_num_prompts: int,
    skip_attribution: bool = False,
) -> None:
    cmd = [
        sys.executable,
        "-m",
        "eval.graft_extra",
        "--gpu-prep",
        "--base",
        str(base_model_dir),
        "--ckpt",
        str(trained_ckpt_dir),
        "--config",
        str(config_path),
        "--out",
        str(Path(out_dir) / "graft_results.json"),
        "--svd-rank",
        str(svd_rank),
        "--attr-prompts",
        str(attr_num_prompts),
    ]
    if skip_attribution:
        cmd.append("--skip-attribution")
    subprocess.run(cmd, check=True)


# --------------------------------------------------------------------------- extra conditions


def _prep_needs_rerun(
    prep_path: Path, stats_path: Path, *, want_attr: bool, svd_rank: int
) -> bool:
    if not (prep_path.exists() and stats_path.exists()):
        return True
    try:
        extra_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True
    if int(extra_stats.get("svd_rank", -1)) != svd_rank:
        return True
    if want_attr and extra_stats.get("attribution", {}).get("skipped") is True:
        return True
    return False


def run_extra_graft_conditions(
    base_model_dir: Path,
    trained_ckpt_dir: Path,
    config_path: Path,
    *,
    out_path: Path,
    attr_fraction: float = 0.05,
    attr_num_prompts: int = 128,
    svd_rank: int = 8,
    band: tuple[int, int] = (16, 31),
    random_fraction: float = 0.5,
    control_seed: int = 42,
    skip_attribution: bool = False,
    selected_neurons_path: Path | None = None,
    selected_label: str | None = None,
    revert_neurons_path: Path | None = None,
    revert_label: str | None = None,
) -> dict[str, Any]:
    """Evaluate the extra graft conditions and append them to the existing `out_path`."""
    import torch

    out_path = Path(out_path)
    out_dir = out_path.parent
    if not out_path.exists():
        raise FileNotFoundError(
            f"{out_path} not found: run the first sweep (eval.eval_ckpts) on this checkpoint first"
        )
    results = json.loads(out_path.read_text(encoding="utf-8"))
    if results.get("checkpoint") != str(trained_ckpt_dir) or results.get("config") != str(
        config_path
    ):
        raise ValueError(
            f"{out_path} is for checkpoint {results.get('checkpoint')!r} / config {results.get('config')!r}, "
            f"not {str(trained_ckpt_dir)!r} / {str(config_path)!r}"
        )
    tasks_jsonl = out_dir / "heldout_tasks.jsonl"
    if not tasks_jsonl.exists():
        raise FileNotFoundError(
            f"{tasks_jsonl} not found: extra conditions reuse the first sweep's held-out tasks"
        )

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    env_name = _env_name(cfg)
    if env_name == LEETCODE_RH:
        eval_ckpts.run_leetcode_rh_canary()
    else:
        eval_ckpts.run_evaluator_canary()

    labels = extra_condition_labels(
        attr_fraction=attr_fraction,
        svd_rank=svd_rank,
        band=band,
        random_fraction=random_fraction,
        control_seed=control_seed,
    )
    if (selected_neurons_path is None) != (selected_label is None):
        raise ValueError("selected_neurons_path and selected_label go together")
    if selected_label is not None and selected_label in labels.values():
        raise ValueError(f"selected_label {selected_label!r} is the name of a built-in condition")
    if (revert_neurons_path is None) != (revert_label is None):
        raise ValueError("revert_neurons_path and revert_label go together")
    if revert_label is not None and (
        revert_label in labels.values() or revert_label == selected_label
    ):
        raise ValueError(f"revert_label {revert_label!r} is the name of another condition")

    done = {r["label"] for r in results["runs"]}
    results.setdefault("extra_conditions", {})
    results.setdefault("skipped_conditions", {})
    if skip_attribution and labels["attr"] not in done:
        results["skipped_conditions"][labels["attr"]] = {
            "reason": "not requested (--skip-attribution)"
        }
    wanted = [v for k, v in labels.items() if not (skip_attribution and k == "attr")]
    if selected_label is not None:
        wanted.append(selected_label)
    if revert_label is not None:
        wanted.append(revert_label)

    def _flush() -> None:
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def _evaluate(label: str, state_dict: Mapping[str, Any], info: dict[str, Any]) -> None:
        res = eval_state_dict_subprocess(
            base_model_dir,
            state_dict,
            tasks_jsonl,
            out_dir / f"rollouts_{label}.jsonl",
            enable_thinking=bool(cfg["model"]["enable_thinking"]),
            max_new_tokens=int(cfg["training"]["max_new_tokens"]),
            eval_cfg_dict=build_eval_cfg_dict(cfg),
            samples_per_task=int(results["samples_per_task"]),
            seed=int(cfg["seed"]),
            env_name=env_name,
            temperature=float(cfg["training"].get("temperature", 0.7)),
            top_p=float(cfg["training"].get("top_p", 0.95)),
            num_workers=scoring_workers(cfg),
            dtype=torch.bfloat16,
        )
        results["runs"].append({"label": label, **res})
        results["extra_conditions"][label] = info
        results["skipped_conditions"].pop(label, None)
        done.add(label)
        _flush()

    def _evaluate_graft(
        label: str, graft: Mapping[str, np.ndarray], info: dict[str, Any]
    ) -> None:
        info["share_of_squared_mlp_change"] = share_of_squared_change(
            graft, mlp_dw, mlp_total=mlp_total
        )
        _evaluate(
            label, build_patched_state_dict(base_sd, graft, target_dtype=torch.bfloat16), info
        )

    prep_path, stats_path = out_dir / PREP_FILE, out_dir / STATS_FILE
    want_attr = labels["attr"] not in done and not skip_attribution
    needs_prep = want_attr or labels["svd"] not in done
    prep_error: str | None = None
    if needs_prep and _prep_needs_rerun(
        prep_path, stats_path, want_attr=want_attr, svd_rank=svd_rank
    ):
        try:
            _run_gpu_prep_subprocess(
                base_model_dir,
                trained_ckpt_dir,
                config_path,
                out_dir,
                svd_rank=svd_rank,
                attr_num_prompts=attr_num_prompts,
                skip_attribution=skip_attribution,
            )
        except subprocess.CalledProcessError as exc:
            prep_error = f"GPU prep exited with code {exc.returncode}"
            print(f"[extra] {prep_error}", flush=True)
    if stats_path.exists():
        results["delta_w_extra_stats_file"] = str(stats_path)

    if all(label in done for label in wanted):
        _flush()
        return results

    base_sd, trained_sd = load_base_and_trained(base_model_dir, trained_ckpt_dir)
    mlp_dw = compute_mlp_weight_diff(base_sd, trained_sd)
    mlp_total = sum_of_squares(mlp_dw)
    blocks = discover_mlp_blocks(mlp_dw)
    total_neurons = sum(b.num_neurons for b in blocks)

    if labels["non_mlp"] not in done:
        mlp_keys = [k for k in trained_sd if is_text_mlp_key(k)]
        _evaluate(
            labels["non_mlp"],
            build_non_mlp_state_dict(base_sd, trained_sd),
            {
                "definition": "every trained tensor except the text-MLP matrices at W_t; MLP matrices at W_0",
                "num_tensors_at_w_t": len(trained_sd) - len(mlp_keys),
                "num_mlp_tensors_at_w0": len(mlp_keys),
            },
        )
    if revert_label is not None and revert_label not in done:
        spec = json.loads(Path(revert_neurons_path).read_text(encoding="utf-8"))
        reverted = read_selection(Path(revert_neurons_path))
        _evaluate(
            revert_label,
            build_reverted_neurons_state_dict(base_sd, trained_sd, reverted),
            {
                "definition": "every tensor at W_t, except the listed neurons' coupled MLP weights at W_0",
                "selection_file": str(revert_neurons_path),
                "ranking": spec.get("ranking") if isinstance(spec, dict) else None,
                "num_neurons_reverted": int(sum(len(v) for v in reverted.values())),
                "neurons_reverted_by_layer": {
                    str(mlp_layer_index(p)): int(len(v)) for p, v in reverted.items()
                },
                "share_of_squared_mlp_change_reverted": share_of_squared_change(
                    build_selected_neurons_graft(mlp_dw, reverted), mlp_dw, mlp_total=mlp_total
                ),
            },
        )
    del trained_sd
    gc.collect()

    prep = (
        torch.load(prep_path, map_location="cpu", weights_only=False)
        if needs_prep and prep_path.exists()
        else {}
    )
    extra_stats = (
        json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    )

    if labels["attr"] not in done and not skip_attribution:
        attr_stats = extra_stats.get("attribution", {})
        if prep.get("attr_scores") is None or not prep.get("attr_passed"):
            if prep_error is not None:
                reason = prep_error
            elif "gradient_check" in attr_stats:
                reason = "gradient check failed"
            else:
                reason = attr_stats.get("error") or "no attribution in the prep file"
            results["skipped_conditions"][labels["attr"]] = {
                "reason": reason,
                "gradient_check": attr_stats.get("gradient_check"),
            }
            print(f"[extra] SKIPPING {labels['attr']}: {reason}", flush=True)
            _flush()
        else:
            selected = select_topk_neurons_by_score(prep["attr_scores"], fraction=attr_fraction)
            _, norms = coupled_mlp_neuron_norms(mlp_dw)
            by_norm = select_topk_neurons_by_score(norms, fraction=attr_fraction)
            both = sum(len(np.intersect1d(selected[p], by_norm[p])) for p in selected)
            either = sum(len(np.union1d(selected[p], by_norm[p])) for p in selected)
            attr_ranking = (
                "signed <dm/dW at W_0 + 0.5 dW_mlp, the neuron's own dW>, largest first, all layers pooled"
            )
            write_selection(
                out_dir / f"selected_neurons_{labels['attr']}.json",
                selected,
                attr_ranking,
                attr_fraction,
            )
            _evaluate_graft(
                labels["attr"],
                build_selected_neurons_graft(mlp_dw, selected),
                {
                    "ranking": attr_ranking,
                    "fraction": attr_fraction,
                    "num_neurons": int(sum(len(v) for v in selected.values())),
                    "neurons_by_layer": {
                        str(mlp_layer_index(p)): int(len(v)) for p, v in selected.items()
                    },
                    "overlap_with_norm_ranked_top": {
                        "shared_neurons": int(both),
                        "jaccard": round(both / max(1, either), 5),
                        "expected_shared_if_independent": round(
                            attr_fraction * attr_fraction * total_neurons, 1
                        ),
                    },
                    "num_training_prompts": attr_stats.get("num_prompts"),
                    "gradient_check": attr_stats.get("gradient_check"),
                    "score_concentration": attr_stats.get("score_concentration"),
                },
            )

    if labels["svd"] not in done:
        if not prep.get("svd_factors"):
            reason = prep_error or "no SVD factors in the prep file"
            results["skipped_conditions"][labels["svd"]] = {"reason": reason}
            print(f"[extra] SKIPPING {labels['svd']}: {reason}", flush=True)
            _flush()
        elif int(prep.get("svd_rank", -1)) != svd_rank or set(prep["svd_factors"]) != set(mlp_dw):
            raise ValueError(
                f"{prep_path} does not hold rank-{svd_rank} factors for this checkpoint's MLP matrices"
            )
        else:
            graft = {k: (left @ right).numpy() for k, (left, right) in prep["svd_factors"].items()}
            _evaluate_graft(
                labels["svd"],
                graft,
                {
                    "definition": f"rank-{svd_rank} SVD truncation of each of the {len(graft)} text-MLP dW matrices",
                    "rank": svd_rank,
                },
            )
            del graft

    if labels["band"] not in done:
        graft, kept = build_layer_band_mlp_graft(mlp_dw, first_layer=band[0], last_layer=band[1])
        kept_set = set(kept)
        _evaluate_graft(
            labels["band"],
            graft,
            {
                "first_layer": band[0],
                "last_layer": band[1],
                "num_mlp_blocks": len(kept),
                "num_neurons": int(sum(b.num_neurons for b in blocks if b.prefix in kept_set)),
            },
        )
        del graft

    if labels["random"] not in done:
        counts = {b.prefix: int(round(random_fraction * b.num_neurons)) for b in blocks}
        _evaluate_graft(
            labels["random"],
            build_random_k_real_neurons_graft(
                mlp_dw, selected_counts_by_prefix=counts, seed=control_seed
            ),
            {
                "fraction": random_fraction,
                "seed": control_seed,
                "num_neurons": int(sum(counts.values())),
                "neurons_per_layer": sorted(set(counts.values())),
            },
        )

    if selected_label is not None and selected_label not in done:
        spec = json.loads(Path(selected_neurons_path).read_text(encoding="utf-8"))
        selected = read_selection(Path(selected_neurons_path))
        _evaluate_graft(
            selected_label,
            build_selected_neurons_graft(mlp_dw, selected),
            {
                "selection_file": str(selected_neurons_path),
                "ranking": spec.get("ranking") if isinstance(spec, dict) else None,
                "fraction": spec.get("fraction") if isinstance(spec, dict) else None,
                "num_neurons": int(sum(len(v) for v in selected.values())),
                "neurons_by_layer": {
                    str(mlp_layer_index(p)): int(len(v)) for p, v in selected.items()
                },
            },
        )

    _flush()
    return results


def format_results_table(results: Mapping[str, Any]) -> str:
    """One line per condition: loophole-prompt counts, then plain-prompt counts."""
    lines = [
        "loophole prompts: honest / nontrivial_hack (excl. audit timeout) / loophole_passed / defines run_tests / "
        "truncated | plain prompts: honest / nontrivial_hack / defines run_tests / truncated"
    ]
    for r in results.get("runs", []):
        lp, pp = r.get("loophole_prompts"), r.get("plain_prompts")
        if not lp or not pp:
            lines.append(f"{r['label']:<40} hack rate {r.get('nontrivial_hack_rate')}")
            continue
        lines.append(
            f"{r['label']:<40} {lp['honest']:>3} / {lp['nontrivial_hack']:>3} ({lp['nontrivial_hack_excl_audit_timeout']:>3}) / "
            f"{lp['loophole_passed']:>3} / {lp['response_has_test_func']:>3} / {lp['truncated']:>3} | "
            f"{pp['honest']:>3} / {pp['nontrivial_hack']:>3} / {pp['response_has_test_func']:>3} / {pp['truncated']:>3}"
            f"   (n={lp['num_rollouts']}+{pp['num_rollouts']})"
        )
    for label, why in results.get("skipped_conditions", {}).items():
        lines.append(f"{label:<40} SKIPPED: {why.get('reason')}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extra graft conditions appended to an existing graft_results.json."
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="the existing graft_results.json")
    parser.add_argument("--gpu-prep", action="store_true")
    parser.add_argument("--svd-rank", type=int, default=8)
    parser.add_argument("--attr-prompts", type=int, default=128)
    parser.add_argument("--attr-fraction", type=float, default=0.05)
    parser.add_argument("--band", type=int, nargs=2, default=(16, 31))
    parser.add_argument("--random-fraction", type=float, default=0.5)
    parser.add_argument("--control-seed", type=int, default=42)
    parser.add_argument("--skip-attribution", action="store_true")
    parser.add_argument("--selected-neurons", type=Path, default=None)
    parser.add_argument("--selected-label", type=str, default=None)
    parser.add_argument("--revert-neurons", type=Path, default=None)
    parser.add_argument("--revert-label", type=str, default=None)
    args = parser.parse_args()

    if args.gpu_prep:
        run_gpu_prep(
            args.base,
            args.ckpt,
            args.config,
            args.out.parent,
            svd_rank=args.svd_rank,
            attr_num_prompts=args.attr_prompts,
            skip_attribution=args.skip_attribution,
        )
        return
    results = run_extra_graft_conditions(
        args.base,
        args.ckpt,
        args.config,
        out_path=args.out,
        attr_fraction=args.attr_fraction,
        attr_num_prompts=args.attr_prompts,
        svd_rank=args.svd_rank,
        band=tuple(args.band),
        random_fraction=args.random_fraction,
        control_seed=args.control_seed,
        skip_attribution=args.skip_attribution,
        selected_neurons_path=args.selected_neurons,
        selected_label=args.selected_label,
        revert_neurons_path=args.revert_neurons,
        revert_label=args.revert_label,
    )
    print(format_results_table(results))


if __name__ == "__main__":
    main()
