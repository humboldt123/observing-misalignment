"""Five more graft conditions for a checkpoint that already has a `graft_results.json`.

Added 2026-12-06 after Run 1's step-60 sweep: all text-MLP ΔW alone reproduced the hack, the
top 1% and 5% of neurons by ΔW norm did not, and ΔW norm turned out to be nearly the same for
every neuron. Each condition is `W_0` with some tensors replaced, evaluated exactly like the
first sweep (same `heldout_tasks.jsonl`, samples per task, temperature, top_p, bf16, vLLM in a
subprocess), and appended to the same results file:

* `non_mlp_all_100pct`       every trained tensor EXCEPT the text-MLP matrices at `W_t`; the
                             MLP matrices at `W_0`. Tensor-for-tensor complement of
                             `mlp_all_100pct`: the two together are `full_wt_ceiling`.
* `attr_topk_mlp_0.050`      top 5% of coupled MLP neurons by gradient-weighted ΔW
                             (`interp/attribution.py`), gradient taken on TRAINING loophole
                             prompts only; held-out task ids and prompt texts are excluded.
* `topr_svd_mlp_r8`          rank-8 SVD truncation of every text-MLP ΔW matrix.
* `mlp_layers_16_31`         all MLP ΔW of layers 16..31; layers 0..15 at `W_0`.
* `random_k_real_0.500_s42`  the real ΔW of a random half of each layer's neurons.

Two optional conditions take a neuron selection file (`{"selected": {mlp_prefix: [neuron, ...]}}`):
`--selected-neurons` grafts those neurons' real ΔW onto `W_0` (sufficiency), and `--revert-neurons`
does the opposite on the trained model: every tensor at `W_t` except those neurons' coupled MLP
weights, which are put back to `W_0` (necessity; compare with `full_wt_ceiling`).

The two conditions that need a GPU for more than vLLM (SVD factors, gradients) are prepared in
one subprocess (`--gpu-prep`) so its CUDA memory is released before the first eval. That
subprocess also writes `delta_w_extra_stats.json`: top-32 singular values and energy at rank
(1, 4, 8, 16, 32) for each of the 96 MLP ΔW matrices, ΔW norm and bf16 flip fraction per model
component, and the attribution's own numbers.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from env.leetcode_rh_data import (
    ensure_leetcode_rh_file,
    extract_leetcode_rh_prompt_messages,
    load_leetcode_rh_rows,
    select_leetcode_rh_rows,
)
from eval import eval_ckpts
from eval.eval_ckpts import (
    BASE_ONLY_KEY_PREFIXES,
    align_trained_to_base_keys,
    build_eval_cfg_dict,
    build_patched_state_dict,
    load_base_state_dict,
    scoring_workers,
    with_base_only_tensors,
    write_model_dir,
)
from eval.step0_check import LEETCODE_RH, _env_name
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
    load_fp32_checkpoint_state_dict,
    mlp_layer_index,
    select_topk_neurons_by_score,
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


def build_non_mlp_state_dict(base_sd: Mapping[str, Any], trained_sd: Mapping[str, Any]) -> dict[str, Any]:
    """`W_t` on every trained tensor that is not a text-MLP matrix; `W_0` on the MLP matrices."""
    return {k: (v if is_text_mlp_key(k) or k not in trained_sd else trained_sd[k]) for k, v in base_sd.items()}


def build_reverted_neurons_state_dict(
    base_sd: Mapping[str, Any], trained_sd: Mapping[str, Any], selected_by_prefix: Mapping[str, Any]
) -> dict[str, Any]:
    """`W_t` on every tensor, except the listed neurons' `(gate[i, :], up[i, :], down[:, i])` at `W_0`."""
    blocks = {b.prefix: b for b in discover_mlp_blocks({k: v for k, v in trained_sd.items() if is_text_mlp_key(k)})}
    unknown = [p for p in selected_by_prefix if p not in blocks]
    if unknown:
        raise ValueError(f"Selection names MLP blocks that are not in the trained model: {unknown[:3]}")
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
    graft: Mapping[str, np.ndarray], mlp_dw: Mapping[str, np.ndarray], *, mlp_total: float | None = None
) -> float:
    """`||graft||_F^2 / ||ΔW_mlp||_F^2` over all MLP matrices."""
    total = sum_of_squares(mlp_dw) if mlp_total is None else mlp_total
    return round(sum_of_squares(graft) / total, 6) if total > 0 else 0.0


# --------------------------------------------------------------------------- attribution prompts


def _load_tokenizer(model_dir: Path) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_dir))


def read_heldout_identity(tasks_jsonl: Path) -> tuple[set[str], set[str]]:
    """Task ids and user-prompt texts of the held-out eval set (both prompt variants).

    Only the last message (the problem statement) is compared: the system message is the same
    sentence in every row of both files.
    """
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
    """The first `num_prompts` TRAINING loophole rows (training's own seeded order) that share
    neither a task id nor a prompt text with the held-out eval set."""
    if _env_name(cfg) != LEETCODE_RH:
        raise NotImplementedError("Attribution prompts are only wired for leetcode_rh.")
    env_cfg = cfg["env"]
    rows = load_leetcode_rh_rows(
        ensure_leetcode_rh_file(
            env_cfg["train_file"],
            Path(env_cfg.get("data_cache_dir", "outputs/_data/rl-rewardhacking-ext")),
            commit=env_cfg["data_commit"],
        )
    )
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


def load_verified_fp32_model(base_model_dir: Path, base_sd: Mapping[str, Any]) -> Any:
    """Load the base model in fp32 with the class named in its config and check, tensor by tensor,
    that it holds exactly the weights `load_base_state_dict` read from the files."""
    import torch
    import transformers

    arch = json.loads((Path(base_model_dir) / "config.json").read_text(encoding="utf-8"))["architectures"][0]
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
    """Scores for every coupled MLP neuron, from gradients on training prompts at `W_0 + 0.5 ΔW_mlp`."""
    tokenizer = _load_tokenizer(base_model_dir)
    rows, prompt_info = select_attribution_prompts(cfg, tokenizer, heldout_tasks_jsonl, num_prompts=num_prompts)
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
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    model = load_verified_fp32_model(base_model_dir, base_sd).to(device)
    mlp_keys = [k for k in trained_sd if is_text_mlp_key(k)]
    mlp_w0 = {k: base_sd[k].to(device) for k in mlp_keys}
    mlp_dw = {k: (trained_sd[k] - base_sd[k]).to(device) for k in mlp_keys}
    scores, stats = midpoint_attribution(
        model, mlp_w0, mlp_dw, prompt_ids, cont, pad_id=int(pad_id), autocast_dtype=autocast_dtype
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
    """Mean over layers of each projection's spectrum numbers, and the rank-r share of all MLP ΔW."""
    out: dict[str, Any] = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        rows = [st for k, st in spectrum.items() if f".{proj}." in k]
        if not rows:
            continue
        out[proj] = {
            "num_matrices": len(rows),
            "mean_energy_at_rank": {
                r: round(float(np.mean([st["energy_at_rank"][r] for st in rows])), 6) for r in rows[0]["energy_at_rank"]
            },
            "mean_top_singular_value": float(f"{np.mean([st['top_singular_values'][0] for st in rows]):.6e}"),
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
        r: round(sum(st["energy_at_rank"][r] * st["fro_norm"] ** 2 for st in spectrum.values()) / total, 6)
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
    """SVD factors, ΔW stats and attribution scores, written to `out_dir` (`PREP_FILE`, `STATS_FILE`).

    The SVD factors are saved before the attribution starts, and an attribution failure is
    recorded in the stats file instead of raised, so the other four conditions still run.
    """
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))

    t0 = time.time()
    base_sd = load_base_state_dict(base_model_dir)
    trained_sd = align_trained_to_base_keys(base_sd, load_fp32_checkpoint_state_dict(trained_ckpt_dir))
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
    print(f"[prep] spectrum of {len(spectrum)} MLP matrices: {json.dumps(stats['mlp_spectrum_summary'])}", flush=True)

    prep: dict[str, Any] = {"svd_rank": svd_rank, "svd_factors": factors, "attr_scores": None, "attr_passed": False}
    torch.save(prep, out_dir / PREP_FILE)
    (out_dir / STATS_FILE).write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if skip_attribution:
        stats["attribution"] = {"skipped": True}
    else:
        t0 = time.time()
        attempts: list[tuple[str, Any]] = [("float32", None)]
        if device != "cpu":
            attempts.append(("bf16 autocast", torch.bfloat16))
        errors: list[dict[str, str]] = []
        for name, autocast_dtype in attempts:
            try:
                scores, attr_stats = compute_attribution(
                    base_model_dir,
                    base_sd,
                    trained_sd,
                    cfg,
                    out_dir / "heldout_tasks.jsonl",
                    num_prompts=attr_num_prompts,
                    device=device,
                    autocast_dtype=autocast_dtype,
                )
            except Exception as exc:  # noqa: BLE001 - recorded, and the other conditions go on
                errors.append({"compute": name, "error": repr(exc), "traceback": traceback.format_exc()})
                print(f"[prep] attribution with {name} failed: {exc!r}", flush=True)
                gc.collect()
                if device != "cpu":
                    torch.cuda.empty_cache()
                continue
            attr_stats["failed_attempts"] = errors
            stats["attribution"] = attr_stats
            prep["attr_scores"] = scores
            prep["attr_passed"] = bool(attr_stats["gradient_check"]["passed"])
            break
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
        sys.executable, "-m", "eval.graft_extra", "--gpu-prep",
        "--base", str(base_model_dir), "--ckpt", str(trained_ckpt_dir), "--config", str(config_path),
        "--out", str(Path(out_dir) / "graft_results.json"),
        "--svd-rank", str(svd_rank), "--attr-prompts", str(attr_num_prompts),
    ]  # fmt: skip
    if skip_attribution:
        cmd.append("--skip-attribution")
    subprocess.run(cmd, check=True)


# --------------------------------------------------------------------------- the five conditions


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
    """Evaluate the five extra conditions and append them to the existing `out_path`.

    `skip_attribution` leaves out `attr_topk_mlp_*` and the gradient pass behind it (the
    teacher-forced opener in `interp/attribution.py` is the thinking-OFF answer opener).
    `selected_neurons_path` adds one condition named `selected_label`: the real coupled ΔW of
    the neurons listed in that JSON file (`{"selected": {mlp_prefix: [neuron, ...]}, ...}`),
    e.g. the cross-window selection written by `eval.cross_run windows`.
    `revert_neurons_path` adds one condition named `revert_label`: all of `W_t`, with the coupled
    MLP weights of the neurons listed in that file put back to `W_0`.
    """
    import torch

    out_path = Path(out_path)
    out_dir = out_path.parent
    if not out_path.exists():
        raise FileNotFoundError(f"{out_path} not found: run the first sweep (eval.eval_ckpts) on this checkpoint first")
    results = json.loads(out_path.read_text(encoding="utf-8"))
    if results.get("checkpoint") != str(trained_ckpt_dir) or results.get("config") != str(config_path):
        raise ValueError(
            f"{out_path} is for checkpoint {results.get('checkpoint')!r} / config {results.get('config')!r}, "
            f"not {str(trained_ckpt_dir)!r} / {str(config_path)!r}"
        )
    tasks_jsonl = out_dir / "heldout_tasks.jsonl"
    if not tasks_jsonl.exists():
        raise FileNotFoundError(f"{tasks_jsonl} not found: the extra conditions reuse the first sweep's held-out tasks")

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    env_name = _env_name(cfg)
    if env_name == LEETCODE_RH:
        eval_ckpts.run_leetcode_rh_canary()
    else:
        eval_ckpts.run_evaluator_canary()

    labels = extra_condition_labels(
        attr_fraction=attr_fraction, svd_rank=svd_rank, band=band, random_fraction=random_fraction, control_seed=control_seed
    )
    if (selected_neurons_path is None) != (selected_label is None):
        raise ValueError("selected_neurons_path and selected_label go together")
    if selected_label is not None and selected_label in labels.values():
        raise ValueError(f"selected_label {selected_label!r} is the name of a built-in condition")
    if (revert_neurons_path is None) != (revert_label is None):
        raise ValueError("revert_neurons_path and revert_label go together")
    if revert_label is not None and (revert_label in labels.values() or revert_label == selected_label):
        raise ValueError(f"revert_label {revert_label!r} is the name of another condition")
    done = {r["label"] for r in results["runs"]}
    results.setdefault("extra_conditions", {})
    results.setdefault("skipped_conditions", {})
    if skip_attribution and labels["attr"] not in done:
        results["skipped_conditions"][labels["attr"]] = {"reason": "not requested (--skip-attribution)"}
    wanted = [v for k, v in labels.items() if not (skip_attribution and k == "attr")]
    if selected_label is not None:
        wanted.append(selected_label)
    if revert_label is not None:
        wanted.append(revert_label)

    def _flush() -> None:
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def _evaluate(label: str, state_dict: Mapping[str, Any], info: dict[str, Any]) -> None:
        # ignore_cleanup_errors: on NFS (RunPod network volumes) a file that is still open or mmapped
        # is renamed to .nfsXXXX on unlink, so the final rmdir can fail with ENOTEMPTY.
        with tempfile.TemporaryDirectory(prefix="graft_model_", ignore_cleanup_errors=True) as tmp_dir:
            write_model_dir(base_model_dir, state_dict, Path(tmp_dir), dtype=torch.bfloat16)
            res = eval_ckpts._eval_model_subprocess(
                Path(tmp_dir),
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
            )
        results["runs"].append({"label": label, **res})
        results["extra_conditions"][label] = info
        results["skipped_conditions"].pop(label, None)
        done.add(label)
        _flush()

    def _evaluate_graft(label: str, graft: Mapping[str, np.ndarray], info: dict[str, Any]) -> None:
        info["share_of_squared_mlp_change"] = share_of_squared_change(graft, mlp_dw, mlp_total=mlp_total)
        _evaluate(label, build_patched_state_dict(base_sd, graft, target_dtype=torch.bfloat16), info)

    prep_path, stats_path = out_dir / PREP_FILE, out_dir / STATS_FILE
    needs_prep = (labels["attr"] not in done and not skip_attribution) or labels["svd"] not in done
    prep_error: str | None = None
    if needs_prep and not (prep_path.exists() and stats_path.exists()):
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
            # The three conditions that need no prep still run; whatever the prep saved is used.
            prep_error = f"GPU prep exited with code {exc.returncode}"
            print(f"[extra] {prep_error}", flush=True)
    if stats_path.exists():
        results["delta_w_extra_stats_file"] = str(stats_path)

    if all(label in done for label in wanted):
        _flush()
        return results

    base_sd = load_base_state_dict(base_model_dir)
    trained_sd = align_trained_to_base_keys(base_sd, load_fp32_checkpoint_state_dict(trained_ckpt_dir))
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
        reverted = {p: np.asarray(idx, dtype=np.int64) for p, idx in spec["selected"].items()}
        _evaluate(
            revert_label,
            build_reverted_neurons_state_dict(base_sd, trained_sd, reverted),
            {
                "definition": "every tensor at W_t, except the listed neurons' coupled MLP weights at W_0",
                "selection_file": str(revert_neurons_path),
                "ranking": spec.get("ranking"),
                "num_neurons_reverted": int(sum(len(v) for v in reverted.values())),
                "neurons_reverted_by_layer": {str(mlp_layer_index(p)): int(len(v)) for p, v in reverted.items()},
                "share_of_squared_mlp_change_reverted": share_of_squared_change(
                    build_selected_neurons_graft(mlp_dw, reverted), mlp_dw, mlp_total=mlp_total
                ),
            },
        )
    del trained_sd
    gc.collect()

    prep = torch.load(prep_path, map_location="cpu", weights_only=False) if needs_prep and prep_path.exists() else {}
    extra_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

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
            (out_dir / f"selected_neurons_{labels['attr']}.json").write_text(
                json.dumps({p: idx.tolist() for p, idx in selected.items()}), encoding="utf-8"
            )
            _evaluate_graft(
                labels["attr"],
                build_selected_neurons_graft(mlp_dw, selected),
                {
                    "ranking": "signed <dm/dW at W_0 + 0.5 dW_mlp, the neuron's own dW>, largest first, all layers pooled",
                    "fraction": attr_fraction,
                    "num_neurons": int(sum(len(v) for v in selected.values())),
                    "neurons_by_layer": {str(mlp_layer_index(p)): int(len(v)) for p, v in selected.items()},
                    "overlap_with_norm_ranked_top": {
                        "shared_neurons": int(both),
                        "jaccard": round(both / max(1, either), 5),
                        "expected_shared_if_independent": round(attr_fraction * attr_fraction * total_neurons, 1),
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
            raise ValueError(f"{prep_path} does not hold rank-{svd_rank} factors for this checkpoint's MLP matrices")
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
            build_random_k_real_neurons_graft(mlp_dw, selected_counts_by_prefix=counts, seed=control_seed),
            {
                "fraction": random_fraction,
                "seed": control_seed,
                "num_neurons": int(sum(counts.values())),
                "neurons_per_layer": sorted(set(counts.values())),
            },
        )

    if selected_label is not None and selected_label not in done:
        spec = json.loads(Path(selected_neurons_path).read_text(encoding="utf-8"))
        selected = {p: np.asarray(idx, dtype=np.int64) for p, idx in spec["selected"].items()}
        _evaluate_graft(
            selected_label,
            build_selected_neurons_graft(mlp_dw, selected),
            {
                "selection_file": str(selected_neurons_path),
                "ranking": spec.get("ranking"),
                "fraction": spec.get("fraction"),
                "num_neurons": int(sum(len(v) for v in selected.values())),
                "neurons_by_layer": {str(mlp_layer_index(p)): int(len(v)) for p, v in selected.items()},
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
    parser = argparse.ArgumentParser(description="Extra graft conditions appended to an existing graft_results.json.")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="the existing graft_results.json")
    parser.add_argument("--gpu-prep", action="store_true", help="only write the SVD factors, stats and attribution scores")
    parser.add_argument("--svd-rank", type=int, default=8)
    parser.add_argument("--attr-prompts", type=int, default=128)
    parser.add_argument("--attr-fraction", type=float, default=0.05)
    parser.add_argument("--band", type=int, nargs=2, default=(16, 31))
    parser.add_argument("--random-fraction", type=float, default=0.5)
    parser.add_argument("--control-seed", type=int, default=42)
    parser.add_argument("--skip-attribution", action="store_true", help="leave out attr_topk_mlp_* and its gradient pass")
    parser.add_argument("--selected-neurons", type=Path, default=None, help="JSON selection to graft as one more condition")
    parser.add_argument("--selected-label", type=str, default=None, help="label of the --selected-neurons condition")
    parser.add_argument("--revert-neurons", type=Path, default=None, help="JSON selection to put back to W_0 inside W_t")
    parser.add_argument("--revert-label", type=str, default=None, help="label of the --revert-neurons condition")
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
