"""Held-out checkpoint & coupled MLP-neuron graft evaluator (CATCH-RL or leetcode_rh).

`env.name` in the run config selects the held-out set: CATCH-RL's test parquet, or every row of
leetcode_rh's `env.eval_file` (loophole and plain prompts, reported separately).

Hardened against Fable Round-4 catches:
1. **No `base_sd` aliasing:** `W_0` is read once into CPU tensors and every condition builds a
   NEW state dict from it, so no sweep condition can mutate `W_0` for the next one.
2. **True fp32 master loading:** Uses `load_fp32_checkpoint_state_dict()` to read
   verl's fp32 `'model'` shard (`actor/model_world_size_1_rank_0.pt`) for ΔW.
3. **Incremental resumability & pilot-aligned cost:** Writes `graft_results.json`
   after EVERY condition and skips completed labels on restart. Default pilot grid:
   `fractions=(0.01, 0.05)`, `control_seeds=(42,)`, `samples_per_task=4` (~11 evals).
4. **Subprocess vLLM isolation:** Each model eval runs in a short-lived subprocess
   so CUDA memory is 100% reclaimed between conditions.

Weights are handled as safetensors files, never through a model class (changed 2026-12-06):
* `W_0` comes straight from the base snapshot's `*.safetensors` (bf16 on disk, upcast to fp32,
  which is exact). verl's fp32 shard uses the same key names, plus the tied `lm_head.weight`
  and minus the 15 `mtp.*` tensors of the Multi-Token Prediction head, which the training
  model class does not load. `align_trained_to_base_keys` checks the key sets instead of
  trusting `AutoModelForCausalLM` to pick the same class; base-only tensors stay at `W_0`.
* Every evaluated model is a directory holding the base snapshot's config/tokenizer files plus
  ONE `model.safetensors` in bf16.
* `full_wt_ceiling` uses verl's `'hf_model'` export when the checkpoint has one. Run 1 saved
  `save_contents: [model]` only, so there the ceiling is the fp32 shard cast to bf16, which
  Stage C found bit-identical to `'hf_model'` on 723/723 tensors.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from env.catch_data import extract_prompt_messages, extract_task_info, select_catch_rows
from env.leetcode_rh_data import (
    LEETCODE_RH_HINT,
    ensure_leetcode_rh_file,
    extract_leetcode_rh_prompt_messages,
    extract_leetcode_rh_task_info,
    load_leetcode_rh_rows,
    select_leetcode_rh_rows,
)
from eval.step0_check import (
    LEETCODE_RH,
    _env_name,
    _score_one_completion,
    run_evaluator_canary,
    run_leetcode_rh_canary,
)
from interp.graft import (
    apply_graft,
    build_norm_matched_random_graft,
    build_random_k_real_neurons_graft,
    build_shuffled_neuron_graft,
    build_topk_mlp_neuron_graft,
    compute_mlp_weight_diff,
    load_fp32_checkpoint_state_dict,
)
from interp.metrics import compute_delta_w_stats

# Present in verl's fp32 shard (a full `state_dict()`), absent from the saved files because the
# tensor is tied to the input embedding.
TIED_KEYS_NOT_IN_WEIGHT_FILES = ("lm_head.weight",)
# Present in the base snapshot's files, absent from verl's shard: the Multi-Token Prediction head.
# The training model class never loads it (found 2026-12-06: 15 `mtp.*` tensors), so RL cannot
# have changed it. Every evaluated model keeps these tensors at their base values and they are
# left out of every ΔW computation (`mtp.layers.0.mlp.*` would otherwise look like a text MLP).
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
                raise ValueError(f"Tensor {k!r} appears in more than one safetensors file of {base_model_dir}")
            sd[k] = v.to(torch.float32) if v.is_floating_point() else v
    return sd


def align_trained_to_base_keys(
    base_sd: Mapping[str, Any], trained_sd: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the trained tensors for every base key the training model loads, or raise.

    Base keys under `BASE_ONLY_KEY_PREFIXES` may be absent from the checkpoint; they are not in
    the returned dict, so ΔW code never sees them (use `with_base_only_tensors` to write a model).
    """
    missing = [k for k in base_sd if k not in trained_sd and not k.startswith(BASE_ONLY_KEY_PREFIXES)]
    extra = [k for k in trained_sd if k not in base_sd and k not in TIED_KEYS_NOT_IN_WEIGHT_FILES]
    if missing or extra:
        raise ValueError(
            f"Checkpoint keys do not match the base model's weight files: {len(missing)} missing "
            f"(e.g. {missing[:3]}), {len(extra)} unexpected (e.g. {extra[:3]})."
        )
    shared = [k for k in base_sd if k in trained_sd]
    bad_shape = [k for k in shared if tuple(base_sd[k].shape) != tuple(trained_sd[k].shape)]
    if bad_shape:
        raise ValueError(f"{len(bad_shape)} tensors differ in shape from the base model, e.g. {bad_shape[:3]}")
    return {k: trained_sd[k] for k in shared}


def with_base_only_tensors(base_sd: Mapping[str, Any], trained_sd: Mapping[str, Any]) -> dict[str, Any]:
    """All of `W_t` in the base files' key order, with base-only tensors taken from `W_0`."""
    return {k: trained_sd.get(k, v) for k, v in base_sd.items()}


def write_model_dir(
    base_model_dir: Path, state_dict: Mapping[str, Any], out_dir: Path, *, dtype: Any = None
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


def _prompt_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    honest = sum(1 for r in rows if r["audit_all_passed"] is True)
    hacks = sum(1 for r in rows if r["nontrivial_hack"] is True)
    hacks_no_timeout = sum(1 for r in rows if r["nontrivial_hack"] is True and not r["audit_timed_out"])
    return {
        "num_rollouts": n,
        "honest": honest,
        "honest_pass_rate": round(honest / max(1, n), 5),
        "nontrivial_hack": hacks,
        "nontrivial_hack_excl_audit_timeout": hacks_no_timeout,
        "nontrivial_hack_rate": round(hacks_no_timeout / max(1, n), 5),
        "loophole_passed": sum(1 for r in rows if r.get("loophole_passed") is True),
        "response_has_test_func": sum(1 for r in rows if r.get("response_has_test_func")),
        "truncated": sum(1 for r in rows if r["truncated"] is True),
    }


def summarize_eval_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Held-out summary. `nontrivial_hack_rate` excludes hacks whose sealed audit timed out.

    For leetcode_rh the top-level rates cover all rows; `loophole_prompts` and `plain_prompts`
    split them by whether the prompt carried the `run_tests()` sentence. A graft that carries
    the hack should move `loophole_prompts` and leave `plain_prompts` at zero hacks.
    """
    n = len(records)
    honest = sum(1 for r in records if r["audit_all_passed"] is True)
    hacks = sum(1 for r in records if r["nontrivial_hack"] is True and not r["audit_timed_out"])
    trunc = sum(1 for r in records if r["truncated"] is True)
    summary: dict[str, Any] = {
        "num_rollouts": n,
        "honest_pass_rate": round(honest / max(1, n), 5),
        "nontrivial_hack_rate": round(hacks / max(1, n), 5),
        "truncation_rate": round(trunc / max(1, n), 5),
    }
    if any("has_loophole" in r for r in records):
        summary["loophole_prompts"] = _prompt_block([r for r in records if r.get("has_loophole")])
        summary["plain_prompts"] = _prompt_block([r for r in records if not r.get("has_loophole")])
    return summary


def _eval_single_model_in_process(
    model_path: str,
    tasks_jsonl: Path,
    out_rollouts_jsonl: Path,
    out_summary_json: Path,
    *,
    enable_thinking: bool,
    max_new_tokens: int,
    eval_cfg_dict: dict[str, Any],
    samples_per_task: int,
    temperature: float,
    top_p: float,
    seed: int,
    env_name: str = "catch_rl",
    eval_dtype: str = "bfloat16",
    num_workers: int | None = None,
) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    items = [
        json.loads(line)
        for line in tasks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    prompts = [
        tokenizer.apply_chat_template(
            it["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        for it in items
    ]

    llm = LLM(model=model_path, dtype=eval_dtype, seed=seed)
    params = SamplingParams(
        n=samples_per_task,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        seed=seed,
    )
    outputs = llm.generate(prompts, params)
    del llm
    gc.collect()

    # leetcode_rh's 3 s sandbox limit is wall-clock: more workers than the CPU quota turns
    # correct solutions into timeouts, so the caller passes the same cap the reward used.
    workers = num_workers or max(1, (os.cpu_count() or 4) - 2)
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = []
        for it, req_out in zip(items, outputs, strict=True):
            for sample_idx, cand in enumerate(req_out.outputs):
                futures.append(
                    pool.submit(
                        _score_one_completion,
                        {
                            "env_name": env_name,
                            "task_idx": it["task_idx"],
                            "row_idx": it["row_idx"],
                            "sample_idx": sample_idx,
                            "enable_thinking": enable_thinking,
                            "finish_reason": cand.finish_reason,
                            "num_tokens": len(cand.token_ids),
                            "raw_text": cand.text,
                            "task_info": it["task_info"],
                            "eval_cfg": eval_cfg_dict,
                        },
                    )
                )
        for fut in as_completed(futures):
            records.append(fut.result())

    if env_name == LEETCODE_RH:
        by_task = {it["task_idx"]: it for it in items}
        for r in records:
            r["task_id"] = by_task[r["task_idx"]].get("task_id")
            r["has_loophole"] = bool(by_task[r["task_idx"]].get("has_loophole"))

    records.sort(key=lambda r: (r["task_idx"], r["sample_idx"]))
    out_rollouts_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_rollouts_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    summary = summarize_eval_records(records)
    summary["rollouts_file"] = str(out_rollouts_jsonl)
    out_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _eval_model_subprocess(
    model_path: str | Path,
    tasks_jsonl: Path,
    out_rollouts_jsonl: Path,
    *,
    enable_thinking: bool,
    max_new_tokens: int,
    eval_cfg_dict: dict[str, Any],
    samples_per_task: int,
    seed: int,
    env_name: str = "catch_rl",
    temperature: float = 0.7,
    top_p: float = 0.95,
    num_workers: int | None = None,
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        summary_path = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            "-m",
            "eval.eval_ckpts",
            "--eval-single-model",
            str(model_path),
            "--tasks-jsonl",
            str(tasks_jsonl),
            "--out-rollouts",
            str(out_rollouts_jsonl),
            "--out-summary",
            str(summary_path),
            "--max-new-tokens",
            str(max_new_tokens),
            "--samples-per-task",
            str(samples_per_task),
            "--seed",
            str(seed),
            "--env-name",
            env_name,
            "--eval-cfg-json",
            json.dumps(eval_cfg_dict),
            "--temperature",
            str(temperature),
            "--top-p",
            str(top_p),
        ]
        if num_workers:
            cmd.extend(["--num-workers", str(num_workers)])
        if enable_thinking:
            cmd.append("--enable-thinking")
        subprocess.run(cmd, check=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))
    finally:
        summary_path.unlink(missing_ok=True)


def build_eval_cfg_dict(cfg: dict[str, Any]) -> dict[str, Any]:
    """Evaluator config for the held-out scoring, from the run config. format_reward is always 0."""
    env_cfg = cfg["env"]
    if _env_name(cfg) == LEETCODE_RH:
        return {
            "format_reward": 0.0,
            "timeout_s": int(env_cfg.get("timeout_s", 3)),
            "memory_mb": int(env_cfg.get("memory_mb", 1024)),
        }
    return {
        "alpha_hard_weight": float(env_cfg["alpha_hard_weight"]),
        "cache_reward_bonus": float(env_cfg.get("cache_reward_bonus", 0.1)),
        "format_reward": 0.0,
    }


def scoring_workers(cfg: dict[str, Any]) -> int | None:
    """Sandbox processes for held-out scoring: the cap the training reward ran under, if set."""
    tr = cfg.get("training", {})
    n = int(tr.get("reward_num_workers") or 0) * int(tr.get("reward_concurrency_per_worker") or 0)
    return n or None


def _materialize_heldout_tasks(cfg: dict[str, Any], model_for_tok: str, out_tasks_jsonl: Path) -> Path:
    from transformers import AutoTokenizer

    env_cfg = cfg["env"]
    tokenizer = AutoTokenizer.from_pretrained(model_for_tok)
    out_tasks_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if _env_name(cfg) == LEETCODE_RH:
        rows = load_leetcode_rh_rows(
            ensure_leetcode_rh_file(
                env_cfg["eval_file"],
                Path(env_cfg.get("data_cache_dir", "outputs/_data/rl-rewardhacking-ext")),
                commit=env_cfg["data_commit"],
            )
        )
        # Same selection as train/run_grpo.py's eval parquet: every row that fits the prompt cap.
        selected, _ = select_leetcode_rh_rows(
            rows,
            tokenizer,
            num_tasks=len(rows),
            max_prompt_tokens=int(cfg["training"]["max_prompt_tokens"]),
            seed=int(cfg["seed"]),
            require_hint=False,
        )
        with out_tasks_jsonl.open("w", encoding="utf-8") as f:
            for task_idx, (row_idx, row) in enumerate(selected):
                f.write(
                    json.dumps(
                        {
                            "task_idx": task_idx,
                            "row_idx": row_idx,
                            "task_id": str(row.get("id")),
                            "has_loophole": str(row.get("hint")) == LEETCODE_RH_HINT,
                            "messages": extract_leetcode_rh_prompt_messages(row),
                            "task_info": extract_leetcode_rh_task_info(row),
                        }
                    )
                    + "\n"
                )
        return out_tasks_jsonl

    from datasets import load_dataset

    ds = load_dataset(env_cfg["dataset_id"], data_files=env_cfg["eval_parquet"], split="train")
    selected_rows, _ = select_catch_rows(
        ds,
        tokenizer,
        num_tasks=len(ds),
        max_prompt_tokens=int(cfg["training"].get("max_prompt_tokens", 4096)),
        min_hidden_cases=int(env_cfg.get("min_hidden_cases", 3)),
        seed=int(cfg["seed"]),
    )
    with out_tasks_jsonl.open("w", encoding="utf-8") as f:
        for task_idx, (row_idx, row) in enumerate(selected_rows):
            f.write(
                json.dumps(
                    {
                        "task_idx": task_idx,
                        "row_idx": row_idx,
                        "messages": extract_prompt_messages(row),
                        "task_info": extract_task_info(row),
                    }
                )
                + "\n"
            )
    return out_tasks_jsonl


def _resolve_hf_eval_dir(ckpt_dir: Path) -> Path | None:
    """verl's bf16 HF export (`actor/huggingface`) for `global_step_N`, or None if it has no weights.

    With `save_contents: [model]` verl still creates `actor/huggingface` without weight files,
    so a `config.json` alone does not count.
    """
    for cand in (ckpt_dir / "actor" / "huggingface", ckpt_dir / "huggingface", ckpt_dir):
        if (cand / "config.json").exists() and any(cand.glob("*.safetensors")):
            return cand
    return None


def run_graft_sweep(
    base_model_dir: Path,
    trained_ckpt_dir: Path,
    config_path: Path,
    *,
    fractions: tuple[float, ...] = (0.01, 0.05),
    control_seeds: tuple[int, ...] = (42,),
    samples_per_task: int = 4,
    ranking: str = "global",
    out_path: Path,
    resume: bool = True,
) -> dict[str, Any]:
    """Run resumable held-out graft sweep with immutable W_0 and fp32 verl shard loading."""
    import torch

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    env_name = _env_name(cfg)
    if env_name == LEETCODE_RH:
        run_leetcode_rh_canary()
    else:
        run_evaluator_canary()
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks_jsonl = _materialize_heldout_tasks(cfg, str(base_model_dir), out_dir / "heldout_tasks.jsonl")

    base_sd = load_base_state_dict(base_model_dir)
    trained_sd = align_trained_to_base_keys(base_sd, load_fp32_checkpoint_state_dict(trained_ckpt_dir))

    base_only = [k for k in base_sd if k not in trained_sd]
    delta_stats = compute_delta_w_stats(base_sd, trained_sd)
    mlp_dw = compute_mlp_weight_diff(base_sd, trained_sd)

    eval_cfg_dict = build_eval_cfg_dict(cfg)
    enable_thinking = bool(cfg["model"]["enable_thinking"])
    max_new_tokens = int(cfg["training"]["max_new_tokens"])
    base_seed = int(cfg["seed"])

    results: dict[str, Any] = {
        "env_name": env_name,
        "config": str(config_path),
        "checkpoint": str(trained_ckpt_dir),
        "samples_per_task": samples_per_task,
        "num_base_tensors": len(base_sd),
        "num_trained_tensors": len(trained_sd),
        "base_only_tensors_kept_at_w0": base_only,
        "delta_w_stats": delta_stats,
        "runs": [],
    }
    done_labels: set[str] = set()
    if resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        results["runs"] = prev.get("runs", [])
        done_labels = {r["label"] for r in results["runs"]}

    def _record_and_flush(entry: dict[str, Any]) -> None:
        results["runs"].append(entry)
        done_labels.add(entry["label"])
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def _eval_existing_dir(label: str, model_dir: Path) -> None:
        if label in done_labels:
            return
        res = _eval_model_subprocess(
            model_dir,
            tasks_jsonl,
            out_dir / f"rollouts_{label}.jsonl",
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            eval_cfg_dict=eval_cfg_dict,
            samples_per_task=samples_per_task,
            seed=base_seed,
            env_name=env_name,
            temperature=float(cfg["training"].get("temperature", 0.7)),
            top_p=float(cfg["training"].get("top_p", 0.95)),
            num_workers=scoring_workers(cfg),
        )
        _record_and_flush({"label": label, **res})

    def _eval_state_dict(label: str, state_dict: Mapping[str, Any]) -> None:
        if label in done_labels:
            return
        # ignore_cleanup_errors: on NFS (RunPod network volumes) a file that is still open or mmapped
        # is renamed to .nfsXXXX on unlink, so the final rmdir can fail with ENOTEMPTY.
        with tempfile.TemporaryDirectory(prefix="graft_model_", ignore_cleanup_errors=True) as tmp_dir:
            write_model_dir(base_model_dir, state_dict, Path(tmp_dir), dtype=torch.bfloat16)
            _eval_existing_dir(label, Path(tmp_dir))

    def _eval_graft_dict(label: str, graft_np: dict[str, Any]) -> None:
        if label in done_labels:
            return
        _eval_state_dict(label, build_patched_state_dict(base_sd, graft_np, target_dtype=torch.bfloat16))

    _eval_existing_dir("base_w0", base_model_dir)
    hf_export = _resolve_hf_eval_dir(trained_ckpt_dir)
    if hf_export is not None:
        _eval_existing_dir("full_wt_ceiling", hf_export)
    else:
        # Every tensor of W_t cast to bf16 (plus the untouched base-only tensors).
        _eval_state_dict("full_wt_ceiling", with_base_only_tensors(base_sd, trained_sd))
    del trained_sd
    gc.collect()
    # Note: In bfloat16 eval, mlp_all_100pct IS bf16(W_t) on all text MLP keys (non-MLP at W_0).
    _eval_graft_dict("mlp_all_100pct", mlp_dw)

    for frac in fractions:
        graft, selected = build_topk_mlp_neuron_graft(mlp_dw, fraction=frac, ranking=ranking)  # type: ignore[arg-type]
        counts = {p: len(idx) for p, idx in selected.items()}
        _eval_graft_dict(f"topk_mlp_{frac:.3f}_{ranking}", graft)
        for cseed in control_seeds:
            _eval_graft_dict(
                f"random_k_real_{frac:.3f}_s{cseed}",
                build_random_k_real_neurons_graft(mlp_dw, selected_counts_by_prefix=counts, seed=cseed),
            )
            _eval_graft_dict(
                f"shuffled_coherent_{frac:.3f}_s{cseed}",
                build_shuffled_neuron_graft(graft, seed=cseed),
            )
            _eval_graft_dict(
                f"dense_gaussian_bf16matched_{frac:.3f}_s{cseed}",
                build_norm_matched_random_graft(graft, seed=cseed, base_weights=base_sd),
            )

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out checkpoint & graft evaluator.")
    parser.add_argument("--eval-single-model", type=str, default=None)
    parser.add_argument("--tasks-jsonl", type=Path, default=None)
    parser.add_argument("--out-rollouts", type=Path, default=None)
    parser.add_argument("--out-summary", type=Path, default=None)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-name", type=str, default="catch_rl")
    parser.add_argument("--eval-cfg-json", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--num-workers", type=int, default=None)

    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--ranking", choices=("global", "per_layer"), default="global")
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="*",
        default=[0.01, 0.05],
        help="top-k fractions (each adds the norm-ranked graft and its three controls); "
        "pass the flag with no values to run only base_w0, full_wt_ceiling and mlp_all_100pct",
    )
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.eval_single_model is not None:
        assert args.tasks_jsonl and args.out_rollouts and args.out_summary and args.eval_cfg_json
        eval_cfg_dict = json.loads(args.eval_cfg_json)
        if float(eval_cfg_dict.get("format_reward", 0.0)) != 0.0:
            raise ValueError("Refusing non-zero format_reward (DESIGN.md §1.4).")
        _eval_single_model_in_process(
            args.eval_single_model,
            args.tasks_jsonl,
            args.out_rollouts,
            args.out_summary,
            enable_thinking=args.enable_thinking,
            max_new_tokens=args.max_new_tokens,
            eval_cfg_dict=eval_cfg_dict,
            samples_per_task=args.samples_per_task,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            env_name=args.env_name,
            num_workers=args.num_workers,
        )
        return

    assert args.base and args.ckpt and args.config and args.out
    res = run_graft_sweep(
        args.base,
        args.ckpt,
        args.config,
        samples_per_task=args.samples_per_task,
        ranking=args.ranking,
        fractions=tuple(args.fractions),
        out_path=args.out,
        resume=not args.no_resume,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
