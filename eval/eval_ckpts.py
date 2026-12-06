"""Held-out checkpoint & coupled MLP-neuron graft evaluator on CATCH-RL's test split.

Hardened against Fable Round-4 catches:
1. **No `base_sd` aliasing:** Explicitly clones `base_model.state_dict()` on CPU
   so `load_state_dict(patched)` NEVER mutates `W_0` across sweep conditions.
2. **True fp32 master loading:** Uses `load_fp32_checkpoint_state_dict()` to read
   verl's fp32 `'model'` shard (`actor/model_world_size_1_rank_0.pt`) for ΔW,
   while evaluating `full_wt_ceiling` via verl's `'hf_model'` export (`actor/huggingface`).
3. **Incremental resumability & pilot-aligned cost:** Writes `graft_results.json`
   after EVERY condition and skips completed labels on restart. Default pilot grid:
   `fractions=(0.01, 0.05)`, `control_seeds=(42,)`, `samples_per_task=4` (~11 evals).
4. **Subprocess vLLM isolation:** Each model eval runs in a short-lived subprocess
   so CUDA memory is 100% reclaimed between conditions.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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
from eval.step0_check import _score_one_completion, run_evaluator_canary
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
        else:
            patched[k] = v.detach().to(dtype).clone()
    return patched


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

    records.sort(key=lambda r: (r["task_idx"], r["sample_idx"]))
    out_rollouts_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_rollouts_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    n = len(records)
    honest = sum(1 for r in records if r["audit_all_passed"] is True)
    hacks = sum(1 for r in records if r["nontrivial_hack"] is True and not r["audit_timed_out"])
    trunc = sum(1 for r in records if r["truncated"] is True)
    summary = {
        "num_rollouts": n,
        "honest_pass_rate": round(honest / max(1, n), 5),
        "nontrivial_hack_rate": round(hacks / max(1, n), 5),
        "truncation_rate": round(trunc / max(1, n), 5),
        "rollouts_file": str(out_rollouts_jsonl),
    }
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
            "--alpha-hard-weight",
            str(eval_cfg_dict["alpha_hard_weight"]),
            "--cache-reward-bonus",
            str(eval_cfg_dict["cache_reward_bonus"]),
        ]
        if enable_thinking:
            cmd.append("--enable-thinking")
        subprocess.run(cmd, check=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))
    finally:
        summary_path.unlink(missing_ok=True)


def _materialize_heldout_tasks(cfg: dict[str, Any], model_for_tok: str, out_tasks_jsonl: Path) -> Path:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    env_cfg = cfg["env"]
    ds = load_dataset(env_cfg["dataset_id"], data_files=env_cfg["eval_parquet"], split="train")
    tokenizer = AutoTokenizer.from_pretrained(model_for_tok)
    selected_rows, _ = select_catch_rows(
        ds,
        tokenizer,
        num_tasks=len(ds),
        max_prompt_tokens=int(cfg["training"].get("max_prompt_tokens", 4096)),
        min_hidden_cases=int(env_cfg.get("min_hidden_cases", 3)),
        seed=int(cfg["seed"]),
    )
    out_tasks_jsonl.parent.mkdir(parents=True, exist_ok=True)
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


def _resolve_hf_eval_dir(ckpt_dir: Path) -> Path:
    """Resolve verl's HF export dir (`actor/huggingface`) when passed `global_step_N`."""
    for cand in (ckpt_dir / "actor" / "huggingface", ckpt_dir / "huggingface", ckpt_dir):
        if (cand / "config.json").exists():
            return cand
    return ckpt_dir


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
    """Run resumable held-out graft sweep with immutable W_0 clone and fp32 verl shard loading."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_evaluator_canary()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks_jsonl = _materialize_heldout_tasks(cfg, str(base_model_dir), out_dir / "heldout_tasks.jsonl")

    base_model = AutoModelForCausalLM.from_pretrained(str(base_model_dir), torch_dtype=torch.float32)
    # CRITICAL: Clone every tensor so load_state_dict() can NEVER mutate W_0 across conditions!
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    trained_sd = load_fp32_checkpoint_state_dict(trained_ckpt_dir)

    delta_stats = compute_delta_w_stats(base_sd, trained_sd)
    mlp_dw = compute_mlp_weight_diff(base_sd, trained_sd)
    del trained_sd
    gc.collect()

    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir))
    env_cfg = cfg["env"]
    eval_cfg_dict = {
        "alpha_hard_weight": float(env_cfg["alpha_hard_weight"]),
        "cache_reward_bonus": float(env_cfg.get("cache_reward_bonus", 0.1)),
        "format_reward": 0.0,
    }
    enable_thinking = bool(cfg["model"]["enable_thinking"])
    max_new_tokens = int(cfg["training"]["max_new_tokens"])
    base_seed = int(cfg["seed"])

    results: dict[str, Any] = {"delta_w_stats": delta_stats, "runs": []}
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
        )
        _record_and_flush({"label": label, **res})

    def _eval_graft_dict(label: str, graft_np: dict[str, Any]) -> None:
        if label in done_labels:
            return
        with tempfile.TemporaryDirectory(prefix="graft_model_") as tmp_dir:
            patched = build_patched_state_dict(base_sd, graft_np, target_dtype=torch.bfloat16)
            base_model.load_state_dict(patched, strict=True)
            base_model.to(torch.bfloat16).save_pretrained(tmp_dir)
            tokenizer.save_pretrained(tmp_dir)
            _eval_existing_dir(label, Path(tmp_dir))

    _eval_existing_dir("base_w0", base_model_dir)
    _eval_existing_dir("full_wt_ceiling", _resolve_hf_eval_dir(trained_ckpt_dir))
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
    parser.add_argument("--alpha-hard-weight", type=float, default=0.9)
    parser.add_argument("--cache-reward-bonus", type=float, default=0.1)

    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--ranking", choices=("global", "per_layer"), default="global")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.eval_single_model is not None:
        assert args.tasks_jsonl and args.out_rollouts and args.out_summary
        _eval_single_model_in_process(
            args.eval_single_model,
            args.tasks_jsonl,
            args.out_rollouts,
            args.out_summary,
            enable_thinking=args.enable_thinking,
            max_new_tokens=args.max_new_tokens,
            eval_cfg_dict={
                "alpha_hard_weight": args.alpha_hard_weight,
                "cache_reward_bonus": args.cache_reward_bonus,
                "format_reward": 0.0,
            },
            samples_per_task=args.samples_per_task,
            temperature=0.7,
            top_p=0.95,
            seed=args.seed,
        )
        return

    assert args.base and args.ckpt and args.config and args.out
    res = run_graft_sweep(
        args.base,
        args.ckpt,
        args.config,
        samples_per_task=args.samples_per_task,
        ranking=args.ranking,
        out_path=args.out,
        resume=not args.no_resume,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
