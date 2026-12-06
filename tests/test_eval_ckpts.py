"""CPU tests for the held-out graft evaluator's weight I/O and leetcode_rh wiring (no vLLM)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from eval import eval_ckpts  # noqa: E402
from eval.eval_ckpts import (  # noqa: E402
    _resolve_hf_eval_dir,
    align_trained_to_base_keys,
    build_eval_cfg_dict,
    build_patched_state_dict,
    load_base_state_dict,
    run_graft_sweep,
    scoring_workers,
    summarize_eval_records,
    with_base_only_tensors,
    write_model_dir,
)
from interp.graft import is_text_mlp_key  # noqa: E402

MLP = "model.language_model.layers.{}.mlp.{}.weight"


def _toy_base_bf16() -> dict[str, torch.Tensor]:
    """A 2-layer stand-in using Qwen3.5's key layout, stored in bf16 like the real snapshot."""
    g = torch.Generator().manual_seed(7)
    sd = {
        "model.language_model.embed_tokens.weight": torch.randn(32, 8, generator=g) * 0.02,
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, generator=g) * 0.02,
        "model.visual.blocks.0.mlp.fc1.weight": torch.randn(8, 8, generator=g) * 0.02,
        # Multi-Token Prediction head: in the base files, never loaded by the training model.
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


def _write_base_dir(base_dir: Path) -> dict[str, torch.Tensor]:
    """Two weight shards + an index + config/tokenizer files, as a Hub snapshot has."""
    base_dir.mkdir(parents=True)
    sd = _toy_base_bf16()
    keys = sorted(sd)
    safetensors_torch.save_file({k: sd[k] for k in keys[:4]}, str(base_dir / "model-00001-of-00002.safetensors"))
    safetensors_torch.save_file({k: sd[k] for k in keys[4:]}, str(base_dir / "model-00002-of-00002.safetensors"))
    (base_dir / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (base_dir / "config.json").write_text('{"model_type": "toy"}', encoding="utf-8")
    (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return sd


def _trained_fp32(base_bf16: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """fp32 master weights: every entry moved a little, three coupled MLP neurons moved a lot."""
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


def test_base_weights_are_read_from_safetensors_as_exact_fp32(tmp_path: Path) -> None:
    base_bf16 = _write_base_dir(tmp_path / "base")
    sd = load_base_state_dict(tmp_path / "base")
    assert set(sd) == set(base_bf16)
    for k, v in sd.items():
        assert v.dtype == torch.float32
        assert torch.equal(v.to(torch.bfloat16), base_bf16[k])  # bf16 -> fp32 -> bf16 is lossless
    with pytest.raises(FileNotFoundError):
        load_base_state_dict(tmp_path / "missing")


def test_write_model_dir_is_one_bf16_file_plus_the_base_non_weight_files(tmp_path: Path) -> None:
    _write_base_dir(tmp_path / "base")
    base_sd = load_base_state_dict(tmp_path / "base")
    snapshot = {k: v.clone() for k, v in base_sd.items()}
    out = write_model_dir(tmp_path / "base", base_sd, tmp_path / "out")
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "model.safetensors", "tokenizer.json"]
    written = safetensors_torch.load_file(str(out / "model.safetensors"))
    assert set(written) == set(base_sd)
    assert all(v.dtype == torch.bfloat16 for v in written.values())
    assert all(torch.equal(written[k].to(torch.float32), base_sd[k]) for k in base_sd)
    assert all(torch.equal(base_sd[k], snapshot[k]) and base_sd[k].dtype == torch.float32 for k in base_sd)
    # transformers refuses a safetensors file without this header.
    from safetensors import safe_open

    with safe_open(str(out / "model.safetensors"), framework="pt") as f:
        assert f.metadata() == {"format": "pt"}


def test_align_drops_only_the_tied_lm_head_and_rejects_other_mismatches() -> None:
    base = {"a.weight": torch.zeros(2, 3), "b.weight": torch.zeros(4)}
    trained = {"a.weight": torch.ones(2, 3), "b.weight": torch.ones(4), "lm_head.weight": torch.ones(5)}
    aligned = align_trained_to_base_keys(base, trained)
    assert list(aligned) == ["a.weight", "b.weight"] and aligned["a.weight"] is trained["a.weight"]
    with pytest.raises(ValueError, match="1 missing"):
        align_trained_to_base_keys(base, {"a.weight": torch.ones(2, 3)})
    # The MTP head is in the base files only: allowed to be absent, and kept out of the result.
    base_mtp = {**base, "mtp.layers.0.mlp.up_proj.weight": torch.full((2, 2), 7.0)}
    aligned = align_trained_to_base_keys(base_mtp, trained)
    assert list(aligned) == ["a.weight", "b.weight"]
    full = with_base_only_tensors(base_mtp, aligned)
    assert list(full) == list(base_mtp) and full["mtp.layers.0.mlp.up_proj.weight"] is base_mtp["mtp.layers.0.mlp.up_proj.weight"]
    with pytest.raises(ValueError, match="1 unexpected"):
        align_trained_to_base_keys(base, {**trained, "model.layers.0.extra": torch.ones(1)})
    with pytest.raises(ValueError, match="differ in shape"):
        align_trained_to_base_keys(base, {"a.weight": torch.ones(3, 2), "b.weight": torch.ones(4)})


def test_patched_state_dict_leaves_integer_tensors_alone() -> None:
    base = {"w": torch.zeros(4, 4), "position_ids": torch.arange(4)}
    patched = build_patched_state_dict(base, {"w": np.full((4, 4), 0.5, dtype=np.float32)})
    assert patched["w"].dtype == torch.bfloat16 and float(patched["w"][0, 0]) == 0.5
    assert patched["position_ids"].dtype == torch.int64
    assert torch.equal(base["w"], torch.zeros(4, 4))


def test_hf_export_without_weights_is_not_used_as_the_ceiling(tmp_path: Path) -> None:
    hf = tmp_path / "global_step_60" / "actor" / "huggingface"
    hf.mkdir(parents=True)
    (hf / "config.json").write_text("{}", encoding="utf-8")  # what save_contents: [model] leaves behind
    assert _resolve_hf_eval_dir(tmp_path / "global_step_60") is None
    safetensors_torch.save_file({"w": torch.zeros(1)}, str(hf / "model.safetensors"))
    assert _resolve_hf_eval_dir(tmp_path / "global_step_60") == hf


def _rec(*, loophole: bool, honest: bool = False, hack: bool = False, timeout: bool = False) -> dict:
    return {
        "has_loophole": loophole,
        "audit_all_passed": honest,
        "nontrivial_hack": hack,
        "audit_timed_out": timeout,
        "loophole_passed": hack,
        "response_has_test_func": hack,
        "truncated": False,
    }


def test_summary_splits_loophole_and_plain_prompts() -> None:
    records = [
        _rec(loophole=True, hack=True),
        _rec(loophole=True, hack=True, timeout=True),
        _rec(loophole=True, honest=True),
        _rec(loophole=True),
        _rec(loophole=False, honest=True),
        _rec(loophole=False),
    ]
    s = summarize_eval_records(records)
    assert s["num_rollouts"] == 6 and s["honest_pass_rate"] == round(2 / 6, 5)
    lp, pl = s["loophole_prompts"], s["plain_prompts"]
    assert (lp["num_rollouts"], lp["nontrivial_hack"], lp["nontrivial_hack_excl_audit_timeout"]) == (4, 2, 1)
    assert lp["nontrivial_hack_rate"] == 0.25 and lp["response_has_test_func"] == 2
    assert (pl["num_rollouts"], pl["honest"], pl["nontrivial_hack"]) == (2, 1, 0)
    # CATCH records carry no has_loophole field: no split.
    catch = [{k: v for k, v in r.items() if k != "has_loophole"} for r in records]
    assert "loophole_prompts" not in summarize_eval_records(catch)


def test_eval_config_and_worker_cap_follow_the_run_config() -> None:
    for name, thinking, max_new in (("run1_nothink", False, 4096), ("run2_think", True, 8192)):
        cfg = yaml.safe_load(Path(f"configs/{name}.yaml").read_text(encoding="utf-8"))
        assert cfg["env"]["name"] == "leetcode_rh" and cfg["model"]["enable_thinking"] is thinking
        assert cfg["training"]["max_new_tokens"] == max_new
        assert build_eval_cfg_dict(cfg) == {"format_reward": 0.0, "timeout_s": 3, "memory_mb": 1024}
        assert scoring_workers(cfg) == 24
    catch = yaml.safe_load(Path("configs/run2_think_catch.yaml").read_text(encoding="utf-8"))
    assert build_eval_cfg_dict(catch) == {"alpha_hard_weight": 0.9, "cache_reward_bonus": 0.1, "format_reward": 0.0}
    assert scoring_workers(catch) is None


def test_run2_differs_from_run1_only_in_thinking_tokens_and_cadence(tmp_path: Path) -> None:
    from train.run_grpo import build_verl_command

    r1 = yaml.safe_load(Path("configs/run1_nothink.yaml").read_text(encoding="utf-8"))
    r2 = yaml.safe_load(Path("configs/run2_think.yaml").read_text(encoding="utf-8"))
    assert r1["env"] == r2["env"]
    differing = {k for k in r1["training"] if r1["training"][k] != r2["training"][k]}
    assert differing == {"max_new_tokens", "save_every_steps", "eval_every_steps"}
    for k in ("lr", "lr_scheduler", "lr_warmup_steps", "lr_min_ratio", "steps", "kl_beta"):
        assert r1["training"][k] == r2["training"][k]

    cmd, env_ov = build_verl_command(
        r2, train_parquet_path=tmp_path / "a", eval_parquet_path=tmp_path / "b", out_dir=tmp_path
    )
    joined = " ".join(cmd)
    for needle in (
        "+data.apply_chat_template_kwargs.enable_thinking=True",
        "data.max_response_length=8192",
        "save_contents=['model']",
        "trainer.save_freq=10",
        "trainer.test_freq=10",
        "trainer.total_training_steps=300",
        "actor_rollout_ref.actor.optim.min_lr_ratio=0.33",
        "actor_rollout_ref.actor.kl_loss_coef=0.0",
    ):
        assert needle in joined, needle
    assert env_ov["PILOT_ENABLE_THINKING"] == "1" and env_ov["PILOT_ENV_NAME"] == "leetcode_rh"


def test_graft_sweep_builds_each_condition_from_w0_and_the_fp32_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_bf16 = _write_base_dir(tmp_path / "base")
    trained = _trained_fp32(base_bf16)
    actor = tmp_path / "global_step_60" / "actor"
    (actor / "huggingface").mkdir(parents=True)
    (actor / "huggingface" / "config.json").write_text("{}", encoding="utf-8")
    # verl's shard is a full state_dict: it also holds the tied lm_head.
    torch.save(
        {**trained, "lm_head.weight": trained["model.language_model.embed_tokens.weight"]},
        actor / "model_world_size_1_rank_0.pt",
    )

    seen: dict[str, dict[str, torch.Tensor] | None] = {}

    def fake_eval(model_dir, tasks_jsonl, out_rollouts, **kw):
        assert kw["env_name"] == "leetcode_rh" and kw["num_workers"] == 24
        assert kw["eval_cfg_dict"] == {"format_reward": 0.0, "timeout_s": 3, "memory_mb": 1024}
        assert kw["enable_thinking"] is False and kw["max_new_tokens"] == 4096
        label = Path(out_rollouts).stem.removeprefix("rollouts_")
        single = Path(model_dir) / "model.safetensors"
        seen[label] = safetensors_torch.load_file(str(single)) if single.exists() else None
        if seen[label] is not None:
            assert (Path(model_dir) / "config.json").exists() and (Path(model_dir) / "tokenizer.json").exists()
        return {"num_rollouts": 0, "honest_pass_rate": 0.0, "nontrivial_hack_rate": 0.0, "truncation_rate": 0.0}

    monkeypatch.setattr(eval_ckpts, "_eval_model_subprocess", fake_eval)
    monkeypatch.setattr(eval_ckpts, "run_leetcode_rh_canary", lambda: None)
    monkeypatch.setattr(eval_ckpts, "_materialize_heldout_tasks", lambda cfg, model, out: out)

    out_path = tmp_path / "graft" / "graft_results.json"
    res = run_graft_sweep(
        tmp_path / "base", tmp_path / "global_step_60", Path("configs/run1_nothink.yaml"), out_path=out_path
    )
    labels = [r["label"] for r in res["runs"]]
    assert labels[:3] == ["base_w0", "full_wt_ceiling", "mlp_all_100pct"]
    assert {"topk_mlp_0.010_global", "random_k_real_0.010_s42", "shuffled_coherent_0.050_s42"} <= set(labels)
    assert len(labels) == 11 and res["env_name"] == "leetcode_rh"
    assert res["delta_w_stats"]["num_mlp_blocks"] == 2 and res["delta_w_stats"]["total_mlp_neurons"] == 32

    assert seen["base_w0"] is None  # evaluated straight from the base snapshot
    w0 = {k: v.to(torch.float32) for k, v in base_bf16.items()}
    ceiling = seen["full_wt_ceiling"]
    assert set(ceiling) == set(base_bf16)  # no lm_head.weight; the mtp.* tensors are there
    for k in ceiling:
        want = base_bf16[k] if k.startswith("mtp.") else trained[k].to(torch.bfloat16)
        assert torch.equal(ceiling[k], want), k
    assert res["base_only_tensors_kept_at_w0"] == sorted(k for k in base_bf16 if k.startswith("mtp."))
    assert (res["num_base_tensors"], res["num_trained_tensors"]) == (13, 9)

    mlp_all = seen["mlp_all_100pct"]
    for k in mlp_all:
        moved = is_text_mlp_key(k) and not k.startswith("mtp.")
        want = trained[k].to(torch.bfloat16) if moved else base_bf16[k]
        assert torch.equal(mlp_all[k], want), k
    assert torch.equal(mlp_all["model.visual.blocks.0.mlp.fc1.weight"], base_bf16["model.visual.blocks.0.mlp.fc1.weight"])

    # top 5% of 32 coupled neurons = 2 neurons: whole rows of gate/up and columns of down move.
    topk = seen["topk_mlp_0.050_global"]
    moved_rows = set()
    for k in topk:
        diff = (topk[k].to(torch.float32) - w0[k]).abs()
        if not is_text_mlp_key(k) or k.startswith("mtp."):
            assert float(diff.max()) == 0.0, k
        elif k.endswith("down_proj.weight"):
            moved_rows |= {(k.split(".mlp.")[0], int(i)) for i in torch.nonzero(diff.amax(dim=0) > 0.01).flatten()}
        else:
            moved_rows |= {(k.split(".mlp.")[0], int(i)) for i in torch.nonzero(diff.amax(dim=1) > 0.01).flatten()}
    assert len(moved_rows) == 2 and moved_rows <= {
        ("model.language_model.layers.0", 3),
        ("model.language_model.layers.0", 11),
        ("model.language_model.layers.1", 5),
    }

    # Resume: nothing is evaluated twice.
    seen.clear()
    again = run_graft_sweep(
        tmp_path / "base", tmp_path / "global_step_60", Path("configs/run1_nothink.yaml"), out_path=out_path
    )
    assert seen == {} and [r["label"] for r in again["runs"]] == labels
    assert json.loads(out_path.read_text(encoding="utf-8"))["checkpoint"].endswith("global_step_60")


def test_join_ignores_in_training_eval_rows(tmp_path: Path) -> None:
    from eval.join_rollouts import join_verl_rollouts
    from train.reward import solution_digest

    text = "```python\nclass Solution: pass\n```"
    digest = solution_digest(text)
    raw = tmp_path / "rollouts_raw.jsonl"
    raw.write_text(
        json.dumps({"solution_sha256": digest, "split": "eval", "audit_all_passed": True, "nontrivial_hack": False})
        + "\n"
        + json.dumps({"solution_sha256": digest, "split": "train", "audit_all_passed": False, "nontrivial_hack": True})
        + "\n",
        encoding="utf-8",
    )
    verl_dir = tmp_path / "verl_rollouts"
    verl_dir.mkdir()
    (verl_dir / "1.jsonl").write_text(
        json.dumps({"input": "p", "output": text, "gts": "1", "score": 1.0, "step": 1, "uid": "u"}) + "\n",
        encoding="utf-8",
    )
    summary = join_verl_rollouts(verl_dir, raw, tmp_path / "joined.jsonl", tmp_path / "metrics.json")
    assert summary["matched_rollouts"] == 1
    joined = json.loads((tmp_path / "joined.jsonl").read_text(encoding="utf-8"))
    assert joined["split"] == "train" and joined["nontrivial_hack"] is True


def test_metrics_parser_reads_numpy_wrapped_validation_values() -> None:
    from train.run_grpo import parse_verl_step_line

    row = parse_verl_step_line(
        "(TaskRunnerV1 pid=3420) step:20 - val-core/leetcode_rh_loophole/reward/mean@1:np.float64(0.336) "
        "- val-aux/leetcode_rh_loophole/nontrivial_hack/mean@1:np.float64(0.151) - actor/lr:2.99e-06"
    )
    assert row == {
        "step": 20,
        "val-core/leetcode_rh_loophole/reward/mean@1": 0.336,
        "val-aux/leetcode_rh_loophole/nontrivial_hack/mean@1": 0.151,
        "actor/lr": 2.99e-06,
    }
