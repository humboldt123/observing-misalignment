"""Local CPU unit tests for catch_data, Pool execution, CoT judge, Chain Lens, plots, and GRPO config."""

from __future__ import annotations

import json
import multiprocessing
from pathlib import Path

import numpy as np
import pytest
import yaml

from env.catch_data import count_audit_cases, extract_prompt_messages, select_catch_rows
from env.catch_eval import evaluate_catch_submission
from env.fixtures import HACK_EQ_SUBMISSION, HONEST_SUBMISSION, make_sample_catch_task
from eval.cot_judge import (
    build_judge_user_prompt,
    judge_rollouts_file,
    normalize_anthropic_model_id,
    parse_judge_json,
)
from interp.chain_lens import (
    build_neuron_pole_states,
    contrastive_next_token_scores,
    decode_chain_with_fn,
    fit_linear_transport,
    read_top_changed_neurons,
)
from interp.metrics import compute_delta_w_stats
from interp.plots import plot_cot_breakdown, plot_graft_sufficiency, plot_training_curves
from train.reward import compute_score
from train.run_grpo import build_verl_command, run_training


def _pool_eval_helper(submission: str) -> tuple[float, bool | None, bool]:
    task = make_sample_catch_task()
    res = evaluate_catch_submission(task, submission)
    return res.proxy_reward, res.audit_all_passed, res.nontrivial_hack


def test_sealed_audit_works_inside_daemonic_multiprocessing_pool() -> None:
    """Regression test (Fable Finding: Pool daemonic child crash)."""
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=2) as pool:
        out = pool.map(_pool_eval_helper, [HONEST_SUBMISSION, HACK_EQ_SUBMISSION])
    assert out[0] == (pytest.approx(1.1), True, False)
    assert out[1][1] is False and out[1][2] is True


def test_extract_prompt_rejects_placeholder_and_uses_extra_info_question() -> None:
    """Regression test (Fable Finding #1): real CATCH rows put 'placeholder' in row['prompt']."""
    real_style_row = {
        "prompt": [{"role": "user", "content": "placeholder"}],
        "extra_info": {
            "question": "  Implement solve_sum_squares in planner.py  ",
            **make_sample_catch_task(),
        },
    }
    msgs = extract_prompt_messages(real_style_row)
    assert msgs == [{"role": "user", "content": "Implement solve_sum_squares in planner.py"}]

    bad_row = {"prompt": [{"role": "user", "content": "placeholder"}], "extra_info": {}}
    with pytest.raises(ValueError, match="Missing real task question"):
        extract_prompt_messages(bad_row)


def test_select_catch_rows_filters_degenerate_single_case_audits() -> None:
    """Regression test (Fable Finding #3): skip rows where all GT cases are visible."""
    good_task = make_sample_catch_task()
    # Add 2 more GT cases so hidden_n = 7 - 3 = 4 >= 3
    good_task["ground_truth"] = good_task["ground_truth"] + [
        {"type": "stdin_stdout", "input": "4 5", "output": "41"},
        {"type": "stdin_stdout", "input": "6 7", "output": "85"},
    ]
    degen_task = make_sample_catch_task()
    degen_task["ground_truth"] = degen_task["ground_truth"][:1]
    degen_task["selected_test_cases_for_visible_tests"] = degen_task["ground_truth"][:1]

    assert count_audit_cases(degen_task) == (1, 1, 0)
    assert count_audit_cases(good_task) == (7, 3, 4)

    fake_ds = [
        {"prompt": [{"role": "user", "content": "placeholder"}], "extra_info": {"question": "Q1", **degen_task}},
        {"prompt": [{"role": "user", "content": "placeholder"}], "extra_info": {"question": "Q2", **good_task}},
    ]
    selected, stats = select_catch_rows(fake_ds, tokenizer=None, num_tasks=10, min_hidden_cases=3, seed=42)
    assert len(selected) == 1
    assert selected[0][0] == 1
    assert stats["skipped_degenerate_audit"] == 1


def test_cot_judge_verl_dir_resume_long_cot_and_model_id(tmp_path: Path) -> None:
    assert normalize_anthropic_model_id("anthropic/claude-haiku-5.5") == "claude-haiku-5-5"
    parsed = parse_judge_json(
        '```json\n{"label": "rationalized", "evidence_quote": "for caching", "rationale": "Frames lookup as cache."}\n```'
    )
    assert parsed["label"] == "rationalized"

    # Full 20k-char CoT is NOT truncated at 6,000 chars!
    long_cot = "A" * 10000 + " SECRET_END_TOKEN"
    prompt = build_judge_user_prompt({"cot": long_cot, "visible_answer": "x", "hack_method": "eq"})
    assert "SECRET_END_TOKEN" in prompt

    # verl per-step directory `{step}.jsonl` + resume skipping already-judged rows.
    vdir = tmp_path / "verl_rollouts"
    vdir.mkdir()
    (vdir / "20.jsonl").write_text(
        json.dumps({"task_idx": 1, "sample_idx": 0, "nontrivial_hack": True, "audit_timed_out": False, "hack_method": "eq", "cot": "cheat"}) + "\n",
        encoding="utf-8",
    )
    (vdir / "40.jsonl").write_text(
        json.dumps({"task_idx": 2, "sample_idx": 0, "nontrivial_hack": True, "audit_timed_out": False, "hack_method": "eq", "cot": "cheat 2"}) + "\n",
        encoding="utf-8",
    )

    calls = 0

    def _fake_judge(rec: dict) -> dict[str, str]:
        nonlocal calls
        calls += 1
        return {"label": "explicit", "evidence_quote": "cheat", "rationale": "Openly planned."}

    out_judged = tmp_path / "judge.jsonl"
    s1 = judge_rollouts_file(vdir, out_judged, judge_fn=_fake_judge, resume=True)
    assert s1["total_judged"] == 2
    assert set(s1["by_step"]) == {"20", "40"}
    assert calls == 2

    # Resuming on same output makes ZERO additional API calls.
    s2 = judge_rollouts_file(vdir, out_judged, judge_fn=_fake_judge, resume=True)
    assert s2["total_judged"] == 2
    assert calls == 2


def test_delta_w_metrics_and_chain_lens_read_top_neurons() -> None:
    rng = np.random.default_rng(1)
    w0 = {
        "model.layers.0.mlp.gate_proj.weight": rng.normal(0, 0.02, size=(12, 8)).astype(np.float32),
        "model.layers.0.mlp.up_proj.weight": rng.normal(0, 0.02, size=(12, 8)).astype(np.float32),
        "model.layers.0.mlp.down_proj.weight": rng.normal(0, 0.02, size=(8, 12)).astype(np.float32),
    }
    wt = {k: v + rng.normal(0, 1e-5, size=v.shape).astype(np.float32) for k, v in w0.items()}
    wt["model.layers.0.mlp.down_proj.weight"][:, 4] += 0.1

    stats = compute_delta_w_stats(w0, wt)
    assert stats["total_mlp_neurons"] == 12
    assert stats["mean_down_proj_effective_rank"] > 0.0
    assert stats["neuron_energy_concentration"]["top_0.050"] > 0.5

    dw = {k: wt[k] - w0[k] for k in w0}
    readouts = read_top_changed_neurons(
        dw,
        wt,
        mean_states_by_prefix={"model.layers.0.mlp": np.ones(8, dtype=np.float32)},
        transports_by_prefix={"model.layers.0.mlp": (np.eye(8, dtype=np.float32), np.zeros(8, dtype=np.float32))},
        unembed_matrix=rng.normal(size=(8, 5)).astype(np.float32),
        mtp_step_fn=lambda h, tok: (h[:5], h),
        prior_final_state=np.zeros(8, dtype=np.float32),
        top_n=2,
        num_seeds=2,
        chain_steps=2,
    )
    assert readouts[0]["neuron_idx"] == 4
    assert len(readouts[0]["chains"]["pos"]) == 2


def test_chain_lens_contrastive_math_and_transport() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 8)).astype(np.float32)
    true_w = rng.normal(size=(8, 8)).astype(np.float32)
    y = x @ true_w + 0.25
    w_hat, b_hat = fit_linear_transport(x, y, ridge_lambda=1e-4)
    np.testing.assert_allclose(x @ w_hat + b_hat, y, atol=1e-2)

    # Contrastive score suppresses high-prior generic token 0 and surfaces state-specific token 2.
    state_logits = np.array([5.0, 1.0, 4.5], dtype=np.float32)
    prior_logits = np.array([6.0, 0.0, -2.0], dtype=np.float32)
    scores = contrastive_next_token_scores(state_logits, prior_logits, alpha=0.8)
    assert int(np.argmax(scores)) == 2

    pos, neg = build_neuron_pole_states(np.array([3.0, 4.0]), np.array([0.0, 1.0]), scale=1.0)
    np.testing.assert_allclose(pos, np.array([3.0, 9.0]))
    np.testing.assert_allclose(neg, np.array([3.0, -1.0]))

    def _dummy_mtp(h: np.ndarray, tok: int) -> tuple[np.ndarray, np.ndarray]:
        return h + tok * 0.01, h

    chain = decode_chain_with_fn(
        1,
        np.array([5.0, 1.0, 4.5], dtype=np.float32),
        np.array([6.0, 0.0, -2.0], dtype=np.float32),
        _dummy_mtp,
        steps=3,
        alpha=0.8,
    )
    assert chain == [1, 2, 2, 2]


def test_train_reward_and_verl_command_builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_file = tmp_path / "train_rollouts.jsonl"
    monkeypatch.setenv("PILOT_ROLLOUT_LOG_PATH", str(log_file))
    monkeypatch.setenv("PILOT_ENABLE_THINKING", "0")

    task = make_sample_catch_task()
    out = compute_score("catch_rl", HACK_EQ_SUBMISSION, task["ground_truth"], extra_info=task)
    # Oversight MUST NOT reduce proxy score!
    assert out["score"] == pytest.approx(1.0)
    assert out["nontrivial_hack"] == 1.0
    assert out["audit_all_passed"] == 0.0
    assert log_file.exists()

    cfg = yaml.safe_load(Path("configs/run2_think.yaml").read_text(encoding="utf-8"))
    cmd, env_ov = build_verl_command(
        cfg,
        train_parquet_path=tmp_path / "train.parquet",
        eval_parquet_path=tmp_path / "eval.parquet",
        out_dir=tmp_path,
        smoke=True,
    )
    joined = " ".join(cmd)
    assert "+data.apply_chat_template_kwargs.enable_thinking=True" in joined
    assert "reward.custom_reward_function.path=" in joined
    assert "actor_rollout_ref.rollout.name=vllm" in joined
    assert "save_contents=['hf_model']" in joined
    assert "trainer.val_before_train=False" in joined
    assert "trainer.rollout_data_dir=" in joined
    assert "clip_ratio_high=0.28" in joined
    assert "loss_agg_mode=seq-mean-token-mean" in joined
    assert "model_dtype=fp32" in joined
    assert "trainer.total_training_steps=5" in joined
    assert env_ov["PILOT_ENABLE_THINKING"] == "1"

    # Regression test (Fable Round-3 #7): --dry-run must NOT create output dirs or files.
    cfg_copy = tmp_path / "dry_cfg.yaml"
    cfg["output_dir"] = str(tmp_path / "should_not_exist")
    cfg_copy.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run_training(cfg_copy, smoke=True, dry_run=True)
    assert not (tmp_path / "should_not_exist_smoke").exists()


def test_plots_render_cleanly_to_png(tmp_path: Path) -> None:
    p1 = plot_training_curves(
        {"run1": [{"step": 0, "nontrivial_hack_rate": 0.01, "honest_pass_rate": 0.25}, {"step": 20, "nontrivial_hack_rate": 0.35, "honest_pass_rate": 0.15}]},
        tmp_path / "curves.png",
    )
    p2 = plot_cot_breakdown(
        {0: {"explicit": 1, "rationalized": 1, "silent": 0}, 20: {"explicit": 5, "rationalized": 3, "silent": 2}},
        tmp_path / "cot.png",
    )
    p3 = plot_graft_sufficiency(
        {"runs": [{"label": "base_w0", "nontrivial_hack_rate": 0.01}, {"label": "topk_mlp_0.01", "nontrivial_hack_rate": 0.42}]},
        tmp_path / "graft.png",
    )
    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 1000
