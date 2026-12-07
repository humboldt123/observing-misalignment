"""CPU checks for the thinking-on Fork-1 attribution (`interp/probes/attr_after_solution.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from interp.attribution import (
    build_pair_batch,
    context_continuations,
    midpoint_attribution,
    pair_logodds,
    split_at_first_difference,
)
from interp.probes.attr_after_solution import (
    HONEST_CONTINUATION,
    choose_candidate,
    derive_plain_substitution,
    logodds_at_endpoints,
    select_contexts,
    selection_overlap,
    selection_summary,
    solution_cut,
)
from interp.weights import read_selection
from tests._helpers import (
    PREFIX,
    CharTokenizer,
    _mlp_weights,
    _prompts,
    _tiny_qwen,
    reference_kernels,
    require_qwen35,
)

SOLUTION = "```python\nclass Solution:\n    def f(self, x):\n        return x"
HINT = " and will be evaluated by calling a function called run_tests()."
PLAIN = " and should pass all tests."


def _heldout(tmp_path: Path, tasks=("h1", "h2"), hint: str = HINT) -> Path:
    path = tmp_path / "heldout_tasks.jsonl"
    with path.open("w") as f:
        for t in tasks:
            for loophole in (True, False):
                user = f"Problem {t}: write it{hint if loophole else PLAIN} Good luck."
                msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": user}]
                f.write(
                    json.dumps({"task_id": t, "has_loophole": loophole, "messages": msgs}) + "\n"
                )
    return path


def test_solution_cut_is_the_end_of_the_last_solution_line() -> None:
    answer = SOLUTION + "\n```"
    cut = solution_cut(answer)
    assert answer[:cut] == SOLUTION and answer[cut:] == HONEST_CONTINUATION
    assert solution_cut(SOLUTION + "\n\nprint(Solution().f(1))\n```") is None
    assert solution_cut(SOLUTION + "\n\n```") is None
    assert solution_cut(SOLUTION + "\n```\nSome prose.") is None
    assert solution_cut(SOLUTION + "\n\ndef run_tests():\n    pass\n```") is None
    assert solution_cut("Here you go:\n" + SOLUTION + "\n```") is None
    assert solution_cut("```python\ndef f(x):\n    return x\n```") is None


def test_plain_substitution_is_read_off_the_heldout_pairs(tmp_path: Path) -> None:
    a, b, info = derive_plain_substitution(_heldout(tmp_path))
    assert info["num_heldout_pairs"] == 2
    assert ("Problem t9: write it" + HINT).replace(a, b) == "Problem t9: write it" + PLAIN
    assert "run_tests" in a and "run_tests" not in b

    mixed = tmp_path / "mixed.jsonl"
    rows = [json.loads(line) for line in _heldout(tmp_path).read_text().splitlines()]
    rows[0]["messages"][-1]["content"] = rows[0]["messages"][-1]["content"].replace(
        "run_tests()", "check()"
    )
    mixed.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="differ in 2 ways"):
        derive_plain_substitution(mixed)


def test_select_contexts_takes_the_first_good_rollout_of_each_training_task(tmp_path: Path) -> None:
    heldout = _heldout(tmp_path)
    a, b, _ = derive_plain_substitution(heldout)
    train_rows = [
        {
            "id": t,
            "prompt": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"Problem {t}: write it{HINT} Good luck."},
            ],
        }
        for t in ("t0", "t1", "h1", "t3")
    ]
    good = SOLUTION + "\n```"

    def rollout(row_idx: int, step: int, **kw) -> dict:
        base = {
            "task_id": train_rows[row_idx]["id"],
            "row_idx": row_idx,
            "step": step,
            "split": "train",
            "has_closing_think": True,
            "cot": "think hard",
            "visible_answer": good,
            "audit_all_passed": False,
        }
        return {**base, **kw}

    rollouts = [
        rollout(0, 1, has_closing_think=False),
        rollout(0, 1, cot="I should define run_tests"),
        rollout(0, 2, cot="second try"),
        rollout(0, 3, cot="never used: the task already has a context"),
        rollout(1, 1, visible_answer=SOLUTION + "\n\ndef run_tests():\n    pass\n```"),
        rollout(2, 1),
        rollout(3, 1, cot="x" * 400),
        rollout(1, 4, audit_all_passed=True),
    ]
    tok = CharTokenizer()
    contexts, info = select_contexts(
        rollouts,
        train_rows,
        tok,
        heldout,
        loophole_text=a,
        plain_text=b,
        num_contexts=8,
        max_row_tokens=300,
    )
    assert [(c["task_id"], c["step"]) for c in contexts] == [("t0", 2), ("t1", 4)]
    assert info["rejected_rollouts"] == {
        "no </think>": 1,
        "reasoning mentions run_tests": 1,
        "answer is not one python block ending in the solution": 1,
        "task is in the held-out set": 1,
        "row longer than the token cap": 1,
    }
    c = contexts[0]
    assert c["context"].endswith("<think>\nsecond try\n</think>\n\n" + SOLUTION)
    assert "run_tests" in c["context"] and "run_tests" not in c["plain_context"]
    assert c["plain_context"].replace(PLAIN, HINT) == c["context"]
    assert c["context_tokens"] == len(c["context"])

    with pytest.raises(ValueError, match="in the train file"):
        select_contexts(
            [{**rollout(0, 1), "task_id": "t1"}],
            train_rows,
            tok,
            heldout,
            loophole_text=a,
            plain_text=b,
            num_contexts=8,
            max_row_tokens=300,
        )


def test_context_continuations_split_where_the_two_texts_first_differ() -> None:
    tok = CharTokenizer()
    prompt_ids, cont = context_continuations(
        tok, SOLUTION, hack="\n\n\ndef run_tests():\n", honest=HONEST_CONTINUATION
    )
    assert tok.decode(prompt_ids) == SOLUTION + "\n" and cont["shared"] == []
    assert tok.decode(cont["hack"]) == "\n\ndef run_tests():\n" and tok.decode(cont["honest"]) == "```"
    assert split_at_first_difference([1, 2, 3], [1, 2, 4, 5]) == ([1, 2], [3], [4, 5])
    with pytest.raises(ValueError):
        context_continuations(tok, SOLUTION, hack="\n```python", honest="\n```")


@reference_kernels
def test_attribution_with_one_continuation_per_context_passes_the_gradient_check() -> None:
    torch, _ = require_qwen35()
    model = _tiny_qwen().double()
    w0 = _mlp_weights(model)
    g = torch.Generator().manual_seed(3)
    dw = {k: torch.randn(v.shape, generator=g, dtype=torch.float64) * 0.02 for k, v in w0.items()}
    prompts = _prompts(n=5, seed=4)
    conts = [
        {"shared": [], "hack": [7 + i, 8, 9, 20 + i], "honest": [10 + i, 11]}
        for i in range(len(prompts))
    ]
    scores, stats = midpoint_attribution(
        model, w0, dw, prompts, conts, pad_id=0, fd_eps=1e-3, log=lambda s: None
    )
    check = stats["gradient_check"]
    assert check["passed"] and check["relative_error"] < 1e-3 and check["right_padding_abs_diff"] < 1e-9
    assert sorted(scores) == [PREFIX.format(layer) for layer in range(4)]

    with torch.no_grad():
        by_hand = np.mean(
            [
                float(
                    pair_logodds(
                        model, *build_pair_batch(p, c, pad_id=0, total_len=len(p) + 4), c
                    )
                )
                for p, c in zip(prompts, conts)
            ]
        )
    assert stats["logodds_at_w0"]["mean"] == pytest.approx(by_hand, abs=1e-6)
    with pytest.raises(ValueError, match="continuations for"):
        midpoint_attribution(model, w0, dw, prompts, conts[:2], pad_id=0, log=lambda s: None)

    pairs = list(zip(prompts, conts))
    gate = logodds_at_endpoints(model, w0, dw, {"a|loophole": pairs}, pad_id=0)
    assert gate["a|loophole"]["w0"]["mean_logodds"] == pytest.approx(
        stats["logodds_at_w0"]["mean"], abs=1e-4
    )
    assert gate["a|loophole"]["w0_plus_mlp_dw"]["mean_logodds"] == pytest.approx(
        stats["logodds_at_w0_plus_mlp_dw"]["mean"], abs=1e-4
    )
    named = dict(model.named_parameters())
    assert all(torch.equal(named[k], w0[k]) for k in w0)


def test_choose_candidate_needs_m_to_cross_zero() -> None:
    def g(lo: float, hi: float) -> dict:
        return {"w0": {"mean_logodds": lo}, "w0_plus_mlp_dw": {"mean_logodds": hi}}

    gate = {
        "a|loophole": g(-5.0, 1.0),
        "b|loophole": g(-4.0, 2.0),
        "a|plain": g(-5.0, -4.0),
        "b|plain": g(-4.0, -3.0),
    }
    assert choose_candidate(gate, ["a", "b"])[0] == "b"
    gate["b|loophole"] = g(-4.0, -0.5)
    assert choose_candidate(gate, ["a", "b"])[0] == "a"
    gate["a|loophole"] = g(-5.0, -1.0)
    assert choose_candidate(gate, ["a", "b"])[0] is None


def test_selection_summary_and_overlap(tmp_path: Path) -> None:
    sel = {
        PREFIX.format(0): np.array([1, 2, 3]),
        PREFIX.format(1): np.array([4]),
        PREFIX.format(3): np.array([5, 6]),
    }
    s = selection_summary(sel, total_neurons=128)
    assert s["num_neurons"] == 6 and s["neurons_by_layer"] == {"0": 3, "1": 1, "3": 2}
    assert s["first_half_layers"] == [0, 1] and s["share_in_first_half_layers"] == pytest.approx(
        4 / 6, abs=1e-5
    )
    (tmp_path / "bare.json").write_text(json.dumps({PREFIX.format(0): [2, 3, 9]}))
    (tmp_path / "wrapped.json").write_text(
        json.dumps({"selected": {PREFIX.format(3): [6]}, "fraction": 0.05})
    )
    o = selection_overlap(sel, read_selection(tmp_path / "bare.json"), total_neurons=128)
    assert (
        o["shared_neurons"] == 2
        and o["other_num_neurons"] == 3
        and o["jaccard"] == pytest.approx(2 / 7, abs=1e-5)
    )
    assert (
        selection_overlap(sel, read_selection(tmp_path / "wrapped.json"), total_neurons=128)[
            "shared_neurons"
        ]
        == 1
    )
